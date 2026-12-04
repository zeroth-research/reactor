//! Compaction: one pass that rewrites a tape in its canonical numbering,
//! applying a selection of rules, and the fixpoints of that pass.
//!
//! With [`Rule::Inline`], a pass first splices every block that a single
//! route jumps to into the block of that route, giving a tape that is well
//! formed but not canonically numbered. Each block is copied once, so a
//! chain of such blocks is spliced in one go. The rest of the pass reads
//! that tape instead of its input.
//!
//! A pass reads the input tape in two phases:
//!
//! 1. it orders the blocks to keep: depth-first from the entries, each after
//!    the blocks it jumps to, then, unless unreachable blocks are pruned, the
//!    other blocks in storage order;
//! 2. it emits each of them, in that order, at the end of the output arrays:
//!    its routes in depth-first post-order from its root, and each node the
//!    first time a route or a later node reads it.
//!
//! Both phases use explicit stacks, not recursion, and buffers reused from
//! one block to the next.
//!
//! Sharing looks nodes and routes up in hash maps local to the block being
//! emitted, keyed by their emitted contents, and blocks in a map from the
//! hash of their contents to the blocks emitted with that hash. A block is
//! emitted first, then compared with them, and dropped from the end of the
//! arrays if one is equal. So sharing reads only emitted, already shared
//! parts: the children of a route, the arguments of a node, and the blocks a
//! block jumps to. A pass takes expected time linear in the size of the
//! tape, plus, with [`Rule::PruneNodes`], one word for every 64 draws of a
//! block for each value and route of the block, for the sets of draws they
//! depend on.
//!
//! Dropping parameters works the same way: a block is emitted, the
//! parameters it reads nowhere are removed from it and its values
//! renumbered, and the jumps to it, emitted later, leave out the values
//! for them. Those values are not read either, so the nodes that compute
//! them only for the jump are pruned in the same pass.
//!
//! Forwarding too: a block that turns out, once emitted, to have no node
//! and a single end is dropped from the end of the arrays, and the pass
//! records where its end goes and which of its parameters it passes on.
//! The jumps to it, emitted later, go there directly, so a chain of such
//! blocks is forwarded in one pass.

use super::bits::Bits;
use super::write::{BlockWriter, NodeOuts, TapeWriter};
use super::{BlockId, NodeId, Operation, RouteId, RouteKind, Tape, TapeParts, Target, Value};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;

/// A rewrite rule of compaction.
///
/// Each rule rewrites a tape into one with the same meaning, and never adds
/// nodes, routes or blocks. A pass applies the rules of a [`Rules`] set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rule {
    /// Drop the blocks that no entry reaches, through any number of jumps.
    PruneBlocks,
    /// Drop the nodes whose values no route reads, directly or through
    /// other nodes, with the binders of the draws among them.
    ///
    /// A route also drops its binder of a draw that neither it nor a route
    /// below it reads, directly or through other nodes: no path through it
    /// reads that draw. In particular, a split whose condition is the only
    /// reader of a draw it binds loses that binder when
    /// [`Rule::CollapseSplits`] removes it.
    ///
    /// Dropping an unused draw keeps the meaning because operations are
    /// total: every outcome of the draw continues the same way, and the
    /// probabilities of its outcomes add up to one.
    PruneNodes,
    /// Emit one deterministic node per operation and arguments in each
    /// block: a node equal to an earlier one is read as that one. Draws are
    /// never shared, since two draws are two samples.
    ShareNodes,
    /// Emit one route per kind, binders and values in each block: a route
    /// equal to an earlier one is reached as that one.
    ShareRoutes,
    /// Emit one block per structure: a block equal to an earlier one, with
    /// the same parameters, nodes and routes, is jumped to as that one.
    ShareBlocks,
    /// Replace a split whose two children are the same route by its child,
    /// unless it binds a draw. With [`Rule::PruneNodes`], the binders that
    /// count are those of draws that its child reads, directly or through
    /// other nodes, so a split on a draw that nothing else reads goes, with
    /// the draw.
    CollapseSplits,
    /// Drop the parameters that a block reads nowhere, unless it is an entry
    /// block, whose parameters are a summand of the domain, and the values
    /// that jumps to it carry for them.
    DropParams,
    /// Send a jump to a block that only passes values on, with no node and a
    /// single end, where that block sends them, and drop the block, unless
    /// it is an entry block.
    Forward,
    /// Splice a block that exactly one route jumps to into the block of that
    /// route, unless it is an entry block: the route becomes the root of the
    /// spliced block, binding the draws of both, and the parameters of the
    /// spliced block become the values the route carries.
    ///
    /// The nodes of the spliced block are then computed on every path of
    /// its new block, not only on the paths through the route. That keeps
    /// the meaning because operations are total, and each draw is still
    /// bound by the same route.
    ///
    /// The routes that jump to a block are counted in the input of the
    /// pass, among the blocks it keeps, and a route counts once however
    /// many routes reach it. The other rules of the same pass may leave a
    /// block that a single route jumps to, for the next pass to splice.
    Inline,
}

impl Rule {
    /// Every rule.
    pub const ALL: [Rule; 9] = [
        Rule::PruneBlocks,
        Rule::PruneNodes,
        Rule::ShareNodes,
        Rule::ShareRoutes,
        Rule::ShareBlocks,
        Rule::CollapseSplits,
        Rule::DropParams,
        Rule::Forward,
        Rule::Inline,
    ];

    /// The rule's bit in a [`Rules`] set.
    const fn bit(self) -> u16 {
        1 << self as u16
    }
}

/// A set of [`Rule`]s. The default is every rule.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rules(u16);

impl Rules {
    /// No rule: a pass only renumbers the tape.
    pub const NONE: Rules = Rules(0);
    /// Every rule.
    pub const ALL: Rules = Rules((1 << Rule::ALL.len()) - 1);

    /// This set, with `rule`.
    pub const fn with(self, rule: Rule) -> Rules {
        Rules(self.0 | rule.bit())
    }

    /// This set, without `rule`.
    pub const fn without(self, rule: Rule) -> Rules {
        Rules(self.0 & !rule.bit())
    }

    /// Whether `rule` is in the set.
    pub const fn contains(self, rule: Rule) -> bool {
        self.0 & rule.bit() != 0
    }
}

impl Default for Rules {
    fn default() -> Rules {
        Rules::ALL
    }
}

impl FromIterator<Rule> for Rules {
    fn from_iter<I: IntoIterator<Item = Rule>>(rules: I) -> Rules {
        rules.into_iter().fold(Rules::NONE, Rules::with)
    }
}

impl fmt::Debug for Rules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(Rule::ALL.iter().filter(|&&rule| self.contains(rule)))
            .finish()
    }
}

impl<O: Operation + Clone + Eq + Hash> Tape<O>
where
    O::Gen: Hash,
{
    /// The tape compacted with every rule, until a pass changes nothing.
    ///
    /// Passes without [`Rule::Inline`] run until they change nothing, then
    /// a pass with every rule, and so on until that pass changes nothing
    /// too. So blocks are shared before any is spliced: a block equal to
    /// another one is jumped to as that one, rather than spliced into the
    /// block that jumps to it.
    pub fn compact(&self) -> Tape<O> {
        let others = Rules::ALL.without(Rule::Inline);
        let mut tape = self.compact_with(others);
        while let Some(next) = tape.compact_step(Rules::ALL) {
            debug_assert!(size(&next) < size(&tape), "a pass makes the tape smaller");
            tape = next.compact_with(others);
        }
        tape
    }

    /// The tape compacted with `rules`, until a pass changes nothing.
    pub fn compact_with(&self, rules: Rules) -> Tape<O> {
        let Some(mut tape) = self.compact_step(rules) else {
            return self.clone();
        };
        debug_assert!(size(&tape) <= size(self), "a pass adds no part");
        while let Some(next) = tape.compact_step(rules) {
            debug_assert!(size(&next) < size(&tape), "a pass makes the tape smaller");
            tape = next;
        }
        tape
    }

    /// One pass of `rules`, or `None` if it would give back this very tape:
    /// the same arrays, in the same order.
    ///
    /// The pass writes its output in the canonical numbering, whatever the
    /// rules, so a tape changes on its first pass unless it is already
    /// numbered that way. See the [module documentation](super#compaction).
    pub fn compact_step(&self, rules: Rules) -> Option<Tape<O>> {
        let parts = pass(self.as_parts(), rules);
        (parts != *self.as_parts()).then(|| Tape::from_well_formed(parts))
    }
}

/// The size of `tape`: its number of blocks, routes, nodes and parameters.
/// A pass never increases it, and decreases it whenever it changes a
/// canonically numbered tape.
fn size<O: Operation>(tape: &Tape<O>) -> usize {
    let p = tape.as_parts();
    p.blocks.len() + p.routes.len() + p.nodes.len() + p.params.len()
}

/// The output of one pass of `rules` over the well-formed tape `input`.
fn pass<O: Operation + Clone + Eq + Hash>(input: &TapeParts<O>, rules: Rules) -> TapeParts<O>
where
    O::Gen: Hash,
{
    let spliced;
    let input = match rules.contains(Rule::Inline).then(|| inline(input, rules)) {
        Some(Some(parts)) => {
            spliced = parts;
            &spliced
        }
        _ => input,
    };
    let post = route_post_orders(input);
    let order = block_order(input, &post, rules);
    // The output is well formed by construction, so its parts are not
    // checked as they are written.
    let mut writer = TapeWriter::trusted(input.cod.clone());
    writer.reserve_for(input);
    let mut emit = Emit {
        input,
        rules,
        post: &post,
        blocks: vec![None; input.blocks.len()],
        entry: {
            let mut entry = vec![false; input.blocks.len()];
            input.entries.iter().for_each(|b| entry[b.index()] = true);
            entry
        },
        keep: vec![true; input.params.len()],
        forward: vec![None; input.blocks.len()],
        forwarded: Vec::new(),
        local: Local::default(),
        shared_nodes: Shared::default(),
        shared_routes: Shared::default(),
        shared_blocks: Shared::default(),
    };
    for b in order {
        emit.block(&mut writer, b);
    }
    for &b in &input.entries {
        let id = emit.blocks[b.index()].expect("every entry is kept");
        writer.entry(id).expect("an entry is emitted");
    }
    writer.into_parts()
}

/// The well-formed tape `input`, with every block that [`Rule::Inline`]
/// takes spliced into the block that jumps to it, or `None` if it takes no
/// block. Blocks keep their storage order, and the blocks that no entry
/// reaches are dropped if [`Rule::PruneBlocks`] is in `rules`.
///
/// A block that is not spliced is a *host*: it is written with its own
/// nodes, then those of the blocks spliced into it, then those of the
/// blocks spliced into these, and so on, each after the block it is
/// spliced into, so that the values it reads come first. Its routes are
/// written in storage order, with the routes of a spliced block in place of
/// the route that jumps to it, so that every route still comes after its
/// children, and the root of the spliced block takes the place of that
/// route, binding its draws too.
fn inline<O: Operation + Clone>(input: &TapeParts<O>, rules: Rules) -> Option<TapeParts<O>> {
    let n = input.blocks.len();
    let mut entry = vec![false; n];
    input.entries.iter().for_each(|b| entry[b.index()] = true);
    let jumps = |b: usize| {
        input
            .routes_of(BlockId(b as u32))
            .filter_map(|r| match input.routes[r].target() {
                Some(Target::Block(c)) => Some(c.index()),
                _ => None,
            })
    };
    // jumps point backwards, so a scan from the last block finds every
    // block an entry reaches
    let mut kept = entry.clone();
    if rules.contains(Rule::PruneBlocks) {
        for b in (0..n).rev() {
            if kept[b] {
                jumps(b).for_each(|c| kept[c] = true);
            }
        }
    } else {
        kept.fill(true);
    }
    let mut preds = vec![0u8; n];
    for b in (0..n).filter(|&b| kept[b]) {
        jumps(b).for_each(|c| preds[c] = preds[c].saturating_add(1));
    }
    let spliced: Vec<bool> = (0..n)
        .map(|c| kept[c] && !entry[c] && preds[c] == 1)
        .collect();
    if !spliced.contains(&true) {
        return None;
    }
    let mut ids = vec![BlockId(u32::MAX); n];
    let hosts: Vec<usize> = (0..n).filter(|&b| kept[b] && !spliced[b]).collect();
    for (k, &b) in hosts.iter().enumerate() {
        ids[b] = BlockId(k as u32);
    }

    let mut writer = TapeWriter::trusted(input.cod.clone());
    writer.reserve_for(input);
    let mut frames: Vec<Frame> = Vec::new();
    let mut frame_of = vec![0usize; n];
    let mut subst: Vec<Value> = Vec::new();
    let mut routes = vec![RouteId(u32::MAX); input.routes.len()];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut binds: Vec<NodeId> = Vec::new();
    let mut outs: Vec<Value> = Vec::new();
    let mut args: Vec<Value> = Vec::new();
    for &h in &hosts {
        let host = BlockId(h as u32);
        let params = input.params_of(host);
        let mut n_nodes = writer.parts().nodes.len() as u32;
        let mut w = writer.block(input.params[params.clone()].iter().cloned());

        // the nodes, host first, each spliced block after its predecessor
        frames.clear();
        subst.clear();
        subst.extend((0..params.len() as u32).map(Value));
        frames.push(Frame::new(input, host, 0, RouteId(u32::MAX), 0));
        let mut next = params.len() as u32;
        let mut i = 0;
        while i < frames.len() {
            frames[i].node_base = n_nodes;
            frames[i].value_base = next;
            let f = frames[i];
            for id in input.nodes_of(f.block) {
                let node = &input.nodes[id];
                args.clear();
                args.extend(
                    input.args[input.args_of(NodeId(id as u32))]
                        .iter()
                        .map(|&v| f.value(&subst, v)),
                );
                w.push_node(node.op.clone(), &args, node.n_outs);
                n_nodes += 1;
                next += node.n_outs;
            }
            for r in input.routes_of(f.block) {
                if let Some(Target::Block(c)) = input.routes[r].target()
                    && spliced[c.index()]
                {
                    let start = subst.len();
                    let carried = &input.outs[input.outs_of(RouteId(r as u32))];
                    for &v in carried {
                        subst.push(f.value(&subst, v));
                    }
                    frame_of[c.index()] = frames.len();
                    frames.push(Frame::new(input, c, i, RouteId(r as u32), start));
                }
            }
            i += 1;
        }

        // the routes, each spliced block in place of the route to it
        stack.push((0, input.routes_of(host).start));
        while let Some((f, cursor)) = stack.last_mut() {
            let (f, r) = (*f, *cursor);
            let frame = frames[f];
            let end = input.routes_of(frame.block).end;
            if r == end {
                stack.pop();
                if f != 0 {
                    routes[frame.host.index()] = routes[end - 1];
                }
                continue;
            }
            *cursor += 1;
            let route = input.routes[r];
            if let Some(Target::Block(c)) = route.target()
                && spliced[c.index()]
            {
                let c = frame_of[c.index()];
                stack.push((c, input.routes_of(frames[c].block).start));
                continue;
            }
            let id = RouteId(r as u32);
            binds.clear();
            binds.extend(
                input.bound[input.binds_of(id)]
                    .iter()
                    .map(|&n| frame.node(n)),
            );
            // the root of a spliced block binds the draws of the route it
            // replaces, and so on up while that route is a root too
            let (mut g, mut root) = (f, r == end - 1);
            while root && g != 0 {
                let (host, parent) = (frames[g].host, frames[frames[g].parent]);
                binds.extend(
                    input.bound[input.binds_of(host)]
                        .iter()
                        .map(|&n| parent.node(n)),
                );
                root = host.index() == input.routes_of(parent.block).end - 1;
                g = frames[g].parent;
            }
            let kind = match route.kind {
                RouteKind::Split { cond, hi, lo } => RouteKind::Split {
                    cond: frame.value(&subst, cond),
                    hi: routes[hi.index()],
                    lo: routes[lo.index()],
                },
                RouteKind::End {
                    target: Target::Block(c),
                } => RouteKind::End {
                    target: Target::Block(ids[c.index()]),
                },
                end @ RouteKind::End { .. } => end,
            };
            outs.clear();
            outs.extend(
                input.outs[input.outs_of(id)]
                    .iter()
                    .map(|&v| frame.value(&subst, v)),
            );
            routes[r] = write_route(&mut w, kind, &binds, &outs);
        }
        w.finish().expect("every block has a route");
    }
    for b in &input.entries {
        writer.entry(ids[b.index()]).expect("an entry is kept");
    }
    Some(writer.into_parts())
}

/// An input block as it is spliced into a host by [`inline`].
#[derive(Clone, Copy)]
struct Frame {
    block: BlockId,
    /// The frame of the block it is spliced into, and the route there that
    /// jumps to it. The host's own frame is its own parent.
    parent: usize,
    host: RouteId,
    /// The block's first node and parameter count in the input.
    first_node: u32,
    n_params: u32,
    /// Where the values that stand for its parameters start in the
    /// substitution.
    params: usize,
    /// The output node of its first node, and the output value of the first
    /// value its nodes define.
    node_base: u32,
    value_base: u32,
}

impl Frame {
    fn new<O: Operation>(
        input: &TapeParts<O>,
        block: BlockId,
        parent: usize,
        host: RouteId,
        params: usize,
    ) -> Frame {
        Frame {
            block,
            parent,
            host,
            first_node: input.nodes_of(block).start as u32,
            n_params: input.params_of(block).len() as u32,
            params,
            node_base: 0,
            value_base: 0,
        }
    }

    /// The output value of the block's value `v`, given the substitution of
    /// parameters `subst`.
    fn value(&self, subst: &[Value], v: Value) -> Value {
        match v.0.checked_sub(self.n_params) {
            None => subst[self.params + v.index()],
            Some(k) => Value(self.value_base + k),
        }
    }

    /// The output node of the block's node `n`.
    fn node(&self, n: NodeId) -> NodeId {
        NodeId(self.node_base + n.0 - self.first_node)
    }
}

/// The routes of every block in depth-first post-order from its root,
/// visiting `hi` before `lo`, block after block: the routes of block `b` are
/// a permutation of `routes_of(b)`, at the same positions. Every route of a
/// well-formed block is reachable from its root, so each is listed once.
fn route_post_orders<O: Operation>(input: &TapeParts<O>) -> Vec<RouteId> {
    let mut post = Vec::with_capacity(input.routes.len());
    let mut seen = vec![false; input.routes.len()];
    let mut stack: Vec<(RouteId, bool)> = Vec::new();
    for b in 0..input.blocks.len() {
        let routes = input.routes_of(BlockId(b as u32));
        let root = RouteId(routes.end as u32 - 1);
        stack.push((root, false));
        while let Some((r, expanded)) = stack.pop() {
            if expanded {
                post.push(r);
                continue;
            }
            if std::mem::replace(&mut seen[r.index()], true) {
                continue;
            }
            stack.push((r, true));
            if let Some((hi, lo)) = input.routes[r.index()].children() {
                stack.push((lo, false));
                stack.push((hi, false));
            }
        }
    }
    post
}

/// The blocks to keep, in the order to emit them: every block after the
/// blocks it jumps to. First the blocks the entries reach, depth first, in
/// the order of the entries, and of the jumps of each block in the
/// post-order of its routes. Then, unless [`Rule::PruneBlocks`] is in
/// `rules`, the other blocks, in storage order, which is already an order
/// where every block comes after the blocks it jumps to.
fn block_order<O: Operation>(input: &TapeParts<O>, post: &[RouteId], rules: Rules) -> Vec<BlockId> {
    let mut order = Vec::with_capacity(input.blocks.len());
    let mut seen = vec![false; input.blocks.len()];
    let mut stack: Vec<(BlockId, bool)> = Vec::new();
    for &entry in &input.entries {
        stack.push((entry, false));
        while let Some((b, expanded)) = stack.pop() {
            if expanded {
                order.push(b);
                continue;
            }
            if std::mem::replace(&mut seen[b.index()], true) {
                continue;
            }
            stack.push((b, true));
            let jumps = post[input.routes_of(b)].iter().rev().filter_map(|&r| {
                match input.routes[r.index()].target() {
                    Some(Target::Block(c)) => Some(c),
                    _ => None,
                }
            });
            stack.extend(jumps.map(|c| (c, false)));
        }
    }
    if !rules.contains(Rule::PruneBlocks) {
        order.extend(
            (0..input.blocks.len() as u32)
                .map(BlockId)
                .filter(|b| !seen[b.index()]),
        );
    }
    order
}

/// The emission of the kept blocks through a [`TapeWriter`].
struct Emit<'a, O: Operation> {
    input: &'a TapeParts<O>,
    rules: Rules,
    /// The routes of each input block in post-order: see
    /// [`route_post_orders`].
    post: &'a [RouteId],
    /// The output block of each input block, once it is emitted.
    blocks: Vec<Option<BlockId>>,
    /// Whether each input block is an entry.
    entry: Vec<bool>,
    /// Whether each input parameter is kept, or dropped by
    /// [`Rule::DropParams`] with the values jumps carry for it.
    keep: Vec<bool>,
    /// For each input block dropped by [`Rule::Forward`], where its end
    /// goes, and the run of [`Emit::forwarded`] that lists its values, as
    /// positions among its kept parameters.
    forward: Vec<Option<(Target, Range<usize>)>>,
    forwarded: Vec<Value>,
    local: Local,
    /// The deterministic nodes of the block being emitted, by the hash of
    /// their operation and arguments, for [`Rule::ShareNodes`].
    shared_nodes: Shared<NodeOuts>,
    /// The routes of the block being emitted, by the hash of their kind,
    /// binders and values, for [`Rule::ShareRoutes`].
    shared_routes: Shared<RouteId>,
    /// The emitted blocks, by the hash of their [`shape`], for
    /// [`Rule::ShareBlocks`].
    shared_blocks: Shared<BlockId>,
}

/// Emitted parts by the hash of their contents, for sharing: the first part
/// emitted with each hash, and the later ones with the same hash but other
/// contents. Without collisions of hashes, finding and adding a part
/// allocates nothing but the room of the maps.
struct Shared<T> {
    first: HashMap<u64, T>,
    more: HashMap<u64, Vec<T>>,
}

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self {
            first: HashMap::new(),
            more: HashMap::new(),
        }
    }
}

impl<T: Copy> Shared<T> {
    /// The part with hash `hash` for which `equal` holds, if any.
    fn find(&self, hash: u64, equal: impl Fn(T) -> bool) -> Option<T> {
        let first = *self.first.get(&hash)?;
        if equal(first) {
            return Some(first);
        }
        self.more.get(&hash)?.iter().copied().find(|&t| equal(t))
    }

    /// Adds `part`, with hash `hash`, equal to no part added before.
    fn insert(&mut self, hash: u64, part: T) {
        match self.first.entry(hash) {
            Entry::Vacant(first) => {
                first.insert(part);
            }
            Entry::Occupied(_) => self.more.entry(hash).or_default().push(part),
        }
    }

    fn clear(&mut self) {
        self.first.clear();
        self.more.clear();
    }
}

/// The hash of `x`, the same in every pass.
fn hash_of(x: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    x.hash(&mut hasher);
    hasher.finish()
}

/// What a pass knows about the input block it emits, indexed by local
/// position in the block. The buffers are reused from block to block.
#[derive(Default)]
struct Local {
    /// The input block's first node and first route.
    first_node: u32,
    first_route: u32,
    /// The input block's parameter count.
    n_params: u32,
    /// For each value past the parameters, the local node that defines it.
    producer: Vec<u32>,
    /// For each local node, its first value.
    first: Vec<u32>,
    /// The output value of each input value, once its node is emitted.
    values: Vec<Option<Value>>,
    /// The output node of each local node, once it is emitted.
    nodes: Vec<Option<NodeId>>,
    /// The output route of each local route, once it is emitted.
    routes: Vec<Option<RouteId>>,
    /// With [`Rule::PruneNodes`], the number of each local node that is a
    /// draw, in the order of the nodes, so that a set of draws takes space
    /// for the draws of the block only.
    draw_of: Vec<u32>,
    /// With [`Rule::PruneNodes`], the draws each input value depends on.
    deps: Vec<Bits>,
    /// With [`Rule::PruneNodes`], the draws that each local route, once it
    /// is emitted, or a route below it reads, directly or through other
    /// nodes.
    needed: Vec<Bits>,
    /// The binders of a route, sorted from the last node.
    order: Vec<NodeId>,
    /// The stack of the depth-first traversal of nodes.
    stack: Vec<(u32, bool)>,
    /// The binders of the route being emitted.
    binds: Vec<NodeId>,
    /// The values the route being emitted reads, in the input.
    read: Vec<Value>,
    /// The output values of the route or node being emitted.
    values_out: Vec<Value>,
}

impl Local {
    /// The number of draw `n` of the input block, with [`Rule::PruneNodes`].
    fn draw(&self, n: NodeId) -> usize {
        self.draw_of[(n.0 - self.first_node) as usize] as usize
    }
}

impl<O: Operation + Clone + Eq + Hash> Emit<'_, O>
where
    O::Gen: Hash,
{
    /// Emits input block `b` at the end of `writer`, or, if an equal block
    /// is emitted already and [`Rule::ShareBlocks`] applies, maps it to
    /// that block.
    fn block(&mut self, writer: &mut TapeWriter<O>, b: BlockId) {
        let input = self.input;
        let params = input.params_of(b);
        let nodes = input.nodes_of(b);
        let routes = input.routes_of(b);
        let mut w = writer.block(input.params[params.clone()].iter().cloned());
        self.prepare(b);
        self.shared_nodes.clear();
        self.shared_routes.clear();

        for &r in &self.post[routes.clone()] {
            self.route(&mut w, r);
        }
        if !self.rules.contains(Rule::PruneNodes) {
            for k in 0..nodes.len() as u32 {
                self.node(&mut w, k);
            }
        }

        // The jumps to the block are emitted after it, and leave out the
        // values for the parameters it drops.
        let mut id = if self.rules.contains(Rule::DropParams) && !self.entry[b.index()] {
            let (id, kept) = w
                .finish_without_unused_params()
                .expect("every block has a route");
            self.keep[params].copy_from_slice(&kept);
            id
        } else {
            w.finish().expect("every block has a route")
        };

        // A block that turns out to have no node and a single end is taken
        // back, and the jumps to it go where its end goes.
        let output = writer.parts();
        if self.rules.contains(Rule::Forward) && !self.entry[b.index()] {
            let routes = output.routes_of(id);
            if output.nodes_of(id).is_empty() && routes.len() == 1 {
                let r = RouteId(routes.start as u32);
                let target = output.routes[r.index()]
                    .target()
                    .expect("a single route is an end");
                let at = self.forwarded.len();
                self.forwarded
                    .extend_from_slice(&output.outs[output.outs_of(r)]);
                self.forward[b.index()] = Some((target, at..self.forwarded.len()));
                writer.pop_block().expect("the block is not an entry yet");
                return;
            }
        }
        // A block equal to one emitted before is taken back, for that one.
        if self.rules.contains(Rule::ShareBlocks) {
            let mut hasher = DefaultHasher::new();
            shape(output, id).for_each(|item| item.hash(&mut hasher));
            let hash = hasher.finish();
            let equal = |c: BlockId| shape(output, c).eq(shape(output, id));
            match self.shared_blocks.find(hash, equal) {
                Some(c) => {
                    writer.pop_block().expect("the block is not an entry yet");
                    id = c;
                }
                None => self.shared_blocks.insert(hash, id),
            }
        }
        self.blocks[b.index()] = Some(id);
    }

    /// Resets the local buffers for input block `b`, and records which node
    /// defines each value.
    fn prepare(&mut self, b: BlockId) {
        let input = self.input;
        let nodes = input.nodes_of(b);
        let routes = input.routes_of(b);
        let local = &mut self.local;
        local.first_node = nodes.start as u32;
        local.first_route = routes.start as u32;
        local.n_params = input.params_of(b).len() as u32;

        local.producer.clear();
        local.first.clear();
        for (k, node) in input.nodes[nodes.clone()].iter().enumerate() {
            local
                .first
                .push(local.n_params + local.producer.len() as u32);
            local
                .producer
                .extend(std::iter::repeat_n(k as u32, node.n_outs as usize));
        }
        let n_values = local.n_params as usize + local.producer.len();
        local.values.clear();
        local
            .values
            .extend((0..local.n_params).map(|v| Some(Value(v))));
        local.values.resize(n_values, None);
        local.nodes.clear();
        local.nodes.resize(nodes.len(), None);
        local.routes.clear();
        local.routes.resize(routes.len(), None);

        local.draw_of.clear();
        local.deps.clear();
        local.needed.clear();
        if self.rules.contains(Rule::PruneNodes) {
            local.deps.resize(local.n_params as usize, Bits::default());
            let mut draws = 0;
            for n in nodes {
                let mut deps = Bits::default();
                for a in &input.args[input.args_of(NodeId(n as u32))] {
                    deps.union_with(&local.deps[a.index()]);
                }
                let node = &input.nodes[n];
                local.draw_of.push(draws);
                if node.is_draw() {
                    deps.insert(draws as usize);
                    draws += 1;
                }
                for _ in 0..node.n_outs {
                    local.deps.push(deps.clone());
                }
            }
            local.needed.resize(routes.len(), Bits::default());
        }
    }

    /// Whether input route `r` keeps its binder of draw `n`: always, unless
    /// [`Rule::PruneNodes`] applies, and then only if `r` or a route below
    /// it reads the draw, as [`Emit::need`] found.
    fn binds(&self, r: RouteId, n: NodeId) -> bool {
        let local = &self.local;
        !self.rules.contains(Rule::PruneNodes)
            || local.needed[(r.0 - local.first_route) as usize].contains(local.draw(n))
    }

    /// With [`Rule::PruneNodes`], records the draws that input route `r`
    /// reads, given that it reads the values `read`, directly or through
    /// other nodes: those its children read, those the values depend on,
    /// and those that the arguments of the draws it keeps depend on. Its
    /// children are emitted.
    fn need(&mut self, r: RouteId, read: &[Value]) {
        if !self.rules.contains(Rule::PruneNodes) {
            return;
        }
        let input = self.input;
        let local = &mut self.local;
        let mut needed = Bits::default();
        if let Some((hi, lo)) = input.routes[r.index()].children() {
            for child in [hi, lo] {
                needed.union_with(&local.needed[(child.0 - local.first_route) as usize]);
            }
        }
        for v in read {
            needed.union_with(&local.deps[v.index()]);
        }
        // The arguments of a draw are computed before it, so visiting the
        // binders from the last node finds the draws that a kept draw
        // depends on before visiting them.
        local.order.clear();
        local
            .order
            .extend_from_slice(&input.bound[input.binds_of(r)]);
        local.order.sort_unstable_by(|a, b| b.cmp(a));
        for &n in &local.order {
            if needed.contains(local.draw(n)) {
                for a in &input.args[input.args_of(n)] {
                    needed.union_with(&local.deps[a.index()]);
                }
            }
        }
        local.needed[(r.0 - local.first_route) as usize] = needed;
    }

    /// Emits input route `r`, whose children are emitted.
    fn route(&mut self, w: &mut BlockWriter<'_, O>, r: RouteId) {
        let input = self.input;
        let route = input.routes[r.index()];
        let local = (r.0 - self.local.first_route) as usize;
        if let RouteKind::Split { hi, lo, .. } = route.kind {
            let child = self.emitted_route(hi);
            if self.rules.contains(Rule::CollapseSplits) && child == self.emitted_route(lo) {
                // collapsed, the split reads only what its child reads
                self.need(r, &[]);
                let bound = &input.bound[input.binds_of(r)];
                if !bound.iter().any(|&n| self.binds(r, n)) {
                    self.local.routes[local] = Some(child);
                    return;
                }
            }
        }
        let mut read = std::mem::take(&mut self.local.read);
        let target = self.resolve(r, &mut read);
        self.need(r, &read);
        for &v in &read {
            self.value(w, v);
        }

        // The binders come after the values: a draw that this route or a
        // route below it reads is numbered where it is first read. Only
        // unused draws, kept without pruning, are numbered here, in the
        // order of the binders.
        let mut binds = std::mem::take(&mut self.local.binds);
        binds.clear();
        for &n in &input.bound[input.binds_of(r)] {
            if self.binds(r, n) {
                binds.push(self.node(w, n.0 - self.local.first_node));
            }
        }
        binds.sort_unstable();

        let kind = match route.kind {
            RouteKind::Split { cond, hi, lo } => RouteKind::Split {
                cond: self.emitted_value(cond),
                hi: self.emitted_route(hi),
                lo: self.emitted_route(lo),
            },
            RouteKind::End { .. } => RouteKind::End {
                target: target.expect("an end has a target"),
            },
        };
        let values = &self.local.values;
        let outs = &mut self.local.values_out;
        outs.clear();
        if let RouteKind::End { .. } = route.kind {
            outs.extend(
                read.iter()
                    .map(|v| values[v.index()].expect("a value is emitted")),
            );
        }
        // To share the route, it is looked up by what it would write, and
        // written only if no equal route is.
        let id = if self.rules.contains(Rule::ShareRoutes) {
            let hash = hash_of((kind, &binds[..], &outs[..]));
            let p = w.parts();
            let equal = |c: RouteId| {
                p.routes[c.index()].kind == kind
                    && p.bound[p.binds_of(c)] == binds[..]
                    && p.outs[p.outs_of(c)] == outs[..]
            };
            match self.shared_routes.find(hash, equal) {
                Some(c) => c,
                None => {
                    let id = write_route(w, kind, &binds, outs);
                    self.shared_routes.insert(hash, id);
                    id
                }
            }
        } else {
            write_route(w, kind, &binds, outs)
        };
        self.local.binds = binds;
        self.local.read = read;
        self.local.routes[local] = Some(id);
    }

    /// Puts in `read` the input values that input route `r` reads, and
    /// returns where it goes, if it is an end: the condition of a split, or
    /// the values of an end, but for those that a jump carries to
    /// parameters its target drops. A jump to a block dropped by
    /// [`Rule::Forward`] goes where that block goes, carrying the values it
    /// passes on.
    fn resolve(&self, r: RouteId, read: &mut Vec<Value>) -> Option<Target> {
        let input = self.input;
        let outs = &input.outs[input.outs_of(r)];
        read.clear();
        match input.routes[r.index()].kind {
            RouteKind::Split { cond, .. } => {
                read.push(cond);
                None
            }
            RouteKind::End {
                target: Target::Output(i),
            } => {
                read.extend_from_slice(outs);
                Some(Target::Output(i))
            }
            RouteKind::End {
                target: Target::Block(c),
            } => {
                let keep = &self.keep[input.params_of(c)];
                let kept = outs.iter().zip(keep).filter(|&(_, &k)| k);
                read.extend(kept.map(|(&v, _)| v));
                match &self.forward[c.index()] {
                    Some((target, passed)) => {
                        // the values it passes on, picked from those carried
                        // after them, then moved to the front
                        let carried = read.len();
                        for p in &self.forwarded[passed.clone()] {
                            read.push(read[p.index()]);
                        }
                        read.drain(..carried);
                        Some(*target)
                    }
                    None => Some(Target::Block(
                        self.blocks[c.index()].expect("a target is emitted first"),
                    )),
                }
            }
        }
    }

    /// The output value of input value `v`, which is emitted.
    fn emitted_value(&self, v: Value) -> Value {
        self.local.values[v.index()].expect("a value is emitted")
    }

    /// The output route of input route `r`, which is emitted.
    fn emitted_route(&self, r: RouteId) -> RouteId {
        self.local.routes[(r.0 - self.local.first_route) as usize]
            .expect("a child is emitted first")
    }

    /// Emits the node that defines input value `v`, if it is not a
    /// parameter and not emitted yet.
    fn value(&mut self, w: &mut BlockWriter<'_, O>, v: Value) {
        if let Some(k) = v.0.checked_sub(self.local.n_params) {
            self.node(w, self.local.producer[k as usize]);
        }
    }

    /// Emits local node `k` after the nodes it reads, if it is not emitted
    /// yet, and returns its output node.
    fn node(&mut self, w: &mut BlockWriter<'_, O>, k: u32) -> NodeId {
        if let Some(id) = self.local.nodes[k as usize] {
            return id;
        }
        let input = self.input;
        let mut stack = std::mem::take(&mut self.local.stack);
        stack.push((k, false));
        while let Some((k, expanded)) = stack.pop() {
            if self.local.nodes[k as usize].is_some() {
                continue;
            }
            let id = NodeId(self.local.first_node + k);
            let args = &input.args[input.args_of(id)];
            if !expanded {
                stack.push((k, true));
                for &v in args.iter().rev() {
                    if let Some(j) = v.0.checked_sub(self.local.n_params) {
                        let j = self.local.producer[j as usize];
                        if self.local.nodes[j as usize].is_none() {
                            stack.push((j, false));
                        }
                    }
                }
                continue;
            }
            let node = &input.nodes[id.index()];
            let values = &self.local.values;
            let written = &mut self.local.values_out;
            written.clear();
            written.extend(
                args.iter()
                    .map(|v| values[v.index()].expect("an argument is emitted")),
            );
            // To share the node, it is looked up with its operation, and
            // written only if no equal node is.
            let outs = if self.rules.contains(Rule::ShareNodes) && node.op.is_deterministic() {
                let hash = hash_of((&node.op, &written[..]));
                let p = w.parts();
                let equal = |c: NodeOuts| {
                    let n = c.node();
                    p.nodes[n.index()].op == node.op && p.args[p.args_of(n)] == written[..]
                };
                match self.shared_nodes.find(hash, equal) {
                    Some(c) => c,
                    None => {
                        let outs = w.push_node(node.op.clone(), written, node.n_outs);
                        self.shared_nodes.insert(hash, outs);
                        outs
                    }
                }
            } else {
                w.push_node(node.op.clone(), written, node.n_outs)
            };
            self.local.nodes[k as usize] = Some(outs.node());
            let first = self.local.first[k as usize] as usize;
            for (o, v) in outs.values().enumerate() {
                self.local.values[first + o] = Some(v);
            }
        }
        self.local.stack = stack;
        self.local.nodes[k as usize].expect("the node is emitted")
    }
}

/// Writes a route of `kind`, with its binders and, for an end, its values,
/// through `w`, which does not check it, and returns its id.
fn write_route<O: Operation>(
    w: &mut BlockWriter<'_, O>,
    kind: RouteKind,
    binds: &[NodeId],
    outs: &[Value],
) -> RouteId {
    match kind {
        RouteKind::Split { cond, hi, lo } => w.split(binds, cond, hi, lo),
        RouteKind::End { target } => w.end(binds, target, outs),
    }
    .expect("a writer that does not check accepts every route")
}

/// A piece of the [`shape`] of a block.
#[derive(PartialEq, Eq, Hash)]
enum Piece<'a, O: Operation> {
    /// The numbers of parameters, nodes, arguments, routes, binders and
    /// values, so that the pieces of two blocks line up.
    Lengths([usize; 6]),
    Param(&'a O::Gen),
    /// A node's operation, its number of arguments and of outputs.
    Node(&'a O, u32, u32),
    Arg(Value),
    /// A route's number of binders and of values, and its kind, with its
    /// children numbered from the block's first route.
    Route(u32, u32, RouteKind),
    /// A binder, numbered from the block's first node.
    Bound(u32),
    Out(Value),
}

/// Block `b` of `p` as a sequence of pieces that do not depend on where the
/// block is stored: two blocks are equal, but for their position, if and
/// only if their shapes are.
fn shape<O: Operation>(p: &TapeParts<O>, b: BlockId) -> impl Iterator<Item = Piece<'_, O>> {
    let (params, nodes, routes) = (p.params_of(b), p.nodes_of(b), p.routes_of(b));
    let args = span(nodes.clone(), |n| p.args_of(NodeId(n as u32)));
    let bound = span(routes.clone(), |r| p.binds_of(RouteId(r as u32)));
    let outs = span(routes.clone(), |r| p.outs_of(RouteId(r as u32)));
    let lengths = [
        params.len(),
        nodes.len(),
        args.len(),
        routes.len(),
        bound.len(),
        outs.len(),
    ];
    let (first_node, first_route) = (nodes.start as u32, routes.start as u32);
    let relative = move |r: RouteId| RouteId(r.0 - first_route);
    std::iter::once(Piece::Lengths(lengths))
        .chain(p.params[params].iter().map(Piece::Param))
        .chain(
            p.nodes[nodes.clone()]
                .iter()
                .enumerate()
                .map(move |(k, n)| {
                    let args = p.args_of(NodeId(first_node + k as u32));
                    Piece::Node(&n.op, args.len() as u32, n.n_outs)
                }),
        )
        .chain(p.args[args].iter().map(|&v| Piece::Arg(v)))
        .chain(routes.clone().map(move |r| {
            let id = RouteId(r as u32);
            let route = &p.routes[r];
            let kind = match route.kind {
                RouteKind::Split { cond, hi, lo } => RouteKind::Split {
                    cond,
                    hi: relative(hi),
                    lo: relative(lo),
                },
                end => end,
            };
            Piece::Route(
                p.binds_of(id).len() as u32,
                p.outs_of(id).len() as u32,
                kind,
            )
        }))
        .chain(
            p.bound[bound]
                .iter()
                .map(move |n| Piece::Bound(n.0 - first_node)),
        )
        .chain(p.outs[outs].iter().map(|&v| Piece::Out(v)))
}

/// The run of an array that the lists of the owners `owners` cover, given
/// the list of each owner.
fn span(owners: Range<usize>, list: impl Fn(usize) -> Range<usize>) -> Range<usize> {
    if owners.is_empty() {
        let at = if owners.start == 0 {
            0
        } else {
            list(owners.start - 1).end
        };
        return at..at;
    }
    list(owners.start).start..list(owners.end - 1).end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_finds_an_inserted_part() {
        let mut shared = Shared::default();
        shared.insert(7, 'a');
        assert_eq!(shared.find(7, |c| c == 'a'), Some('a'));
        assert_eq!(shared.find(8, |_| true), None);
    }

    #[test]
    fn shared_finds_a_part_among_parts_of_the_same_hash() {
        let mut shared = Shared::default();
        for c in ['a', 'b', 'c'] {
            shared.insert(7, c);
        }
        assert_eq!(shared.find(7, |c| c == 'c'), Some('c'));
        assert_eq!(shared.find(7, |c| c == 'b'), Some('b'));
        assert_eq!(shared.find(7, |c| c == 'd'), None);
    }

    #[test]
    fn shared_finds_nothing_after_clear() {
        let mut shared = Shared::default();
        shared.insert(7, 'a');
        shared.insert(7, 'b');
        shared.clear();
        assert_eq!(shared.find(7, |_| true), None);
    }

    #[test]
    fn hash_of_is_the_same_for_equal_values() {
        assert_eq!(hash_of((1, "a")), hash_of((1, "a")));
        assert_ne!(hash_of((1, "a")), hash_of((2, "a")));
    }
}
