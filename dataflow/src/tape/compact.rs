//! Compaction: one pass that rewrites a tape in its canonical numbering,
//! applying a selection of rules, and the fixpoints of that pass.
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
//! one block to the next, so a pass takes time linear in the size of the
//! tape.

use super::bits::Bits;
use super::write::{BlockWriter, TapeWriter};
use super::{BlockId, NodeId, Operation, RouteId, RouteKind, Tape, TapeParts, Target, Value};
use std::fmt;
use std::hash::Hash;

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
    /// reads that draw.
    ///
    /// Dropping an unused draw keeps the meaning because operations are
    /// total: every outcome of the draw continues the same way, and the
    /// probabilities of its outcomes add up to one.
    PruneNodes,
}

impl Rule {
    /// Every rule.
    pub const ALL: [Rule; 2] = [Rule::PruneBlocks, Rule::PruneNodes];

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

impl<O: Operation + Clone + Eq + Hash> Tape<O> {
    /// The tape compacted with every rule, until a pass changes nothing.
    pub fn compact(&self) -> Tape<O> {
        self.compact_with(Rules::ALL)
    }

    /// The tape compacted with `rules`, until a pass changes nothing.
    pub fn compact_with(&self, rules: Rules) -> Tape<O> {
        let Some(mut tape) = self.compact_step(rules) else {
            return self.clone();
        };
        while let Some(next) = tape.compact_step(rules) {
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

/// The output of one pass of `rules` over the well-formed tape `input`.
fn pass<O: Operation + Clone>(input: &TapeParts<O>, rules: Rules) -> TapeParts<O> {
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
        local: Local::default(),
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
    local: Local,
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
    /// The output values of the route or node being emitted.
    values_out: Vec<Value>,
}

impl Local {
    /// The number of draw `n` of the input block, with [`Rule::PruneNodes`].
    fn draw(&self, n: NodeId) -> usize {
        self.draw_of[(n.0 - self.first_node) as usize] as usize
    }
}

impl<O: Operation + Clone> Emit<'_, O> {
    /// Emits input block `b` at the end of `writer`.
    fn block(&mut self, writer: &mut TapeWriter<O>, b: BlockId) {
        let input = self.input;
        let params = input.params_of(b);
        let nodes = input.nodes_of(b);
        let routes = input.routes_of(b);
        let mut w = writer.block(input.params[params.clone()].iter().cloned());
        self.prepare(b);

        for &r in &self.post[routes.clone()] {
            self.route(&mut w, r);
        }
        if !self.rules.contains(Rule::PruneNodes) {
            for k in 0..nodes.len() as u32 {
                self.node(&mut w, k);
            }
        }

        self.blocks[b.index()] = Some(w.finish().expect("every block has a route"));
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
        let read = &input.outs[input.outs_of(r)];
        self.need(r, route.uses(read));
        for &v in route.uses(read) {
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
            RouteKind::End { target } => RouteKind::End {
                target: match target {
                    Target::Output(i) => Target::Output(i),
                    Target::Block(c) => {
                        Target::Block(self.blocks[c.index()].expect("a target is emitted first"))
                    }
                },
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
        let id = write_route(w, kind, &binds, outs);
        self.local.binds = binds;
        self.local.routes[local] = Some(id);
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
            let outs = w.push_node(node.op.clone(), written, node.n_outs);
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
