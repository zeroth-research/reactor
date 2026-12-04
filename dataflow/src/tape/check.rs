//! The well-formedness check of [`Tape::new`](super::Tape::new).
//!
//! It first checks that the lists of the parts (the parameters, nodes and
//! routes of each block, and the arguments, binders and values of each node
//! and route) partition their arrays, so that every list is a valid range of
//! its array from then on.
//!
//! Then each block is checked on its own, in two passes. A forward pass over
//! its nodes computes the sort of every value, and the draws it depends on.
//! A pass over its routes from the root down (in decreasing index, since
//! children come before parents) computes the draws made on every path to
//! each route, and those made on some path to it.

use super::bits::Bits;
use super::{BlockId, NodeId, Operation, RouteId, RouteKind, TapeParts, Target, Value};
use std::fmt::{self, Debug, Display, Formatter};

/// A product of sorts, written as in listings (`R ⊗ D`, or `I` if empty),
/// each sort by its `Debug`, for error messages: the sorts of a tape need
/// not implement `Display`.
pub(super) struct Product<'a, G>(pub(super) &'a [G]);

impl<G: Debug> Display for Product<'_, G> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("I");
        }
        for (k, g) in self.0.iter().enumerate() {
            if k > 0 {
                f.write_str(" ⊗ ")?;
            }
            write!(f, "{g:?}")?;
        }
        Ok(())
    }
}

/// Checks that `p` is well formed: see [`Tape::new`](super::Tape::new).
pub(super) fn check<O: Operation>(p: &TapeParts<O>) -> Result<(), String> {
    lengths(p)?;
    let blocks = &p.blocks;
    ends(
        "b",
        "parameters",
        blocks.iter().map(|b| b.params_end),
        p.params.len(),
    )?;
    ends(
        "b",
        "nodes",
        blocks.iter().map(|b| b.nodes_end),
        p.nodes.len(),
    )?;
    ends(
        "b",
        "routes",
        blocks.iter().map(|b| b.routes_end),
        p.routes.len(),
    )?;
    ends(
        "n",
        "arguments",
        p.nodes.iter().map(|n| n.args_end),
        p.args.len(),
    )?;
    ends(
        "r",
        "binders",
        p.routes.iter().map(|r| r.binds_end),
        p.bound.len(),
    )?;
    ends(
        "r",
        "values",
        p.routes.iter().map(|r| r.outs_end),
        p.outs.len(),
    )?;

    for (j, &b) in p.entries.iter().enumerate() {
        if b.index() >= p.blocks.len() {
            return Err(format!("entry {j}: there is no block {b}"));
        }
    }
    for b in 0..p.blocks.len() {
        let id = BlockId(b as u32);
        if p.routes_of(id).is_empty() {
            return Err(format!("{id} has no routes"));
        }
        let block = BlockCheck::nodes(p, id, true)?;
        block.routes()?;
        block.paths()?;
    }
    Ok(())
}

/// Checks the paths of `p`, whose parts are known to be well formed on
/// their own, as the parts a checking writer writes are: every route is
/// reached, and every path makes each draw at most once and before it is
/// used. The sorts are not checked.
pub(super) fn paths<O: Operation>(p: &TapeParts<O>) -> Result<(), String> {
    lengths(p)?;
    for b in 0..p.blocks.len() {
        BlockCheck::nodes(p, BlockId(b as u32), false)?.paths()?;
    }
    Ok(())
}

/// Checks that every array of `p` is short enough for its positions to be
/// `u32` indices.
pub(super) fn lengths<O: Operation>(p: &TapeParts<O>) -> Result<(), String> {
    let arrays = [
        ("entries", p.entries.len()),
        ("blocks", p.blocks.len()),
        ("params", p.params.len()),
        ("nodes", p.nodes.len()),
        ("args", p.args.len()),
        ("routes", p.routes.len()),
        ("bound", p.bound.len()),
        ("outs", p.outs.len()),
    ];
    if let Some((name, len)) = arrays.iter().find(|(_, len)| *len > u32::MAX as usize) {
        return Err(format!(
            "{name} has {len} elements, more than u32 indices can address"
        ));
    }
    Ok(())
}

/// Checks the `ends` of the lists of `what` of the owners `prefix0`,
/// `prefix1`, …: each list ends at or after the end of the one before it,
/// and the last ends at `len`, the length of their array, so that the lists
/// partition the array.
fn ends(
    prefix: &str,
    what: &str,
    ends: impl Iterator<Item = u32>,
    len: usize,
) -> Result<(), String> {
    let mut at = 0;
    for (k, end) in ends.enumerate() {
        let end = end as usize;
        if end < at {
            return Err(format!(
                "{prefix}{k}: its {what} end at {end}, before they start at {at}"
            ));
        }
        at = end;
    }
    if at != len {
        return Err(format!(
            "the {what} end at {at}, but there are {len} of them"
        ));
    }
    Ok(())
}

/// The draws made on the paths to a route, by their number in the block: on
/// every path, and on some path.
#[derive(Clone, Default)]
struct Made {
    every: Bits,
    some: Bits,
}

impl Made {
    /// Adds the paths of `other`.
    fn merge(&mut self, other: &Made) {
        self.every.intersect_with(&other.every);
        self.some.union_with(&other.some);
    }
}

/// What the pass over the nodes learns about one block. Draws are numbered
/// in the order of their nodes in the block, so a set of draws takes space
/// for the draws of the block only, however many nodes it has.
struct BlockCheck<'a, O: Operation> {
    parts: &'a TapeParts<O>,
    id: BlockId,
    /// The global id of the block's first node.
    first_node: usize,
    /// Whether the sorts are checked.
    check_sorts: bool,
    /// The sort of each value of the block, if the sorts are checked.
    sorts: Vec<O::Gen>,
    /// The number of each node of the block that is a draw.
    draw_of: Vec<Option<usize>>,
    /// The draws each value depends on.
    deps: Vec<Bits>,
    /// The draws the arguments of each draw depend on.
    arg_deps: Vec<Bits>,
}

impl<'a, O: Operation> BlockCheck<'a, O> {
    /// Checks the nodes of block `id`, and their sorts if `check_sorts`.
    fn nodes(parts: &'a TapeParts<O>, id: BlockId, check_sorts: bool) -> Result<Self, String> {
        let params = &parts.params[parts.params_of(id)];
        let nodes = parts.nodes_of(id);
        let mut block = Self {
            parts,
            id,
            first_node: nodes.start,
            check_sorts,
            sorts: if check_sorts {
                params.to_vec()
            } else {
                Vec::new()
            },
            draw_of: Vec::with_capacity(nodes.len()),
            deps: vec![Bits::default(); params.len()],
            arg_deps: Vec::new(),
        };
        for n in nodes {
            block.node(NodeId(n as u32))?;
        }
        Ok(block)
    }

    /// Checks node `id`, then records the sorts of the values it defines and
    /// the draws they depend on.
    fn node(&mut self, id: NodeId) -> Result<(), String> {
        let node = &self.parts.nodes[id.index()];
        let args = &self.parts.args[self.parts.args_of(id)];
        // there is one list of dependencies for each value defined so far
        if let Some(a) = args.iter().find(|a| a.index() >= self.deps.len()) {
            return Err(format!("{id}: argument {a} is not defined before the node"));
        }
        if self.check_sorts {
            let dom = node.op.dom();
            if !args.iter().map(|a| &self.sorts[a.index()]).eq(dom.iter()) {
                let sorts: Vec<&O::Gen> = args.iter().map(|a| &self.sorts[a.index()]).collect();
                return Err(format!(
                    "{id}: the arguments have sorts {}, but the node reads {}",
                    Product(&sorts),
                    Product(dom.as_slice())
                ));
            }
            let cod = node.op.cod();
            if node.n_outs as usize != cod.len() {
                return Err(format!(
                    "{id}: n_outs is {}, but the node writes {}",
                    node.n_outs,
                    Product(cod.as_slice())
                ));
            }
            self.sorts.extend(cod);
        }
        let mut deps = Bits::default();
        for a in args {
            deps.union_with(&self.deps[a.index()]);
        }
        if node.is_draw() {
            let k = self.arg_deps.len();
            self.arg_deps.push(deps.clone());
            self.draw_of.push(Some(k));
            deps.insert(k);
        } else {
            self.draw_of.push(None);
        }
        for _ in 0..node.n_outs {
            self.deps.push(deps.clone());
        }
        Ok(())
    }

    /// The sort of `v`, or an error, about `what()`, if `v` is not a value
    /// of the block.
    fn sort(&self, v: Value, what: impl FnOnce() -> String) -> Result<&O::Gen, String> {
        self.sorts
            .get(v.index())
            .ok_or_else(|| format!("{}: {v} is not a value of {}", what(), self.id))
    }

    /// The number of draw `n`, bound by route `id`, or an error if `n` is
    /// not a draw of the block.
    fn draw(&self, id: RouteId, n: NodeId) -> Result<usize, String> {
        let k = n.index().checked_sub(self.first_node);
        match k.and_then(|k| self.draw_of.get(k).copied().flatten()) {
            Some(k) => Ok(k),
            None => Err(format!(
                "{id}: binds {n}, which is not a draw of {}",
                self.id
            )),
        }
    }

    /// Checks each route of the block on its own: its binders, and its
    /// condition and children, or its target and values.
    fn routes(&self) -> Result<(), String> {
        let p = self.parts;
        let range = p.routes_of(self.id);
        for d in range.clone() {
            let id = RouteId(d as u32);
            let mut here = Bits::default();
            for &n in &p.bound[p.binds_of(id)] {
                let k = self.draw(id, n)?;
                if here.contains(k) {
                    return Err(format!("{id} binds {n} twice"));
                }
                here.insert(k);
            }
            let outs = &p.outs[p.outs_of(id)];
            match p.routes[d].kind {
                RouteKind::Split { cond, hi, lo } => {
                    if !outs.is_empty() {
                        return Err(format!("{id}: a split has values"));
                    }
                    let sort = self.sort(cond, || format!("{id}: condition"))?;
                    if *sort != O::boolean() {
                        return Err(format!(
                            "{id}: condition {cond} has sort {sort:?}, not the boolean sort"
                        ));
                    }
                    for child in [hi, lo] {
                        if child.index() < range.start || child.index() >= d {
                            return Err(format!(
                                "{id}: child {child} is not an earlier route of {}",
                                self.id
                            ));
                        }
                    }
                }
                RouteKind::End { target } => {
                    let expected: &[O::Gen] = match target {
                        Target::Output(output) => p
                            .cod
                            .as_slice()
                            .get(output.index())
                            .ok_or_else(|| {
                                format!("{id}: there is no output summand {}", output.0)
                            })?
                            .as_slice(),
                        Target::Block(c) => {
                            if c >= self.id {
                                return Err(format!(
                                    "{id}: {c} is not a block stored before {}",
                                    self.id
                                ));
                            }
                            &p.params[p.params_of(c)]
                        }
                    };
                    for &v in outs {
                        self.sort(v, || format!("{id}: value"))?;
                    }
                    if !outs.iter().map(|v| &self.sorts[v.index()]).eq(expected) {
                        let sorts: Vec<&O::Gen> =
                            outs.iter().map(|v| &self.sorts[v.index()]).collect();
                        let what = match target {
                            Target::Output(output) => format!("output {} is", output.0),
                            Target::Block(c) => format!("{c} reads"),
                        };
                        return Err(format!(
                            "{id}: the values have sorts {}, but {what} {}",
                            Product(&sorts),
                            Product(expected)
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Checks the routes of the block from the root down: every route is
    /// reached, and every path makes each draw at most once and before it
    /// is used.
    fn paths(&self) -> Result<(), String> {
        let p = self.parts;
        let range = p.routes_of(self.id);
        // the draws made on the paths to each route, once a parent reaches it
        let mut made: Vec<Option<Made>> = vec![None; range.len()];
        made[range.len() - 1] = Some(Made::default());
        for d in range.clone().rev() {
            let id = RouteId(d as u32);
            let mut here = made[d - range.start]
                .take()
                .ok_or_else(|| format!("{id} is not reachable from the root of its block"))?;
            for &n in &p.bound[p.binds_of(id)] {
                let k = self.draw(id, n)?;
                if here.some.contains(k) {
                    return Err(format!("{id}: {n} is drawn twice on a path"));
                }
                if !self.arg_deps[k].is_subset(&here.every) {
                    return Err(format!(
                        "{id}: {n} is drawn before a draw its arguments depend on"
                    ));
                }
                here.every.insert(k);
                here.some.insert(k);
            }
            let route = &p.routes[d];
            for &v in route.uses(&p.outs[p.outs_of(id)]) {
                if !self.deps[v.index()].is_subset(&here.every) {
                    return Err(format!(
                        "{id}: {v} depends on a draw not made on every path"
                    ));
                }
            }
            if let Some((hi, lo)) = route.children() {
                for child in [hi, lo] {
                    match &mut made[child.index() - range.start] {
                        Some(other) => other.merge(&here),
                        slot @ None => *slot = Some(here.clone()),
                    }
                }
            }
        }
        Ok(())
    }
}
