//! The writer: tapes written part by part, in the order they are stored.

use super::check;
use super::{
    Block, BlockId, InputId, Node, NodeId, Operation, OutputId, Route, RouteId, RouteKind, Tape,
    TapeParts, Target, Value,
};
use base::mono::Boundary;
use base::poly::Poly;

/// Writes a tape part by part, in the order the parts are stored.
///
/// Every reference in a tape points backwards: a node reads earlier values,
/// a split continues with earlier routes, and a jump goes to an earlier
/// block. So a tape can be written front to back, each part referring only
/// to parts already written, and the writer keeps the bookkeeping of the
/// arrays: where each list ends, how the values of a block are numbered, and
/// the id of every part, which it returns as the part is written.
///
/// One block is written at a time, through the [`BlockWriter`] that
/// [`block`](Self::block) returns. Each call checks what it can see on its
/// own, and fails without writing anything if the part does not fit: a
/// value of the block, of the right sort, a route of the block, a block
/// written before, a draw of the block. [`finish`](Self::finish) checks the
/// rest, the properties of paths, as [`Tape::new`] does.
///
/// A block can also be taken back: one that is not finished, by dropping
/// its writer, and the last one finished, by [`pop_block`](Self::pop_block).
/// So a block can be written, then compared with the blocks before it, and
/// taken back if an equal one is written already.
///
/// A rewrite of a tape is a copy through a writer: a pass over the blocks
/// of the tape in storage order, writing each, rewritten, to the writer,
/// while mapping the old values and blocks to the new ones. A block is
/// written before every block that jumps to it, so when a jump is copied
/// the new parameters of its target are known.
pub struct TapeWriter<O: Operation> {
    parts: TapeParts<O>,
    /// Whether each part is checked as it is written. A writer that does not
    /// check is for code that writes well-formed tapes by construction.
    checked: bool,
}

impl<O: Operation> TapeWriter<O> {
    /// An empty tape, whose paths end in the summands of `cod`.
    pub fn new(cod: Poly<O::Gen>) -> Self {
        Self {
            parts: TapeParts {
                cod,
                entries: Vec::new(),
                blocks: Vec::new(),
                params: Vec::new(),
                nodes: Vec::new(),
                args: Vec::new(),
                routes: Vec::new(),
                bound: Vec::new(),
                outs: Vec::new(),
            },
            checked: true,
        }
    }

    /// An empty tape, whose paths end in the summands of `cod`, written by
    /// code that writes well-formed tapes by construction: the parts are not
    /// checked as they are written, nor is the tape when it is finished,
    /// but in debug builds.
    pub(super) fn trusted(cod: Poly<O::Gen>) -> Self {
        Self {
            checked: false,
            ..Self::new(cod)
        }
    }

    /// Reserves room for as many parts as `like` has.
    pub(super) fn reserve_for(&mut self, like: &TapeParts<O>) {
        let p = &mut self.parts;
        p.entries.reserve(like.entries.len());
        p.blocks.reserve(like.blocks.len());
        p.params.reserve(like.params.len());
        p.nodes.reserve(like.nodes.len());
        p.args.reserve(like.args.len());
        p.routes.reserve(like.routes.len());
        p.bound.reserve(like.bound.len());
        p.outs.reserve(like.outs.len());
    }

    /// The parts written so far: the blocks finished, and the entries.
    pub fn parts(&self) -> &TapeParts<O> {
        &self.parts
    }

    /// Takes back the last block finished, and returns its id, which the
    /// next block then takes.
    ///
    /// No block jumps to it, since it is the last. Fails if there is no
    /// block, or if the block is an entry.
    pub fn pop_block(&mut self) -> Result<BlockId, String> {
        let p = &mut self.parts;
        let Some(last) = p.blocks.len().checked_sub(1) else {
            return Err("pop_block: there is no block".to_string());
        };
        let id = BlockId(last as u32);
        if p.entries.contains(&id) {
            return Err(format!("pop_block: {id} is an entry"));
        }
        let start = Lengths::before(p, id);
        p.blocks.pop();
        start.truncate(p);
        Ok(id)
    }

    /// Starts the next block, whose parameters have sorts `params`: the
    /// values `v0 … v(k − 1)`.
    ///
    /// The block is written once [`BlockWriter::finish`] is called. A
    /// `BlockWriter` dropped before is taken back, and the next block takes
    /// its place.
    pub fn block(&mut self, params: impl IntoIterator<Item = O::Gen>) -> BlockWriter<'_, O> {
        let p = &mut self.parts;
        let start = Lengths::of(p);
        p.params.extend(params);
        let sorts = self.checked.then(|| p.params[start.params..].to_vec());
        let next = (p.params.len() - start.params) as u32;
        let id = BlockId(p.blocks.len() as u32);
        BlockWriter {
            parts: p,
            id,
            start,
            next,
            sorts,
            finished: false,
        }
    }

    /// Makes block `b` the entry of the next summand of the domain, whose
    /// sorts are then the parameters of `b`, and returns that summand.
    ///
    /// Fails if `b` is not written yet.
    pub fn entry(&mut self, b: BlockId) -> Result<InputId, String> {
        let p = &mut self.parts;
        if b.index() >= p.blocks.len() {
            return Err(format!("entry: {b} is not written yet"));
        }
        p.entries.push(b);
        Ok(InputId(p.entries.len() as u32 - 1))
    }

    /// The tape written so far, checked as [`Tape::new`] does.
    ///
    /// Fails, with a message naming the offending part, if it is not well
    /// formed: a draw not made on every path to a use, or made twice on a
    /// path, or a route its block's root does not reach.
    ///
    /// The arrays of the tape are shrunk to their length.
    pub fn finish(self) -> Result<Tape<O>, String> {
        // A checked writer checked each part as it was written, so only the
        // paths are left to check.
        let checked = self.checked;
        let parts = self.into_parts();
        if checked {
            check::paths(&parts)?;
        }
        Ok(Tape::from_well_formed(parts))
    }

    /// The parts written, with their arrays shrunk to their length.
    pub(super) fn into_parts(self) -> TapeParts<O> {
        let mut p = self.parts;
        p.entries.shrink_to_fit();
        p.blocks.shrink_to_fit();
        p.params.shrink_to_fit();
        p.nodes.shrink_to_fit();
        p.args.shrink_to_fit();
        p.routes.shrink_to_fit();
        p.bound.shrink_to_fit();
        p.outs.shrink_to_fit();
        p
    }
}

/// The lengths of the arrays of a tape, where a block starts.
#[derive(Clone, Copy)]
struct Lengths {
    params: usize,
    nodes: usize,
    args: usize,
    routes: usize,
    bound: usize,
    outs: usize,
}

impl Lengths {
    fn of<O: Operation>(p: &TapeParts<O>) -> Self {
        Self {
            params: p.params.len(),
            nodes: p.nodes.len(),
            args: p.args.len(),
            routes: p.routes.len(),
            bound: p.bound.len(),
            outs: p.outs.len(),
        }
    }

    /// Where block `b` of `p` starts: where the block before it ends.
    fn before<O: Operation>(p: &TapeParts<O>, b: BlockId) -> Self {
        let Some(prev) = b.index().checked_sub(1) else {
            return Self {
                params: 0,
                nodes: 0,
                args: 0,
                routes: 0,
                bound: 0,
                outs: 0,
            };
        };
        let block = p.blocks[prev];
        let (nodes, routes) = (block.nodes_end as usize, block.routes_end as usize);
        let (bound, outs) = match routes.checked_sub(1) {
            Some(r) => (p.routes[r].binds_end, p.routes[r].outs_end),
            None => (0, 0),
        };
        Self {
            params: block.params_end as usize,
            nodes,
            args: nodes.checked_sub(1).map_or(0, |n| p.nodes[n].args_end) as usize,
            routes,
            bound: bound as usize,
            outs: outs as usize,
        }
    }

    /// Cuts the arrays of `p` here, taking back everything written after.
    fn truncate<O: Operation>(&self, p: &mut TapeParts<O>) {
        p.params.truncate(self.params);
        p.nodes.truncate(self.nodes);
        p.args.truncate(self.args);
        p.routes.truncate(self.routes);
        p.bound.truncate(self.bound);
        p.outs.truncate(self.outs);
    }
}

/// A block being written, at the end of a [`TapeWriter`]: its nodes, then
/// its routes, children before parents. The last route written is the
/// root.
pub struct BlockWriter<'w, O: Operation> {
    parts: &'w mut TapeParts<O>,
    id: BlockId,
    /// Where the block's lists start.
    start: Lengths,
    /// The next value of the block.
    next: u32,
    /// The sort of each value written so far, if the writer checks.
    sorts: Option<Vec<O::Gen>>,
    finished: bool,
}

/// The node just written by [`BlockWriter::node`], and the values it
/// defines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeOuts {
    node: NodeId,
    first: u32,
    n: u32,
}

impl NodeOuts {
    /// The node, for a route to bind it if it is a draw.
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// Output `k` of the node.
    ///
    /// # Panics
    /// If the node has no output `k`.
    pub fn value(&self, k: usize) -> Value {
        assert!(k < self.n as usize, "the node has no output {k}");
        Value(self.first + k as u32)
    }

    /// The outputs of the node, in order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = Value> + use<> {
        (self.first..self.first + self.n).map(Value)
    }
}

impl<O: Operation> BlockWriter<'_, O> {
    /// The parts written so far, those of this block included.
    pub(super) fn parts(&self) -> &TapeParts<O> {
        self.parts
    }

    /// The id the block will have.
    pub fn id(&self) -> BlockId {
        self.id
    }

    /// Parameter `k`, the value `vk`.
    ///
    /// # Panics
    /// If the block has no parameter `k`.
    pub fn param(&self, k: usize) -> Value {
        assert!(k < self.n_params(), "the block has no parameter {k}");
        Value(k as u32)
    }

    /// The parameters, in order.
    pub fn params(&self) -> impl ExactSizeIterator<Item = Value> + use<O> {
        (0..self.n_params() as u32).map(Value)
    }

    fn n_params(&self) -> usize {
        self.parts.params.len() - self.start.params
    }

    /// The sort of value `v`, or `None` if it is not written yet.
    pub fn sort(&self, v: Value) -> Option<&O::Gen> {
        self.sorts.as_ref()?.get(v.index())
    }

    /// Writes a node of `op` on `args`, and returns it with its outputs:
    /// the next values of the block.
    ///
    /// Fails if an argument is not a value of the block, or if the sorts of
    /// the arguments are not the domain of `op`.
    pub fn node(&mut self, op: O, args: &[Value]) -> Result<NodeOuts, String> {
        let cod = op.cod();
        if self.sorts.is_some() {
            self.check_node(&op, args)?;
        }
        if let Some(sorts) = &mut self.sorts {
            sorts.extend(cod.iter().cloned());
        }
        Ok(self.write_node(op, args, cod.len() as u32))
    }

    /// Writes a node of `op` on `args`, with `n_outs` outputs, unchecked.
    /// For a writer that does not check only: one that checks would not
    /// know the sorts of the outputs.
    pub(super) fn push_node(&mut self, op: O, args: &[Value], n_outs: u32) -> NodeOuts {
        debug_assert!(self.sorts.is_none(), "push_node on a writer that checks");
        self.write_node(op, args, n_outs)
    }

    /// Writes a node of `op` on `args`, with `n_outs` outputs, unchecked.
    fn write_node(&mut self, op: O, args: &[Value], n_outs: u32) -> NodeOuts {
        let parts = &mut *self.parts;
        parts.args.extend_from_slice(args);
        parts.nodes.push(Node {
            op,
            args_end: parts.args.len() as u32,
            n_outs,
        });
        let first = self.next;
        self.next = first
            .checked_add(n_outs)
            .expect("at most u32::MAX values in a block");
        NodeOuts {
            node: NodeId(parts.nodes.len() as u32 - 1),
            first,
            n: n_outs,
        }
    }

    /// Checks that `args` fit the domain of `op`.
    fn check_node(&self, op: &O, args: &[Value]) -> Result<(), String> {
        let node = NodeId(self.parts.nodes.len() as u32);
        let dom = op.dom();
        if args.len() != dom.len() {
            return Err(format!(
                "{}: {node} has {} arguments, but its operation reads {}",
                self.id,
                args.len(),
                dom.len()
            ));
        }
        for (k, (&v, sort)) in args.iter().zip(dom.iter()).enumerate() {
            match self.sort(v) {
                None => {
                    return Err(format!(
                        "{}: argument {k} of {node} is {v}, which is not written yet",
                        self.id
                    ));
                }
                Some(s) if s != sort => {
                    return Err(format!(
                        "{}: argument {k} of {node} is {v} of sort {s:?}, but its operation reads {sort:?}",
                        self.id
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Writes a split that makes the draws `binds`, then continues with `hi`
    /// if `cond` is true, with `lo` if it is false.
    ///
    /// Fails if a binder is not a draw of the block, or is listed twice, if
    /// `cond` is not a boolean value of the block, or if `hi` or `lo` is not
    /// a route of the block.
    pub fn split(
        &mut self,
        binds: &[NodeId],
        cond: Value,
        hi: RouteId,
        lo: RouteId,
    ) -> Result<RouteId, String> {
        if self.sorts.is_some() {
            self.check_split(binds, cond, hi, lo)?;
        }
        Ok(self.route(binds, RouteKind::Split { cond, hi, lo }))
    }

    fn check_split(
        &self,
        binds: &[NodeId],
        cond: Value,
        hi: RouteId,
        lo: RouteId,
    ) -> Result<(), String> {
        let route = RouteId(self.parts.routes.len() as u32);
        self.check_binds(route, binds)?;
        match self.sort(cond) {
            None => {
                return Err(format!(
                    "{}: the condition of {route} is {cond}, which is not written yet",
                    self.id
                ));
            }
            Some(s) if *s != O::boolean() => {
                return Err(format!(
                    "{}: the condition of {route} is {cond} of sort {s:?}, not a boolean",
                    self.id
                ));
            }
            Some(_) => {}
        }
        for child in [hi, lo] {
            if child.index() < self.start.routes || child.index() >= route.index() {
                return Err(format!(
                    "{}: {route} continues with {child}, which is not a route of the block",
                    self.id
                ));
            }
        }
        Ok(())
    }

    /// Writes an end node that makes the draws `binds`, then carries `outs`
    /// to `target`.
    ///
    /// Fails if a binder is not a draw of the block, or is listed twice, if
    /// a value is not one of the block, if `target` is an output summand the
    /// tape does not have or a block not written before this one, or if the
    /// sorts of `outs` are not those of `target`.
    pub fn end(
        &mut self,
        binds: &[NodeId],
        target: Target,
        outs: &[Value],
    ) -> Result<RouteId, String> {
        if self.sorts.is_some() {
            self.check_end(binds, target, outs)?;
        }
        self.parts.outs.extend_from_slice(outs);
        Ok(self.route(binds, RouteKind::End { target }))
    }

    fn check_end(&self, binds: &[NodeId], target: Target, outs: &[Value]) -> Result<(), String> {
        let route = RouteId(self.parts.routes.len() as u32);
        self.check_binds(route, binds)?;
        let expected: &[O::Gen] = match target {
            Target::Output(OutputId(i)) => match self.parts.cod.as_slice().get(i as usize) {
                Some(m) => m.as_slice(),
                None => {
                    return Err(format!(
                        "{}: {route} ends in output {i}, which the tape does not have",
                        self.id
                    ));
                }
            },
            Target::Block(b) => {
                if b >= self.id {
                    return Err(format!(
                        "{}: {route} jumps to {b}, which is not written before it",
                        self.id
                    ));
                }
                &self.parts.params[self.parts.params_of(b)]
            }
        };
        if outs.len() != expected.len() {
            return Err(format!(
                "{}: {route} carries {} values, but its target reads {}",
                self.id,
                outs.len(),
                expected.len()
            ));
        }
        for (k, (&v, sort)) in outs.iter().zip(expected).enumerate() {
            match self.sort(v) {
                None => {
                    return Err(format!(
                        "{}: value {k} of {route} is {v}, which is not written yet",
                        self.id
                    ));
                }
                Some(s) if s != sort => {
                    return Err(format!(
                        "{}: value {k} of {route} is {v} of sort {s:?}, but its target reads {sort:?}",
                        self.id
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Checks that `binds`, the binders of `route`, are distinct draws of
    /// the block.
    fn check_binds(&self, route: RouteId, binds: &[NodeId]) -> Result<(), String> {
        for (k, &n) in binds.iter().enumerate() {
            if n.index() < self.start.nodes || n.index() >= self.parts.nodes.len() {
                return Err(format!(
                    "{}: {route} binds {n}, which is not a node of the block",
                    self.id
                ));
            }
            if !self.parts.nodes[n.index()].is_draw() {
                return Err(format!(
                    "{}: {route} binds {n}, which is not a draw",
                    self.id
                ));
            }
            if binds[..k].contains(&n) {
                return Err(format!("{}: {route} binds {n} twice", self.id));
            }
        }
        Ok(())
    }

    /// Pushes a route whose values, if any, are already pushed.
    fn route(&mut self, binds: &[NodeId], kind: RouteKind) -> RouteId {
        let parts = &mut *self.parts;
        parts.bound.extend_from_slice(binds);
        parts.routes.push(Route {
            binds_end: parts.bound.len() as u32,
            outs_end: parts.outs.len() as u32,
            kind,
        });
        RouteId(parts.routes.len() as u32 - 1)
    }

    /// Ends the block, as [`finish`](Self::finish) does, without the
    /// parameters that no node or route of the block reads. Returns its id
    /// and, for each parameter, whether it is kept.
    ///
    /// The values of the block are renumbered: the kept parameters keep
    /// their order, and every value after them moves down. Since the block
    /// is finished, no value of it is written again with its old number.
    /// Every route that jumps to the block is written after it, so it can
    /// leave out the values for the dropped parameters.
    ///
    /// Fails, and takes the block back, if no route is written.
    pub fn finish_without_unused_params(mut self) -> Result<(BlockId, Vec<bool>), String> {
        self.check_routes()?;
        let kept = self.drop_unused_params();
        Ok((self.finish()?, kept))
    }

    /// Drops the parameters that no node or route of the block reads, and
    /// returns, for each parameter, whether it is kept.
    fn drop_unused_params(&mut self) -> Vec<bool> {
        let n = self.n_params();
        let s = self.start;
        let p = &mut *self.parts;
        let mut used = vec![false; n];
        let conds = p.routes[s.routes..].iter().filter_map(|r| match r.kind {
            RouteKind::Split { cond, .. } => Some(cond),
            RouteKind::End { .. } => None,
        });
        for v in p.args[s.args..]
            .iter()
            .chain(&p.outs[s.outs..])
            .copied()
            .chain(conds)
        {
            if v.index() < n {
                used[v.index()] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return used;
        }

        let mut renumber = Vec::with_capacity(n);
        let mut kept = 0;
        for &u in &used {
            renumber.push(kept);
            kept += u as u32;
        }
        let dropped = n as u32 - kept;
        let new = |v: &mut Value| {
            *v = if v.index() < n {
                Value(renumber[v.index()])
            } else {
                Value(v.0 - dropped)
            }
        };
        p.args[s.args..].iter_mut().for_each(new);
        p.outs[s.outs..].iter_mut().for_each(new);
        for route in &mut p.routes[s.routes..] {
            if let RouteKind::Split { cond, .. } = &mut route.kind {
                new(cond);
            }
        }
        // the kept parameters move down in order, within this block only
        let mut k = s.params;
        for (j, &u) in used.iter().enumerate() {
            if u {
                p.params.swap(k, s.params + j);
                k += 1;
            }
        }
        p.params.truncate(k);
        used
    }

    /// Fails if no route is written.
    fn check_routes(&self) -> Result<(), String> {
        if self.parts.routes.len() == self.start.routes {
            return Err(format!("{}: the block has no routes", self.id));
        }
        Ok(())
    }

    /// Ends the block, whose root is the last route written, and returns its
    /// id.
    ///
    /// Fails, and takes the block back, if no route is written.
    pub fn finish(mut self) -> Result<BlockId, String> {
        self.check_routes()?;
        let parts = &mut *self.parts;
        parts.blocks.push(Block {
            params_end: parts.params.len() as u32,
            nodes_end: parts.nodes.len() as u32,
            routes_end: parts.routes.len() as u32,
        });
        self.finished = true;
        Ok(self.id)
    }
}

/// A block not finished is taken back: the arrays are cut where it started.
impl<O: Operation> Drop for BlockWriter<'_, O> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.start.truncate(self.parts);
    }
}

impl<O: Operation> Tape<O> {
    /// The tape with every operation `op` replaced by `f(op)`, and nothing
    /// else changed: a copy through a [`TapeWriter`].
    ///
    /// Fails if a new operation does not have the boundary of the old one,
    /// or binds a draw that is no longer one, or if the boolean sort of `P`
    /// is not the one of `O` where a split reads it.
    pub fn map_ops<P>(&self, mut f: impl FnMut(&O) -> P) -> Result<Tape<P>, String>
    where
        P: Operation + Boundary<Gen = O::Gen>,
    {
        let mut w = TapeWriter::new(self.as_parts().cod.clone());
        for block in self.blocks() {
            let mut b = w.block(block.params().iter().cloned());
            // Nodes and routes are copied one for one, so their ids and the
            // values of the block stay the same.
            for n in block.nodes() {
                let op = f(n.op());
                if op.dom() != n.op().dom() || op.cod() != n.op().cod() {
                    return Err(format!(
                        "{}: the new operation of {} has another boundary",
                        block.id(),
                        n.id()
                    ));
                }
                b.node(op, n.args())?;
            }
            for r in block.routes() {
                match r.route().kind {
                    RouteKind::Split { cond, hi, lo } => b.split(r.binds(), cond, hi, lo)?,
                    RouteKind::End { target } => {
                        b.end(r.binds(), target, r.outs().expect("an end has values"))?
                    }
                };
            }
            b.finish()?;
        }
        for &e in &self.as_parts().entries {
            w.entry(e)?;
        }
        w.finish()
    }
}
