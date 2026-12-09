//! Borrowed views of the parts of a tape. Each view knows its context (its
//! tape and block), so it can give its part a boundary: a
//! [`mono::Boundary`] for a node, which acts on strings, and a
//! [`poly::Boundary`] for a block or a route, which may end in any output
//! summand.

use super::{
    Block, BlockId, Node, NodeId, Operation, Route, RouteId, RouteKind, Tape, Target, Value,
};
use base::mono::{self, Mono};
use base::poly::{self, Poly};
use std::fmt;

/// A block of a [`Tape`]: a string diagram and a routing DAG, run on the
/// block's parameters.
///
/// Its boundary is `P → cod`, for the product `P` of its parameters: it
/// may end, possibly through later blocks, in any output summand.
///
/// Like the other views, it is `Copy`, and two views are equal when they
/// show the same part of the same tape.
pub struct BlockRef<'a, O: Operation> {
    tape: &'a Tape<O>,
    id: BlockId,
}

impl<'a, O: Operation> BlockRef<'a, O> {
    pub(super) fn new(tape: &'a Tape<O>, id: BlockId) -> Self {
        Self { tape, id }
    }

    /// The block's id.
    pub fn id(&self) -> BlockId {
        self.id
    }

    /// The block's ends.
    pub fn block(&self) -> &'a Block {
        &self.tape.as_parts().blocks[self.id.index()]
    }

    /// The sorts of the parameters, the values `v0 … v(k − 1)`.
    pub fn params(&self) -> &'a [O::Gen] {
        let parts = self.tape.as_parts();
        &parts.params[parts.params_of(self.id)]
    }

    /// The diagram's nodes, in order, each with the values it defines.
    pub fn nodes(&self) -> impl Iterator<Item = NodeRef<'a, O>> + use<'a, O> {
        let (tape, block) = (self.tape, self.id);
        tape.as_parts()
            .nodes_of(block)
            .map(move |n| NodeRef::new(tape, block, NodeId(n as u32)))
    }

    /// The routes, children before parents. The last one is the root.
    pub fn routes(&self) -> impl Iterator<Item = RouteRef<'a, O>> + use<'a, O> {
        let tape = self.tape;
        let block = self.id;
        tape.as_parts().routes_of(block).map(move |r| RouteRef {
            tape,
            block,
            id: RouteId(r as u32),
        })
    }

    /// Node `n` of the block, with the values it defines.
    ///
    /// # Panics
    /// If `n` is not a node of the block.
    pub fn node(&self, n: NodeId) -> NodeRef<'a, O> {
        let nodes = self.tape.as_parts().nodes_of(self.id);
        assert!(nodes.contains(&n.index()), "no such node in the block");
        NodeRef::new(self.tape, self.id, n)
    }

    /// The node that defines value `v`, or `None` if `v` is a parameter.
    ///
    /// # Panics
    /// If the block has no value `v`.
    pub fn definer(&self, v: Value) -> Option<NodeRef<'a, O>> {
        if v.index() < self.params().len() {
            return None;
        }
        // The first outputs of the nodes do not decrease through the block,
        // so the node that defines `v` is the last one that starts at or
        // before it. A node with no outputs starts where the node after it
        // does, so it is never that last one, unless no node defines `v`.
        let nodes = self.tape.as_parts().nodes_of(self.id);
        let n = self.tape.first_outs()[nodes.clone()].partition_point(|&first| first <= v.0);
        let node = n
            .checked_sub(1)
            .map(|k| NodeRef::new(self.tape, self.id, NodeId((nodes.start + k) as u32)))
            .filter(|node| node.outputs().any(|out| out == v));
        Some(node.expect("no such value in the block"))
    }

    /// The root of the routing DAG, where every run of the block starts.
    pub fn root(&self) -> RouteRef<'a, O> {
        RouteRef {
            tape: self.tape,
            block: self.id,
            id: RouteId(self.block().routes_end - 1),
        }
    }
}

impl<O: Operation> poly::Boundary for BlockRef<'_, O> {
    type Gen = O::Gen;

    fn dom(&self) -> Poly<O::Gen> {
        Poly::from(Mono::from_iter(self.params().iter().cloned()))
    }

    fn cod(&self) -> Poly<O::Gen> {
        poly::Boundary::cod(self.tape)
    }
}

/// A node of a block's string diagram, with the values it defines.
///
/// Its boundary is that of its operation.
pub struct NodeRef<'a, O: Operation> {
    tape: &'a Tape<O>,
    block: BlockId,
    id: NodeId,
}

impl<'a, O: Operation> NodeRef<'a, O> {
    fn new(tape: &'a Tape<O>, block: BlockId, id: NodeId) -> Self {
        Self { tape, block, id }
    }

    /// The node's global id.
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// The node's block.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The node itself.
    pub fn node(&self) -> &'a Node<O> {
        &self.tape.as_parts().nodes[self.id.index()]
    }

    /// The node's operation.
    pub fn op(&self) -> &'a O {
        &self.node().op
    }

    /// Whether the node is a draw: whether its operation is not
    /// deterministic.
    pub fn is_draw(&self) -> bool {
        self.node().is_draw()
    }

    /// The node's arguments: values of its block defined before it.
    pub fn args(&self) -> &'a [Value] {
        let parts = self.tape.as_parts();
        &parts.args[parts.args_of(self.id)]
    }

    /// The values the node defines, in order.
    pub fn outputs(&self) -> impl Iterator<Item = Value> + use<O> {
        let first = self.tape.first_outs()[self.id.index()];
        (first..first + self.node().n_outs).map(Value)
    }
}

impl<O: Operation> mono::Boundary for NodeRef<'_, O> {
    type Gen = O::Gen;

    fn dom(&self) -> Mono<O::Gen> {
        mono::Boundary::dom(self.op())
    }

    fn cod(&self) -> Mono<O::Gen> {
        mono::Boundary::cod(self.op())
    }
}

/// A route of a block's routing DAG.
///
/// Its boundary is that of the part of the tape that starts there, which
/// reads the block's parameters `P`. A split, or an end node that jumps to
/// another block, is `P → cod`: it may still end in any output summand. An
/// end node that leaves the tape in output `i` is `P → Vᵢ`.
pub struct RouteRef<'a, O: Operation> {
    tape: &'a Tape<O>,
    block: BlockId,
    id: RouteId,
}

impl<'a, O: Operation> RouteRef<'a, O> {
    /// The route's global id.
    pub fn id(&self) -> RouteId {
        self.id
    }

    /// The route's block.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The route itself.
    pub fn route(&self) -> &'a Route {
        &self.tape.as_parts().routes[self.id.index()]
    }

    /// The draws made on reaching this route, in order.
    pub fn binds(&self) -> &'a [NodeId] {
        let parts = self.tape.as_parts();
        &parts.bound[parts.binds_of(self.id)]
    }

    /// The target of an end node, or `None` for a split.
    pub fn target(&self) -> Option<Target> {
        self.route().target()
    }

    /// The block a jump continues in, as a view, or `None` for a split or
    /// an end node that leaves the tape.
    pub fn jump(&self) -> Option<BlockRef<'a, O>> {
        match self.target()? {
            Target::Block(b) => Some(BlockRef::new(self.tape, b)),
            Target::Output(_) => None,
        }
    }

    /// The values carried to the target, for an end node, or `None` for a
    /// split.
    pub fn outs(&self) -> Option<&'a [Value]> {
        let parts = self.tape.as_parts();
        match self.route().kind {
            RouteKind::End { .. } => Some(&parts.outs[parts.outs_of(self.id)]),
            RouteKind::Split { .. } => None,
        }
    }

    /// The values the route reads: the condition of a split, or the values
    /// of an end node.
    pub fn uses(&self) -> &'a [Value] {
        let parts = self.tape.as_parts();
        self.route().uses(&parts.outs[parts.outs_of(self.id)])
    }

    /// The children `(hi, lo)` of a split, or `None` for an end node.
    pub fn children(&self) -> Option<(Self, Self)> {
        let (hi, lo) = self.route().children()?;
        let at = |id| RouteRef {
            tape: self.tape,
            block: self.block,
            id,
        };
        Some((at(hi), at(lo)))
    }
}

impl<O: Operation> poly::Boundary for RouteRef<'_, O> {
    type Gen = O::Gen;

    fn dom(&self) -> Poly<O::Gen> {
        poly::Boundary::dom(&self.tape.block(self.block))
    }

    fn cod(&self) -> Poly<O::Gen> {
        match self.route().target() {
            Some(Target::Output(i)) => {
                Poly::from(Mono::from_iter(self.tape.output(i).iter().cloned()))
            }
            Some(Target::Block(_)) | None => poly::Boundary::cod(self.tape),
        }
    }
}

// The views hold a reference and ids, so they are `Copy` whatever the
// operations, and compare by the address of their tape.

impl<O: Operation> Clone for BlockRef<'_, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<O: Operation> Copy for BlockRef<'_, O> {}

impl<O: Operation> PartialEq for BlockRef<'_, O> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.tape, other.tape) && self.id == other.id
    }
}

impl<O: Operation> Eq for BlockRef<'_, O> {}

impl<O: Operation> fmt::Debug for BlockRef<'_, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockRef").field("id", &self.id).finish()
    }
}

impl<O: Operation> Clone for NodeRef<'_, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<O: Operation> Copy for NodeRef<'_, O> {}

impl<O: Operation> PartialEq for NodeRef<'_, O> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.tape, other.tape) && self.id == other.id
    }
}

impl<O: Operation> Eq for NodeRef<'_, O> {}

impl<O: Operation> fmt::Debug for NodeRef<'_, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeRef")
            .field("id", &self.id)
            .field("block", &self.block)
            .finish()
    }
}

impl<O: Operation> Clone for RouteRef<'_, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<O: Operation> Copy for RouteRef<'_, O> {}

impl<O: Operation> PartialEq for RouteRef<'_, O> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.tape, other.tape) && self.id == other.id
    }
}

impl<O: Operation> Eq for RouteRef<'_, O> {}

impl<O: Operation> fmt::Debug for RouteRef<'_, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouteRef")
            .field("id", &self.id)
            .field("block", &self.block)
            .finish()
    }
}
