//! The routes of a block: splits on booleans, and end nodes.

use super::{BlockId, OutputId, RouteId, Value};

/// Where an end node goes: out of the tape, or on to another block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// Leave the tape in output summand `Vᵢ`.
    Output(OutputId),
    /// Continue in this block, which is stored before the end node's block,
    /// with the end node's values as its parameters: a **jump**. This is
    /// how paths join without being copied.
    Block(BlockId),
}

/// A node of a block's routing DAG.
///
/// A run of a block starts at its root (its last route) and repeats two
/// steps until it reaches an end node:
///
/// 1. it draws the non-deterministic nodes the route binds, in order;
/// 2. at a [`Split`](RouteKind::Split), it moves to `hi` or `lo`. At an
///    [`End`](RouteKind::End), it leaves the block with the route's values:
///    out of the tape, or into the block its target names.
///
/// Children are always stored before their parents and in the same block,
/// so the DAG is acyclic and every path ends at an end node. A route may
/// have several parents.
///
/// The binders and the values of a route are lists of
/// [`TapeParts::bound`](super::TapeParts::bound) and
/// [`TapeParts::outs`](super::TapeParts::outs). Each list ends where the
/// next route's list starts: route `r` owns
/// `bound[binds_end(r − 1) .. binds_end(r)]`, from `0` for the first route,
/// and the same for its values. A split has no values, so its `outs_end` is
/// that of the route before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Route {
    /// The end of the route's binders, the draws made on reaching it, in
    /// [`TapeParts::bound`](super::TapeParts::bound).
    pub binds_end: u32,
    /// The end of the route's values in
    /// [`TapeParts::outs`](super::TapeParts::outs).
    pub outs_end: u32,
    /// What the route does after its draws.
    pub kind: RouteKind,
}

/// What a route does after its draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RouteKind {
    /// Continue with `hi` if `cond` is true, with `lo` if it is false: the
    /// tape splits in two, as with the `case` primitive.
    Split {
        /// The value tested: any value of the block of the boolean sort.
        cond: Value,
        /// Where to continue if `cond` is true. It is stored before this
        /// route.
        hi: RouteId,
        /// Where to continue if `cond` is false. It is stored before this
        /// route.
        lo: RouteId,
    },
    /// Leave the block, carrying the route's values to `target`: an output
    /// summand `Vᵢ` of the tape, or a block, which then reads them as its
    /// parameters. There is one value per sort of the output summand or per
    /// parameter of the block, in order. A value may appear several times
    /// (a copy). A value of the block that no end node, split or node uses
    /// is discarded.
    End {
        /// Where the path goes.
        target: Target,
    },
}

impl Route {
    /// The children `(hi, lo)` of a split, or `None` for an end node.
    pub fn children(&self) -> Option<(RouteId, RouteId)> {
        match self.kind {
            RouteKind::Split { hi, lo, .. } => Some((hi, lo)),
            RouteKind::End { .. } => None,
        }
    }

    /// The target of an end node, or `None` for a split.
    pub fn target(&self) -> Option<Target> {
        match self.kind {
            RouteKind::End { target } => Some(target),
            RouteKind::Split { .. } => None,
        }
    }

    /// Whether the route is a jump: an end node that continues in another
    /// block, rather than leaving the tape.
    pub fn is_jump(&self) -> bool {
        matches!(self.target(), Some(Target::Block(_)))
    }

    /// The values the route reads, given its values `outs`: the condition
    /// of a split, or the values of an end node.
    pub(super) fn uses<'a>(&'a self, outs: &'a [Value]) -> &'a [Value] {
        match &self.kind {
            RouteKind::Split { cond, .. } => std::slice::from_ref(cond),
            RouteKind::End { .. } => outs,
        }
    }
}
