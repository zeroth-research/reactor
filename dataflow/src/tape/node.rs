//! The nodes of a string diagram, and what a tape needs to know about
//! operations.

use base::mono::Boundary;
use std::fmt::Debug;

/// An opaque operation, as seen by a tape.
///
/// A tape does not interpret operations. It needs three facts about them:
///
/// - the **boundary** `M → N` of each one, through [`Boundary`]. Both sides
///   are products (a [`Mono`](base::mono::Mono) each) of sorts, the base
///   types `Gen`, because an operation acts on strings, not on tapes;
/// - whether each one is **deterministic**;
/// - the **boolean sort**, the sort of the conditions of splits. The
///   operations on booleans are as opaque as those on any other sort.
///
/// All operations are assumed to be **total**.
pub trait Operation: Boundary<Gen: Clone + Eq + Debug> {
    /// Whether applying the operation twice to the same arguments always
    /// gives the same results.
    fn is_deterministic(&self) -> bool;

    /// The boolean sort.
    fn boolean() -> Self::Gen;
}

/// A node of a string diagram: an operation on arguments.
///
/// A node reads its arguments, values defined earlier in its block, and
/// defines `n_outs` new values. They follow the values defined before it:
/// the first output of the `k`-th node of a block is the block's parameter
/// count plus the outputs of the nodes before it.
///
/// A node whose operation is not deterministic is a *draw*, for instance
/// the sampling of a distribution. A draw is made where a route *binds* it
/// (see [`Route::binds_end`](super::Route::binds_end)): every use of the
/// node comes after it on every path, and no path makes it twice. Routes on
/// exclusive paths may bind the same node: it is then one draw, made on
/// whichever path is taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node<O> {
    /// The operation.
    pub op: O,
    /// The end of the node's arguments in
    /// [`TapeParts::args`](super::TapeParts::args): node `n` reads
    /// `args[args_end(n − 1) .. args_end(n)]`, from `0` for the first node.
    /// They match the domain of the operation, sort by sort.
    pub args_end: u32,
    /// The number of values the node defines: the length of the codomain of
    /// its operation.
    pub n_outs: u32,
}

impl<O: Operation> Node<O> {
    /// Whether the node is a draw: whether its operation is not
    /// deterministic.
    pub fn is_draw(&self) -> bool {
        !self.op.is_deterministic()
    }
}
