//! The `u32` indices of a tape: values, input and output summands, nodes,
//! routes and blocks.

use std::fmt;
use std::ops::Range;

/// A value in the string diagram of one block: a string.
///
/// Values are numbered **per block**, by position. In a block with `k`
/// parameters, the values `0 … k − 1` are the parameters, in order. Then
/// come the outputs of the block's nodes, in node order (a node with
/// `n_outs` outputs defines that many consecutive values). So the same
/// `Value` means different things in different blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

/// A summand `Uⱼ` of the domain of a tape, by position: the input summand
/// `j`, which entry `j` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InputId(pub u32);

/// A summand `Vᵢ` of the codomain of a tape, by position: the output summand
/// `i`, where end nodes to output `i` leave the tape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputId(pub u32);

/// A node of a tape: an index into [`TapeParts::nodes`](super::TapeParts::nodes).
///
/// Node ids are **global**: the nodes of all blocks are stored in one
/// array, each block owning a contiguous run of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// A route of a tape: an index into
/// [`TapeParts::routes`](super::TapeParts::routes).
///
/// Route ids are **global**, like [`NodeId`]s. A route may only refer to
/// routes of its own block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouteId(pub u32);

/// A block of a tape: an index into
/// [`TapeParts::blocks`](super::TapeParts::blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

impl Value {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

impl InputId {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl OutputId {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl NodeId {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

impl RouteId {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for RouteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "r{}", self.0)
    }
}

impl BlockId {
    /// The index, for indexing a slice.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

/// The `k`-th list of an array split into consecutive lists, the `i`-th
/// ending at `end(i)`: it starts where the list before it ends, or at `0`
/// for the first list.
pub(super) fn list(k: usize, end: impl Fn(usize) -> u32) -> Range<usize> {
    let start = if k == 0 { 0 } else { end(k - 1) };
    start as usize..end(k) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_list_starts_at_zero() {
        let ends = [2, 5];
        assert_eq!(list(0, |i| ends[i]), 0..2);
    }

    #[test]
    fn a_list_starts_where_the_one_before_ends() {
        let ends = [2, 5];
        assert_eq!(list(1, |i| ends[i]), 2..5);
    }

    #[test]
    fn an_empty_list_takes_no_room() {
        let ends = [2, 2, 5];
        assert_eq!(list(1, |i| ends[i]), 2..2);
        assert_eq!(list(2, |i| ends[i]), 2..5);
    }
}
