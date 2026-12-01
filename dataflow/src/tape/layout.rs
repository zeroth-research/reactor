//! A tape and its raw parts.

use super::check;
use super::ids::list;
use super::view::BlockRef;
use super::{BlockId, InputId, Node, NodeId, Operation, OutputId, Route, RouteId, Value};
use base::mono::Mono;
use base::poly::{Boundary, Poly};
use std::fmt;
use std::ops::Range;

/// One block of a tape: a string diagram and a routing DAG, run on its
/// parameters.
///
/// A block owns a contiguous run of parameter sorts, of nodes (its string
/// diagram) and of routes (its routing DAG), and stores where each ends.
/// Block `b + 1` starts where block `b` ends, and the first block at `0`,
/// so the blocks partition the three arrays.
///
/// A run enters a block either at the start of the tape, if the block is
/// the entry of the input summand, or from an end node of a later block
/// that jumps to it, and reads the end node's values as its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    /// The end of the sorts of the block's parameters in [`TapeParts::params`].
    pub params_end: u32,
    /// The end of the block's string diagram in [`TapeParts::nodes`].
    pub nodes_end: u32,
    /// The end of the block's routing DAG in [`TapeParts::routes`].
    pub routes_end: u32,
}

/// The raw arrays of a [`Tape`], with public fields.
///
/// This is how a tape is put together by hand, and taken apart: fill in a
/// `TapeParts`, then [`Tape::new`] checks that it is well formed. See the
/// [module documentation](super) for the meaning of each field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapeParts<O: Operation> {
    /// The codomain `V₁ ⊕ … ⊕ Vₘ`: every path ends in one of its summands.
    pub cod: Poly<O::Gen>,
    /// The block where a run starts, for each summand `Uⱼ` of the domain, in
    /// order. The domain `U₁ ⊕ … ⊕ Uₙ` is not stored: `Uⱼ` is the product
    /// of the parameters of entry `j`. Several summands may share a block.
    pub entries: Vec<BlockId>,
    /// The blocks, each after the blocks it jumps to.
    pub blocks: Vec<Block>,
    /// The parameter sorts of all blocks, block after block.
    pub params: Vec<O::Gen>,
    /// The nodes of all blocks.
    pub nodes: Vec<Node<O>>,
    /// The arguments of all nodes.
    pub args: Vec<Value>,
    /// The routes of all blocks.
    pub routes: Vec<Route>,
    /// The binders of all routes: the draws made at each route.
    pub bound: Vec<NodeId>,
    /// The values of all end nodes.
    pub outs: Vec<Value>,
}

/// The lists of the parts, as ranges of their arrays. The parts must be
/// well formed, or the ranges may be out of bounds or reversed.
impl<O: Operation> TapeParts<O> {
    /// The parameters of block `b`: a range of `params`.
    pub fn params_of(&self, b: BlockId) -> Range<usize> {
        list(b.index(), |k| self.blocks[k].params_end)
    }

    /// The nodes of block `b`: a range of `nodes`.
    pub fn nodes_of(&self, b: BlockId) -> Range<usize> {
        list(b.index(), |k| self.blocks[k].nodes_end)
    }

    /// The routes of block `b`: a range of `routes`.
    pub fn routes_of(&self, b: BlockId) -> Range<usize> {
        list(b.index(), |k| self.blocks[k].routes_end)
    }

    /// The arguments of node `n`: a range of `args`.
    pub fn args_of(&self, n: NodeId) -> Range<usize> {
        list(n.index(), |k| self.nodes[k].args_end)
    }

    /// The binders of route `r`: a range of `bound`.
    pub fn binds_of(&self, r: RouteId) -> Range<usize> {
        list(r.index(), |k| self.routes[k].binds_end)
    }

    /// The values of route `r`: a range of `outs`, empty for a split.
    pub fn outs_of(&self, r: RouteId) -> Range<usize> {
        list(r.index(), |k| self.routes[k].outs_end)
    }
}

/// A tape `dom → cod`: a well-formed, immutable, flat representation of a
/// program that branches on data and on chance.
///
/// A tape is checked from its [`TapeParts`], which [`Tape::as_parts`]
/// gives back for reading. Its views ([`Tape::entry`], [`Tape::block`] and
/// the like) give each part in its context, with its boundary. See the
/// [module documentation](super).
#[derive(Clone)]
pub struct Tape<O: Operation> {
    parts: TapeParts<O>,
    /// The first value each node defines, in its block, by node id. It is
    /// derived from the parts, so that a view finds a node's values, and
    /// the node that defines a value, without counting the outputs of the
    /// nodes before it.
    first_out: Vec<u32>,
}

impl<O: Operation> Tape<O> {
    /// Checks that `parts` is a well-formed tape, and makes it one.
    ///
    /// The parts are **well formed** when all of the following hold.
    ///
    /// *Lists.* The ends of the lists of each kind (the parameters, nodes
    /// and routes of the blocks, the arguments of the nodes, and the binders
    /// and values of the routes) do not decrease, and the last one is the
    /// length of its array, so the lists partition their arrays. A split has
    /// no values.
    ///
    /// *Blocks.* Every block has at least one route. Every entry is a block.
    ///
    /// *Nodes.* Every argument is a value defined before the node (a
    /// parameter of the block, or an output of an earlier node of the
    /// block). The argument sorts equal the domain of the operation, and
    /// `n_outs` equals the length of its codomain.
    ///
    /// *Routes.* The children of a split are earlier routes of the same
    /// block. Every route of a block is reachable from its root. The
    /// condition of a split is a value of the block of the boolean sort.
    /// An end node's target is an output summand, or a block stored before
    /// the end node's block, and its values match that summand, or the
    /// block's parameters, sort by sort.
    ///
    /// *Binders.* Only draws of the block are bound, and a route binds a
    /// node at most once. On every path from the block's root, no node is
    /// bound twice, a draw is bound after every draw its arguments depend
    /// on, and a split's condition and an end node's values only depend on
    /// draws already made. A draw may be bound by several routes on
    /// exclusive paths, and a draw no path uses need not be bound. A run
    /// passes through a block at most once, since jumps only go to earlier
    /// blocks, so a draw is made at most once per run.
    ///
    /// A block that no entry reaches is allowed.
    ///
    /// Fails, with a message naming the offending part, if `parts` is not
    /// well formed.
    pub fn new(parts: TapeParts<O>) -> Result<Self, String> {
        check::check(&parts)?;
        Ok(Self::from_checked(parts))
    }

    /// Makes `parts`, already known to be well formed, a tape.
    pub(super) fn from_checked(parts: TapeParts<O>) -> Self {
        let mut first_out = Vec::with_capacity(parts.nodes.len());
        for b in 0..parts.blocks.len() as u32 {
            let b = BlockId(b);
            let mut next = parts.params_of(b).len() as u32;
            for node in &parts.nodes[parts.nodes_of(b)] {
                first_out.push(next);
                next += node.n_outs;
            }
        }
        Self { parts, first_out }
    }

    /// The first value each node defines, in its block, by node id.
    pub(super) fn first_outs(&self) -> &[u32] {
        &self.first_out
    }

    /// Makes `parts` a tape, trusting that they are well formed, as the
    /// output of a translation is by construction. Debug builds still check
    /// them, and panic if they are not.
    ///
    /// Every build checks that the arrays fit `u32` indices, which takes
    /// constant time: the translation writes lengths as `u32`, so a longer
    /// array would have wrapped them around. Panics if one does not fit.
    pub(super) fn from_well_formed(parts: TapeParts<O>) -> Self {
        if let Err(e) = check::lengths(&parts) {
            panic!("a tape is too large: {e}");
        }
        if cfg!(debug_assertions)
            && let Err(e) = check::check(&parts)
        {
            panic!("a tape assumed well formed is not: {e}");
        }
        Self::from_checked(parts)
    }

    /// The raw arrays, for reading.
    pub fn as_parts(&self) -> &TapeParts<O> {
        &self.parts
    }

    /// Gives the raw arrays back.
    pub fn into_parts(self) -> TapeParts<O> {
        self.parts
    }

    /// The sorts of input summand `Uⱼ`: the parameters of entry `j`.
    ///
    /// # Panics
    /// If there is no such summand.
    pub fn input(&self, j: InputId) -> &[O::Gen] {
        &self.parts.params[self.parts.params_of(self.entry_id(j))]
    }

    /// The entry block of input summand `j`.
    ///
    /// # Panics
    /// If there is no such summand.
    fn entry_id(&self, j: InputId) -> BlockId {
        let entries = &self.parts.entries;
        assert!(j.index() < entries.len(), "no such input summand");
        entries[j.index()]
    }

    /// The block where a run on input summand `j` starts, as a view.
    ///
    /// # Panics
    /// If there is no such summand.
    pub fn entry(&self, j: InputId) -> BlockRef<'_, O> {
        BlockRef::new(self, self.entry_id(j))
    }

    /// The entry blocks, in the order of the summands of the domain, as
    /// views. A block shared by several summands appears once for each.
    pub fn entries(&self) -> impl ExactSizeIterator<Item = BlockRef<'_, O>> {
        self.parts.entries.iter().map(|&b| BlockRef::new(self, b))
    }

    /// Block `b`, as a view.
    ///
    /// # Panics
    /// If there is no such block.
    pub fn block(&self, b: BlockId) -> BlockRef<'_, O> {
        assert!(b.index() < self.parts.blocks.len(), "no such block");
        BlockRef::new(self, b)
    }

    /// The blocks, in storage order, as views: each after the blocks it
    /// jumps to.
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = BlockRef<'_, O>> {
        (0..self.parts.blocks.len() as u32).map(|b| BlockRef::new(self, BlockId(b)))
    }

    /// The sorts of output summand `Vᵢ`: where the end nodes to output `i`
    /// end.
    ///
    /// # Panics
    /// If there is no such summand.
    pub fn output(&self, i: OutputId) -> &[O::Gen] {
        let cod = self.parts.cod.as_slice();
        assert!(i.index() < cod.len(), "no such output summand");
        cod[i.index()].as_slice()
    }
}

/// The boundary of a tape is `dom → cod`, the parameters of its entries and
/// its output summands. (To borrow single summands instead, use
/// [`Tape::input`] and [`Tape::output`].)
impl<O: Operation> Boundary for Tape<O> {
    type Gen = O::Gen;

    fn dom(&self) -> Poly<O::Gen> {
        (0..self.parts.entries.len() as u32)
            .map(|j| Mono::from_iter(self.input(InputId(j)).iter().cloned()))
            .collect()
    }

    fn cod(&self) -> Poly<O::Gen> {
        self.parts.cod.clone()
    }
}

// The first outputs are derived from the parts, so tapes compare and print
// by their parts alone.

impl<O: Operation> PartialEq for Tape<O>
where
    O: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.parts == other.parts
    }
}

impl<O: Operation + Eq> Eq for Tape<O> {}

impl<O: Operation + fmt::Debug> fmt::Debug for Tape<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tape").field("parts", &self.parts).finish()
    }
}
