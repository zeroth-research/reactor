//! String diagrams, stored as hypergraphs.
//!
//! A [`StringDiagram`] is a [`Hypergraph`] with a list of input vertices and a
//! list of output vertices. Each vertex is a value, labelled by its sort. Each
//! hyperedge applies the operation it is labelled with to the values of its
//! sources, and produces the values of its targets.
//!
//! # Invariants
//!
//! - **Typed**: the sources and targets of a hyperedge labelled `op` have the
//!   sorts of `op.dom()` and `op.cod()`, in order (see [`mono::Boundary`]).
//! - **One producer**: every vertex is either an input or a target of one
//!   hyperedge, exactly once.
//! - **In order**: a hyperedge reads only inputs and targets of earlier
//!   hyperedges, so a diagram runs by visiting its hyperedges in order.
//!
//! The vertices may be numbered in any order. An output may repeat, which
//! copies a value; a vertex that is no output and that no hyperedge reads is
//! discarded; an input may be an output.
//!
//! Outside the crate, a diagram is built only from the basic diagrams and the
//! combinators, which keep the invariants. Inside it,
//! [`new`](StringDiagram::new) also builds one from its parts, and checks
//! them.
//!
//! # Equality
//!
//! Two diagrams are equal when they differ only in the numbering of their
//! vertices: when their [canonical forms](StringDiagram::canonicalize) have
//! the same parts.

use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem;

use base::mono::{self, Mono};

use crate::hypergraph::{Edge, Hypergraph, Vertex};

/// A string diagram: operations of type `O` applied to values whose sorts
/// are of type `S`.
///
/// Each operation reads values given to the diagram or produced by earlier
/// operations, and the diagram gives back some of its values, in order. A
/// value may be read or given back any number of times, or never.
///
/// # Meaning
///
/// String diagrams are the morphisms of the free *gs-monoidal* category over
/// the operations: symmetric monoidal, with every sort copied and discarded
/// freely, and no further law (Fritz and Liang, *Free gs-monoidal categories
/// and free Markov categories*, 2023). Nothing is assumed of the operations:
/// an operation whose results are read twice is applied once, and one whose
/// results are never read stays.
///
/// # Equality
///
/// Two diagrams are equal when they apply the same operations, in the same
/// order, to the same values, and give back the same values. Operations are
/// compared in order, so diagrams that differ only in the order of
/// independent operations are not equal. Comparing and hashing take linear
/// time.
///
/// # Building
///
/// A diagram is built only from these, which keep it well formed:
///
/// - [`identity`](Self::identity), [`wiring`](Self::wiring) and
///   [`operation`](Self::operation) build the basic diagrams;
/// - [`compose`](Self::compose), [`try_compose`](Self::try_compose) and
///   [`tensor`](Self::tensor) combine diagrams in sequence and in parallel;
/// - [`copy`](Self::copy), [`discard`](Self::discard),
///   [`swap`](Self::swap) and [`whisker`](Self::whisker) are shorthands for
///   common wirings and tensors.
#[derive(Clone, Debug)]
pub struct StringDiagram<S, O> {
    /// The values, labelled by their sorts, and the operations applied to
    /// them.
    hypergraph: Hypergraph<S, O>,
    /// The vertices the diagram is given, in order: distinct, and produced
    /// by no hyperedge.
    inputs: Vec<Vertex>,
    /// The vertices the diagram gives back, in order.
    outputs: Vec<Vertex>,
}

/// What the crate alone may do: build a diagram from its parts, read
/// them, and number them canonically.
#[allow(
    dead_code,
    reason = "the parts of a diagram, for the rest of the crate; not every item has a user besides the tests"
)]
impl<S, O> StringDiagram<S, O> {
    /// The diagram of `hypergraph` with the vertices `inputs` and `outputs`,
    /// if they satisfy the [invariants](self#invariants).
    ///
    /// # Errors
    ///
    /// Returns the parts, unchanged, with the first [`Violation`] found: in
    /// the inputs and outputs, then in each hyperedge in order, then among
    /// the vertices left.
    pub(crate) fn new(
        hypergraph: Hypergraph<S, O>,
        inputs: impl IntoIterator<Item = Vertex>,
        outputs: impl IntoIterator<Item = Vertex>,
    ) -> Result<Self, NotADiagram<S, O>>
    where
        O: mono::Boundary<Gen = S>,
        S: PartialEq,
    {
        let inputs: Vec<Vertex> = inputs.into_iter().collect();
        let outputs: Vec<Vertex> = outputs.into_iter().collect();
        if let Err(violation) = check(&hypergraph, &inputs, &outputs) {
            return Err(NotADiagram {
                hypergraph,
                inputs,
                outputs,
                violation,
            });
        }
        Ok(Self {
            hypergraph,
            inputs,
            outputs,
        })
    }

    /// The hypergraph of values and operations.
    pub(crate) fn hypergraph(&self) -> &Hypergraph<S, O> {
        &self.hypergraph
    }

    /// The input vertices, in order.
    pub(crate) fn inputs(&self) -> &[Vertex] {
        &self.inputs
    }

    /// The output vertices, in order.
    pub(crate) fn outputs(&self) -> &[Vertex] {
        &self.outputs
    }

    /// The same diagram with its vertices numbered canonically: the inputs
    /// are `0..m`, in order, and the targets of each hyperedge follow, in
    /// order. Hyperedges keep their numbers.
    ///
    /// The result is equal to `self`. Two diagrams are equal exactly when
    /// their canonical forms have the same hypergraph, inputs and outputs.
    #[must_use = "the diagram numbered canonically is returned, and this one consumed"]
    pub(crate) fn canonicalize(self) -> Self {
        let map = self.canonical_numbers();
        let outputs = self.outputs.iter().map(|v| map[v.0]).collect();
        let inputs = (0..self.inputs.len()).map(Vertex).collect();
        Self {
            hypergraph: self.hypergraph.renumber_vertices(map),
            inputs,
            outputs,
        }
    }
}

impl<S, O> StringDiagram<S, O> {
    /// The identity on `sorts`: each input is given back at its position.
    pub fn identity(sorts: impl IntoIterator<Item = S>) -> Self {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(sorts);
        Self {
            hypergraph,
            outputs: inputs.clone(),
            inputs,
        }
    }

    /// The diagram from `dom` that gives back its input at position
    /// `outputs[k]` as output `k`, and applies no operation.
    ///
    /// An input may be given back several times or never, so identities,
    /// copies, discards and permutations are all wirings.
    ///
    /// # Panics
    ///
    /// If a position of `outputs` is not a position of `dom`.
    #[track_caller]
    pub fn wiring(
        dom: impl IntoIterator<Item = S>,
        outputs: impl IntoIterator<Item = usize>,
    ) -> Self {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(dom);
        let m = inputs.len();
        let outputs: Vec<Vertex> = outputs.into_iter().map(Vertex).collect();
        for v in &outputs {
            assert!(
                v.0 < m,
                "position {} is out of range: the domain has {m} sorts",
                v.0
            );
        }
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }

    /// The diagram of `op` alone, from `op.dom()` to `op.cod()`.
    pub fn operation(op: O) -> Self
    where
        O: mono::Boundary<Gen = S>,
    {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(op.dom());
        let outputs = hypergraph.add_vertices(op.cod());
        hypergraph.add_edge(op, inputs.iter().copied(), outputs.iter().copied());
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }
}

impl<S, O> StringDiagram<S, O> {
    /// The canonical number of each vertex, indexed by its number.
    fn canonical_numbers(&self) -> Vec<Vertex> {
        let h = &self.hypergraph;
        // Every vertex is produced exactly once, so each slot is set once.
        let mut map = vec![Vertex(0); h.vertex_count()];
        let produced = self
            .inputs
            .iter()
            .chain(h.edges().flat_map(|e| h.targets(e)));
        for (k, v) in produced.enumerate() {
            map[v.0] = Vertex(k);
        }
        map
    }
}

/// Equal up to the numbering of the vertices.
impl<S: PartialEq, O: PartialEq> PartialEq for StringDiagram<S, O> {
    fn eq(&self, other: &Self) -> bool {
        let (h, k) = (&self.hypergraph, &other.hypergraph);
        if h.vertex_count() != k.vertex_count()
            || h.edge_count() != k.edge_count()
            || self.inputs.len() != other.inputs.len()
            || self.outputs.len() != other.outputs.len()
        {
            return false;
        }
        let (f, g) = (self.canonical_numbers(), other.canonical_numbers());
        let same_numbers = |a: &[Vertex], b: &[Vertex]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| f[x.0] == g[y.0])
        };
        let same_sorts = |a: &[Vertex], b: &[Vertex]| {
            a.iter()
                .zip(b)
                .all(|(&x, &y)| h.vertex_label(x) == k.vertex_label(y))
        };
        // Every vertex is an input or a target, so this compares the sorts of
        // all of them.
        same_sorts(&self.inputs, &other.inputs)
            && h.edges().zip(k.edges()).all(|(d, e)| {
                h.edge_label(d) == k.edge_label(e)
                    && same_numbers(h.sources(d), k.sources(e))
                    && same_numbers(h.targets(d), k.targets(e))
                    && same_sorts(h.targets(d), k.targets(e))
            })
            && same_numbers(&self.outputs, &other.outputs)
    }
}

impl<S: Eq, O: Eq> Eq for StringDiagram<S, O> {}

/// Agrees with equality.
impl<S: Hash, O: Hash> Hash for StringDiagram<S, O> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let h = &self.hypergraph;
        let f = self.canonical_numbers();
        let hash_numbers = |vertices: &[Vertex], state: &mut H| {
            vertices.len().hash(state);
            for v in vertices {
                f[v.0].hash(state);
            }
        };
        let hash_sorts = |vertices: &[Vertex], state: &mut H| {
            vertices.len().hash(state);
            for &v in vertices {
                h.vertex_label(v).hash(state);
            }
        };
        hash_sorts(&self.inputs, state);
        h.edge_count().hash(state);
        for e in h.edges() {
            h.edge_label(e).hash(state);
            hash_numbers(h.sources(e), state);
            hash_sorts(h.targets(e), state);
        }
        hash_numbers(&self.outputs, state);
    }
}

/// The sorts of the inputs and of the outputs, so that a diagram can label a
/// hyperedge of another.
impl<S: Clone, O> mono::Boundary for StringDiagram<S, O> {
    type Gen = S;

    fn dom(&self) -> Mono<S> {
        self.sorts(&self.inputs)
    }

    fn cod(&self) -> Mono<S> {
        self.sorts(&self.outputs)
    }
}

impl<S: Clone, O> StringDiagram<S, O> {
    /// The sorts of `vertices`, in order.
    fn sorts(&self, vertices: &[Vertex]) -> Mono<S> {
        vertices
            .iter()
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }
}

/// Checks the invariants on `hypergraph` with the inputs `inputs` and the
/// outputs `outputs`, and returns the first violation, in the order
/// [`StringDiagram::new`] states.
fn check<S, O>(
    hypergraph: &Hypergraph<S, O>,
    inputs: &[Vertex],
    outputs: &[Vertex],
) -> Result<(), Violation>
where
    O: mono::Boundary<Gen = S>,
    S: PartialEq,
{
    let n = hypergraph.vertex_count();
    if let Some(&v) = inputs.iter().chain(outputs).find(|v| v.0 >= n) {
        return Err(Violation::OutOfRange(v));
    }
    // Whether each vertex is produced yet: an input, or a target of a
    // hyperedge checked so far.
    let mut produced = vec![false; n];
    for &v in inputs {
        if mem::replace(&mut produced[v.0], true) {
            return Err(Violation::InputTwice(v));
        }
    }
    for e in hypergraph.edges() {
        let sources = hypergraph.sources(e);
        let targets = hypergraph.targets(e);
        if let Some(&v) = sources.iter().find(|v| !produced[v.0]) {
            return Err(Violation::ReadBeforeProduced(e, v));
        }
        for &v in targets {
            if mem::replace(&mut produced[v.0], true) {
                return Err(Violation::ProducedTwice(e, v));
            }
        }
        let op = hypergraph.edge_label(e);
        if !has_sorts(hypergraph, sources, op.dom().as_slice())
            || !has_sorts(hypergraph, targets, op.cod().as_slice())
        {
            return Err(Violation::Mistyped(e));
        }
    }
    match produced.iter().position(|&p| !p) {
        Some(v) => Err(Violation::Unproduced(Vertex(v))),
        None => Ok(()),
    }
}

/// Whether `vertices` are labelled by the sorts of `sorts`, in order.
fn has_sorts<S: PartialEq, O>(
    hypergraph: &Hypergraph<S, O>,
    vertices: &[Vertex],
    sorts: &[S],
) -> bool {
    vertices.len() == sorts.len()
        && vertices
            .iter()
            .zip(sorts)
            .all(|(&v, s)| hypergraph.vertex_label(v) == s)
}

/// Why a hypergraph with inputs and outputs is not a string diagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Violation {
    /// An input or output is not a vertex of the hypergraph.
    OutOfRange(Vertex),
    /// A vertex is an input twice.
    InputTwice(Vertex),
    /// A hyperedge reads a vertex that is neither an input nor a target of
    /// an earlier hyperedge.
    ReadBeforeProduced(Edge, Vertex),
    /// A hyperedge produces a vertex that is already an input or a target.
    ProducedTwice(Edge, Vertex),
    /// The sorts of a hyperedge's sources or targets are not the boundary of
    /// its operation.
    Mistyped(Edge),
    /// A vertex is neither an input nor a target.
    Unproduced(Vertex),
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Violation::OutOfRange(v) => write!(f, "{v:?} is not a vertex of the hypergraph"),
            Violation::InputTwice(v) => write!(f, "{v:?} is an input twice"),
            Violation::ReadBeforeProduced(e, v) => {
                write!(f, "{e:?} reads {v:?} before it is produced")
            }
            Violation::ProducedTwice(e, v) => {
                write!(f, "{e:?} produces {v:?}, which is produced already")
            }
            Violation::Mistyped(e) => write!(
                f,
                "the sorts of the sources and targets of {e:?} are not the boundary of its operation"
            ),
            Violation::Unproduced(v) => write!(f, "{v:?} is never produced"),
        }
    }
}

impl Error for Violation {}

/// The error of [`StringDiagram::new`]: the parts it was given, unchanged,
/// and the first violation found.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct NotADiagram<S, O> {
    hypergraph: Hypergraph<S, O>,
    inputs: Vec<Vertex>,
    outputs: Vec<Vertex>,
    violation: Violation,
}

#[allow(
    dead_code,
    reason = "the parts given back, for the rest of the crate; not every item has a user besides the tests"
)]
impl<S, O> NotADiagram<S, O> {
    /// The first violation found.
    pub(crate) fn violation(&self) -> Violation {
        self.violation
    }

    /// The hypergraph given.
    pub(crate) fn hypergraph(&self) -> &Hypergraph<S, O> {
        &self.hypergraph
    }

    /// The inputs given.
    pub(crate) fn inputs(&self) -> &[Vertex] {
        &self.inputs
    }

    /// The outputs given.
    pub(crate) fn outputs(&self) -> &[Vertex] {
        &self.outputs
    }

    /// Gives back the hypergraph, the inputs and the outputs.
    pub(crate) fn into_parts(self) -> (Hypergraph<S, O>, Vec<Vertex>, Vec<Vertex>) {
        (self.hypergraph, self.inputs, self.outputs)
    }
}

/// Shows only the violation, so the labels need not be `Debug`.
impl<S, O> fmt::Debug for NotADiagram<S, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NotADiagram")
            .field("violation", &self.violation)
            .finish_non_exhaustive()
    }
}

impl<S, O> fmt::Display for NotADiagram<S, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not a string diagram: {}", self.violation)
    }
}

impl<S, O> Error for NotADiagram<S, O> {}

impl<S, O> StringDiagram<S, O> {
    /// The parallel composition `self ⊗ other`: the inputs and outputs of
    /// `self`, then those of `other`.
    ///
    /// Takes time linear in the size of `other`.
    #[must_use = "the composition is returned, and both diagrams consumed"]
    pub fn tensor(mut self, other: Self) -> Self {
        let n = self.hypergraph.vertex_count();
        let shift = |v: &Vertex| Vertex(n + v.0);
        self.inputs.extend(other.inputs.iter().map(shift));
        self.outputs.extend(other.outputs.iter().map(shift));
        self.hypergraph = self.hypergraph.disjoint_union(other.hypergraph);
        self
    }

    /// The sequential composition `self ; other`, as
    /// [`try_compose`](Self::try_compose).
    ///
    /// # Panics
    ///
    /// If the outputs of `self` and the inputs of `other` differ in number
    /// or in sorts.
    #[must_use = "the composition is returned, and both diagrams consumed"]
    #[track_caller]
    pub fn compose(self, other: Self) -> Self
    where
        S: PartialEq,
    {
        match self.try_compose(other) {
            Ok(composition) => composition,
            Err(error) => panic!("{error}"),
        }
    }

    /// The sequential composition `self ; other`: `other` applied to the
    /// outputs of `self`.
    ///
    /// Takes time linear in the size of `other`.
    ///
    /// # Errors
    ///
    /// If the outputs of `self` and the inputs of `other` differ in number
    /// or in sorts, returns both diagrams, unchanged, with the first
    /// [`Mismatch`].
    pub fn try_compose(self, other: Self) -> Result<Self, CompositionError<S, O>>
    where
        S: PartialEq,
    {
        if let Some(mismatch) = self.mismatch(&other) {
            return Err(CompositionError {
                diagrams: Box::new((self, other)),
                mismatch,
            });
        }
        // The inputs of `other` are distinct, so each is glued to exactly one
        // output of `self`, and the other vertices of `other` are added.
        let mut glue = vec![None; other.hypergraph.vertex_count()];
        for (&a, &b) in self.outputs.iter().zip(&other.inputs) {
            glue[b.0] = Some(a);
        }
        let (hypergraph, map) = self.hypergraph.attach(other.hypergraph, glue);
        Ok(Self {
            hypergraph,
            inputs: self.inputs,
            outputs: other.outputs.iter().map(|v| map[v.0]).collect(),
        })
    }

    /// The first reason the outputs of `self` cannot be the inputs of
    /// `other`, if any.
    fn mismatch(&self, other: &Self) -> Option<Mismatch>
    where
        S: PartialEq,
    {
        let (outputs, inputs) = (self.outputs.len(), other.inputs.len());
        if outputs != inputs {
            return Some(Mismatch::Lengths { outputs, inputs });
        }
        (self.outputs.iter())
            .zip(&other.inputs)
            .position(|(&a, &b)| {
                self.hypergraph.vertex_label(a) != other.hypergraph.vertex_label(b)
            })
            .map(Mismatch::Sorts)
    }
}

/// Why two diagrams cannot be composed in sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mismatch {
    /// The first has this many outputs, and the second this many inputs.
    Lengths { outputs: usize, inputs: usize },
    /// The output of the first and the input of the second at this position
    /// have different sorts.
    Sorts(usize),
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Mismatch::Lengths { outputs, inputs } => write!(
                f,
                "the first diagram has {outputs} outputs, but the second has {inputs} inputs"
            ),
            Mismatch::Sorts(k) => write!(
                f,
                "output {k} of the first diagram and input {k} of the second have different sorts"
            ),
        }
    }
}

impl Error for Mismatch {}

/// The error of [`StringDiagram::try_compose`]: both diagrams, unchanged,
/// and the mismatch.
#[derive(Clone, PartialEq, Eq)]
pub struct CompositionError<S, O> {
    /// Both diagrams, in order: boxed, so that the error is small.
    diagrams: Box<(StringDiagram<S, O>, StringDiagram<S, O>)>,
    mismatch: Mismatch,
}

impl<S, O> CompositionError<S, O> {
    /// Why the composition failed.
    pub fn mismatch(&self) -> Mismatch {
        self.mismatch
    }

    /// Both diagrams, in order.
    pub fn diagrams(&self) -> (&StringDiagram<S, O>, &StringDiagram<S, O>) {
        let (first, second) = &*self.diagrams;
        (first, second)
    }

    /// Both diagrams, given back in order.
    pub fn into_diagrams(self) -> (StringDiagram<S, O>, StringDiagram<S, O>) {
        *self.diagrams
    }
}

/// Shows only the mismatch, so the labels need not be `Debug`.
impl<S, O> fmt::Debug for CompositionError<S, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompositionError")
            .field("mismatch", &self.mismatch)
            .finish_non_exhaustive()
    }
}

impl<S, O> fmt::Display for CompositionError<S, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the composition failed: {}", self.mismatch)
    }
}

impl<S, O> Error for CompositionError<S, O> {}

impl<S, O> StringDiagram<S, O> {
    /// The copy `w → w ⊗ w`, where `w` are the sorts of `sorts`: the inputs
    /// given back twice, as `x, y, x, y` for `w = x ⊗ y`.
    pub fn copy(sorts: impl IntoIterator<Item = S>) -> Self {
        let sorts: Vec<S> = sorts.into_iter().collect();
        let m = sorts.len();
        Self::wiring(sorts, (0..m).chain(0..m))
    }

    /// The discard `w → I`, where `w` are the sorts of `sorts`: no output.
    pub fn discard(sorts: impl IntoIterator<Item = S>) -> Self {
        Self::wiring(sorts, [])
    }

    /// The symmetry `v ⊗ w → w ⊗ v`, where `v` are the sorts of `left` and
    /// `w` those of `right`.
    pub fn swap(left: impl IntoIterator<Item = S>, right: impl IntoIterator<Item = S>) -> Self {
        let left: Vec<S> = left.into_iter().collect();
        let right: Vec<S> = right.into_iter().collect();
        let (m, n) = (left.len(), right.len());
        Self::wiring(left.into_iter().chain(right), (m..m + n).chain(0..m))
    }

    /// The right whisker `self ⊗ id(r)`, where `r` are the sorts of `sorts`:
    /// `self`, with values of `r` passed along after it.
    ///
    /// Takes time linear in the length of `r`.
    #[must_use = "the whiskered diagram is returned, and this one consumed"]
    pub fn whisker(self, sorts: impl IntoIterator<Item = S>) -> Self {
        self.tensor(Self::identity(sorts))
    }
}

#[cfg(test)]
mod tests;
