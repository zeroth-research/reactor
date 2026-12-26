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

use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;

use base::differentiable::Differentiable;
use base::mono::{self, Mono, Rest};

use super::{Symmetric, Whisker};
use crate::hypergraph::{Hypergraph, Vertex};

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
///   [`lift`](Self::lift) build the basic diagrams;
/// - [`then`](Self::then) and [`tensor`](Self::tensor) combine diagrams in
///   sequence and in parallel;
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
    /// A message naming the first violation found: in the inputs and
    /// outputs, then in each hyperedge in order, then among the vertices
    /// left.
    pub(crate) fn new(
        hypergraph: Hypergraph<S, O>,
        inputs: impl IntoIterator<Item = Vertex>,
        outputs: impl IntoIterator<Item = Vertex>,
    ) -> Result<Self, String>
    where
        O: mono::Boundary<Gen = S>,
        S: PartialEq,
    {
        let inputs: Vec<Vertex> = inputs.into_iter().collect();
        let outputs: Vec<Vertex> = outputs.into_iter().collect();
        check(&hypergraph, &inputs, &outputs)?;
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

    /// The identity on the single sort `sort`: its input given back, as
    /// [`identity`](Self::identity) of `[sort]`.
    pub fn skip(sort: impl Into<S>) -> Self {
        Self::identity([sort.into()])
    }

    /// The diagram from `dom` that gives back its input at position
    /// `outputs[k]` as output `k`, and applies no operation.
    ///
    /// An input may be given back several times or never, so identities,
    /// copies, discards and permutations are all wirings.
    ///
    /// # Errors
    ///
    /// If a position of `outputs` is not a position of `dom`, a message
    /// giving the first such position.
    pub fn wiring(
        dom: impl IntoIterator<Item = S>,
        outputs: impl IntoIterator<Item = usize>,
    ) -> Result<Self, String> {
        let wiring = Self::wiring_unchecked(dom, outputs);
        let m = wiring.inputs.len();
        match wiring.outputs.iter().find(|v| v.0 >= m) {
            Some(v) => Err(format!(
                "position {} is out of range: the domain has {m} sorts",
                v.0
            )),
            None => Ok(wiring),
        }
    }

    /// The wiring from `dom` to its inputs at the positions `outputs`, as
    /// [`wiring`](Self::wiring), for positions that are all positions of
    /// `dom`: the inputs are numbered from 0, so a position is the number of
    /// its input.
    fn wiring_unchecked(
        dom: impl IntoIterator<Item = S>,
        outputs: impl IntoIterator<Item = usize>,
    ) -> Self {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(dom);
        Self {
            hypergraph,
            inputs,
            outputs: outputs.into_iter().map(Vertex).collect(),
        }
    }

    /// The diagram of `op` alone, from `op.dom()` to `op.cod()`: the operation lifted to a
    /// diagram.
    pub fn lift(op: O) -> Self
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

/// The tensor product `a ⊗ b` of diagrams, side by side, as [`StringDiagram::tensor`].
impl<S, O> std::ops::Mul for StringDiagram<S, O> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.tensor(other)
    }
}

/// The tensor product of diagrams, in order. The empty product is the identity on no
/// sorts.
impl<S, O> std::iter::Product for StringDiagram<S, O> {
    fn product<I: Iterator<Item = Self>>(diagrams: I) -> Self {
        diagrams.fold(Self::identity([]), Self::tensor)
    }
}

/// The diagram `I -> T(x)` of the rate at rest of `x`: its operation alone.
impl<S, O> Rest for StringDiagram<S, O>
where
    O: Rest<Gen = S>,
    O::Error: Debug,
    S: Clone + Differentiable<Tangent = S>,
{
    type Error = String;

    fn rest(x: S) -> Result<Self, String> {
        let op = O::rest(x).map_err(|e| format!("{:?}", e))?;
        Ok(Self::lift(op))
    }
}

/// The diagram `x -> I` of the dropping of `x`: its discard, as a value that no
/// operation reads is dropped.
impl<S: Clone, O> mono::Drop for StringDiagram<S, O> {
    type Error = String;

    fn drop(x: S) -> Result<Self, String> {
        Ok(Self::discard([x]))
    }
}

/// Checks the invariants on `hypergraph` with the inputs `inputs` and the
/// outputs `outputs`, and returns a message naming the first violation, in
/// the order [`StringDiagram::new`] states.
fn check<S, O>(
    hypergraph: &Hypergraph<S, O>,
    inputs: &[Vertex],
    outputs: &[Vertex],
) -> Result<(), String>
where
    O: mono::Boundary<Gen = S>,
    S: PartialEq,
{
    let n = hypergraph.vertex_count();
    if let Some(&v) = inputs.iter().chain(outputs).find(|v| v.0 >= n) {
        return Err(format!("{v:?} is not a vertex of the hypergraph"));
    }
    // Whether each vertex is produced yet: an input, or a target of a
    // hyperedge checked so far.
    let mut produced = vec![false; n];
    for &v in inputs {
        if mem::replace(&mut produced[v.0], true) {
            return Err(format!("{v:?} is an input twice"));
        }
    }
    for e in hypergraph.edges() {
        let sources = hypergraph.sources(e);
        let targets = hypergraph.targets(e);
        if let Some(&v) = sources.iter().find(|v| !produced[v.0]) {
            return Err(format!("{e:?} reads {v:?} before it is produced"));
        }
        for &v in targets {
            if mem::replace(&mut produced[v.0], true) {
                return Err(format!("{e:?} produces {v:?}, which is produced already"));
            }
        }
        let op = hypergraph.edge_label(e);
        if !has_sorts(hypergraph, sources, op.dom().as_slice())
            || !has_sorts(hypergraph, targets, op.cod().as_slice())
        {
            return Err(format!(
                "the sorts of the sources and targets of {e:?} are not the boundary of its operation"
            ));
        }
    }
    match produced.iter().position(|&p| !p) {
        Some(v) => Err(format!("{:?} is never produced", Vertex(v))),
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

    /// The sequential composition `self ; other`: `other` applied to the
    /// outputs of `self`.
    ///
    /// Takes time linear in the size of `other`.
    ///
    /// # Errors
    ///
    /// If the outputs of `self` and the inputs of `other` differ in number,
    /// or in sorts, a message saying so, with the first position whose
    /// sorts differ.
    pub fn then(self, other: Self) -> Result<Self, String>
    where
        S: PartialEq,
    {
        self.check_composable(&other)?;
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

    /// Checks that the outputs of `self` can be the inputs of `other`, and
    /// otherwise returns a message giving the first reason they cannot.
    fn check_composable(&self, other: &Self) -> Result<(), String>
    where
        S: PartialEq,
    {
        let (outputs, inputs) = (self.outputs.len(), other.inputs.len());
        if outputs != inputs {
            return Err(format!(
                "the first diagram has {outputs} outputs, but the second has {inputs} inputs"
            ));
        }
        let differ = (self.outputs.iter())
            .zip(&other.inputs)
            .position(|(&a, &b)| {
                self.hypergraph.vertex_label(a) != other.hypergraph.vertex_label(b)
            });
        if let Some(k) = differ {
            return Err(format!(
                "output {k} of the first diagram and input {k} of the second have different sorts"
            ));
        }
        Ok(())
    }
}

impl<S, O> StringDiagram<S, O> {
    /// The copy `w → w ⊗ w`, where `w` are the sorts of `sorts`: the inputs
    /// given back twice, as `x, y, x, y` for `w = x ⊗ y`.
    pub fn copy(sorts: impl IntoIterator<Item = S>) -> Self {
        let sorts: Vec<S> = sorts.into_iter().collect();
        let m = sorts.len();
        Self::wiring_unchecked(sorts, (0..m).chain(0..m))
    }

    /// The discard `w → I`, where `w` are the sorts of `sorts`: no output.
    pub fn discard(sorts: impl IntoIterator<Item = S>) -> Self {
        Self::wiring_unchecked(sorts, [])
    }

    /// The symmetry `v ⊗ w → w ⊗ v`, where `v` are the sorts of `left` and
    /// `w` those of `right`.
    pub fn swap(left: impl IntoIterator<Item = S>, right: impl IntoIterator<Item = S>) -> Self {
        let left: Vec<S> = left.into_iter().collect();
        let right: Vec<S> = right.into_iter().collect();
        let (m, n) = (left.len(), right.len());
        Self::wiring_unchecked(left.into_iter().chain(right), (m..m + n).chain(0..m))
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

/// The permutations of string diagrams: the wirings that give back each
/// input once, so that tapes of string diagrams can case.
impl<S: Clone, O> Symmetric for StringDiagram<S, O> {
    type Error = String;

    fn permutation(
        sorts: impl IntoIterator<Item = S>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, String> {
        let wiring = Self::wiring_unchecked(sorts, order);
        let n = wiring.inputs.len();
        let mut given = vec![false; n];
        for v in &wiring.outputs {
            if v.0 >= n {
                return Err(format!(
                    "position {} is out of range: there are {n} sorts",
                    v.0
                ));
            }
            if mem::replace(&mut given[v.0], true) {
                return Err(format!("position {} is given twice", v.0));
            }
        }
        if wiring.outputs.len() != n {
            return Err(format!(
                "the order gives {} positions, but there are {n} sorts",
                wiring.outputs.len()
            ));
        }
        Ok(wiring)
    }
}

/// The right whisker, as [`whisker`](StringDiagram::whisker), so that tapes
/// of string diagrams can be whiskered.
impl<S: Clone, O> Whisker for StringDiagram<S, O> {
    fn whisker(self, sorts: impl IntoIterator<Item = S>) -> Self {
        StringDiagram::whisker(self, sorts)
    }
}

#[cfg(test)]
mod tests;
