//! Tapes, stored as hypergraphs.
//!
//! A [`Tape`] is a [`Hypergraph`] with a list of input vertices and a list of
//! output vertices. Each vertex is a point that a run may reach, labelled by
//! the summand of the values it holds there: a word of sorts. Each hyperedge
//! is a step from the point of its one source to the points of its targets,
//! labelled by a [`TapeEdge`]: a diagram, run on the values, or a split on a
//! boolean among them.
//!
//! # Invariants
//!
//! - **Shaped and typed**: a hyperedge labelled `Diagram(d)` has one source,
//!   labelled `d.dom()`, and one target, labelled `d.cod()` (see
//!   [`mono::Boundary`]). A hyperedge labelled `Split(p)` has one source,
//!   whose label has the [boolean](Boolean) sort at position `p`, and two
//!   targets, each labelled by the source without that position.
//! - **One consumer**: every vertex is either an output or the source of one
//!   hyperedge, exactly once.
//! - **In order**: a hyperedge writes only outputs and sources of later
//!   hyperedges, so a run visits hyperedges in their order.
//!
//! The vertices may be numbered in any order. An input may repeat, which
//! joins the paths of two summands of the domain; a vertex that is no input
//! and no target of a hyperedge is reached by no run; an input may be a
//! target, or an output. Each vertex is read exactly once, so a tape has as
//! many vertices as hyperedges and outputs together.
//!
//! Outside the crate, a tape is built only from the basic tapes and the
//! combinators, which keep the invariants. Inside it,
//! [`new`](Tape::new) also builds one from its parts, and checks them.
//!
//! # Equality
//!
//! Two tapes are equal when they differ only in the numbering of their
//! vertices: when their [canonical forms](Tape::canonicalize) have the same
//! parts.

use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;

use base::mono::{self, Mono};
use base::poly::{self, Poly};

use crate::hypergraph::{Edge, Hypergraph, Vertex};

/// Sorts with a boolean sort: the sort of the values that a
/// [split](Tape::split) branches on.
pub trait Boolean {
    /// The boolean sort.
    fn boolean() -> Self;
}

/// Diagrams with a right whisker: `d ⊗ id(r)`, the diagram `d` with values
/// of the sorts `r` carried along on its right, after its own values,
/// unchanged. It is the right whisker only: nothing is added before the
/// values of `d`.
///
/// A right whisker must satisfy these laws:
///
/// - **Boundary**: `dom(d.whisker(r)) = dom(d) ⊗ r` and
///   `cod(d.whisker(r)) = cod(d) ⊗ r`.
/// - **Unit**: `d.whisker(I)` is `d`.
/// - **Product**: `d.whisker(r).whisker(s)` is `d.whisker(r ⊗ s)`.
/// - **Composition**, for diagrams that compose: the right whisker of an
///   identity is an identity, and the right whisker of `d ; e` is
///   `d.whisker(r) ; e.whisker(r)`.
///
/// Implementations must satisfy them; nothing checks them.
pub trait Whisker: mono::Boundary {
    /// The right whisker `self ⊗ id(r)`, where `r` are the sorts of
    /// `sorts`: `self`, with values of `r` passed along after its own.
    #[must_use = "the whiskered diagram is returned, and this one consumed"]
    fn whisker(self, sorts: impl IntoIterator<Item = Self::Gen>) -> Self;
}

/// Diagrams with every permutation of a word of sorts: the symmetries of a
/// symmetric monoidal category.
///
/// The permutation of `sorts` by `order` must go from the sorts of `sorts`
/// to the sorts at the positions of `order`, in that order. Implementations
/// must satisfy this; nothing checks it.
pub trait Symmetric: mono::Boundary + Sized {
    /// The failure of [`permutation`](Self::permutation).
    type Error;

    /// The permutation from the sorts of `sorts` that gives back the input at
    /// position `order[k]` as output `k`.
    ///
    /// # Errors
    ///
    /// If `order` is not a permutation of the positions of `sorts`, an error
    /// saying why.
    fn permutation(
        sorts: impl IntoIterator<Item = Self::Gen>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, Self::Error>;
}

/// A step of a tape: the label of a hyperedge.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TapeEdge<D> {
    /// Runs the diagram on the values of its source, and goes to its target
    /// with the results.
    Diagram(D),
    /// Reads the boolean at this position of its source, and goes, with the
    /// other values in order, to its first target if it is true and to its
    /// second if it is false.
    Split(usize),
}

/// A tape: a program that runs diagrams of type `D` on values whose sorts
/// are of type `S`, and branches on booleans.
///
/// A run enters the tape at one summand of its domain, with a value of each
/// sort of that summand. It runs diagrams on its values and branches on
/// booleans, and leaves the tape at one summand of its codomain, with the
/// values it holds then. Several paths may join and go on as one, and a
/// summand of the codomain may be reached by no path.
///
/// # Equality
///
/// Two tapes are equal when they take the same steps, in the same order,
/// between the same points, entered and left at the same summands. Steps
/// are compared in order, so tapes that differ only in the order of
/// independent steps are not equal. Comparing and hashing take linear time.
///
/// # Building
///
/// A tape is built only from these, which keep it well formed:
///
/// - [`identity`](Self::identity), [`route`](Self::route),
///   [`diagram`](Self::diagram) and [`split`](Self::split) build the basic
///   tapes;
/// - [`sum`](Self::sum) and [`compose`](Self::compose) combine tapes side by
///   side and in sequence;
/// - [`whisker`](Self::whisker) carries values along every summand;
/// - [`merge`](Self::merge), [`initial`](Self::initial) and
///   [`swap`](Self::swap) are shorthands for common routes, and
///   [`case`](Self::case) for splits on several booleans whose branches
///   merge.
#[derive(Clone, Debug)]
pub struct Tape<S, D> {
    /// The points, labelled by their summands, and the steps between them.
    hypergraph: Hypergraph<Mono<S>, TapeEdge<D>>,
    /// The vertex at which each summand of the domain enters, in order: any
    /// vertices, repeats allowed.
    inputs: Vec<Vertex>,
    /// The vertex at which each summand of the codomain leaves, in order:
    /// distinct, and read by no hyperedge.
    outputs: Vec<Vertex>,
}

/// What the crate alone may do: build a tape from its parts, read them, and
/// number them canonically.
#[allow(
    dead_code,
    reason = "the parts of a tape, for the rest of the crate; not every item has a user besides the tests"
)]
impl<S, D> Tape<S, D> {
    /// The tape of `hypergraph` with the vertices `inputs` and `outputs`, if
    /// they satisfy the [invariants](self#invariants).
    ///
    /// # Errors
    ///
    /// A message naming the first violation found: in the inputs and
    /// outputs, then in each hyperedge from the last, then among the
    /// vertices left.
    pub(crate) fn new(
        hypergraph: Hypergraph<Mono<S>, TapeEdge<D>>,
        inputs: impl IntoIterator<Item = Vertex>,
        outputs: impl IntoIterator<Item = Vertex>,
    ) -> Result<Self, String>
    where
        D: mono::Boundary<Gen = S>,
        S: PartialEq + Boolean,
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

    /// The hypergraph of points and steps.
    pub(crate) fn hypergraph(&self) -> &Hypergraph<Mono<S>, TapeEdge<D>> {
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

    /// The same tape with its vertices numbered canonically, by what reads
    /// them: the source of each hyperedge, in order, then the outputs, in
    /// order. So vertex `e` is the source of hyperedge `e`, and vertex
    /// `n + k` is output `k`, where `n` is the number of hyperedges.
    /// Hyperedges keep their numbers.
    ///
    /// The result is equal to `self`. Two tapes are equal exactly when their
    /// canonical forms have the same hypergraph, inputs and outputs.
    #[must_use = "the tape numbered canonically is returned, and this one consumed"]
    pub(crate) fn canonicalize(self) -> Self {
        let map = self.canonical_numbers();
        let inputs = self.inputs.iter().map(|v| map[v.0]).collect();
        let n = self.hypergraph.edge_count();
        let outputs = (n..n + self.outputs.len()).map(Vertex).collect();
        Self {
            hypergraph: self.hypergraph.renumber_vertices(map),
            inputs,
            outputs,
        }
    }
}

impl<S, D> Tape<S, D> {
    /// The identity on `summands`: each summand of the domain leaves at its
    /// position.
    pub fn identity(summands: impl IntoIterator<Item = Mono<S>>) -> Self {
        let summands: Vec<Mono<S>> = summands.into_iter().collect();
        let n = summands.len();
        Self::route_unchecked(summands, 0..n)
    }

    /// The tape to `cod` that sends summand `j` of its domain to the summand
    /// of `cod` at position `inputs[j]`, and takes no step. Its domain is
    /// made of the summands of `cod` at the positions of `inputs`.
    ///
    /// Several summands may be sent to the same one, which merges their
    /// paths, and a summand of `cod` may be reached by none, so identities,
    /// merges, initials and permutations are all routes.
    ///
    /// # Errors
    ///
    /// If a position of `inputs` is not a position of `cod`, a message giving
    /// the first such position.
    pub fn route(
        cod: impl IntoIterator<Item = Mono<S>>,
        inputs: impl IntoIterator<Item = usize>,
    ) -> Result<Self, String> {
        let route = Self::route_unchecked(cod, inputs);
        let n = route.outputs.len();
        match route.inputs.iter().find(|v| v.0 >= n) {
            Some(v) => Err(format!(
                "position {} is out of range: the codomain has {n} summands",
                v.0
            )),
            None => Ok(route),
        }
    }

    /// The route to `cod` from its summands at the positions `inputs`, as
    /// [`route`](Self::route), for positions that are all positions of
    /// `cod`: the outputs are numbered from 0, so a position is the number of
    /// its output.
    fn route_unchecked(
        cod: impl IntoIterator<Item = Mono<S>>,
        inputs: impl IntoIterator<Item = usize>,
    ) -> Self {
        let mut hypergraph = Hypergraph::new();
        let outputs = hypergraph.add_vertices(cod);
        Self {
            hypergraph,
            inputs: inputs.into_iter().map(Vertex).collect(),
            outputs,
        }
    }

    /// The tape of `d` alone, from the summand `d.dom()` to the summand
    /// `d.cod()`.
    pub fn diagram(d: D) -> Self
    where
        D: mono::Boundary<Gen = S>,
    {
        let mut hypergraph = Hypergraph::new();
        let source = hypergraph.add_vertex(d.dom());
        let target = hypergraph.add_vertex(d.cod());
        hypergraph.add_edge(TapeEdge::Diagram(d), [source], [target]);
        Self {
            hypergraph,
            inputs: vec![source],
            outputs: vec![target],
        }
    }

    /// The split on a boolean at `position`, `l ⊗ B ⊗ r → m ⊕ m`, where `m =
    /// l ⊗ r` are the sorts of `sorts`, `l` the first `position` of them, and
    /// `B` the boolean sort. It reads the boolean, and leaves with the other
    /// values, in order, at the first summand if the boolean is true, and at
    /// the second if it is false.
    ///
    /// # Errors
    ///
    /// If `position` is greater than the number of sorts, a message saying
    /// so.
    pub fn split(sorts: impl IntoIterator<Item = S>, position: usize) -> Result<Self, String>
    where
        S: Clone + Boolean,
    {
        let sorts: Vec<S> = sorts.into_iter().collect();
        if position > sorts.len() {
            return Err(format!(
                "position {position} is out of range: the boolean goes at a position from 0 to {}",
                sorts.len()
            ));
        }
        let mut read = sorts.clone();
        read.insert(position, S::boolean());
        let mut hypergraph = Hypergraph::new();
        let source = hypergraph.add_vertex(read.into_iter().collect());
        let if_true = hypergraph.add_vertex(sorts.iter().cloned().collect());
        let if_false = hypergraph.add_vertex(sorts.into_iter().collect());
        hypergraph.add_edge(TapeEdge::Split(position), [source], [if_true, if_false]);
        Ok(Self {
            hypergraph,
            inputs: vec![source],
            outputs: vec![if_true, if_false],
        })
    }
}

impl<S, D> Tape<S, D> {
    /// The canonical number of each vertex, indexed by its number.
    fn canonical_numbers(&self) -> Vec<Vertex> {
        let h = &self.hypergraph;
        // Every vertex is read exactly once, and every hyperedge has one
        // source, so each slot is set once.
        let mut map = vec![Vertex(0); h.vertex_count()];
        let read = h.edges().flat_map(|e| h.sources(e)).chain(&self.outputs);
        for (k, v) in read.enumerate() {
            map[v.0] = Vertex(k);
        }
        map
    }
}

/// Equal up to the numbering of the vertices.
impl<S: PartialEq, D: PartialEq> PartialEq for Tape<S, D> {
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
        let same_summands = |a: &[Vertex], b: &[Vertex]| {
            a.iter()
                .zip(b)
                .all(|(&x, &y)| h.vertex_label(x) == k.vertex_label(y))
        };
        // Every vertex is a source or an output, so this compares the
        // summands of all of them. The source of hyperedge `e` is canonical
        // vertex `e` in both.
        h.edges().zip(k.edges()).all(|(d, e)| {
            h.edge_label(d) == k.edge_label(e)
                && same_summands(h.sources(d), k.sources(e))
                && same_numbers(h.targets(d), k.targets(e))
        }) && same_summands(&self.outputs, &other.outputs)
            && same_numbers(&self.inputs, &other.inputs)
    }
}

impl<S: Eq, D: Eq> Eq for Tape<S, D> {}

/// Agrees with equality.
impl<S: Hash, D: Hash> Hash for Tape<S, D> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let h = &self.hypergraph;
        let f = self.canonical_numbers();
        let hash_numbers = |vertices: &[Vertex], state: &mut H| {
            vertices.len().hash(state);
            for v in vertices {
                f[v.0].hash(state);
            }
        };
        let hash_summands = |vertices: &[Vertex], state: &mut H| {
            vertices.len().hash(state);
            for &v in vertices {
                let summand = h.vertex_label(v);
                summand.len().hash(state);
                for sort in summand {
                    sort.hash(state);
                }
            }
        };
        h.edge_count().hash(state);
        for e in h.edges() {
            h.edge_label(e).hash(state);
            hash_summands(h.sources(e), state);
            hash_numbers(h.targets(e), state);
        }
        hash_summands(&self.outputs, state);
        hash_numbers(&self.inputs, state);
    }
}

/// The summands of the inputs and of the outputs.
impl<S: Clone, D> poly::Boundary for Tape<S, D> {
    type Gen = S;

    fn dom(&self) -> Poly<S> {
        self.summands(&self.inputs)
    }

    fn cod(&self) -> Poly<S> {
        self.summands(&self.outputs)
    }
}

impl<S: Clone, D> Tape<S, D> {
    /// The summands of `vertices`, in order.
    fn summands(&self, vertices: &[Vertex]) -> Poly<S> {
        vertices
            .iter()
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }
}

/// Checks the invariants on `hypergraph` with the inputs `inputs` and the
/// outputs `outputs`, and returns a message naming the first violation, in
/// the order [`Tape::new`] states.
fn check<S, D>(
    hypergraph: &Hypergraph<Mono<S>, TapeEdge<D>>,
    inputs: &[Vertex],
    outputs: &[Vertex],
) -> Result<(), String>
where
    D: mono::Boundary<Gen = S>,
    S: PartialEq + Boolean,
{
    let n = hypergraph.vertex_count();
    if let Some(&v) = inputs.iter().chain(outputs).find(|v| v.0 >= n) {
        return Err(format!("{v:?} is not a vertex of the hypergraph"));
    }
    // Whether each vertex is read yet: an output, or the source of a
    // hyperedge checked so far, from the last.
    let mut read = vec![false; n];
    for &v in outputs {
        if mem::replace(&mut read[v.0], true) {
            return Err(format!("{v:?} is an output twice"));
        }
    }
    for e in (0..hypergraph.edge_count()).rev().map(Edge) {
        let sources = hypergraph.sources(e);
        let targets = hypergraph.targets(e);
        let step = hypergraph.edge_label(e);
        let (count, shape) = match step {
            TapeEdge::Diagram(_) => (1, "a diagram has one source and one target"),
            TapeEdge::Split(_) => (2, "a split has one source and two targets"),
        };
        if sources.len() != 1 || targets.len() != count {
            return Err(format!(
                "{e:?} has {} sources and {} targets, but {shape}",
                sources.len(),
                targets.len()
            ));
        }
        if let Some(&v) = targets.iter().find(|v| !read[v.0]) {
            return Err(format!(
                "{e:?} writes {v:?}, which no output or later hyperedge reads"
            ));
        }
        let source = sources[0];
        if mem::replace(&mut read[source.0], true) {
            return Err(format!("{e:?} reads {source:?}, which is read already"));
        }
        if !is_typed(hypergraph, step, source, targets) {
            return Err(format!(
                "the summands of the source and targets of {e:?} are not those of its step"
            ));
        }
    }
    match read.iter().position(|&r| !r) {
        Some(v) => Err(format!("{:?} is never read", Vertex(v))),
        None => Ok(()),
    }
}

/// Whether the vertices `source` and `targets` are labelled as `step` needs:
/// the boundary of a diagram, or a summand with the boolean at the position
/// of a split, then that summand without it, twice.
fn is_typed<S, D>(
    hypergraph: &Hypergraph<Mono<S>, TapeEdge<D>>,
    step: &TapeEdge<D>,
    source: Vertex,
    targets: &[Vertex],
) -> bool
where
    D: mono::Boundary<Gen = S>,
    S: PartialEq + Boolean,
{
    let summand = |v: Vertex| hypergraph.vertex_label(v).as_slice();
    match *step {
        TapeEdge::Diagram(ref d) => {
            summand(source) == d.dom().as_slice() && summand(targets[0]) == d.cod().as_slice()
        }
        TapeEdge::Split(p) => {
            let read = summand(source);
            p < read.len()
                && read[p] == S::boolean()
                && targets.iter().all(|&t| {
                    let left = summand(t);
                    left.len() + 1 == read.len()
                        && left[..p] == read[..p]
                        && left[p..] == read[p + 1..]
                })
        }
    }
}

/// The sum of tapes, in order. The empty sum is the empty tape, from no
/// summands to none.
impl<S, D> std::iter::Sum for Tape<S, D> {
    fn sum<I: Iterator<Item = Self>>(tapes: I) -> Self {
        tapes.fold(Self::identity([]), |sum, tape| sum.sum(tape))
    }
}

impl<S, D> Tape<S, D> {
    /// The sum `self ⊕ other`: the summands of the domain and of the
    /// codomain of `self`, then those of `other`. A run that enters `self`
    /// stays in `self`, and likewise for `other`.
    ///
    /// Takes time linear in the size of `other`.
    #[must_use = "the sum is returned, and both tapes consumed"]
    pub fn sum(mut self, other: Self) -> Self {
        let n = self.hypergraph.vertex_count();
        let shift = |v: &Vertex| Vertex(n + v.0);
        self.inputs.extend(other.inputs.iter().map(shift));
        self.outputs.extend(other.outputs.iter().map(shift));
        self.hypergraph = self.hypergraph.disjoint_union(other.hypergraph);
        self
    }

    /// The sequential composition `self ; other`: `other` run from the
    /// summand at which `self` leaves.
    ///
    /// Takes time linear in the size of `other`, and also in the size of
    /// `self` when `other` merges some summands of its domain.
    ///
    /// # Errors
    ///
    /// If the codomain of `self` and the domain of `other` differ in number
    /// of summands, or in summands, a message saying so, with the first
    /// position whose summands differ.
    pub fn compose(self, other: Self) -> Result<Self, String>
    where
        S: PartialEq,
    {
        self.check_composable(&other)?;
        // Output `k` of `self` is made one with input `k` of `other`. The
        // outputs of `self` are distinct, but an input of `other` may be at
        // several positions: the outputs of `self` at those positions are
        // made one first. `glue` holds the vertex of `self` each vertex of
        // `other` is made one with.
        let mut glue = vec![None; other.hypergraph.vertex_count()];
        let mut pairs = Vec::new();
        for (&a, &b) in self.outputs.iter().zip(&other.inputs) {
            match glue[b.0] {
                None => glue[b.0] = Some(a),
                Some(first) => pairs.push((first, a)),
            }
        }
        let (hypergraph, inputs) = if pairs.is_empty() {
            (self.hypergraph, self.inputs)
        } else {
            // The outputs made one all have the summand of one input of
            // `other`, so the first label of each class will do. No class is
            // empty: the unit only makes the closure total, and is never
            // taken.
            let (hypergraph, map) = self.hypergraph.quotient_with(pairs, |members| {
                members
                    .into_iter()
                    .next()
                    .map_or_else(Mono::unit, |(_, label)| label)
            });
            for v in glue.iter_mut().flatten() {
                *v = map[v.0];
            }
            let inputs = self.inputs.iter().map(|v| map[v.0]).collect();
            (hypergraph, inputs)
        };
        // Each output of `self` was read by its output position only, and is
        // now read by what reads the matching input of `other`; the
        // hyperedges of `other` come after those of `self`. So the
        // invariants hold.
        let (hypergraph, map) = hypergraph.attach(other.hypergraph, glue);
        Ok(Self {
            hypergraph,
            inputs,
            outputs: other.outputs.iter().map(|v| map[v.0]).collect(),
        })
    }

    /// Checks that the codomain of `self` is the domain of `other`, and
    /// otherwise returns a message giving the first reason it is not.
    fn check_composable(&self, other: &Self) -> Result<(), String>
    where
        S: PartialEq,
    {
        let (outputs, inputs) = (self.outputs.len(), other.inputs.len());
        if outputs != inputs {
            return Err(format!(
                "the first tape has {outputs} outputs, but the second has {inputs} inputs"
            ));
        }
        let differ = (self.outputs.iter())
            .zip(&other.inputs)
            .position(|(&a, &b)| {
                self.hypergraph.vertex_label(a) != other.hypergraph.vertex_label(b)
            });
        if let Some(k) = differ {
            return Err(format!(
                "output {k} of the first tape and input {k} of the second have different summands"
            ));
        }
        Ok(())
    }
}

impl<S, D> Tape<S, D> {
    /// The right whisker `self ⊗ r`, where `r` are the sorts of `sorts`:
    /// `self`, with values of `r` carried along after the values of every
    /// summand, unchanged. Every diagram is whiskered by `r`, and every split
    /// reads its boolean where it did.
    ///
    /// Takes time linear in the size of `self` times the length of `r`, plus
    /// the time of whiskering each diagram.
    #[must_use = "the whiskered tape is returned, and this one consumed"]
    pub fn whisker(self, sorts: impl IntoIterator<Item = S>) -> Self
    where
        D: Whisker<Gen = S>,
        S: Clone,
    {
        let r: Mono<S> = sorts.into_iter().collect();
        // The sorts of `r` come after those of every summand, so a split
        // keeps its position, and the whisker of each diagram keeps it typed.
        let hypergraph = self.hypergraph.map(
            |summand| summand * r.clone(),
            |step| match step {
                TapeEdge::Diagram(d) => TapeEdge::Diagram(d.whisker(r.iter().cloned())),
                TapeEdge::Split(p) => TapeEdge::Split(p),
            },
        );
        Self {
            hypergraph,
            inputs: self.inputs,
            outputs: self.outputs,
        }
    }
}

impl<S, D> Tape<S, D> {
    /// The merge `p ⊕ p → p`, where `p` are the summands of `summands`: a run
    /// that enters summand `k` of either copy of `p` leaves at summand `k`.
    pub fn merge(summands: impl IntoIterator<Item = Mono<S>>) -> Self {
        let summands: Vec<Mono<S>> = summands.into_iter().collect();
        let n = summands.len();
        Self::route_unchecked(summands, (0..n).chain(0..n))
    }

    /// The initial tape `0 → p`, where `p` are the summands of `summands`: it
    /// has no summand to enter, so no run reaches any summand of `p`.
    pub fn initial(summands: impl IntoIterator<Item = Mono<S>>) -> Self {
        Self::route_unchecked(summands, [])
    }

    /// The symmetry `p ⊕ q → q ⊕ p`, where `p` are the summands of `left` and
    /// `q` those of `right`.
    pub fn swap(
        left: impl IntoIterator<Item = Mono<S>>,
        right: impl IntoIterator<Item = Mono<S>>,
    ) -> Self {
        let left: Vec<Mono<S>> = left.into_iter().collect();
        let right: Vec<Mono<S>> = right.into_iter().collect();
        let (m, n) = (left.len(), right.len());
        Self::route_unchecked(right.into_iter().chain(left), (n..n + m).chain(0..n))
    }
}

impl<S, D> Tape<S, D> {
    /// The case on the booleans at the positions `conditions` of the summand
    /// `m` of `sorts`, `m → q`: it reads the booleans, the first condition
    /// first, and runs the branch of `cases` chosen by their values on the
    /// values at the positions `inputs`, in that order. Every branch leaves
    /// at the same summand `q`, where their paths merge.
    ///
    /// With `k` conditions there are `2^k` cases, true before false and the
    /// first condition outermost: `cases[0]` runs when every boolean is true,
    /// `cases[1]` when only the last one is false, and `cases[2^k - 1]` when
    /// every one is false. So `case(m, [c], inputs, [t, f])` is the
    /// if-then-else on the boolean at `c`. Each case goes from the one
    /// summand of the sorts at the positions of `inputs` to the one summand
    /// `q`.
    ///
    /// The conditions and the inputs together give every position of `m`
    /// once. When they give them in order, the values stay where they are;
    /// otherwise the tape starts with the [permutation](Symmetric) that puts
    /// the booleans first, then the inputs.
    ///
    /// # Errors
    ///
    /// A message naming the first problem found: a position out of range,
    /// given twice, or given neither as a condition nor as an input; a
    /// condition whose sort is not the boolean one; a number of cases other
    /// than `2^k`; then, case by case, one that does not go from the summand
    /// of the inputs to one summand, the summand of the first case.
    pub fn case(
        sorts: impl IntoIterator<Item = S>,
        conditions: impl IntoIterator<Item = usize>,
        inputs: impl IntoIterator<Item = usize>,
        cases: impl IntoIterator<Item = Self>,
    ) -> Result<Self, String>
    where
        D: Symmetric<Gen = S>,
        D::Error: Debug,
        S: Clone + PartialEq + Boolean,
    {
        let sorts: Vec<S> = sorts.into_iter().collect();
        let conditions: Vec<usize> = conditions.into_iter().collect();
        let inputs: Vec<usize> = inputs.into_iter().collect();
        let cases: Vec<Self> = cases.into_iter().collect();
        let n = sorts.len();
        let order: Vec<usize> = conditions.iter().chain(&inputs).copied().collect();
        let mut given = vec![false; n];
        for &p in &order {
            if p >= n {
                return Err(format!(
                    "position {p} is out of range: the summand has {n} sorts"
                ));
            }
            if mem::replace(&mut given[p], true) {
                return Err(format!("position {p} is given twice"));
            }
        }
        if let Some(p) = given.iter().position(|&g| !g) {
            return Err(format!(
                "position {p} is given neither as a condition nor as an input"
            ));
        }
        if let Some(&p) = conditions.iter().find(|&&p| sorts[p] != S::boolean()) {
            return Err(format!(
                "position {p} is a condition, but its sort is not the boolean one"
            ));
        }
        let k = conditions.len();
        let count = u32::try_from(k).ok().and_then(|k| 1_usize.checked_shl(k));
        if count != Some(cases.len()) {
            return Err(format!(
                "{k} conditions need 2^{k} cases, but there are {}",
                cases.len()
            ));
        }
        let rest: Mono<S> = inputs.iter().map(|&p| sorts[p].clone()).collect();
        for (i, case) in cases.iter().enumerate() {
            let enters =
                case.inputs.len() == 1 && *case.hypergraph.vertex_label(case.inputs[0]) == rest;
            if !enters {
                return Err(format!(
                    "case {i} does not go from the one summand of the inputs"
                ));
            }
            let [output] = case.outputs[..] else {
                return Err(format!("case {i} does not go to one summand"));
            };
            // Case 0 has passed these checks, so it has one output.
            let first = &cases[0];
            if case.hypergraph.vertex_label(output)
                != first.hypergraph.vertex_label(first.outputs[0])
            {
                return Err(format!("case {i} goes to another summand than case 0"));
            }
        }
        let q = cases[0]
            .hypergraph
            .vertex_label(cases[0].outputs[0])
            .clone();
        // The booleans first, in the order of the conditions, then the inputs.
        let mut tape = if order.iter().enumerate().all(|(i, &p)| i == p) {
            Self::identity([sorts.into_iter().collect()])
        } else {
            Self::diagram(D::permutation(sorts, order).map_err(|e| format!("{e:?}"))?)
        };
        // Level `j` splits each of the `2^j` paths on its first boolean.
        for j in 0..k {
            let remaining: Vec<S> = (std::iter::repeat_n(S::boolean(), k - j - 1))
                .chain(rest.iter().cloned())
                .collect();
            let level = (0..1_usize << j)
                .map(|_| Self::split(remaining.iter().cloned(), 0))
                .sum::<Result<Self, String>>()?;
            tape = tape.compose(level)?;
        }
        let paths = cases.len();
        let branches: Self = cases.into_iter().sum();
        let merge = Self::route_unchecked([q], std::iter::repeat_n(0, paths));
        tape.compose(branches)?.compose(merge)
    }
}

#[cfg(test)]
mod tests;
