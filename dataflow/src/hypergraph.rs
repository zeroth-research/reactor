//! Hypergraphs whose vertices and hyperedges carry labels.
//!
//! A hypergraph has a finite set of **vertices** and a finite set of
//! **hyperedges**. Each hyperedge has an ordered list of **source** vertices
//! and an ordered list of **target** vertices. Every vertex carries a label
//! of type `V`, and every hyperedge a label of type `E`.
//!
//! # Numbering
//!
//! Vertices and hyperedges are numbered from `0`, in the order they are
//! added, and referred to by their number: a [`Vertex`] or an [`Edge`]. A
//! number means something only in the hypergraph it was issued by. The
//! hypergraph checks that every vertex it is given is in range, not that it
//! was issued by the same hypergraph.
//!
//! # Equality
//!
//! Two hypergraphs are equal when they have the same labels and the same
//! lists under the same numbering. Hypergraphs that differ only in how they
//! are numbered are isomorphic, but not equal. Hashing, when the labels can
//! be hashed, agrees with this equality.
//!
//! # Gluing
//!
//! Two operations glue hypergraphs together:
//!
//! - the [disjoint union](Hypergraph::disjoint_union) puts two hypergraphs
//!   side by side, the second numbered after the first;
//! - the quotient makes some vertices one, and returns where each vertex
//!   went: [`quotient_with`](Hypergraph::quotient_with) labels each new vertex
//!   as the caller chooses, and [`quotient`](Hypergraph::quotient) requires
//!   the vertices made one to have the same label, which they keep. Their
//!   forms [`try_quotient_with`](Hypergraph::try_quotient_with) and
//!   [`try_quotient`](Hypergraph::try_quotient) may fail, and give the
//!   hypergraph back when they do.
//!
//! Gluing two hypergraphs along some of their vertices is their disjoint
//! union, then the quotient by the pairs of vertices to glue.
//!
//! # Visibility
//!
//! Hypergraphs are internal to this crate, as storage for its diagrams:
//! outside the crate, a diagram is built only from the combinators of its
//! type, which keep it well formed.

use std::error::Error;
use std::fmt;
use std::iter;

use union_find::{QuickUnionUf, UnionBySize, UnionFind};

/// A vertex of a [`Hypergraph`]: its number, in the order the vertices were
/// added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Vertex(pub usize);

/// A hyperedge of a [`Hypergraph`]: its number, in the order the hyperedges
/// were added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Edge(pub usize);

/// A hypergraph with vertex labels of type `V` and hyperedge labels of type
/// `E` (see the [module documentation](self)).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Hypergraph<V, E> {
    /// The label of each vertex.
    vertices: Vec<V>,
    /// Each hyperedge, with its label and its lists.
    edges: Vec<Hyperedge<E>>,
}

/// A hyperedge, as stored: its label and its two lists of vertices.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Hyperedge<E> {
    label: E,
    sources: Vec<Vertex>,
    targets: Vec<Vertex>,
}

/// The empty hypergraph, as [`Hypergraph::new`].
impl<V, E> Default for Hypergraph<V, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, E> Hypergraph<V, E> {
    /// The empty hypergraph: no vertices and no hyperedges.
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// The number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// The number of hyperedges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Adds a vertex labelled `label`, and returns it: it is numbered after
    /// the vertices already there.
    pub fn add_vertex(&mut self, label: V) -> Vertex {
        self.vertices.push(label);
        Vertex(self.vertices.len() - 1)
    }

    /// Adds one vertex for each label of `labels`, in order, and returns them.
    pub fn add_vertices(&mut self, labels: impl IntoIterator<Item = V>) -> Vec<Vertex> {
        labels
            .into_iter()
            .map(|label| self.add_vertex(label))
            .collect()
    }

    /// Adds a hyperedge labelled `label`, from the vertices of `sources` to
    /// those of `targets`, each list in the order given, and returns it: it is
    /// numbered after the hyperedges already there.
    ///
    /// # Panics
    ///
    /// If a vertex of `sources` or `targets` is not a vertex of the
    /// hypergraph. The hypergraph is then left unchanged.
    #[track_caller]
    pub fn add_edge(
        &mut self,
        label: E,
        sources: impl IntoIterator<Item = Vertex>,
        targets: impl IntoIterator<Item = Vertex>,
    ) -> Edge {
        let sources: Vec<Vertex> = sources.into_iter().collect();
        let targets: Vec<Vertex> = targets.into_iter().collect();
        let n = self.vertices.len();
        for v in sources.iter().chain(&targets) {
            assert!(
                v.0 < n,
                "{v:?} is out of range: the hypergraph has {n} vertices"
            );
        }
        self.edges.push(Hyperedge {
            label,
            sources,
            targets,
        });
        Edge(self.edges.len() - 1)
    }

    /// The vertices, in order: those of the hypergraph when it is called.
    ///
    /// The iterator does not borrow the hypergraph, which can be changed
    /// while it is walked.
    pub fn vertices(&self) -> impl ExactSizeIterator<Item = Vertex> + use<V, E> {
        (0..self.vertices.len()).map(Vertex)
    }

    /// The hyperedges, in order: those of the hypergraph when it is called.
    ///
    /// The iterator does not borrow the hypergraph, which can be changed
    /// while it is walked.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = Edge> + use<V, E> {
        (0..self.edges.len()).map(Edge)
    }

    /// The label of vertex `v`.
    ///
    /// # Panics
    ///
    /// If `v` is not a vertex of the hypergraph.
    #[track_caller]
    pub fn vertex_label(&self, v: Vertex) -> &V {
        &self.vertices[v.0]
    }

    /// The label of hyperedge `e`.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    #[track_caller]
    pub fn edge_label(&self, e: Edge) -> &E {
        &self.edges[e.0].label
    }

    /// The sources of hyperedge `e`, in order.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    #[track_caller]
    pub fn sources(&self, e: Edge) -> &[Vertex] {
        &self.edges[e.0].sources
    }

    /// The targets of hyperedge `e`, in order.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    #[track_caller]
    pub fn targets(&self, e: Edge) -> &[Vertex] {
        &self.edges[e.0].targets
    }

    /// The same hypergraph with other labels: each vertex labelled `f(l)`
    /// instead of `l`, and each hyperedge `g(l)` instead of `l`.
    ///
    /// Numbers and lists stay as they are. `f` is called on the vertices in
    /// order, then `g` on the hyperedges in order. The labels are moved, not
    /// copied, so this needs nothing of them.
    #[must_use = "the hypergraph with the new labels is returned, and this one consumed"]
    pub fn map<V2, E2>(
        self,
        f: impl FnMut(V) -> V2,
        mut g: impl FnMut(E) -> E2,
    ) -> Hypergraph<V2, E2> {
        Hypergraph {
            vertices: self.vertices.into_iter().map(f).collect(),
            edges: self
                .edges
                .into_iter()
                .map(|e| Hyperedge {
                    label: g(e.label),
                    sources: e.sources,
                    targets: e.targets,
                })
                .collect(),
        }
    }

    /// The disjoint union of `self` and `other`: the vertices and hyperedges
    /// of `self`, then those of `other`.
    ///
    /// The vertices and hyperedges of `self` keep their numbers. Those of
    /// `other` are numbered after them, in their order: vertex `Vertex(i)` of
    /// `other` becomes `Vertex(i + n)`, where `n` is the number of vertices
    /// of `self`, and likewise for hyperedges.
    ///
    /// `self` is extended in place and `other` is moved into it, its vertex
    /// numbers shifted, so this takes time linear in the size of `other`. To build a hypergraph by
    /// repeated unions, keep the growing hypergraph as `self`.
    #[must_use = "the union is returned, and both hypergraphs consumed"]
    pub fn disjoint_union(mut self, other: Self) -> Self {
        let n = self.vertices.len();
        let shift = |vertices: Vec<Vertex>| -> Vec<Vertex> {
            vertices.into_iter().map(|v| Vertex(v.0 + n)).collect()
        };
        self.vertices.extend(other.vertices);
        self.edges
            .extend(other.edges.into_iter().map(|e| Hyperedge {
                label: e.label,
                sources: shift(e.sources),
                targets: shift(e.targets),
            }));
        self
    }

    /// The quotient of `self` by `pairs`, with its vertices labelled by
    /// `label`.
    ///
    /// The two vertices of each pair are made one, and so, through chains of
    /// pairs, are all the vertices of a class. Each class becomes a single
    /// vertex, in the place of its vertex with the smallest number, and the
    /// vertices left keep their order, numbered again from `0`: so the result
    /// does not depend on the order of the pairs. Hyperedges keep their
    /// numbers and labels, with every vertex replaced by the one it became.
    ///
    /// Each vertex of the quotient is labelled `label(members)`, where
    /// `members` lists the vertices it was made of, with their labels, by
    /// increasing number. Any label may be returned: the labels of a class
    /// need not agree.
    ///
    /// Returns the quotient, and the vertex that each vertex of `self`
    /// became, indexed by its number.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph.
    #[must_use = "the quotient is returned, and the hypergraph consumed"]
    #[track_caller]
    pub fn quotient_with(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
        label: impl FnMut(Vec<(Vertex, V)>) -> V,
    ) -> (Self, Vec<Vertex>) {
        let (class, count) = self.classes(pairs);
        let labels = members(self.vertices, &class, count)
            .into_iter()
            .map(label)
            .collect();
        Self::from_classes(labels, self.edges, class)
    }

    /// The quotient of `self` by `pairs`, as
    /// [`quotient_with`](Self::quotient_with), where labelling may fail.
    ///
    /// `label` is given the members with references to their labels, and
    /// returns the label or an error. The first error is returned with
    /// `self`, unchanged.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph.
    #[track_caller]
    pub fn try_quotient_with<X>(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
        mut label: impl FnMut(&[(Vertex, &V)]) -> Result<V, X>,
    ) -> Result<(Self, Vec<Vertex>), QuotientError<V, E, X>> {
        let (class, count) = self.classes(pairs);
        let labels: Result<Vec<V>, X> = members(self.vertices.iter(), &class, count)
            .into_iter()
            .map(|m| label(&m))
            .collect();
        match labels {
            Ok(labels) => Ok(Self::from_classes(labels, self.edges, class)),
            Err(error) => Err(QuotientError {
                hypergraph: self,
                error,
            }),
        }
    }

    /// The quotient of `self` by `pairs`, as
    /// [`quotient_with`](Self::quotient_with), where the vertices made one
    /// must have the same label. Each class keeps the label of its vertex
    /// with the smallest number.
    ///
    /// If a pair joins two vertices whose labels differ, returns an error
    /// with the first such pair and `self`, unchanged.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph, whatever the
    /// labels.
    #[track_caller]
    pub fn try_quotient(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
    ) -> Result<(Self, Vec<Vertex>), QuotientError<V, E, LabelMismatch>>
    where
        V: Eq,
    {
        let pairs: Vec<(Vertex, Vertex)> = pairs.into_iter().collect();
        let (class, count) = self.classes(pairs.iter().copied());
        let mismatch = pairs
            .into_iter()
            .find(|&(a, b)| self.vertices[a.0] != self.vertices[b.0]);
        if let Some((a, b)) = mismatch {
            return Err(QuotientError {
                hypergraph: self,
                error: LabelMismatch(a, b),
            });
        }
        // Each class keeps the label of its first vertex, the one with the
        // smallest number, which is the label of the whole class. The classes
        // are numbered in the order of their first vertices, so a vertex is
        // the first of its class exactly when its class is the next to come.
        let mut labels = Vec::with_capacity(count);
        for (v, label) in self.vertices.into_iter().enumerate() {
            if class[v] == labels.len() {
                labels.push(label);
            }
        }
        Ok(Self::from_classes(labels, self.edges, class))
    }

    /// The quotient of `self` by `pairs`, as
    /// [`try_quotient`](Self::try_quotient), but panicking instead of
    /// returning an error.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph, or if a pair
    /// joins two vertices whose labels differ.
    #[must_use = "the quotient is returned, and the hypergraph consumed"]
    #[track_caller]
    pub fn quotient(self, pairs: impl IntoIterator<Item = (Vertex, Vertex)>) -> (Self, Vec<Vertex>)
    where
        V: Eq,
    {
        match self.try_quotient(pairs) {
            Ok(quotient) => quotient,
            Err(error) => panic!("{}", error.error()),
        }
    }

    /// The class of each vertex under the equivalence that `pairs` generate,
    /// indexed by the number of the vertex, and the number of classes. The
    /// classes are numbered in the order of their vertices with the smallest
    /// number.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph.
    #[track_caller]
    fn classes(&self, pairs: impl IntoIterator<Item = (Vertex, Vertex)>) -> (Vec<usize>, usize) {
        let n = self.vertices.len();
        let mut union_find = QuickUnionUf::<UnionBySize>::new(n);
        for (a, b) in pairs {
            assert!(
                a.0 < n && b.0 < n,
                "the pair ({a:?}, {b:?}) has a vertex out of range: the hypergraph has {n} vertices"
            );
            union_find.union(a.0, b.0);
        }

        // Each class is numbered when its first vertex, the one with the
        // smallest number, is reached. `numbers` holds the number of each
        // class met so far, indexed by the root of the class.
        let mut numbers: Vec<Option<usize>> = vec![None; n];
        let mut count = 0;
        let class = (0..n)
            .map(|v| {
                let root = union_find.find(v);
                *numbers[root].get_or_insert_with(|| {
                    count += 1;
                    count - 1
                })
            })
            .collect();
        (class, count)
    }

    /// The hypergraph with the vertex labels `labels`, one for each class,
    /// and the hyperedges `edges`, with every vertex replaced by its class.
    /// Returns it with the vertex each vertex became.
    fn from_classes(
        labels: Vec<V>,
        edges: Vec<Hyperedge<E>>,
        class: Vec<usize>,
    ) -> (Self, Vec<Vertex>) {
        let map: Vec<Vertex> = class.into_iter().map(Vertex).collect();
        let rename =
            |list: Vec<Vertex>| -> Vec<Vertex> { list.into_iter().map(|v| map[v.0]).collect() };
        let edges = edges
            .into_iter()
            .map(|e| Hyperedge {
                label: e.label,
                sources: rename(e.sources),
                targets: rename(e.targets),
            })
            .collect();
        let quotient = Self {
            vertices: labels,
            edges,
        };
        (quotient, map)
    }
}

/// The members of each of the `count` classes, where vertex `v` is in class
/// `class[v]` and has the label `labels[v]`: the vertices of the class with
/// their labels, by increasing number.
fn members<T>(
    labels: impl IntoIterator<Item = T>,
    class: &[usize],
    count: usize,
) -> Vec<Vec<(Vertex, T)>> {
    let mut members: Vec<Vec<(Vertex, T)>> = iter::repeat_with(Vec::new).take(count).collect();
    for (v, label) in labels.into_iter().enumerate() {
        members[class[v]].push((Vertex(v), label));
    }
    members
}

/// A quotient that failed: the hypergraph, unchanged, and the reason.
#[derive(Clone, PartialEq, Eq)]
pub struct QuotientError<V, E, X> {
    hypergraph: Hypergraph<V, E>,
    error: X,
}

impl<V, E, X> QuotientError<V, E, X> {
    /// Why the quotient failed.
    pub fn error(&self) -> &X {
        &self.error
    }

    /// The hypergraph, unchanged.
    pub fn hypergraph(&self) -> &Hypergraph<V, E> {
        &self.hypergraph
    }

    /// The hypergraph, unchanged, given back.
    pub fn into_hypergraph(self) -> Hypergraph<V, E> {
        self.hypergraph
    }

    /// The hypergraph, unchanged, and why the quotient failed.
    pub fn into_parts(self) -> (Hypergraph<V, E>, X) {
        (self.hypergraph, self.error)
    }
}

/// Shows the reason only, so the labels need not be `Debug`, and a large
/// hypergraph is not printed with the error.
impl<V, E, X: fmt::Debug> fmt::Debug for QuotientError<V, E, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuotientError")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<V, E, X: fmt::Display> fmt::Display for QuotientError<V, E, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the quotient failed: {}", self.error)
    }
}

impl<V, E, X: fmt::Debug + fmt::Display> Error for QuotientError<V, E, X> {}

/// Two vertices whose labels differ, joined by a pair of a quotient that
/// keeps labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LabelMismatch(pub Vertex, pub Vertex);

impl fmt::Display for LabelMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the pair ({:?}, {:?}) joins vertices whose labels differ",
            self.0, self.1
        )
    }
}

impl Error for LabelMismatch {}

#[cfg(test)]
mod tests;
