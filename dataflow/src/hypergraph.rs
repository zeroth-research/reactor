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
//! [`renumber_vertices`](Hypergraph::renumber_vertices) numbers the vertices
//! again, by a permutation.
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
//!   [`try_quotient`](Hypergraph::try_quotient) may fail, with a message
//!   saying why.
//!
//! Gluing two hypergraphs along some of their vertices is their disjoint
//! union, then the quotient by the pairs of vertices to glue. When each
//! vertex of the second is glued to at most one vertex of the first,
//! [`attach`](Hypergraph::attach) does both at once, in time linear in the
//! size of the second.
//!
//! # Visibility
//!
//! Hypergraphs are internal to this crate, as storage for its diagrams:
//! outside the crate, a diagram is built only from the combinators of its
//! type, which keep it well formed.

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
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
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
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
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

    /// The same hypergraph with vertex `v` numbered `map[v.0]`.
    ///
    /// Labels move with their vertices. Hyperedges keep their numbers and
    /// labels, with their lists renumbered.
    ///
    /// # Panics
    ///
    /// If `map` is not a permutation of the vertices: if it has another
    /// length than the number of vertices, or gives a vertex out of range,
    /// or the same vertex twice.
    #[must_use = "the renumbered hypergraph is returned, and this one consumed"]
    #[track_caller]
    pub fn renumber_vertices(self, map: impl IntoIterator<Item = Vertex>) -> Self {
        let map: Vec<Vertex> = map.into_iter().collect();
        let n = self.vertices.len();
        assert!(
            map.len() == n,
            "the map renumbers {} vertices, but the hypergraph has {n}",
            map.len()
        );
        let mut labels: Vec<Option<V>> = iter::repeat_with(|| None).take(n).collect();
        for (label, &v) in self.vertices.into_iter().zip(&map) {
            assert!(
                v.0 < n,
                "{v:?} is out of range: the hypergraph has {n} vertices"
            );
            let slot = &mut labels[v.0];
            assert!(
                slot.is_none(),
                "{v:?} is the new number of two vertices: the map is not a permutation"
            );
            *slot = Some(label);
        }
        // `map` has `n` distinct numbers below `n`, so every slot is filled.
        let labels = labels.into_iter().map(Option::unwrap).collect();
        // A renumbering is a quotient whose classes are single vertices, the
        // class of `v` numbered `map[v.0]`.
        let class = map.into_iter().map(|v| v.0).collect();
        Self::from_classes(labels, self.edges, class).0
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
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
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

    /// `other` added to `self`, with vertex `v` of `other` made one with
    /// vertex `glue[v.0]` of `self` when that is `Some`.
    ///
    /// The vertices and hyperedges of `self` keep their numbers and labels.
    /// The other vertices of `other`, then its hyperedges, follow in order.
    /// A glued vertex keeps the label of `self`. Several vertices of `other`
    /// may be glued to the same vertex of `self`.
    ///
    /// It is the [disjoint union](Self::disjoint_union) followed by the
    /// [quotient](Self::quotient_with) by the glued pairs, and takes time
    /// linear in the size of `other`.
    ///
    /// Returns the hypergraph, and the vertex each vertex of `other` became,
    /// indexed by its number.
    ///
    /// # Panics
    ///
    /// If `glue` has another length than the number of vertices of `other`,
    /// or gives a vertex that is not a vertex of `self`.
    #[must_use = "the hypergraph is returned, and both hypergraphs consumed"]
    #[track_caller]
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
    pub fn attach(
        mut self,
        other: Self,
        glue: impl IntoIterator<Item = Option<Vertex>>,
    ) -> (Self, Vec<Vertex>) {
        let glue: Vec<Option<Vertex>> = glue.into_iter().collect();
        let n = self.vertices.len();
        assert!(
            glue.len() == other.vertices.len(),
            "the glue has {} vertices, but the hypergraph attached has {}",
            glue.len(),
            other.vertices.len()
        );
        for v in glue.iter().flatten() {
            assert!(
                v.0 < n,
                "{v:?} is out of range: the hypergraph has {n} vertices"
            );
        }
        let mut map = Vec::with_capacity(glue.len());
        for (label, glued) in other.vertices.into_iter().zip(glue) {
            map.push(glued.unwrap_or_else(|| self.add_vertex(label)));
        }
        let rename = |mut list: Vec<Vertex>| -> Vec<Vertex> {
            for v in &mut list {
                *v = map[v.0];
            }
            list
        };
        self.edges
            .extend(other.edges.into_iter().map(|e| Hyperedge {
                label: e.label,
                sources: rename(e.sources),
                targets: rename(e.targets),
            }));
        (self, map)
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
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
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
    /// returns the label or a message saying why there is none.
    ///
    /// # Errors
    ///
    /// The first message `label` returns.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph.
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
    #[track_caller]
    pub fn try_quotient_with(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
        mut label: impl FnMut(&[(Vertex, &V)]) -> Result<V, String>,
    ) -> Result<(Self, Vec<Vertex>), String> {
        let (class, count) = self.classes(pairs);
        let labels = members(self.vertices.iter(), &class, count)
            .into_iter()
            .map(|m| label(&m))
            .collect::<Result<Vec<V>, String>>()?;
        Ok(Self::from_classes(labels, self.edges, class))
    }

    /// The quotient of `self` by `pairs`, as
    /// [`quotient_with`](Self::quotient_with), where the vertices made one
    /// must have the same label. Each class keeps the label of its vertex
    /// with the smallest number.
    ///
    /// # Errors
    ///
    /// If a pair joins two vertices whose labels differ, a message naming
    /// the first such pair.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph, whatever the
    /// labels.
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
    #[track_caller]
    pub fn try_quotient(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
    ) -> Result<(Self, Vec<Vertex>), String>
    where
        V: Eq,
    {
        let pairs: Vec<(Vertex, Vertex)> = pairs.into_iter().collect();
        let (class, count) = self.classes(pairs.iter().copied());
        let mismatch = pairs
            .into_iter()
            .find(|&(a, b)| self.vertices[a.0] != self.vertices[b.0]);
        if let Some((a, b)) = mismatch {
            return Err(format!(
                "the pair ({a:?}, {b:?}) joins vertices whose labels differ"
            ));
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
    #[allow(dead_code, reason = "general, and used by no diagram of the crate")]
    #[must_use = "the quotient is returned, and the hypergraph consumed"]
    #[track_caller]
    pub fn quotient(self, pairs: impl IntoIterator<Item = (Vertex, Vertex)>) -> (Self, Vec<Vertex>)
    where
        V: Eq,
    {
        match self.try_quotient(pairs) {
            Ok(quotient) => quotient,
            Err(error) => panic!("{error}"),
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

#[cfg(test)]
mod tests;
