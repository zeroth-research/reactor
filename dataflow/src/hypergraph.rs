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
//! - the [quotient](Hypergraph::quotient) makes some vertices one, and
//!   returns where each vertex went.
//!
//! Gluing two hypergraphs along some of their vertices is their disjoint
//! union, then the quotient by the pairs of vertices to glue.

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
    pub fn vertex_label(&self, v: Vertex) -> &V {
        &self.vertices[v.0]
    }

    /// The label of hyperedge `e`.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    pub fn edge_label(&self, e: Edge) -> &E {
        &self.edges[e.0].label
    }

    /// The sources of hyperedge `e`, in order.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    pub fn sources(&self, e: Edge) -> &[Vertex] {
        &self.edges[e.0].sources
    }

    /// The targets of hyperedge `e`, in order.
    ///
    /// # Panics
    ///
    /// If `e` is not a hyperedge of the hypergraph.
    pub fn targets(&self, e: Edge) -> &[Vertex] {
        &self.edges[e.0].targets
    }

    /// The same hypergraph with other labels: each vertex labelled `f(l)`
    /// instead of `l`, and each hyperedge `g(l)` instead of `l`.
    ///
    /// Numbers and lists stay as they are. `f` is called on the vertices in
    /// order, then `g` on the hyperedges in order. The labels are moved, not
    /// copied, so this needs nothing of them.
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
    /// `self` is extended in place and `other` is copied into it, so this
    /// takes time linear in the size of `other`. To build a hypergraph by
    /// repeated unions, keep the growing hypergraph as `self`.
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

    /// The quotient of `self` by `pairs`: the two vertices of each pair are
    /// made one, and so are, by transitivity, vertices related through a
    /// chain of pairs. Pairing a vertex with itself changes nothing, and
    /// neither the order of the pairs nor the order within a pair matters.
    ///
    /// Each class of vertices made one becomes its vertex with the smallest
    /// number, which keeps its label and its place. The vertices left keep
    /// their order, and are numbered again from `0`. The result therefore
    /// depends only on the hypergraph and on the classes the pairs generate:
    /// not on the order of the pairs, nor on how the classes are found.
    /// Hyperedges keep their numbers and labels, and every vertex in their
    /// lists is replaced by the vertex it became.
    ///
    /// Returns the quotient, and the vertex that each vertex of `self`
    /// became, indexed by the number of the vertex of `self`. Returns `None`
    /// if a pair joins two vertices whose labels differ. Labels are compared
    /// with `==`, which [`Eq`] makes an equivalence: so every vertex of a
    /// class has the same label as its vertex with the smallest number.
    ///
    /// # Panics
    ///
    /// If a vertex of a pair is not a vertex of the hypergraph.
    pub fn quotient(
        self,
        pairs: impl IntoIterator<Item = (Vertex, Vertex)>,
    ) -> Option<(Self, Vec<Vertex>)>
    where
        V: Eq,
    {
        let pairs: Vec<(Vertex, Vertex)> = pairs.into_iter().collect();
        let n = self.vertices.len();
        for &(a, b) in &pairs {
            assert!(
                a.0 < n && b.0 < n,
                "the pair ({a:?}, {b:?}) has a vertex out of range: the hypergraph has {n} vertices"
            );
        }
        for &(a, b) in &pairs {
            if self.vertices[a.0] != self.vertices[b.0] {
                return None;
            }
        }

        // The classes generated by the pairs.
        let mut classes = QuickUnionUf::<UnionBySize>::new(n);
        for (a, b) in pairs {
            classes.union(a.0, b.0);
        }

        // Each class is numbered when its first vertex, the one with the
        // smallest number, is reached: that vertex keeps its label, and the
        // other vertices of the class take its number. `numbers` holds the
        // number of each class met so far, indexed by the root of the class.
        let mut numbers: Vec<Option<Vertex>> = vec![None; n];
        let mut map: Vec<Vertex> = Vec::with_capacity(n);
        let mut vertices = Vec::new();
        for (v, label) in self.vertices.into_iter().enumerate() {
            let root = classes.find(v);
            let number = match numbers[root] {
                Some(number) => number,
                None => {
                    let number = Vertex(vertices.len());
                    numbers[root] = Some(number);
                    vertices.push(label);
                    number
                }
            };
            map.push(number);
        }
        let rename =
            |list: Vec<Vertex>| -> Vec<Vertex> { list.into_iter().map(|v| map[v.0]).collect() };
        let edges = self
            .edges
            .into_iter()
            .map(|e| Hyperedge {
                label: e.label,
                sources: rename(e.sources),
                targets: rename(e.targets),
            })
            .collect();
        Some((Self { vertices, edges }, map))
    }
}
