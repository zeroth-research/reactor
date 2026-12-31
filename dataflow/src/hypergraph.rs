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
//! # Visibility
//!
//! Hypergraphs are internal to this crate, as storage for its diagrams:
//! outside the crate, a diagram is built only from the combinators of its
//! type, which keep it well formed.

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
}

#[cfg(test)]
mod tests {
    //! Tests for hypergraphs, rule by rule as the module documentation states
    //! them. Vertex labels are letters, and hyperedge labels the names of
    //! operations, except where the labels come from a boundary.

    use super::{Edge, Hypergraph, Vertex};
    use base::mono;
    use base::mono::Mono;
    use base::poly::Poly;

    /// The hypergraphs of most tests: vertices labelled by letters, hyperedges
    /// by names.
    type TestHypergraph = Hypergraph<char, &'static str>;

    /// Builds a hypergraph from the labels of its vertices and its hyperedges,
    /// each a label, its sources and its targets, by vertex number.
    fn graph(vertices: &str, edges: &[(&'static str, &[usize], &[usize])]) -> TestHypergraph {
        let mut g = TestHypergraph::new();
        g.add_vertices(vertices.chars());
        for &(label, sources, targets) in edges {
            g.add_edge(
                label,
                sources.iter().map(|&v| Vertex(v)),
                targets.iter().map(|&v| Vertex(v)),
            );
        }
        g
    }

    /// The vertices with the numbers `numbers`.
    fn vertices(numbers: &[usize]) -> Vec<Vertex> {
        numbers.iter().map(|&v| Vertex(v)).collect()
    }

    /// Building and reading.
    mod build {
        use super::*;

        #[test]
        fn a_new_graph_is_empty() {
            let g = TestHypergraph::new();
            assert_eq!(g.vertex_count(), 0);
            assert_eq!(g.edges().len(), 0);
            assert_eq!(g.edges().count(), 0);
            assert_eq!(TestHypergraph::default(), g);
        }

        #[test]
        fn numbers_vertices_in_the_order_they_are_added() {
            let mut g = TestHypergraph::new();
            assert_eq!(g.add_vertex('x'), Vertex(0));
            assert_eq!(g.add_vertex('y'), Vertex(1));
            assert_eq!(g.add_vertex('x'), Vertex(2));
            assert_eq!(g.vertex_count(), 3);
            assert_eq!(*g.vertex_label(Vertex(0)), 'x');
            assert_eq!(*g.vertex_label(Vertex(1)), 'y');
            assert_eq!(*g.vertex_label(Vertex(2)), 'x');
        }

        #[test]
        fn adds_a_list_of_vertices_after_the_existing_ones() {
            let mut g = TestHypergraph::new();
            g.add_vertex('x');
            assert_eq!(g.add_vertices(['y', 'z']), [Vertex(1), Vertex(2)]);
            assert_eq!(g.vertex_count(), 3);
            assert_eq!(*g.vertex_label(Vertex(1)), 'y');
            assert_eq!(*g.vertex_label(Vertex(2)), 'z');
        }

        #[test]
        fn adds_no_vertex_for_an_empty_list() {
            let mut g = TestHypergraph::new();
            g.add_vertex('x');
            assert_eq!(g.add_vertices([]), []);
            assert_eq!(g.vertex_count(), 1);
        }

        /// The sorts of the boundaries.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Sort {
            Int,
            Bool,
        }

        #[test]
        fn takes_the_sorts_of_a_product_as_labels() {
            let mut g = Hypergraph::<Sort, ()>::new();
            let vs = g.add_vertices(mono![Sort::Int, Sort::Bool, Sort::Int]);
            assert_eq!(vs, [Vertex(0), Vertex(1), Vertex(2)]);
            let labels: Mono<Sort> = vs.iter().map(|&v| *g.vertex_label(v)).collect();
            assert_eq!(labels, mono![Sort::Int, Sort::Bool, Sort::Int]);
        }

        #[test]
        fn takes_no_label_from_the_unit_product() {
            let mut g = Hypergraph::<Sort, ()>::new();
            assert_eq!(g.add_vertices(Mono::unit()), []);
            assert_eq!(g.vertex_count(), 0);
        }

        #[test]
        fn takes_the_products_of_a_sum_as_labels() {
            let mut g = Hypergraph::<Mono<Sort>, ()>::new();
            let sum: Poly<Sort> = [mono![Sort::Int, Sort::Bool], Mono::unit()]
                .into_iter()
                .collect();
            let vs = g.add_vertices(sum.clone());
            assert_eq!(vs, [Vertex(0), Vertex(1)]);
            assert_eq!(*g.vertex_label(Vertex(0)), mono![Sort::Int, Sort::Bool]);
            assert_eq!(*g.vertex_label(Vertex(1)), Mono::unit());
            let labels: Poly<Sort> = vs.iter().map(|&v| g.vertex_label(v).clone()).collect();
            assert_eq!(labels, sum);
        }

        #[test]
        fn takes_no_label_from_the_empty_sum() {
            let mut g = Hypergraph::<Mono<Sort>, ()>::new();
            assert_eq!(g.add_vertices(Poly::zero()), []);
            assert_eq!(g.vertex_count(), 0);
        }

        #[test]
        fn numbers_edges_in_the_order_they_are_added() {
            let mut g = TestHypergraph::new();
            let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
            assert_eq!(g.add_edge("f", [x], [y]), Edge(0));
            assert_eq!(g.add_edge("g", [y], [x]), Edge(1));
            assert_eq!(g.edges().len(), 2);
            assert_eq!(*g.edge_label(Edge(0)), "f");
            assert_eq!(*g.edge_label(Edge(1)), "g");
        }

        #[test]
        fn keeps_the_order_of_sources_and_targets() {
            let mut g = TestHypergraph::new();
            let [x, y, z] = [g.add_vertex('x'), g.add_vertex('y'), g.add_vertex('z')];
            let e = g.add_edge("f", [z, x], [y, x, z]);
            assert_eq!(g.sources(e), [z, x]);
            assert_eq!(g.targets(e), [y, x, z]);
        }

        #[test]
        fn a_vertex_may_repeat_in_a_list() {
            let mut g = TestHypergraph::new();
            let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
            let e = g.add_edge("mul", [x, x], [y, y]);
            assert_eq!(g.sources(e), [x, x]);
            assert_eq!(g.targets(e), [y, y]);
        }

        #[test]
        fn a_vertex_may_be_a_source_and_a_target_of_one_edge() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            let e = g.add_edge("f", [x], [x]);
            assert_eq!(g.sources(e), [x]);
            assert_eq!(g.targets(e), [x]);
        }

        #[test]
        fn a_vertex_may_belong_to_several_edges_or_to_none() {
            let mut g = TestHypergraph::new();
            let [x, y, z, unused] = ['x', 'y', 'z', 'u'].map(|l| g.add_vertex(l));
            let f = g.add_edge("f", [x], [y]);
            let h = g.add_edge("h", [x, y], [z]);
            assert_eq!(g.sources(f), [x]);
            assert_eq!(g.sources(h), [x, y]);
            assert_eq!(g.vertex_count(), 4);
            assert!(
                g.edges()
                    .all(|e| !g.sources(e).contains(&unused) && !g.targets(e).contains(&unused))
            );
        }

        #[test]
        fn an_edge_may_have_no_sources_or_no_targets() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            let constant = g.add_edge("one", [], [x]);
            let sink = g.add_edge("print", [x], []);
            let nothing = g.add_edge("skip", [], []);
            assert_eq!(g.sources(constant), []);
            assert_eq!(g.targets(constant), [x]);
            assert_eq!(g.sources(sink), [x]);
            assert_eq!(g.targets(sink), []);
            assert_eq!(g.sources(nothing), []);
            assert_eq!(g.targets(nothing), []);
        }

        #[test]
        fn allows_cycles() {
            let mut g = TestHypergraph::new();
            let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
            let f = g.add_edge("f", [x], [y]);
            let h = g.add_edge("h", [y], [x]);
            assert_eq!((g.sources(f), g.targets(f)), (&[x][..], &[y][..]));
            assert_eq!((g.sources(h), g.targets(h)), (&[y][..], &[x][..]));
        }

        #[test]
        fn an_edge_may_use_vertices_added_after_other_edges() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            g.add_edge("f", [x], []);
            let y = g.add_vertex('y');
            let h = g.add_edge("h", [y], [x]);
            assert_eq!(g.sources(h), [y]);
            assert_eq!(g.targets(h), [x]);
        }

        #[test]
        fn lists_every_edge_in_order() {
            let mut g = TestHypergraph::new();
            g.add_edge("f", [], []);
            g.add_edge("g", [], []);
            assert!(g.edges().eq([Edge(0), Edge(1)]));
            assert_eq!(g.edges().len(), 2);
        }

        #[test]
        fn edges_can_be_added_while_walking_the_edges() {
            let mut g = TestHypergraph::new();
            let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
            g.add_edge("f", [x], [y]);
            g.add_edge("g", [y], [x]);
            for e in g.edges() {
                let (label, sources, targets) = (
                    *g.edge_label(e),
                    g.sources(e).to_vec(),
                    g.targets(e).to_vec(),
                );
                g.add_edge(label, targets, sources);
            }
            assert_eq!(g.edges().len(), 4);
            assert_eq!(
                (g.sources(Edge(2)), g.targets(Edge(2))),
                (&[y][..], &[x][..])
            );
            assert_eq!(
                (g.sources(Edge(3)), g.targets(Edge(3))),
                (&[x][..], &[y][..])
            );
        }

        #[test]
        fn graphs_built_alike_are_equal() {
            let build = || {
                let mut g = TestHypergraph::new();
                let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
                g.add_edge("f", [x], [y]);
                g
            };
            assert_eq!(build(), build());
        }

        #[test]
        fn graphs_numbered_differently_are_not_equal() {
            // x → y with f, once with x added first and once with y added first.
            let mut first = TestHypergraph::new();
            let [x, y] = [first.add_vertex('x'), first.add_vertex('y')];
            first.add_edge("f", [x], [y]);
            let mut second = TestHypergraph::new();
            let [y, x] = [second.add_vertex('y'), second.add_vertex('x')];
            second.add_edge("f", [x], [y]);
            assert_ne!(first, second);
        }

        #[test]
        fn graphs_with_different_labels_are_not_equal() {
            let mut first = TestHypergraph::new();
            let x = first.add_vertex('x');
            first.add_edge("f", [x], []);
            let mut second = first.clone();
            second.add_vertex('y');
            assert_ne!(first, second);
            let mut third = TestHypergraph::new();
            let x = third.add_vertex('x');
            third.add_edge("g", [x], []);
            assert_ne!(first, third);
        }

        #[test]
        fn equal_graphs_hash_alike() {
            use std::collections::HashSet;
            let build = |edge| {
                let mut g = TestHypergraph::new();
                let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
                g.add_edge(edge, [x], [y]);
                g
            };
            let graphs: HashSet<TestHypergraph> = [build("f"), build("f"), build("g")].into();
            assert_eq!(graphs.len(), 2);
            assert!(graphs.contains(&build("f")));
            assert!(graphs.contains(&build("g")));
        }

        /// A label with no traits at all.
        struct Opaque;

        #[test]
        fn needs_nothing_of_its_labels() {
            let mut g = Hypergraph::<Opaque, Opaque>::default();
            let [x, y] = [g.add_vertex(Opaque), g.add_vertex(Opaque)];
            let e = g.add_edge(Opaque, [x], [y]);
            let _: &Opaque = g.vertex_label(x);
            let _: &Opaque = g.edge_label(e);
            assert_eq!(g.sources(e), [x]);
            assert_eq!(g.targets(e), [y]);
        }

        #[test]
        #[should_panic(expected = "Vertex(1) is out of range")]
        fn an_edge_from_an_unknown_vertex_panics() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            g.add_edge("f", [x, Vertex(1)], [x]);
        }

        #[test]
        #[should_panic(expected = "Vertex(3) is out of range")]
        fn an_edge_to_an_unknown_vertex_panics() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            g.add_edge("f", [x], [Vertex(3)]);
        }

        #[test]
        fn an_edge_that_panics_is_not_added() {
            let mut g = TestHypergraph::new();
            let x = g.add_vertex('x');
            let before = g.clone();
            let added = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.add_edge("f", [x], [Vertex(1)]);
            }));
            assert!(added.is_err());
            assert_eq!(g, before);
        }

        #[test]
        #[should_panic]
        fn the_label_of_an_unknown_vertex_panics() {
            let mut g = TestHypergraph::new();
            g.add_vertex('x');
            g.vertex_label(Vertex(1));
        }

        #[test]
        #[should_panic]
        fn the_label_of_an_unknown_edge_panics() {
            TestHypergraph::new().edge_label(Edge(0));
        }

        #[test]
        #[should_panic]
        fn the_sources_of_an_unknown_edge_panic() {
            TestHypergraph::new().sources(Edge(0));
        }

        #[test]
        #[should_panic]
        fn the_targets_of_an_unknown_edge_panic() {
            TestHypergraph::new().targets(Edge(0));
        }
    }

    /// Changing labels.
    mod map {
        use super::*;

        #[test]
        fn map_changes_the_labels_and_keeps_numbers_and_lists() {
            let mut g = TestHypergraph::new();
            let [x, y, z] = [g.add_vertex('x'), g.add_vertex('y'), g.add_vertex('z')];
            g.add_edge("f", [x, x], [y]);
            g.add_edge("gh", [z], []);
            let m: Hypergraph<String, usize> = g.map(|v| v.to_uppercase().collect(), str::len);
            assert_eq!(m.vertex_count(), 3);
            assert_eq!(m.edges().len(), 2);
            assert_eq!(*m.vertex_label(x), "X");
            assert_eq!(*m.vertex_label(y), "Y");
            assert_eq!(*m.vertex_label(z), "Z");
            assert_eq!(*m.edge_label(Edge(0)), 1);
            assert_eq!(*m.edge_label(Edge(1)), 2);
            assert_eq!(
                (m.sources(Edge(0)), m.targets(Edge(0))),
                (&[x, x][..], &[y][..])
            );
            assert_eq!(
                (m.sources(Edge(1)), m.targets(Edge(1))),
                (&[z][..], &[][..])
            );
        }

        #[test]
        fn map_visits_vertices_then_edges_in_order() {
            let mut g = TestHypergraph::new();
            let [x, y] = [g.add_vertex('x'), g.add_vertex('y')];
            g.add_edge("f", [x], [y]);
            g.add_edge("g", [y], [x]);
            let visits = std::cell::RefCell::new(Vec::new());
            let _ = g.map(
                |v| visits.borrow_mut().push(v.to_string()),
                |e| visits.borrow_mut().push(e.to_string()),
            );
            assert_eq!(visits.into_inner(), ["x", "y", "f", "g"]);
        }

        #[test]
        fn map_of_the_empty_graph_is_empty() {
            let m: Hypergraph<u8, u8> = TestHypergraph::new().map(|_| 0, |_| 0);
            assert_eq!(m, Hypergraph::new());
        }

        #[test]
        fn map_needs_nothing_of_its_labels() {
            struct Before;
            struct After;
            let mut g = Hypergraph::<Before, Before>::new();
            let x = g.add_vertex(Before);
            g.add_edge(Before, [x], [x]);
            let m: Hypergraph<After, After> = g.map(|Before| After, |Before| After);
            assert_eq!(m.vertex_count(), 1);
            assert_eq!(m.sources(Edge(0)), [x]);
        }
    }
}
