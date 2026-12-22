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
        assert_eq!(g.edge_count(), 0);
        assert_eq!(g.vertices().count(), 0);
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
        assert_eq!(g.edge_count(), 2);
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
    fn lists_every_vertex_and_edge_in_order() {
        let mut g = TestHypergraph::new();
        g.add_vertices(['x', 'y', 'z']);
        g.add_edge("f", [], []);
        g.add_edge("g", [], []);
        assert!(g.vertices().eq([Vertex(0), Vertex(1), Vertex(2)]));
        assert!(g.edges().eq([Edge(0), Edge(1)]));
        assert_eq!(g.vertices().len(), 3);
        assert_eq!(g.edges().len(), 2);
    }

    #[test]
    fn vertices_can_be_added_while_walking_the_vertices() {
        let mut g = TestHypergraph::new();
        g.add_vertices(['x', 'y']);
        for v in g.vertices() {
            let label = *g.vertex_label(v);
            g.add_vertex(label);
        }
        let labels: String = g.vertices().map(|v| *g.vertex_label(v)).collect();
        assert_eq!(labels, "xyxy");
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
        assert_eq!(g.edge_count(), 4);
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
        assert_eq!(m.edge_count(), 2);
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

/// Numbering vertices again.
mod renumber {
    use super::*;

    #[test]
    fn the_identity_changes_nothing() {
        let g = graph("xyz", &[("f", &[0, 1], &[2]), ("g", &[2], &[])]);
        assert_eq!(g.clone().renumber_vertices(vertices(&[0, 1, 2])), g);
    }

    #[test]
    fn labels_move_with_their_vertices_and_lists_are_renamed() {
        let g = graph("xyz", &[("f", &[0, 0], &[1]), ("g", &[2], &[0])]);
        let expected = graph("yzx", &[("f", &[2, 2], &[0]), ("g", &[1], &[2])]);
        assert_eq!(g.renumber_vertices(vertices(&[2, 0, 1])), expected);
    }

    #[test]
    fn edges_keep_their_numbers_and_labels() {
        let g = graph(
            "xy",
            &[("f", &[0], &[1]), ("g", &[1], &[0]), ("h", &[], &[])],
        );
        let r = g.renumber_vertices(vertices(&[1, 0]));
        assert_eq!(r.edge_count(), 3);
        assert_eq!(
            r.edges().map(|e| *r.edge_label(e)).collect::<Vec<_>>(),
            ["f", "g", "h"]
        );
    }

    #[test]
    fn renumbering_by_the_inverse_gives_the_graph_back() {
        let g = graph("wxyz", &[("f", &[3, 1], &[0, 2]), ("g", &[0], &[3])]);
        let map = vertices(&[2, 3, 1, 0]);
        let inverse = vertices(&[3, 2, 0, 1]);
        assert_eq!(
            g.clone().renumber_vertices(map).renumber_vertices(inverse),
            g
        );
    }

    #[test]
    fn renumbering_the_empty_graph_gives_it_back() {
        assert_eq!(
            TestHypergraph::new().renumber_vertices([]),
            TestHypergraph::new()
        );
    }

    #[test]
    fn renumbering_needs_nothing_of_its_labels() {
        struct Label(u8);
        let mut g = Hypergraph::<Label, Label>::new();
        let [x, y] = [g.add_vertex(Label(0)), g.add_vertex(Label(1))];
        g.add_edge(Label(2), [x], [y]);
        let r = g.renumber_vertices([y, x]);
        assert_eq!(r.vertex_label(x).0, 1);
        assert_eq!(r.vertex_label(y).0, 0);
        assert_eq!(
            (r.sources(Edge(0)), r.targets(Edge(0))),
            (&[y][..], &[x][..])
        );
    }

    #[test]
    #[should_panic(expected = "the map renumbers 1 vertices, but the hypergraph has 2")]
    fn a_short_map_panics() {
        let _ = graph("xy", &[]).renumber_vertices(vertices(&[0]));
    }

    #[test]
    #[should_panic(expected = "the map renumbers 3 vertices, but the hypergraph has 2")]
    fn a_long_map_panics() {
        let _ = graph("xy", &[]).renumber_vertices(vertices(&[0, 1, 2]));
    }

    #[test]
    #[should_panic(expected = "Vertex(2) is out of range")]
    fn a_vertex_out_of_range_panics() {
        let _ = graph("xy", &[]).renumber_vertices(vertices(&[2, 0]));
    }

    #[test]
    #[should_panic(expected = "Vertex(1) is the new number of two vertices")]
    fn a_repeated_vertex_panics() {
        let _ = graph("xy", &[]).renumber_vertices(vertices(&[1, 1]));
    }
}

/// Disjoint unions.
mod union {
    use super::*;

    #[test]
    fn union_puts_the_second_graph_after_the_first() {
        let first = graph("xy", &[("f", &[0], &[1])]);
        let second = graph("zw", &[("g", &[1, 0], &[1]), ("h", &[], &[0])]);
        let expected = graph(
            "xyzw",
            &[("f", &[0], &[1]), ("g", &[3, 2], &[3]), ("h", &[], &[2])],
        );
        assert_eq!(first.disjoint_union(second), expected);
    }

    #[test]
    fn union_with_the_empty_graph_changes_nothing() {
        let g = graph("xy", &[("f", &[0, 0], &[1])]);
        assert_eq!(g.clone().disjoint_union(TestHypergraph::new()), g);
        assert_eq!(TestHypergraph::new().disjoint_union(g.clone()), g);
    }

    #[test]
    fn union_is_associative() {
        let a = graph("x", &[("f", &[0], &[0])]);
        let b = graph("yz", &[("g", &[1], &[0])]);
        let c = graph("w", &[("h", &[], &[0])]);
        let left = a
            .clone()
            .disjoint_union(b.clone())
            .disjoint_union(c.clone());
        let right = a.disjoint_union(b.disjoint_union(c));
        assert_eq!(left, right);
    }

    #[test]
    fn union_needs_nothing_of_its_labels() {
        struct Opaque;
        let mut first = Hypergraph::<Opaque, Opaque>::new();
        let x = first.add_vertex(Opaque);
        first.add_edge(Opaque, [x], [x]);
        let mut second = Hypergraph::<Opaque, Opaque>::new();
        let y = second.add_vertex(Opaque);
        second.add_edge(Opaque, [y], []);
        let g = first.disjoint_union(second);
        assert_eq!(g.vertex_count(), 2);
        assert_eq!(g.sources(Edge(1)), [Vertex(1)]);
    }
}

/// Attaching a hypergraph to another at some of its vertices.
mod attach {
    use super::*;

    #[test]
    fn glued_vertices_become_those_of_the_first_and_the_rest_follow() {
        let first = graph("xy", &[("f", &[0], &[1])]);
        let second = graph("abc", &[("g", &[0, 1], &[2]), ("h", &[2], &[0])]);
        let (g, map) = first.attach(second, [Some(Vertex(1)), None, None]);
        let expected = graph(
            "xybc",
            &[("f", &[0], &[1]), ("g", &[1, 2], &[3]), ("h", &[3], &[1])],
        );
        assert_eq!(g, expected);
        assert_eq!(map, vertices(&[1, 2, 3]));
    }

    #[test]
    fn a_glued_vertex_takes_the_label_of_the_first() {
        let (g, _) = graph("x", &[]).attach(graph("a", &[]), [Some(Vertex(0))]);
        assert_eq!(g, graph("x", &[]));
    }

    #[test]
    fn several_vertices_may_be_glued_to_one() {
        let second = graph("ab", &[("g", &[0, 1], &[])]);
        let (g, map) = graph("x", &[]).attach(second, [Some(Vertex(0)); 2]);
        assert_eq!(g, graph("x", &[("g", &[0, 0], &[])]));
        assert_eq!(map, vertices(&[0, 0]));
    }

    #[test]
    fn with_no_vertex_glued_is_the_disjoint_union() {
        let first = graph("xy", &[("f", &[0], &[1])]);
        let second = graph("zw", &[("g", &[1, 0], &[1]), ("h", &[], &[0])]);
        let (g, map) = first.clone().attach(second.clone(), [None, None]);
        assert_eq!(g, first.disjoint_union(second));
        assert_eq!(map, vertices(&[2, 3]));
    }

    #[test]
    fn is_the_union_then_the_quotient_keeping_the_labels_of_the_first() {
        let first = graph("xyz", &[("f", &[0], &[1, 2])]);
        let second = graph("abcd", &[("g", &[2, 0], &[1]), ("h", &[1, 3], &[])]);
        let glue = [Some(Vertex(2)), None, Some(Vertex(0)), Some(Vertex(2))];
        let (attached, map) = first.clone().attach(second.clone(), glue);
        let pairs = glue
            .iter()
            .enumerate()
            .filter_map(|(v, glued)| glued.map(|w| (w, Vertex(3 + v))));
        let (quotient, quotient_map) = first
            .disjoint_union(second)
            .quotient_with(pairs, |members| members[0].1);
        assert_eq!(attached, quotient);
        assert_eq!(map, quotient_map[3..]);
    }

    #[test]
    fn attaching_the_empty_graph_changes_nothing() {
        let g = graph("xy", &[("f", &[0, 0], &[1])]);
        let (attached, map) = g.clone().attach(TestHypergraph::new(), []);
        assert_eq!(attached, g);
        assert_eq!(map, vertices(&[]));
    }

    #[test]
    fn attaching_needs_nothing_of_its_labels() {
        struct Opaque;
        let mut first = Hypergraph::<Opaque, Opaque>::new();
        let x = first.add_vertex(Opaque);
        let mut second = Hypergraph::<Opaque, Opaque>::new();
        let [a, b] = [second.add_vertex(Opaque), second.add_vertex(Opaque)];
        second.add_edge(Opaque, [a], [b]);
        let (g, _) = first.attach(second, [Some(x), None]);
        assert_eq!(g.vertex_count(), 2);
        assert_eq!(
            (g.sources(Edge(0)), g.targets(Edge(0))),
            (&[x][..], &[Vertex(1)][..])
        );
    }

    #[test]
    #[should_panic(expected = "the glue has 1 vertices, but the hypergraph attached has 2")]
    fn a_short_glue_panics() {
        let _ = graph("x", &[]).attach(graph("ab", &[]), [None]);
    }

    #[test]
    #[should_panic(expected = "Vertex(1) is out of range: the hypergraph has 1 vertices")]
    fn a_glued_vertex_out_of_range_panics() {
        let _ = graph("x", &[]).attach(graph("a", &[]), [Some(Vertex(1))]);
    }
}

/// Quotients.
mod quotient {
    use super::*;

    #[test]
    fn quotient_by_no_pairs_changes_nothing() {
        let g = graph("xyx", &[("f", &[0, 2], &[1])]);
        let (q, map) = g.clone().quotient([]);
        assert_eq!(q, g);
        assert_eq!(map, vertices(&[0, 1, 2]));
    }

    #[test]
    fn quotient_of_the_empty_graph_is_empty() {
        let (q, map) = TestHypergraph::new().quotient([]);
        assert_eq!(q, TestHypergraph::new());
        assert_eq!(map, vertices(&[]));
    }

    #[test]
    fn quotient_of_one_pair_makes_one_vertex() {
        let g = graph("xyx", &[("f", &[0, 2], &[1])]);
        let (q, map) = g.quotient([(Vertex(0), Vertex(2))]);
        assert_eq!(q, graph("xy", &[("f", &[0, 0], &[1])]));
        assert_eq!(map, vertices(&[0, 1, 0]));
    }

    #[test]
    fn quotient_follows_chains_of_pairs() {
        let g = graph("xxxy", &[("f", &[0, 1, 2], &[3])]);
        let expected = graph("xy", &[("f", &[0, 0, 0], &[1])]);
        for pairs in [[(0, 1), (1, 2)], [(0, 1), (2, 1)], [(2, 1), (1, 0)]] {
            let (q, map) = g
                .clone()
                .quotient(pairs.map(|(a, b)| (Vertex(a), Vertex(b))));
            assert_eq!(q, expected, "pairs {pairs:?}");
            assert_eq!(map, vertices(&[0, 0, 0, 1]), "pairs {pairs:?}");
        }
    }

    #[test]
    fn a_pair_of_a_vertex_with_itself_changes_nothing() {
        let g = graph("xy", &[("f", &[0], &[1])]);
        let (q, map) = g.clone().quotient([(Vertex(1), Vertex(1))]);
        assert_eq!(q, g);
        assert_eq!(map, vertices(&[0, 1]));
    }

    #[test]
    fn the_order_and_orientation_of_pairs_do_not_matter() {
        let g = graph("xyxy", &[("f", &[0, 1], &[2, 3])]);
        let expected = g
            .clone()
            .quotient([(Vertex(0), Vertex(2)), (Vertex(1), Vertex(3))]);
        let swapped = g
            .clone()
            .quotient([(Vertex(3), Vertex(1)), (Vertex(2), Vertex(0))]);
        assert_eq!(swapped, expected);
        assert_eq!(expected.0, graph("xy", &[("f", &[0, 1], &[0, 1])]));
    }

    #[test]
    fn each_class_keeps_the_place_of_its_smallest_vertex() {
        // Classes {0, 3} and {1, 2, 4}, and 5 alone: 0 stays first, 1 second,
        // and 5 comes last.
        let g = graph("abbabc", &[("f", &[5, 4, 3, 2, 1, 0], &[])]);
        let pairs = [(3, 0), (4, 2), (2, 1)].map(|(a, b)| (Vertex(a), Vertex(b)));
        let (q, map) = g.quotient(pairs);
        assert_eq!(map, vertices(&[0, 1, 1, 0, 1, 2]));
        assert_eq!(q, graph("abc", &[("f", &[2, 1, 0, 1, 1, 0], &[])]));
    }

    #[test]
    fn each_class_keeps_the_label_of_its_smallest_vertex() {
        // Labels equal by their letter alone, told apart by their mark.
        #[derive(Clone, Copy, Debug)]
        struct Marked(char, u8);
        impl PartialEq for Marked {
            fn eq(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }
        impl Eq for Marked {}

        let mut g = Hypergraph::<Marked, ()>::new();
        g.add_vertices([Marked('x', 0), Marked('x', 1), Marked('x', 2)]);
        let (q, _) = g.quotient([(Vertex(2), Vertex(1)), (Vertex(1), Vertex(0))]);
        assert_eq!(q.vertex_label(Vertex(0)).1, 0);
    }

    #[test]
    fn edges_keep_their_numbers_and_labels() {
        let g = graph(
            "xxy",
            &[("f", &[0], &[2]), ("g", &[1], &[2]), ("h", &[2], &[0, 1])],
        );
        let (q, _) = g.quotient([(Vertex(0), Vertex(1))]);
        assert_eq!(
            q,
            graph(
                "xy",
                &[("f", &[0], &[1]), ("g", &[0], &[1]), ("h", &[1], &[0, 0])]
            )
        );
    }

    #[test]
    #[should_panic(expected = "the pair (Vertex(0), Vertex(2)) joins vertices whose labels differ")]
    fn quotient_of_different_labels_panics() {
        let _ = graph("xxy", &[]).quotient([(Vertex(0), Vertex(2))]);
    }

    #[test]
    fn quotient_twice_is_quotient_by_both() {
        let g = graph("xxyyx", &[("f", &[0, 2], &[1, 3]), ("g", &[4], &[2])]);
        let first = [(Vertex(0), Vertex(4))];
        let second = [(Vertex(1), Vertex(4)), (Vertex(2), Vertex(3))];
        let (once, map) = g.clone().quotient(first);
        let (twice, map_again) = once.quotient(second.map(|(a, b)| (map[a.0], map[b.0])));
        let (both, map_both) = g.quotient(first.into_iter().chain(second));
        assert_eq!(twice, both);
        let composed: Vec<Vertex> = map.iter().map(|v| map_again[v.0]).collect();
        assert_eq!(composed, map_both);
    }

    #[test]
    fn gluing_a_copy_to_an_operation_reads_one_vertex_twice() {
        // A copy: input `x`, outputs `x` and `x`, no hyperedge.
        let (copy, copy_outputs) = (graph("x", &[]), vertices(&[0, 0]));
        // An operation `f` from inputs `a` and `b` to output `c`.
        let (f, f_inputs) = (graph("xxx", &[("f", &[0, 1], &[2])]), vertices(&[0, 1]));
        // Glue output i of the copy to input i of `f`.
        let shift = copy.vertex_count();
        let pairs: Vec<(Vertex, Vertex)> = copy_outputs
            .iter()
            .zip(&f_inputs)
            .map(|(&out, &input)| (out, Vertex(input.0 + shift)))
            .collect();
        let (glued, map) = copy.disjoint_union(f).quotient(pairs);
        assert_eq!(glued, graph("xx", &[("f", &[0, 0], &[1])]));
        assert_eq!(map, vertices(&[0, 0, 0, 1]));
    }

    #[test]
    #[should_panic(expected = "has a vertex out of range")]
    fn a_pair_with_an_unknown_vertex_panics() {
        let _ = graph("xx", &[]).quotient([(Vertex(0), Vertex(2))]);
    }
}

/// Quotients that may fail, with a message saying why.
mod try_quotient {
    use super::*;

    #[test]
    fn try_quotient_of_equal_labels_is_the_quotient() {
        let g = graph("xyxy", &[("f", &[0, 1], &[2, 3])]);
        let pairs = [(Vertex(0), Vertex(2)), (Vertex(3), Vertex(1))];
        assert_eq!(g.clone().try_quotient(pairs), Ok(g.quotient(pairs)));
    }

    #[test]
    fn try_quotient_of_different_labels_names_the_pair() {
        let g = graph("xxy", &[("f", &[0], &[2])]);
        let error = g.try_quotient([(Vertex(0), Vertex(2))]).unwrap_err();
        assert_eq!(
            error,
            "the pair (Vertex(0), Vertex(2)) joins vertices whose labels differ"
        );
    }

    #[test]
    fn try_quotient_reports_the_first_pair_of_different_labels() {
        // The labels of each pair are compared, not those of a class: the
        // first pair is fine, the second is not.
        let g = graph("xxy", &[]);
        let pairs = [
            (Vertex(0), Vertex(1)),
            (Vertex(1), Vertex(2)),
            (Vertex(0), Vertex(2)),
        ];
        let error = g.try_quotient(pairs).unwrap_err();
        assert_eq!(
            error,
            "the pair (Vertex(1), Vertex(2)) joins vertices whose labels differ"
        );
    }

    #[test]
    #[should_panic(expected = "has a vertex out of range")]
    fn try_quotient_checks_the_range_before_the_labels() {
        // The first pair joins different labels, but the second pair has a
        // vertex out of range, which panics.
        let pairs = [(Vertex(0), Vertex(1)), (Vertex(0), Vertex(5))];
        let _ = graph("xy", &[]).try_quotient(pairs);
    }

    #[test]
    fn the_message_names_the_pair_as_given() {
        let error = graph("xy", &[])
            .try_quotient([(Vertex(1), Vertex(0))])
            .unwrap_err();
        assert_eq!(
            error,
            "the pair (Vertex(1), Vertex(0)) joins vertices whose labels differ"
        );
    }

    #[test]
    fn a_quotient_fails_whatever_its_labels() {
        struct Opaque;
        let mut g = Hypergraph::<Opaque, Opaque>::new();
        let [x, y] = [g.add_vertex(Opaque), g.add_vertex(Opaque)];
        g.add_edge(Opaque, [x], [y]);
        let Err(error) = g.try_quotient_with([(x, y)], |_| Err("no label".to_string())) else {
            panic!("the quotient succeeded");
        };
        assert_eq!(error, "no label");
    }
}

/// Quotients where the caller labels each class.
mod quotient_with {
    use super::*;

    #[test]
    fn label_gets_each_class_in_order_with_its_labels() {
        // Classes {0, 3}, {1, 2, 4} and {5}, in the order of the quotient.
        let g = graph("abcdef", &[]);
        let pairs = [(3, 0), (4, 2), (2, 1)].map(|(a, b)| (Vertex(a), Vertex(b)));
        let mut classes = Vec::new();
        let _ = g.quotient_with(pairs, |members| {
            classes.push(members.clone());
            members[0].1
        });
        assert_eq!(
            classes,
            [
                vec![(Vertex(0), 'a'), (Vertex(3), 'd')],
                vec![(Vertex(1), 'b'), (Vertex(2), 'c'), (Vertex(4), 'e')],
                vec![(Vertex(5), 'f')],
            ]
        );
    }

    #[test]
    fn each_class_takes_the_label_given() {
        let g = graph("xyz", &[("f", &[0], &[1, 2])]);
        let (q, map) = g.quotient_with([(Vertex(1), Vertex(2))], |members| {
            if members.len() == 1 {
                members[0].1
            } else {
                'w'
            }
        });
        assert_eq!(q, graph("xw", &[("f", &[0], &[1, 1])]));
        assert_eq!(map, vertices(&[0, 1, 1]));
    }

    #[test]
    fn quotient_with_keeping_the_first_label_is_the_quotient() {
        let g = graph("xyxy", &[("f", &[0, 1], &[2, 3])]);
        let pairs = [(Vertex(0), Vertex(2)), (Vertex(3), Vertex(1))];
        let kept = g.clone().quotient_with(pairs, |members| members[0].1);
        assert_eq!(kept, g.quotient(pairs));
    }

    #[test]
    fn quotient_with_needs_nothing_of_its_labels() {
        struct Opaque;
        let mut g = Hypergraph::<Opaque, Opaque>::new();
        let [x, y] = [g.add_vertex(Opaque), g.add_vertex(Opaque)];
        g.add_edge(Opaque, [x], [y]);
        let (q, map) = g.quotient_with([(x, y)], |mut members| members.remove(0).1);
        assert_eq!(q.vertex_count(), 1);
        assert_eq!(q.sources(Edge(0)), [Vertex(0)]);
        assert_eq!(map, vertices(&[0, 0]));
    }

    #[test]
    #[should_panic(expected = "has a vertex out of range")]
    fn a_pair_with_an_unknown_vertex_panics() {
        let _ = graph("xx", &[]).quotient_with([(Vertex(2), Vertex(0))], |m| m[0].1);
    }
}

/// Quotients where the caller labels each class, and labelling may fail.
mod try_quotient_with {
    use super::*;

    #[test]
    fn try_quotient_with_labels_that_succeed_is_quotient_with() {
        let g = graph("xyz", &[("f", &[0], &[1, 2])]);
        let pairs = [(Vertex(1), Vertex(2))];
        let last = |members: &[(Vertex, &char)]| -> Result<char, String> {
            Ok(*members[members.len() - 1].1)
        };
        let expected = g
            .clone()
            .quotient_with(pairs, |members| members[members.len() - 1].1);
        assert_eq!(g.try_quotient_with(pairs, last), Ok(expected));
    }

    #[test]
    fn label_gets_each_class_in_order_with_references_to_its_labels() {
        let g = graph("abcd", &[]);
        let pairs = [(Vertex(2), Vertex(0))];
        let mut classes = Vec::new();
        let _ = g.try_quotient_with(pairs, |members| {
            classes.push(members.iter().map(|&(v, &l)| (v, l)).collect::<Vec<_>>());
            Ok::<char, String>(*members[0].1)
        });
        assert_eq!(
            classes,
            [
                vec![(Vertex(0), 'a'), (Vertex(2), 'c')],
                vec![(Vertex(1), 'b')],
                vec![(Vertex(3), 'd')],
            ]
        );
    }

    #[test]
    fn the_first_error_stops_the_quotient() {
        // Classes {0, 1}, {2} and {3}: the second class fails, and the third
        // is never labelled.
        let g = graph("xxyz", &[("f", &[0, 1], &[2, 3])]);
        let mut calls = 0;
        let error = g
            .try_quotient_with([(Vertex(0), Vertex(1))], |members| {
                calls += 1;
                match *members[0].1 {
                    'y' => Err("no y".to_string()),
                    label => Ok(label),
                }
            })
            .unwrap_err();
        assert_eq!(calls, 2);
        assert_eq!(error, "no y");
    }

    #[test]
    #[should_panic(expected = "has a vertex out of range")]
    fn a_pair_with_an_unknown_vertex_panics() {
        let _ = graph("xx", &[])
            .try_quotient_with([(Vertex(0), Vertex(2))], |m| Ok::<char, String>(*m[0].1));
    }
}
