//! Tests for tapes that read their parts, rule by rule as the documentation
//! states them. The diagrams are string diagrams of the shared fixtures, and
//! a small evaluator runs the tapes.

use std::hash::{DefaultHasher, Hash, Hasher};

use base::mono::{self, Mono};
use base::poly::{self, Poly};

use super::{Tape, TapeEdge};
use crate::hypergraph::{Edge, Hypergraph, Vertex};
use crate::tape::fixtures::{Bool, Diagram, Int, Op, Run, Sort, Value, ints};

/// The tapes of the tests.
type T = Tape<Sort, Diagram>;

/// The steps of the tests.
type Step = TapeEdge<Diagram>;

/// The summand of `sorts`.
fn summand(sorts: &[Sort]) -> Mono<Sort> {
    sorts.iter().copied().collect()
}

/// The polynomial of `summands`.
fn poly(summands: &[&[Sort]]) -> Poly<Sort> {
    summands.iter().map(|s| summand(s)).collect()
}

/// The diagram of `op` alone.
fn op(op: Op) -> Diagram {
    Diagram::operation(op)
}

/// The step that negates an integer.
fn neg() -> Step {
    TapeEdge::Diagram(op(Op::Neg))
}

/// The step that keeps an integer as it is.
fn keep() -> Step {
    TapeEdge::Diagram(Diagram::identity([Int]))
}

/// The domain of `t`.
fn dom(t: &T) -> Poly<Sort> {
    poly::Boundary::dom(t)
}

/// The codomain of `t`.
fn cod(t: &T) -> Poly<Sort> {
    poly::Boundary::cod(t)
}

/// A boolean value.
fn bool(b: bool) -> Value {
    Value::Bool(b)
}

/// What reads a vertex: a hyperedge, as its source, or an output position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reader {
    Edge(Edge),
    Output(usize),
}

/// What reads each vertex of `t`, indexed by its number.
fn readers(t: &T) -> Vec<Vec<Reader>> {
    let h = t.hypergraph();
    let mut readers = vec![Vec::new(); h.vertex_count()];
    for e in h.edges() {
        for &v in h.sources(e) {
            readers[v.0].push(Reader::Edge(e));
        }
    }
    for (k, &v) in t.outputs().iter().enumerate() {
        readers[v.0].push(Reader::Output(k));
    }
    readers
}

/// Runs `t` from summand `j` of its domain on `values`, following the one
/// reader of each vertex, and returns the summand of the codomain it leaves
/// at, with the values it holds then.
fn run(t: &T, j: usize, values: &[Value]) -> (usize, Vec<Value>) {
    let h = t.hypergraph();
    let readers = readers(t);
    let mut at = t.inputs()[j];
    let mut values = values.to_vec();
    assert_eq!(values.len(), h.vertex_label(at).len());
    loop {
        match readers[at.0][..] {
            [Reader::Output(k)] => return (k, values),
            [Reader::Edge(e)] => {
                let targets = h.targets(e);
                match *h.edge_label(e) {
                    TapeEdge::Diagram(ref d) => {
                        values = d.run(&values);
                        at = targets[0];
                    }
                    TapeEdge::Split(p) => {
                        at = match values.remove(p) {
                            Value::Bool(true) => targets[0],
                            Value::Bool(false) => targets[1],
                            Value::Int(_) => panic!("a split reads a boolean"),
                        };
                    }
                }
            }
            _ => panic!("every vertex has one reader"),
        }
    }
}

/// Whether `t` satisfies the invariants, read from its parts and checked
/// otherwise than `new` does: the shape of each hyperedge first, then the
/// readers of each vertex, then whether each hyperedge writes only vertices
/// read by outputs or by hyperedges after it, then its summands.
fn is_well_formed(t: &T) -> bool {
    let h = t.hypergraph();
    let n = h.vertex_count();
    if t.inputs().iter().chain(t.outputs()).any(|v| v.0 >= n) {
        return false;
    }
    let shaped = h.edges().all(|e| {
        let count = match h.edge_label(e) {
            TapeEdge::Diagram(_) => 1,
            TapeEdge::Split(_) => 2,
        };
        h.sources(e).len() == 1 && h.targets(e).len() == count
    });
    if !shaped {
        return false;
    }
    let readers = readers(t);
    if readers.iter().any(|r| r.len() != 1) {
        return false;
    }
    let in_order = h.edges().all(|e| {
        h.targets(e).iter().all(|v| match readers[v.0][0] {
            Reader::Output(_) => true,
            Reader::Edge(reader) => reader > e,
        })
    });
    let sorts = |v: Vertex| -> Vec<Sort> { h.vertex_label(v).iter().copied().collect() };
    let typed = h.edges().all(|e| {
        let (source, targets) = (sorts(h.sources(e)[0]), h.targets(e));
        match *h.edge_label(e) {
            TapeEdge::Diagram(ref d) => {
                source == mono::Boundary::dom(d).as_slice()
                    && sorts(targets[0]) == mono::Boundary::cod(d).as_slice()
            }
            TapeEdge::Split(p) => {
                let mut left = source.clone();
                p < source.len()
                    && left.remove(p) == Bool
                    && targets.iter().all(|&v| sorts(v) == left)
            }
        }
    });
    in_order && typed
}

/// Whether `t` is numbered canonically: the source of each hyperedge in
/// order, then its outputs, are the vertices `0, 1, 2, ...`.
fn is_canonical<S, D>(t: &Tape<S, D>) -> bool {
    let h = t.hypergraph();
    let read = (h.edges().flat_map(|e| h.sources(e))).chain(t.outputs());
    read.enumerate().all(|(k, v)| v.0 == k)
}

/// The parts of `t`, to compare tapes under their numbering, where `==`
/// compares them up to it.
fn parts(t: &T) -> (Hypergraph<Mono<Sort>, Step>, Vec<Vertex>, Vec<Vertex>) {
    (
        t.hypergraph().clone(),
        t.inputs().to_vec(),
        t.outputs().to_vec(),
    )
}

/// The parts of a tape: the summands of its vertices, the numbers of its
/// inputs, its hyperedges (each a step, its sources and its targets), and
/// the numbers of its outputs, checked by `new`.
fn try_tape(
    summands: &[&[Sort]],
    inputs: &[usize],
    edges: &[(Step, &[usize], &[usize])],
    outputs: &[usize],
) -> Result<T, String> {
    Tape::new(
        hypergraph(summands, edges),
        vertices(inputs),
        vertices(outputs),
    )
}

/// The tape of these parts, as [`try_tape`], which must be one.
fn tape(
    summands: &[&[Sort]],
    inputs: &[usize],
    edges: &[(Step, &[usize], &[usize])],
    outputs: &[usize],
) -> T {
    try_tape(summands, inputs, edges, outputs).expect("a tape")
}

/// The hypergraph with vertices labelled `summands` and the hyperedges
/// `edges`.
fn hypergraph(
    summands: &[&[Sort]],
    edges: &[(Step, &[usize], &[usize])],
) -> Hypergraph<Mono<Sort>, Step> {
    let mut h = Hypergraph::new();
    h.add_vertices(summands.iter().map(|s| summand(s)));
    for (step, sources, targets) in edges {
        h.add_edge(step.clone(), vertices(sources), vertices(targets));
    }
    h
}

/// The vertices with the numbers `numbers`.
fn vertices(numbers: &[usize]) -> Vec<Vertex> {
    numbers.iter().map(|&v| Vertex(v)).collect()
}

/// The hash of `t`.
fn hash<S: Hash, D: Hash>(t: &Tape<S, D>) -> u64 {
    let mut hasher = DefaultHasher::new();
    t.hash(&mut hasher);
    hasher.finish()
}

/// The split on a boolean in front of an integer: `Bool ⊗ Int → Int ⊕ Int`.
fn split_int() -> T {
    Tape::split([Int], 0).expect("a position in range")
}

/// Checking a hypergraph with inputs and outputs, and reading it back.
mod new {
    use super::*;

    /// The message of the violation that `new` reports for these parts.
    fn violation(
        summands: &[&[Sort]],
        inputs: &[usize],
        edges: &[(Step, &[usize], &[usize])],
        outputs: &[usize],
    ) -> String {
        try_tape(summands, inputs, edges, outputs).expect_err("not a tape")
    }

    #[test]
    fn accepts_a_diagram_from_an_input_to_an_output() {
        let t = tape(&[&[Int], &[Int]], &[0], &[(neg(), &[0], &[1])], &[1]);
        assert_eq!(run(&t, 0, &ints(&[3])), (0, ints(&[-3])));
    }

    #[test]
    fn accepts_a_split_from_an_input_to_two_outputs() {
        let edges = &[(TapeEdge::Split(0), &[0][..], &[1, 2][..])];
        let t = tape(&[&[Bool, Int], &[Int], &[Int]], &[0], edges, &[1, 2]);
        assert_eq!(run(&t, 0, &[bool(true), Value::Int(3)]), (0, ints(&[3])));
        assert_eq!(run(&t, 0, &[bool(false), Value::Int(3)]), (1, ints(&[3])));
    }

    #[test]
    fn accepts_a_tape_without_hyperedges() {
        let t = tape(&[&[Int], &[Bool]], &[1, 0], &[], &[0, 1]);
        assert_eq!(run(&t, 0, &[bool(true)]), (1, vec![bool(true)]));
    }

    #[test]
    fn accepts_the_empty_tape() {
        let t = tape(&[], &[], &[], &[]);
        assert_eq!(dom(&t), Poly::zero());
        assert_eq!(cod(&t), Poly::zero());
    }

    #[test]
    fn an_input_may_repeat() {
        let t = tape(&[&[Int]], &[0, 0], &[], &[0]);
        assert_eq!(run(&t, 1, &ints(&[3])), (0, ints(&[3])));
    }

    #[test]
    fn a_vertex_may_be_reached_by_nothing() {
        let t = tape(&[&[Int], &[Bool]], &[0], &[], &[0, 1]);
        assert!(is_well_formed(&t));
        assert_eq!(cod(&t), poly(&[&[Int], &[Bool]]));
    }

    #[test]
    fn an_input_may_be_a_target() {
        let t = tape(&[&[Int], &[Int]], &[0, 1], &[(neg(), &[0], &[1])], &[1]);
        assert_eq!(run(&t, 0, &ints(&[3])), (0, ints(&[-3])));
        assert_eq!(run(&t, 1, &ints(&[3])), (0, ints(&[3])));
    }

    #[test]
    fn two_hyperedges_may_write_one_vertex() {
        let edges = &[
            (TapeEdge::Split(0), &[0][..], &[1, 2][..]),
            (neg(), &[1], &[3]),
            (keep(), &[2], &[3]),
        ];
        let t = tape(&[&[Bool, Int], &[Int], &[Int], &[Int]], &[0], edges, &[3]);
        assert_eq!(run(&t, 0, &[bool(true), Value::Int(3)]), (0, ints(&[-3])));
        assert_eq!(run(&t, 0, &[bool(false), Value::Int(3)]), (0, ints(&[3])));
    }

    #[test]
    fn a_split_may_write_one_vertex_twice() {
        let edges = &[(TapeEdge::Split(0), &[0][..], &[1, 1][..])];
        let t = tape(&[&[Bool, Int], &[Int]], &[0], edges, &[1]);
        assert_eq!(run(&t, 0, &[bool(false), Value::Int(3)]), (0, ints(&[3])));
    }

    #[test]
    fn a_target_may_be_numbered_before_its_source() {
        let t = tape(&[&[Int], &[Int]], &[1], &[(neg(), &[1], &[0])], &[0]);
        assert_eq!(run(&t, 0, &ints(&[3])), (0, ints(&[-3])));
    }

    #[test]
    fn reads_its_parts_back() {
        let summands: &[&[Sort]] = &[&[Int], &[Int]];
        let edges = &[(neg(), &[1][..], &[0][..])];
        let t = tape(summands, &[1, 1], edges, &[0]);
        assert_eq!(*t.hypergraph(), hypergraph(summands, edges));
        assert_eq!(t.inputs(), vertices(&[1, 1]));
        assert_eq!(t.outputs(), vertices(&[0]));
    }

    #[test]
    fn an_input_must_be_a_vertex() {
        assert_eq!(
            violation(&[&[Int]], &[1], &[], &[0]),
            "Vertex(1) is not a vertex of the hypergraph"
        );
    }

    #[test]
    fn an_output_must_be_a_vertex() {
        assert_eq!(
            violation(&[&[Int]], &[0], &[], &[0, 2]),
            "Vertex(2) is not a vertex of the hypergraph"
        );
    }

    #[test]
    fn the_range_comes_before_the_outputs() {
        assert_eq!(
            violation(&[&[Int]], &[], &[], &[0, 0, 1]),
            "Vertex(1) is not a vertex of the hypergraph"
        );
    }

    #[test]
    fn an_output_may_not_repeat() {
        assert_eq!(
            violation(&[&[Int]], &[0], &[], &[0, 0]),
            "Vertex(0) is an output twice"
        );
    }

    #[test]
    fn a_vertex_may_not_be_read_by_two_hyperedges() {
        let edges = &[(neg(), &[0][..], &[1][..]), (neg(), &[0], &[2])];
        assert_eq!(
            violation(&[&[Int], &[Int], &[Int]], &[0], edges, &[1, 2]),
            "Edge(0) reads Vertex(0), which is read already"
        );
    }

    #[test]
    fn a_vertex_may_not_be_read_by_a_hyperedge_and_an_output() {
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Int], &[Int]], &[0], edges, &[0, 1]),
            "Edge(0) reads Vertex(0), which is read already"
        );
    }

    #[test]
    fn a_hyperedge_may_not_write_a_vertex_an_earlier_one_reads() {
        let edges = &[(neg(), &[1][..], &[2][..]), (neg(), &[0], &[1])];
        assert_eq!(
            violation(&[&[Int], &[Int], &[Int]], &[0], edges, &[2]),
            "Edge(1) writes Vertex(1), which no output or later hyperedge reads"
        );
    }

    #[test]
    fn a_hyperedge_may_not_write_its_own_source() {
        let edges = &[(neg(), &[0][..], &[0][..])];
        assert_eq!(
            violation(&[&[Int]], &[0], edges, &[]),
            "Edge(0) writes Vertex(0), which no output or later hyperedge reads"
        );
    }

    #[test]
    fn a_hyperedge_may_not_write_a_vertex_nothing_reads() {
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Int], &[Int]], &[0], edges, &[]),
            "Edge(0) writes Vertex(1), which no output or later hyperedge reads"
        );
    }

    #[test]
    fn every_vertex_must_be_read() {
        assert_eq!(
            violation(&[&[Int], &[Int], &[Bool]], &[0], &[], &[0, 2]),
            "Vertex(1) is never read"
        );
    }

    #[test]
    fn a_diagram_has_one_source() {
        let edges = &[(neg(), &[0, 1][..], &[2][..])];
        assert_eq!(
            violation(&[&[Int], &[Int], &[Int]], &[0, 1], edges, &[2]),
            "Edge(0) has 2 sources and 1 targets, but a diagram has one source and one target"
        );
    }

    #[test]
    fn a_diagram_has_one_target() {
        let edges = &[(neg(), &[0][..], &[][..])];
        assert_eq!(
            violation(&[&[Int]], &[0], edges, &[]),
            "Edge(0) has 1 sources and 0 targets, but a diagram has one source and one target"
        );
    }

    #[test]
    fn a_split_has_two_targets() {
        let edges = &[(TapeEdge::Split(0), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Bool, Int], &[Int]], &[0], edges, &[1]),
            "Edge(0) has 1 sources and 1 targets, but a split has one source and two targets"
        );
    }

    #[test]
    fn the_source_of_a_diagram_has_its_domain() {
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Bool], &[Int]], &[0], edges, &[1]),
            "the summands of the source and targets of Edge(0) are not those of its step"
        );
    }

    #[test]
    fn the_target_of_a_diagram_has_its_codomain() {
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Int], &[Int, Int]], &[0], edges, &[1]),
            "the summands of the source and targets of Edge(0) are not those of its step"
        );
    }

    /// The message for a split at `position` from `source` to `targets`.
    fn split_violation(position: usize, source: &[Sort], targets: [&[Sort]; 2]) -> String {
        let edges = &[(TapeEdge::Split(position), &[0][..], &[1, 2][..])];
        violation(&[source, targets[0], targets[1]], &[0], edges, &[1, 2])
    }

    const MISTYPED: &str =
        "the summands of the source and targets of Edge(0) are not those of its step";

    #[test]
    fn a_split_reads_a_boolean_at_its_position() {
        assert_eq!(
            split_violation(1, &[Bool, Int], [&[Bool], &[Bool]]),
            MISTYPED
        );
    }

    #[test]
    fn a_boolean_elsewhere_does_not_count() {
        assert_eq!(
            split_violation(0, &[Int, Bool], [&[Bool], &[Bool]]),
            MISTYPED
        );
    }

    #[test]
    fn the_position_of_a_split_is_in_its_source() {
        assert_eq!(
            split_violation(2, &[Int, Bool], [&[Int, Bool], &[Int, Bool]]),
            MISTYPED
        );
    }

    #[test]
    fn a_split_may_not_read_from_an_empty_summand() {
        let edges = &[(TapeEdge::Split(0), &[0][..], &[1, 2][..])];
        assert_eq!(violation(&[&[], &[], &[]], &[0], edges, &[1, 2]), MISTYPED);
    }

    #[test]
    fn each_target_of_a_split_is_its_source_without_the_boolean() {
        assert_eq!(
            split_violation(0, &[Bool, Int], [&[Int], &[Bool]]),
            MISTYPED
        );
        assert_eq!(
            split_violation(0, &[Bool, Int], [&[Bool, Int], &[Int]]),
            MISTYPED
        );
        assert_eq!(
            split_violation(1, &[Int, Bool, Int], [&[Int, Int], &[Int]]),
            MISTYPED
        );
    }

    #[test]
    fn a_hyperedge_is_checked_by_its_shape_then_its_targets_then_its_source_then_its_summands() {
        // A shape that is wrong wins over targets nobody reads.
        let edges = &[(neg(), &[0][..], &[1, 2][..])];
        assert_eq!(
            violation(&[&[Bool], &[Int], &[Int]], &[0], edges, &[]),
            "Edge(0) has 1 sources and 2 targets, but a diagram has one source and one target"
        );
        // Targets nobody reads win over a source read already.
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Bool], &[Int]], &[0], edges, &[0]),
            "Edge(0) writes Vertex(1), which no output or later hyperedge reads"
        );
        // A source read already wins over wrong summands.
        let edges = &[(neg(), &[0][..], &[1][..])];
        assert_eq!(
            violation(&[&[Bool], &[Int]], &[0], edges, &[0, 1]),
            "Edge(0) reads Vertex(0), which is read already"
        );
    }

    #[test]
    fn reports_the_first_violation_from_the_last_hyperedge() {
        let edges = &[(neg(), &[0][..], &[1][..]), (neg(), &[1], &[2])];
        assert_eq!(
            violation(&[&[Bool], &[Int], &[Bool]], &[0], edges, &[2]),
            "the summands of the source and targets of Edge(1) are not those of its step"
        );
    }
}

/// The identity, which takes no step.
mod identity {
    use super::*;

    #[test]
    fn has_one_vertex_per_summand_both_input_and_output() {
        let t = T::identity(poly(&[&[Int], &[Bool, Int]]));
        assert_eq!(
            parts(&t),
            parts(&tape(&[&[Int], &[Bool, Int]], &[0, 1], &[], &[0, 1]))
        );
    }

    #[test]
    fn of_no_summands_is_the_empty_tape() {
        assert_eq!(parts(&T::identity([])), parts(&tape(&[], &[], &[], &[])));
    }

    #[test]
    fn leaves_at_the_summand_it_entered() {
        let t = T::identity(poly(&[&[Int], &[Int]]));
        assert_eq!(run(&t, 1, &ints(&[3])), (1, ints(&[3])));
    }
}

/// Routes, which take no step and send each summand to a position.
mod route {
    use super::*;

    #[test]
    fn sends_summand_j_to_position_inputs_j() {
        let t = T::route(poly(&[&[Int], &[Bool]]), [1, 0]).expect("positions in range");
        assert_eq!(
            parts(&t),
            parts(&tape(&[&[Int], &[Bool]], &[1, 0], &[], &[0, 1]))
        );
        assert_eq!(run(&t, 0, &[bool(true)]), (1, vec![bool(true)]));
    }

    #[test]
    fn its_domain_is_the_summands_at_the_positions() {
        let t = T::route(poly(&[&[Int], &[Bool]]), [1, 1, 0]).expect("positions in range");
        assert_eq!(dom(&t), poly(&[&[Bool], &[Bool], &[Int]]));
        assert_eq!(cod(&t), poly(&[&[Int], &[Bool]]));
    }

    #[test]
    fn may_merge_summands() {
        let t = T::route(poly(&[&[Int]]), [0, 0]).expect("positions in range");
        assert_eq!(run(&t, 0, &ints(&[3])), (0, ints(&[3])));
        assert_eq!(run(&t, 1, &ints(&[4])), (0, ints(&[4])));
    }

    #[test]
    fn may_reach_a_summand_from_nothing() {
        let t = T::route(poly(&[&[Int], &[Bool]]), []).expect("positions in range");
        assert_eq!(dom(&t), Poly::zero());
        assert!(is_well_formed(&t));
    }

    #[test]
    fn a_position_out_of_range_is_an_error() {
        assert_eq!(
            T::route(poly(&[&[Int], &[Bool]]), [0, 2, 3]).expect_err("out of range"),
            "position 2 is out of range: the codomain has 2 summands"
        );
    }
}

/// The tape of one diagram.
mod diagram {
    use super::*;

    #[test]
    fn is_one_hyperedge_from_its_domain_to_its_codomain() {
        let t = T::diagram(op(Op::Add));
        let edges = &[(TapeEdge::Diagram(op(Op::Add)), &[0][..], &[1][..])];
        assert_eq!(
            parts(&t),
            parts(&tape(&[&[Int, Int], &[Int]], &[0], edges, &[1]))
        );
    }

    #[test]
    fn runs_the_diagram() {
        let t = T::diagram(op(Op::Add));
        assert_eq!(run(&t, 0, &ints(&[3, 4])), (0, ints(&[7])));
    }

    #[test]
    fn of_a_diagram_that_copies() {
        let t = T::diagram(Diagram::copy([Int]));
        assert_eq!(cod(&t), poly(&[&[Int, Int]]));
        assert_eq!(run(&t, 0, &ints(&[3])), (0, ints(&[3, 3])));
    }

    #[test]
    fn of_an_operation_without_inputs() {
        let t = T::diagram(op(Op::Const(5)));
        assert_eq!(dom(&t), poly(&[&[]]));
        assert_eq!(run(&t, 0, &[]), (0, ints(&[5])));
    }
}

/// The split on a boolean.
mod split {
    use super::*;

    #[test]
    fn is_one_hyperedge_from_its_source_to_two_targets() {
        let t = split_int();
        let edges = &[(TapeEdge::Split(0), &[0][..], &[1, 2][..])];
        let expected = tape(&[&[Bool, Int], &[Int], &[Int]], &[0], edges, &[1, 2]);
        assert_eq!(parts(&t), parts(&expected));
    }

    #[test]
    fn goes_to_the_first_summand_if_true_and_the_second_if_false() {
        let t = split_int();
        assert_eq!(run(&t, 0, &[bool(true), Value::Int(3)]), (0, ints(&[3])));
        assert_eq!(run(&t, 0, &[bool(false), Value::Int(3)]), (1, ints(&[3])));
    }

    #[test]
    fn puts_the_boolean_at_its_position() {
        let at = |position| {
            let t = T::split([Int, Int], position).expect("a position in range");
            (dom(&t), cod(&t))
        };
        let cod = poly(&[&[Int, Int], &[Int, Int]]);
        assert_eq!(at(0), (poly(&[&[Bool, Int, Int]]), cod.clone()));
        assert_eq!(at(1), (poly(&[&[Int, Bool, Int]]), cod.clone()));
        assert_eq!(at(2), (poly(&[&[Int, Int, Bool]]), cod));
    }

    #[test]
    fn keeps_the_other_values_in_order() {
        let t = T::split([Int, Int], 1).expect("a position in range");
        let values = [Value::Int(3), bool(false), Value::Int(4)];
        assert_eq!(run(&t, 0, &values), (1, ints(&[3, 4])));
    }

    #[test]
    fn of_no_other_sorts() {
        let t = T::split([], 0).expect("a position in range");
        assert_eq!(dom(&t), poly(&[&[Bool]]));
        assert_eq!(cod(&t), poly(&[&[], &[]]));
        assert_eq!(run(&t, 0, &[bool(true)]), (0, vec![]));
    }

    #[test]
    fn reads_only_its_own_boolean() {
        let t = T::split([Bool], 1).expect("a position in range");
        assert_eq!(
            run(&t, 0, &[bool(true), bool(false)]),
            (1, vec![bool(true)])
        );
    }

    #[test]
    fn a_position_past_the_end_is_an_error() {
        assert_eq!(
            T::split([Int, Int], 3).expect_err("out of range"),
            "position 3 is out of range: the boolean goes at a position from 0 to 2"
        );
    }
}

/// The boundary of a tape: the summands of its inputs and outputs.
mod boundary {
    use super::*;

    #[test]
    fn is_the_summands_of_the_inputs_and_of_the_outputs() {
        let t = tape(&[&[Int], &[Bool]], &[1, 1, 0], &[], &[1, 0]);
        assert_eq!(dom(&t), poly(&[&[Bool], &[Bool], &[Int]]));
        assert_eq!(cod(&t), poly(&[&[Bool], &[Int]]));
    }

    #[test]
    fn of_the_basic_tapes() {
        let t = T::diagram(op(Op::Lt));
        assert_eq!((dom(&t), cod(&t)), (poly(&[&[Int, Int]]), poly(&[&[Bool]])));
        let t = split_int();
        assert_eq!(
            (dom(&t), cod(&t)),
            (poly(&[&[Bool, Int]]), poly(&[&[Int], &[Int]]))
        );
        let t = T::identity(poly(&[&[Int], &[]]));
        assert_eq!(
            (dom(&t), cod(&t)),
            (poly(&[&[Int], &[]]), poly(&[&[Int], &[]]))
        );
    }
}

/// The canonical numbering, by what reads each vertex.
mod canonicalize {
    use super::*;

    /// A negation then a split, with its vertices numbered by `order`: the
    /// source of the negation, the source of the split, then the two
    /// outputs, in order.
    fn neg_split(order: [usize; 4]) -> T {
        let mut summands: [&[Sort]; 4] = [&[]; 4];
        let labels: [&[Sort]; 4] = [&[Int, Bool], &[Int, Bool], &[Int], &[Int]];
        for (k, &v) in order.iter().enumerate() {
            summands[v] = labels[k];
        }
        let negate = TapeEdge::Diagram(op(Op::Neg).whisker([Bool]));
        let edges = &[
            (negate, &[order[0]][..], &[order[1]][..]),
            (TapeEdge::Split(1), &[order[1]], &[order[2], order[3]]),
        ];
        tape(&summands, &[order[0]], edges, &[order[2], order[3]])
    }

    #[test]
    fn the_basic_tapes_are_canonical_as_built() {
        assert!(is_canonical(&T::identity(poly(&[&[Int], &[Bool]]))));
        assert!(is_canonical(
            &T::route(poly(&[&[Int], &[Bool]]), [1, 0, 1]).expect("positions in range")
        ));
        assert!(is_canonical(&T::diagram(op(Op::Add))));
        assert!(is_canonical(&split_int()));
    }

    #[test]
    fn numbers_the_source_of_each_hyperedge_then_the_outputs() {
        let t = neg_split([3, 1, 0, 2]).canonicalize();
        assert_eq!(parts(&t), parts(&neg_split([0, 1, 2, 3])));
        assert!(is_canonical(&t));
    }

    #[test]
    fn moves_the_summands_with_their_vertices() {
        let t = tape(&[&[Int], &[Bool]], &[1], &[], &[1, 0]).canonicalize();
        assert_eq!(
            parts(&t),
            parts(&tape(&[&[Bool], &[Int]], &[0], &[], &[0, 1]))
        );
    }

    #[test]
    fn renames_the_inputs() {
        let t = tape(&[&[Int], &[Int]], &[0, 1, 0], &[(neg(), &[1], &[0])], &[0]);
        let expected = tape(&[&[Int], &[Int]], &[1, 0, 1], &[(neg(), &[0], &[1])], &[1]);
        assert_eq!(parts(&t.canonicalize()), parts(&expected));
    }

    #[test]
    fn a_canonical_tape_is_unchanged() {
        let t = neg_split([0, 1, 2, 3]);
        assert_eq!(parts(&t.clone().canonicalize()), parts(&t));
    }

    #[test]
    fn twice_is_once() {
        let once = neg_split([2, 0, 3, 1]).canonicalize();
        assert_eq!(parts(&once.clone().canonicalize()), parts(&once));
    }

    #[test]
    fn gives_an_equal_tape_that_runs_alike() {
        let t = neg_split([1, 3, 2, 0]);
        let canonical = t.clone().canonicalize();
        assert_eq!(canonical, t);
        let values = [Value::Int(3), bool(false)];
        assert_eq!(run(&canonical, 0, &values), run(&t, 0, &values));
        assert_eq!(run(&canonical, 0, &values), (1, ints(&[-3])));
    }

    #[test]
    fn keeps_the_hyperedges_in_order() {
        let t = neg_split([3, 2, 1, 0]).canonicalize();
        let h = t.hypergraph();
        assert!(matches!(h.edge_label(Edge(0)), TapeEdge::Diagram(_)));
        assert_eq!(*h.edge_label(Edge(1)), TapeEdge::Split(1));
    }

    #[test]
    fn of_the_empty_tape_is_itself() {
        let t = tape(&[], &[], &[], &[]);
        assert_eq!(parts(&t.clone().canonicalize()), parts(&t));
    }

    #[test]
    fn needs_nothing_of_the_labels() {
        /// A sort and a diagram with no traits at all.
        struct Opaque;
        let mut h: Hypergraph<Mono<Opaque>, TapeEdge<Opaque>> = Hypergraph::new();
        let output = h.add_vertex(Mono::unit());
        let source = h.add_vertex(Mono::unit());
        h.add_edge(TapeEdge::Diagram(Opaque), [source], [output]);
        let t = Tape {
            hypergraph: h,
            inputs: vec![source],
            outputs: vec![output],
        };
        let t = t.canonicalize();
        assert_eq!(t.inputs(), vertices(&[0]));
        assert_eq!(t.outputs(), vertices(&[1]));
    }
}

/// Equality and hashing, up to the numbering of the vertices.
mod equality {
    use super::*;

    #[test]
    fn tapes_numbered_otherwise_are_equal_and_hash_alike() {
        let a = tape(&[&[Int], &[Int]], &[0], &[(neg(), &[0], &[1])], &[1]);
        let b = tape(&[&[Int], &[Int]], &[1], &[(neg(), &[1], &[0])], &[0]);
        assert_ne!(parts(&a), parts(&b));
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
    }

    #[test]
    fn equal_exactly_when_the_canonical_forms_have_the_same_parts() {
        let tapes = [
            tape(&[&[Int], &[Int]], &[0], &[(neg(), &[0], &[1])], &[1]),
            tape(&[&[Int], &[Int]], &[1], &[(neg(), &[1], &[0])], &[0]),
            tape(&[&[Int], &[Int]], &[0, 0], &[(neg(), &[0], &[1])], &[1]),
            tape(&[&[Int], &[Int]], &[0], &[(keep(), &[0], &[1])], &[1]),
            tape(&[&[Int], &[Int]], &[1], &[], &[0, 1]),
            tape(&[&[Int], &[Bool]], &[1], &[], &[0, 1]),
            split_int(),
            T::split([Int], 1).expect("a position in range"),
        ];
        for a in &tapes {
            for b in &tapes {
                let same = parts(&a.clone().canonicalize()) == parts(&b.clone().canonicalize());
                assert_eq!(a == b, same, "{a:?} and {b:?}");
                if same {
                    assert_eq!(hash(a), hash(b));
                }
            }
        }
    }

    #[test]
    fn different_inputs_are_not_equal() {
        let a = tape(&[&[Int], &[Int]], &[0, 1], &[], &[0, 1]);
        let b = tape(&[&[Int], &[Int]], &[1, 0], &[], &[0, 1]);
        assert_ne!(a, b);
    }

    #[test]
    fn different_summands_are_not_equal() {
        let a = tape(&[&[Int]], &[0], &[], &[0]);
        let b = tape(&[&[Bool]], &[0], &[], &[0]);
        assert_ne!(a, b);
    }

    #[test]
    fn splits_at_different_positions_are_not_equal() {
        let a = T::split([Bool], 0).expect("a position in range");
        let b = T::split([Bool], 1).expect("a position in range");
        assert_eq!(dom(&a), dom(&b));
        assert_ne!(a, b);
    }

    #[test]
    fn different_targets_are_not_equal() {
        let edges = |targets: &'static [usize]| [(TapeEdge::Split(0), &[0][..], targets)];
        let summands: &[&[Sort]] = &[&[Bool, Int], &[Int], &[Int]];
        let a = tape(summands, &[0], &edges(&[1, 2]), &[1, 2]);
        let b = tape(summands, &[0], &edges(&[2, 1]), &[1, 2]);
        assert_ne!(a, b);
    }

    #[test]
    fn diagrams_equal_up_to_their_own_numbering_make_equal_tapes() {
        let a = T::diagram(Diagram::identity([Int]));
        let b = T::diagram(Diagram::wiring([Int], [0]).expect("a position in range"));
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
    }
}
