//! Tests for string diagrams that read their parts, rule by rule as the
//! documentation states them. The operations are a few on integers and
//! booleans, run by a small evaluator.

use base::mono;
use base::mono::Mono;

use super::{NotADiagram, StringDiagram, Violation};
use crate::hypergraph::{Edge, Hypergraph, Vertex};

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Sort {
    Int,
    Bool,
}

use Sort::{Bool, Int};

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    /// `Int ⊗ Int → Int`: the sum.
    Add,
    /// `Int → Int`: the opposite.
    Neg,
    /// `Int ⊗ Int → Bool`: whether the first is less than the second.
    Lt,
    /// `Bool → Bool`: the negation.
    Not,
    /// `I → Int`: the constant.
    Const(i64),
    /// `Int ⊗ Int → Int ⊗ Int`: the quotient and the remainder.
    DivMod,
    /// `Bool → I`: checks a condition, and gives nothing back.
    Check,
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Lt | Op::DivMod => mono![Int, Int],
            Op::Neg => mono![Int],
            Op::Not | Op::Check => mono![Bool],
            Op::Const(_) => mono![],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Neg | Op::Const(_) => mono![Int],
            Op::Lt | Op::Not => mono![Bool],
            Op::DivMod => mono![Int, Int],
            Op::Check => mono![],
        }
    }
}

/// The diagrams of most tests.
type Diagram = StringDiagram<Sort, Op>;

/// A value of a sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Int(i64),
    Bool(bool),
}

/// Runs an operation or a diagram on values.
trait Run {
    fn run(&self, values: &[Value]) -> Vec<Value>;
}

impl Run for Op {
    fn run(&self, values: &[Value]) -> Vec<Value> {
        use Value::{Bool as B, Int as I};
        match (self, values) {
            (Op::Add, &[I(x), I(y)]) => vec![I(x + y)],
            (Op::Neg, &[I(x)]) => vec![I(-x)],
            (Op::Lt, &[I(x), I(y)]) => vec![B(x < y)],
            (Op::Not, &[B(b)]) => vec![B(!b)],
            (Op::Const(n), &[]) => vec![I(*n)],
            (Op::DivMod, &[I(x), I(y)]) => vec![I(x.div_euclid(y)), I(x.rem_euclid(y))],
            (Op::Check, &[B(b)]) => {
                assert!(b, "the check failed");
                vec![]
            }
            _ => panic!("{self:?} cannot read {values:?}"),
        }
    }
}

/// Runs the hyperedges in order, keeping the value of each vertex once it
/// is known: the inputs first, then the results of each hyperedge.
impl<O: Run> Run for StringDiagram<Sort, O> {
    fn run(&self, values: &[Value]) -> Vec<Value> {
        let h = self.hypergraph();
        assert_eq!(values.len(), self.inputs().len());
        let mut known: Vec<Option<Value>> = vec![None; h.vertex_count()];
        let value = |known: &[Option<Value>], v: &Vertex| {
            known[v.0].expect("a value is known before it is read")
        };
        for (v, &x) in self.inputs().iter().zip(values) {
            known[v.0] = Some(x);
        }
        for e in h.edges() {
            let read: Vec<Value> = h.sources(e).iter().map(|v| value(&known, v)).collect();
            for (v, x) in h.targets(e).iter().zip(h.edge_label(e).run(&read)) {
                known[v.0] = Some(x);
            }
        }
        self.outputs().iter().map(|v| value(&known, v)).collect()
    }
}

/// Integer values.
fn ints(values: &[i64]) -> Vec<Value> {
    values.iter().map(|&x| Value::Int(x)).collect()
}

/// Whether `d` satisfies the invariants, read from its public parts and
/// checked otherwise than `new` does: the producers of each vertex first,
/// then whether each hyperedge reads only values produced by inputs or by
/// hyperedges before it, then its sorts.
fn is_well_formed<O: mono::Boundary<Gen = Sort>>(d: &StringDiagram<Sort, O>) -> bool {
    let h = d.hypergraph();
    let n = h.vertex_count();
    if d.inputs().iter().chain(d.outputs()).any(|v| v.0 >= n) {
        return false;
    }
    // The producers of each vertex: `None` for an input, `Some(e)` for a
    // target of hyperedge `e`. Each vertex must have exactly one.
    let mut producers: Vec<Vec<Option<Edge>>> = vec![Vec::new(); n];
    for &v in d.inputs() {
        producers[v.0].push(None);
    }
    for e in h.edges() {
        for &v in h.targets(e) {
            producers[v.0].push(Some(e));
        }
    }
    if producers.iter().any(|p| p.len() != 1) {
        return false;
    }
    let in_order = h.edges().all(|e| {
        (h.sources(e).iter()).all(|v| producers[v.0][0].is_none_or(|producer| producer < e))
    });
    let sorts = |vertices: &[Vertex]| -> Vec<Sort> {
        vertices.iter().map(|&v| *h.vertex_label(v)).collect()
    };
    let typed = h.edges().all(|e| {
        let op = h.edge_label(e);
        sorts(h.sources(e)) == op.dom().as_slice() && sorts(h.targets(e)) == op.cod().as_slice()
    });
    in_order && typed
}

/// Whether `d` is numbered canonically: its inputs, then the targets of each
/// hyperedge in order, are the vertices `0, 1, 2, ...`.
fn is_canonical<S, O>(d: &StringDiagram<S, O>) -> bool {
    let h = d.hypergraph();
    let produced = (d.inputs().iter()).chain(h.edges().flat_map(|e| h.targets(e)));
    produced.enumerate().all(|(k, v)| v.0 == k)
}

/// The parts of `d`, to compare diagrams under their numbering, where `==`
/// compares them up to it.
fn parts<S: Clone, O: Clone>(
    d: &StringDiagram<S, O>,
) -> (Hypergraph<S, O>, Vec<Vertex>, Vec<Vertex>) {
    (
        d.hypergraph().clone(),
        d.inputs().to_vec(),
        d.outputs().to_vec(),
    )
}

/// The parts of a diagram: the sorts of its vertices, the numbers of its
/// inputs, its hyperedges (each an operation, its sources and its targets),
/// and the numbers of its outputs, checked by `new`.
fn try_diagram(
    sorts: &[Sort],
    inputs: &[usize],
    edges: &[(Op, &[usize], &[usize])],
    outputs: &[usize],
) -> Result<Diagram, NotADiagram<Sort, Op>> {
    let mut h = Hypergraph::new();
    h.add_vertices(sorts.iter().copied());
    for &(op, sources, targets) in edges {
        h.add_edge(op, vertices(sources), vertices(targets));
    }
    StringDiagram::new(h, vertices(inputs), vertices(outputs))
}

/// The diagram of these parts, as [`try_diagram`], which must be one.
fn diagram(
    sorts: &[Sort],
    inputs: &[usize],
    edges: &[(Op, &[usize], &[usize])],
    outputs: &[usize],
) -> Diagram {
    try_diagram(sorts, inputs, edges, outputs).expect("a string diagram")
}

/// The vertices with the numbers `numbers`.
fn vertices(numbers: &[usize]) -> Vec<Vertex> {
    numbers.iter().map(|&v| Vertex(v)).collect()
}

/// Checking a hypergraph with inputs and outputs, and reading it back.
mod new {
    use super::*;

    /// The violation of these parts.
    fn violation(
        sorts: &[Sort],
        inputs: &[usize],
        edges: &[(Op, &[usize], &[usize])],
        outputs: &[usize],
    ) -> Violation {
        try_diagram(sorts, inputs, edges, outputs)
            .expect_err("not a string diagram")
            .violation()
    }

    #[test]
    fn accepts_an_operation_on_its_inputs() {
        let d = diagram(&[Int, Int, Int], &[0, 1], &[(Op::Add, &[0, 1], &[2])], &[2]);
        assert_eq!(d.inputs(), vertices(&[0, 1]));
        assert_eq!(d.outputs(), vertices(&[2]));
        assert_eq!(d.hypergraph().edge_count(), 1);
        assert_eq!(*d.hypergraph().edge_label(Edge(0)), Op::Add);
        assert_eq!(d.run(&ints(&[2, 3])), ints(&[5]));
    }

    #[test]
    fn accepts_a_diagram_without_hyperedges() {
        let d = diagram(&[Int, Bool], &[0, 1], &[], &[1, 0]);
        assert_eq!(d.hypergraph().edge_count(), 0);
        assert_eq!(d.outputs(), vertices(&[1, 0]));
    }

    #[test]
    fn accepts_the_empty_diagram() {
        let d = diagram(&[], &[], &[], &[]);
        assert_eq!(d.hypergraph().vertex_count(), 0);
        assert_eq!(d.run(&[]), []);
    }

    #[test]
    fn accepts_a_hyperedge_without_sources() {
        let d = diagram(&[Int], &[], &[(Op::Const(7), &[], &[0])], &[0]);
        assert_eq!(d.run(&[]), ints(&[7]));
    }

    #[test]
    fn an_output_may_repeat() {
        let d = diagram(&[Int, Int], &[0], &[(Op::Neg, &[0], &[1])], &[1, 1]);
        assert_eq!(d.run(&ints(&[4])), ints(&[-4, -4]));
    }

    #[test]
    fn an_input_may_be_an_output() {
        let d = diagram(&[Int, Int], &[0], &[(Op::Neg, &[0], &[1])], &[0, 1]);
        assert_eq!(d.run(&ints(&[4])), ints(&[4, -4]));
    }

    #[test]
    fn a_vertex_may_be_read_by_nobody() {
        let d = diagram(&[Int, Int], &[0], &[(Op::Neg, &[0], &[1])], &[]);
        assert_eq!(d.hypergraph().edge_count(), 1);
        assert_eq!(d.run(&ints(&[4])), []);
    }

    #[test]
    fn a_hyperedge_may_read_a_vertex_twice() {
        let d = diagram(&[Int, Int], &[0], &[(Op::Add, &[0, 0], &[1])], &[1]);
        assert_eq!(d.run(&ints(&[4])), ints(&[8]));
    }

    #[test]
    fn reads_its_parts_back() {
        let mut h = Hypergraph::new();
        h.add_vertices([Int, Int]);
        h.add_edge(Op::Neg, [Vertex(0)], [Vertex(1)]);
        let d = Diagram::new(h.clone(), [Vertex(0)], [Vertex(1), Vertex(0)]).unwrap();
        assert_eq!(parts(&d), (h, vertices(&[0]), vertices(&[1, 0])));
    }

    #[test]
    fn the_inputs_may_be_any_vertices_in_any_order() {
        let d = diagram(&[Int, Bool, Int], &[2, 0], &[(Op::Lt, &[2, 0], &[1])], &[1]);
        assert_eq!(d.inputs(), vertices(&[2, 0]));
        assert_eq!(d.run(&ints(&[1, 2])), [Value::Bool(true)]);
    }

    #[test]
    fn a_target_may_be_numbered_before_its_sources() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[2], &[1]), (Op::Neg, &[1], &[0])];
        let d = diagram(&[Int, Int, Int], &[2], edges, &[0, 1]);
        assert_eq!(d.run(&ints(&[5])), ints(&[5, -5]));
    }

    #[test]
    fn the_targets_may_be_numbered_in_any_order() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::DivMod, &[0, 1], &[3, 2])];
        let d = diagram(&[Int, Int, Int, Int], &[0, 1], edges, &[2, 3]);
        // 7 = 3 · 2 + 1: the quotient is vertex 3, the remainder vertex 2.
        assert_eq!(d.run(&ints(&[7, 2])), ints(&[1, 3]));
    }

    #[test]
    fn an_input_may_not_repeat() {
        assert_eq!(
            violation(&[Int], &[0, 0], &[], &[]),
            Violation::InputTwice(Vertex(0))
        );
    }

    #[test]
    fn a_hyperedge_may_not_read_a_later_vertex() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[2], &[1]), (Op::Neg, &[0], &[2])];
        assert_eq!(
            violation(&[Int, Int, Int], &[0], edges, &[]),
            Violation::ReadBeforeProduced(Edge(0), Vertex(2))
        );
    }

    #[test]
    fn a_hyperedge_may_not_read_its_own_target() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[1], &[1])];
        assert_eq!(
            violation(&[Int, Int], &[], edges, &[]),
            Violation::ReadBeforeProduced(Edge(0), Vertex(1))
        );
    }

    #[test]
    fn a_hyperedge_without_targets_may_not_read_a_later_vertex() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Check, &[1], &[])];
        assert_eq!(
            violation(&[Bool, Bool], &[0], edges, &[]),
            Violation::ReadBeforeProduced(Edge(0), Vertex(1))
        );
    }

    #[test]
    fn accepts_a_hyperedge_without_targets() {
        let d = diagram(&[Bool], &[0], &[(Op::Check, &[0], &[])], &[0]);
        assert_eq!(d.run(&[Value::Bool(true)]), [Value::Bool(true)]);
    }

    #[test]
    fn an_input_may_not_be_a_target() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Const(1), &[], &[0])];
        assert_eq!(
            violation(&[Int], &[0], edges, &[]),
            Violation::ProducedTwice(Edge(0), Vertex(0))
        );
    }

    #[test]
    fn a_vertex_may_not_be_produced_twice() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[0], &[1]), (Op::Neg, &[0], &[1])];
        assert_eq!(
            violation(&[Int, Int], &[0], edges, &[]),
            Violation::ProducedTwice(Edge(1), Vertex(1))
        );
    }

    #[test]
    fn a_hyperedge_may_not_produce_a_vertex_twice() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::DivMod, &[0, 1], &[2, 2])];
        assert_eq!(
            violation(&[Int, Int, Int], &[0, 1], edges, &[]),
            Violation::ProducedTwice(Edge(0), Vertex(2))
        );
    }

    #[test]
    fn every_vertex_must_be_produced() {
        assert_eq!(
            violation(&[Int, Int, Bool], &[0], &[], &[0]),
            Violation::Unproduced(Vertex(1))
        );
    }

    #[test]
    fn a_vertex_left_between_others_must_be_produced() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[2], &[0])];
        assert_eq!(
            violation(&[Int, Int, Int], &[2], edges, &[0]),
            Violation::Unproduced(Vertex(1))
        );
    }

    #[test]
    fn the_sources_must_have_the_sorts_of_the_domain() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[0], &[1])];
        assert_eq!(
            violation(&[Bool, Int], &[0], edges, &[]),
            Violation::Mistyped(Edge(0))
        );
    }

    #[test]
    fn the_targets_must_have_the_sorts_of_the_codomain() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[0], &[1])];
        assert_eq!(
            violation(&[Int, Bool], &[0], edges, &[]),
            Violation::Mistyped(Edge(0))
        );
    }

    #[test]
    fn the_sources_must_be_as_many_as_the_domain() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Add, &[0], &[1])];
        assert_eq!(
            violation(&[Int, Int], &[0], edges, &[]),
            Violation::Mistyped(Edge(0))
        );
    }

    #[test]
    fn the_targets_must_be_as_many_as_the_codomain() {
        let too_many: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[0], &[1, 2])];
        assert_eq!(
            violation(&[Int, Int, Int], &[0], too_many, &[]),
            Violation::Mistyped(Edge(0))
        );
        let too_few: &[(Op, &[usize], &[usize])] = &[(Op::DivMod, &[0, 1], &[2])];
        assert_eq!(
            violation(&[Int, Int, Int], &[0, 1], too_few, &[]),
            Violation::Mistyped(Edge(0))
        );
    }

    #[test]
    fn a_hyperedge_is_checked_by_its_sources_then_its_targets_then_its_sorts() {
        // Hyperedge 0 reads a later vertex, and produces it.
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[2], &[2])];
        assert_eq!(
            violation(&[Int, Int, Int], &[0], edges, &[]),
            Violation::ReadBeforeProduced(Edge(0), Vertex(2))
        );
        // Hyperedge 0 produces an input again, and it is mistyped.
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Not, &[0], &[0])];
        assert_eq!(
            violation(&[Int], &[0], edges, &[]),
            Violation::ProducedTwice(Edge(0), Vertex(0))
        );
    }

    #[test]
    fn reports_the_first_violation() {
        // Hyperedge 0 reads a later vertex; hyperedge 1 is mistyped, and
        // vertex 3 is never produced.
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[2], &[1]), (Op::Not, &[0], &[2])];
        assert_eq!(
            violation(&[Int, Int, Int, Int], &[0], edges, &[]),
            Violation::ReadBeforeProduced(Edge(0), Vertex(2))
        );
        // The inputs come before the hyperedges.
        assert_eq!(
            violation(&[Int, Int, Int, Int], &[0, 0], edges, &[]),
            Violation::InputTwice(Vertex(0))
        );
    }

    #[test]
    fn a_violation_gives_the_parts_back() {
        let mut h = Hypergraph::new();
        h.add_vertices([Int, Int]);
        h.add_edge(Op::Not, [Vertex(0)], [Vertex(1)]);
        let error = Diagram::new(h.clone(), [Vertex(0)], [Vertex(1)]).unwrap_err();
        assert_eq!(error.violation(), Violation::Mistyped(Edge(0)));
        assert_eq!(error.into_parts(), (h, vertices(&[0]), vertices(&[1])));
    }

    #[test]
    fn a_violation_reads_as_its_reason() {
        let error = try_diagram(&[Int, Int], &[0], &[], &[]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "not a string diagram: Vertex(1) is never produced"
        );
        assert_eq!(
            format!("{error:?}"),
            "NotADiagram { violation: Unproduced(Vertex(1)), .. }"
        );
        let _: &dyn std::error::Error = &error;
        let _: &dyn std::error::Error = &error.violation();
    }

    #[test]
    fn each_violation_reads_as_its_reason() {
        let cases = [
            (
                Violation::OutOfRange(Vertex(2)),
                "Vertex(2) is not a vertex of the hypergraph",
            ),
            (
                Violation::InputTwice(Vertex(1)),
                "Vertex(1) is an input twice",
            ),
            (
                Violation::ReadBeforeProduced(Edge(0), Vertex(2)),
                "Edge(0) reads Vertex(2) before it is produced",
            ),
            (
                Violation::ProducedTwice(Edge(1), Vertex(0)),
                "Edge(1) produces Vertex(0), which is produced already",
            ),
            (
                Violation::Mistyped(Edge(0)),
                "the sorts of the sources and targets of Edge(0) are not the boundary of its operation",
            ),
            (
                Violation::Unproduced(Vertex(3)),
                "Vertex(3) is never produced",
            ),
        ];
        for (violation, message) in cases {
            assert_eq!(violation.to_string(), message);
        }
    }

    #[test]
    fn a_violation_lends_its_parts() {
        let error = try_diagram(&[Int, Int], &[0], &[], &[1, 0]).unwrap_err();
        assert_eq!(error.hypergraph().vertex_count(), 2);
        assert_eq!(error.inputs(), vertices(&[0]));
        assert_eq!(error.outputs(), vertices(&[1, 0]));
    }

    #[test]
    fn an_input_must_be_a_vertex() {
        assert_eq!(
            violation(&[Int], &[0, 1], &[], &[]),
            Violation::OutOfRange(Vertex(1))
        );
    }

    #[test]
    fn an_output_must_be_a_vertex() {
        assert_eq!(
            violation(&[Int], &[0], &[], &[2]),
            Violation::OutOfRange(Vertex(2))
        );
    }

    #[test]
    fn the_range_comes_before_the_inputs() {
        assert_eq!(
            violation(&[Int, Int], &[5, 5], &[], &[]),
            Violation::OutOfRange(Vertex(5))
        );
    }
}

/// The identity on a list of sorts.
mod identity {
    use super::*;

    #[test]
    fn has_one_vertex_per_sort_both_input_and_output() {
        let d = Diagram::identity([Int, Bool]);
        assert_eq!(
            parts(&d),
            parts(&diagram(&[Int, Bool], &[0, 1], &[], &[0, 1]))
        );
        assert!(is_well_formed(&d));
        assert!(is_canonical(&d));
    }

    #[test]
    fn of_no_sorts_is_the_empty_diagram() {
        assert_eq!(Diagram::identity([]), diagram(&[], &[], &[], &[]));
    }

    #[test]
    fn gives_back_its_inputs() {
        let d = Diagram::identity([Int, Int]);
        assert_eq!(d.run(&ints(&[1, 2])), ints(&[1, 2]));
    }
}

/// Diagrams that rearrange their inputs.
mod wiring {
    use super::*;

    #[test]
    fn output_k_is_the_input_at_position_k() {
        let d = Diagram::wiring([Int, Bool, Int], [2, 0, 0]);
        let expected = diagram(&[Int, Bool, Int], &[0, 1, 2], &[], &[2, 0, 0]);
        assert_eq!(parts(&d), parts(&expected));
        assert!(is_well_formed(&d));
        assert!(is_canonical(&d));
        assert_eq!(d.run(&ints(&[1, 2, 3])), ints(&[3, 1, 1]));
    }

    #[test]
    fn may_give_back_nothing() {
        let d = Diagram::wiring([Int, Int], []);
        assert_eq!(d, diagram(&[Int, Int], &[0, 1], &[], &[]));
    }
}

/// The diagram of one operation.
mod operation {
    use super::*;

    #[test]
    fn reads_its_inputs_and_writes_its_outputs() {
        let d = Diagram::operation(Op::Lt);
        let expected = diagram(&[Int, Int, Bool], &[0, 1], &[(Op::Lt, &[0, 1], &[2])], &[2]);
        assert_eq!(parts(&d), parts(&expected));
        assert!(is_well_formed(&d));
        assert!(is_canonical(&d));
        assert_eq!(d.run(&ints(&[1, 2])), [Value::Bool(true)]);
    }

    #[test]
    fn of_no_inputs() {
        let d = Diagram::operation(Op::Const(3));
        assert_eq!(d, diagram(&[Int], &[], &[(Op::Const(3), &[], &[0])], &[0]));
    }

    #[test]
    fn of_several_outputs_keeps_their_order() {
        let d = Diagram::operation(Op::DivMod);
        assert_eq!(
            d,
            diagram(
                &[Int; 4],
                &[0, 1],
                &[(Op::DivMod, &[0, 1], &[2, 3])],
                &[2, 3]
            )
        );
        assert_eq!(d.run(&ints(&[7, 2])), ints(&[3, 1]));
    }
}

/// The boundary of a diagram.
mod boundary {
    use super::*;
    use base::mono::Boundary;

    #[test]
    fn is_the_sorts_of_the_inputs_and_of_the_outputs() {
        let d = diagram(
            &[Int, Bool, Int],
            &[0, 1],
            &[(Op::Neg, &[0], &[2])],
            &[1, 2, 1],
        );
        assert_eq!(d.dom(), mono![Int, Bool]);
        assert_eq!(d.cod(), mono![Bool, Int, Bool]);
    }

    #[test]
    fn lets_a_diagram_label_a_hyperedge_of_another() {
        let inner = diagram(&[Int, Int], &[0], &[(Op::Neg, &[0], &[1])], &[1, 0]);
        let outer = StringDiagram::operation(inner);
        assert!(is_well_formed(&outer));
        assert_eq!((outer.dom(), outer.cod()), (mono![Int], mono![Int, Int]));
        assert_eq!(outer.run(&ints(&[5])), ints(&[-5, 5]));
    }
}

/// Numbering a diagram canonically.
mod canonicalize {
    use super::*;

    /// `x, y ↦ (x + y, -(x + y))`, its vertices numbered by `order`: the
    /// values `x`, `y`, `x + y` and `-(x + y)` are the vertices `order[0]`,
    /// ..., `order[3]`.
    fn add_neg(order: [usize; 4]) -> Diagram {
        let v = |value: usize| order[value];
        let edges: &[(Op, &[usize], &[usize])] = &[
            (Op::Add, &[v(0), v(1)], &[v(2)]),
            (Op::Neg, &[v(2)], &[v(3)]),
        ];
        diagram(&[Int; 4], &[v(0), v(1)], edges, &[v(2), v(3)])
    }

    #[test]
    fn numbers_the_inputs_then_the_targets_of_each_hyperedge() {
        let d = add_neg([3, 1, 0, 2]).canonicalize();
        assert_eq!(parts(&d), parts(&add_neg([0, 1, 2, 3])));
        assert!(is_canonical(&d));
    }

    #[test]
    fn moves_the_sorts_with_their_vertices() {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Lt, &[2, 0], &[1])];
        let d = diagram(&[Int, Bool, Int], &[2, 0], edges, &[1, 2]).canonicalize();
        let expected = diagram(
            &[Int, Int, Bool],
            &[0, 1],
            &[(Op::Lt, &[0, 1], &[2])],
            &[2, 0],
        );
        assert_eq!(parts(&d), parts(&expected));
    }

    #[test]
    fn a_canonical_diagram_is_unchanged() {
        let d = add_neg([0, 1, 2, 3]);
        assert_eq!(parts(&d.clone().canonicalize()), parts(&d));
    }

    #[test]
    fn twice_is_once() {
        let once = add_neg([2, 3, 1, 0]).canonicalize();
        assert_eq!(parts(&once.clone().canonicalize()), parts(&once));
    }

    #[test]
    fn gives_an_equal_diagram_that_runs_alike() {
        let d = add_neg([1, 3, 2, 0]);
        let c = d.clone().canonicalize();
        assert_eq!(c, d);
        assert_eq!(c.run(&ints(&[2, 5])), d.run(&ints(&[2, 5])));
    }

    #[test]
    fn of_the_empty_diagram_is_itself() {
        let d = Diagram::identity([]);
        assert_eq!(parts(&d.clone().canonicalize()), parts(&d));
    }
}

/// Equality and hashing, up to the numbering of the vertices.
mod equality {
    use super::*;
    use std::hash::{BuildHasher, RandomState};

    fn hash<S: std::hash::Hash, O: std::hash::Hash>(d: &StringDiagram<S, O>) -> u64 {
        thread_local!(static STATE: RandomState = RandomState::new());
        STATE.with(|state| state.hash_one(d))
    }

    /// `x ↦ (-x, x)`, with the input at vertex `input` of two.
    fn neg_keep(input: usize) -> Diagram {
        let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[input], &[1 - input])];
        diagram(&[Int, Int], &[input], edges, &[1 - input, input])
    }

    #[test]
    fn diagrams_numbered_otherwise_are_equal_and_hash_alike() {
        let (a, b) = (neg_keep(0), neg_keep(1));
        assert_ne!(parts(&a), parts(&b));
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
    }

    #[test]
    fn equal_exactly_when_the_canonical_forms_have_the_same_parts() {
        let diagrams = [
            neg_keep(0),
            neg_keep(1),
            diagram(&[Int, Int], &[0], &[(Op::Neg, &[0], &[1])], &[0, 1]),
            diagram(&[Int, Int], &[1], &[(Op::Neg, &[1], &[0])], &[1, 0]),
            Diagram::wiring([Int, Int], [1, 0]),
            Diagram::identity([Int, Int]),
        ];
        for a in &diagrams {
            for b in &diagrams {
                let same = parts(&a.clone().canonicalize()) == parts(&b.clone().canonicalize());
                assert_eq!(a == b, same, "{a:?} and {b:?}");
                if same {
                    assert_eq!(hash(a), hash(b));
                }
            }
        }
    }

    #[test]
    fn different_outputs_are_not_equal() {
        let a = neg_keep(1);
        let (h, inputs, _) = parts(&a);
        let swapped = Diagram::new(h, inputs, vertices(&[1, 0])).unwrap();
        assert_ne!(swapped, a);
    }

    #[test]
    fn different_inputs_are_not_equal() {
        let a = Diagram::identity([Int, Int]);
        let (h, _, outputs) = parts(&a);
        let flipped = Diagram::new(h, vertices(&[1, 0]), outputs).unwrap();
        assert_ne!(flipped, a);
    }

    #[test]
    fn different_sources_are_not_equal() {
        let a = diagram(&[Int, Int, Int], &[0, 1], &[(Op::Neg, &[0], &[2])], &[2]);
        let b = diagram(&[Int, Int, Int], &[0, 1], &[(Op::Neg, &[1], &[2])], &[2]);
        assert_ne!(a, b);
    }
}
