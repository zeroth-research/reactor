//! What the tests of string diagrams and of tapes share: a few sorts and
//! operations on integers and booleans, the values of those sorts, and a
//! small evaluator of operations and string diagrams.

use base::mono;
use base::mono::Mono;

use super::{Boolean, StringDiagram};
use crate::hypergraph::Vertex;

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Sort {
    Int,
    Bool,
}

pub(super) use Sort::{Bool, Int};

/// `Bool` is the sort that splits branch on.
impl Boolean for Sort {
    fn boolean() -> Self {
        Bool
    }
}

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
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
pub(super) type Diagram = StringDiagram<Sort, Op>;

/// A value of a sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Value {
    Int(i64),
    Bool(bool),
}

/// Runs an operation or a diagram on values.
pub(super) trait Run {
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
pub(super) fn ints(values: &[i64]) -> Vec<Value> {
    values.iter().map(|&x| Value::Int(x)).collect()
}
