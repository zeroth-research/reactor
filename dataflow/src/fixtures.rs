//! A small language for the tests of string diagrams, with operations on
//! integers and booleans, and an evaluator of operations and string diagrams.

use base::mono;
use base::mono::Mono;

use crate::hypergraph::Vertex;
use crate::string::String;

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Sort {
    Int,
    Bool,
    /// A sort whose values are neither copied nor dropped.
    Key,
}

pub(super) use Sort::{Bool, Int, Key};

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    /// The sum, `Int ⊗ Int → Int`.
    Add,
    /// The opposite, `Int → Int`.
    Neg,
    /// Whether the first is less than the second, `Int ⊗ Int → Bool`.
    Lt,
    /// The negation, `Bool → Bool`.
    Not,
    /// The constant, `I → Int`.
    Const(i64),
    /// The quotient and the remainder, `Int ⊗ Int → Int ⊗ Int`.
    DivMod,
    /// The copy, `x → x ⊗ x`.
    Copy(Sort),
    /// The dropping, `x → I`.
    Drop(Sort),
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match *self {
            Op::Add | Op::Lt | Op::DivMod => mono![Int, Int],
            Op::Neg => mono![Int],
            Op::Not => mono![Bool],
            Op::Const(_) => mono![],
            Op::Copy(x) | Op::Drop(x) => mono![x],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match *self {
            Op::Add | Op::Neg | Op::Const(_) => mono![Int],
            Op::Lt | Op::Not => mono![Bool],
            Op::DivMod => mono![Int, Int],
            Op::Copy(x) => mono![x; 2],
            Op::Drop(_) => mono![],
        }
    }
}

/// Every sort is copied but `Key`.
impl mono::Copy for Op {
    type Error = &'static str;

    fn copy(x: Sort) -> Result<Self, Self::Error> {
        match x {
            Key => Err("a key is not copied"),
            _ => Ok(Op::Copy(x)),
        }
    }
}

/// Every sort is dropped but `Key`.
impl mono::Drop for Op {
    type Error = &'static str;

    fn drop(x: Sort) -> Result<Self, Self::Error> {
        match x {
            Key => Err("a key is not dropped"),
            _ => Ok(Op::Drop(x)),
        }
    }
}

/// The diagrams of most tests.
pub(super) type Diagram = String<Sort, Op>;

/// The diagram of one operation.
pub(super) fn lift(op: Op) -> Diagram {
    Diagram::lift(op)
}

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
            (Op::Copy(_), &[x]) => vec![x; 2],
            (Op::Drop(_), &[_]) => vec![],
            _ => panic!("{self:?} cannot read {values:?}"),
        }
    }
}

/// Runs the hyperedges in order, taking the value of each vertex when it is
/// read, which happens once.
impl<O: Run> Run for String<Sort, O> {
    fn run(&self, values: &[Value]) -> Vec<Value> {
        let (h, inputs, outputs) = self.parts();
        assert_eq!(values.len(), inputs.len());
        let mut known: Vec<Option<Value>> = vec![None; h.vertex_count()];
        for (v, &x) in inputs.iter().zip(values) {
            known[v.0] = Some(x);
        }
        let take = |known: &mut [Option<Value>], vertices: &[Vertex]| -> Vec<Value> {
            (vertices.iter())
                .map(|v| {
                    known[v.0]
                        .take()
                        .expect("a value written, and not read yet")
                })
                .collect()
        };
        for e in h.edges() {
            let read = take(&mut known, h.sources(e));
            for (v, x) in h.targets(e).iter().zip(h.edge_label(e).run(&read)) {
                known[v.0] = Some(x);
            }
        }
        take(&mut known, outputs)
    }
}

/// Integer values.
pub(super) fn ints(values: &[i64]) -> Vec<Value> {
    values.iter().map(|&x| Value::Int(x)).collect()
}
