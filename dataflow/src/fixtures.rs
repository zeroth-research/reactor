//! A small language that the tests of string diagrams and of tapes share, with
//! operations and steps on integers and booleans, and an evaluator of
//! operations, string diagrams and tapes.

use std::iter;

use base::mono;
use base::mono::Mono;
use base::poly::{self, Fold, Poly, Skip};

use crate::hypergraph::Vertex;
use crate::string::String;
use crate::tape::Tape;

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

/// The steps of the tapes of the tests.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Step {
    /// Runs a string diagram.
    Run(Diagram),
    /// The test `l ⊗ Bool ⊗ r → l ⊗ r ⊕ l ⊗ r`, which goes to the first
    /// summand if the boolean is true, and to the second if it is false.
    Test { left: Mono<Sort>, right: Mono<Sort> },
    /// The merge of this many summands, `p ⊕ … ⊕ p → p`.
    Merge(Mono<Sort>, usize),
}

impl poly::Boundary for Step {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        match self {
            Step::Run(d) => poly::Boundary::dom(d),
            Step::Test { left, right } => (left.clone() * mono![Bool] * right.clone()).into(),
            Step::Merge(p, n) => iter::repeat_n(p.clone(), *n).collect(),
        }
    }

    fn cod(&self) -> Poly<Sort> {
        match self {
            Step::Run(d) => poly::Boundary::cod(d),
            Step::Test { left, right } => iter::repeat_n(left.clone() * right.clone(), 2).collect(),
            Step::Merge(p, _) => p.clone().into(),
        }
    }
}

/// Every summand is folded but those that hold a `Key`.
impl Fold for Step {
    type Error = &'static str;

    fn fold(x: Mono<Sort>) -> Result<Self, Self::Error> {
        match x.iter().any(|&s| s == Key) {
            true => Err("a key is not folded"),
            false => Ok(Step::Merge(x, 2)),
        }
    }
}

/// Every summand has an identity but those that hold a `Key`.
impl Skip for Step {
    type Error = &'static str;

    fn skip(x: Mono<Sort>) -> Result<Self, Self::Error> {
        match x.iter().any(|&s| s == Key) {
            true => Err("a key has no identity"),
            false => Ok(Step::Run(Diagram::skip(x))),
        }
    }
}

/// The product of steps, where a test or a merge may only have
/// identities beside it.
impl iter::Product for Step {
    fn product<I: Iterator<Item = Self>>(steps: I) -> Self {
        // The sorts of a diagram that is an identity.
        let sorts = |d: Diagram| {
            let sorts = mono::Boundary::dom(&d);
            assert_eq!(d, Diagram::skip(sorts.clone()));
            sorts
        };
        steps.fold(Step::Run(Diagram::skip([])), |a, b| match (a, b) {
            (Step::Run(a), Step::Run(b)) => Step::Run(a.tensor(b)),
            (Step::Run(d), Step::Test { left, right }) => Step::Test {
                left: sorts(d) * left,
                right,
            },
            (Step::Test { left, right }, Step::Run(d)) => Step::Test {
                left,
                right: right * sorts(d),
            },
            (Step::Run(d), Step::Merge(p, n)) => Step::Merge(sorts(d) * p, n),
            (Step::Merge(p, n), Step::Run(d)) => Step::Merge(p * sorts(d), n),
            (a, b) => panic!("no step is the product of {a:?} and {b:?}"),
        })
    }
}

/// The tapes of the tests.
pub(super) type T = Tape<Sort, Step>;

/// The tape that runs `d`.
pub(super) fn run(d: Diagram) -> T {
    T::lift(Step::Run(d))
}

/// The test of a boolean between the sorts `left` and `right`.
pub(super) fn test_between(left: Mono<Sort>, right: Mono<Sort>) -> Step {
    Step::Test { left, right }
}

/// The test of a boolean alone.
pub(super) fn test() -> Step {
    test_between(mono![], mono![])
}

/// Runs `t` from summand `k` of its domain on `values`, and returns the summand
/// at which it leaves and the values it holds then.
pub(super) fn run_from(t: &T, k: usize, values: &[Value]) -> (usize, Vec<Value>) {
    let (h, inputs, outputs) = t.parts();
    let (mut at, mut values) = (inputs[k], values.to_vec());
    for e in h.edges() {
        if !h.sources(e).contains(&at) {
            continue;
        }
        // the step reads the values from `offset` on, and passes the others
        let (step, offset) = h.edge_label(e);
        let target = match step {
            Step::Run(d) => {
                let n = mono::Boundary::dom(d).len();
                let read: Vec<_> = values.drain(*offset..offset + n).collect();
                let written = d.run(&read);
                values.splice(*offset..*offset, written);
                0
            }
            Step::Test { left, .. } => match values.remove(offset + left.len()) {
                Value::Bool(b) => usize::from(!b),
                x => panic!("a test cannot read {x:?}"),
            },
            Step::Merge(..) => 0,
        };
        at = h.targets(e)[target];
    }
    let leaves = outputs.iter().position(|&v| v == at);
    (leaves.expect("a run leaves at an output"), values)
}
