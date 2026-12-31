//! A whole program built through the public API alone, with operations and
//! steps defined as a user of the crate defines them. Its integers are copied
//! and dropped, and its steps test booleans and fold.

use std::convert::Infallible;
use std::iter;

use base::mono;
use base::mono::{Copy, Drop, Mono};
use base::poly::{self, Fold, Poly, Skip};
use dataflow::string::String;
use dataflow::tape::Tape;

/// The sorts of the language.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sort {
    Int,
    Bool,
}

use Sort::{Bool, Int};

/// The operations of the language.
#[derive(Clone, Debug, PartialEq)]
enum Op {
    /// The first less the second, `Int ⊗ Int → Int`.
    Sub,
    /// The product, `Int ⊗ Int → Int`.
    Mul,
    /// Whether the first is less than the second, `Int ⊗ Int → Bool`.
    Lt,
    /// Some opaque function, `Int ⊗ Int → Int`.
    F,
    /// The copy, `x → x ⊗ x`.
    Copy(Sort),
    /// The dropping, `x → I`.
    Drop(Sort),
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match *self {
            Op::Sub | Op::Mul | Op::Lt | Op::F => mono![Int, Int],
            Op::Copy(x) | Op::Drop(x) => mono![x],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match *self {
            Op::Sub | Op::Mul | Op::F => mono![Int],
            Op::Lt => mono![Bool],
            Op::Copy(x) => mono![x; 2],
            Op::Drop(_) => mono![],
        }
    }
}

impl Copy for Op {
    type Error = Infallible;

    fn copy(x: Sort) -> Result<Self, Infallible> {
        Ok(Op::Copy(x))
    }
}

impl Drop for Op {
    type Error = Infallible;

    fn drop(x: Sort) -> Result<Self, Infallible> {
        Ok(Op::Drop(x))
    }
}

/// The straight-line programs of the language.
type Diagram = String<Sort, Op>;

/// The steps of the language.
#[derive(Clone, Debug, PartialEq)]
enum Step {
    /// Runs a string diagram.
    Run(Diagram),
    /// The test `l ⊗ Bool ⊗ r → l ⊗ r ⊕ l ⊗ r`, which goes to the first
    /// summand if the boolean is true, and to the second if it is false.
    Test { l: Mono<Sort>, r: Mono<Sort> },
    /// The fold, `x ⊕ x → x`.
    Fold(Mono<Sort>),
}

impl poly::Boundary for Step {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        match self {
            Step::Run(d) => poly::Boundary::dom(d),
            Step::Test { l, r } => (l.clone() * mono![Bool] * r.clone()).into(),
            Step::Fold(x) => x.clone() + x.clone(),
        }
    }

    fn cod(&self) -> Poly<Sort> {
        match self {
            Step::Run(d) => poly::Boundary::cod(d),
            Step::Test { l, r } => iter::repeat_n(l.clone() * r.clone(), 2).collect(),
            Step::Fold(x) => x.clone().into(),
        }
    }
}

impl Fold for Step {
    type Error = Infallible;

    fn fold(x: Mono<Sort>) -> Result<Self, Infallible> {
        Ok(Step::Fold(x))
    }
}

impl Skip for Step {
    type Error = Infallible;

    fn skip(x: Mono<Sort>) -> Result<Self, Infallible> {
        Ok(Step::Run(Diagram::identity(x)))
    }
}

/// The product of steps, where a test or a fold may only have
/// identities beside it.
impl iter::Product for Step {
    fn product<I: Iterator<Item = Self>>(steps: I) -> Self {
        // The sorts of a diagram that is an identity.
        let sorts = |d: Diagram| {
            let sorts = mono::Boundary::dom(&d);
            assert_eq!(d, Diagram::identity(sorts.clone()));
            sorts
        };
        steps.fold(Step::Run(Diagram::identity([])), |a, b| match (a, b) {
            (Step::Run(a), Step::Run(b)) => Step::Run(a.tensor(b)),
            (Step::Run(d), Step::Test { l, r }) => Step::Test { l: sorts(d) * l, r },
            (Step::Test { l, r }, Step::Run(d)) => Step::Test { l, r: r * sorts(d) },
            (Step::Run(d), Step::Fold(x)) => Step::Fold(sorts(d) * x),
            (Step::Fold(x), Step::Run(d)) => Step::Fold(x * sorts(d)),
            (a, b) => panic!("no step is the product of {a:?} and {b:?}"),
        })
    }
}

/// The tapes of the language.
type T = Tape<Sort, Step>;

/// The test of a boolean that comes before the sorts `r`.
fn test(r: Mono<Sort>) -> Step {
    Step::Test { l: mono![], r }
}

/// The tape that runs `d`.
fn run(d: Diagram) -> T {
    T::lift(Step::Run(d))
}

/// The condition of the program and the values the branches read,
/// `x, y ↦ x·x < y, y, x`.
fn condition() -> Diagram {
    let copy = || Diagram::copy(Int).unwrap();
    let three = copy()
        .then(copy().tensor(Diagram::identity([Int])))
        .unwrap();
    let copies = three.tensor(copy());
    // The values are now x, x, x, y, y.
    let sorts = [Int; 5];
    let order = Diagram::permutation(sorts, [0, 1, 3, 4, 2]).unwrap();
    let square = Diagram::lift(Op::Mul).tensor(Diagram::identity([Int; 3]));
    let compare = Diagram::lift(Op::Lt).tensor(Diagram::identity([Int; 2]));
    [order, square, compare]
        .into_iter()
        .try_fold(copies, Diagram::then)
        .unwrap()
}

/// Goes on with `first` or with `second`, as `test` says, which both leave at
/// `x`.
fn branch(test: Step, first: T, second: T, x: Mono<Sort>) -> T {
    (T::lift(test).then(first.sum(second)))
        .and_then(|t| t.then(T::fold(x).unwrap()))
        .unwrap()
}

/// `x, y ↦ if x·x < y then f(y, x) else y`.
fn program() -> T {
    let f = run(Diagram::lift(Op::F));
    let first = run(Diagram::identity([Int]).tensor(Diagram::drop(Int).unwrap()));
    let branch = branch(test(mono![Int, Int]), f, first, mono![Int]);
    run(condition()).then(branch).unwrap()
}

#[test]
fn goes_from_its_values_to_its_result() {
    let t = program();
    assert_eq!(poly::Boundary::dom(&t), mono![Int, Int].into());
    assert_eq!(poly::Boundary::cod(&t), mono![Int].into());
}

#[test]
fn does_not_depend_on_how_its_parts_are_grouped() {
    let f = run(Diagram::lift(Op::F));
    let first = run(Diagram::identity([Int]).tensor(Diagram::drop(Int).unwrap()));
    let enter = (run(condition()))
        .then(T::lift(test(mono![Int, Int])))
        .unwrap();
    let leave = (f.sum(first)).then(T::fold(mono![Int]).unwrap());
    assert_eq!(enter.then(leave.unwrap()).unwrap(), program());
}

#[test]
fn whiskered_is_the_program_of_the_whiskered_parts() {
    let (l, r) = (mono![Bool], mono![Int]);
    let whisker = |t: T| t.whisker(l.clone(), r.clone()).unwrap();
    let f = run(Diagram::lift(Op::F));
    let first = run(Diagram::identity([Int]).tensor(Diagram::drop(Int).unwrap()));
    let test = Step::Test {
        l: l.clone(),
        r: mono![Int, Int] * r.clone(),
    };
    let branch = branch(
        test,
        whisker(f),
        whisker(first),
        l.clone() * mono![Int] * r.clone(),
    );
    let expected = whisker(run(condition())).then(branch).unwrap();
    assert_eq!(whisker(program()), expected);
}

#[test]
fn a_program_of_programs_side_by_side() {
    let shifted = |t: T| t.then(run(Diagram::copy(Int).unwrap()));
    let two: T = [program(), program()].into_iter().sum();
    let joined = two.then(T::fold(mono![Int]).unwrap()).unwrap();
    let t = shifted(joined)
        .and_then(|t| t.then(run(Diagram::lift(Op::Sub))))
        .unwrap();
    assert_eq!(poly::Boundary::dom(&t), mono![Int, Int] + mono![Int, Int]);
    assert_eq!(poly::Boundary::cod(&t), mono![Int].into());
}

#[test]
fn two_programs_on_separate_values() {
    let two = program().tensor(program()).unwrap();
    let first = program().whisker(mono![], mono![Int, Int]).unwrap();
    let second = program().whisker(mono![Int], mono![]).unwrap();
    assert_eq!(two, first.then(second).unwrap());
    assert_eq!(poly::Boundary::dom(&two), mono![Int; 4].into());
    assert_eq!(poly::Boundary::cod(&two), mono![Int; 2].into());
}
