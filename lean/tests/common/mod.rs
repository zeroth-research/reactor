//! Helpers shared by the tests: the Lean check, the matrices of Lean literals
//! that the operations hold, and the atoms of the `atom` and `module` tests.
#![allow(dead_code)]

pub mod check;

use base::differentiable::Differentiable;
use base::mono::Mono;
use dataflow::diagram::{Block, Term, Wire};
use lean::Lean;
use reactive::{Atom, Var};
use std::fmt;
use theory::bool::Bool;
use theory::real::{Add, Gt, MatMul, Mul, Neg, Num, Real, Transpose};
use theory::{Any, Matrix, Op};

/// A matrix of the Lean literals of its entries, row by row, written as
/// Mathlib's `!![a, b; c, d]`.
#[derive(Clone, Debug)]
pub struct Lit(pub Vec<Vec<&'static str>>);

impl Matrix for Lit {
    fn shape(&self) -> [usize; 2] {
        [self.0.len(), self.0[0].len()]
    }
}

/// Mathlib has the literals, so that they have no semantics of their own.
impl Lean for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows: Vec<String> = self.0.iter().map(|row| row.join(", ")).collect();
        write!(f, "!![{}]", rows.join("; "))
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// Shown to people as written in Lean, for the messages of the tests.
impl fmt::Display for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Lean::fmt(self, f)
    }
}

/// The Lean type of a function from the sorts of `dom` to those of `cod`:
/// `X₁ → … → Xₖ → Y`, where the result `Y` is `Unit` for no sort, the type of
/// the sort for one, and the product `Y₁ × … × Yₗ` for several.
pub fn function_type<S: Lean>(dom: &Mono<S>, cod: &Mono<S>) -> String {
    let mut out = String::new();
    for x in dom {
        out.push_str(&format!("{} → ", x.lean()));
    }
    match cod.as_slice() {
        [] => out.push_str("Unit"),
        ys => {
            let ys: Vec<String> = ys.iter().map(|y| y.lean().to_string()).collect();
            out.push_str(&ys.join(" × "));
        }
    }
    out
}

/// A block of the atoms, of the operations of all theories.
pub type B = Block<Op<Lit>, Any>;

/// The real sort of `[1, 1]` matrices, of degree 0.
pub fn real() -> Real {
    Real::new([1, 1]).unwrap()
}

/// A wire of `sort`.
pub fn wire(sort: impl Into<Any>) -> Wire<Any> {
    Wire::new(sort.into())
}

/// The term of `op`, writing `write` and reading `read`.
fn term(
    op: impl Into<theory::real::NRA<Lit>>,
    write: &Wire<Any>,
    read: &[&Wire<Any>],
) -> Term<Op<Lit>, Any> {
    let op = Op::Real(op.into());
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    if read.is_empty() {
        Term::constant(op, [write.clone()]).unwrap()
    } else {
        Term::function(op, [write.clone()], read).unwrap()
    }
}

/// The block of `terms`, reading `read` and writing `write`.
fn block(read: &[&Wire<Any>], write: &Wire<Any>, terms: Vec<Term<Op<Lit>, Any>>) -> B {
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    Block::new(read, [write.clone()], terms.into_iter().map(Ok)).unwrap()
}

/// The constant 0 of `real()`, written into `w`.
fn zero(w: &Wire<Any>) -> Term<Op<Lit>, Any> {
    term(
        Num::with_cod(Lit(vec![vec!["0"]]), [real()]).unwrap(),
        w,
        &[],
    )
}

/// The block `a ↦ -⋯-a` of `real()`, of `n` negations in a chain, each of the
/// value of the one before.
pub fn negations(n: usize) -> B {
    let wires: Vec<Wire<Any>> = (0..=n).map(|_| wire(real())).collect();
    let neg = || Neg::with_dom([real()]).unwrap();
    let terms = (wires.windows(2))
        .map(|pair| term(neg(), &pair[1], &[&pair[0]]))
        .collect();
    block(&[&wires[0]], &wires[n], terms)
}

/// The block `a ↦ a + cᵀ·c` of `real()`, of the constant `c`, a column of `n`
/// ones: of no literal but that of `c`, whose entries are its `n` rows.
pub fn column(n: usize) -> B {
    let (col, row) = (Real::new([n, 1]).unwrap(), Real::new([1, n]).unwrap());
    let (a, c, t) = (wire(real()), wire(col), wire(row));
    let (p, s) = (wire(real()), wire(real()));
    let terms = vec![
        term(
            Num::with_cod(Lit(vec![vec!["1"]; n]), [col]).unwrap(),
            &c,
            &[],
        ),
        term(Transpose::with_dom([col]).unwrap(), &t, &[&c]),
        term(MatMul::with_dom([row, col]).unwrap(), &p, &[&t, &c]),
        term(Add::with_dom([real(), real()]).unwrap(), &s, &[&a, &p]),
    ];
    block(&[&a], &s, terms)
}

/// The sequential atom of `x`, which starts at 0 and is updated by `next`.
pub fn sequential(x: &Var<Any>, next: B) -> Atom<B, B, B, Any> {
    let x0 = wire(real());
    let init = block(&[], &x0, vec![zero(&x0)]);
    Atom::sequential([x.clone()], [x.clone()], [], init, next).unwrap()
}

/// The sequential atom of `x`, which starts at 0 and is negated at each step.
pub fn flip(x: &Var<Any>) -> Atom<B, B, B, Any> {
    sequential(x, negations(1))
}

/// The combinatorial atom of `positive`, whether `x` is positive, of its next
/// value.
pub fn sign(positive: &Var<Any>, x: &Var<Any>) -> Atom<B, B, B, Any> {
    let (a, z, p) = (wire(real()), wire(real()), wire(Bool::new([1, 1]).unwrap()));
    let gt = Gt::with_dom([real(); 2]).unwrap();
    let assign = block(&[&a], &p, vec![zero(&z), term(gt, &p, &[&a, &z])]);
    Atom::combinatorial([positive.clone()], [x.clone()], assign).unwrap()
}

/// The differential atom of `y`, starting at `-x` and flowing as `y · ẋ`.
pub fn follow(y: &Var<Any>, x: &Var<Any>) -> Atom<B, B, B, Any> {
    let (latched, dx, dy) = (wire(real()), wire(real().tangent()), wire(real().tangent()));
    let mul = Mul::with_dom([real(), real().tangent()]).unwrap();
    let flow = block(
        &[&latched, &dx],
        &dy,
        vec![term(mul, &dy, &[&latched, &dx])],
    );
    Atom::differential([y.clone()], [y.clone()], [x.clone()], negations(1), flow).unwrap()
}
