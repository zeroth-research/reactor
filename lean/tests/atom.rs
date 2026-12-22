//! Tests of the atoms of `reactive`, written as the Lean definitions of their
//! blocks.

mod common;

use base::differentiable::Differentiable;
use common::{Lit, check};
use dataflow::diagram::{Block, Term, Wire};
use lean::{Lean, theory_file};
use reactive::{Atom, Var};
use std::fmt::Write;
use theory::bool::Bool;
use theory::real::{Gt, Mul, Neg, Num, Real};
use theory::{Any, Op};

type B = Block<Op<Lit>, Any>;

/// The real sort of `[1, 1]` matrices, of degree 0.
fn real() -> Real {
    Real::new([1, 1]).unwrap()
}

/// A wire of `sort`.
fn wire(sort: impl Into<Any>) -> Wire<Any> {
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

/// The block `a ↦ -a` of `real()`.
fn negation() -> B {
    let (a, b) = (wire(real()), wire(real()));
    block(
        &[&a],
        &b,
        vec![term(Neg::with_dom([real()]).unwrap(), &b, &[&a])],
    )
}

/// The sequential atom of `x`, which starts at 0 and is negated at each step.
fn flip(x: &Var<Any>) -> Atom<B, B, B, Any> {
    let x0 = wire(real());
    let init = block(&[], &x0, vec![zero(&x0)]);
    Atom::sequential([x.clone()], [x.clone()], [], init, negation()).unwrap()
}

/// The combinatorial atom of `positive`, whether `x` is positive, of its next
/// value.
fn sign(positive: &Var<Any>, x: &Var<Any>) -> Atom<B, B, B, Any> {
    let (a, z, p) = (wire(real()), wire(real()), wire(Bool::new([1, 1]).unwrap()));
    let gt = Gt::with_dom([real(); 2]).unwrap();
    let assign = block(&[&a], &p, vec![zero(&z), term(gt, &p, &[&a, &z])]);
    Atom::combinatorial([positive.clone()], [x.clone()], assign).unwrap()
}

/// The differential atom of `y`, starting at `-x` and flowing as `y · ẋ`.
fn follow(y: &Var<Any>, x: &Var<Any>) -> Atom<B, B, B, Any> {
    let (latched, dx, dy) = (wire(real()), wire(real().tangent()), wire(real().tangent()));
    let mul = Mul::with_dom([real(), real().tangent()]).unwrap();
    let flow = block(
        &[&latched, &dx],
        &dy,
        vec![term(mul, &dy, &[&latched, &dx])],
    );
    Atom::differential([y.clone()], [y.clone()], [x.clone()], negation(), flow).unwrap()
}

/// The Lean code of `x`.
fn lean(x: &impl Lean) -> String {
    x.lean().to_string()
}

/// The Lean code of `x`, as the body of a definition: each line but the first
/// indented by two spaces.
fn body(x: &impl Lean) -> String {
    lean(x).replace('\n', "\n  ")
}

#[test]
fn an_atom_is_the_definitions_of_its_blocks() {
    let x = Var::new(Any::from(real()));
    let atom = flip(&x);
    let (m, x) = ("Matrix (Fin 1) (Fin 1) ℝ", x.id());
    let (init, next, flow) = (body(atom.init()), body(atom.next()), body(atom.flow()));
    let expected = format!(
        "/-- The initial action, from no variable to the controlled `v{x}'`. -/
def init : {m} :=
  {init}

/-- The update, from the read `v{x}` to the controlled `v{x}'`. -/
def next : {m} → {m} :=
  {next}

/-- The flow, from the read `v{x}` to the controlled `dv{x}`. -/
def flow : {m} → {m} :=
  {flow}
"
    );
    assert_eq!(lean(&atom), expected);
}

#[test]
fn the_documentation_names_each_role_of_the_variables() {
    let (y, x) = (Var::new(Any::from(real())), Var::new(Any::from(real())));
    let code = lean(&follow(&y, &x));
    let (y, x) = (y.id(), x.id());
    for doc in [
        format!("/-- The initial action, from the awaited `v{x}'` to the controlled `v{y}'`. -/"),
        format!(
            "/-- The update, from the read `v{y}` and the awaited `v{x}'` to the controlled `v{y}'`. -/"
        ),
        format!(
            "/-- The flow, from the read `v{y}` and the awaited `dv{x}` to the controlled `dv{y}`. -/"
        ),
    ] {
        assert!(code.contains(&doc), "{doc}\nnot in\n{code}");
    }
}

/// Each atom's definitions have, in Lean, the types of their boundaries,
/// against the file of the operations, each atom in a namespace of its own,
/// and Lean says nothing of them.
#[test]
fn an_atom_has_the_lean_types_of_its_blocks() {
    let (x, y) = (Var::new(Any::from(real())), Var::new(Any::from(real())));
    let positive = Var::new(Any::from(Bool::new([1, 1]).unwrap()));
    let atoms = [flip(&x), sign(&positive, &x), follow(&y, &x)];
    let mut source = theory_file();
    writeln!(source, "\nnoncomputable section\n").unwrap();
    for (i, atom) in atoms.iter().enumerate() {
        writeln!(
            source,
            "namespace atom{i}\n\n{}\nend atom{i}\n",
            atom.lean()
        )
        .unwrap();
    }
    writeln!(source, "end").unwrap();
    check::lean(&source);
}
