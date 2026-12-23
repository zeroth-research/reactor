//! Tests of the blocks of `dataflow`, written as the Lean functions of their
//! terms.

mod common;

use base::mono::{Boundary, Mono};
use common::{Lit, check, function_type};
use dataflow::diagram::{Block, Term, Wire};
use lean::{Lean, Sorts, semantics, theory_file};
use std::fmt;
use std::fmt::Write;
use theory::bool::Bool;
use theory::real::{Add, Gt, Neg, Num, Real};
use theory::{Any, Drop, Op};

/// An instruction of the tests: an operation of the theories, or the copy of a
/// value of the sort it holds, which writes two values, the definition
/// `Test.Dup α` of [`DUP`], its semantics.
#[derive(Clone, Debug)]
enum Instr {
    Op(Op<Lit>),
    Dup(Any),
}

/// The Lean definition of [`Instr::Dup`].
const DUP: &str = "def Test.Dup (α : Type) (x : α) : α × α :=\n  (x, x)\n";

impl Boundary for Instr {
    type Gen = Any;

    fn dom(&self) -> Mono<Any> {
        match self {
            Instr::Op(op) => op.dom(),
            Instr::Dup(s) => [s.clone()].into_iter().collect(),
        }
    }

    fn cod(&self) -> Mono<Any> {
        match self {
            Instr::Op(op) => op.cod(),
            Instr::Dup(s) => [s.clone(), s.clone()].into_iter().collect(),
        }
    }
}

/// Its own semantics is [`DUP`]: those of the operations are theirs.
impl Lean for Instr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instr::Op(op) => Lean::fmt(op, f),
            Instr::Dup(s) => write!(f, "Test.Dup ({})", s.lean()),
        }
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\n{DUP}")
    }
}

/// The real sort of `[2, 3]` matrices.
fn r23() -> Real {
    Real::new([2, 3]).unwrap()
}

/// A wire of `sort`.
fn wire(sort: impl Into<Any>) -> Wire<Any> {
    Wire::new(sort.into())
}

/// The term of `op`, writing `write` and reading `read`.
fn term(op: impl Into<Op<Lit>>, write: &[&Wire<Any>], read: &[&Wire<Any>]) -> Term<Instr, Any> {
    instr(Instr::Op(op.into()), write, read)
}

/// The term of `instr`, writing `write` and reading `read`.
fn instr(instr: Instr, write: &[&Wire<Any>], read: &[&Wire<Any>]) -> Term<Instr, Any> {
    let write: Vec<Wire<Any>> = write.iter().map(|&w| w.clone()).collect();
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    if read.is_empty() {
        Term::constant(instr, write).unwrap()
    } else {
        Term::function(instr, write, read).unwrap()
    }
}

/// The block of `terms`, reading `read` and writing `write`.
fn block(
    read: &[&Wire<Any>],
    write: &[&Wire<Any>],
    terms: Vec<Term<Instr, Any>>,
) -> Block<Instr, Any> {
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    let write: Vec<Wire<Any>> = write.iter().map(|&w| w.clone()).collect();
    Block::new(read, write, terms.into_iter().map(Ok)).unwrap()
}

/// `real::Add` of `[2, 3]` matrices, as an operation of all theories.
fn add() -> Op<Lit> {
    Op::Real(Add::with_dom([r23(); 2]).unwrap().into())
}

/// `real::Neg` of `[2, 3]` matrices, as an operation of all theories.
fn neg() -> Op<Lit> {
    Op::Real(Neg::with_dom([r23()]).unwrap().into())
}

/// The block that reads the inputs `a`, `b`, `a` again and the unread `u`,
/// binds `c = a + b`, `d = -c`, drops `b`, binds `-a`, which nothing uses,
/// copies `d` into `e` and `g`, of which it uses `g`, and writes `g` and `c`.
fn sample() -> (Block<Instr, Any>, [Wire<Any>; 6]) {
    let [a, b, u, c, d, g] = [(); 6].map(|()| wire(r23()));
    let (e, unused) = (wire(r23()), wire(r23()));
    let terms = vec![
        term(add(), &[&c], &[&a, &b]),
        term(neg(), &[&d], &[&c]),
        term(
            Op::Drop(Drop::with_dom([r23().into()]).unwrap()),
            &[],
            &[&b],
        ),
        term(neg(), &[&unused], &[&a]),
        instr(Instr::Dup(r23().into()), &[&e, &g], &[&d]),
    ];
    let block = block(&[&a, &b, &a, &u], &[&g, &c], terms);
    (block, [a, b, u, c, d, g])
}

/// The Lean code of `x`.
fn lean(x: &impl Lean) -> String {
    x.lean().to_string()
}

#[test]
fn a_block_is_the_function_of_its_lets() {
    let (block, [a, b, _, c, d, g]) = sample();
    let m = "Matrix (Fin 2) (Fin 3) ℝ";
    let [a, b, c, d, g] = [a, b, c, d, g].map(|w| format!("w{}", w.id()));
    let expected = format!(
        "fun ({a} : {m}) ({b} : {m}) (_ : {m}) (_ : {m}) =>
  let {c} := NRA.Add 0 2 3 {a} {b}
  let {d} := NRA.Neg 0 2 3 {c}
  let _ := Op.Drop ({m}) {b}
  let _ := NRA.Neg 0 2 3 {a}
  let (_, {g}) := Test.Dup ({m}) {d}
  ({g}, {c})"
    );
    assert_eq!(lean(&block), expected);
}

#[test]
fn a_block_of_no_inputs_is_its_lets() {
    let x = wire(Real::new([1, 2]).unwrap());
    let one = Num::with_cod(Lit(vec![vec!["1", "2"]]), [Real::new([1, 2]).unwrap()]).unwrap();
    let block = block(&[], &[&x], vec![term(Op::Real(one.into()), &[&x], &[])]);
    let x = format!("w{}", x.id());
    assert_eq!(
        lean(&block),
        format!("let {x} := NRA.Num 0 1 2 !![1, 2]\n{x}")
    );
}

#[test]
fn the_empty_block_is_the_unit() {
    let block: Block<Instr, Any> = Block::empty();
    assert_eq!(lean(&block), "()");
}

#[test]
fn a_block_fails_where_an_instruction_does() {
    let p = theory::random::Bernoulli::with_dom([Real::new([1, 1]).unwrap()]).unwrap();
    let (x, y) = (
        wire(Real::new([1, 1]).unwrap()),
        wire(theory::bool::Bool::new([1, 1]).unwrap()),
    );
    let block = block(&[&x], &[&y], vec![term(Op::Random(p.into()), &[&y], &[&x])]);
    let mut out = String::new();
    assert_eq!(write!(out, "{}", block.lean()), Err(fmt::Error));
}

#[test]
fn a_block_uses_the_sorts_of_its_wires() {
    let b23 = Bool::new([2, 3]).unwrap();
    let (a, c, p) = (wire(r23()), wire(r23()), wire(b23));
    let gt = Op::Real(Gt::with_dom([r23(); 2]).unwrap().into());
    let drop = Op::Drop(Drop::with_dom([b23.into()]).unwrap());
    let block = block(
        &[&a],
        &[&c],
        vec![
            term(neg(), &[&c], &[&a]),
            term(gt, &[&p], &[&a, &c]),
            term(drop, &[], &[&p]),
        ],
    );
    let expected: Vec<Any> = vec![r23().into(), r23().into(), b23.into()];
    assert_eq!(block.sorts(), expected);
}

/// Each block has, in Lean, the type of a function from the types of its
/// inputs to those of its outputs, against the file of the operations, and
/// Lean says nothing of it: no wire it binds is unused.
#[test]
fn a_block_has_the_lean_type_of_its_boundary() {
    let x = wire(Real::new([1, 2]).unwrap());
    let one = Num::with_cod(Lit(vec![vec!["1", "2"]]), [Real::new([1, 2]).unwrap()]).unwrap();
    let blocks = [
        sample().0,
        block(&[], &[&x], vec![term(Op::Real(one.into()), &[&x], &[])]),
        Block::empty(),
    ];
    let mut source = theory_file();
    writeln!(source, "\nnoncomputable section\n{}", semantics::<Instr>()).unwrap();
    for block in &blocks {
        let ty = function_type(&block.dom(), &block.cod());
        let code = lean(block).replace('\n', "\n  ");
        writeln!(source, "example : {ty} :=\n  {code}\n").unwrap();
    }
    writeln!(source, "end").unwrap();
    check::lean(&source);
}
