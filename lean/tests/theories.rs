//! Tests of the sorts and operations of `theory`, written as Lean 4 code,
//! and of the Lean file of the operations.

mod common;

use base::differentiable::Differentiable;
use base::mono::Boundary;
use common::{Lit, check, function_type};
use lean::{Declare, Lean, semantics, theory_file};
use std::fmt;
use std::fmt::Write;
use theory::bool::Bool;
use theory::r#enum::Enum;
use theory::event::Event;
use theory::int::Int;
use theory::real::Real;
use theory::word::Word;
use theory::zero::Real0;
use theory::{Any, Bools, Enums, Ints, Op, Reals, Words};

/// The `[m, n]` matrix of `entry`.
fn lit(entry: &'static str, [m, n]: [usize; 2]) -> Lit {
    Lit(vec![vec![entry; n]; m])
}

fn real(shape: [usize; 2]) -> Real {
    Real::new(shape).unwrap()
}

fn int(shape: [usize; 2]) -> Int {
    Int::new(shape).unwrap()
}

fn boolean(shape: [usize; 2]) -> Bool {
    Bool::new(shape).unwrap()
}

fn word(width: usize, shape: [usize; 2]) -> Word {
    Word::new(width, shape).unwrap()
}

/// An operation of real arithmetic, as an operation of all theories.
fn nra(op: impl Into<theory::real::NRA<Lit>>) -> Op<Lit> {
    Op::Real(op.into())
}

/// An operation of integer arithmetic, as an operation of all theories.
fn nia(op: impl Into<theory::int::NIA<Lit>>) -> Op<Lit> {
    Op::Int(op.into())
}

/// An operation of boolean algebra, as an operation of all theories.
fn prop(op: impl Into<theory::bool::Prop<Lit>>) -> Op<Lit> {
    Op::Bool(op.into())
}

/// An operation of bit-vectors, as an operation of all theories.
fn bv(op: impl Into<theory::word::BV<Lit>>) -> Op<Lit> {
    Op::Word(op.into())
}

/// An operation of each kind of every theory but `random`, of matrices of the
/// shape `[2, 3]` where it may, and of words of 8 bits, with the enumeration
/// they read, whose last member, `end`, is a keyword of Lean.
fn samples() -> (Vec<Op<Lit>>, Enum) {
    use theory::{bool as b, r#enum as e, event as ev, int as i, real as r, word as w};

    let (r23, i23, b23, b11) = (real([2, 3]), int([2, 3]), boolean([2, 3]), boolean([1, 1]));
    let d23 = r23.tangent();
    let w23 = word(8, [2, 3]);
    let status = Enum::new(["idle", "busy", "end"]).unwrap();
    let event = Event::new();
    let ops: Vec<Op<Lit>> = vec![
        // real arithmetic, of plain reals and of rates of change, of degree 1
        // and 2, so that the degree each writes is checked
        r::Num::with_cod(lit("1.5", [2, 1]), [real([2, 1])])
            .map(nra)
            .unwrap(),
        r::Num::with_cod(lit("1", [2, 1]), [real([2, 1]).tangent()])
            .map(nra)
            .unwrap(),
        r::Scale::with_dom(lit("-2", [2, 3]), [r23])
            .map(nra)
            .unwrap(),
        r::Scale::with_dom(lit("-2", [2, 3]), [d23])
            .map(nra)
            .unwrap(),
        r::Add::with_dom([r23; 2]).map(nra).unwrap(),
        r::Add::with_dom([d23; 2]).map(nra).unwrap(),
        r::Sub::with_dom([r23; 2]).map(nra).unwrap(),
        r::Mul::with_dom([r23, d23]).map(nra).unwrap(),
        r::Mul::with_dom([d23, d23]).map(nra).unwrap(),
        r::Div::with_dom([r23; 2]).map(nra).unwrap(),
        r::Div::with_dom([d23, r23]).map(nra).unwrap(),
        r::Div::with_dom([d23, d23]).map(nra).unwrap(),
        r::Linear::with_dom(lit("0.25", [4, 2]), [r23])
            .map(nra)
            .unwrap(),
        r::Linear::with_dom(lit("0.25", [4, 2]), [d23])
            .map(nra)
            .unwrap(),
        r::Affine::with_dom(lit("1", [4, 2]), lit("2", [4, 3]), [r23])
            .map(nra)
            .unwrap(),
        r::Affine::with_dom(lit("1", [4, 2]), lit("2", [4, 3]), [d23])
            .map(nra)
            .unwrap(),
        r::ReLU::with_dom([r23]).map(nra).unwrap(),
        r::Abs::with_dom([r23]).map(nra).unwrap(),
        r::Neg::with_dom([r23]).map(nra).unwrap(),
        r::Neg::with_dom([d23]).map(nra).unwrap(),
        r::Zero::with_cod([r23]).map(nra).unwrap(),
        r::Zero::with_cod([d23]).map(nra).unwrap(),
        r::Argmax::with_dom([r23]).map(nra).unwrap(),
        r::Argmax::with_dom([d23]).map(nra).unwrap(),
        r::Min::with_dom([r23; 2]).map(nra).unwrap(),
        r::Max::with_dom([r23; 2]).map(nra).unwrap(),
        r::Transpose::with_dom([r23]).map(nra).unwrap(),
        r::Transpose::with_dom([d23]).map(nra).unwrap(),
        r::MatMul::with_dom([r23, real([3, 4])]).map(nra).unwrap(),
        r::MatMul::with_dom([d23, real([3, 4]).tangent()])
            .map(nra)
            .unwrap(),
        r::Lt::with_dom([r23; 2]).map(nra).unwrap(),
        r::Lt::with_dom([d23; 2]).map(nra).unwrap(),
        r::Le::with_dom([r23; 2]).map(nra).unwrap(),
        r::Gt::with_dom([r23; 2]).map(nra).unwrap(),
        r::Ge::with_dom([r23; 2]).map(nra).unwrap(),
        r::Eq::with_dom([r23; 2]).map(nra).unwrap(),
        r::Ne::with_dom([r23; 2]).map(nra).unwrap(),
        r::Ite::with_dom([b23.into(), r23.into(), r23.into()])
            .map(nra)
            .unwrap(),
        r::Ite::with_dom([b23.into(), d23.into(), d23.into()])
            .map(nra)
            .unwrap(),
        r::broadcast::Ite::with_dom([Reals::Bool(b11), r23.into(), r23.into()])
            .map(nra)
            .unwrap(),
        r::broadcast::Ite::with_dom([Reals::Bool(b11), d23.into(), d23.into()])
            .map(nra)
            .unwrap(),
        // integer arithmetic
        i::Num::with_cod(lit("-3", [2, 3]), [i23]).map(nia).unwrap(),
        i::Scale::with_dom(lit("2", [2, 3]), [i23])
            .map(nia)
            .unwrap(),
        i::Add::with_dom([i23; 2]).map(nia).unwrap(),
        i::Sub::with_dom([i23; 2]).map(nia).unwrap(),
        i::Mul::with_dom([i23; 2]).map(nia).unwrap(),
        i::Div::with_dom([i23; 2]).map(nia).unwrap(),
        i::Mod::with_dom([i23; 2]).map(nia).unwrap(),
        i::Linear::with_dom(lit("1", [4, 2]), [i23])
            .map(nia)
            .unwrap(),
        i::Affine::with_dom(lit("1", [4, 2]), lit("-1", [4, 3]), [i23])
            .map(nia)
            .unwrap(),
        i::ReLU::with_dom([i23]).map(nia).unwrap(),
        i::Abs::with_dom([i23]).map(nia).unwrap(),
        i::Neg::with_dom([i23]).map(nia).unwrap(),
        i::Argmax::with_dom([i23]).map(nia).unwrap(),
        i::Min::with_dom([i23; 2]).map(nia).unwrap(),
        i::Max::with_dom([i23; 2]).map(nia).unwrap(),
        i::Transpose::with_dom([i23]).map(nia).unwrap(),
        i::MatMul::with_dom([i23, int([3, 4])]).map(nia).unwrap(),
        i::Lt::with_dom([i23; 2]).map(nia).unwrap(),
        i::Le::with_dom([i23; 2]).map(nia).unwrap(),
        i::Gt::with_dom([i23; 2]).map(nia).unwrap(),
        i::Ge::with_dom([i23; 2]).map(nia).unwrap(),
        i::Eq::with_dom([i23; 2]).map(nia).unwrap(),
        i::Ne::with_dom([i23; 2]).map(nia).unwrap(),
        i::Ite::with_dom([b23.into(), i23.into(), i23.into()])
            .map(nia)
            .unwrap(),
        i::broadcast::Ite::with_dom([Ints::Bool(b11), i23.into(), i23.into()])
            .map(nia)
            .unwrap(),
        // boolean algebra
        b::Truth::new(lit("true", [2, 3])).map(prop).unwrap(),
        b::And::with_dom([b23; 2]).map(prop).unwrap(),
        b::Or::with_dom([b23; 2]).map(prop).unwrap(),
        b::Xor::with_dom([b23; 2]).map(prop).unwrap(),
        b::Not::with_dom([b23]).map(prop).unwrap(),
        b::Eq::with_dom([b23; 2]).map(prop).unwrap(),
        b::Ne::with_dom([b23; 2]).map(prop).unwrap(),
        b::Ite::with_dom([b23; 3]).map(prop).unwrap(),
        b::broadcast::Ite::with_dom([b11, b23, b23])
            .map(prop)
            .unwrap(),
        b::reduce::And::with_dom(0, [b23]).map(prop).unwrap(),
        b::reduce::And::with_dom(1, [b23]).map(prop).unwrap(),
        b::reduce::Or::with_dom(0, [b23]).map(prop).unwrap(),
        b::reduce::Or::with_dom(1, [b23]).map(prop).unwrap(),
        // bit-vectors
        w::Num::with_cod(lit("200", [2, 3]), [w23]).map(bv).unwrap(),
        w::Concat::with_dom([w23, word(4, [2, 3])]).map(bv).unwrap(),
        w::Extract::with_dom(5, 2, [w23]).map(bv).unwrap(),
        w::Repeat::with_dom(3, [w23]).map(bv).unwrap(),
        w::Not::with_dom([w23]).map(bv).unwrap(),
        w::And::with_dom([w23; 2]).map(bv).unwrap(),
        w::Or::with_dom([w23; 2]).map(bv).unwrap(),
        w::Xor::with_dom([w23; 2]).map(bv).unwrap(),
        w::Nand::with_dom([w23; 2]).map(bv).unwrap(),
        w::Nor::with_dom([w23; 2]).map(bv).unwrap(),
        w::Xnor::with_dom([w23; 2]).map(bv).unwrap(),
        w::Neg::with_dom([w23]).map(bv).unwrap(),
        w::Ite::with_dom([b23.into(), w23.into(), w23.into()])
            .map(bv)
            .unwrap(),
        w::broadcast::Ite::with_dom([Words::Bool(b11), w23.into(), w23.into()])
            .map(bv)
            .unwrap(),
        w::Add::with_dom([w23; 2]).map(bv).unwrap(),
        w::Sub::with_dom([w23; 2]).map(bv).unwrap(),
        w::Mul::with_dom([w23; 2]).map(bv).unwrap(),
        w::Shl::with_dom([w23; 2]).map(bv).unwrap(),
        w::RotateLeft::with_dom(3, [w23]).map(bv).unwrap(),
        w::RotateRight::with_dom(11, [w23]).map(bv).unwrap(),
        w::Eq::with_dom([w23; 2]).map(bv).unwrap(),
        w::Ne::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Div::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Abs::with_dom([w23]).map(bv).unwrap(),
        w::signed::Rem::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Mod::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Shr::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Extend::with_dom(4, [w23]).map(bv).unwrap(),
        w::signed::Lt::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Le::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Gt::with_dom([w23; 2]).map(bv).unwrap(),
        w::signed::Ge::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Div::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Rem::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Shr::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Extend::with_dom(4, [w23]).map(bv).unwrap(),
        w::unsigned::Lt::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Le::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Gt::with_dom([w23; 2]).map(bv).unwrap(),
        w::unsigned::Ge::with_dom([w23; 2]).map(bv).unwrap(),
        // enumerations
        e::Op::from(status.get("end").unwrap()).into(),
        e::Op::from(e::Eq::with_dom([status.clone(), status.clone()]).unwrap()).into(),
        e::Op::from(e::Ne::with_dom([status.clone(), status.clone()]).unwrap()).into(),
        e::Op::from(
            e::Ite::with_dom([
                Enums::Bool(b11),
                status.clone().into(),
                status.clone().into(),
            ])
            .unwrap(),
        )
        .into(),
        // events, the exclusive or of each of its domains
        ev::Op::from(ev::Xor::with_dom([event.into(), event.into()]).unwrap()).into(),
        ev::Op::from(ev::Xor::with_dom([event.into(), Bools::Bool(b11)]).unwrap()).into(),
        ev::Op::from(ev::Xor::with_dom([Bools::Bool(b11), event.into()]).unwrap()).into(),
        ev::Op::from(ev::Even::with_cod([event])).into(),
        // the structural operations
        Op::Skip(theory::Skip::with_dom([r23.into()]).unwrap()),
        Op::Skip(theory::Skip::with_dom([status.clone().into()]).unwrap()),
        Op::Skip(theory::Skip::with_dom([Real0.into()]).unwrap()),
        Op::Drop(theory::Drop::with_dom([w23.into()]).unwrap()),
        Op::Zero(theory::zero::Zero),
    ];
    (ops, status)
}

/// The Lean code of `x`.
fn lean(x: &impl Lean) -> String {
    x.lean().to_string()
}

#[test]
fn sorts_are_written_as_their_lean_types() {
    let cases: Vec<(Any, &str)> = vec![
        (real([2, 3]).into(), "Matrix (Fin 2) (Fin 3) ℝ"),
        (
            real([2, 3]).tangent().into(),
            "Matrix (Fin 2) (Fin 3) (Tan ℝ)",
        ),
        (
            real([2, 3]).tangent().tangent().into(),
            "Matrix (Fin 2) (Fin 3) (Tan (Tan ℝ))",
        ),
        (int([1, 4]).into(), "Matrix (Fin 1) (Fin 4) ℤ"),
        (boolean([3, 1]).into(), "Matrix (Fin 3) (Fin 1) Bool"),
        (word(8, [2, 2]).into(), "Matrix (Fin 2) (Fin 2) (BitVec 8)"),
        (Event::new().into(), "Event"),
        (Real0.into(), "Unit"),
    ];
    for (sort, expected) in cases {
        assert_eq!(lean(&sort), expected, "{sort}");
    }
    let e = Enum::new(["a"]).unwrap();
    assert_eq!(lean(&Any::from(e.clone())), e.to_string());
    assert_eq!(lean(&Reals::from(real([1, 1]))), "Matrix (Fin 1) (Fin 1) ℝ");
}

/// The reals of each degree are a type of their own: Lean takes neither a
/// rate of change for the value that changes, nor that value for its rate of
/// change, nor a rate of one order for one of another; but it takes the
/// entries of the operations' definitions, `Tan.iter d ℝ`, of a degree that
/// an operation adds up, `0 + 1`, for those of the sort.
#[test]
fn the_reals_of_each_degree_are_a_type_of_their_own() {
    let (x, dx) = (real([2, 3]), real([2, 3]).tangent());
    let mut source = theory_file();
    for (from, to) in [(x, dx), (dx, x), (dx, dx.tangent())] {
        let (from, to) = (from.lean(), to.lean());
        writeln!(
            source,
            "\n#guard_msgs (drop info) in\n#check_failure (fun x => x : {from} → {to})"
        )
        .unwrap();
    }
    writeln!(
        source,
        "\nexample : Matrix (Fin 2) (Fin 3) (Tan.iter (0 + 1) ℝ) → {} :=\n  fun x => x",
        dx.lean()
    )
    .unwrap();
    check::lean(&source);
}

/// The operations of plain reals are, to `simp`, Mathlib's, and `simp` sees
/// the entries of the operations' definitions, `Tan.iter d ℝ`, as those of
/// the sorts, which a statement is written with, so that it proves what is
/// stated of rates of change too.
#[test]
fn simp_takes_the_operations_of_plain_reals_for_mathlibs() {
    let (x22, x23, x34) = (real([2, 2]), real([2, 3]), real([3, 4]));
    let dx = real([1, 1]).tangent();
    let (x22, x23, x34, dx) = (x22.lean(), x23.lean(), x34.lean(), dx.lean());
    let mut source = theory_file();
    write!(
        source,
        "
example (x y : {x22}) : NRA.Add 0 2 2 x y = x + y := by
  simp [NRA.Add]

example (x : {x23}) (y : {x34}) : NRA.MatMul 0 0 2 3 4 x y = x * y := by
  simp [NRA.MatMul]

example (x : {dx}) : NRA.Add 1 1 1 x (NRA.Zero 1 1 1) = x := by
  ext i j
  simp [NRA.Add, NRA.Zero]
"
    )
    .unwrap();
    check::lean(&source);
}

#[test]
fn an_enumeration_is_declared_as_the_inductive_type_of_its_members() {
    let e = Enum::new(["idle", "end"]).unwrap();
    let expected = format!(
        "inductive {e} where\n  | m_idle\n  | m_end\n  deriving DecidableEq\n\n\
         /-- The tangent of `{e}`, which does not change continuously, is `Real0`. -/\n\
         instance : HasTangent {e} Unit :=\n  ⟨⟩\n"
    );
    assert_eq!(e.declaration().to_string(), expected);
    assert_eq!(Any::from(e).declaration().to_string(), expected);
    assert_eq!(Any::from(real([1, 1])).declaration().to_string(), "");
}

/// The tangent of the type of each sort, `Tangent X`, is, to Lean and to
/// `simp`, the type of the tangent of the sort, `T(s)`, as the crate `theory`
/// gives it: the real matrices of one degree higher, and `Real0`, `Unit`, of
/// every other sort, an enumeration's with its declaration.
#[test]
fn the_tangent_of_each_type_of_a_sort_is_that_of_the_tangent_sort() {
    let e = Enum::new(["idle", "end"]).unwrap();
    let sorts: Vec<Any> = vec![
        real([2, 3]).into(),
        real([2, 3]).tangent().into(),
        real([2, 3]).tangent().tangent().into(),
        int([1, 4]).into(),
        boolean([3, 1]).into(),
        word(8, [2, 2]).into(),
        e.clone().into(),
        Event::new().into(),
        Real0.into(),
    ];
    let mut source = theory_file();
    writeln!(source, "\n{}", e.declaration()).unwrap();
    for sort in sorts {
        let (x, tx) = (sort.lean().to_string(), sort.tangent().lean().to_string());
        writeln!(
            source,
            "example : Tangent ({x}) = {tx} := by\n  with_reducible rfl\n"
        )
        .unwrap();
    }
    check::lean(&source);
}

#[test]
fn operations_are_their_definitions_applied_to_their_degrees_and_sizes() {
    use theory::{bool as b, real as r, word as w};

    let (r23, d23) = (real([2, 3]), real([2, 3]).tangent());
    let cases: Vec<(Op<Lit>, &str)> = vec![
        (
            r::Add::with_dom([r23; 2]).map(nra).unwrap(),
            "NRA.Add 0 2 3",
        ),
        (
            r::Add::with_dom([d23; 2]).map(nra).unwrap(),
            "NRA.Add 1 2 3",
        ),
        (
            r::Num::with_cod(lit("1.5", [2, 1]), [real([2, 1])])
                .map(nra)
                .unwrap(),
            "NRA.Num 0 2 1 !![1.5; 1.5]",
        ),
        (
            r::Num::with_cod(lit("1", [2, 1]), [real([2, 1]).tangent()])
                .map(nra)
                .unwrap(),
            "NRA.Num 1 2 1 !![1; 1]",
        ),
        (r::Zero::with_cod([d23]).map(nra).unwrap(), "NRA.Zero 1 2 3"),
        (
            r::Mul::with_dom([r23, d23]).map(nra).unwrap(),
            "NRA.Mul 0 1 2 3",
        ),
        (
            r::Div::with_dom([d23, d23]).map(nra).unwrap(),
            "NRA.Div 1 1 2 3",
        ),
        (
            r::Linear::with_dom(lit("1", [4, 2]), [d23])
                .map(nra)
                .unwrap(),
            "NRA.Linear 1 4 2 3 !![1, 1; 1, 1; 1, 1; 1, 1]",
        ),
        (
            r::Affine::with_dom(lit("1", [1, 2]), lit("0", [1, 3]), [r23])
                .map(nra)
                .unwrap(),
            "NRA.Affine 0 1 2 3 !![1, 1] !![0, 0, 0]",
        ),
        (
            r::MatMul::with_dom([d23, real([3, 4])]).map(nra).unwrap(),
            "NRA.MatMul 1 0 2 3 4",
        ),
        (
            r::broadcast::Ite::with_dom([Reals::Bool(boolean([1, 1])), r23.into(), r23.into()])
                .map(nra)
                .unwrap(),
            "NRA.BroadcastIte 0 2 3",
        ),
        (
            b::reduce::Or::with_dom(1, [boolean([2, 3])])
                .map(prop)
                .unwrap(),
            "Prop.ReduceOr 2 3 1",
        ),
        (
            w::Extract::with_dom(5, 2, [word(8, [2, 3])])
                .map(bv)
                .unwrap(),
            "BV.Extract 5 2 8 2 3",
        ),
        (
            w::Concat::with_dom([word(8, [2, 3]), word(4, [2, 3])])
                .map(bv)
                .unwrap(),
            "BV.Concat 8 4 2 3",
        ),
        (
            w::signed::Div::with_dom([word(8, [2, 3]); 2])
                .map(bv)
                .unwrap(),
            "BV.SDiv 8 2 3",
        ),
        (
            w::unsigned::Extend::with_dom(4, [word(8, [1, 1])])
                .map(bv)
                .unwrap(),
            "BV.ZeroExtend 4 8 1 1",
        ),
        (
            Op::Skip(theory::Skip::with_dom([r23.into()]).unwrap()),
            "Op.Skip (Matrix (Fin 2) (Fin 3) ℝ)",
        ),
        (
            Op::Drop(theory::Drop::with_dom([Real0.into()]).unwrap()),
            "Op.Drop Unit",
        ),
        (Op::Zero(theory::zero::Zero), "Op.Zero"),
    ];
    for (op, expected) in cases {
        assert_eq!(lean(&op), expected, "{op}");
    }
}

#[test]
fn enumerations_and_events_are_written_by_name() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    let member: Op<Lit> = theory::r#enum::Op::from(e.get("busy").unwrap()).into();
    assert_eq!(lean(&member), format!("Enum.Member {e} {e}.m_busy"));
    let eq: Op<Lit> =
        theory::r#enum::Op::from(theory::r#enum::Eq::with_dom([e.clone(), e.clone()]).unwrap())
            .into();
    assert_eq!(lean(&eq), format!("Enum.Eq {e}"));
    let event = Event::new();
    let even: Op<Lit> = theory::event::Op::from(theory::event::Even::with_cod([event])).into();
    assert_eq!(lean(&even), "Event.Even");
}

#[test]
fn the_exclusive_or_of_an_event_is_written_by_its_domain() {
    let (event, b11) = (Event::new(), boolean([1, 1]));
    let xor = |dom: [Bools; 2]| -> Op<Lit> {
        theory::event::Op::from(theory::event::Xor::with_dom(dom).unwrap()).into()
    };
    let cases = [
        ([event.into(), Bools::Bool(b11)], "Event.Xor"),
        ([Bools::Bool(b11), event.into()], "Event.BoolXor"),
        ([event.into(), event.into()], "Event.Diff"),
    ];
    for (dom, expected) in cases {
        assert_eq!(lean(&xor(dom)), expected);
    }
}

/// An event's value is toggled by a boolean that holds, and kept by one that
/// does not, and two values differ exactly when one is the other toggled.
#[test]
fn an_event_toggles_as_it_happens() {
    let mut source = theory_file();
    source.push_str(
        r"
example (e : Event) : e.toggle ≠ e := by cases e <;> decide
example (e : Event) : e.toggle.toggle = e := by cases e <;> rfl
example (e : Event) : Event.Xor e !![true] = e.toggle := rfl
example (e : Event) : Event.Xor e !![false] = e := rfl
example (e : Event) : Event.BoolXor !![true] e = e.toggle := rfl
example (e : Event) : Event.BoolXor !![false] e = e := rfl
example (e : Event) : Event.Diff e e.toggle 0 0 = true := by cases e <;> rfl
example (e : Event) : Event.Diff e e 0 0 = false := by cases e <;> rfl
example : Event.Even = Event.even := rfl
",
    );
    check::lean(&source);
}

/// An enumeration whose members are named as the keywords of Lean, and as the
/// declarations that Lean adds to an inductive type and to its derived
/// equality, is a type of Lean all the same, of members all different.
#[test]
fn an_enumeration_of_members_named_as_lean_names_its_own_is_a_type() {
    let names = [
        "rec",
        "recOn",
        "casesOn",
        "noConfusion",
        "noConfusionType",
        "below",
        "brecOn",
        "ctorIdx",
        "toCtorIdx",
        "ofNat",
        "end",
        "def",
    ];
    let e = Enum::new(names).unwrap();
    let member = |name: &str| -> Op<Lit> { theory::r#enum::Op::from(e.get(name).unwrap()).into() };
    let mut source = theory_file();
    writeln!(source, "\n{}", e.declaration()).unwrap();
    writeln!(
        source,
        "example : Enum.Eq {e} ({}) ({}) = !![false] := by decide",
        member("rec").lean(),
        member("casesOn").lean()
    )
    .unwrap();
    writeln!(
        source,
        "example : Enum.Eq {e} ({}) ({}) = !![true] := by decide",
        member("ofNat").lean(),
        member("ofNat").lean()
    )
    .unwrap();
    check::lean(&source);
}

#[test]
fn a_probability_distribution_has_no_counterpart_in_lean() {
    let p = theory::random::Bernoulli::with_dom([real([1, 1])]).unwrap();
    let op: Op<Lit> = Op::Random(p.into());
    let mut out = String::new();
    assert_eq!(write!(out, "{}", op.lean()), Err(fmt::Error));
}

/// An operation's semantics is the definition that its code applies, to the
/// values of the parameters that the definition names.
#[test]
fn an_operation_is_its_definition_applied_to_its_parameters() {
    let add = theory::int::Add::with_dom([int([2, 3]); 2]).unwrap();
    assert_eq!(lean(&add), "NIA.Add 2 3");
    assert_eq!(
        semantics::<theory::int::Add>().to_string(),
        "\n/-- `int::Add`: pointwise addition `x + y`. -/\n\
         def Add (m n : ℕ) (x y : Matrix (Fin m) (Fin n) ℤ) : Matrix (Fin m) (Fin n) ℤ :=\n  \
         x + y\n"
    );
    let ite = theory::int::broadcast::Ite::with_dom([
        Ints::Bool(boolean([1, 1])),
        int([2, 3]).into(),
        int([2, 3]).into(),
    ])
    .unwrap();
    assert_eq!(
        lean(&theory::int::NIA::<Lit>::from(ite)),
        "NIA.BroadcastIte 2 3"
    );
    assert!(
        semantics::<theory::int::NIA<Lit>>()
            .to_string()
            .contains("\ndef BroadcastIte (m n : ℕ) (c : Matrix (Fin 1) (Fin 1) Bool) ")
    );
}

/// The file of the operations is the semantics of the sorts and of the
/// operations, whatever the matrices that the operations hold.
#[test]
fn the_file_is_the_semantics_of_the_sorts_and_of_the_operations() {
    let file = theory_file();
    let semantics = format!("{}{}", semantics::<Any>(), semantics::<Op<Lit>>());
    assert!(file.contains(&format!("\nopen Matrix\n{semantics}\nend\n")));
}

/// The lines of the file are at most 100 characters wide, as a definition
/// wraps its header.
#[test]
fn the_file_is_at_most_100_characters_wide() {
    for line in theory_file().lines() {
        assert!(line.chars().count() <= 100, "{line}");
    }
}

#[test]
fn the_file_defines_each_namespace_once_on_mathlib() {
    let file = theory_file();
    assert!(file.starts_with("import Mathlib."));
    assert!(file.ends_with("\nend\n"));
    for ns in ["NRA", "NIA", "«Prop»", "BV", "Enum", "Event", "Op"] {
        assert_eq!(
            file.matches(&format!("\nnamespace {ns}\n")).count(),
            1,
            "{ns}"
        );
        assert_eq!(file.matches(&format!("\nend {ns}\n")).count(), 1, "{ns}");
    }
}

#[test]
fn each_operation_is_defined_in_the_file() {
    let file = theory_file();
    let (ops, _) = samples();
    for op in ops {
        let code = lean(&op);
        let name = code.split(' ').next().unwrap();
        let (ns, def) = name.split_once('.').unwrap();
        let ns = if ns == "Prop" { "«Prop»" } else { ns };
        let section = file
            .split(&format!("\nnamespace {ns}\n"))
            .nth(1)
            .and_then(|rest| rest.split(&format!("\nend {ns}\n")).next())
            .unwrap_or_else(|| panic!("no namespace {ns}"));
        assert!(section.contains(&format!("\ndef {def} ")), "{name}");
    }
}

/// Each operation has, in Lean, the type of a function from the types of
/// the sorts it reads to that of the sort it writes, against the file of the
/// operations and the declaration of the enumeration it reads.
#[test]
fn each_operation_has_the_lean_type_of_its_boundary() {
    let (ops, status) = samples();
    let mut source = theory_file();
    writeln!(source, "\n{}", status.declaration()).unwrap();
    // the operations of the reals are noncomputable, as Mathlib's reals are
    writeln!(source, "noncomputable section\n").unwrap();
    for op in &ops {
        let ty = function_type(&Boundary::dom(op), &Boundary::cod(op));
        writeln!(source, "example : {ty} :=\n  {}\n", op.lean()).unwrap();
    }
    writeln!(source, "end").unwrap();
    check::lean(&source);
}
