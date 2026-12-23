//! Real arithmetic, [`theory::real`]: the sort of real matrices, of a degree,
//! and the operations of [`NRA`], each a definition in the namespace `NRA`.

use super::bool::boolean;
use super::{NAT, Shaped, TYPE, define, matrix, namespaced, shapeless, tangent};
use crate::Lean;
use base::mono::Boundary;
use std::fmt;
use theory::Reals;
use theory::real::{
    Abs, Add, Affine, Argmax, Div, Eq, Ge, Gt, Ite, LRA, Le, Linear, Lt, MatMul, Max, Min, Mul,
    NRA, Ne, Neg, Num, ReLU, Real, Scale, Sub, Transpose, Zero, broadcast,
};

/// The namespace of the operations, as a term names it.
const NS: &str = "NRA";

/// The Lean type of the `[m, n]` matrices of plain reals, of degree 0,
/// `Matrix (Fin m) (Fin n) ℝ`, of the sizes, or of the names of the sizes in a
/// definition.
fn real(m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, "ℝ")
}

/// The Lean type of the `[m, n]` real matrices of the degree `d` in a
/// definition, `Matrix (Fin m) (Fin n) (Tan.iter d ℝ)`, of the degree and the
/// sizes, or of their names, which unfolds to the type of the sort.
fn graded(d: impl fmt::Display, m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, format!("(Tan.iter {d} ℝ)"))
}

/// `Matrix (Fin m) (Fin n) ℝ` of degree 0, and of a degree `d > 0` the matrix
/// of entries of `ℝ` under `d` tangents, `Tan`: `Matrix (Fin m) (Fin n) (Tan ℝ)`
/// of degree 1, `Matrix (Fin m) (Fin n) (Tan (Tan ℝ))` of degree 2, as the sort
/// is `T(T(Real([m, n])))`. Lean takes it for the `Tan.iter d ℝ` of the
/// operations' definitions, which unfolds to it.
///
/// Its semantics declares what Lean does not have: the structure `Tan` and
/// the type `Tan.iter d ℝ` of the entries of the degree `d`. It gives the
/// real matrices of each degree their tangent, those of one degree higher.
impl Lean for Real {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ([m, n], d) = (self.shape(), usize::from(self.degree()));
        let entry = format!("{}ℝ{}", "(Tan ".repeat(d), ")".repeat(d));
        f.write_str(&matrix(m, n, entry))
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(TAN)?;
        let sizes = format!("(m n : {NAT})");
        let doc = "The tangent of the plain real matrices: their rates of change, of degree 1.";
        tangent(
            f,
            doc,
            &sizes,
            &real("m", "n"),
            &matrix("m", "n", "(Tan ℝ)"),
        )?;
        let doc =
            "The tangent of the rates of change of a degree `d > 0`: those of the degree `d + 1`.";
        let (x, tx) = (
            matrix("m", "n", "(Tan α)"),
            matrix("m", "n", "(Tan (Tan α))"),
        );
        tangent(f, doc, &format!("{sizes} (α : {TYPE})"), &x, &tx)
    }
}

/// The structure `Tan` of the rates of change, `Tan.iter`, of those of each
/// order, the maps between a rate of change and the value of `α` it is, and
/// their lemmas, for `simp`.
const TAN: &str = r"
/-- The sort `T(s)` of the rates of change of the values of `s`, of the type `α`: a rate of
change is a value of `α` too, but of a type of its own, so that it is never taken for the
value that changes, nor for a rate of change of another order. The entries of a real matrix
of the degree `d`, the `d`-th order rates of change of plain reals, are of the type `Tan`
applied `d` times to `ℝ`, `Tan.iter d ℝ`: `ℝ` itself for degree 0, `Tan ℝ` for degree 1,
`Tan (Tan ℝ)` for degree 2. -/
@[ext]
structure Tan (α : Type) where
  /-- The rate of change, as a value of `α`. -/
  val : α

namespace Tan

/-- `Tan` applied `d` times to `α`, the type of the rates of change of the order `d` of the
values of `α`: `iter 0 α` is `α`. It is reducible, so that `iter 2 ℝ` is `Tan (Tan ℝ)` to
`simp` too. -/
@[reducible]
def iter : ℕ → Type → Type
  | 0, α => α
  | d + 1, α => Tan (iter d α)

/-- The value of `α` that a rate of change of the order `d` is. -/
def unwrap : (d : ℕ) → {α : Type} → iter d α → α
  | 0, _, x => x
  | d + 1, _, x => unwrap d x.val

/-- The rate of change of the order `d` that a value of `α` is. -/
def wrap : (d : ℕ) → {α : Type} → α → iter d α
  | 0, _, a => a
  | d + 1, _, a => ⟨wrap d a⟩

@[simp]
theorem unwrap_zero {α : Type} : unwrap 0 (α := α) = id :=
  rfl

@[simp]
theorem wrap_zero {α : Type} : wrap 0 (α := α) = id :=
  rfl

@[simp]
theorem unwrap_wrap (d : ℕ) {α : Type} (a : α) : unwrap d (wrap d a) = a := by
  induction d with
  | zero => rfl
  | succ d ih => exact ih

@[simp]
theorem wrap_unwrap (d : ℕ) {α : Type} (x : iter d α) : wrap d (unwrap d x) = x := by
  induction d with
  | zero => rfl
  | succ d ih => exact congrArg Tan.mk (ih x.val)

end Tan
";

impl Shaped for Real {
    fn shape(&self) -> [usize; 2] {
        self.shape()
    }
}

impl Shaped for Reals {
    fn shape(&self) -> [usize; 2] {
        match self {
            Reals::Real(s) => s.shape(),
            Reals::Bool(s) => s.shape(),
            Reals::Zero(s) => shapeless(s),
        }
    }
}

/// The sorts of real arithmetic that are graded: the real matrices, each of a
/// degree.
trait Graded: Shaped {
    /// The degree of the real matrices of the sort.
    fn degree(&self) -> u8;
}

impl Graded for Real {
    fn degree(&self) -> u8 {
        self.degree()
    }
}

impl Graded for Reals {
    fn degree(&self) -> u8 {
        match self {
            Reals::Real(s) => s.degree(),
            Reals::Bool(s) => ungraded(s),
            Reals::Zero(s) => ungraded(s),
        }
    }
}

/// Panics, naming the sort that an operation of real arithmetic reads or
/// writes where its boundary has a real matrix, of a degree.
fn ungraded(sort: impl fmt::Display) -> ! {
    unreachable!(
        "the operations of real arithmetic read and write no {sort} where they have a degree"
    )
}

/// The degree `d` and the sizes `m n` of the `[m, n]` real matrices of the
/// `i`-th sort that `op` reads, `(d, m, n)`.
///
/// Panics unless `op` reads at least `i + 1` sorts, the `i`-th a real matrix:
/// the boundary of each operation fixes how many sorts it reads, and which.
fn graded_in<O>(op: &O, i: usize) -> (u8, usize, usize)
where
    O: Boundary,
    O::Gen: Graded,
{
    let dom = Boundary::dom(op);
    let sort = &dom.as_slice()[i];
    let [m, n] = sort.shape();
    (sort.degree(), m, n)
}

/// The degree and the sizes `(d, m, n)` of the only sort that `op` writes, a
/// real matrix; panics as [`graded_in`] does.
fn graded_out<O>(op: &O) -> (u8, usize, usize)
where
    O: Boundary,
    O::Gen: Graded,
{
    let cod = Boundary::cod(op);
    let sort = &cod.as_slice()[0];
    let [m, n] = sort.shape();
    (sort.degree(), m, n)
}

/// The degrees `p q` of the two real matrices that `op` reads and the sizes
/// `m n` of the first, `(p, q, m, n)`; panics as [`graded_in`] does.
fn graded_pair<O>(op: &O) -> (u8, u8, usize, usize)
where
    O: Boundary,
    O::Gen: Graded,
{
    let ((p, m, n), (q, _, _)) = (graded_in(op, 0), graded_in(op, 1));
    (p, q, m, n)
}

define! { NS;
    /// `real::Num`: the constant `c`, of the degree `d`: a constant rate of change, as the `1`
    /// of `ẋ = 1`, is of degree 1.
    Num<T> (d m n : NAT) (c : real(m, n)) | : graded(d, m, n),
        |op| { let (d, m, n) = graded_out(op); (d, m, n, op.tensor().lean()) }
        => "c.map (Tan.wrap d)";

    /// `real::Scale`: the pointwise product `c ⊙ x` with the constant `c`, a plain real, so
    /// that the product keeps the degree of `x`.
    Scale<T> (d m n : NAT) (c : real(m, n)) | (x : graded(d, m, n)) : graded(d, m, n),
        |op| { let (d, m, n) = graded_in(op, 0); (d, m, n, op.tensor().lean()) }
        => "(c ⊙ x.map (Tan.unwrap d)).map (Tan.wrap d)";

    /// `real::Add`: pointwise addition `x + y`, of the degree of both.
    Add (d m n : NAT) | (x y : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "(x.map (Tan.unwrap d) + y.map (Tan.unwrap d)).map (Tan.wrap d)";

    /// `real::Sub`: pointwise subtraction `x - y`, of the degree of both.
    Sub (d m n : NAT) | (x y : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "(x.map (Tan.unwrap d) - y.map (Tan.unwrap d)).map (Tan.wrap d)";

    /// `real::Mul`: pointwise multiplication `x ⊙ y`, the Hadamard product, whose degree is
    /// the sum of those of the factors: the product of a rate of change and a plain real is a
    /// rate of change, and that of two rates of change is of degree 2.
    Mul (p q m n : NAT) | (x : graded(p, m, n)) (y : graded(q, m, n))
        : graded(format!("({p} + {q})"), m, n), |op| graded_pair(op)
        => "(x.map (Tan.unwrap p) ⊙ y.map (Tan.unwrap q)).map (Tan.wrap (p + q))";

    /// `real::Div`: pointwise division `x / y`, where `x / 0 = 0`, which SMT-LIB2 leaves
    /// unspecified, whose degree is that of the dividend less that of the divisor, which does
    /// not exceed it.
    Div (p q m n : NAT) | (x : graded(p, m, n)) (y : graded(q, m, n))
        : graded(format!("({p} - {q})"), m, n), |op| graded_pair(op)
        => "Matrix.of fun i j => Tan.wrap (p - q) (Tan.unwrap p (x i j) / Tan.unwrap q (y i j))";

    /// `real::Linear`: the linear map `x ↦ a * x` of the constant `a`, a plain real, which
    /// keeps the degree of `x`.
    Linear<T> (d m n k : NAT) (a : real(m, n)) | (x : graded(d, n, k)) : graded(d, m, k),
        |op| {
            let ((d, _, k), [m, n]) = (graded_in(op, 0), op.a().shape());
            (d, m, n, k, op.a().lean())
        } => "(a * x.map (Tan.unwrap d)).map (Tan.wrap d)";

    /// `real::Affine`: the affine map `x ↦ a * x + b` of the constants `a`, a plain real, and
    /// `b`, of the degree of `x`, which the map keeps.
    Affine<T> (d m n k : NAT) (a : real(m, n)) (b : real(m, k)) | (x : graded(d, n, k))
        : graded(d, m, k),
        |op| {
            let ((d, _, _), [m, n], [_, k]) = (graded_in(op, 0), op.a().shape(), op.b().shape());
            (d, m, n, k, op.a().lean(), op.b().lean())
        } => "(a * x.map (Tan.unwrap d) + b).map (Tan.wrap d)";

    /// `real::ReLU`: the pointwise rectified-linear map `x ↦ max x 0`, which keeps the
    /// degree.
    ReLU (d m n : NAT) | (x : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "x.map fun e => Tan.wrap d (max (Tan.unwrap d e) 0)";

    /// `real::Abs`: the pointwise absolute value `x ↦ |x|`, which keeps the degree.
    Abs (d m n : NAT) | (x : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "x.map fun e => Tan.wrap d |Tan.unwrap d e|";

    /// `real::Neg`: pointwise negation `x ↦ -x`, which keeps the degree.
    Neg (d m n : NAT) | (x : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "(-x.map (Tan.unwrap d)).map (Tan.wrap d)";

    /// `real::Zero`: the zero matrix of the degree `d`: of degree 1, the zero rate of
    /// change.
    Zero (d m n : NAT) | : graded(d, m, n), |op| graded_out(op)
        => "(0 : Matrix (Fin m) (Fin n) ℝ).map (Tan.wrap d)";

    /// `real::Argmax`: the index of the first maximal entry of `x`, counting its entries row
    /// by row, a plain real, whatever the degree of `x`.
    Argmax (d m n : NAT) | (x : graded(d, m, n)) : real(1, 1), |op| graded_in(op, 0)
        => concat!(
            "let k : ℕ := (((List.finRange m).product (List.finRange n)).argmax\n",
            "  fun p => Tan.unwrap d (x p.1 p.2)).elim 0 fun p => p.1.val * n + p.2.val\n",
            "Matrix.of fun _ _ => (k : ℝ)",
        );

    /// `real::Min`: pointwise minimum, of the degree of both.
    Min (d m n : NAT) | (x y : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => Tan.wrap d (min (Tan.unwrap d (x i j)) (Tan.unwrap d (y i j)))";

    /// `real::Max`: pointwise maximum, of the degree of both.
    Max (d m n : NAT) | (x y : graded(d, m, n)) : graded(d, m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => Tan.wrap d (max (Tan.unwrap d (x i j)) (Tan.unwrap d (y i j)))";

    /// `real::Transpose`: the transpose `xᵀ`, which keeps the degree.
    Transpose (d m n : NAT) | (x : graded(d, m, n)) : graded(d, n, m), |op| graded_in(op, 0)
        => "xᵀ";

    /// `real::MatMul`: the matrix product `x * y`, whose degree is the sum of those of the
    /// factors, as for `Mul`.
    MatMul (p q m n k : NAT) | (x : graded(p, m, n)) (y : graded(q, n, k))
        : graded(format!("({p} + {q})"), m, k),
        |op| {
            let ((p, m, n), (q, _, k)) = (graded_in(op, 0), graded_in(op, 1));
            (p, q, m, n, k)
        } => "(x.map (Tan.unwrap p) * y.map (Tan.unwrap q)).map (Tan.wrap (p + q))";

    /// `real::Lt`: pointwise comparison `x < y`, of reals of the same degree.
    Lt (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) < Tan.unwrap d (y i j))";

    /// `real::Ite`: pointwise choice `if c then x else y`, of the degree of both.
    Ite (d m n : NAT) | (c : boolean(m, n)) (x y : graded(d, m, n)) : graded(d, m, n),
        |op| graded_in(op, 1) => "Matrix.of fun i j => if c i j then x i j else y i j";

    /// `real::broadcast::Ite`: choice of the whole matrices, by the only entry of `c`, of the
    /// degree of both.
    broadcast::Ite as BroadcastIte (d m n : NAT) | (c : boolean(1, 1)) (x y : graded(d, m, n))
        : graded(d, m, n), |op| graded_in(op, 1) => "if c 0 0 then x else y";

    /// `real::Le`: pointwise comparison `x ≤ y`, of reals of the same degree.
    Le (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) ≤ Tan.unwrap d (y i j))";

    /// `real::Gt`: pointwise comparison `x > y`, of reals of the same degree.
    Gt (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) > Tan.unwrap d (y i j))";

    /// `real::Ge`: pointwise comparison `x ≥ y`, of reals of the same degree.
    Ge (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) ≥ Tan.unwrap d (y i j))";

    /// `real::Eq`: pointwise comparison `x = y`, of reals of the same degree.
    Eq (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) = Tan.unwrap d (y i j))";

    /// `real::Ne`: pointwise comparison `x ≠ y`, of reals of the same degree.
    Ne (d m n : NAT) | (x y : graded(d, m, n)) : boolean(m, n), |op| graded_in(op, 0)
        => "Matrix.of fun i j => decide (Tan.unwrap d (x i j) ≠ Tan.unwrap d (y i j))";
}

namespaced! { "NRA";
    NRA<T>: Num(Num<T>), Scale(Scale<T>), Add(Add), Sub(Sub), Mul(Mul), Div(Div),
        Linear(Linear<T>), Affine(Affine<T>), ReLU(ReLU), Abs(Abs), Neg(Neg), Zero(Zero),
        Argmax(Argmax), Min(Min), Max(Max), Transpose(Transpose), MatMul(MatMul), Lt(Lt),
        Ite(Ite), BroadcastIte(broadcast::Ite), Le(Le), Gt(Gt), Ge(Ge), Eq(Eq), Ne(Ne);
    LRA<T>: Num(Num<T>), Scale(Scale<T>), Add(Add), Sub(Sub), Linear(Linear<T>),
        Affine(Affine<T>), ReLU(ReLU), Abs(Abs), Neg(Neg), Zero(Zero), Argmax(Argmax), Min(Min),
        Max(Max), Transpose(Transpose), Lt(Lt), Ite(Ite), BroadcastIte(broadcast::Ite), Le(Le),
        Gt(Gt), Ge(Ge), Eq(Eq), Ne(Ne);
}
