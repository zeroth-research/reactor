//! Real arithmetic, [`theory::real`]: the sort of real matrices, and the
//! operations of [`NRA`], each a definition in the namespace `NRA`.

use super::bool::boolean;
use super::{NAT, Shaped, define, matrix, namespaced, shape_in, shapeless, sizes, sizes_out};
use crate::Lean;
use std::fmt;
use theory::Reals;
use theory::real::{
    Abs, Add, Affine, Argmax, Div, Eq, Ge, Gt, Ite, LRA, Le, Linear, Lt, MatMul, Max, Min, Mul,
    NRA, Ne, Neg, Num, ReLU, Real, Scale, Sub, Transpose, Zero, broadcast,
};

/// The namespace of the operations, as a term names it.
const NS: &str = "NRA";

/// The Lean type of the `[m, n]` real matrices, `Matrix (Fin m) (Fin n) ℝ`,
/// of the sizes, or of the names of the sizes in a definition.
fn real(m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, "ℝ")
}

/// `Matrix (Fin m) (Fin n) ℝ`, whatever the degree, which Lean has, with
/// Mathlib.
impl Lean for Real {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [m, n] = self.shape();
        f.write_str(&real(m, n))
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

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

define! { NS;
    /// `real::Num`: the constant `c`.
    Num<T> (m n : NAT) (c : real(m, n)) | : real(m, n),
        |op| { let (m, n) = sizes_out(op); (m, n, op.tensor().lean()) } => "c";

    /// `real::Scale`: the pointwise product `c ⊙ x` with the constant `c`.
    Scale<T> (m n : NAT) (c : real(m, n)) | (x : real(m, n)) : real(m, n),
        |op| { let (m, n) = sizes(op, 0); (m, n, op.tensor().lean()) } => "c ⊙ x";

    /// `real::Add`: pointwise addition `x + y`.
    Add (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0) => "x + y";

    /// `real::Sub`: pointwise subtraction `x - y`.
    Sub (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0) => "x - y";

    /// `real::Mul`: pointwise multiplication `x ⊙ y`, the Hadamard product.
    Mul (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0) => "x ⊙ y";

    /// `real::Div`: pointwise division `x / y`, where `x / 0 = 0`, which SMT-LIB2 leaves
    /// unspecified.
    Div (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => x i j / y i j";

    /// `real::Linear`: the linear map `x ↦ a * x` of the constant `a`.
    Linear<T> (m n k : NAT) (a : real(m, n)) | (x : real(n, k)) : real(m, k),
        |op| {
            let ([m, n], [_, k]) = (op.a().shape(), shape_in(op, 0));
            (m, n, k, op.a().lean())
        } => "a * x";

    /// `real::Affine`: the affine map `x ↦ a * x + b` of the constants `a` and `b`.
    Affine<T> (m n k : NAT) (a : real(m, n)) (b : real(m, k)) | (x : real(n, k)) : real(m, k),
        |op| {
            let ([m, n], [_, k]) = (op.a().shape(), op.b().shape());
            (m, n, k, op.a().lean(), op.b().lean())
        } => "a * x + b";

    /// `real::ReLU`: the pointwise rectified-linear map `x ↦ max x 0`.
    ReLU (m n : NAT) | (x : real(m, n)) : real(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => max (x i j) 0";

    /// `real::Abs`: the pointwise absolute value `x ↦ |x|`.
    Abs (m n : NAT) | (x : real(m, n)) : real(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => |x i j|";

    /// `real::Neg`: pointwise negation `x ↦ -x`.
    Neg (m n : NAT) | (x : real(m, n)) : real(m, n), |op| sizes(op, 0) => "-x";

    /// `real::Zero`: the zero matrix.
    Zero (m n : NAT) | : real(m, n), |op| sizes_out(op) => "0";

    /// `real::Argmax`: the index of the first maximal entry of `x`, counting its entries row
    /// by row.
    Argmax (m n : NAT) | (x : real(m, n)) : real(1, 1), |op| sizes(op, 0) => concat!(
        "let k : ℕ := (((List.finRange m).product (List.finRange n)).argmax\n",
        "  fun p => x p.1 p.2).elim 0 fun p => p.1.val * n + p.2.val\n",
        "Matrix.of fun _ _ => (k : ℝ)",
    );

    /// `real::Min`: pointwise minimum.
    Min (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => min (x i j) (y i j)";

    /// `real::Max`: pointwise maximum.
    Max (m n : NAT) | (x y : real(m, n)) : real(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => max (x i j) (y i j)";

    /// `real::Transpose`: the transpose `xᵀ`.
    Transpose (m n : NAT) | (x : real(m, n)) : real(n, m), |op| sizes(op, 0) => "xᵀ";

    /// `real::MatMul`: the matrix product `x * y`.
    MatMul (m n k : NAT) | (x : real(m, n)) (y : real(n, k)) : real(m, k),
        |op| {
            let ([m, n], [_, k]) = (shape_in(op, 0), shape_in(op, 1));
            (m, n, k)
        } => "x * y";

    /// `real::Lt`: pointwise comparison `x < y`.
    Lt (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j < y i j)";

    /// `real::Ite`: pointwise choice `if c then x else y`.
    Ite (m n : NAT) | (c : boolean(m, n)) (x y : real(m, n)) : real(m, n), |op| sizes(op, 1)
        => "Matrix.of fun i j => if c i j then x i j else y i j";

    /// `real::broadcast::Ite`: choice of the whole matrices, by the only entry of `c`.
    broadcast::Ite as BroadcastIte (m n : NAT) | (c : boolean(1, 1)) (x y : real(m, n))
        : real(m, n), |op| sizes(op, 1) => "if c 0 0 then x else y";

    /// `real::Le`: pointwise comparison `x ≤ y`.
    Le (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≤ y i j)";

    /// `real::Gt`: pointwise comparison `x > y`.
    Gt (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j > y i j)";

    /// `real::Ge`: pointwise comparison `x ≥ y`.
    Ge (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≥ y i j)";

    /// `real::Eq`: pointwise comparison `x = y`.
    Eq (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j = y i j)";

    /// `real::Ne`: pointwise comparison `x ≠ y`.
    Ne (m n : NAT) | (x y : real(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≠ y i j)";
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
