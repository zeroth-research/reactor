//! Integer arithmetic, [`theory::int`]: the sort of integer matrices, and the
//! operations of [`NIA`], each a definition in the namespace `NIA`.

use super::bool::boolean;
use super::{
    NAT, Shaped, define, matrix, namespaced, shape_in, shapeless, sizes, sizes_out, tangent,
};
use crate::Lean;
use std::fmt;
use theory::Ints;
use theory::int::{
    Abs, Add, Affine, Argmax, Div, Eq, Ge, Gt, Int, Ite, LIA, Le, Linear, Lt, MatMul, Max, Min,
    Mod, Mul, NIA, Ne, Neg, Num, ReLU, Scale, Sub, Transpose, broadcast,
};

/// The namespace of the operations, as a term names it.
const NS: &str = "NIA";

/// The Lean type of the `[m, n]` integer matrices, `Matrix (Fin m) (Fin n)
/// ℤ`, of the sizes, or of the names of the sizes in a definition.
pub(super) fn int(m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, "ℤ")
}

/// `Matrix (Fin m) (Fin n) ℤ`, which Lean has, with Mathlib. Its semantics
/// gives it its tangent, `Unit`.
impl Lean for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [m, n] = self.shape();
        f.write_str(&int(m, n))
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let doc =
            "The tangent of the integer matrices, which do not change continuously, is `Real0`.";
        tangent(f, doc, &format!("(m n : {NAT})"), &int("m", "n"), "Unit")
    }
}

impl Shaped for Int {
    fn shape(&self) -> [usize; 2] {
        self.shape()
    }
}

impl Shaped for Ints {
    fn shape(&self) -> [usize; 2] {
        match self {
            Ints::Int(s) => s.shape(),
            Ints::Bool(s) => s.shape(),
            Ints::Zero(s) => shapeless(s),
        }
    }
}

define! { NS;
    /// `int::Num`: the constant `c`.
    Num<T> (m n : NAT) (c : int(m, n)) | : int(m, n),
        |op| { let (m, n) = sizes_out(op); (m, n, op.tensor().lean()) } => "c";

    /// `int::Scale`: the pointwise product `c ⊙ x` with the constant `c`.
    Scale<T> (m n : NAT) (c : int(m, n)) | (x : int(m, n)) : int(m, n),
        |op| { let (m, n) = sizes(op, 0); (m, n, op.tensor().lean()) } => "c ⊙ x";

    /// `int::Add`: pointwise addition `x + y`.
    Add (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0) => "x + y";

    /// `int::Sub`: pointwise subtraction `x - y`.
    Sub (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0) => "x - y";

    /// `int::Mul`: pointwise multiplication `x ⊙ y`, the Hadamard product.
    Mul (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0) => "x ⊙ y";

    /// `int::Div`: pointwise Euclidean division `x / y`, SMT-LIB2's `div`, where `x / 0 = 0`,
    /// which SMT-LIB2 leaves unspecified.
    Div (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => x i j / y i j";

    /// `int::Mod`: pointwise Euclidean remainder `x % y`, SMT-LIB2's `mod`, never negative,
    /// where `x % 0 = x`, which SMT-LIB2 leaves unspecified.
    Mod (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => x i j % y i j";

    /// `int::Linear`: the linear map `x ↦ a * x` of the constant `a`.
    Linear<T> (m n k : NAT) (a : int(m, n)) | (x : int(n, k)) : int(m, k),
        |op| {
            let ([m, n], [_, k]) = (op.a().shape(), shape_in(op, 0));
            (m, n, k, op.a().lean())
        } => "a * x";

    /// `int::Affine`: the affine map `x ↦ a * x + b` of the constants `a` and `b`.
    Affine<T> (m n k : NAT) (a : int(m, n)) (b : int(m, k)) | (x : int(n, k)) : int(m, k),
        |op| {
            let ([m, n], [_, k]) = (op.a().shape(), op.b().shape());
            (m, n, k, op.a().lean(), op.b().lean())
        } => "a * x + b";

    /// `int::ReLU`: the pointwise rectified-linear map `x ↦ max x 0`.
    ReLU (m n : NAT) | (x : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => max (x i j) 0";

    /// `int::Abs`: the pointwise absolute value `x ↦ |x|`.
    Abs (m n : NAT) | (x : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => |x i j|";

    /// `int::Neg`: pointwise negation `x ↦ -x`.
    Neg (m n : NAT) | (x : int(m, n)) : int(m, n), |op| sizes(op, 0) => "-x";

    /// `int::Argmax`: the index of the first maximal entry of `x`, counting its entries row
    /// by row.
    Argmax (m n : NAT) | (x : int(m, n)) : int(1, 1), |op| sizes(op, 0) => concat!(
        "let k : ℕ := (((List.finRange m).product (List.finRange n)).argmax\n",
        "  fun p => x p.1 p.2).elim 0 fun p => p.1.val * n + p.2.val\n",
        "Matrix.of fun _ _ => (k : ℤ)",
    );

    /// `int::Min`: pointwise minimum.
    Min (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => min (x i j) (y i j)";

    /// `int::Max`: pointwise maximum.
    Max (m n : NAT) | (x y : int(m, n)) : int(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => max (x i j) (y i j)";

    /// `int::Transpose`: the transpose `xᵀ`.
    Transpose (m n : NAT) | (x : int(m, n)) : int(n, m), |op| sizes(op, 0) => "xᵀ";

    /// `int::MatMul`: the matrix product `x * y`.
    MatMul (m n k : NAT) | (x : int(m, n)) (y : int(n, k)) : int(m, k),
        |op| {
            let ([m, n], [_, k]) = (shape_in(op, 0), shape_in(op, 1));
            (m, n, k)
        } => "x * y";

    /// `int::Lt`: pointwise comparison `x < y`.
    Lt (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j < y i j)";

    /// `int::Ite`: pointwise choice `if c then x else y`.
    Ite (m n : NAT) | (c : boolean(m, n)) (x y : int(m, n)) : int(m, n), |op| sizes(op, 1)
        => "Matrix.of fun i j => if c i j then x i j else y i j";

    /// `int::broadcast::Ite`: choice of the whole matrices, by the only entry of `c`.
    broadcast::Ite as BroadcastIte (m n : NAT) | (c : boolean(1, 1)) (x y : int(m, n))
        : int(m, n), |op| sizes(op, 1) => "if c 0 0 then x else y";

    /// `int::Le`: pointwise comparison `x ≤ y`.
    Le (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≤ y i j)";

    /// `int::Gt`: pointwise comparison `x > y`.
    Gt (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j > y i j)";

    /// `int::Ge`: pointwise comparison `x ≥ y`.
    Ge (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≥ y i j)";

    /// `int::Eq`: pointwise comparison `x = y`.
    Eq (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j = y i j)";

    /// `int::Ne`: pointwise comparison `x ≠ y`.
    Ne (m n : NAT) | (x y : int(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≠ y i j)";
}

namespaced! { "NIA";
    NIA<T>: Num(Num<T>), Scale(Scale<T>), Add(Add), Sub(Sub), Mul(Mul), Div(Div), Mod(Mod),
        Linear(Linear<T>), Affine(Affine<T>), ReLU(ReLU), Abs(Abs), Neg(Neg), Argmax(Argmax),
        Min(Min), Max(Max), Transpose(Transpose), MatMul(MatMul), Lt(Lt), Ite(Ite),
        BroadcastIte(broadcast::Ite), Le(Le), Gt(Gt), Ge(Ge), Eq(Eq), Ne(Ne);
    LIA<T>: Num(Num<T>), Scale(Scale<T>), Add(Add), Sub(Sub), Linear(Linear<T>),
        Affine(Affine<T>), ReLU(ReLU), Abs(Abs), Neg(Neg), Argmax(Argmax), Min(Min), Max(Max),
        Transpose(Transpose), Lt(Lt), Ite(Ite), BroadcastIte(broadcast::Ite), Le(Le), Gt(Gt),
        Ge(Ge), Eq(Eq), Ne(Ne);
}
