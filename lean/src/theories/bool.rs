//! Boolean algebra, [`theory::bool`]: the sort of boolean matrices, and the
//! operations of [`Prop`], each a definition in the namespace `Prop`.
//!
//! `Prop` is a keyword of Lean, so the namespace is declared as `«Prop»`; its
//! names need no `«»`, as a dotted name is no keyword: `Prop.And`.

use super::{NAT, Shaped, define, matrix, namespaced, sizes, sizes_out, tangent};
use crate::Lean;
use std::fmt;
use theory::bool::{And, Bool, Eq, Ite, Ne, Not, Or, Prop, Truth, Xor, broadcast, reduce};

/// The namespace of the operations, as a term names it.
const NS: &str = "Prop";

/// The Lean type of the `[m, n]` boolean matrices, `Matrix (Fin m) (Fin n)
/// Bool`, of the sizes, or of the names of the sizes in a definition.
pub(super) fn boolean(m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, "Bool")
}

/// `Matrix (Fin m) (Fin n) Bool`, which Lean has, with Mathlib. Its semantics
/// gives it its tangent, `Unit`.
impl Lean for Bool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [m, n] = self.shape();
        f.write_str(&boolean(m, n))
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let doc =
            "The tangent of the boolean matrices, which do not change continuously, is `Real0`.";
        tangent(
            f,
            doc,
            &format!("(m n : {NAT})"),
            &boolean("m", "n"),
            "Unit",
        )
    }
}

impl Shaped for Bool {
    fn shape(&self) -> [usize; 2] {
        self.shape()
    }
}

/// The Lean type of the matrices that a reduction of `[m, n]` matrices along
/// `axis` writes: `[1, n]` ones along `0`, and `[m, 1]` ones along `1`.
fn reduced(m: impl fmt::Display, n: impl fmt::Display, axis: impl fmt::Display) -> String {
    let rows = format!("(if {axis} = 0 then 1 else {m})");
    boolean(rows, format!("(if {axis} = 0 then {n} else 1)"))
}

define! { NS;
    /// `bool::Truth`: the constant `c`.
    Truth<T> (m n : NAT) (c : boolean(m, n)) | : boolean(m, n),
        |op| { let (m, n) = sizes_out(op); (m, n, op.tensor().lean()) } => "c";

    /// `bool::And`: pointwise conjunction `x && y`.
    And (m n : NAT) | (x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => x i j && y i j";

    /// `bool::Or`: pointwise disjunction `x || y`.
    Or (m n : NAT) | (x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => x i j || y i j";

    /// `bool::Xor`: pointwise exclusive disjunction `xor x y`.
    Xor (m n : NAT) | (x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => xor (x i j) (y i j)";

    /// `bool::Not`: pointwise negation `!x`.
    Not (m n : NAT) | (x : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => !x i j";

    /// `bool::Eq`: pointwise equality `x = y`.
    Eq (m n : NAT) | (x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j = y i j)";

    /// `bool::Ne`: pointwise disequality `x ≠ y`.
    Ne (m n : NAT) | (x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 0)
        => "Matrix.of fun i j => decide (x i j ≠ y i j)";

    /// `bool::Ite`: pointwise choice `if c then x else y`.
    Ite (m n : NAT) | (c x y : boolean(m, n)) : boolean(m, n), |op| sizes(op, 1)
        => "Matrix.of fun i j => if c i j then x i j else y i j";

    /// `bool::broadcast::Ite`: choice of the whole matrices, by the only entry of `c`.
    broadcast::Ite as BroadcastIte (m n : NAT) | (c : boolean(1, 1)) (x y : boolean(m, n))
        : boolean(m, n), |op| sizes(op, 1) => "if c 0 0 then x else y";

    /// `bool::reduce::And`: whether all the entries of `x` hold along `axis`: in each column
    /// along `0`, writing a `[1, n]` matrix, and in each row along `1`, writing an `[m, 1]` one.
    reduce::And as ReduceAnd (m n : NAT) (axis : "Fin 2") | (x : boolean(m, n))
        : reduced(m, n, axis), |op| { let (m, n) = sizes(op, 0); (m, n, op.axis()) } => concat!(
            "match axis with\n",
            "| 0 => Matrix.of fun _ j => decide (∀ i, x i j = true)\n",
            "| 1 => Matrix.of fun i _ => decide (∀ j, x i j = true)",
        );

    /// `bool::reduce::Or`: whether any entry of `x` holds along `axis`: in each column along
    /// `0`, writing a `[1, n]` matrix, and in each row along `1`, writing an `[m, 1]` one.
    reduce::Or as ReduceOr (m n : NAT) (axis : "Fin 2") | (x : boolean(m, n))
        : reduced(m, n, axis), |op| { let (m, n) = sizes(op, 0); (m, n, op.axis()) } => concat!(
            "match axis with\n",
            "| 0 => Matrix.of fun _ j => decide (∃ i, x i j = true)\n",
            "| 1 => Matrix.of fun i _ => decide (∃ j, x i j = true)",
        );
}

namespaced! { "«Prop»";
    Prop<T>: Truth(Truth<T>), And(And), Or(Or), Xor(Xor), Not(Not), Eq(Eq), Ne(Ne), Ite(Ite),
        BroadcastIte(broadcast::Ite), ReduceAnd(reduce::And), ReduceOr(reduce::Or);
}
