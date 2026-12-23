//! Fixed-size bit-vectors, [`theory::word`]: the sort of matrices of words,
//! and the operations of [`BV`], each a definition in the namespace `BV`, the
//! SMT-LIB2 operation of QF_BV lifted pointwise, with its semantics, division
//! by zero included.

use super::bool::boolean;
use super::{NAT, Shaped, define, matrix, namespaced, shapeless, tangent};
use crate::Lean;
use base::mono::Boundary;
use std::fmt;
use theory::Words;
use theory::word::{
    Add, And, BV, Concat, Eq, Extract, Ite, Mul, Nand, Ne, Neg, Nor, Not, Num, Or, Repeat,
    RotateLeft, RotateRight, Shl, Sub, Word, Xnor, Xor, broadcast, signed, unsigned,
};

/// The namespace of the operations, as a term names it.
const NS: &str = "BV";

/// The Lean type of the `[m, n]` matrices of `w`-bit words, `Matrix (Fin m)
/// (Fin n) (BitVec w)`, of the width and the sizes, or of their names in a
/// definition.
fn word(w: impl fmt::Display, m: impl fmt::Display, n: impl fmt::Display) -> String {
    matrix(m, n, format!("(BitVec {w})"))
}

/// `Matrix (Fin m) (Fin n) (BitVec w)`, which Lean has, with Mathlib. Its
/// semantics gives it its tangent, `Unit`.
impl Lean for Word {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [m, n] = self.shape();
        f.write_str(&word(self.width(), m, n))
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let doc =
            "The tangent of the matrices of words, which do not change continuously, is `Real0`.";
        tangent(
            f,
            doc,
            &format!("(w m n : {NAT})"),
            &word("w", "m", "n"),
            "Unit",
        )
    }
}

impl Shaped for Words {
    fn shape(&self) -> [usize; 2] {
        match self {
            Words::Word(s) => s.shape(),
            Words::Bool(s) => s.shape(),
            Words::Zero(s) => shapeless(s),
        }
    }
}

/// The width and the sizes `(w, m, n)` of the words of the `i`-th sort that
/// `op` reads, or writes if `cod`.
///
/// Panics unless that sort is a [`Word`]: the boundary of each operation
/// fixes which sorts it reads and writes.
fn bits<O: Boundary<Gen = Words>>(op: &O, i: usize, cod: bool) -> (usize, usize, usize) {
    let sorts = if cod {
        Boundary::cod(op)
    } else {
        Boundary::dom(op)
    };
    match sorts.as_slice()[i] {
        Words::Word(s) => {
            let [m, n] = s.shape();
            (s.width(), m, n)
        }
        ref s => unreachable!("an operation of bit-vectors has a word, not {s}, at {i}"),
    }
}

define! { NS;
    /// `word::Num`: the constant `c`, SMT-LIB2's literal `#b…` or `(_ bvN w)`.
    Num<T> (w m n : NAT) (c : word(w, m, n)) | : word(w, m, n),
        |op| { let (w, m, n) = bits(op, 0, true); (w, m, n, op.tensor().lean()) } => "c";

    /// `word::Concat`: pointwise concatenation `x ++ y`, of the high bits `x`, SMT-LIB2's
    /// `concat`.
    Concat (u v m n : NAT) | (x : word(u, m, n)) (y : word(v, m, n))
        : word(format!("({u} + {v})"), m, n),
        |op| {
            let ((u, m, n), (v, _, _)) = (bits(op, 0, false), bits(op, 1, false));
            (u, v, m, n)
        }
        => "Matrix.of fun i j => x i j ++ y i j";

    /// `word::Extract`: pointwise extraction of the bits `hi` down to `lo`, SMT-LIB2's
    /// `(_ extract hi lo)`.
    Extract (hi lo w m n : NAT) | (x : word(w, m, n)) : word(format!("({hi} - {lo} + 1)"), m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), op.j(), w, m, n) }
        => "Matrix.of fun i j => (x i j).extractLsb hi lo";

    /// `word::Repeat`: pointwise concatenation of `k` copies, SMT-LIB2's `(_ repeat k)`.
    Repeat (k w m n : NAT) | (x : word(w, m, n)) : word(format!("({w} * {k})"), m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), w, m, n) }
        => "Matrix.of fun i j => (x i j).replicate k";

    /// `word::Not`: pointwise bitwise negation, SMT-LIB2's `bvnot`.
    Not (w m n : NAT) | (x : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => ~~~x i j";

    /// `word::And`: pointwise bitwise conjunction, SMT-LIB2's `bvand`.
    And (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => x i j &&& y i j";

    /// `word::Or`: pointwise bitwise disjunction, SMT-LIB2's `bvor`.
    Or (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => x i j ||| y i j";

    /// `word::Xor`: pointwise bitwise exclusive disjunction, SMT-LIB2's `bvxor`.
    Xor (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => x i j ^^^ y i j";

    /// `word::Nand`: pointwise bitwise negated conjunction, SMT-LIB2's `bvnand`.
    Nand (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => ~~~(x i j &&& y i j)";

    /// `word::Nor`: pointwise bitwise negated disjunction, SMT-LIB2's `bvnor`.
    Nor (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => ~~~(x i j ||| y i j)";

    /// `word::Xnor`: pointwise bitwise negated exclusive disjunction, SMT-LIB2's `bvxnor`.
    Xnor (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => ~~~(x i j ^^^ y i j)";

    /// `word::Neg`: pointwise two's complement negation, SMT-LIB2's `bvneg`.
    Neg (w m n : NAT) | (x : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false) => "-x";

    /// `word::Ite`: pointwise choice `if c then x else y`, SMT-LIB2's `ite`.
    Ite (w m n : NAT) | (c : boolean(m, n)) (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 1, false) => "Matrix.of fun i j => if c i j then x i j else y i j";

    /// `word::broadcast::Ite`: choice of the whole matrices, by the only entry of `c`.
    broadcast::Ite as BroadcastIte (w m n : NAT) | (c : boolean(1, 1)) (x y : word(w, m, n))
        : word(w, m, n), |op| bits(op, 1, false) => "if c 0 0 then x else y";

    /// `word::Add`: pointwise addition modulo `2 ^ w`, SMT-LIB2's `bvadd`.
    Add (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "x + y";

    /// `word::Sub`: pointwise subtraction modulo `2 ^ w`, SMT-LIB2's `bvsub`.
    Sub (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "x - y";

    /// `word::Mul`: pointwise multiplication modulo `2 ^ w`, SMT-LIB2's `bvmul`.
    Mul (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "x ⊙ y";

    /// `word::Shl`: pointwise left shift of `x` by `y`, read as unsigned, SMT-LIB2's
    /// `bvshl`.
    Shl (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => x i j <<< (y i j).toNat";

    /// `word::RotateLeft`: pointwise rotation left by `k` bits, SMT-LIB2's
    /// `(_ rotate_left k)`.
    RotateLeft (k w m n : NAT) | (x : word(w, m, n)) : word(w, m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), w, m, n) }
        => "Matrix.of fun i j => (x i j).rotateLeft k";

    /// `word::RotateRight`: pointwise rotation right by `k` bits, SMT-LIB2's
    /// `(_ rotate_right k)`.
    RotateRight (k w m n : NAT) | (x : word(w, m, n)) : word(w, m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), w, m, n) }
        => "Matrix.of fun i j => (x i j).rotateRight k";

    /// `word::Eq`: pointwise equality `x = y`, SMT-LIB2's `=`.
    Eq (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => decide (x i j = y i j)";

    /// `word::Ne`: pointwise disequality `x ≠ y`, SMT-LIB2's `distinct`.
    Ne (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n), |op| bits(op, 0, false)
        => "Matrix.of fun i j => decide (x i j ≠ y i j)";

    /// `word::signed::Div`: pointwise signed division rounding towards zero, SMT-LIB2's
    /// `bvsdiv`.
    signed::Div as SDiv (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).smtSDiv (y i j)";

    /// `word::signed::Abs`: pointwise absolute value in two's complement, `-x` if `x` is
    /// negative and `x` otherwise.
    signed::Abs as Abs (w m n : NAT) | (x : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).abs";

    /// `word::signed::Rem`: pointwise remainder of the signed division rounding towards
    /// zero, SMT-LIB2's `bvsrem`.
    signed::Rem as SRem (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).srem (y i j)";

    /// `word::signed::Mod`: pointwise remainder of the signed division rounding towards
    /// negative infinity, SMT-LIB2's `bvsmod`.
    signed::Mod as SMod (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).smod (y i j)";

    /// `word::signed::Shr`: pointwise arithmetic right shift of `x` by `y`, read as unsigned,
    /// SMT-LIB2's `bvashr`.
    signed::Shr as AShr (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).sshiftRight (y i j).toNat";

    /// `word::signed::Extend`: pointwise sign extension by `k` bits, SMT-LIB2's
    /// `(_ sign_extend k)`.
    signed::Extend as SignExtend (k w m n : NAT) | (x : word(w, m, n))
        : word(format!("({w} + {k})"), m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), w, m, n) }
        => "Matrix.of fun i j => (x i j).signExtend (w + k)";

    /// `word::signed::Lt`: pointwise signed comparison `x < y`, SMT-LIB2's `bvslt`.
    signed::Lt as SLt (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).slt (y i j)";

    /// `word::signed::Le`: pointwise signed comparison `x ≤ y`, SMT-LIB2's `bvsle`.
    signed::Le as SLe (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).sle (y i j)";

    /// `word::signed::Gt`: pointwise signed comparison `x > y`, SMT-LIB2's `bvsgt`.
    signed::Gt as SGt (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (y i j).slt (x i j)";

    /// `word::signed::Ge`: pointwise signed comparison `x ≥ y`, SMT-LIB2's `bvsge`.
    signed::Ge as SGe (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (y i j).sle (x i j)";

    /// `word::unsigned::Div`: pointwise unsigned division, where `x / 0` has all its bits
    /// set, SMT-LIB2's `bvudiv`.
    unsigned::Div as UDiv (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).smtUDiv (y i j)";

    /// `word::unsigned::Rem`: pointwise unsigned remainder, where `x % 0 = x`, SMT-LIB2's
    /// `bvurem`.
    unsigned::Rem as URem (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).umod (y i j)";

    /// `word::unsigned::Shr`: pointwise logical right shift of `x` by `y`, read as unsigned,
    /// SMT-LIB2's `bvlshr`.
    unsigned::Shr as LShr (w m n : NAT) | (x y : word(w, m, n)) : word(w, m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => x i j >>> (y i j).toNat";

    /// `word::unsigned::Extend`: pointwise zero extension by `k` bits, SMT-LIB2's
    /// `(_ zero_extend k)`.
    unsigned::Extend as ZeroExtend (k w m n : NAT) | (x : word(w, m, n))
        : word(format!("({w} + {k})"), m, n),
        |op| { let (w, m, n) = bits(op, 0, false); (op.i(), w, m, n) }
        => "Matrix.of fun i j => (x i j).setWidth (w + k)";

    /// `word::unsigned::Lt`: pointwise unsigned comparison `x < y`, SMT-LIB2's `bvult`.
    unsigned::Lt as ULt (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).ult (y i j)";

    /// `word::unsigned::Le`: pointwise unsigned comparison `x ≤ y`, SMT-LIB2's `bvule`.
    unsigned::Le as ULe (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (x i j).ule (y i j)";

    /// `word::unsigned::Gt`: pointwise unsigned comparison `x > y`, SMT-LIB2's `bvugt`.
    unsigned::Gt as UGt (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (y i j).ult (x i j)";

    /// `word::unsigned::Ge`: pointwise unsigned comparison `x ≥ y`, SMT-LIB2's `bvuge`.
    unsigned::Ge as UGe (w m n : NAT) | (x y : word(w, m, n)) : boolean(m, n),
        |op| bits(op, 0, false) => "Matrix.of fun i j => (y i j).ule (x i j)";
}

namespaced! { "BV";
    BV<T>: Num(Num<T>), Concat(Concat), Extract(Extract), Repeat(Repeat), Not(Not), And(And),
        Or(Or), Xor(Xor), Nand(Nand), Nor(Nor), Xnor(Xnor), Neg(Neg), Ite(Ite),
        BroadcastIte(broadcast::Ite), Add(Add), Sub(Sub), Mul(Mul), Shl(Shl),
        RotateLeft(RotateLeft), RotateRight(RotateRight), Eq(Eq), Ne(Ne), SDiv(signed::Div),
        Abs(signed::Abs), SRem(signed::Rem), SMod(signed::Mod), AShr(signed::Shr),
        SignExtend(signed::Extend), SLt(signed::Lt), SLe(signed::Le), SGt(signed::Gt),
        SGe(signed::Ge), UDiv(unsigned::Div), URem(unsigned::Rem), LShr(unsigned::Shr),
        ZeroExtend(unsigned::Extend), ULt(unsigned::Lt), ULe(unsigned::Le), UGt(unsigned::Gt),
        UGe(unsigned::Ge);
}
