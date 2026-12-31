//! Expressions: their values, signed or unsigned words, elaborated from the syntax tree,
//! and the circuits that cast, extend, and reduce words.

use crate::rejected;
use crate::scope::{Attr, Entry, Global, Local};
use crate::{BV, Var, Words};
use base::mono::{Boundary, Mono};
use std::cmp::max;
use sv_parser::{
    ClassQualifierOrPackageScope, ConditionalExpression, DecimalNumber, Expression,
    ExpressionBinary, ExpressionOrCondPattern, ExpressionUnary, IntegralNumber,
    MintypmaxExpression, Number, Primary, PrimaryConcatenation, PrimaryHierarchical,
    PrimaryLiteral, SyntaxTree,
};
use theory::bool;
use theory::word::{self, Add, And, Mul, Or, Shl, Sub, Word, Xnor, Xor, signed, unsigned};

/// A string diagram of a design, in this module: a circuit, or the value of an expression,
/// over the sorts and the operations of the design; the strings of `std` are written in
/// full, as `std::string::String`.
type String = dataflow::tape::StringDiagram<Words, BV>;

//============================================================
// Expression
//============================================================

/// The value of an expression of a design: the variables it awaits, the diagram from
/// their values to its value, a word or a boolean, and its signedness, which Verilog
/// determines from the operands alone, and which decides how the operands extend,
/// compare, divide, and shift right.
#[derive(Clone, Debug)]
pub(crate) struct Expr {
    /// The variables the value awaits, one for each input of the diagram, in order: a
    /// variable read twice is awaited twice.
    pub(crate) vars: Vec<Var>,
    /// The diagram from the values of the variables to the value.
    pub(crate) diagram: String,
    /// Whether Verilog reads each output of the diagram as signed, in order.
    signed: Vec<bool>,
}

impl Expr {
    /// The value of the variable `var`, read as signed: the variable, awaited once, given
    /// back as it is.
    fn var_signed(var: Var) -> Self {
        Expr {
            vars: vec![var],
            diagram: String::skip(*var.dtype()),
            signed: vec![true],
        }
    }

    /// The value of the variable `var`, read as unsigned: the variable, awaited once, given
    /// back as it is.
    pub(crate) fn var_unsigned(var: Var) -> Self {
        Expr {
            vars: vec![var],
            diagram: String::skip(*var.dtype()),
            signed: vec![false],
        }
    }

    /// The constant `diagram`, which reads nothing, each output read as signed; debug
    /// builds check that it reads nothing.
    fn lit_signed(diagram: String) -> Self {
        debug_assert!(diagram.dom().is_unit());
        let signed = vec![true; diagram.cod().len()];
        Expr {
            vars: vec![],
            diagram,
            signed,
        }
    }

    /// The constant `diagram`, which reads nothing, each output read as unsigned; debug
    /// builds check that it reads nothing.
    fn lit_unsigned(diagram: String) -> Self {
        debug_assert!(diagram.dom().is_unit());
        let signed = vec![false; diagram.cod().len()];
        Expr {
            vars: vec![],
            diagram,
            signed,
        }
    }

    /// The value `circuit` applied to this value: the same variables, awaited by the
    /// diagram followed by `circuit`, of the same signedness, output by output; fails
    /// unless `circuit` reads what the diagram writes, and it must write as many outputs,
    /// which debug builds check.
    fn then(self, circuit: String) -> Result<Self, std::string::String> {
        debug_assert_eq!(circuit.dom().len(), circuit.cod().len());
        Ok(Expr {
            diagram: self.diagram.then(circuit)?,
            ..self
        })
    }

    /// The value `circuit` applied to this value, as [`then`](Self::then), but with every
    /// output signed, however many it writes.
    fn then_signed(self, circuit: String) -> Result<Self, std::string::String> {
        let diagram = self.diagram.then(circuit)?;
        let signed = vec![true; diagram.cod().len()];
        Ok(Expr {
            vars: self.vars,
            diagram,
            signed,
        })
    }

    /// The value `circuit` applied to this value, as [`then`](Self::then), but with every
    /// output unsigned, however many it writes.
    pub(crate) fn then_unsigned(self, circuit: String) -> Result<Self, std::string::String> {
        let diagram = self.diagram.then(circuit)?;
        let signed = vec![false; diagram.cod().len()];
        Ok(Expr {
            vars: self.vars,
            diagram,
            signed,
        })
    }
}

/// The boundary of the value: the sorts it awaits, those of its variables, and the sort it
/// writes, those of its diagram.
impl Boundary for Expr {
    type Gen = Words;

    fn dom(&self) -> Mono<Words> {
        self.diagram.dom()
    }

    fn cod(&self) -> Mono<Words> {
        self.diagram.cod()
    }
}

/// The values side by side: the variables of both, in order, the tensor of their
/// diagrams, and the signedness of their outputs, in order.
impl std::ops::Mul for Expr {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let mut vars = self.vars;
        vars.extend(other.vars);
        let mut signed = self.signed;
        signed.extend(other.signed);
        Expr {
            vars,
            diagram: self.diagram * other.diagram,
            signed,
        }
    }
}

/// The value of the expression `expression`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, in a context of
/// its own type, as a position that determines its own type reads it, a condition or an
/// index: the variables it awaits, and the diagram from their values to a word of its own
/// width, or to a boolean when it is a negation, a reduction, a comparison, or a logical
/// operator. It takes two passes, as IEEE 1800 sizes expressions (11.6 to 11.8): [`checked`]
/// determines the own type of each subexpression, from its operands alone, and [`lower`]
/// builds the circuit in the context.
pub(crate) fn synth(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<Expr, std::string::String> {
    let checked = checked(global, local, tree, expression)?;
    lower(&checked, checked.width, checked.signed)
}

/// The value of the expression `expression`, as [`synth`], read as a boolean, as a
/// condition or a guard reads it: a word is true when it is nonzero, by [`bv2bool`].
pub(crate) fn synth_bool(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<Expr, std::string::String> {
    let value = synth(global, local, tree, expression)?;
    match value.cod()[0] {
        Words::Word(w) => value.then_unsigned(bv2bool(w.width())),
        Words::Bool(_) => Ok(value),
        Words::Zero(_) => unreachable!("an expression has no value of the sort {:?}", value.cod()),
    }
}

/// The value of the expression `expression`, as [`synth`], assigned to a target of
/// `target` bits: the diagram is to a word of `target` bits. The context is the greater of
/// `target` and the own width of the expression, signed as the expression is; a wider
/// value is truncated to `target` bits, and a boolean read as a word, as an assignment
/// does.
pub(crate) fn synth_into(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
    target: usize,
) -> Result<Expr, std::string::String> {
    let checked = checked(global, local, tree, expression)?;
    let width = max(checked.width, target);
    let value = lower(&checked, width, checked.signed)?;
    // an assignment truncates a wider value to its target, and reads a boolean as a word
    let value = if width > target {
        value.then(extract(width, target - 1, 0))?
    } else {
        value
    };
    if matches!(value.cod().as_slice(), [Words::Bool(_)]) {
        value.then(bool2bv(target))
    } else {
        Ok(value)
    }
}

/// The width of a value of the sort `sort`: that of a word, and 1 for a boolean, a 1-bit
/// unsigned value.
pub(crate) fn width(sort: Words) -> usize {
    match sort {
        Words::Word(w) => w.width(),
        Words::Bool(_) => 1,
        Words::Zero(_) => unreachable!("an expression has no value of the sort {:?}", sort),
    }
}

//============================================================
// Circuits
//============================================================

/// The two scalar booleans that a logical operator reads.
const BOOLS: [bool::Bool; 2] = [bool::Bool::SCALAR; 2];

/// The diagram from the sorts `from` into the sorts `into`, casting each sort of `from`
/// into the sort of `into` in its position: a boolean read as a word is the word `1` or
/// `0` of that sort, by [`bool2bv`], a word read as a boolean is true when it is
/// nonzero, by [`bv2bool`], and a sort read as itself is passed along. The elaboration
/// never casts between other sorts, which is unreachable, nor sorts of other lengths,
/// which debug builds check.
fn cast(from: Mono<Words>, into: Mono<Words>) -> String {
    debug_assert_eq!(from.len(), into.len());
    from.into_iter()
        .zip(into)
        .map(|sorts| match sorts {
            (Words::Bool(_), Words::Word(w)) => bool2bv(w.width()),
            (Words::Word(w), Words::Bool(_)) => bv2bool(w.width()),
            (Words::Word(v), Words::Word(w)) if v == w => String::skip(v),
            (Words::Bool(b), Words::Bool(_)) => String::skip(b),
            (sort, read) => unreachable!("cannot read {:?} as {:?}", sort, read),
        })
        .product()
}

/// The diagram reading a word of `operand` bits as a boolean: true when it is nonzero, its
/// [`bvredor`].
fn bv2bool(operand: usize) -> String {
    bvredor(operand)
}

/// The diagram reading a boolean as a word of `result` bits: `1` when it is true and `0`
/// otherwise, as Verilog reads a 1-bit unsigned value as a wider word, the [`bvite`] of the
/// boolean, [`bvone`], and [`bvzero`].
fn bool2bv(result: usize) -> String {
    (String::skip(bool::Bool::SCALAR) * bvone(result) * bvzero(result))
        .then(bvite(result))
        .expect("the boolean, one, and zero, chosen between")
}

/// The diagram of the word of `result` bits whose bits are all zeros, reading nothing.
pub(crate) fn bvzero(result: usize) -> String {
    let w = Word::scalar(result).expect("a word of a positive width");
    let zero = theory::word::Zero::with_cod([w]).expect("the zero of any word");
    String::lift(BV::Word(zero.into()))
}

/// The diagram of the word of `result` bits whose bits are all ones, reading nothing.
fn bvfill(result: usize) -> String {
    let w = Word::scalar(result).expect("a word of a positive width");
    let fill = theory::word::Fill::with_cod([w]).expect("the fill of any word");
    String::lift(BV::Word(fill.into()))
}

/// The diagram of the word of `result` bits whose value is one, reading nothing: the 1-bit
/// [`bvfill`], zero-extended to `result` bits.
pub(crate) fn bvone(result: usize) -> String {
    if result > 1 {
        let extend = zero_extend(1, result);
        bvfill(1).then(extend).expect("the bit one, zero-extended")
    } else {
        bvfill(1)
    }
}

/// The diagram of the choice between two words of `operands` bits by a boolean, the first
/// when it is true and the second otherwise, `Ite`.
fn bvite(operands: usize) -> String {
    let word = Word::scalar(operands).expect("a word of a positive width");
    let ite = word::Ite::with_dom([bool::Bool::SCALAR.into(), word.into(), word.into()])
        .expect("a choice between words by a boolean");
    String::lift(BV::Word(ite.into()))
}

/// The diagram of the two's complement negation of a word of `operand` bits, `bvneg`.
fn bvneg(operand: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let neg = word::Neg::with_dom([w]).expect("the negation of any word");
    String::lift(BV::Word(neg.into()))
}

/// The diagram of the bitwise complement of a word of `operand` bits, `bvnot`.
fn bvnot(operand: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let not = word::Not::with_dom([w]).expect("the complement of any word");
    String::lift(BV::Word(not.into()))
}

/// The diagram of the sum of two words of `operands` bits, modulo `2^operands`, `bvadd`.
fn bvadd(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Add::with_dom([w, w]).expect("a sum of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the difference of two words of `operands` bits, modulo `2^operands`, `bvsub`.
fn bvsub(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Sub::with_dom([w, w]).expect("a difference of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the product of two words of `operands` bits, modulo `2^operands`, `bvmul`.
fn bvmul(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Mul::with_dom([w, w]).expect("a product of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the quotient of two words of `operands` bits, read as unsigned; by zero, all
/// ones, `bvudiv`.
fn bvudiv(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Div::with_dom([w, w]).expect("a quotient of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the quotient of two words of `operands` bits, read as signed, truncated
/// towards zero, `bvsdiv`.
fn bvsdiv(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Div::with_dom([w, w]).expect("a quotient of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the remainder of two words of `operands` bits, read as unsigned; by zero,
/// the dividend, `bvurem`.
fn bvurem(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Rem::with_dom([w, w]).expect("a remainder of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the remainder of two words of `operands` bits, read as signed, of the sign
/// of the dividend, `bvsrem`.
fn bvsrem(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Rem::with_dom([w, w]).expect("a remainder of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the bitwise and of two words of `operands` bits, `bvand`.
fn bvand(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = And::with_dom([w, w]).expect("a conjunction of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the bitwise or of two words of `operands` bits, `bvor`.
fn bvor(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Or::with_dom([w, w]).expect("a disjunction of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the bitwise exclusive or of two words of `operands` bits, `bvxor`.
fn bvxor(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Xor::with_dom([w, w]).expect("an exclusive or of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the bitwise equivalence of two words of `operands` bits, `bvxnor`.
fn bvxnor(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = Xnor::with_dom([w, w]).expect("an equivalence of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether two words of `operands` bits are equal, `=`.
pub(crate) fn bveq(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = word::Eq::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether two words of `operands` bits differ, `distinct`.
pub(crate) fn bvne(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = word::Ne::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is less than another, read as unsigned,
/// `bvult`.
fn bvult(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Lt::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is less than another, read as signed,
/// `bvslt`.
fn bvslt(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Lt::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is at most another, read as unsigned,
/// `bvule`.
fn bvule(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Le::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is at most another, read as signed,
/// `bvsle`.
fn bvsle(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Le::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is greater than another, read as unsigned,
/// `bvugt`.
fn bvugt(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Gt::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is greater than another, read as signed,
/// `bvsgt`.
fn bvsgt(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Gt::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is at least another, read as unsigned,
/// `bvuge`.
fn bvuge(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = unsigned::Ge::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of whether a word of `operands` bits is at least another, read as signed,
/// `bvsge`.
fn bvsge(operands: usize) -> String {
    let w = Word::scalar(operands).expect("a word of a positive width");
    let op = signed::Ge::with_dom([w, w]).expect("a comparison of equal words");
    String::lift(BV::Word(op.into()))
}

/// The diagram of the conjunction of two booleans, `and`.
pub(crate) fn and() -> String {
    let op = bool::And::with_dom(BOOLS).expect("an operator on two booleans");
    String::lift(BV::Bool(op.into()))
}

/// The diagram of the disjunction of two booleans, `or`.
pub(crate) fn or() -> String {
    let op = bool::Or::with_dom(BOOLS).expect("an operator on two booleans");
    String::lift(BV::Bool(op.into()))
}

/// The diagram of whether a boolean implies another, `=>`.
fn implies() -> String {
    let op = bool::Implies::with_dom(BOOLS).expect("an operator on two booleans");
    String::lift(BV::Bool(op.into()))
}

/// The diagram of whether two booleans are equal, `=`.
fn iff() -> String {
    let op = bool::Eq::with_dom(BOOLS).expect("an operator on two booleans");
    String::lift(BV::Bool(op.into()))
}

/// The diagram of whether two booleans differ, `distinct`.
pub(crate) fn distinct() -> String {
    let op = bool::Ne::with_dom(BOOLS).expect("an operator on two booleans");
    String::lift(BV::Bool(op.into()))
}

/// The diagram of the left shift of a word of `left` bits by an amount of `right` bits,
/// read as unsigned, writing `result` bits, `bvshl`: the low `result` bits of the word,
/// zero-extended, shifted left by the amount. The shift is at the widest of the three
/// widths, where SMT-LIB's `bvshl` reads both operands, and the amount is never truncated,
/// so that an amount of `result` or more shifts every bit out.
fn bvshl(left: usize, right: usize, result: usize) -> String {
    let n = max(max(left, right), result);
    let wide = Word::scalar(n).expect("a word of a positive width");
    let word = Word::scalar(left).expect("a word of a positive width");
    let amount = Word::scalar(right).expect("a word of a positive width");
    let widen_word = if n > left {
        zero_extend(left, n)
    } else {
        String::skip(word)
    };
    let widen_amount = if n > right {
        zero_extend(right, n)
    } else {
        String::skip(amount)
    };
    let narrow = if n > result {
        extract(n, result - 1, 0)
    } else {
        String::skip(wide)
    };
    let shift = Shl::with_dom([wide, wide]).expect("a shift of equal words");
    (widen_word * widen_amount)
        .then(String::lift(BV::Word(shift.into())))
        .and_then(|shifted| shifted.then(narrow))
        .expect("the word and the amount, widened, shifted, and narrowed")
}

/// The diagram of the logical right shift of a word of `left` bits by an amount of `right`
/// bits, read as unsigned, writing `result` bits, `bvlshr`: the low `result` bits of the word,
/// zero-extended, shifted right by the amount, shifting in zeros. The shift is at the
/// widest of the three widths, where SMT-LIB's `bvlshr` reads both operands, and the amount
/// is never truncated, so that an amount of `result` or more shifts every bit out.
fn bvlshr(left: usize, right: usize, result: usize) -> String {
    let n = max(max(left, right), result);
    let wide = Word::scalar(n).expect("a word of a positive width");
    let word = Word::scalar(left).expect("a word of a positive width");
    let amount = Word::scalar(right).expect("a word of a positive width");
    let widen_word = if n > left {
        zero_extend(left, n)
    } else {
        String::skip(word)
    };
    let widen_amount = if n > right {
        zero_extend(right, n)
    } else {
        String::skip(amount)
    };
    let narrow = if n > result {
        extract(n, result - 1, 0)
    } else {
        String::skip(wide)
    };
    let shift = unsigned::Shr::with_dom([wide, wide]).expect("a shift of equal words");
    (widen_word * widen_amount)
        .then(String::lift(BV::Word(shift.into())))
        .and_then(|shifted| shifted.then(narrow))
        .expect("the word and the amount, widened, shifted, and narrowed")
}

/// The diagram of the arithmetic right shift of a word of `left` bits by an amount of
/// `right` bits, read as unsigned, writing `result` bits, `bvashr`: the low `result` bits of the
/// word, sign-extended, shifted right by the amount, shifting in its sign. The shift is at
/// the widest of the three widths, where SMT-LIB's `bvashr` reads both operands, and the
/// amount is never truncated, so that an amount of `result` or more leaves only copies of the
/// sign.
fn bvashr(left: usize, right: usize, result: usize) -> String {
    let n = max(max(left, right), result);
    let wide = Word::scalar(n).expect("a word of a positive width");
    let word = Word::scalar(left).expect("a word of a positive width");
    let amount = Word::scalar(right).expect("a word of a positive width");
    let widen_word = if n > left {
        sign_extend(left, n)
    } else {
        String::skip(word)
    };
    let widen_amount = if n > right {
        zero_extend(right, n)
    } else {
        String::skip(amount)
    };
    let narrow = if n > result {
        extract(n, result - 1, 0)
    } else {
        String::skip(wide)
    };
    let shift = signed::Shr::with_dom([wide, wide]).expect("a shift of equal words");
    (widen_word * widen_amount)
        .then(String::lift(BV::Word(shift.into())))
        .and_then(|shifted| shifted.then(narrow))
        .expect("the word and the amount, widened, shifted, and narrowed")
}

/// The diagram of the zero extension of a word of `operand` bits to `result` bits, which
/// reads it as unsigned, `(_ zero_extend i)` for `i = result - operand`; it requires
/// `operand ≤ result`.
fn zero_extend(operand: usize, result: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let extend =
        theory::word::unsigned::Extend::with_dom(result - operand, [w]).expect("a zero extension");
    String::lift(BV::Word(extend.into()))
}

/// The diagram of the sign extension of a word of `operand` bits to `result` bits, which
/// reads it as signed, `(_ sign_extend i)` for `i = result - operand`; it requires
/// `operand ≤ result`.
fn sign_extend(operand: usize, result: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let extend =
        theory::word::signed::Extend::with_dom(result - operand, [w]).expect("a sign extension");
    String::lift(BV::Word(extend.into()))
}

/// The diagram of the bits `high` down to `low` of a word of `operand` bits, a word of
/// `high - low + 1` bits, `(_ extract high low)`; it requires `low ≤ high < operand`.
pub(crate) fn extract(operand: usize, high: usize, low: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let extract = theory::word::Extract::with_dom(high, low, [w]).expect("bits within a word");
    String::lift(BV::Word(extract.into()))
}

/// The diagram of whether the bits of a word of `operand` bits are all set: the boolean that
/// holds when the word is its [`bvfill`], by `Eq`.
fn bvredand(operand: usize) -> String {
    let word = Word::scalar(operand).expect("a word of a positive width");
    let eq = bveq(operand);
    let args = String::skip(word) * bvfill(operand);
    args.then(eq).expect("the word and its ones, compared")
}

/// The diagram of whether some bit of a word of `operand` bits is not set: the negation of
/// [`bvredand`], by `Ne`.
fn bvrednand(operand: usize) -> String {
    let word = Word::scalar(operand).expect("a word of a positive width");
    let ne = bvne(operand);
    let args = String::skip(word) * bvfill(operand);
    args.then(ne).expect("the word and its ones, compared")
}

/// The diagram of whether some bit of a word of `operand` bits is set: the boolean that holds
/// when the word is not its [`bvzero`], by `Ne`.
fn bvredor(operand: usize) -> String {
    let word = Word::scalar(operand).expect("a word of a positive width");
    let ne = bvne(operand);
    let args = String::skip(word) * bvzero(operand);
    args.then(ne).expect("the word and its zero, compared")
}

/// The diagram of whether no bit of a word of `operand` bits is set: the negation of
/// [`bvredor`], by `Eq`.
fn bvrednor(operand: usize) -> String {
    let word = Word::scalar(operand).expect("a word of a positive width");
    let eq = bveq(operand);
    let args = String::skip(word) * bvzero(operand);
    args.then(eq).expect("the word and its zero, compared")
}

/// The diagram of the parity of the bits of a word of `operand` bits: the boolean that holds
/// when an odd number of them are set. A single bit holds when it is set, as
/// [`bv2bool`]; a wider word folds in halves, the high half `Xor` the low one,
/// zero-extended to the width of the high one when the width is odd, into a word of the
/// same parity and half the width. That is `3 log₂ n` operations at most, rather than the
/// `n - 1` of a chain over the bits, which solvers bit-blast alike.
fn bvredxor(operand: usize) -> String {
    let w = Word::scalar(operand).expect("a word of a positive width");
    let (n, k) = (operand, operand / 2);
    if n == 1 {
        return bv2bool(n);
    }
    let hi = extract(n, n - 1, k);
    let lo = if n % 2 == 0 {
        extract(n, k - 1, 0)
    } else {
        let extend = zero_extend(k, n - k);
        extract(n, k - 1, 0).then(extend).expect("the low half")
    };
    String::copy([w.into()])
        .then(hi * lo)
        .and_then(|halves| halves.then(bvxor(n - k)))
        .and_then(|folded| folded.then(bvredxor(n - k)))
        .expect("the halves of a word, folded")
}

/// The diagram of the even parity of the bits of a word of `operand` bits: the boolean that
/// holds when an even number of them are set, the negation of [`bvredxor`].
fn bvredxnor(operand: usize) -> String {
    bvredxor(operand)
        .then(not())
        .expect("the parity of a word, negated")
}

/// The diagram of the negation of a boolean, `not`.
pub(crate) fn not() -> String {
    let not = bool::Not::with_dom([bool::Bool::SCALAR]).expect("the negation of any boolean");
    String::lift(BV::Bool(not.into()))
}

//============================================================
// Type
//============================================================

/// An expression checked by the first pass: what it computes, and its own width and
/// signedness, from its operands alone, before its context extends it.
#[derive(Clone, Debug)]
struct Checked {
    kind: Kind,
    width: usize, // the number of bits
    signed: bool, // whether Verilog reads it as signed
}

/// What a checked expression computes.
#[derive(Clone, Debug)]
enum Kind {
    Var(Var),                                       // a
    Num(u64),                                       // 8'hff 4'sd3 3 N, cut to its own width
    Fill(bool),                                     // '0 '1, filling its context
    Unary(UnOp, Box<Checked>),                      // -a
    Binary(BinOp, Box<Checked>, Box<Checked>),      // a + b
    Cond(Box<Checked>, Box<Checked>, Box<Checked>), // c ? a : b
    Concat(Vec<Checked>),                           // {a, b}, from the most significant
}

/// The unary operators, by their SMT-LIB names where they have one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnOp {
    Plus,      // +
    BvNeg,     // -
    BvNot,     // ~
    Not,       // !
    BvRedAnd,  // &
    BvRedNand, // ~&
    BvRedOr,   // |
    BvRedNor,  // ~|
    BvRedXor,  // ^
    BvRedXnor, // ~^ ^~
}

/// The binary operators, by their SMT-LIB names where they have one; the signedness of
/// a division, a remainder, a comparison, and `>>>` is that of their context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    BvAdd,      // +
    BvSub,      // -
    BvMul,      // *
    BvDiv,      // /
    BvRem,      // %
    Pow,        // **
    BvAnd,      // &
    BvOr,       // |
    BvXor,      // ^
    BvXnor,     // ~^ ^~
    BvShl,      // << <<<
    BvLshr,     // >>
    BvAshr,     // >>>
    Eq,         // == ===, as words have no x or z
    Distinct,   // != !==, as words have no x or z
    WildcardEq, // ==?
    WildcardNe, // !=?
    BvLt,       // <
    BvLe,       // <=
    BvGt,       // >
    BvGe,       // >=
    And,        // &&
    Or,         // ||
    Implies,    // ->
    Iff,        // <->
}

/// The checked tree of the expression `expression`, in the syntax tree `tree` it belongs
/// to, in the global scope `global` and the local scope `local`: the first pass of the
/// elaboration, before the second extends each operand to its context, as IEEE 1800
/// sizes expressions (11.6 to 11.8).
///
/// ```text
/// Expression
/// ├── Primary                        a, 8'hff, {a, b}, (a + b)  → checked_primary
/// ├── Unary                          -a, &a                     → checked_unary
/// ├── Binary                         a + b, a < b, a << 2       → checked_binary
/// ├── ConditionalExpression          c ? a : b                  → checked_cond
/// └── otherwise                      a inside {1}, i++          ✗
/// ```
fn checked(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<Checked, std::string::String> {
    match expression {
        Expression::Primary(primary) => checked_primary(global, local, tree, primary),
        Expression::Unary(unary) => checked_unary(global, local, tree, unary),
        Expression::Binary(binary) => checked_binary(global, local, tree, binary),
        Expression::ConditionalExpression(conditional) => {
            checked_cond(global, local, tree, conditional)
        }
        // `a inside {1, [2:3]}`, `i++`, `(a += 1)`, `tagged Valid 3`
        Expression::InsideExpression(_)
        | Expression::IncOrDecExpression(_)
        | Expression::OperatorAssignment(_)
        | Expression::TaggedUnionExpression(_) => todo!(),
    }
}

/// The checked tree of the unary expression `unary`, as [`checked`].
///
/// ```text
/// UnaryOperator                      own width             own signedness
/// ├── + - ~                          of the operand        of the operand
/// └── ! & ~& | ~| ^ ~^ ^~            1                     unsigned
/// ```
fn checked_unary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    unary: &ExpressionUnary,
) -> Result<Checked, std::string::String> {
    // the attributes are hints to tools
    let (operator, _attributes, operand) = &unary.nodes;
    let operand = checked_primary(global, local, tree, operand)?;
    let op = match tree.get_str_trim(operator).unwrap_or_default() {
        "+" => UnOp::Plus,
        "-" => UnOp::BvNeg,
        "~" => UnOp::BvNot,
        "!" => UnOp::Not,
        "&" => UnOp::BvRedAnd,
        "~&" => UnOp::BvRedNand,
        "|" => UnOp::BvRedOr,
        "~|" => UnOp::BvRedNor,
        "^" => UnOp::BvRedXor,
        "~^" | "^~" => UnOp::BvRedXnor,
        symbol => unreachable!("{:?} is not a unary operator", symbol),
    };
    let (width, signed) = match op {
        UnOp::Plus | UnOp::BvNeg | UnOp::BvNot => (operand.width, operand.signed),
        UnOp::Not
        | UnOp::BvRedAnd
        | UnOp::BvRedNand
        | UnOp::BvRedOr
        | UnOp::BvRedNor
        | UnOp::BvRedXor
        | UnOp::BvRedXnor => (1, false),
    };
    Ok(Checked {
        kind: Kind::Unary(op, Box::new(operand)),
        width,
        signed,
    })
}

/// The checked tree of the binary expression `binary`, as [`checked`].
///
/// ```text
/// BinaryOperator                     own width             own signedness
/// ├── + - * / % & | ^ ~^ ^~          the wider operand     signed if both operands are
/// ├── ** << <<< >> >>>               the left operand      of the left operand
/// └── comparisons, logical           1                     unsigned
/// ```
fn checked_binary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    binary: &ExpressionBinary,
) -> Result<Checked, std::string::String> {
    // the attributes are hints to tools
    let (left, operator, _attributes, right) = &binary.nodes;
    let left = checked(global, local, tree, left)?;
    let right = checked(global, local, tree, right)?;
    let op = match tree.get_str_trim(operator).unwrap_or_default() {
        "+" => BinOp::BvAdd,
        "-" => BinOp::BvSub,
        "*" => BinOp::BvMul,
        "/" => BinOp::BvDiv,
        "%" => BinOp::BvRem,
        "**" => BinOp::Pow,
        "&" => BinOp::BvAnd,
        "|" => BinOp::BvOr,
        "^" => BinOp::BvXor,
        "~^" | "^~" => BinOp::BvXnor,
        "<<" | "<<<" => BinOp::BvShl,
        ">>" => BinOp::BvLshr,
        ">>>" => BinOp::BvAshr,
        "==" | "===" => BinOp::Eq,
        "!=" | "!==" => BinOp::Distinct,
        "==?" => BinOp::WildcardEq,
        "!=?" => BinOp::WildcardNe,
        "<" => BinOp::BvLt,
        "<=" => BinOp::BvLe,
        ">" => BinOp::BvGt,
        ">=" => BinOp::BvGe,
        "&&" => BinOp::And,
        "||" => BinOp::Or,
        "->" => BinOp::Implies,
        "<->" => BinOp::Iff,
        symbol => unreachable!("{:?} is not a binary operator", symbol),
    };
    let (width, signed) = match op {
        BinOp::BvAdd
        | BinOp::BvSub
        | BinOp::BvMul
        | BinOp::BvDiv
        | BinOp::BvRem
        | BinOp::BvAnd
        | BinOp::BvOr
        | BinOp::BvXor
        | BinOp::BvXnor => (max(left.width, right.width), left.signed && right.signed),
        // the exponent and the shift amount determine their own types
        BinOp::Pow | BinOp::BvShl | BinOp::BvLshr | BinOp::BvAshr => (left.width, left.signed),
        BinOp::Eq
        | BinOp::Distinct
        | BinOp::WildcardEq
        | BinOp::WildcardNe
        | BinOp::BvLt
        | BinOp::BvLe
        | BinOp::BvGt
        | BinOp::BvGe
        | BinOp::And
        | BinOp::Or
        | BinOp::Implies
        | BinOp::Iff => (1, false),
    };
    Ok(Checked {
        kind: Kind::Binary(op, Box::new(left), Box::new(right)),
        width,
        signed,
    })
}

/// The checked tree of the conditional expression `conditional`, as [`checked`]: of the wider
/// branch, and signed if both branches are; the condition determines its own type.
///
/// ```text
/// ConditionalExpression  (CondPredicate, ?, attributes, Expression, :, Expression)
/// ├── CondPredicate
/// │   ├── Expression                 c ? a : b             → checked
/// │   ├── CondPattern                s matches 1 ? a : b   ✗
/// │   └── more than one              s &&& t ? a : b       ✗
/// ├── Expression                     a                     → checked
/// └── Expression                     b                     → checked
/// ```
fn checked_cond(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    conditional: &ConditionalExpression,
) -> Result<Checked, std::string::String> {
    // the attributes are hints to tools
    let (predicate, _, _attributes, left, _, right) = &conditional.nodes;
    let (condition, rest) = &predicate.nodes.0.nodes;
    let ExpressionOrCondPattern::Expression(condition) = condition else {
        // `s matches 1 ? a : b`
        todo!()
    };
    if !rest.is_empty() {
        // `s &&& t ? a : b`
        todo!()
    }
    // the condition determines its own type
    let condition = checked(global, local, tree, condition)?;
    let left = checked(global, local, tree, left)?;
    let right = checked(global, local, tree, right)?;
    let width = max(left.width, right.width);
    let signed = left.signed && right.signed;
    Ok(Checked {
        kind: Kind::Cond(Box::new(condition), Box::new(left), Box::new(right)),
        width,
        signed,
    })
}

/// The checked tree of the primary `primary`, as [`checked`]; an expression in parentheses
/// is the checked tree of the expression.
///
/// ```text
/// Primary
/// ├── PrimaryLiteral                 8'hff, 3, '1          → checked_literal
/// ├── Hierarchical                   a, N                  → checked_name
/// ├── Concatenation                  {a, b}                → checked_concat
/// ├── MintypmaxExpression            (a + b)               → checked
/// │                                  (1:2:3)               not RTL
/// └── otherwise                      a[3], {4{a}}, f(a)    ✗
/// ```
fn checked_primary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    primary: &Primary,
) -> Result<Checked, std::string::String> {
    match primary {
        Primary::PrimaryLiteral(literal) => checked_literal(tree, literal),
        Primary::Hierarchical(hierarchical) => checked_name(local, tree, hierarchical),
        Primary::Concatenation(concatenation) => checked_concat(global, local, tree, concatenation),
        Primary::MintypmaxExpression(parenthesised) => {
            let (_, inner, _) = &parenthesised.nodes.0.nodes;
            match inner {
                MintypmaxExpression::Expression(inner) => checked(global, local, tree, inner),
                // `(1:2:3)`, of delays
                MintypmaxExpression::Ternary(_) => Err(rejected(tree, primary)),
            }
        }
        // `{4{a}}`, `f(a)`, `8'(a)`, `'{a, b}`, `{<<{a}}`, `{}`, `l(a)`, `s.triggered`
        _ => todo!(),
    }
}

/// The checked tree of the literal `literal`, as [`checked`].
///
/// ```text
/// PrimaryLiteral                     own width             own signedness
/// ├── Number         8'hff, 4'sd3    its size              signed with s
/// │                  'h3             32                    signed with s
/// │                  3               32                    signed
/// │                  1.5             ✗
/// ├── UnbasedUnsizedLiteral  '0 '1   1                     unsigned
/// ├── TimeLiteral    10ns            not RTL
/// └── StringLiteral  "ab"            ✗
/// ```
fn checked_literal(
    tree: &SyntaxTree,
    literal: &PrimaryLiteral,
) -> Result<Checked, std::string::String> {
    match literal {
        PrimaryLiteral::Number(number) => {
            let Number::IntegralNumber(number) = number.as_ref() else {
                // `1.5`, a real
                todo!()
            };
            let Some(text) = tree.get_str_trim(number.as_ref()) else {
                return Err(format!("no text for the number {:?}", number));
            };
            // `8'hff`, `4'sd3`, `'h3`: sized or not, and signed with `s` after the
            // apostrophe; `3`: unsized and signed
            let (size, signed) = match text.split_once('\'') {
                Some((size, base)) => (size.trim(), base.trim_start().starts_with(['s', 'S'])),
                None => ("", true),
            };
            let value = number_value(tree, number).map_err(|e| format!("{text:?}: {e}"))?;
            let width = if size.is_empty() {
                // an unsized number is of 32 bits, and must fit in them
                if value >> 32 != 0 {
                    return Err(format!("{text:?} does not fit in 32 bits"));
                }
                32
            } else {
                size.replace('_', "")
                    .parse()
                    .map_err(|e| format!("{text:?}: {e:?}"))?
            };
            if width > 64 {
                return Err(format!("{text:?} is wider than 64 bits, the widest word"));
            }
            // a sized number with more digits than its size is cut to it
            Ok(Checked {
                kind: Kind::Num(cut(value, width)),
                width,
                signed,
            })
        }
        // `'0`, `'1`
        PrimaryLiteral::UnbasedUnsizedLiteral(literal) => {
            let fill = tree.get_str_trim(literal.as_ref()) == Some("'1");
            Ok(Checked {
                kind: Kind::Fill(fill),
                width: 1,
                signed: false,
            })
        }
        // `10ns`
        PrimaryLiteral::TimeLiteral(_) => Err(rejected(tree, literal)),
        // `"ab"`
        PrimaryLiteral::StringLiteral(_) => todo!(),
    }
}

/// The value of the digits of the integral number `number`, read in its base; fails when
/// they hold `x`, `z`, or `?`, which no 2-state word holds, or more than 64 bits.
///
/// ```text
/// IntegralNumber            (size, base, digits)   base
/// ├── DecimalNumber
/// │   ├── UnsignedNumber    3, 1_000               10
/// │   ├── BaseUnsigned      8'd255                 10
/// │   └── BaseXNumber, BaseZNumber  8'dx, 8'dz     ✗
/// ├── OctalNumber           6'o77                  8
/// ├── BinaryNumber          4'b1010                2
/// └── HexNumber             8'hff                  16
/// ```
fn number_value(tree: &SyntaxTree, number: &IntegralNumber) -> Result<u64, std::string::String> {
    let (digits, base) = match number {
        IntegralNumber::DecimalNumber(number) => match number.as_ref() {
            DecimalNumber::UnsignedNumber(digits) => (tree.get_str_trim(digits.as_ref()), 10),
            DecimalNumber::BaseUnsigned(number) => (tree.get_str_trim(&number.nodes.2), 10),
            DecimalNumber::BaseXNumber(number) => (tree.get_str_trim(&number.nodes.2), 10),
            DecimalNumber::BaseZNumber(number) => (tree.get_str_trim(&number.nodes.2), 10),
        },
        IntegralNumber::OctalNumber(number) => (tree.get_str_trim(&number.nodes.2), 8),
        IntegralNumber::BinaryNumber(number) => (tree.get_str_trim(&number.nodes.2), 2),
        IntegralNumber::HexNumber(number) => (tree.get_str_trim(&number.nodes.2), 16),
    };
    let Some(digits) = digits else {
        return Err(format!("no text for the number {:?}", number));
    };
    let digits = digits.replace('_', "");
    if digits.contains(['x', 'X', 'z', 'Z', '?']) {
        return Err("x or z in a number of a 2-state design".to_owned());
    }
    u64::from_str_radix(&digits, base).map_err(|e| e.to_string())
}

/// The low `width` bits of `value`.
fn cut(value: u64, width: usize) -> u64 {
    if width < 64 {
        value & ((1 << width) - 1)
    } else {
        value
    }
}

/// The checked tree of the name `hierarchical`, looked up in the local scope `local`, as
/// [`checked`]: a variable, of its sort and signed as declared, or a parameter, an integer
/// of 32 signed bits.
///
/// ```text
/// PrimaryHierarchical  (scope, HierarchicalIdentifier, Select)
/// ├── a                              a variable or a parameter
/// ├── this.a, p::a, $root.a, top.u.a ✗
/// └── a.b, a[3], a[7:4]              ✗
/// ```
fn checked_name(
    local: &Local,
    tree: &SyntaxTree,
    hierarchical: &PrimaryHierarchical,
) -> Result<Checked, std::string::String> {
    let (scope, identifier, select) = &hierarchical.nodes;
    let (root, path, name) = &identifier.nodes;
    let (members, bits, part) = &select.nodes;
    // a plain name comes with an empty class qualifier
    let scoped = match scope {
        None => false,
        Some(ClassQualifierOrPackageScope::ClassQualifier(qualifier)) => {
            qualifier.nodes.0.is_some() || qualifier.nodes.1.is_some()
        }
        Some(ClassQualifierOrPackageScope::PackageScope(_)) => true,
    };
    if scoped || root.is_some() || !path.is_empty() {
        // `this.a`, `p::a`, `$root.a`, `top.u.a`
        todo!()
    }
    if members.is_some() || !bits.nodes.0.is_empty() || part.is_some() {
        // `a.b`, `a[3]`, `a[7:4]`
        todo!()
    }
    let Some(text) = tree.get_str_trim(name) else {
        return Err(format!("no text for the name {:?}", name));
    };
    match local.get(text) {
        Some(Entry::Var(var, Attr { signed, .. })) => Ok(Checked {
            kind: Kind::Var(*var),
            width: width(*var.dtype()),
            signed: *signed,
        }),
        Some(Entry::Const(value)) => Ok(Checked {
            kind: Kind::Num(cut(*value as u64, 32)),
            width: 32,
            signed: true,
        }),
        None => Err(format!("undeclared name {:?}", text)),
    }
}

/// The checked tree of the concatenation `concatenation`, as [`checked`]: unsigned, of the sum
/// of the widths of its parts, each of which determines its own type.
fn checked_concat(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    concatenation: &PrimaryConcatenation,
) -> Result<Checked, std::string::String> {
    let (concatenation, range) = &concatenation.nodes;
    if range.is_some() {
        // `{a, b}[3:0]`
        todo!()
    }
    // each part determines its own type
    let (_, parts, _) = &concatenation.nodes.0.nodes;
    let parts = parts
        .contents()
        .into_iter()
        .map(|part| checked(global, local, tree, part))
        .collect::<Result<Vec<_>, _>>()?;
    let width = parts.iter().map(|part| part.width).sum();
    Ok(Checked {
        kind: Kind::Concat(parts),
        width,
        signed: false,
    })
}

//============================================================
// Lower
//============================================================

/// The value of the checked expression `checked` in a context of `width` bits, signed when
/// `signed` is: the second pass of the elaboration. It writes a word of the context, or a
/// boolean, the 1-bit unsigned value of the negation, a reduction, a comparison, or a
/// logical operator, which its reader casts, into a word of its context, zero-extended,
/// or into the boolean it reads, as a condition does. The context passes unchanged to the
/// operands that it determines, those of the word operators, the operand of the sign,
/// negation, and complement, the branches of a choice, and the left operand of a shift;
/// any other position begins a context of its own type. A leaf, as a variable or a
/// concatenation, is extended to the context, by its sign when the context is signed,
/// and by zeros otherwise; `width` is never less than the own width of `checked`.
///
/// ```text
/// Kind
/// ├── Var             a              → lower_var
/// ├── Num             8'hff, 3, N    → lower_num
/// ├── Fill            '0 '1          → lower_fill
/// ├── Unary           -a, &a         → lower_unary
/// ├── Binary          a + b, a < b   → lower_binary
/// ├── Cond            c ? a : b      → lower_cond
/// └── Concat          {a, b}         ✗
/// ```
fn lower(checked: &Checked, width: usize, signed: bool) -> Result<Expr, std::string::String> {
    debug_assert!(width >= checked.width);
    let value = match &checked.kind {
        Kind::Var(var) => lower_var(*var, width, signed),
        Kind::Num(value) => lower_num(*value, checked.width, width, signed),
        Kind::Fill(bit) => lower_fill(*bit, width, signed),
        Kind::Unary(op, operand) => lower_unary(*op, operand, width, signed),
        Kind::Binary(op, left, right) => lower_binary(*op, left, right, width, signed),
        Kind::Cond(condition, left, right) => lower_cond(condition, left, right, width, signed),
        Kind::Concat(_) => todo!(),
    }?;
    debug_assert!(
        value.cod() == base::mono![Word::scalar(width)?.into()]
            || value.cod() == base::mono![bool::Bool::SCALAR.into()]
    );
    Ok(value)
}

/// The value of the variable `var` in a context of `width` bits, signed when `signed`
/// is, as [`lower`]: the variable, extended to the context.
fn lower_var(var: Var, width: usize, signed: bool) -> Result<Expr, std::string::String> {
    let own = crate::width(*var.dtype());
    let value = if signed {
        Expr::var_signed(var)
    } else {
        Expr::var_unsigned(var)
    };
    // extended by its sign in a signed context, and by zeros otherwise
    if width == own {
        Ok(value)
    } else if signed {
        value.then(sign_extend(own, width))
    } else {
        value.then(zero_extend(own, width))
    }
}

/// The value of the constant `value`, of `own` bits, in a context of `width` bits, signed
/// when `signed` is, as [`lower`]: the word of its bits, extended to the context, by its
/// sign in a signed context, and by zeros otherwise, reading nothing.
fn lower_num(
    value: u64,
    own: usize,
    width: usize,
    signed: bool,
) -> Result<Expr, std::string::String> {
    let value = extend(value, own, width, signed);
    let num = String::lift(BV::Word(word::Num::scalar(value, width)?.into()));
    if signed {
        Ok(Expr::lit_signed(num))
    } else {
        Ok(Expr::lit_unsigned(num))
    }
}

/// The `own`-bit value `value` extended to `width` bits: by its sign when `signed`, by
/// zeros otherwise.
fn extend(value: u64, own: usize, width: usize, signed: bool) -> u64 {
    let negative = signed && (value >> (own - 1)) & 1 == 1;
    // the ones above its own bits, when it is negative
    let ones = if negative { !cut(u64::MAX, own) } else { 0 };
    cut(value | ones, width)
}

/// The value of `'0` or `'1`, of the bit `bit`, in a context of `width` bits, signed when
/// `signed` is, as [`lower`]: the word of the bit in every position, reading nothing.
fn lower_fill(bit: bool, width: usize, signed: bool) -> Result<Expr, std::string::String> {
    // `'0` and `'1` are unsigned, and so is any context they are in
    debug_assert!(!signed);
    let fill = if bit { bvfill(width) } else { bvzero(width) };
    Ok(Expr::lit_unsigned(fill))
}

/// The value of the unary operator `op` on `operand` in a context of `width` bits, signed
/// when `signed` is, as [`lower`]: the circuit of `op`, after the operand, read as the
/// circuit reads it, a boolean as a word, or a word as a boolean.
///
/// ```text
/// UnOp                               operand                 value
/// ├── + - ~                          in the context          a word
/// ├── !                              of its own type         the negation of its boolean
/// └── & ~& | ~| ^ ~^                 of its own type         a boolean
/// ```
fn lower_unary(
    op: UnOp,
    operand: &Checked,
    width: usize,
    signed: bool,
) -> Result<Expr, std::string::String> {
    // `!` and the reductions write a boolean, which is unsigned, and so is any context it is
    // in
    #[cfg(debug_assertions)]
    match op {
        UnOp::Plus | UnOp::BvNeg | UnOp::BvNot => {}
        UnOp::Not
        | UnOp::BvRedAnd
        | UnOp::BvRedNand
        | UnOp::BvRedOr
        | UnOp::BvRedNor
        | UnOp::BvRedXor
        | UnOp::BvRedXnor => assert!(!signed, "{:?} in a signed context", op),
    }
    // the sign, negation, and complement extend their operand to the context; `!` and the
    // reductions read it of its own type
    #[rustfmt::skip]
    let (operand, circuit) = match op {
        UnOp::Plus => (
            lower(operand, width, signed)?,
            String::skip(Word::scalar(width)?),
        ),
        UnOp::BvNeg => (
            lower(operand, width, signed)?,
            bvneg(width),
        ),
        UnOp::BvNot => (
            lower(operand, width, signed)?,
            bvnot(width),
        ),
        UnOp::Not => (
            lower(operand, operand.width, operand.signed)?,
            not(),
        ),
        UnOp::BvRedAnd => (
            lower(operand, operand.width, operand.signed)?,
            bvredand(operand.width),
        ),
        UnOp::BvRedNand => (
            lower(operand, operand.width, operand.signed)?,
            bvrednand(operand.width),
        ),
        UnOp::BvRedOr => (
            lower(operand, operand.width, operand.signed)?,
            bvredor(operand.width),
        ),
        UnOp::BvRedNor => (
            lower(operand, operand.width, operand.signed)?,
            bvrednor(operand.width),
        ),
        UnOp::BvRedXor => (
            lower(operand, operand.width, operand.signed)?,
            bvredxor(operand.width),
        ),
        UnOp::BvRedXnor => (
            lower(operand, operand.width, operand.signed)?,
            bvredxnor(operand.width),
        ),
    };
    let (ocod, cdom) = (operand.cod(), circuit.dom());
    debug_assert!(ocod.len() == 1 && cdom.len() == 1);
    // the operand is read as the circuit reads it, by `cast`, when it is not already
    let circuit = if ocod != cdom {
        cast(ocod, cdom).then(circuit)?
    } else {
        circuit
    };
    if signed {
        operand.then_signed(circuit)
    } else {
        operand.then_unsigned(circuit)
    }
}

/// The value of the binary operator `op` on `left` and `right` in a context of `width`
/// bits, signed when `signed` is, as [`lower`]: the circuit of `op`, after the operands,
/// each read as the circuit reads it, a boolean as a word, or a word as a boolean.
///
/// ```text
/// BinOp                              operands                value
/// ├── + - * / % & | ^ ~^             in the context          a word
/// ├── << <<< >> >>>                  the left one in the     a word
/// │                                  context, the amount
/// │                                  of its own type, its
/// │                                  value unsigned; both
/// │                                  extended to the wider
/// │                                  of the two
/// ├── **                             ✗
/// ├── comparisons                    in the context of both  a boolean
/// │                                  signed when both are
/// └── logical                        of their own types      a boolean, of their booleans
/// ```
fn lower_binary(
    op: BinOp,
    left: &Checked,
    right: &Checked,
    width: usize,
    signed: bool,
) -> Result<Expr, std::string::String> {
    // a comparison or a logical operator writes a boolean, which is unsigned, and so is any
    // context it is in
    #[cfg(debug_assertions)]
    match op {
        BinOp::BvAdd
        | BinOp::BvSub
        | BinOp::BvMul
        | BinOp::BvDiv
        | BinOp::BvRem
        | BinOp::Pow
        | BinOp::BvAnd
        | BinOp::BvOr
        | BinOp::BvXor
        | BinOp::BvXnor
        | BinOp::BvShl
        | BinOp::BvLshr
        | BinOp::BvAshr => {}
        BinOp::Eq
        | BinOp::Distinct
        | BinOp::WildcardEq
        | BinOp::WildcardNe
        | BinOp::BvLt
        | BinOp::BvLe
        | BinOp::BvGt
        | BinOp::BvGe
        | BinOp::And
        | BinOp::Or
        | BinOp::Implies
        | BinOp::Iff => assert!(!signed, "{:?} in a signed context", op),
    }
    // the word operators extend their operands to the context, and so does a shift its left
    // operand, reading the amount of its own type, its value unsigned; a comparison extends
    // its operands to the wider of the two, signed when both are; a logical operator reads
    // them of their own types
    #[rustfmt::skip]
    let (left, right, circuit) = match op {
        BinOp::BvAdd => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvadd(width),
        ),
        BinOp::BvSub => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvsub(width),
        ),
        BinOp::BvMul => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvmul(width),
        ),
        // signed division truncates towards zero, and the remainder takes the sign of the
        // dividend; division by zero gives `x`, of which SMT-LIB's result is one value
        BinOp::BvDiv if signed => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvsdiv(width),
        ),
        BinOp::BvDiv => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvudiv(width),
        ),
        BinOp::BvRem if signed => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvsrem(width),
        ),
        BinOp::BvRem => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvurem(width),
        ),
        BinOp::BvAnd => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvand(width),
        ),
        BinOp::BvOr => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvor(width),
        ),
        BinOp::BvXor => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvxor(width),
        ),
        BinOp::BvXnor => (
            lower(left, width, signed)?,
            lower(right, width, signed)?,
            bvxnor(width),
        ),
        // a shift reads its left operand in the context, and the amount of its own type, its
        // value unsigned; it writes a word of the context; `>>>` shifts in the sign in a signed
        // context, and zeros otherwise
        BinOp::BvShl => (
            lower(left, width, signed)?,
            lower(right, right.width, right.signed)?,
            bvshl(width, right.width, width),
        ),
        BinOp::BvLshr => (
            lower(left, width, signed)?,
            lower(right, right.width, right.signed)?,
            bvlshr(width, right.width, width),
        ),
        BinOp::BvAshr if signed => (
            lower(left, width, signed)?,
            lower(right, right.width, right.signed)?,
            bvashr(width, right.width, width),
        ),
        BinOp::BvAshr => (
            lower(left, width, signed)?,
            lower(right, right.width, right.signed)?,
            bvlshr(width, right.width, width),
        ),
        // synthesis takes constant operands, or a base of 2, a shift; SMT-LIB has no power
        BinOp::Pow => todo!(),
        BinOp::Eq => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bveq(max(left.width, right.width)),
        ),
        BinOp::Distinct => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvne(max(left.width, right.width)),
        ),
        // the `x`, `z`, and `?` bits of a constant right operand match any bit: a
        // comparison of both operands masked by the literal, `(a & m) == (b & m)`
        BinOp::WildcardEq | BinOp::WildcardNe => todo!(),
        // order as signed when both operands are
        BinOp::BvLt if left.signed && right.signed => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvslt(max(left.width, right.width)),
        ),
        BinOp::BvLt => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvult(max(left.width, right.width)),
        ),
        BinOp::BvLe if left.signed && right.signed => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvsle(max(left.width, right.width)),
        ),
        BinOp::BvLe => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvule(max(left.width, right.width)),
        ),
        BinOp::BvGt if left.signed && right.signed => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvsgt(max(left.width, right.width)),
        ),
        BinOp::BvGt => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvugt(max(left.width, right.width)),
        ),
        BinOp::BvGe if left.signed && right.signed => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvsge(max(left.width, right.width)),
        ),
        BinOp::BvGe => (
            lower(left, max(left.width, right.width), left.signed && right.signed)?,
            lower(right, max(left.width, right.width), left.signed && right.signed)?,
            bvuge(max(left.width, right.width)),
        ),
        BinOp::And => (
            lower(left, left.width, left.signed)?,
            lower(right, right.width, right.signed)?,
            and(),
        ),
        BinOp::Or => (
            lower(left, left.width, left.signed)?,
            lower(right, right.width, right.signed)?,
            or(),
        ),
        BinOp::Implies => (
            lower(left, left.width, left.signed)?,
            lower(right, right.width, right.signed)?,
            implies(),
        ),
        BinOp::Iff => (
            lower(left, left.width, left.signed)?,
            lower(right, right.width, right.signed)?,
            iff(),
        ),
    };
    let args = left * right;
    let (acod, cdom) = (args.cod(), circuit.dom());
    debug_assert!(acod.len() == 2 && cdom.len() == 2);
    // each operand is read as the circuit reads it, by `cast`, when it is not already
    let circuit = if acod != cdom {
        cast(acod, cdom).then(circuit)?
    } else {
        circuit
    };
    if signed {
        args.then_signed(circuit)
    } else {
        args.then_unsigned(circuit)
    }
}

/// The value of the choice `condition ? left : right` in a context of `width` bits, signed
/// when `signed` is, as [`lower`]: the condition, of its own type, read as a boolean, and
/// the branches in the context, chosen between.
fn lower_cond(
    condition: &Checked,
    left: &Checked,
    right: &Checked,
    width: usize,
    signed: bool,
) -> Result<Expr, std::string::String> {
    let args = lower(condition, condition.width, condition.signed)?
        * lower(left, width, signed)?
        * lower(right, width, signed)?;
    let circuit = bvite(width);
    let (acod, cdom) = (args.cod(), circuit.dom());
    debug_assert!(acod.len() == 3 && cdom.len() == 3);
    // the condition is read as a boolean, and the branches as words, by `cast`, when they
    // are not already
    let circuit = if acod != cdom {
        cast(acod, cdom).then(circuit)?
    } else {
        circuit
    };
    if signed {
        args.then_signed(circuit)
    } else {
        args.then_unsigned(circuit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scope::Visibility;

    #[test]
    fn circuits_read_a_word_and_write_a_word_or_a_boolean() {
        for width in [1, 2, 3, 5, 8, 13, 32, 64] {
            let w = Word::scalar(width).unwrap();
            for circuit in [bvneg(width), bvnot(width)] {
                assert_eq!(circuit.dom(), base::mono![w.into()]);
                assert_eq!(circuit.cod(), base::mono![w.into()]);
            }
            let reductions = [bvredand, bvrednand, bvredor, bvrednor, bvredxor, bvredxnor];
            for circuit in reductions.map(|reduction| reduction(width)) {
                assert_eq!(circuit.dom(), base::mono![w.into()]);
                assert_eq!(circuit.cod(), base::mono![bool::Bool::SCALAR.into()]);
            }
        }
    }

    #[test]
    fn types_follow_the_sizing_of_verilog() {
        let source = "module m;
            assign y = a + b;
            assign y = a + c;
            assign y = {a, c};
            assign y = a == b;
            assign y = a << c;
            assign y = a + 1;
            assign y = 4'sd3 + 2'sd1;
            assign y = |a;
            assign y = -c;
            assign y = c ? a : b;
            assign y = (a + c);
            assign y = 'h3;
            assign y = s + s;
            assign y = s + a;
            assign y = s >>> c;
            assign y = ((s / s) / s) + a;
        endmodule";
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        for (name, width, signed) in [
            ("a", 8, false),
            ("b", 8, false),
            ("c", 4, false),
            ("s", 8, true),
        ] {
            let var = Var::new(Word::scalar(width).unwrap().into());
            local
                .insert(
                    name,
                    Entry::Var(
                        var,
                        Attr {
                            signed,
                            visibility: Visibility::Prvt,
                            init: None,
                        },
                    ),
                )
                .unwrap();
        }
        let expected = [
            (8, false),
            (8, false),
            (12, false),
            (1, false),
            (8, false),
            (32, false),
            (4, true),
            (1, false),
            (4, false),
            (8, false),
            (8, false),
            (32, false),
            (8, true),
            (8, false),
            (8, true),
            (8, false),
        ];
        let tree = &trees[0];
        let mut found = Vec::new();
        let mut trees = Vec::new();
        for node in tree {
            let sv_parser::RefNode::NetAssignment(assignment) = node else {
                continue;
            };
            let (_, _, expression) = &assignment.nodes;
            let checked = checked(&global, &local, tree, expression).unwrap();
            found.push((checked.width, checked.signed));
            trees.push(checked);
        }
        assert_eq!(found, expected);
        // the parentheses leave no node, and the divisions keep their own signed type,
        // which the context of the unsigned sum overrides in the second pass
        let Kind::Binary(BinOp::BvAdd, quotient, a) = &trees[15].kind else {
            panic!("expected a sum, got {:?}", trees[15].kind)
        };
        assert!(matches!(a.kind, Kind::Var(_)));
        let Kind::Binary(BinOp::BvDiv, inner, _) = &quotient.kind else {
            panic!("expected a division, got {:?}", quotient.kind)
        };
        assert!(matches!(inner.kind, Kind::Binary(BinOp::BvDiv, _, _)));
        assert!(quotient.signed && inner.signed);
    }

    /// The value of each expression in a context of its own type: a word of its own width,
    /// or a boolean for a negation, a reduction, a comparison, or a logical operator.
    #[test]
    fn values_of_their_own_type_are_words_of_their_width_or_booleans() {
        let source = "module m;
            assign y = a + c;
            assign y = c << a;
            assign y = a == b;
            assign y = |a;
            assign y = !c && a;
            assign y = c ? a : b;
        endmodule";
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        for (name, width) in [("a", 8), ("b", 8), ("c", 4)] {
            let var = Var::new(Word::scalar(width).unwrap().into());
            local
                .insert(
                    name,
                    Entry::Var(
                        var,
                        Attr {
                            signed: false,
                            visibility: Visibility::Prvt,
                            init: None,
                        },
                    ),
                )
                .unwrap();
        }
        let word = |width| Words::from(Word::scalar(width).unwrap());
        let boolean = Words::from(bool::Bool::SCALAR);
        let expected = [word(8), word(4), boolean, boolean, boolean, word(8)];
        let tree = &trees[0];
        let mut found = Vec::new();
        for node in tree {
            let sv_parser::RefNode::NetAssignment(assignment) = node else {
                continue;
            };
            let (_, _, expression) = &assignment.nodes;
            let cod = synth(&global, &local, tree, expression).unwrap().cod();
            assert_eq!(cod.len(), 1);
            found.push(cod[0]);
        }
        assert_eq!(found, expected);
    }

    /// The value of each assignment, in a 16-bit target and in a 4-bit one: the widths of
    /// the variables it awaits, and the width it writes, the target's.
    #[test]
    fn values_extend_to_the_context_and_truncate_to_the_target() {
        let source = "module m;
            assign y = a + b;
            assign y = a + c;
            assign y = a == c;
            assign y = a << c;
            assign y = s >>> c;
            assign y = |a;
            assign y = !a && c;
            assign y = -c;
            assign y = c ? a : b;
            assign y = s < a;
            assign y = '1;
            assign y = c << a;
            assign y = a < b ? a : c;
            assign y = (a < b) == (c != a);
            assign y = !(a < b);
            assign y = a + !b;
        endmodule";
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        for (name, width, signed) in [
            ("a", 8, false),
            ("b", 8, false),
            ("c", 4, false),
            ("s", 8, true),
        ] {
            let var = Var::new(Word::scalar(width).unwrap().into());
            local
                .insert(
                    name,
                    Entry::Var(
                        var,
                        Attr {
                            signed,
                            visibility: Visibility::Prvt,
                            init: None,
                        },
                    ),
                )
                .unwrap();
        }
        let expected: [&[usize]; 16] = [
            &[8, 8],
            &[8, 4],
            &[8, 4],
            &[8, 4],
            &[8, 4],
            &[8],
            &[8, 4],
            &[4],
            &[4, 8, 8],
            &[8, 8],
            &[],
            &[4, 8],
            &[8, 8, 8, 4],
            &[8, 8, 4, 8],
            &[8, 8],
            &[8, 8],
        ];
        let tree = &trees[0];
        let mut found = Vec::new();
        for node in tree {
            let sv_parser::RefNode::NetAssignment(assignment) = node else {
                continue;
            };
            let (_, _, expression) = &assignment.nodes;
            for target in [16, 4] {
                let value = synth_into(&global, &local, tree, expression, target).unwrap();
                let word = Word::scalar(target).unwrap();
                assert_eq!(value.cod(), base::mono![word.into()]);
                if target == 16 {
                    found.push(value.dom().into_iter().map(width).collect::<Vec<_>>());
                }
            }
        }
        assert_eq!(found, expected);
    }

    /// The checked trees of the right-hand sides of the `assign`s of `source`, which
    /// declares no names.
    fn checked_assigns(source: &str) -> Vec<Result<Checked, std::string::String>> {
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let local = Local { frames: vec![] };
        let mut found = Vec::new();
        for node in &trees[0] {
            if let sv_parser::RefNode::NetAssignment(assignment) = node {
                found.push(checked(&global, &local, &trees[0], &assignment.nodes.2));
            }
        }
        found
    }

    #[test]
    fn numbers_are_read_in_their_base_and_cut_to_their_own_width() {
        let source = "module m;
            assign y = 8'hff;
            assign y = 4'sd3;
            assign y = 'b1010;
            assign y = 3;
            assign y = 1_000;
            assign y = 6'o77;
            assign y = 8'd255;
            assign y = 4'hff;
            assign y = 64'hffff_ffff_ffff_ffff;
        endmodule";
        let expected = [
            (255, 8, false),
            (3, 4, true),
            (10, 32, false),
            (3, 32, true),
            (1000, 32, true),
            (63, 6, false),
            (255, 8, false),
            (15, 4, false),
            (u64::MAX, 64, false),
        ];
        let found: Vec<_> = checked_assigns(source)
            .into_iter()
            .map(|checked| {
                let checked = checked.unwrap();
                let Kind::Num(value) = checked.kind else {
                    panic!("expected a number, got {:?}", checked.kind)
                };
                (value, checked.width, checked.signed)
            })
            .collect();
        assert_eq!(found, expected);
    }

    #[test]
    fn numbers_with_x_or_z_or_too_many_bits_are_rejected() {
        let source = "module m;
            assign y = 8'hxx;
            assign y = 4'b10z1;
            assign y = 8'dx;
            assign y = 'h1_0000_0000;
            assign y = 96'h0;
        endmodule";
        let expected = [
            "x or z",
            "x or z",
            "x or z",
            "does not fit in 32 bits",
            "wider than 64",
        ];
        let found = checked_assigns(source);
        assert_eq!(found.len(), expected.len());
        for (checked, expected) in found.into_iter().zip(expected) {
            let err = checked.err().unwrap();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn constants_extend_by_their_sign_only_in_a_signed_context() {
        // -2 of 4 bits, and the parameter -1, of 32 bits
        assert_eq!(extend(0b1110, 4, 8, true), 0b1111_1110);
        assert_eq!(extend(0b1110, 4, 8, false), 0b0000_1110);
        assert_eq!(extend(0xffff_ffff, 32, 64, false), 0x0000_0000_ffff_ffff);
        assert_eq!(extend(0xffff_ffff, 32, 64, true), u64::MAX);
        assert_eq!(extend(0b0110, 4, 8, true), 0b0000_0110);
    }
}
