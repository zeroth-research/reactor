//! Expressions: their values, signed or unsigned words, elaborated from the syntax tree,
//! and the circuits that cast, extend, and reduce words.

use crate::scope::{Global, Local};
use crate::{BV, Var, Words};
use base::mono::{Boundary, Mono};
use dataflow::tape::StringDiagram;
use sv_parser::{
    ConditionalExpression, Expression, ExpressionBinary, ExpressionUnary, Primary, SyntaxTree,
};
use theory::bool;
use theory::word::{self, Add, And, Mul, Or, Shl, Sub, Word, Xnor, Xor, signed, unsigned};

/// The value of an expression of a design: the diagram from the values it awaits to
/// its value, a word, and its signedness, which Verilog determines from the operands
/// alone, and which decides how the operands extend, compare, divide, and shift right.
#[derive(Clone, Debug)]
pub enum Expr {
    Signed(StringDiagram<Words, BV>),
    Unsigned(StringDiagram<Words, BV>),
}

impl Expr {
    /// The signed value of the word operation `op` applied to the values `args`, each cast
    /// to the sort `op` reads, as [`cast`]; fails unless `args`, once cast, are what `op`
    /// reads; `op` must write a word, which debug builds check.
    pub fn signed(
        op: impl Into<theory::word::BV<theory::torch::Tensor>>,
        args: StringDiagram<Words, BV>,
    ) -> Result<Self, String> {
        let op = StringDiagram::operation(BV::Word(op.into()));
        debug_assert!(matches!(op.cod().as_slice(), [Words::Word(_)]));
        if args.cod() == op.dom() {
            Ok(Expr::Signed(args.then(op)?))
        } else {
            let cast = cast(args.cod(), op.dom());
            Ok(Expr::Signed(args.then(cast)?.then(op)?))
        }
    }

    /// The unsigned value of the word operation `op` applied to the values `args`, each
    /// cast to the sort `op` reads, as [`cast`]; fails unless `args`, once cast, are what
    /// `op` reads; `op` must write a word, which debug builds check.
    pub fn unsigned(
        op: impl Into<theory::word::BV<theory::torch::Tensor>>,
        args: StringDiagram<Words, BV>,
    ) -> Result<Self, String> {
        let op = StringDiagram::operation(BV::Word(op.into()));
        debug_assert!(matches!(op.cod().as_slice(), [Words::Word(_)]));
        if args.cod() == op.dom() {
            Ok(Expr::Unsigned(args.then(op)?))
        } else {
            let cast = cast(args.cod(), op.dom());
            Ok(Expr::Unsigned(args.then(cast)?.then(op)?))
        }
    }

    /// The unsigned value of the comparison `op` applied to the values `args`, each cast
    /// to the sort `op` reads, as [`cast`]: the boolean it writes, which stands for the
    /// 1-bit word `1` when it holds and `0` otherwise; fails unless `args`, once cast, are
    /// what `op` reads; `op` must write a boolean, which debug builds check.
    pub fn predicate(
        op: impl Into<theory::word::BV<theory::torch::Tensor>>,
        args: StringDiagram<Words, BV>,
    ) -> Result<Self, String> {
        let op = StringDiagram::operation(BV::Word(op.into()));
        debug_assert!(matches!(op.cod().as_slice(), [Words::Bool(_)]));
        if args.cod() == op.dom() {
            Ok(Expr::Unsigned(args.then(op)?))
        } else {
            let cast = cast(args.cod(), op.dom());
            Ok(Expr::Unsigned(args.then(cast)?.then(op)?))
        }
    }

    /// The unsigned value of the logical operation `op` applied to the values `args`, each
    /// cast to the boolean `op` reads, as [`cast`]: the boolean it writes, which stands for
    /// the 1-bit word `1` when it holds and `0` otherwise, where a word is true when it is
    /// nonzero; fails unless `args`, once cast, are what `op` reads; `op` must write a
    /// boolean, which debug builds check.
    pub fn prop(
        op: impl Into<theory::bool::Prop<theory::torch::Tensor>>,
        args: StringDiagram<Words, BV>,
    ) -> Result<Self, String> {
        let op = StringDiagram::operation(BV::Bool(op.into()));
        debug_assert!(matches!(op.cod().as_slice(), [Words::Bool(_)]));
        if args.cod() == op.dom() {
            Ok(Expr::Unsigned(args.then(op)?))
        } else {
            let cast = cast(args.cod(), op.dom());
            Ok(Expr::Unsigned(args.then(cast)?.then(op)?))
        }
    }
}

/// The diagram from the sorts `from` into the sorts `into`, casting each sort of `from`
/// into the sort of `into` in its position: a boolean read as a word is the word `1` or
/// `0` of that sort, by [`bool_to_word`], a word read as a boolean is true when it is
/// nonzero, by [`word_to_bool`], and a sort read as itself is passed along; the
/// elaboration never casts other sorts, or sorts of other lengths, which debug builds
/// check.
fn cast(from: Mono<Words>, into: Mono<Words>) -> StringDiagram<Words, BV> {
    debug_assert_eq!(from.len(), into.len());
    from.into_iter()
        .zip(into)
        .map(|(sort, read)| match (sort, read) {
            (Words::Bool(_), Words::Word(w)) => bool_to_word(w),
            (Words::Word(w), Words::Bool(_)) => word_to_bool(w),
            (sort, read) => {
                debug_assert_eq!(sort, read, "cannot read {:?} as {:?}", sort, read);
                StringDiagram::identity([sort])
            }
        })
        .product()
}

/// The diagram reading a word of the sort `w` as a boolean of its shape: true when it is
/// nonzero, by `Ne(x, Zero)`.
fn word_to_bool(w: Word) -> StringDiagram<Words, BV> {
    let ne = theory::word::Ne::with_dom([w, w]).expect("a comparison of equal words");
    (StringDiagram::identity([w.into()]) * zero([w]))
        .then(StringDiagram::operation(BV::Word(ne.into())))
        .expect("the word and its zero, compared")
}

/// The diagram reading a boolean of the shape of `w` as a word of the sort `w`: `1` when it
/// is true and `0` otherwise, the 1-bit word `Ite(c, Ones, Zero)` zero-extended to the
/// width of `w`, as Verilog reads a 1-bit unsigned value as a wider word.
fn bool_to_word(w: Word) -> StringDiagram<Words, BV> {
    let b = theory::bool::Bool::new(w.shape()).expect("a boolean of the shape of a word");
    let bit = Word::new(1, w.shape()).expect("a 1-bit word of the shape of a word");
    let ite = theory::word::Ite::with_dom([b.into(), bit.into(), bit.into()])
        .expect("a choice between words of the shape of the boolean");
    let choice = (StringDiagram::identity([b.into()]) * ones([bit]) * zero([bit]))
        .then(StringDiagram::operation(BV::Word(ite.into())))
        .expect("the boolean, one, and zero, chosen between");
    if w.width() > 1 {
        let extend = zero_extend(w.width() - 1, [bit]);
        choice.then(extend).expect("the bit, zero-extended")
    } else {
        choice
    }
}

/// The diagram of the word of the sort `w` whose bits are all zeros, reading nothing.
fn zero(w: [Word; 1]) -> StringDiagram<Words, BV> {
    let zero = theory::word::Zero::with_cod(w).expect("the zero of any word");
    StringDiagram::operation(BV::Word(zero.into()))
}

/// The diagram of the word of the sort `w` whose bits are all ones, reading nothing.
fn ones(w: [Word; 1]) -> StringDiagram<Words, BV> {
    let ones = theory::word::Ones::with_cod(w).expect("the ones of any word");
    StringDiagram::operation(BV::Word(ones.into()))
}

/// The diagram of the zero extension of a word of the sort `w` by `i` bits, which reads
/// it as unsigned, `unsigned::Extend(i)`.
fn zero_extend(i: usize, w: [Word; 1]) -> StringDiagram<Words, BV> {
    let extend = theory::word::unsigned::Extend::with_dom(i, w).expect("a zero extension");
    StringDiagram::operation(BV::Word(extend.into()))
}

/// The diagram of the bits `i` down to `j` of a word of the sort `w`, `Extract(i, j)`; it
/// requires `j ≤ i` below the width of `w`.
fn extract(i: usize, j: usize, w: [Word; 1]) -> StringDiagram<Words, BV> {
    let extract = theory::word::Extract::with_dom(i, j, w).expect("bits within a word");
    StringDiagram::operation(BV::Word(extract.into()))
}

/// The value of the expression `expression`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`: the variables it
/// awaits, and the block from their values to its value.
///
/// ```text
/// Expression
/// ├── Primary                        a, 8'hff, {a, b}, (a + b)      → primary
/// ├── Unary  (UnaryOperator, attributes, Primary)
/// │          ~a, !a, -a, &a, |a, ^a                                 → expression_unary
/// ├── Binary  (Expression, BinaryOperator, attributes, Expression)
/// │           a & b, a + b, a == b, a < b, a << 2, a && b           → expression_binary
/// ├── ConditionalExpression          s ? a : b                      → conditional_expression
/// ├── InsideExpression               a inside {1, [2:3]}            ✗
/// ├── IncOrDecExpression             i++                            ✗
/// ├── OperatorAssignment             (a += 1)                       ✗
/// └── TaggedUnionExpression          tagged Valid 3                 ✗
/// ```
pub(crate) fn expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<(Vec<Var>, Expr), String> {
    todo!()
}

/// The value of the unary expression `unary`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as
/// [`expression`].
///
/// ```text
/// ExpressionUnary  (UnaryOperator, attributes, Primary)
/// ├── UnaryOperator
/// │   ├── + - ~ !                    -a, !a
/// │   ├── & ~& | ~|                  &a
/// │   └── ^ ~^ ^~                    ^a                             ✗
/// └── Primary                                                       → primary
/// ```
fn expression_unary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    unary: &ExpressionUnary,
) -> Result<(Vec<Var>, Expr), String> {
    // the attributes are hints to tools
    let (operator, _attributes, operand) = &unary.nodes;
    let (vars, operand) = primary(global, local, tree, operand)?;
    let signed = matches!(operand, Expr::Signed(_));
    let (Expr::Signed(d) | Expr::Unsigned(d)) = operand;
    let dom = d.cod().try_into()?;
    let domdom = (d.cod() * d.cod()).try_into()?;
    let value = match tree.get_str_trim(operator) {
        Some("+") if signed => Expr::Signed(d),
        Some("+") => Expr::Unsigned(d),
        Some("-") if signed => Expr::signed(word::Neg::with_dom(dom)?, d)?,
        Some("-") => Expr::unsigned(word::Neg::with_dom(dom)?, d)?,
        Some("~") if signed => Expr::signed(word::Not::with_dom(dom)?, d)?,
        Some("~") => Expr::unsigned(word::Not::with_dom(dom)?, d)?,
        // whether the word is zero, by its truth `Ne(x, Zero)`
        Some("!") => Expr::prop(bool::Not::with_dom([bool::Bool::SCALAR])?, d)?,
        // whether every bit is set, or some is, or not
        Some("&") => Expr::predicate(word::Eq::with_dom(domdom)?, d * ones(dom))?,
        Some("~&") => Expr::predicate(word::Ne::with_dom(domdom)?, d * ones(dom))?,
        Some("|") => Expr::predicate(word::Ne::with_dom(domdom)?, d * zero(dom))?,
        Some("~|") => Expr::predicate(word::Eq::with_dom(domdom)?, d * zero(dom))?,
        // whether an odd number of bits is set, or not: the parity, a boolean
        Some("^") => Expr::Unsigned(d.then(redxor(dom))?),
        Some("~^" | "^~") => Expr::Unsigned(d.then(redxnor(dom))?),
        symbol => unreachable!("{:?} is not a unary operator", symbol),
    };
    Ok((vars, value))
}

/// The diagram of the parity of the bits of a word of the sort `w`: the boolean, of its
/// shape, that holds when an odd number of them are set. A single bit holds when it is
/// set, as [`word_to_bool`]; a wider word folds in halves, the high half `Xor` the low
/// one, zero-extended to the width of the high one when the width is odd, into a word of
/// the same parity and half the width. That is `3 log₂ n` operations at most, rather than
/// the `n - 1` of a chain over the bits, which solvers bit-blast alike.
fn redxor(w: [Word; 1]) -> StringDiagram<Words, BV> {
    let [w] = w;
    let (n, k) = (w.width(), w.width() / 2);
    if n == 1 {
        return word_to_bool(w);
    }
    let high = Word::new(n - k, w.shape()).expect("the high half of a word");
    let low = Word::new(k, w.shape()).expect("the low half of a word");
    let hi = extract(n - 1, k, [w]);
    let lo = if n % 2 == 0 {
        extract(k - 1, 0, [w])
    } else {
        let extend = zero_extend(1, [low]);
        extract(k - 1, 0, [w]).then(extend).expect("the low half")
    };
    let xor = word::Xor::with_dom([high, high]).expect("an exclusive or of equal words");
    let xor = StringDiagram::operation(BV::Word(xor.into()));
    StringDiagram::copy([w.into()])
        .then(hi * lo)
        .and_then(|halves| halves.then(xor))
        .and_then(|folded| folded.then(redxor([high])))
        .expect("the halves of a word, folded")
}

/// The diagram of the even parity of the bits of a word of the sort `w`: the boolean, of
/// its shape, that holds when an even number of them are set, the negation of
/// [`redxor`].
fn redxnor(w: [Word; 1]) -> StringDiagram<Words, BV> {
    let [word] = w;
    let b = theory::bool::Bool::new(word.shape()).expect("a boolean of the shape of a word");
    let not = theory::bool::Not::with_dom([b]).expect("the negation of any boolean");
    let not = StringDiagram::operation(BV::Bool(not.into()));
    redxor(w).then(not).expect("the parity of a word, negated")
}

/// The value of the binary expression `binary`, in the syntax tree `tree` it belongs
/// to, elaborated in the global scope `global` and the local scope `local`, as
/// [`expression`].
///
/// ```text
/// ExpressionBinary  (Expression, BinaryOperator, attributes, Expression)
/// ├── Expression                                                    → expression
/// ├── BinaryOperator
/// │   ├── + - *                      a + b
/// │   ├── & | ^ ~^ ^~                a & b
/// │   ├── == != < <= > >=            a < b
/// │   ├── << <<< >> >>>              a << 2
/// │   ├── && || -> <->               a && b
/// │   ├── / %                        a / b
/// │   ├── === !==                    a === b
/// │   ├── ==? !=?                    a ==? 4'b1x0x                  ✗
/// │   └── **                         a ** 2                         ✗
/// └── Expression                                                    → expression
/// ```
fn expression_binary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    binary: &ExpressionBinary,
) -> Result<(Vec<Var>, Expr), String> {
    // the attributes are hints to tools
    let (left, operator, _attributes, right) = &binary.nodes;
    let (mut vars, left) = expression(global, local, tree, left)?;
    let (right_vars, right) = expression(global, local, tree, right)?;
    vars.extend(right_vars);
    let left_signed = matches!(left, Expr::Signed(_));
    let both_signed = left_signed && matches!(right, Expr::Signed(_));
    let (Expr::Signed(left) | Expr::Unsigned(left)) = left;
    let (Expr::Signed(right) | Expr::Unsigned(right)) = right;
    let dom = left.cod() * right.cod();
    let args = left * right;
    // a word operator or a comparison fails on operands of different sorts, where
    // Verilog would extend the narrower one
    let value = match tree.get_str_trim(operator) {
        Some("+") if both_signed => Expr::signed(Add::with_dom(dom.try_into()?)?, args)?,
        Some("+") => Expr::unsigned(Add::with_dom(dom.try_into()?)?, args)?,
        Some("-") if both_signed => Expr::signed(Sub::with_dom(dom.try_into()?)?, args)?,
        Some("-") => Expr::unsigned(Sub::with_dom(dom.try_into()?)?, args)?,
        Some("*") if both_signed => Expr::signed(Mul::with_dom(dom.try_into()?)?, args)?,
        Some("*") => Expr::unsigned(Mul::with_dom(dom.try_into()?)?, args)?,
        // signed division truncates towards zero, and the remainder takes the sign of
        // the dividend; division by zero gives `x`, of which SMT-LIB's result is one value
        Some("/") if both_signed => Expr::signed(signed::Div::with_dom(dom.try_into()?)?, args)?,
        Some("/") => Expr::unsigned(unsigned::Div::with_dom(dom.try_into()?)?, args)?,
        Some("%") if both_signed => Expr::signed(signed::Rem::with_dom(dom.try_into()?)?, args)?,
        Some("%") => Expr::unsigned(unsigned::Rem::with_dom(dom.try_into()?)?, args)?,
        // synthesis takes constant operands, or a base of 2, a shift; SMT-LIB has no power
        Some("**") => todo!(),
        Some("&") if both_signed => Expr::signed(And::with_dom(dom.try_into()?)?, args)?,
        Some("&") => Expr::unsigned(And::with_dom(dom.try_into()?)?, args)?,
        Some("|") if both_signed => Expr::signed(Or::with_dom(dom.try_into()?)?, args)?,
        Some("|") => Expr::unsigned(Or::with_dom(dom.try_into()?)?, args)?,
        Some("^") if both_signed => Expr::signed(Xor::with_dom(dom.try_into()?)?, args)?,
        Some("^") => Expr::unsigned(Xor::with_dom(dom.try_into()?)?, args)?,
        Some("~^" | "^~") if both_signed => Expr::signed(Xnor::with_dom(dom.try_into()?)?, args)?,
        Some("~^" | "^~") => Expr::unsigned(Xnor::with_dom(dom.try_into()?)?, args)?,
        Some("<<" | "<<<") if left_signed => Expr::signed(Shl::with_dom(dom.try_into()?)?, args)?,
        Some("<<" | "<<<") => Expr::unsigned(Shl::with_dom(dom.try_into()?)?, args)?,
        Some(">>") if left_signed => Expr::signed(unsigned::Shr::with_dom(dom.try_into()?)?, args)?,
        Some(">>") => Expr::unsigned(unsigned::Shr::with_dom(dom.try_into()?)?, args)?,
        // shifts in the sign of a signed operand, and zeros of an unsigned one
        Some(">>>") if left_signed => Expr::signed(signed::Shr::with_dom(dom.try_into()?)?, args)?,
        Some(">>>") => Expr::unsigned(unsigned::Shr::with_dom(dom.try_into()?)?, args)?,
        Some("==") => Expr::predicate(word::Eq::with_dom(dom.try_into()?)?, args)?,
        Some("!=") => Expr::predicate(word::Ne::with_dom(dom.try_into()?)?, args)?,
        // the `x`, `z`, and `?` bits of a constant right operand match any bit: a
        // comparison of both operands masked by the literal, `(a & m) == (b & m)`
        Some("==?" | "!=?") => todo!(),
        // the `x` and `z` bits compare as values, and words have none
        Some("===") => Expr::predicate(word::Eq::with_dom(dom.try_into()?)?, args)?,
        Some("!==") => Expr::predicate(word::Ne::with_dom(dom.try_into()?)?, args)?,
        // order as signed when both operands are
        Some("<") if both_signed => Expr::predicate(signed::Lt::with_dom(dom.try_into()?)?, args)?,
        Some("<") => Expr::predicate(unsigned::Lt::with_dom(dom.try_into()?)?, args)?,
        Some("<=") if both_signed => Expr::predicate(signed::Le::with_dom(dom.try_into()?)?, args)?,
        Some("<=") => Expr::predicate(unsigned::Le::with_dom(dom.try_into()?)?, args)?,
        Some(">") if both_signed => Expr::predicate(signed::Gt::with_dom(dom.try_into()?)?, args)?,
        Some(">") => Expr::predicate(unsigned::Gt::with_dom(dom.try_into()?)?, args)?,
        Some(">=") if both_signed => Expr::predicate(signed::Ge::with_dom(dom.try_into()?)?, args)?,
        Some(">=") => Expr::predicate(unsigned::Ge::with_dom(dom.try_into()?)?, args)?,
        // read each operand as a boolean, whether it is nonzero
        Some("&&") => Expr::prop(bool::And::with_dom([bool::Bool::SCALAR; 2])?, args)?,
        Some("||") => Expr::prop(bool::Or::with_dom([bool::Bool::SCALAR; 2])?, args)?,
        Some("->") => Expr::prop(bool::Implies::with_dom([bool::Bool::SCALAR; 2])?, args)?,
        Some("<->") => Expr::prop(bool::Eq::with_dom([bool::Bool::SCALAR; 2])?, args)?,
        _ => unreachable!("{:?} is not a binary operator", tree.get_str_trim(operator)),
    };
    Ok((vars, value))
}

/// The value of the conditional expression `conditional`, in the syntax tree `tree` it
/// belongs to, elaborated in the global scope `global` and the local scope `local`, as
/// [`expression`].
///
/// ```text
/// ConditionalExpression  (CondPredicate, ?, attributes, Expression, :, Expression)
/// ├── CondPredicate
/// │   └── List<&&&, ExpressionOrCondPattern>
/// │       ├── Expression             s ? a : b                      → expression
/// │       ├── CondPattern            s matches 1 ? a : b            ✗
/// │       └── more than one          s &&& t ? a : b                ✗
/// ├── Expression                     a                              → expression
/// └── Expression                     b                              → expression
/// ```
fn conditional_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    conditional: &ConditionalExpression,
) -> Result<(Vec<Var>, Expr), String> {
    todo!()
}

/// The value of the primary `primary`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as
/// [`expression`].
///
/// ```text
/// Primary
/// ├── PrimaryLiteral
/// │   ├── Number                     8'hff, 3, 4'b10x1
/// │   ├── UnbasedUnsizedLiteral      '0, '1
/// │   ├── StringLiteral              "ab"                            ✗
/// │   └── TimeLiteral                1ns                             not RTL
/// ├── Hierarchical  (Option<package or class scope>, HierarchicalIdentifier, Select)
/// │                 a
/// │                 a[3], a[7:4], a[i+:4]                            ✗
/// │                 p::a, top.u.a                                    ✗
/// ├── Concatenation                  {a, b}
/// ├── MultipleConcatenation          {4{a}}
/// ├── MintypmaxExpression            (a + b)
/// │                                  (1:2:3)                         not RTL
/// ├── FunctionSubroutineCall         f(a), $clog2(N), $signed(a)     ✗
/// ├── Cast                           8'(a), signed'(a)               ✗
/// ├── AssignmentPatternExpression    '{a, b}                         ✗
/// ├── StreamingConcatenation         {<<{a}}                         ✗
/// ├── EmptyUnpackedArrayConcatenation  {}                            ✗
/// ├── LetExpression                  l(a)                            ✗
/// ├── SequenceMethodCall             s.triggered                     not RTL
/// └── This, Dollar, Null             this, $, null                   not RTL
/// ```
fn primary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    primary: &Primary,
) -> Result<(Vec<Var>, Expr), String> {
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parities_read_a_word_and_write_a_boolean() {
        for width in [1, 2, 3, 5, 8, 13, 32, 64] {
            let w = Word::new(width, [1, 1]).unwrap();
            for parity in [redxor([w]), redxnor([w])] {
                assert_eq!(parity.dom(), base::mono![w.into()]);
                assert_eq!(parity.cod(), base::mono![bool::Bool::SCALAR.into()]);
            }
        }
    }
}
