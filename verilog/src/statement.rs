//! Statements: the bodies of procedural blocks, elaborated into tapes.

use crate::expression::{Expr, synth_bool, synth_word};
use crate::scope::{Global, Local};
use crate::{BV, Step, Var, Words, event, rejected, variable_lvalue};
use base::mono::{Boundary, Mono};
use std::collections::BTreeSet;
use sv_parser::{
    BlockItemDeclaration, BlockingAssignment, CondPredicate, ConditionalStatement,
    ExpressionOrCondPattern, NonblockingAssignment, ProceduralTimingControl,
    ProceduralTimingControlStatement, SeqBlock, Statement, StatementItem, StatementOrNull,
    SyntaxTree,
};

/// A string diagram of a design, in this module: a circuit over the sorts and the
/// operations of the design; the strings of `std` are written in full, as
/// `std::string::String`.
type String = dataflow::string::String<Words, BV>;

/// A tape of a design, in this module: its summands are the paths through a procedural
/// block, and its steps [`Step`]s over the sorts and the operations of the design.
pub(crate) type Tape = dataflow::tape::Tape<Words, Step>;

/// The tuple of the sorts of a list of variables, in order, as the side of a tape they are
/// the values of.
trait Dtype {
    fn dtype(&self) -> Mono<Words>;
}

impl Dtype for [Var] {
    fn dtype(&self) -> Mono<Words> {
        self.iter().map(|var| *var.dtype()).collect()
    }
}

/// A statement of a procedural block, elaborated, as an atom of a reactive module: the
/// tape of its paths, from the values of the variables it reads latched or awaits, in any
/// order, to those of the variables it controls, those it writes by nonblocking
/// assignments followed by those it writes by blocking ones, side by side along every
/// path:
///
/// ```text
///            tape
///     input ──────→ nonblocking ⊗ blocking
/// ```
///
/// where each list stands for the tuple of the sorts of its variables, in order.
pub(crate) struct Stmt {
    /// The tape from the values of `input` to those of `nonblocking`, followed by those of
    /// `blocking`.
    pub(crate) tape: Tape,
    /// The variables it reads, one for each input of the tape, in order.
    pub(crate) input: Vec<Var>,
    /// Whether it awaits each variable of `input`, of the same round, rather than reading
    /// it latched, of the round before.
    pub(crate) wait: Vec<bool>,
    /// The variables it writes by nonblocking assignments, at the end of the round, so
    /// that the statements after it still read the values before: the first outputs of
    /// the tape, in order. None is in `blocking`, as no register is written both ways.
    pub(crate) nonblocking: Vec<Var>,
    /// The variables it writes by blocking assignments, at once, so that the statements
    /// after it read the values it writes: the last outputs of the tape, in order.
    pub(crate) blocking: Vec<Var>,
}

impl Stmt {
    /// The blocking assignment of the value `value` to the variable `var`, along one path:
    /// the diagram of the value, from the variables it reads to `var`, which the
    /// statements after it read at once. The value must be of the sort of `var`, which
    /// debug builds check.
    pub(crate) fn lift_blocking(value: Expr, var: Var) -> Self {
        debug_assert_eq!(value.cod(), base::mono![*var.dtype()]);
        let Expr { vars, diagram, .. } = value;
        Stmt {
            tape: Tape::lift(Step::String(diagram)),
            wait: vec![false; vars.len()],
            input: vars,
            nonblocking: vec![],
            blocking: vec![var],
        }
    }

    /// The nonblocking assignment of the value `value` to the variable `var`, along one
    /// path: the diagram of the value, from the variables it reads to `var`, which takes
    /// effect at the end of the round, so that the statements after it read the value
    /// before. The value must be of the sort of `var`, which debug builds check.
    pub(crate) fn lift_nonblocking(value: Expr, var: Var) -> Self {
        debug_assert_eq!(value.cod(), base::mono![*var.dtype()]);
        let Expr { vars, diagram, .. } = value;
        Stmt {
            tape: Tape::lift(Step::String(diagram)),
            wait: vec![false; vars.len()],
            input: vars,
            nonblocking: vec![var],
            blocking: vec![],
        }
    }
}

//============================================================
// Checked
//============================================================

/// A statement checked by the first pass: what it does, with its values and conditions
/// elaborated, and the variables it reads and writes, from the statement alone, before
/// the second pass lowers it onto the values of its block.
#[derive(Clone, Debug)]
struct Checked {
    kind: Kind,
    read: BTreeSet<Var>,        // the variables it reads from before it
    nonblocking: BTreeSet<Var>, // those it writes by nonblocking assignments
    blocking: BTreeSet<Var>,    // those it writes by blocking ones
}

/// What a checked statement does.
#[derive(Clone, Debug)]
enum Kind {
    Null,                                 // ;
    Nonblocking(Var, Expr),               // q <= d, the value sized to q
    Blocking(Var, Expr),                  // y = a & b, the value sized to y
    Seq(Vec<Checked>),                    // begin s; t; end, in order
    If(Expr, Box<Checked>, Box<Checked>), // if (c) s else t, no else as ;
}

/// The statement `statement` of an always block, in the syntax tree `tree` it belongs to,
/// checked in the global scope `global` and the local scope `local`, by the first pass: its
/// values and conditions elaborated, and the variables it reads and writes.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── StatementItem
///     ├── BlockingAssignment         y = a & b                          → checked_blocking_assignment
///     ├── NonblockingAssignment      q <= d                             → checked_nonblocking_assignment
///     ├── SeqBlock                   begin ... end                      → checked_seq_block
///     ├── ConditionalStatement       if (s) y = a; else y = b;          → checked_conditional_statement
///     ├── CaseStatement              case (s) 0: y = a; default: y = b; endcase  ✗
///     ├── LoopStatement              for (int i = 0; i < 4; i++) ...    ✗
///     ├── IncOrDecExpression         i++                                ✗
///     ├── SubroutineCallStatement    f(a), $display(a)                  ✗
///     ├── JumpStatement              break, continue, return            ✗
///     ├── ProceduralTimingControlStatement  @(posedge clk) s            ✗
///     └── ...                        assign, wait, fork, assert, ...    not RTL
/// ```
fn checked(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    statement: &Statement,
) -> Result<Checked, std::string::String> {
    // the label names the statement, and the attributes are hints to tools
    let (_label, _attributes, item) = &statement.nodes;
    match item {
        // `y = a & b`
        StatementItem::BlockingAssignment(assignment) => {
            let (assignment, _) = assignment.as_ref();
            checked_blocking_assignment(global, local, tree, assignment)
        }
        // `q <= d`
        StatementItem::NonblockingAssignment(assignment) => {
            let (assignment, _) = assignment.as_ref();
            checked_nonblocking_assignment(global, local, tree, assignment)
        }
        // `begin ... end`
        StatementItem::SeqBlock(block) => checked_seq_block(global, local, tree, block),
        // `if (s) y = a; else y = b;`
        StatementItem::ConditionalStatement(conditional) => {
            checked_conditional_statement(global, local, tree, conditional)
        }
        // `case (s) 0: y = a; default: y = b; endcase`
        StatementItem::CaseStatement(_) => todo!(),
        // `for (int i = 0; i < 4; i++) ...`
        StatementItem::LoopStatement(_) => todo!(),
        // `i++`
        StatementItem::IncOrDecExpression(_) => todo!(),
        // `f(a)`, `$display(a)`
        StatementItem::SubroutineCallStatement(_) => todo!(),
        // `break`, `continue`, `return`
        StatementItem::JumpStatement(_) => todo!(),
        // `@(posedge clk) s`, an event control within a statement
        StatementItem::ProceduralTimingControlStatement(_) => todo!(),
        // `assign`, `force`, `release`, `wait (e)`, `-> e`, `disable blk`, `fork ... join`,
        // `assert (a)`, `cb.y <= a`, `randsequence`, `randcase`, `expect (p)`
        StatementItem::ProceduralContinuousAssignment(_)
        | StatementItem::WaitStatement(_)
        | StatementItem::EventTrigger(_)
        | StatementItem::DisableStatement(_)
        | StatementItem::ParBlock(_)
        | StatementItem::ProceduralAssertionStatement(_)
        | StatementItem::ClockingDrive(_)
        | StatementItem::RandsequenceStatement(_)
        | StatementItem::RandcaseStatement(_)
        | StatementItem::ExpectPropertyStatement(_) => Err(rejected(tree, item)),
    }
}

/// The blocking assignment `assignment`, in the syntax tree `tree` it belongs to, checked
/// in the global scope `global` and the local scope `local`, as [`checked`]: the value of
/// the expression, truncated or extended to the width of the variable, which it writes.
///
/// ```text
/// BlockingAssignment
/// ├── Variable                       y = #2 a, y = @(e) a               not RTL
/// ├── NonrangeVariable               y = new[4]                         not RTL
/// ├── HierarchicalVariable           y = new                            not RTL
/// └── OperatorAssignment             y = a & b                          → Blocking
///                                    y += a, y <<= 1                    ✗
/// ```
fn checked_blocking_assignment(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    assignment: &BlockingAssignment,
) -> Result<Checked, std::string::String> {
    match assignment {
        BlockingAssignment::OperatorAssignment(assignment) => {
            let (lvalue, operator, expression) = &assignment.nodes;
            match tree.get_str_trim(operator) {
                // `y = a & b`, the value truncated or extended to the width of `y`
                Some("=") => {
                    let signal = variable_lvalue(local, tree, lvalue)?;
                    let value = synth_word(global, local, tree, expression, signal.width())?;
                    Ok(Checked {
                        read: value.vars.iter().copied().collect(),
                        nonblocking: BTreeSet::new(),
                        blocking: BTreeSet::from([signal.var]),
                        kind: Kind::Blocking(signal.var, value),
                    })
                }
                // `y += a`, `y <<= 1`
                _ => todo!(),
            }
        }
        // `y = #2 a`, `y = new[4]`, `y = new`
        BlockingAssignment::Variable(_)
        | BlockingAssignment::NonrangeVariable(_)
        | BlockingAssignment::HierarchicalVariable(_) => Err(rejected(tree, assignment)),
    }
}

/// The nonblocking assignment `assignment`, in the syntax tree `tree` it belongs to,
/// checked in the global scope `global` and the local scope `local`, as [`checked`]: the
/// value of the expression, truncated or extended to the width of the variable, which it
/// writes at the end of the round.
///
/// ```text
/// NonblockingAssignment  (VariableLvalue, <=, Option<DelayOrEventControl>, Expression)
///                                    q <= d                             → Nonblocking
///                                    q <= #1 d, q <= @(e) d             not RTL
/// ```
fn checked_nonblocking_assignment(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    assignment: &NonblockingAssignment,
) -> Result<Checked, std::string::String> {
    let (lvalue, _, control, expression) = &assignment.nodes;
    match control {
        // `q <= d`, the value truncated or extended to the width of `q`
        None => {
            let signal = variable_lvalue(local, tree, lvalue)?;
            let value = synth_word(global, local, tree, expression, signal.width())?;
            Ok(Checked {
                read: value.vars.iter().copied().collect(),
                nonblocking: BTreeSet::from([signal.var]),
                blocking: BTreeSet::new(),
                kind: Kind::Nonblocking(signal.var, value),
            })
        }
        // `q <= #1 d`, `q <= @(e) d`
        Some(_) => Err(rejected(tree, assignment)),
    }
}

/// The conditional statement `conditional`, in the syntax tree `tree` it belongs to,
/// checked in the global scope `global` and the local scope `local`, as [`checked`]: each
/// `else if` the `else` of the one before, and no `else` the null statement. It reads its
/// condition, what its branches read, and the variables a branch writes by nonblocking
/// assignments that the other does not, whose value before it is pending on the other;
/// and writes what its branches write. Fails if a variable is written by blocking
/// assignments on one branch and by nonblocking ones on the other.
///
/// ```text
/// ConditionalStatement  (Option<UniquePriority>, if, (CondPredicate), StatementOrNull,
///                        Vec<(else, if, (CondPredicate), StatementOrNull)>,
///                        Option<(else, StatementOrNull)>)
/// ├── UniquePriority                 unique if, priority if             ✗
/// ├── CondPredicate
/// │   ├── Expression                 if (s)                             → synth_bool
/// │   └── CondPattern, &&&           if (s matches p), if (s &&& t)     ✗
/// ├── StatementOrNull                the branch when it holds           → checked_or_null
/// ├── Vec<(else, if, ...)>           else if (t) ...                    nested
/// └── Option<(else, ...)>            else ..., the null statement if none
/// ```
fn checked_conditional_statement(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    conditional: &ConditionalStatement,
) -> Result<Checked, std::string::String> {
    let (qualifier, _, predicate, body, elses, last) = &conditional.nodes;
    if qualifier.is_some() {
        // `unique if`, `priority if`
        todo!()
    }
    // the condition, a scalar boolean, of the predicate `predicate`
    let condition = |local: &Local, predicate: &sv_parser::Paren<CondPredicate>| {
        let (_, predicate, _) = &predicate.nodes;
        let (list,) = &predicate.nodes;
        let mut items = list.contents().into_iter();
        match (items.next(), items.next()) {
            // `if (s)`
            (Some(ExpressionOrCondPattern::Expression(expression)), None) => {
                synth_bool(global, local, tree, expression)
            }
            // `if (s matches p)`, `if (s &&& t)`
            _ => todo!(),
        }
    };
    // the conditional of `condition`, `then` when it holds, and `otherwise` when it does not
    let conditional = |condition: Expr, then: Checked, otherwise: Checked| {
        let mut read: BTreeSet<Var> = condition.vars.iter().copied().collect();
        read.extend(then.read.iter().chain(&otherwise.read).copied());
        // the value before of a variable pending on one branch only, pending on the other
        read.extend(
            then.nonblocking
                .symmetric_difference(&otherwise.nonblocking)
                .copied(),
        );
        let nonblocking: BTreeSet<Var> = then
            .nonblocking
            .union(&otherwise.nonblocking)
            .copied()
            .collect();
        let blocking: BTreeSet<Var> = then.blocking.union(&otherwise.blocking).copied().collect();
        if let Some(var) = nonblocking.intersection(&blocking).next() {
            return Err(format!(
                "{:?} is assigned by both blocking and nonblocking assignments",
                var
            ));
        }
        Ok(Checked {
            kind: Kind::If(condition, Box::new(then), Box::new(otherwise)),
            read,
            nonblocking,
            blocking,
        })
    };
    // from the last `else` back to the first `if`
    let mut otherwise = match last {
        Some((_, body)) => checked_or_null(global, local, tree, body)?,
        // no `else`, the null statement
        None => Checked {
            kind: Kind::Null,
            read: BTreeSet::new(),
            nonblocking: BTreeSet::new(),
            blocking: BTreeSet::new(),
        },
    };
    for (_, _, predicate, body) in elses.iter().rev() {
        let then = checked_or_null(global, local, tree, body)?;
        otherwise = conditional(condition(local, predicate)?, then, otherwise)?;
    }
    let then = checked_or_null(global, local, tree, body)?;
    conditional(condition(local, predicate)?, then, otherwise)
}

/// The statement or null `body`, in the syntax tree `tree` it belongs to, checked in the
/// global scope `global` and the local scope `local`, as [`checked`]: the null statement
/// reads and writes nothing.
fn checked_or_null(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &StatementOrNull,
) -> Result<Checked, std::string::String> {
    match body {
        // `q <= d`
        StatementOrNull::Statement(body) => checked(global, local, tree, body),
        // `;`, with its attributes, hints to tools
        StatementOrNull::Attribute(_) => Ok(Checked {
            kind: Kind::Null,
            read: BTreeSet::new(),
            nonblocking: BTreeSet::new(),
            blocking: BTreeSet::new(),
        }),
    }
}

/// The sequential block `block`, in the syntax tree `tree` it belongs to, checked in the
/// global scope `global` and the local scope `local`, in a scope of its own, as [`checked`]:
/// its statements in order; it reads what each reads that no statement before it writes by
/// a blocking assignment, and writes what they write. Fails if a variable is written by
/// both blocking and nonblocking assignments.
///
/// ```text
/// SeqBlock  (begin, Option<(:, name)>, Vec<BlockItemDeclaration>, Vec<StatementOrNull>,
///            end, Option<(:, name)>)
/// ├── Option<(:, name)>              begin : blk                        the name, ignored
/// ├── Vec<BlockItemDeclaration>
/// │   ├── Data                       logic t; logic [3:0] t = 0;        ✗
/// │   ├── LocalParameter             localparam N = 2;                  ✗
/// │   ├── Parameter                  parameter N = 2;                   ✗
/// │   └── Let                        let f(x) = x + 1;                  ✗
/// └── Vec<StatementOrNull>           y = a; q <= y;                     → checked_or_null
/// ```
fn checked_seq_block(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    block: &SeqBlock,
) -> Result<Checked, std::string::String> {
    // the name, at either end, names the block for hierarchical references
    let (_, _name, declarations, statements, _, _) = &block.nodes;
    local.push();
    for declaration in declarations {
        match declaration {
            // `logic t;`, `logic [3:0] t = 0;`, `automatic logic t = a;`
            BlockItemDeclaration::Data(_) => todo!(),
            // `localparam N = 2;`
            BlockItemDeclaration::LocalParameter(_) => todo!(),
            // `parameter N = 2;`, a local parameter in a block
            BlockItemDeclaration::Parameter(_) => todo!(),
            // `let f(x) = x + 1;`
            BlockItemDeclaration::Let(_) => todo!(),
        }
    }
    let stmts: Vec<Checked> = (statements.iter())
        .map(|statement| checked_or_null(global, local, tree, statement))
        .collect::<Result<_, _>>()?;
    local.pop()?;
    let mut read = BTreeSet::new();
    let mut nonblocking = BTreeSet::new();
    let mut blocking = BTreeSet::new();
    for stmt in &stmts {
        // what it reads from before the block: what no statement before it writes by a
        // blocking assignment
        read.extend(stmt.read.difference(&blocking).copied());
        nonblocking.extend(stmt.nonblocking.iter().copied());
        blocking.extend(stmt.blocking.iter().copied());
        if let Some(var) = nonblocking.intersection(&blocking).next() {
            return Err(format!(
                "{:?} is assigned by both blocking and nonblocking assignments",
                var
            ));
        }
    }
    Ok(Checked {
        kind: Kind::Seq(stmts),
        read,
        nonblocking,
        blocking,
    })
}

//============================================================
// Lowering
//============================================================

/// The tape of the checked statement `checked` on the values of its block, those of `nblk`
/// followed by those of `blk`, by the second pass: `nblk ⊗ blk → nblk ⊗ blk`, where `nblk`
/// grows, in order, with the variables the statement is the first to write by nonblocking
/// assignments. Every variable the statement reads, or writes by a blocking assignment,
/// must be in `blk`: a blocking assignment replaces the value of its variable in `blk`, a
/// nonblocking one that in `nblk`, and both read `blk`, so that the statements after a
/// nonblocking assignment still read the value before.
///
/// ```text
///                  checked
///     nblk ⊗ blk ───────────→ nblk ⊗ blk
/// ```
fn lower(checked: &Checked, nblk: &mut Vec<Var>, blk: &[Var]) -> Result<Tape, std::string::String> {
    match &checked.kind {
        // `;`
        Kind::Null => Ok(Tape::skip([nblk.dtype() * blk.dtype()])),
        // `q <= d`
        Kind::Nonblocking(var, value) => lower_nonblocking_assignment(*var, value, nblk, blk),
        // `y = a & b`
        Kind::Blocking(var, value) => lower_blocking_assignment(*var, value, nblk, blk),
        // `begin s; t; end`
        Kind::Seq(stmts) => lower_seq_block(stmts, nblk, blk),
        // `if (c) s else t`
        Kind::If(condition, then, otherwise) => {
            lower_conditional_statement(condition, then, otherwise, nblk, blk)
        }
    }
}

/// The tape of the nonblocking assignment of the value `value` to the variable `var` on the
/// values of its block, as [`lower`]: the value, from `blk`, in the place of `var` in
/// `nblk`, where the old one is dropped, or at the end of `nblk` when `var` is new to it,
/// which then grows by `var`.
///
/// ```text
///                  wiring                          id ⊗ value ⊗ id
///     L ⊗ var ⊗ R ⊗ blk ────→ L ⊗ reads ⊗ R ⊗ blk ──────────────→ L ⊗ var ⊗ R ⊗ blk
/// ```
///
/// where `nblk = L ⊗ var ⊗ R`, or `L = nblk` and `R = I` when `var` is new to it.
fn lower_nonblocking_assignment(
    var: Var,
    value: &Expr,
    nblk: &mut Vec<Var>,
    blk: &[Var],
) -> Result<Tape, std::string::String> {
    let n = nblk.len();
    // the positions of `L` and `R` in `nblk`, around that of `var`, or all of `nblk` and
    // none when `var` is new to it
    let p = nblk.iter().position(|v| *v == var);
    let (l, r) = match p {
        Some(p) => (0..p, p + 1..n),
        None => (0..n, n..n),
    };
    // each value of `L`, each read, from the value of its variable in `blk`, after those
    // of `nblk`, then each value of `R` and of `blk`
    let reads = (value.vars.iter()).map(|read| {
        let k = blk.iter().position(|v| v == read);
        n + k.expect("a value in blk for each read")
    });
    let sources = (l.clone())
        .chain(reads)
        .chain(r.clone())
        .chain(n..n + blk.len());
    let wiring = String::wire(nblk.dtype() * blk.dtype(), sources)?;
    let value = String::skip(nblk[l.clone()].dtype())
        * value.diagram.clone()
        * String::skip(nblk[r.clone()].dtype() * blk.dtype());
    if p.is_none() {
        nblk.push(var);
    }
    Ok(Tape::lift(Step::String(wiring.then(value)?)))
}

/// The tape of the blocking assignment of the value `value` to the variable `var` on the
/// values of its block, as [`lower`]: the value, from `blk`, in the place of `var` in
/// `blk`, where the old one is dropped.
///
/// ```text
///                         wiring                                 id ⊗ value ⊗ id
///     nblk ⊗ L ⊗ var ⊗ R ────→ nblk ⊗ L ⊗ reads ⊗ R ──────────────→ nblk ⊗ L ⊗ var ⊗ R
/// ```
///
/// where `blk = L ⊗ var ⊗ R`.
fn lower_blocking_assignment(
    var: Var,
    value: &Expr,
    nblk: &[Var],
    blk: &[Var],
) -> Result<Tape, std::string::String> {
    let n = nblk.len();
    // the positions of `L` and `R` in `blk`, around that of `var`
    let k = (blk.iter().position(|v| *v == var)).expect("a value in blk for the variable");
    let (l, r) = (0..k, k + 1..blk.len());
    // each value of `nblk` and of `L`, each read, from the value of its variable in `blk`,
    // after those of `nblk`, then each value of `R`
    let reads = (value.vars.iter()).map(|read| {
        let j = blk.iter().position(|v| v == read);
        n + j.expect("a value in blk for each read")
    });
    let sources = (0..n)
        .chain(l.clone().map(|j| n + j))
        .chain(reads)
        .chain(r.clone().map(|j| n + j));
    let wiring = String::wire(nblk.dtype() * blk.dtype(), sources)?;
    let value = String::skip(nblk.dtype() * blk[l].dtype())
        * value.diagram.clone()
        * String::skip(blk[r].dtype());
    Ok(Tape::lift(Step::String(wiring.then(value)?)))
}

/// The tape of the conditional statement of the condition `condition`, a scalar boolean,
/// the branch `then` when it holds, and the branch `otherwise` when it does not, on the
/// values of its block, as [`lower`].
fn lower_conditional_statement(
    condition: &Expr,
    then: &Checked,
    otherwise: &Checked,
    nblk: &mut Vec<Var>,
    blk: &[Var],
) -> Result<Tape, std::string::String> {
    // the condition, from the values it reads, then tested: the first summand when it holds,
    // and the second otherwise
    //
    //             condition          test
    //     reads ───────────→ Bool ──────→ I ⊕ I
    let test = Tape::lift(Step::String(condition.diagram.clone()))
        .then(Tape::lift(Step::from(theory::bool::Test)))?;
    // the values of the block, along both summands: all of them, followed by copies of
    // those of `blk` that the condition reads, beside the condition
    //
    //                  wiring                        nblk ⊗ blk ⊗ test
    //     nblk ⊗ blk ──────────→ nblk ⊗ blk ⊗ reads ─────────────────→ nblk ⊗ blk ⊕ nblk ⊗ blk
    let n = nblk.len();
    let values = nblk.dtype() * blk.dtype();
    let reads = (condition.vars.iter()).map(|read| {
        let k = blk.iter().position(|v| v == read);
        n + k.expect("a value in blk for each read")
    });
    let wiring = String::wire(values.clone(), (0..n + blk.len()).chain(reads))?;
    let split = Tape::lift(Step::String(wiring)).then(test.whisker(values, Mono::unit())?)?;
    // each branch, from its own pending values, which it grows
    //
    //                  then                              otherwise
    //     nblk ⊗ blk ──────→ then_nblk ⊗ blk     nblk ⊗ blk ───────────→ otherwise_nblk ⊗ blk
    let mut then_nblk = nblk.clone();
    let then = lower(then, &mut then_nblk, blk)?;
    let mut otherwise_nblk = nblk.clone();
    let otherwise = lower(otherwise, &mut otherwise_nblk, blk)?;
    // the branches after the split, each on its summand
    //
    //                              split                              then ⊕ otherwise
    //     nblk ⊗ blk ──────────→ nblk ⊗ blk ⊕ nblk ⊗ blk ─────────────────→ then_nblk ⊗ blk ⊕ otherwise_nblk ⊗ blk
    let _branches = split.then(then.sum(otherwise))?;
    todo!()
}

/// The tape of the checked statements `stmts` of a sequential block on the values of the
/// block, as [`lower`]: each after the one before, `nblk` growing with each.
fn lower_seq_block(
    stmts: &[Checked],
    nblk: &mut Vec<Var>,
    blk: &[Var],
) -> Result<Tape, std::string::String> {
    let mut tape = Tape::skip([nblk.dtype() * blk.dtype()]);
    for stmt in stmts {
        tape = tape.then(lower(stmt, nblk, blk)?)?;
    }
    Ok(tape)
}

/// The tape of the statement `statement` of an always block, in the syntax tree `tree`
/// it belongs to, elaborated in the global scope `global` and the local scope `local`,
/// the same in every kind of always block: the variables it reads, those it writes, and
/// the tape from the values of the read to those of the written. A variable written on
/// some paths only is read too, and passes through on the others.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── StatementItem
///     ├── BlockingAssignment         y = a & b                          → blocking_assignment
///     ├── SeqBlock                   begin ... end
///     ├── ConditionalStatement       if (s) y = a; else y = b;
///     ├── CaseStatement              case (s) 0: y = a; default: y = b; endcase
///     ├── LoopStatement              for (int i = 0; i < 4; i++) ...    ✗
///     ├── NonblockingAssignment      q <= d                             → nonblocking_assignment
///     ├── IncOrDecExpression         i++                                ✗
///     ├── SubroutineCallStatement    f(a), $display(a)                  ✗
///     ├── JumpStatement              break, continue, return            ✗
///     ├── ProceduralContinuousAssignment  assign, force, release        not RTL
///     ├── ProceduralTimingControlStatement  @(posedge clk) s, #2 s  → procedural_timing_control_statement
///     ├── WaitStatement              wait (e) ...                       not RTL
///     ├── EventTrigger               -> e                               not RTL
///     ├── DisableStatement           disable blk                        not RTL
///     ├── ParBlock                   fork ... join                      not RTL
///     ├── ProceduralAssertionStatement  assert (a)                      not RTL
///     ├── ClockingDrive              cb.y <= a                          not RTL
///     ├── RandsequenceStatement      randsequence ...                   not RTL
///     ├── RandcaseStatement          randcase ...                       not RTL
///     └── ExpectPropertyStatement    expect (p)                         not RTL
/// ```
pub(crate) fn statement(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    statement: &Statement,
) -> Result<Stmt, std::string::String> {
    // the label names the statement, and the attributes are hints to tools
    let (_label, _attributes, item) = &statement.nodes;
    match item {
        // `y = a & b`
        StatementItem::BlockingAssignment(assignment) => {
            let (assignment, _) = assignment.as_ref();
            blocking_assignment(global, local, tree, assignment)
        }
        // `q <= d`
        StatementItem::NonblockingAssignment(assignment) => {
            let (assignment, _) = assignment.as_ref();
            nonblocking_assignment(global, local, tree, assignment)
        }
        // `begin ... end`
        StatementItem::SeqBlock(_) => todo!(),
        // `if (s) y = a; else y = b;`
        StatementItem::ConditionalStatement(_) => todo!(),
        // `case (s) 0: y = a; default: y = b; endcase`
        StatementItem::CaseStatement(_) => todo!(),
        // `for (int i = 0; i < 4; i++) ...`
        StatementItem::LoopStatement(_) => todo!(),
        // `i++`
        StatementItem::IncOrDecExpression(_) => todo!(),
        // `f(a)`, `$display(a)`
        StatementItem::SubroutineCallStatement(_) => todo!(),
        // `break`, `continue`, `return`
        StatementItem::JumpStatement(_) => todo!(),
        StatementItem::ProceduralTimingControlStatement(timed) => {
            procedural_timing_control_statement(global, local, tree, timed)
        }
        // `assign`, `force`, `release`, `wait (e)`, `-> e`, `disable blk`, `fork ... join`,
        // `assert (a)`, `cb.y <= a`, `randsequence`, `randcase`, `expect (p)`
        StatementItem::ProceduralContinuousAssignment(_)
        | StatementItem::WaitStatement(_)
        | StatementItem::EventTrigger(_)
        | StatementItem::DisableStatement(_)
        | StatementItem::ParBlock(_)
        | StatementItem::ProceduralAssertionStatement(_)
        | StatementItem::ClockingDrive(_)
        | StatementItem::RandsequenceStatement(_)
        | StatementItem::RandcaseStatement(_)
        | StatementItem::ExpectPropertyStatement(_) => Err(rejected(tree, item)),
    }
}

/// The tape of the blocking assignment `assignment`, in the syntax tree `tree` it belongs
/// to, elaborated in the global scope `global` and the local scope `local`: the value of the
/// expression, assigned to the variable as a continuous assignment is, truncated or
/// extended to its width, lifted by [`Stmt::lift_blocking`], so that the statements after
/// it read the value it writes.
///
/// ```text
/// BlockingAssignment
/// ├── Variable  (VariableLvalue, =, DelayOrEventControl, Expression)
/// │                                  y = #2 a, y = @(e) a               not RTL
/// ├── NonrangeVariable  (NonrangeVariableLvalue, =, DynamicArrayNew)
/// │                                  y = new[4]                         not RTL
/// ├── HierarchicalVariable  (scope, name, Select, =, ClassNew)
/// │                                  y = new                            not RTL
/// └── OperatorAssignment  (VariableLvalue, AssignmentOperator, Expression)
///                                    y = a & b                          → lift_blocking
///                                    y += a, y <<= 1                    ✗
/// ```
fn blocking_assignment(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    assignment: &BlockingAssignment,
) -> Result<Stmt, std::string::String> {
    match assignment {
        BlockingAssignment::OperatorAssignment(assignment) => {
            let (lvalue, operator, expression) = &assignment.nodes;
            match tree.get_str_trim(operator) {
                // `y = a & b`
                Some("=") => {
                    // the value, truncated or extended to the width of the variable
                    let signal = variable_lvalue(local, tree, lvalue)?;
                    let value = synth_word(global, local, tree, expression, signal.width())?;
                    Ok(Stmt::lift_blocking(value, signal.var))
                }
                // `y += a`, `y <<= 1`
                _ => todo!(),
            }
        }
        // `y = #2 a`, `y = new[4]`, `y = new`
        BlockingAssignment::Variable(_)
        | BlockingAssignment::NonrangeVariable(_)
        | BlockingAssignment::HierarchicalVariable(_) => Err(rejected(tree, assignment)),
    }
}

/// The tape of the nonblocking assignment `assignment`, in the syntax tree `tree` it
/// belongs to, elaborated in the global scope `global` and the local scope `local`: the
/// value of the expression, assigned to the variable as a continuous assignment is,
/// truncated or extended to its width, lifted by [`Stmt::lift_nonblocking`], so that the
/// statements after it read the value before, and the value it writes takes effect at the
/// end of the round.
///
/// ```text
/// NonblockingAssignment  (VariableLvalue, <=, Option<DelayOrEventControl>, Expression)
///                                    q <= d                             → lift_nonblocking
///                                    q <= #1 d, q <= @(e) d             not RTL
/// ```
fn nonblocking_assignment(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    assignment: &NonblockingAssignment,
) -> Result<Stmt, std::string::String> {
    let (lvalue, _, control, expression) = &assignment.nodes;
    match control {
        // `q <= d`
        None => {
            // the value, truncated or extended to the width of the variable
            let signal = variable_lvalue(local, tree, lvalue)?;
            let value = synth_word(global, local, tree, expression, signal.width())?;
            Ok(Stmt::lift_nonblocking(value, signal.var))
        }
        // `q <= #1 d`, `q <= @(e) d`
        Some(_) => Err(rejected(tree, assignment)),
    }
}

/// The tape of the statement or null `body`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as
/// [`statement`]. The null statement reads, awaits, and controls nothing, along one path.
///
/// ```text
/// StatementOrNull
/// ├── Statement                q <= d              → statement
/// └── Attribute  (attributes, ;)  ;                the identity on one path
/// ```
fn statement_or_null(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &StatementOrNull,
) -> Result<Stmt, std::string::String> {
    match body {
        // `q <= d`
        StatementOrNull::Statement(body) => statement(global, local, tree, body),
        // `;`, with its attributes, hints to tools
        StatementOrNull::Attribute(_) => Ok(Stmt {
            tape: Tape::skip([Mono::unit()]),
            input: Vec::new(),
            wait: Vec::new(),
            nonblocking: Vec::new(),
            blocking: Vec::new(),
        }),
    }
}

/// The tape of the statement `timed` under a timing control, in the syntax tree `tree` it
/// belongs to, elaborated in the global scope `global` and the local scope `local`, as
/// [`statement`]: an event control heads an always block, and elsewhere, as in
/// `begin y = a; @(posedge clk) y = b; end`, describes an implicit state machine; a delay
/// is not RTL.
///
/// ```text
/// ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
/// ├── ProceduralTimingControl
/// │   ├── EventControl               @(posedge clk), @a, @*         → event::synth
/// │   ├── DelayControl               #2                             not RTL
/// │   └── CycleDelay                 ##1                            not RTL
/// └── StatementOrNull                s, ;
/// ```
fn procedural_timing_control_statement(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    timed: &ProceduralTimingControlStatement,
) -> Result<Stmt, std::string::String> {
    let (control, body) = &timed.nodes;
    let body = statement_or_null(global, local, tree, body)?;
    // a statement reads, and leaves it to the always block to await
    debug_assert!(body.wait.iter().all(|wait| !wait));
    let event = match control {
        // `@(posedge clk) s`, `@a s`, `@* s`, over what the statement only reads: what it
        // writes changes only as it runs, never as it waits
        ProceduralTimingControl::EventControl(control) => {
            let writes = |var: &Var| body.blocking.contains(var) || body.nonblocking.contains(var);
            let read = (body.input.iter()).filter(|var| !writes(var));
            event::synth(global, local, tree, control, read)?
        }
        // `#2 y = a`, `##1 y = a`
        ProceduralTimingControl::DelayControl(_) | ProceduralTimingControl::CycleDelay(_) => {
            return Err(rejected(tree, timed));
        }
    };
    // an atom never awaits a variable it controls
    for (var, wait) in event.vars().iter().zip(event.wait()) {
        if *wait && (body.blocking.contains(var) || body.nonblocking.contains(var)) {
            return Err(format!("the event awaits controlled variable {:?}", var));
        }
    }
    // the body, when the event happens
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scope::{Entry, Signal, Visibility};
    use base::poly::{Boundary, Poly};
    use theory::word::Word;

    /// Each assignment of `source`, a module, elaborated as a statement in a scope that
    /// declares `vars`, each by its name, width, and role: the variables, by name, and
    /// the statements, in the order of the source.
    #[allow(clippy::type_complexity)]
    fn assignments(
        source: &str,
        vars: impl IntoIterator<Item = (&'static str, usize, Visibility, crate::Declare)>,
    ) -> (
        Vec<(&'static str, Var)>,
        Vec<Result<Stmt, std::string::String>>,
    ) {
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        let mut declared = Vec::new();
        for (name, width, visibility, entry) in vars {
            let var = Var::new(Word::scalar(width).unwrap().into());
            let signal = Signal {
                var,
                signed: false,
                visibility,
            };
            local.insert(name, entry(signal)).unwrap();
            declared.push((name, var));
        }
        let tree = &trees[0];
        let mut stmts = Vec::new();
        for node in tree {
            let sv_parser::RefNode::Statement(stmt) = node else {
                continue;
            };
            let (_, _, item) = &stmt.nodes;
            if matches!(
                item,
                StatementItem::BlockingAssignment(_) | StatementItem::NonblockingAssignment(_)
            ) {
                stmts.push(statement(&global, &mut local, tree, stmt));
            }
        }
        (declared, stmts)
    }

    /// The signals of the tests: the variables `a` and `b` of 8 bits, `y` of 4, and `q` of
    /// 8, which the module controls, the input `i`, which it does not, and the net `w` of
    /// 8 bits, which only continuous assignments write.
    fn vars() -> [(&'static str, usize, Visibility, crate::Declare); 6] {
        // a variable with no initial value
        let variable: crate::Declare = |signal| Entry::Var(signal, None);
        [
            ("a", 8, Visibility::Prvt, variable),
            ("b", 8, Visibility::Prvt, variable),
            ("y", 4, Visibility::Prvt, variable),
            ("q", 8, Visibility::Intf, variable),
            ("i", 8, Visibility::Extl, Entry::Net),
            ("w", 8, Visibility::Prvt, Entry::Net),
        ]
    }

    /// The variable named `name`.
    fn var(declared: &[(&str, Var)], name: &str) -> Var {
        declared.iter().find(|(n, _)| *n == name).unwrap().1
    }

    #[test]
    fn a_blocking_assignment_writes_its_value_at_once_along_one_path() {
        let source = "module m; always_comb y = a & b; endmodule";
        let (declared, stmts) = assignments(source, vars());
        let [Ok(stmt)] = stmts.as_slice() else {
            panic!("one assignment, elaborated: {:?}", stmts.len());
        };
        let (a, b, y) = (
            var(&declared, "a"),
            var(&declared, "b"),
            var(&declared, "y"),
        );
        assert_eq!(
            (&stmt.input, &stmt.wait),
            (&vec![a, b], &vec![false, false])
        );
        assert_eq!((&stmt.blocking, &stmt.nonblocking), (&vec![y], &vec![]));
        // the value of 8 bits, truncated to the 4 of `y`
        let word = |width| Words::from(Word::scalar(width).unwrap());
        assert_eq!(stmt.tape.dom(), Poly::from(base::mono![word(8), word(8)]));
        assert_eq!(stmt.tape.cod(), Poly::from(base::mono![word(4)]));
    }

    #[test]
    fn a_nonblocking_assignment_writes_its_value_at_the_end_of_the_round() {
        let source = "module m; always_ff @(posedge i) q <= a; endmodule";
        let (declared, stmts) = assignments(source, vars());
        let [Ok(stmt)] = stmts.as_slice() else {
            panic!("one assignment, elaborated: {:?}", stmts.len());
        };
        let (a, q) = (var(&declared, "a"), var(&declared, "q"));
        assert_eq!((&stmt.input, &stmt.wait), (&vec![a], &vec![false]));
        assert_eq!((&stmt.blocking, &stmt.nonblocking), (&vec![], &vec![q]));
        let word = Words::from(Word::scalar(8).unwrap());
        assert_eq!(stmt.tape.dom(), Poly::from(base::mono![word]));
        assert_eq!(stmt.tape.cod(), Poly::from(base::mono![word]));
    }

    #[test]
    fn delayed_assignments_are_rejected() {
        let source = "module m;
            always_comb y = #2 a;
            always_ff @(posedge i) q <= #1 a;
        endmodule";
        let (_, stmts) = assignments(source, vars());
        assert_eq!(stmts.len(), 2);
        assert!(stmts.iter().all(Result::is_err));
    }

    #[test]
    fn inputs_are_not_assignable() {
        let source = "module m;
            always_comb i = a;
            always_ff @(posedge a) i <= a;
        endmodule";
        let (_, stmts) = assignments(source, vars());
        assert_eq!(stmts.len(), 2);
        for stmt in stmts {
            let err = stmt.err().unwrap();
            assert!(err.contains("not assignable"), "{err}");
        }
    }

    #[test]
    fn nets_are_not_assigned_procedurally() {
        let source = "module m;
            always_comb w = a;
            always_ff @(posedge i) w <= a;
        endmodule";
        let (_, stmts) = assignments(source, vars());
        assert_eq!(stmts.len(), 2);
        for stmt in stmts {
            let err = stmt.err().unwrap();
            assert!(err.contains("not assignable"), "{err}");
        }
    }

    /// The body of each always block of `source`, a module, under its event control if it
    /// has one, checked by the first pass in a scope that declares `vars`: the variables,
    /// by name, and the checked statements, in the order of the source.
    #[allow(clippy::type_complexity)]
    fn checks(
        source: &str,
        vars: impl IntoIterator<Item = (&'static str, usize, Visibility, crate::Declare)>,
    ) -> (
        Vec<(&'static str, Var)>,
        Vec<Result<Checked, std::string::String>>,
    ) {
        let defines = std::collections::HashMap::new();
        let includes: [std::path::PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        let mut declared = Vec::new();
        for (name, width, visibility, entry) in vars {
            let var = Var::new(Word::scalar(width).unwrap().into());
            let signal = Signal {
                var,
                signed: false,
                visibility,
            };
            local.insert(name, entry(signal)).unwrap();
            declared.push((name, var));
        }
        let tree = &trees[0];
        let mut checks = Vec::new();
        for node in tree {
            let sv_parser::RefNode::AlwaysConstruct(always) = node else {
                continue;
            };
            let (_, body) = &always.nodes;
            let body = match &body.nodes.2 {
                StatementItem::ProceduralTimingControlStatement(timed) => match &timed.nodes.1 {
                    StatementOrNull::Statement(body) => body,
                    StatementOrNull::Attribute(_) => continue,
                },
                _ => body,
            };
            checks.push(checked(&global, &mut local, tree, body));
        }
        (declared, checks)
    }

    /// The variables that `checked` reads, writes by nonblocking assignments, and by
    /// blocking ones, as lists of the names in `declared`.
    fn lists(declared: &[(&'static str, Var)], checked: &Checked) -> [Vec<&'static str>; 3] {
        let names = |vars: &BTreeSet<Var>| -> Vec<&'static str> {
            (vars.iter())
                .map(|var| declared.iter().find(|(_, v)| v == var).unwrap().0)
                .collect()
        };
        [
            names(&checked.read),
            names(&checked.nonblocking),
            names(&checked.blocking),
        ]
    }

    #[test]
    fn an_assignment_reads_each_variable_of_its_value_once() {
        let source = "module m; always_comb y = a + a; endmodule";
        let (declared, checks) = checks(source, vars());
        let [Ok(checked)] = checks.as_slice() else {
            panic!("one statement, checked: {:?}", checks.len());
        };
        let none: Vec<&str> = vec![];
        assert_eq!(lists(&declared, checked), [vec!["a"], none, vec!["y"]]);
    }

    #[test]
    fn a_block_reads_what_no_blocking_assignment_before_writes() {
        let source = "module m;
            always_comb begin end
            always_ff @(posedge i) begin y = a; q <= y; end
            always_ff @(posedge i) begin q <= a; b = q; end
            always_ff @(posedge i) begin q <= a; q <= b; end
        endmodule";
        let (declared, checks) = checks(source, vars());
        let found: Vec<_> = (checks.iter())
            .map(|checked| lists(&declared, checked.as_ref().unwrap()))
            .collect();
        let none: Vec<&str> = vec![];
        assert_eq!(found[0], [none.clone(), none.clone(), none.clone()]);
        // `q` reads the `y` of the block
        assert_eq!(found[1], [vec!["a"], vec!["q"], vec!["y"]]);
        // `b` reads the `q` from before the block
        assert_eq!(found[2], [vec!["a", "q"], vec!["q"], vec!["b"]]);
        // the last write wins, and `q` is written once
        assert_eq!(found[3], [vec!["a", "b"], vec!["q"], none]);
    }

    #[test]
    fn a_variable_written_both_ways_in_a_block_is_rejected() {
        let source = "module m;
            always_ff @(posedge i) begin q <= a; q = b; end
            always_ff @(posedge i) begin q = a; q <= b; end
        endmodule";
        let (_, checks) = checks(source, vars());
        assert_eq!(checks.len(), 2);
        for checked in checks {
            let err = checked.err().unwrap();
            assert!(err.contains("both blocking and nonblocking"), "{err}");
        }
    }

    /// The checked statement `checked` lowered from no pending values, on the values of
    /// what it reads or writes by blocking assignments: the tape, and the variables of
    /// `nblk` and of `blk`.
    fn lowered(checked: &Checked) -> (Tape, Vec<Var>, Vec<Var>) {
        let blk: Vec<Var> = checked.read.union(&checked.blocking).copied().collect();
        let mut nblk = Vec::new();
        let tape = lower(checked, &mut nblk, &blk).unwrap();
        (tape, nblk, blk)
    }

    #[test]
    fn a_block_lowers_onto_the_values_it_reads_and_writes() {
        let source = "module m;
            always_comb begin end
            always_ff @(posedge i) begin y = a; q <= y; end
            always_ff @(posedge i) begin q <= a; b = q; q <= b; end
        endmodule";
        let (declared, checks) = checks(source, vars());
        let word = |width| Words::from(Word::scalar(width).unwrap());
        for checked in &checks {
            let (tape, nblk, blk) = lowered(checked.as_ref().unwrap());
            assert_eq!(tape.dom(), Poly::from(blk.dtype()));
            assert_eq!(tape.cod(), Poly::from(nblk.dtype() * blk.dtype()));
        }
        let (_, nblk, blk) = lowered(checks[1].as_ref().unwrap());
        let names = |vars: &[Var]| -> Vec<&str> {
            (vars.iter())
                .map(|var| declared.iter().find(|(_, v)| v == var).unwrap().0)
                .collect()
        };
        assert_eq!((names(&nblk), names(&blk)), (vec!["q"], vec!["a", "y"]));
        assert_eq!(blk.dtype(), base::mono![word(8), word(4)]);
        // `q` is pending once, though written twice
        let (_, nblk, blk) = lowered(checks[2].as_ref().unwrap());
        assert_eq!(
            (names(&nblk), names(&blk)),
            (vec!["q"], vec!["a", "b", "q"])
        );
    }

    #[test]
    fn a_conditional_reads_the_values_before_of_what_one_branch_only_pends() {
        let source = "module m;
            always_ff @(posedge i) if (a == b) q <= a; else y = b;
            always_ff @(posedge i) if (a == b) q <= a;
            always_ff @(posedge i) if (a == b) q <= a; else if (a == y) q <= b; else q <= q;
        endmodule";
        let (declared, checks) = checks(source, vars());
        let found: Vec<_> = (checks.iter())
            .map(|checked| lists(&declared, checked.as_ref().unwrap()))
            .collect();
        // `q` is pending on one branch only, so its value before is read for the other
        assert_eq!(found[0], [vec!["a", "b", "q"], vec!["q"], vec!["y"]]);
        let none: Vec<&str> = vec![];
        assert_eq!(found[1], [vec!["a", "b", "q"], vec!["q"], none.clone()]);
        // pending on every branch, and read only where a branch reads it
        assert_eq!(found[2], [vec!["a", "b", "y", "q"], vec!["q"], none]);
    }

    #[test]
    fn a_variable_written_both_ways_across_branches_is_rejected() {
        let source = "module m; always_ff @(posedge i) if (a == b) q <= a; else q = b; endmodule";
        let (_, checks) = checks(source, vars());
        let err = checks[0].as_ref().err().unwrap();
        assert!(err.contains("both blocking and nonblocking"), "{err}");
    }
}
