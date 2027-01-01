//! Statements: the bodies of procedural blocks, elaborated into tapes.

use crate::expression::{Expr, synth_bool, synth_word};
use crate::scope::{Global, Local};
use crate::{BV, Step, Var, Words, event, rejected, variable_lvalue};
use base::mono::Mono;
use base::poly::{Boundary, Poly};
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

/// The tuple of the sorts of some variables, in order, as the side of a tape they are the
/// values of.
trait Dtype {
    fn dtype(self) -> Mono<Words>;
}

impl<'a, I: IntoIterator<Item = &'a Var>> Dtype for I {
    fn dtype(self) -> Mono<Words> {
        self.into_iter().map(|var| *var.dtype()).collect()
    }
}

/// The values of a block at a point of its statements: the pending values of the variables
/// of `nblk`, followed by the current values of those of `blk`, each in the order of the
/// variables, so that the same variables always stand for the same values. The
/// pending value of a variable is the one a nonblocking assignment gives it at the end of
/// the round, and its current value the one the statements read, which a blocking
/// assignment gives it at once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Interface {
    pub(crate) nblk: BTreeSet<Var>,
    pub(crate) blk: BTreeSet<Var>,
}

impl Interface {
    /// The tuple of the sorts of the values, those of `nblk` followed by those of `blk`.
    pub(crate) fn dtype(&self) -> Mono<Words> {
        self.nblk.dtype() * self.blk.dtype()
    }

    /// The current values of the variables `vars`, and no pending ones.
    pub(crate) fn blocking(vars: impl IntoIterator<Item = Var>) -> Self {
        Interface {
            nblk: BTreeSet::new(),
            blk: vars.into_iter().collect(),
        }
    }

    /// The values of this and of `other`: the pending values of either, and the current
    /// values of either.
    pub(crate) fn union(mut self, other: Interface) -> Self {
        self.nblk.extend(other.nblk);
        self.blk.extend(other.blk);
        self
    }
}

/// A statement of a procedural block, lowered onto the values of its block: the tape from
/// the values needed before it to those needed after it.
///
/// ```text
///              tape
///     input ──────→ output
/// ```
pub(crate) struct Stmt {
    /// The tape from the values of `input` to those of `output`.
    pub(crate) tape: Tape,
    /// The values needed before it.
    pub(crate) input: Interface,
    /// The values after it.
    pub(crate) output: Interface,
}

impl Stmt {
    /// The statement of the tape `tape`, from the values of `input` to those of `output`,
    /// as debug builds check.
    fn new(tape: Tape, input: Interface, output: Interface) -> Self {
        debug_assert_eq!(
            tape.dom(),
            Poly::from(input.dtype()),
            "the values of the input"
        );
        debug_assert_eq!(
            tape.cod(),
            Poly::from(output.dtype()),
            "the values of the output"
        );
        Stmt {
            tape,
            input,
            output,
        }
    }

    /// The statement that passes the values of `values` through, and does nothing else.
    fn skip(values: Interface) -> Self {
        Stmt {
            tape: Tape::skip([values.dtype()]),
            input: values.clone(),
            output: values,
        }
    }

    /// The statement of the step `step` alone, from the values of `input` to those of
    /// `output`, which must be of the sorts it reads and writes, as debug builds check.
    fn lift(step: impl Into<Step>, input: Interface, output: Interface) -> Self {
        let step = step.into();
        debug_assert_eq!(base::poly::Boundary::dom(&step), Poly::from(input.dtype()));
        debug_assert_eq!(base::poly::Boundary::cod(&step), Poly::from(output.dtype()));
        Stmt {
            tape: Tape::lift(step),
            input,
            output,
        }
    }

    /// This statement, then `next`, which must start from the values this statement ends
    /// with: from the values needed before this statement to those after `next`.
    ///
    /// # Panics
    ///
    /// If the values `next` needs before it are not those after this statement.
    fn then(self, next: Stmt) -> Self {
        assert_eq!(
            self.output, next.input,
            "the next statement starts from the values this one ends with"
        );
        Stmt {
            tape: (self.tape.then(next.tape)).expect("the tapes of the same values"),
            input: self.input,
            output: next.output,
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
///     ├── ProceduralTimingControlStatement  @(posedge clk) s            → checked_procedural_timing_control_statement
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
        // `@(posedge clk) s`
        StatementItem::ProceduralTimingControlStatement(timed) => {
            checked_procedural_timing_control_statement(global, local, tree, timed)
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
    // the conditional of `condition`, `then` when it holds, and `else` when it does not
    let conditional = |condition: Expr, then: Checked, r#else: Checked| {
        let mut read: BTreeSet<Var> = condition.vars.iter().copied().collect();
        read.extend(then.read.iter().chain(&r#else.read).copied());
        // the value before of a variable pending on one branch only, pending on the other
        read.extend(
            then.nonblocking
                .symmetric_difference(&r#else.nonblocking)
                .copied(),
        );
        let nonblocking: BTreeSet<Var> = then
            .nonblocking
            .union(&r#else.nonblocking)
            .copied()
            .collect();
        let blocking: BTreeSet<Var> = then.blocking.union(&r#else.blocking).copied().collect();
        if let Some(var) = nonblocking.intersection(&blocking).next() {
            return Err(format!(
                "{:?} is assigned by both blocking and nonblocking assignments",
                var
            ));
        }
        Ok(Checked {
            kind: Kind::If(condition, Box::new(then), Box::new(r#else)),
            read,
            nonblocking,
            blocking,
        })
    };
    // from the last `else` back to the first `if`
    let mut r#else = match last {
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
        r#else = conditional(condition(local, predicate)?, then, r#else)?;
    }
    let then = checked_or_null(global, local, tree, body)?;
    conditional(condition(local, predicate)?, then, r#else)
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

/// The checked statement `checked`, lowered to the values of its block needed after it,
/// `output`, from the values needed before it, which the second pass finds going
/// backwards. A value needed after it that it does not write is needed before, and passes
/// through; one that it writes is not, and its old value is dropped; an assignment whose
/// variable is not needed after it is dropped whole.
///
/// ```text
///              checked
///     input ───────────→ output
/// ```
fn lower(checked: &Checked, output: Interface) -> Result<Stmt, std::string::String> {
    match &checked.kind {
        // `;`
        Kind::Null => Ok(Stmt::skip(output)),
        // `q <= d`
        Kind::Nonblocking(var, value) => lower_nonblocking_assignment(*var, value, output),
        // `y = a & b`
        Kind::Blocking(var, value) => lower_blocking_assignment(*var, value, output),
        // `begin s; t; end`
        Kind::Seq(stmts) => lower_seq_block(stmts, output),
        // `if (c) s else t`
        Kind::If(cond, then, r#else) => lower_conditional_statement(cond, then, r#else, output),
    }
}

/// The nonblocking assignment of the value `value` to the variable `var`, lowered to the
/// values needed after it, `output`, as [`lower`]: the value, from the current values it
/// reads, in the place of `var` among the pending values, which is not needed before;
/// dropped whole when `var` is not pending after it, as a later assignment replaces it.
///
/// ```text
///                                     wiring                              id ⊗ value ⊗ id
///     (L ⊗ R) ⊗ (output.blk ∪ reads) ────────→ L ⊗ reads ⊗ R ⊗ output.blk ──────────────→ L ⊗ var ⊗ R ⊗ output.blk
/// ```
///
/// where `output.nblk = L ⊗ var ⊗ R`.
fn lower_nonblocking_assignment(
    var: Var,
    value: &Expr,
    output: Interface,
) -> Result<Stmt, std::string::String> {
    let (nblk, blk) = (&output.nblk, &output.blk);
    if !nblk.contains(&var) {
        // replaced by a later assignment
        return Ok(Stmt::skip(output));
    }
    // the pending values needed before: all but that of `var`; the current ones: all those
    // needed after, and those it reads
    let mut input = output.clone();
    input.nblk.remove(&var);
    let input = input.union(Interface::blocking(value.vars.iter().copied()));
    let (p, n) = (nblk.range(..var).count(), input.nblk.len());
    // the position of a variable among the current values needed before, after the pending
    let current = |var: &Var| n + input.blk.range(..var).count();
    // each value of `L`, each read, each value of `R`, then each current value needed after
    let sources = (0..p)
        .chain(value.vars.iter().map(current))
        .chain(p..n)
        .chain(blk.iter().map(current));
    let wiring = String::wire(input.dtype(), sources)?;
    let value = String::skip(nblk.range(..var).dtype())
        * value.diagram.clone()
        * String::skip(nblk.range(var..).skip(1).dtype() * blk.dtype());
    Ok(Stmt::lift(wiring.then(value)?, input, output))
}

/// The blocking assignment of the value `value` to the variable `var`, lowered to the
/// values needed after it, `output`, as [`lower`]: the value, from the current values it
/// reads, in the place of `var` among the current values, whose old value is not needed
/// before, unless read; dropped whole when `var` is not current after it, as nothing after
/// it reads it.
///
/// ```text
///                                      wiring                               id ⊗ value ⊗ id
///     output.nblk ⊗ ((L ⊗ R) ∪ reads) ────────→ output.nblk ⊗ L ⊗ reads ⊗ R ──────────────→ output.nblk ⊗ L ⊗ var ⊗ R
/// ```
///
/// where `output.blk = L ⊗ var ⊗ R`.
fn lower_blocking_assignment(
    var: Var,
    value: &Expr,
    output: Interface,
) -> Result<Stmt, std::string::String> {
    let (nblk, blk) = (&output.nblk, &output.blk);
    if !blk.contains(&var) {
        // not read after it
        return Ok(Stmt::skip(output));
    }
    // the pending values needed before: all those after; the current ones: all those
    // needed after but that of `var`, and those it reads
    let mut input = output.clone();
    input.blk.remove(&var);
    let input = input.union(Interface::blocking(value.vars.iter().copied()));
    let n = nblk.len();
    // the position of a variable among the current values needed before, after the pending
    let current = |var: &Var| n + input.blk.range(..var).count();
    // each pending value, each value of `L`, each read, then each value of `R`
    let sources = (0..n)
        .chain(blk.range(..var).map(current))
        .chain(value.vars.iter().map(current))
        .chain(blk.range(var..).skip(1).map(current));
    let wiring = String::wire(input.dtype(), sources)?;
    let value = String::skip(nblk.dtype() * blk.range(..var).dtype())
        * value.diagram.clone()
        * String::skip(blk.range(var..).skip(1).dtype());
    Ok(Stmt::lift(wiring.then(value)?, input, output))
}

/// The conditional statement of the condition `cond`, a scalar boolean, the branch
/// `then` when it holds, and the branch `else` when it does not, lowered to the values
/// needed after it, `output`, as [`lower`].
fn lower_conditional_statement(
    cond: &Expr,
    then: &Checked,
    r#else: &Checked,
    output: Interface,
) -> Result<Stmt, std::string::String> {
    // each branch, lowered to the values after the conditional, so that both end the same,
    // from the values each needs before it
    //
    //                   then                    else
    //     then.input ──────→ output        else.input ──────→ output
    let then = lower(then, output.clone())?;
    let r#else = lower(r#else, output.clone())?;
    // the condition, tested: from the current values it reads, each once, copied as often
    // as it reads them, to the first path when it holds, and to the second otherwise
    //
    //              wiring                cond          test
    //     reads ────────→ cond.vars ──────→ Bool ──────→ I ⊕ I
    let reads = Interface::blocking(cond.vars.iter().copied());
    let sources = (cond.vars.iter()).map(|var| reads.blk.range(..var).count());
    let test = Tape::lift(String::wire(reads.dtype(), sources)?.then(cond.diagram.clone())?)
        .then(Tape::lift(theory::bool::Test))?;
    // the test, with the values of both branches beside it, each summand trimmed to the
    // values of its branch, each branch along its summand, and the two joined into one, as
    // both end with the values of `output`
    //
    //                                       tape
    //     then.input ⊗ reads ⊗ else.input ──────→ output
    let (n, m) = (then.input.dtype().len(), r#else.input.dtype().len());
    let both = then.input.dtype() * r#else.input.dtype();
    let keep_then = String::wire(both.clone(), 0..n)?;
    let keep_else = String::wire(both, n..n + m)?;
    let join = theory::Any::new(2, then.output.dtype().map(theory::Sort::from));
    let tape = test
        .whisker(then.input.dtype(), r#else.input.dtype())
        .then(Tape::lift(keep_then).sum(Tape::lift(keep_else)))?
        .then(then.tape.sum(r#else.tape))?
        .then(Tape::lift(join))?;
    // the values needed before the conditional: those either branch needs, and those the
    // condition reads; wired to those of each, copying a value more than one of them needs
    //
    //               wiring
    //     input ────────→ then.input ⊗ reads ⊗ else.input
    let input = (then.input.clone())
        .union(reads.clone())
        .union(r#else.input.clone());
    let pending = |var: &Var| input.nblk.range(..var).count();
    let current = |var: &Var| input.nblk.len() + input.blk.range(..var).count();
    let sources = (then.input.nblk.iter().map(pending))
        .chain(then.input.blk.iter().map(current))
        .chain(reads.nblk.iter().map(pending))
        .chain(reads.blk.iter().map(current))
        .chain(r#else.input.nblk.iter().map(pending))
        .chain(r#else.input.blk.iter().map(current));

    let tape = Tape::lift(String::wire(input.dtype(), sources)?).then(tape)?;
    Ok(Stmt::new(tape, input, output))
}

/// The checked statements `stmts` of a sequential block, lowered to the values needed after
/// it, `output`, as [`lower`]: from the last statement back to the first, each lowered to
/// the values needed before the one after it, and followed by it.
fn lower_seq_block(stmts: &[Checked], output: Interface) -> Result<Stmt, std::string::String> {
    let mut after = Stmt::skip(output);
    for stmt in stmts.iter().rev() {
        after = lower(stmt, after.input.clone())?.then(after);
    }
    Ok(after)
}

/// The statement `timed` under a timing control, in the syntax tree `tree` it belongs to,
/// checked in the global scope `global` and the local scope `local`, as [`checked`]: an
/// event control heads an always block, and elsewhere, as in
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
fn checked_procedural_timing_control_statement(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    timed: &ProceduralTimingControlStatement,
) -> Result<Checked, std::string::String> {
    let (control, body) = &timed.nodes;
    let body = checked_or_null(global, local, tree, body)?;
    let event = match control {
        // `@(posedge clk) s`, `@a s`, `@* s`, over what the statement only reads: what it
        // writes changes only as it runs, never as it waits
        ProceduralTimingControl::EventControl(control) => {
            let writes = |var: &Var| body.blocking.contains(var) || body.nonblocking.contains(var);
            let read = (body.read.iter()).filter(|var| !writes(var));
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

    /// The checked statement `checked` lowered to the variables it writes, those it writes
    /// by nonblocking assignments and those it writes by blocking ones, as at the end of a
    /// block.
    fn lowered(checked: &Checked) -> Stmt {
        let output = Interface {
            nblk: checked.nonblocking.clone(),
            blk: checked.blocking.clone(),
        };
        lower(checked, output).unwrap()
    }

    #[test]
    fn a_block_lowers_from_the_values_needed_before_it_to_those_it_writes() {
        let source = "module m;
            always_comb begin end
            always_ff @(posedge i) begin y = a; q <= y; end
            always_ff @(posedge i) begin q <= a; b = q; q <= b; end
            always_comb begin y = a; y = b; end
        endmodule";
        let (declared, checks) = checks(source, vars());
        let names = |vars: &BTreeSet<Var>| -> Vec<&str> {
            (vars.iter())
                .map(|var| declared.iter().find(|(_, v)| v == var).unwrap().0)
                .collect()
        };
        let mut found = Vec::new();
        for checked in &checks {
            let stmt = lowered(checked.as_ref().unwrap());
            let (dom, cod) = (stmt.tape.dom(), stmt.tape.cod());
            assert_eq!(dom, Poly::from(stmt.input.dtype()));
            assert_eq!(cod, Poly::from(stmt.output.dtype()));
            found.push([names(&stmt.input.nblk), names(&stmt.input.blk)]);
        }
        let none: Vec<&str> = vec![];
        assert_eq!(found[0], [none.clone(), none.clone()]);
        // `q` reads the `y` of the block, so only `a` is needed before it
        assert_eq!(found[1], [none.clone(), vec!["a"]]);
        // `b` reads the `q` from before the block, and the first `q` is replaced
        assert_eq!(found[2], [none.clone(), vec!["q"]]);
        // the first `y` is replaced before anything reads it
        assert_eq!(found[3], [none, vec!["b"]]);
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

    #[test]
    fn an_assignment_computes_its_value_in_the_place_of_its_variable() {
        let source = "module m;
            always_comb y = a & b;
            always_ff @(posedge i) q <= a;
        endmodule";
        let (_, checks) = checks(source, vars());
        let word = |width| Words::from(Word::scalar(width).unwrap());
        // the value of 8 bits, truncated to the 4 of `y`
        let blocking = lowered(checks[0].as_ref().unwrap());
        assert_eq!(
            blocking.tape.dom(),
            Poly::from(base::mono![word(8), word(8)])
        );
        assert_eq!(blocking.tape.cod(), Poly::from(base::mono![word(4)]));
        let nonblocking = lowered(checks[1].as_ref().unwrap());
        assert_eq!(nonblocking.tape.dom(), Poly::from(base::mono![word(8)]));
        assert_eq!(nonblocking.tape.cod(), Poly::from(base::mono![word(8)]));
    }

    #[test]
    fn delayed_assignments_are_rejected() {
        let source = "module m;
            always_comb y = #2 a;
            always_ff @(posedge i) q <= #1 a;
        endmodule";
        let (_, checks) = checks(source, vars());
        assert_eq!(checks.len(), 2);
        assert!(checks.iter().all(Result::is_err));
    }

    #[test]
    fn inputs_and_nets_are_not_assigned_procedurally() {
        let source = "module m;
            always_comb i = a;
            always_ff @(posedge a) i <= a;
            always_comb w = a;
            always_ff @(posedge i) w <= a;
        endmodule";
        let (_, checks) = checks(source, vars());
        assert_eq!(checks.len(), 4);
        for checked in checks {
            let err = checked.err().unwrap();
            assert!(err.contains("not assignable"), "{err}");
        }
    }

    #[test]
    fn a_conditional_lowers_from_what_its_condition_and_either_branch_need() {
        let source = "module m;
            always_ff @(posedge i) if (a) q <= b; else q <= a;
            always_ff @(posedge i) if (a) q <= b;
            always_comb begin y = a; if (a) y = b; end
        endmodule";
        let (declared, checks) = checks(source, vars());
        let names = |vars: &BTreeSet<Var>| -> Vec<&str> {
            let name = |var: &Var| declared.iter().find(|(_, v)| v == var).unwrap().0;
            vars.iter().map(name).collect()
        };
        let mut found = Vec::new();
        for checked in &checks {
            let stmt = lowered(checked.as_ref().unwrap());
            let (dom, cod) = (stmt.tape.dom(), stmt.tape.cod());
            assert_eq!(dom, Poly::from(stmt.input.dtype()));
            assert_eq!(cod, Poly::from(stmt.output.dtype()));
            found.push([names(&stmt.input.nblk), names(&stmt.input.blk)]);
        }
        let none: Vec<&str> = vec![];
        // each branch reads one, and the condition `a`
        assert_eq!(found[0], [none.clone(), vec!["a", "b"]]);
        // no else keeps the pending value of `q`
        assert_eq!(found[1], [vec!["q"], vec!["a", "b"]]);
        // no else keeps the current value of `y`, which the block writes before
        assert_eq!(found[2], [none, vec!["a", "b"]]);
    }
}
