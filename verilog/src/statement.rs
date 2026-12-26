//! Statements: the bodies of procedural blocks, elaborated into tapes.

use crate::event;
use crate::scope::{Global, Local};
use crate::{BV, Var, Words, rejected};
use base::mono::Mono;
use dataflow::tape::StringDiagram;
use sv_parser::{
    ProceduralTimingControl, ProceduralTimingControlStatement, Statement, StatementItem,
    StatementOrNull, SyntaxTree,
};

/// A string diagram of a design, in this module: a circuit over the sorts and the
/// operations of the design; the strings of `std` are written in full, as
/// `std::string::String`.
type String = StringDiagram<Words, BV>;

/// A tape of a design, in this module: its summands are the paths through a procedural
/// block, and its steps string diagrams over the sorts and the operations of the design.
pub(crate) type Tape = dataflow::tape::Tape<Words, String>;

/// A statement of a procedural block, elaborated, as an atom of a reactive module: the
/// tape of its paths, from the values of the variables it reads latched or awaits, in any
/// order, to those of the variables it controls.
pub(crate) struct Stmt {
    /// The tape from the values of `input` to those of `output`.
    pub(crate) tape: Tape,
    /// The variables it reads, one for each input of the tape, in order.
    pub(crate) input: Vec<Var>,
    /// Whether it awaits each variable of `input`, of the same round, rather than reading
    /// it latched, of the round before.
    pub(crate) wait: Vec<bool>,
    /// The variables it controls, which it writes, one for each output of the tape, in
    /// order.
    pub(crate) output: Vec<Var>,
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
///     ├── BlockingAssignment         y = a & b
///     ├── SeqBlock                   begin ... end
///     ├── ConditionalStatement       if (s) y = a; else y = b;
///     ├── CaseStatement              case (s) 0: y = a; default: y = b; endcase
///     ├── LoopStatement              for (int i = 0; i < 4; i++) ...    ✗
///     ├── NonblockingAssignment      y <= a                             ✗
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
        StatementItem::BlockingAssignment(_) => todo!(),
        // `q <= d`
        StatementItem::NonblockingAssignment(_) => todo!(),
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
            tape: Tape::identity([Mono::unit()]),
            input: Vec::new(),
            wait: Vec::new(),
            output: Vec::new(),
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
            let read = (body.input.iter()).filter(|var| !body.output.contains(var));
            event::synth(global, local, tree, control, read)?
        }
        // `#2 y = a`, `##1 y = a`
        ProceduralTimingControl::DelayControl(_) | ProceduralTimingControl::CycleDelay(_) => {
            return Err(rejected(tree, timed));
        }
    };
    // an atom never awaits a variable it controls
    for (var, wait) in event.vars().iter().zip(event.wait()) {
        if *wait && body.output.contains(var) {
            return Err(format!("the event awaits controlled variable {:?}", var));
        }
    }
    // the body, when the event happens
    todo!()
}
