//! Statements: the bodies of procedural blocks, elaborated into tapes.

use crate::expression::{
    Expr, and, bveq, bvne, bvone, bvzero, distinct, extract, not, or, synth, synth_bool,
};
use crate::scope::{Entry, Global, Local};
use crate::{BV, Var, Words, rejected};
use base::mono::{Boundary, Mono};
use sv_parser::{
    EdgeIdentifier, EventControl, EventExpression, HierarchicalEventIdentifier,
    ProceduralTimingControl, ProceduralTimingControlStatement, Statement, StatementItem,
    StatementOrNull, SyntaxTree,
};
use theory::bool;

/// A string diagram of a design, in this module: a circuit over the sorts and the
/// operations of the design; the strings of `std` are written in full, as
/// `std::string::String`.
type String = dataflow::string::String<Words, BV>;

/// A tape of a design, in this module: its summands are the paths through a procedural
/// block, and its steps string diagrams over the sorts and the operations of the design.
pub(crate) type Tape = dataflow::tape::Tape<Words, String>;

/// An event of an event control, elaborated: whether it happens, a boolean expression
/// of the variables it reads latched and of those it awaits, in any order.
pub(crate) struct Event {
    /// Whether the event happens, from the values of its variables, each read latched, of
    /// the round before, or awaited, of the same round, as `wait` says.
    pub(crate) expression: Expr,
    /// Whether the event awaits each variable of `expression`, in order, rather than
    /// reading it latched.
    pub(crate) wait: Vec<bool>,
}

impl Event {
    /// The event `circuit` applied to the expression of this event: the same variables,
    /// awaited or read latched as before, and the outputs unsigned; fails unless `circuit`
    /// reads what the expression writes.
    fn then(self, circuit: String) -> Result<Self, std::string::String> {
        Ok(Event {
            expression: self.expression.then_unsigned(circuit)?,
            wait: self.wait,
        })
    }
}

/// The events side by side: the tensor of their expressions, from the variables of both,
/// in order, each awaited or read latched as in its own event.
impl std::ops::Mul for Event {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let mut wait = self.wait;
        wait.extend(other.wait);
        Event {
            expression: self.expression * other.expression,
            wait,
        }
    }
}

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
/// │   ├── EventControl
/// │   │   ├── EventExpression        @(posedge clk), @(a or b), @(posedge clk iff en)
/// │   │   ├── EventIdentifier        @e
/// │   │   ├── Asterisk, ParenAsterisk  @*, @(*)
/// │   │   └── SequenceIdentifier     @seq                           not RTL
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
        ProceduralTimingControl::EventControl(event) => match event.as_ref() {
            // `@(posedge clk) s`, `@(a or b) s`
            EventControl::EventExpression(event) => {
                let (_, event) = &event.nodes;
                let (_, event, _) = &event.nodes;
                event_expression(global, local, tree, event)?
            }
            // `@a s`, a value change of a variable, as `@(a) s`
            EventControl::EventIdentifier(identifier) => {
                let (_, identifier) = &identifier.nodes;
                event_identifier(local, tree, identifier)?
            }
            // `@* s`, `@(*) s`, a change of any variable that `s` reads
            EventControl::Asterisk(_) | EventControl::ParenAsterisk(_) => {
                // what the statement writes changes only as it runs, never as it waits
                asterisk(body.input.iter().filter(|var| !body.output.contains(var)))?
            }
            // `@seq s`, on a sequence of assertions
            EventControl::SequenceIdentifier(_) => return Err(rejected(tree, timed)),
        },
        // `#2 y = a`, `##1 y = a`
        ProceduralTimingControl::DelayControl(_) | ProceduralTimingControl::CycleDelay(_) => {
            return Err(rejected(tree, timed));
        }
    };
    // the body, when the event happens
    todo!()
}

/// The event `event` of an event control, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`: whether it
/// happens, from the values of the variables it reads latched and of those it awaits. An
/// edge of an expression is a change of its bit 0, from its latched value to its awaited
/// one.
///
/// ```text
/// EventExpression
/// ├── Expression  (Option<EdgeIdentifier>, Expression, Option<(iff, Expression)>)
/// │               posedge clk, negedge clk, edge clk, a, posedge clk iff en
/// ├── Sequence                       s, a sequence of assertions      rejected
/// ├── Or                             posedge clk or negedge rst
/// ├── Comma                          posedge clk, negedge rst
/// └── Paren                          (posedge clk)
/// ```
fn event_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    event: &EventExpression,
) -> Result<Event, std::string::String> {
    match event {
        EventExpression::Expression(event) => {
            let (identifier, expression, guard) = &event.nodes;
            // the whole value, latched and awaited, at its own width
            let expression = synth(global, local, tree, expression)?;
            // pre and post: an edge compares bit 0, a value change the whole value (9.4.2)
            let circuit = match (identifier, expression.cod()[0]) {
                // `@(posedge clk) s`
                (Some(EdgeIdentifier::Posedge(_)), Words::Word(w)) => posedge_word(w.width()),
                (Some(EdgeIdentifier::Posedge(_)), Words::Bool(_)) => posedge_bool(),
                // `@(negedge clk) s`
                (Some(EdgeIdentifier::Negedge(_)), Words::Word(w)) => negedge_word(w.width()),
                (Some(EdgeIdentifier::Negedge(_)), Words::Bool(_)) => negedge_bool(),
                // `@(edge clk) s`, on both edges
                (Some(EdgeIdentifier::Edge(_)), Words::Word(w)) => edge_word(w.width()),
                (Some(EdgeIdentifier::Edge(_)), Words::Bool(_)) => edge_bool(),
                // `@(a) s`, a value change, of any bit
                (None, Words::Word(w)) => distinct_word(w.width()),
                (None, Words::Bool(_)) => distinct_bool(),
                _ => unreachable!(),
            };
            let n = expression.vars.len();
            let mut wait = [vec![false; n], vec![true; n]].concat();
            let event = (expression.clone() * expression).then_unsigned(circuit)?;
            // `@(posedge clk iff en) s`, when `en` holds as the event happens, awaited
            let expression = if let Some((_, guard)) = guard {
                let guard = synth_bool(global, local, tree, guard)?;
                wait.extend(vec![true; guard.vars.len()]);
                (event * guard).then_unsigned(and())?
            } else {
                event
            };
            Ok(Event { expression, wait })
        }
        // `@(s) s`, on the matches of a sequence of assertions
        EventExpression::Sequence(_) => Err(rejected(tree, event)),
        // `@(posedge clk or negedge rst) s`, `@(a or b) s`
        EventExpression::Or(event) => {
            let (left, _, right) = &event.nodes;
            let left = event_expression(global, local, tree, left)?;
            let right = event_expression(global, local, tree, right)?;
            (left * right).then(or())
        }
        // `@(posedge clk, negedge rst) s`, `@(a, b) s`, the same as `or`
        EventExpression::Comma(event) => {
            let (left, _, right) = &event.nodes;
            let left = event_expression(global, local, tree, left)?;
            let right = event_expression(global, local, tree, right)?;
            (left * right).then(or())
        }
        // `@((posedge clk)) s`, the event within
        EventExpression::Paren(event) => {
            let (event,) = &event.nodes;
            let (_, event, _) = &event.nodes;
            event_expression(global, local, tree, event)
        }
    }
}

/// The event of a value change of the expression `expression`, of any bit (9.4.2): whether
/// it happens, from the variables of `expression` read latched, then awaited.
fn change(expression: Expr) -> Result<Event, std::string::String> {
    let circuit = match expression.cod()[0] {
        Words::Word(w) => distinct_word(w.width()),
        Words::Bool(_) => distinct_bool(),
        _ => unreachable!(),
    };
    // the variables read latched, then awaited
    let n = expression.vars.len();
    let wait = [vec![false; n], vec![true; n]].concat();
    let expression = expression.clone() * expression;
    Event { expression, wait }.then(circuit)
}

/// The event of the name `identifier` of an event control without parentheses, `@a`, in
/// the syntax tree `tree` it belongs to, looked up in the local scope `local`: a change of
/// the variable it names, a value change, as `@(a)`. A parameter never changes, and a named
/// `event`, triggered by `-> e`, is not declared, as it is not RTL.
///
/// ```text
/// HierarchicalEventIdentifier  (HierarchicalIdentifier,)
/// ├── a                              a variable
/// │                                  a parameter, a named event       rejected
/// └── $root.a, top.u.a               rejected
/// ```
fn event_identifier(
    local: &Local,
    tree: &SyntaxTree,
    identifier: &HierarchicalEventIdentifier,
) -> Result<Event, std::string::String> {
    let (root, path, name) = &identifier.nodes.0.nodes;
    // `@$root.a s`, `@top.u.a s`, a reference into another scope
    if root.is_some() || !path.is_empty() {
        return Err(rejected(tree, identifier));
    }
    let Some(text) = tree.get_str_trim(name) else {
        return Err(format!("no text for the name {:?}", name));
    };
    match local.get(text) {
        Some(Entry::Var(var, _)) => change(Expr::var_unsigned(*var)),
        Some(Entry::Const(_)) => Err(format!("{:?} is not a variable", text)),
        None => Err(format!("undeclared name {:?}", text)),
    }
}

/// The event of `@*`, or `@(*)`, over a statement that reads the variables `read`: a
/// change of any of them, the implicit sensitivity of the statement, as the list of those
/// variables would be, in parentheses. A variable that the statement writes is not among
/// them: the statement alone writes it, as it runs, and never as it waits.
fn asterisk<'a>(read: impl IntoIterator<Item = &'a Var>) -> Result<Event, std::string::String> {
    // a value change of each variable
    let mut changes = (read.into_iter()).map(|var| change(Expr::var_unsigned(*var)));
    // `@*` over no variable waits forever
    let Some(first) = changes.next() else {
        return Err("@* over a statement that reads no variable".to_string());
    };
    // when any changes
    changes.try_fold(first?, |left, right| (left * right?).then(or()))
}

//============================================================
// Circuits
//============================================================

/// The diagram of whether bit 0 rises, from the latched value to the awaited one, two
/// words of `operand` bits: `pre == 0` and `post == 1` on bit 0, as IEEE 1800 detects
/// edges on bit 0 alone (9.4.2).
fn posedge_word(operand: usize) -> String {
    let bit = extract(operand, 0, 0);
    let low = (bit.clone() * bvzero(1)).then(bveq(1));
    let high = (bit * bvone(1)).then(bveq(1));
    (low.expect("bit 0, compared with 0") * high.expect("bit 0, compared with 1"))
        .then(and())
        .expect("both comparisons, conjoined")
}

/// The diagram of whether a boolean rises, from the latched value to the awaited one:
/// `not pre` and `post`.
fn posedge_bool() -> String {
    (not() * String::identity([bool::Bool::SCALAR.into()]))
        .then(and())
        .expect("the negation of pre, and post, conjoined")
}

/// The diagram of whether bit 0 falls, from the latched value to the awaited one, two
/// words of `operand` bits: `pre == 1` and `post == 0` on bit 0, as IEEE 1800 detects
/// edges on bit 0 alone (9.4.2).
fn negedge_word(operand: usize) -> String {
    let bit = extract(operand, 0, 0);
    let high = (bit.clone() * bvone(1)).then(bveq(1));
    let low = (bit * bvzero(1)).then(bveq(1));
    (high.expect("bit 0, compared with 1") * low.expect("bit 0, compared with 0"))
        .then(and())
        .expect("both comparisons, conjoined")
}

/// The diagram of whether a boolean falls, from the latched value to the awaited one:
/// `pre` and `not post`.
fn negedge_bool() -> String {
    (String::identity([bool::Bool::SCALAR.into()]) * not())
        .then(and())
        .expect("pre, and the negation of post, conjoined")
}

/// The diagram of whether bit 0 changes, from the latched value to the awaited one, two
/// words of `operand` bits: `pre != post` on bit 0, as it rises or falls, as IEEE 1800
/// detects edges on bit 0 alone (9.4.2).
fn edge_word(operand: usize) -> String {
    (extract(operand, 0, 0) * extract(operand, 0, 0))
        .then(bvne(1))
        .expect("bit 0 of both, compared")
}

/// The diagram of whether a boolean rises or falls, from the latched value to the awaited
/// one: `pre != post`, the edge that IEEE 1800 detects for `edge` (9.4.2).
fn edge_bool() -> String {
    distinct()
}

/// The diagram of whether a word of `operand` bits changes, from the latched value to the
/// awaited one: `pre != post`, a change of any bit, the value change that IEEE 1800 detects
/// for an event expression without an edge (9.4.2).
fn distinct_word(operand: usize) -> String {
    bvne(operand)
}

/// The diagram of whether a boolean changes, from the latched value to the awaited one:
/// `pre != post`, the value change that IEEE 1800 detects for an event expression without
/// an edge (9.4.2).
fn distinct_bool() -> String {
    distinct()
}
