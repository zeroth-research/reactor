//! Procedural blocks: the `always` constructs, their event controls and clock edges,
//! and the statements of their bodies.

use crate::expression::synth_into;
use crate::scope::{Entry, Global, Local};
use crate::{BV, Expr, Var, Words, rejected};
use dataflow::string::String;
use sv_parser::{
    EdgeIdentifier, EventControl, EventExpression, HierarchicalEventIdentifier, Iter,
    ProceduralTimingControl, RefNode, Statement, StatementItem, StatementOrNull, SyntaxTree,
};

/// The body `body` of an `always_comb`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as [`statement`]:
/// the variables it reads, those it writes, and the block from the values of the read to
/// those of the written, of a combinational module, awaiting what it reads, so that a
/// variable it reads and writes is a loop.
pub(crate) fn always_comb(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    statement(global, local, tree, body)
}

/// The body `body` of an `always_latch`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as [`statement`]:
/// the variables it reads, those it writes, and the block from the values of the read to
/// those of the written, of combinational logic, awaiting what it reads, but for a
/// variable written on some paths only, which it reads latched, and keeps on the others,
/// as a latch.
pub(crate) fn always_latch(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    statement(global, local, tree, body)
}

/// The body `body` of an `always_ff`, or of a plain `always` under a clock edge, in the
/// syntax tree `tree` it belongs to, elaborated in the global scope `global` and the local
/// scope `local`, as [`event_control_with_edge`]: the variables it reads, those it writes,
/// and the block from the values of the read to those of the written, of a sequential
/// module, whose rounds are the edges of the clock, reading the latched values of what it
/// reads.
pub(crate) fn always_ff(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    event_control_with_edge(global, local, tree, body)
}

/// The body `body` of a plain `always` without an edge in the event control at its head,
/// which [`has_control_edge`] tells apart from one with an edge, elaborated as
/// [`always_ff`], in the syntax tree `tree` it belongs to, in the global scope `global`
/// and the local scope `local`, as [`event_control_without_edge`]: the variables it reads,
/// those it writes, and the block from the values of the read to those of the written, of
/// combinational logic, latches included, as `always_latch`. The event control at the head
/// is checked and left out, as the body runs again on a change of what it reads.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
///     └── ProceduralTimingControl
///         without an edge   @* y = a, @(a or b) y = a, @a y = a  → event_control_without_edge
/// ```
pub(crate) fn always(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    event_control_without_edge(global, local, tree, body)
}

/// Whether the body `body` of an always block has an edge in the timing control at its
/// head, which makes it sequential: anywhere in its event expression, even next to a
/// level, which the elaboration of a body with an edge rejects.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// ├── ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
/// │   └── ProceduralTimingControl
/// │                  @(posedge clk), @(posedge clk or rst)    an edge
/// │                  @*, @(a or b), @a, #2                    none
/// └── otherwise      y = a, begin @(posedge clk) s end        none
/// ```
pub(crate) fn has_control_edge(body: &Statement) -> bool {
    // the label names the statement, and the attributes are hints to tools
    match &body.nodes.2 {
        // `@(posedge clk) s`, `@* s`, `#2 s`
        StatementItem::ProceduralTimingControlStatement(timed) => {
            Iter::new((&timed.nodes.0).into())
                .any(|node| matches!(node, RefNode::EdgeIdentifier(_)))
        }
        // `y = a`, `begin @(posedge clk) s end`
        _ => false,
    }
}

/// The block of the body `body` of an `always_ff`, or of a plain `always` under a clock
/// edge, a statement under an event control with an edge, in the syntax tree `tree` it
/// belongs to, elaborated in the global scope `global` and the local scope `local`, as
/// [`statement`]: the variables it reads, those it writes, and the block from the values
/// of the read to those of the written. The edge at the head is the clock, whose
/// occurrences are the rounds; an event control without an edge, which is not
/// sequential, is rejected.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
///     ├── ProceduralTimingControl
///     │   ├── EventControl
///     │   │   ├── EventExpression  (@, Paren<EventExpression>)
///     │   │   │   └── EventExpression                             → event_expression_with_edge
///     │   │   ├── EventIdentifier     @e                          no clock edge
///     │   │   ├── Asterisk            @*                          no clock edge
///     │   │   ├── ParenAsterisk       @(*)                        no clock edge
///     │   │   └── SequenceIdentifier  @p::s                       not RTL
///     │   ├── DelayControl        #2                              not RTL
///     │   └── CycleDelay          ##2                             not RTL
///     └── StatementOrNull                                         → statement_or_null
/// ```
fn event_control_with_edge(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    // the label names the statement, and the attributes are hints to tools
    match &body.nodes.2 {
        // `@(...) s`, `#2 s`
        StatementItem::ProceduralTimingControlStatement(timed) => match &timed.nodes {
            // `@(...) s`, `@e s`, `@* s`
            (ProceduralTimingControl::EventControl(event), body) => {
                let (read, write, block) = statement_or_null(global, local, tree, body)?;
                match event.as_ref() {
                    // `@(posedge clk) s`, the clock and the statement under it
                    EventControl::EventExpression(expression) => {
                        let (clock, e) = event_expression_with_edge(
                            global,
                            local,
                            tree,
                            &expression.nodes.1.nodes.1,
                        )?;
                        // if e then s else skip,
                        // even when s = skip, because here we make no simplification
                        todo!()
                    }
                    // `@e s`, `@* s`, `@(*) s`, levels
                    EventControl::EventIdentifier(_)
                    | EventControl::Asterisk(_)
                    | EventControl::ParenAsterisk(_) => Err(format!(
                        "no clock edge in {:?}",
                        tree.get_str_trim(event.as_ref()).unwrap_or_default()
                    )),
                    // `@p::s s`, a sequence
                    EventControl::SequenceIdentifier(_) => Err(rejected(tree, timed.as_ref())),
                }
            }
            // `#2 s`, `##2 s`
            (ProceduralTimingControl::DelayControl(_), _)
            | (ProceduralTimingControl::CycleDelay(_), _) => Err(rejected(tree, timed.as_ref())),
        },
        // `begin @(...) s end`, `q <= d`
        _ => Err(format!(
            "no event control for always {:?}",
            tree.get_str_trim(body).unwrap_or_default()
        )),
    }
}

/// The block of the body `body` of a plain `always` under levels, a statement under an
/// event control without an edge, in the syntax tree `tree` it belongs to, elaborated in
/// the global scope `global` and the local scope `local`, as [`statement`]: the variables
/// it reads, those it writes, and the block from the values of the read to those of the
/// written. The event control at the head is checked and left out, as the statement
/// runs again on any change of what it reads; an event control with an edge, which is
/// sequential, is rejected.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
///     ├── ProceduralTimingControl
///     │   ├── EventControl
///     │   │   ├── EventExpression  (@, Paren<EventExpression>)
///     │   │   │   └── EventExpression                             → event_expression_without_edge
///     │   │   ├── EventIdentifier     @e, a change of e           → event_identifier
///     │   │   ├── Asterisk            @*, a change of what s reads
///     │   │   ├── ParenAsterisk       @(*), the same as @*
///     │   │   └── SequenceIdentifier  @p::s                       not RTL
///     │   ├── DelayControl        #2                              not RTL
///     │   └── CycleDelay          ##2                             not RTL
///     └── StatementOrNull                                         → statement_or_null
/// ```
fn event_control_without_edge(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    // the label names the statement, and the attributes are hints to tools
    match &body.nodes.2 {
        // `@(...) s`, `#2 s`
        StatementItem::ProceduralTimingControlStatement(timed) => match &timed.nodes {
            // `@(...) s`, `@e s`, `@* s`
            (ProceduralTimingControl::EventControl(event), body) => {
                let s = statement_or_null(global, local, tree, body)?;
                // the event control is checked and left out: s runs again on a change of
                // what it reads, which gives the same values unless something changed,
                // as for `@*`, and as synthesis takes a list of levels that misses some
                match event.as_ref() {
                    // `@(a or b) s`
                    EventControl::EventExpression(expression) => {
                        event_expression_without_edge(tree, &expression.nodes.1.nodes.1)?;
                        Ok(s)
                    }
                    // `@e s`
                    EventControl::EventIdentifier(event) => {
                        event_identifier(local, tree, &event.nodes.1)?;
                        Ok(s)
                    }
                    // `@* s`, `@(*) s`
                    EventControl::Asterisk(_) | EventControl::ParenAsterisk(_) => Ok(s),
                    // `@p::s s`, a sequence
                    EventControl::SequenceIdentifier(_) => Err(rejected(tree, timed.as_ref())),
                }
            }
            // `#2 s`, `##2 s`
            (ProceduralTimingControl::DelayControl(_), _)
            | (ProceduralTimingControl::CycleDelay(_), _) => Err(rejected(tree, timed.as_ref())),
        },
        // `begin @(...) s end`, `y = a`
        _ => Err(format!(
            "no event control for always {:?}",
            tree.get_str_trim(body).unwrap_or_default()
        )),
    }
}

/// The block of the event expression `event` at the head of an always block, in the
/// syntax tree `tree` it belongs to, elaborated in the global scope `global` and the
/// local scope `local`, as [`synth_into`]: the variables it reads, and the block from
/// their values to whether an edge occurs, which makes a round. A level, which is not
/// sequential, is rejected, in a list with edges too.
///
/// ```text
/// EventExpression
/// ├── Expression  (Option<EdgeIdentifier>, Expression, Option<(iff, Expression)>)
/// │               posedge clk                         the clock
/// │               negedge clk, edge clk, posedge clk iff en  ✗
/// │               a                                   no clock edge
/// ├── Or          posedge clk or negedge rst_n        → event_expression_with_edge, each ✗
/// ├── Comma       posedge clk, negedge rst_n          → event_expression_with_edge, each ✗
/// ├── Paren       (posedge clk)                       → event_expression_with_edge
/// └── Sequence    s                                   not RTL
/// ```
fn event_expression_with_edge(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    event: &EventExpression,
) -> Result<(Vec<Var>, String<Words, BV>), std::string::String> {
    match event {
        // `posedge clk`, `negedge clk`, `posedge clk iff en`, `a`
        EventExpression::Expression(edge) => match &edge.nodes {
            // `posedge clk`
            (Some(EdgeIdentifier::Posedge(_)), clk, None) => {
                let Expr {
                    vars: read,
                    diagram: clk,
                    ..
                } = synth_into(global, local, tree, clk, 1)?;
                // !clk & X(clk), from the latched and the next values of `read`
                todo!()
            }
            // `negedge clk`, `edge clk`, `posedge clk iff en`
            (Some(_), _, _) => todo!(),
            // `a`, `a iff en`, levels
            (None, _, _) => Err(format!(
                "no clock edge in {:?}",
                tree.get_str_trim(event).unwrap_or_default()
            )),
        },
        // `posedge clk or negedge rst_n`, `posedge clk, negedge rst_n`
        EventExpression::Or(list) => {
            let (left, _, right) = &list.nodes;
            let (left_read, left) = event_expression_with_edge(global, local, tree, left)?;
            let (right_read, right) = event_expression_with_edge(global, local, tree, right)?;
            // left | right
            todo!()
        }
        EventExpression::Comma(list) => {
            let (left, _, right) = &list.nodes;
            let (left_read, left) = event_expression_with_edge(global, local, tree, left)?;
            let (right_read, right) = event_expression_with_edge(global, local, tree, right)?;
            // left | right
            todo!()
        }
        // `(posedge clk)`
        EventExpression::Paren(paren) => {
            let (_, inner, _) = &paren.nodes.0.nodes;
            event_expression_with_edge(global, local, tree, inner)
        }
        // `s`, a sequence instance
        EventExpression::Sequence(_) => Err(rejected(tree, event)),
    }
}

/// Checks the event expression `event` at the head of an always block, in the syntax
/// tree `tree` it belongs to, is of levels only, whose changes are the events; an edge,
/// which is sequential, is rejected, in a list with levels too.
///
/// ```text
/// EventExpression
/// ├── Expression  (Option<EdgeIdentifier>, Expression, Option<(iff, Expression)>)
/// │               a, a change of a
/// │               a iff en                            ✗
/// │               posedge clk                         clock edge
/// ├── Or          a or b                              → event_expression_without_edge, each ✗
/// ├── Comma       a, b                                → event_expression_without_edge, each ✗
/// ├── Paren       (a)                                 → event_expression_without_edge
/// └── Sequence    s                                   not RTL
/// ```
fn event_expression_without_edge(
    tree: &SyntaxTree,
    event: &EventExpression,
) -> Result<(), std::string::String> {
    match event {
        // `a`, `a iff en`, `posedge clk`
        EventExpression::Expression(expression) => match &expression.nodes {
            // `a`, a change of `a`
            (None, _, None) => todo!(),
            // `a iff en`
            (None, _, Some(_)) => todo!(),
            // `posedge clk`, `negedge clk`, `edge clk`
            (Some(_), _, _) => Err(format!(
                "clock edge in {:?}",
                tree.get_str_trim(event).unwrap_or_default()
            )),
        },
        // `a or b`, `a, b`
        EventExpression::Or(list) => {
            let (left, _, right) = &list.nodes;
            event_expression_without_edge(tree, left)?;
            event_expression_without_edge(tree, right)?;
            todo!()
        }
        EventExpression::Comma(list) => {
            let (left, _, right) = &list.nodes;
            event_expression_without_edge(tree, left)?;
            event_expression_without_edge(tree, right)?;
            todo!()
        }
        // `(a)`
        EventExpression::Paren(paren) => {
            let (_, inner, _) = &paren.nodes.0.nodes;
            event_expression_without_edge(tree, inner)
        }
        // `s`, a sequence instance
        EventExpression::Sequence(_) => Err(rejected(tree, event)),
    }
}

/// The variable of the event identifier `event` at the head of an always block, in the
/// syntax tree `tree` it belongs to, looked up in the local scope `local`: an external,
/// interface or private variable, whose changes are the events, as named events are
/// rejected at their declaration.
///
/// ```text
/// HierarchicalEventIdentifier
/// └── HierarchicalIdentifier  (Option<$root>, Vec<(name, [i], .)>, name)
///                             e
///                             $root.e, a.b.e                      ✗
/// ```
fn event_identifier(
    local: &Local,
    tree: &SyntaxTree,
    event: &HierarchicalEventIdentifier,
) -> Result<Var, std::string::String> {
    let (identifier,) = &event.nodes;
    match &identifier.nodes {
        // `e`
        (None, path, identifier) if path.is_empty() => {
            let Some(name) = tree.get_str_trim(identifier) else {
                return Err(format!("no text for the name {:?}", identifier));
            };
            match local.get(name) {
                Some(
                    Entry::Extl { var, .. } | Entry::Intf { var, .. } | Entry::Prvt { var, .. },
                ) => Ok(*var),
                Some(Entry::Const(_)) => Err(format!("{:?} is not a variable", name)),
                None => Err(format!("undeclared name {:?}", name)),
            }
        }
        // `$root.e`, `a.b.e`
        _ => todo!(),
    }
}

/// The block of the statement or null `body`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`, as
/// [`statement`]: the variables it reads, those it writes, and the block from the values
/// of the read to those of the written. The null statement reads and writes nothing.
///
/// ```text
/// StatementOrNull
/// ├── Statement                q <= d              → statement
/// └── Attribute  (attributes, ;)  ;                the empty block
/// ```
fn statement_or_null(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &StatementOrNull,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    match body {
        // `q <= d`
        StatementOrNull::Statement(body) => statement(global, local, tree, body),
        // `;`, with its attributes, hints to tools
        StatementOrNull::Attribute(_) => Ok((Vec::new(), Vec::new(), String::identity([]))),
    }
}

/// The block of the statement `statement` of an always block, in the syntax tree `tree`
/// it belongs to, elaborated in the global scope `global` and the local scope `local`,
/// the same in every kind of always block: the variables it reads, those it writes, and
/// the block from the values of the read to those of the written. A variable written on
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
///     ├── ProceduralTimingControlStatement  #2 y = a, @(e) y = a        not RTL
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
fn statement(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    statement: &Statement,
) -> Result<(Vec<Var>, Vec<Var>, String<Words, BV>), std::string::String> {
    // the label names the statement, and the attributes are hints to tools
    let (_label, _attributes, item) = &statement.nodes;
    match item {
        StatementItem::BlockingAssignment(_) => todo!(),
        StatementItem::SeqBlock(_) => todo!(),
        StatementItem::ConditionalStatement(_) => todo!(),
        StatementItem::CaseStatement(_) => todo!(),
        StatementItem::LoopStatement(_) => todo!(),
        StatementItem::NonblockingAssignment(_)
        | StatementItem::IncOrDecExpression(_)
        | StatementItem::SubroutineCallStatement(_)
        | StatementItem::JumpStatement(_) => todo!(),
        _ => Err(rejected(tree, item)),
    }
}
