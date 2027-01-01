//! Statements: the bodies of procedural blocks, elaborated into tapes.

use crate::expression::{Expr, synth_word};
use crate::scope::{Global, Local};
use crate::{BV, Step, Var, Words, event, rejected, variable_lvalue};
use base::mono::{Boundary, Mono};
use sv_parser::{
    BlockingAssignment, NonblockingAssignment, ProceduralTimingControl,
    ProceduralTimingControlStatement, Statement, StatementItem, StatementOrNull, SyntaxTree,
};

/// A string diagram of a design, in this module: a circuit over the sorts and the
/// operations of the design; the strings of `std` are written in full, as
/// `std::string::String`.
type String = dataflow::string::String<Words, BV>;

/// A tape of a design, in this module: its summands are the paths through a procedural
/// block, and its steps [`Step`]s over the sorts and the operations of the design.
pub(crate) type Tape = dataflow::tape::Tape<Words, Step>;

/// A statement of a procedural block, elaborated, as an atom of a reactive module: the
/// tape of its paths, from the values of the variables it reads latched or awaits, in any
/// order, to those of the variables it controls, those it writes by blocking assignments
/// followed by those it writes by nonblocking ones, side by side along every path:
///
/// ```text
/// tape : input -> blocking ⊗ nonblocking
/// ```
///
/// where each list stands for the tuple of the sorts of its variables, in order.
pub(crate) struct Stmt {
    /// The tape from the values of `input` to those of `blocking`, followed by those of
    /// `nonblocking`.
    pub(crate) tape: Tape,
    /// The variables it reads, one for each input of the tape, in order.
    pub(crate) input: Vec<Var>,
    /// Whether it awaits each variable of `input`, of the same round, rather than reading
    /// it latched, of the round before.
    pub(crate) wait: Vec<bool>,
    /// The variables it writes by blocking assignments, at once, so that the statements
    /// after it read the values it writes: the first outputs of the tape, in order.
    pub(crate) blocking: Vec<Var>,
    /// The variables it writes by nonblocking assignments, at the end of the round, so
    /// that the statements after it still read the values before: the last outputs of the
    /// tape, in order. None is in `blocking`, as no register is written both ways.
    pub(crate) nonblocking: Vec<Var>,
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
            blocking: vec![var],
            nonblocking: vec![],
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
            blocking: vec![],
            nonblocking: vec![var],
        }
    }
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
            tape: Tape::identity([Mono::unit()]),
            input: Vec::new(),
            wait: Vec::new(),
            blocking: Vec::new(),
            nonblocking: Vec::new(),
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
}
