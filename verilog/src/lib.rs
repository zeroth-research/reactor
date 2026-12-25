//! Verilog front end, on top of `sv-parser`.
//!
//! # Two-valued words
//!
//! Every value of a design is a word of `0` and `1` bits, as in SMT-LIB's bit-vectors:
//! the elaboration assumes that no bit is `x` or `z`. Under this assumption, the case
//! equalities `===` and `!==` are the equalities `==` and `!=`, and every other
//! operator takes its two-valued meaning, which four-valued bits would change: an `x`
//! operand of an arithmetic operator makes the whole result `x`, bitwise operators
//! combine `x` bit by bit, comparisons and logical operators write a third, unknown,
//! truth value, and an unknown condition merges the branches of `?:`.
//!
//! RTL writes `x` and `z` in a few places only, each to be elaborated on its own
//! terms rather than as a value: an assigned `x` is a don't-care, which synthesis may
//! take as any value; the `x`, `z`, and `?` bits of the constant operand of `==?`,
//! `!=?`, `casez`, and `casex` are wildcards, which mask the comparison; and `z`
//! describes tristate drivers. Elsewhere, as an operand of a computation, `x` and `z`
//! describe simulation, and are not RTL.

pub mod scope;

/// The operations of a design, those of `QF_BV`, on matrices held in torch tensors.
pub type BV = theory::BV<theory::torch::Tensor>;

/// The sorts of a design: every signal is a word, or a matrix of words.
pub type Words = theory::Words;

/// A variable of a design.
pub type Var = reactive::Var<Words>;

/// The value of an expression of a design: the diagram from the values it awaits to
/// its value, a word, and its signedness, which Verilog determines from the operands
/// alone, and which decides how the operands extend, compare, divide, and shift right.
#[derive(Clone, Debug)]
pub enum Expr {
    Signed(String<Words, BV>),
    Unsigned(String<Words, BV>),
}

impl Expr {
    /// The signed value of the word operation `op` applied to the values `args`, each cast
    /// to the sort `op` reads, as [`cast`]; fails unless `args`, once cast, are what `op`
    /// reads; `op` must write a word, which debug builds check.
    pub fn signed(
        op: impl Into<theory::word::BV<theory::torch::Tensor>>,
        args: String<Words, BV>,
    ) -> Result<Self, std::string::String> {
        let op = String::lift(BV::Word(op.into()));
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
        args: String<Words, BV>,
    ) -> Result<Self, std::string::String> {
        let op = String::lift(BV::Word(op.into()));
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
        args: String<Words, BV>,
    ) -> Result<Self, std::string::String> {
        let op = String::lift(BV::Word(op.into()));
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
        args: String<Words, BV>,
    ) -> Result<Self, std::string::String> {
        let op = String::lift(BV::Bool(op.into()));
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
fn cast(from: Mono<Words>, into: Mono<Words>) -> String<Words, BV> {
    debug_assert_eq!(from.len(), into.len());
    from.into_iter()
        .zip(into)
        .map(|(sort, read)| match (sort, read) {
            (Words::Bool(_), Words::Word(w)) => bool_to_word(w),
            (Words::Word(w), Words::Bool(_)) => word_to_bool(w),
            (sort, read) => {
                debug_assert_eq!(sort, read, "cannot read {:?} as {:?}", sort, read);
                String::identity([sort])
            }
        })
        .product()
}

/// The diagram reading a word of the sort `w` as a boolean of its shape: true when it is
/// nonzero, by `Ne(x, Zero)`.
fn word_to_bool(w: Word) -> String<Words, BV> {
    let ne = theory::word::Ne::with_dom([w, w]).expect("a comparison of equal words");
    (String::identity([w.into()]) * zero([w]))
        .then(String::lift(BV::Word(ne.into())))
        .expect("the word and its zero, compared")
}

/// The diagram reading a boolean of the shape of `w` as a word of the sort `w`: `1` when it
/// is true and `0` otherwise, the 1-bit word `Ite(c, Ones, Zero)` zero-extended to the
/// width of `w`, as Verilog reads a 1-bit unsigned value as a wider word.
fn bool_to_word(w: Word) -> String<Words, BV> {
    let b = theory::bool::Bool::new(w.shape()).expect("a boolean of the shape of a word");
    let bit = Word::new(1, w.shape()).expect("a 1-bit word of the shape of a word");
    let ite = theory::word::Ite::with_dom([b.into(), bit.into(), bit.into()])
        .expect("a choice between words of the shape of the boolean");
    let choice = (String::identity([b.into()]) * ones([bit]) * zero([bit]))
        .then(String::lift(BV::Word(ite.into())))
        .expect("the boolean, one, and zero, chosen between");
    if w.width() > 1 {
        let extend = zero_extend(w.width() - 1, [bit]);
        choice.then(extend).expect("the bit, zero-extended")
    } else {
        choice
    }
}

/// The diagram of the word of the sort `w` whose bits are all zeros, reading nothing.
fn zero(w: [Word; 1]) -> String<Words, BV> {
    let zero = theory::word::Zero::with_cod(w).expect("the zero of any word");
    String::lift(BV::Word(zero.into()))
}

/// The diagram of the word of the sort `w` whose bits are all ones, reading nothing.
fn ones(w: [Word; 1]) -> String<Words, BV> {
    let ones = theory::word::Ones::with_cod(w).expect("the ones of any word");
    String::lift(BV::Word(ones.into()))
}

/// The diagram of the zero extension of a word of the sort `w` by `i` bits, which reads
/// it as unsigned, `unsigned::Extend(i)`.
fn zero_extend(i: usize, w: [Word; 1]) -> String<Words, BV> {
    let extend = theory::word::unsigned::Extend::with_dom(i, w).expect("a zero extension");
    String::lift(BV::Word(extend.into()))
}

/// The diagram of the bits `i` down to `j` of a word of the sort `w`, `Extract(i, j)`; it
/// requires `j ≤ i` below the width of `w`.
fn extract(i: usize, j: usize, w: [Word; 1]) -> String<Words, BV> {
    let extract = theory::word::Extract::with_dom(i, j, w).expect("bits within a word");
    String::lift(BV::Word(extract.into()))
}

/// A reactive module of a design.
pub type Module = reactive::Module<String<Words, BV>, String<Words, BV>, String<Words, BV>, Words>;

use base::mono::{Boundary, Mono};
use dataflow::string::String;
use scope::{Entry, Global, Local};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use sv_parser::{
    AlwaysKeyword, AnsiPortDeclaration, AnsiPortDeclarationNet, AnsiPortDeclarationVariable,
    ConditionalExpression, ConstantExpression, ConstantFunctionCall, ConstantMintypmaxExpression,
    ConstantParamExpression, ConstantPrimary, ConstantPrimaryMintypmaxExpression,
    ConstantPrimaryPsParameter, ContinuousAssign, DataDeclaration, DataType, DataTypeOrImplicit,
    DecimalNumber, EdgeIdentifier, EventControl, EventExpression, Expression, ExpressionBinary,
    ExpressionUnary, HierarchicalEventIdentifier, IntegralNumber, Iter, ListOfParamAssignments,
    ListOfPortDeclarations, LocalParameterDeclaration, ModuleCommonItem, ModuleDeclaration,
    ModuleInstantiation, ModuleOrGenerateItem, ModuleOrGenerateItemDeclaration, NetDeclAssignment,
    NetDeclaration, NetLvalue, NetPortHeaderOrInterfacePortHeader, NetPortType, NetType,
    NonPortModuleItem, Number, PackageOrGenerateItemDeclaration, PackedDimension,
    ParameterDeclaration, ParameterPortDeclaration, ParameterPortList, PortDirection, Primary,
    PrimaryLiteral, ProceduralTimingControl, PsOrHierarchicalNetIdentifier,
    PsOrHierarchicalTfIdentifier, PsParameterIdentifier, RefNode, RefNodes, Signing, Statement,
    StatementItem, StatementOrNull, SubroutineCall, SyntaxTree, VarDataType,
    VariableDeclAssignment, VariableLvalue, parse_sv,
};
use theory::bool;
use theory::word::{self, Add, And, Mul, Or, Shl, Sub, Word, Xnor, Xor, signed, unsigned};

/// Parses the files `paths` into their syntax trees, one per file, in order.
///
/// Each file is parsed with no include directories and no predefined macros, and the
/// macros a file defines are not carried to the next. A general front end would take
/// the include directories, searched by `` `include``, and the predefined macros, as
/// `+define+` on a command line, and would thread the macros through the files in
/// order, passing those `parse_sv` returns for one file to the next.
pub fn parse<P: AsRef<Path>>(paths: &[P]) -> Result<Vec<SyntaxTree>, std::string::String> {
    let includes: Vec<PathBuf> = Vec::new();
    let mut trees = Vec::new();
    for path in paths {
        let (tree, _defines) = parse_sv(path.as_ref(), &HashMap::new(), &includes, false, false)
            .map_err(|e| format!("{:?}: {:?}", path.as_ref(), e))?;
        trees.push(tree);
    }
    Ok(trees)
}

/// The reactive module of the design in the files `paths`, elaborated from the module
/// named `top`.
pub fn module<P: AsRef<Path>>(paths: &[P], top: &str) -> Result<Module, std::string::String> {
    let trees = parse(paths)?;
    let global = Global::new(&trees)?;
    let Some(&(tree, declaration)) = global.modules.get(top) else {
        return Err(format!("no module {:?}", top));
    };
    let mut local = Local { frames: Vec::new() };
    module_declaration(&global, &mut local, tree, declaration)
}

/// The reactive module of the module declaration `declaration`, in the syntax tree
/// `tree` it belongs to, elaborated in the global scope `global` and the local scope
/// `local` of its instance. The parameters and the ports are declared in the module's
/// scope, then each item of the body, in source order, each a reactive module. The
/// module is their composition, observing the inputs, as its external variables, and
/// the outputs, as its interface variables; every other variable is private.
///
/// ```text
/// NonPortModuleItem
/// ├── ModuleOrGenerateItem
/// │   ├── ModuleItem  (attributes, ModuleCommonItem)
/// │   │                                    → module_item
/// │   ├── Module  (attributes, ModuleInstantiation)
/// │   │                                    → module_instantiation
/// │   ├── Gate  (attributes, GateInstantiation)
/// │   │                                    and g (y, a, b)
/// │   ├── Parameter  (attributes, ParameterOverride)
/// │   │                                    defparam c.N = 8            ✗
/// │   └── Udp  (attributes, UdpInstantiation)
/// │                                        prim u (y, a, b)            not RTL
/// ├── TimeunitsDeclaration                 timeunit 1ns                ignored
/// ├── GenerateRegion                       generate ... endgenerate
/// ├── SpecifyBlock                         specify ... endspecify      not RTL
/// ├── Specparam                            specparam D = 1             not RTL
/// ├── ProgramDeclaration                   program ... endprogram      not RTL
/// ├── ModuleDeclaration                    module ... endmodule        ✗
/// └── InterfaceDeclaration                 interface ... endinterface  ✗
/// ```
fn module_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &ModuleDeclaration,
) -> Result<Module, std::string::String> {
    let ModuleDeclaration::Ansi(declaration) = declaration else {
        todo!()
    };
    // the timeunits only scale delays, which are not supported
    let (header, _timeunits, items, _, _) = &declaration.nodes;
    // the attributes are hints to tools, and the lifetime only concerns the tasks and
    // functions declared within, which are not supported
    let (_attributes, _, _lifetime, _, imports, parameters, ports, _) = &header.nodes;
    if !imports.is_empty() {
        todo!()
    }
    local.push();

    if let Some(parameters) = parameters {
        parameter_port_list(global, local, tree, parameters)?;
    }
    let (inputs, outputs) = match ports {
        Some(ports) => list_of_port_declarations(global, local, tree, ports)?,
        None => (Vec::new(), Vec::new()),
    };
    let mut modules = Vec::new();
    for item in items {
        match item {
            // the attributes are hints to tools
            NonPortModuleItem::ModuleOrGenerateItem(item) => match item.as_ref() {
                ModuleOrGenerateItem::ModuleItem(item) => {
                    modules.push(module_item(global, local, tree, &item.nodes.1)?);
                }
                ModuleOrGenerateItem::Module(_) => todo!(),
                ModuleOrGenerateItem::Gate(_) => todo!(),
                // `defparam c.N = 8`
                ModuleOrGenerateItem::Parameter(_) => todo!(),
                _ => return Err(rejected(tree, item.as_ref())),
            },
            // `generate ... endgenerate`
            NonPortModuleItem::GenerateRegion(_) => todo!(),
            // the timeunits only scale delays, which are not supported
            NonPortModuleItem::TimeunitsDeclaration(_) => {}
            // nested modules and interfaces
            NonPortModuleItem::ModuleDeclaration(_)
            | NonPortModuleItem::InterfaceDeclaration(_) => {
                todo!()
            }
            _ => return Err(rejected(tree, item)),
        }
    }
    Module::compose(modules)?.observe(inputs.into_iter().chain(outputs))
}

/// The reactive module of the module item `item`, in the syntax tree `tree` it belongs
/// to, elaborated in the global scope `global` and the local scope `local`, in whose
/// current scope it declares.
///
/// ```text
/// ModuleCommonItem
/// ├── ModuleOrGenerateItemDeclaration      → module_or_generate_item_declaration
/// ├── ContinuousAssign                     → continuous_assign
/// ├── AlwaysConstruct  (AlwaysKeyword, Statement)
/// │   ├── AlwaysComb                       always_comb y = a & b       → always_comb
/// │   ├── AlwaysFf                         always_ff @(posedge clk) q <= d  → always_ff
/// │   ├── AlwaysLatch                      always_latch if (en) q = d  → always_latch
/// │   └── Always                           always @(posedge clk) q <= d, always @* y = a → always
/// ├── LoopGenerateConstruct                for (genvar i = 0; i < N; i++) ...
/// ├── ConditionalGenerateConstruct         if (N > 1) ..., case (M) ...
/// ├── InterfaceInstantiation               bus_if b ()                 ✗
/// ├── NetAlias                             alias a = b                 ✗
/// ├── ElaborationSystemTask                $error("bad N")             ✗
/// ├── ProgramInstantiation                 test t ()                   not RTL
/// ├── AssertionItem                        assert property (p)         not RTL
/// ├── BindDirective                        bind m checker c (.*)       not RTL
/// ├── InitialConstruct                     initial ...                 not RTL
/// └── FinalConstruct                       final ...                   not RTL
/// ```
fn module_item(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    item: &ModuleCommonItem,
) -> Result<Module, std::string::String> {
    match item {
        ModuleCommonItem::ModuleOrGenerateItemDeclaration(declaration) => {
            module_or_generate_item_declaration(global, local, tree, declaration)
        }
        ModuleCommonItem::ContinuousAssign(assign) => {
            continuous_assign(global, local, tree, assign)
        }
        ModuleCommonItem::AlwaysConstruct(construct) => match &construct.nodes {
            (AlwaysKeyword::AlwaysComb(_), body) => always_comb(global, local, tree, body),
            (AlwaysKeyword::AlwaysFf(_), body) => always_ff(global, local, tree, body),
            (AlwaysKeyword::AlwaysLatch(_), body) => always_latch(global, local, tree, body),
            (AlwaysKeyword::Always(_), body) => always(global, local, tree, body),
        },
        ModuleCommonItem::LoopGenerateConstruct(_) => todo!(),
        ModuleCommonItem::ConditionalGenerateConstruct(_) => todo!(),
        // `bus_if b ()`, `alias a = b`, `$error("bad N")`
        ModuleCommonItem::InterfaceInstantiation(_)
        | ModuleCommonItem::NetAlias(_)
        | ModuleCommonItem::ElaborationSystemTask(_) => todo!(),
        _ => Err(rejected(tree, item)),
    }
}

/// The reactive module of the body `body` of an `always_comb`, in the syntax tree `tree`
/// it belongs to, elaborated in the global scope `global` and the local scope `local`:
/// a combinational module, awaiting what it reads, so that a variable it reads and
/// writes is a loop.
fn always_comb(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<Module, std::string::String> {
    let (read, write, block) = statement(global, local, tree, body)?;
    Module::combinatorial(write, read, block)
}

/// The reactive module of the body `body` of an `always_latch`, or of a plain `always`
/// without an edge, in the syntax tree `tree` it belongs to, elaborated in the global
/// scope `global` and the local scope `local`: combinational logic, awaiting what it
/// reads, but for a variable written on some paths only, which it reads latched, and
/// keeps on the others, as a latch.
fn always_latch(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<Module, std::string::String> {
    let (read, write, block) = statement(global, local, tree, body)?;
    // awaiting `read`, but reading latched the variables `write` keeps on some paths
    todo!()
}

/// The reactive module of the body `body` of an `always_ff`, or of a plain `always`
/// under a clock edge, in the syntax tree `tree` it belongs to, elaborated in the global
/// scope `global` and the local scope `local`: a sequential module, whose rounds are the
/// edges of the clock, reading the latched values of what it reads.
fn always_ff(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<Module, std::string::String> {
    let (read, write, next) = event_control_with_edge(global, local, tree, body)?;
    todo!()
}

/// The reactive module of the body `body` of a plain `always`, in the syntax tree `tree`
/// it belongs to, elaborated in the global scope `global` and the local scope `local`,
/// by the event control at its head: with an edge, flip-flops, as `always_ff`; without,
/// combinational logic, latches included, as `always_latch`.
///
/// ```text
/// Statement  (Option<(label, :)>, attributes, StatementItem)
/// └── ProceduralTimingControlStatement  (ProceduralTimingControl, StatementOrNull)
///     └── ProceduralTimingControl
///         with an edge      @(posedge clk) q <= d                → always_ff
///         without           @* y = a, @(a or b) y = a, @a y = a  → event_control_without_edge
/// ```
fn always(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    body: &Statement,
) -> Result<Module, std::string::String> {
    if has_control_edge(body) {
        return always_ff(global, local, tree, body);
    }

    // as always_latch: the event control at the head is checked and left out, as
    // the body runs again on a change of what it reads
    let (read, write, block) = event_control_without_edge(global, local, tree, body)?;
    todo!()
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
fn has_control_edge(body: &Statement) -> bool {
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

/// The reactive module of the continuous assignment `assign`, in the syntax tree `tree`
/// it belongs to, elaborated in the global scope `global` and the local scope `local`:
/// the composition of a combinational module for each of its assignments, driving the
/// variable on the left with the expression on the right.
///
/// ```text
/// ContinuousAssign
/// ├── Net  (assign, Option<DriveStrength>, Option<Delay3>, ListOfNetAssignments)
/// │   ├── DriveStrength              (strong0, weak1)                not RTL
/// │   ├── Delay3                     #2                              ✗
/// │   └── List<NetAssignment>  (NetLvalue, =, Expression)
/// │                                  assign y = a & b, z = a | b     → net_lvalue
/// └── Variable  (assign, Option<DelayControl>, ListOfVariableAssignments)
///     ├── DelayControl               #2                              ✗
///     └── List<VariableAssignment>  (VariableLvalue, =, Expression)
///                                    assign y = a & b                → variable_lvalue
/// ```
fn continuous_assign(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    assign: &ContinuousAssign,
) -> Result<Module, std::string::String> {
    match assign {
        ContinuousAssign::Net(net) => match &net.nodes {
            (_, None, None, assignments, _) => {
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    let (lvalue, _, driver) = &assignment.nodes;
                    let var = net_lvalue(local, tree, lvalue)?;
                    let (wait, Expr::Signed(assign) | Expr::Unsigned(assign)) =
                        expression(global, local, tree, driver)?;
                    modules.push(Module::combinatorial([var], wait, assign)?);
                }
                Module::compose(modules)
            }
            // drive strengths
            (_, Some(_), _, _, _) => Err(rejected(tree, assign)),
            _ => todo!(),
        },
        ContinuousAssign::Variable(variable) => match &variable.nodes {
            (_, None, assignments, _) => {
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    let (lvalue, _, driver) = &assignment.nodes;
                    let var = variable_lvalue(local, tree, lvalue)?;
                    let (wait, Expr::Signed(assign) | Expr::Unsigned(assign)) =
                        expression(global, local, tree, driver)?;
                    modules.push(Module::combinatorial([var], wait, assign)?);
                }
                Module::compose(modules)
            }
            _ => todo!(),
        },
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
/// local scope `local`, as [`expression`]: the variables it reads, and the block from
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
                let (read, clk) = expression(global, local, tree, clk)?;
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
                Some(Entry::Extl(var) | Entry::Intf(var) | Entry::Prvt(var)) => Ok(*var),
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

/// The variable of the net on the left of an assignment, `lvalue`, in the syntax tree
/// `tree` it belongs to, looked up in the local scope `local`: an interface or private
/// variable, which the module controls.
///
/// ```text
/// NetLvalue
/// ├── Identifier  (PsOrHierarchicalNetIdentifier, ConstantSelect)
/// │   ├── PackageScope  (Option<PackageScope>, NetIdentifier)
/// │   │                 None                 y
/// │   │                 Some                 pkg::y                  ✗
/// │   ├── HierarchicalNetIdentifier          a.b.y                   ✗
/// │   └── ConstantSelect                     y[0], y[3:0], y.a       ✗ if any
/// ├── Lvalue                                 {y, z}                  ✗
/// └── Pattern                                '{y, z}                 ✗
/// ```
fn net_lvalue(
    local: &Local,
    tree: &SyntaxTree,
    lvalue: &NetLvalue,
) -> Result<Var, std::string::String> {
    match lvalue {
        NetLvalue::Identifier(lvalue) => match &lvalue.nodes {
            (PsOrHierarchicalNetIdentifier::PackageScope(identifier), select) => {
                match (&identifier.nodes, &select.nodes) {
                    ((None, identifier), (None, bits, None)) if bits.nodes.0.is_empty() => {
                        let Some(name) = tree.get_str_trim(identifier) else {
                            return Err(format!("no text for the name {:?}", identifier));
                        };
                        match local.get(name) {
                            Some(Entry::Intf(var) | Entry::Prvt(var)) => Ok(*var),
                            Some(Entry::Const(_) | Entry::Extl(_)) => {
                                Err(format!("{:?} is not assignable", name))
                            }
                            None => Err(format!("undeclared name {:?}", name)),
                        }
                    }
                    _ => todo!(),
                }
            }
            _ => todo!(),
        },
        _ => todo!(),
    }
}

/// The variable on the left of an assignment, `lvalue`, in the syntax tree `tree` it
/// belongs to, looked up in the local scope `local`: an interface or private variable,
/// which the module controls.
///
/// ```text
/// VariableLvalue
/// ├── Identifier  (Option<scope>, HierarchicalVariableIdentifier, Select)
/// │   ├── Option<scope>                      this.y, pkg::y          ✗ if Some
/// │   ├── HierarchicalVariableIdentifier
/// │   │   └── (Option<$root>, Vec<(name, [i], .)>, name)
/// │   │                                      y                       a.b.y ✗
/// │   └── Select                             y[0], y[3:0], y.a       ✗ if any
/// ├── Lvalue                                 {y, z}                  ✗
/// ├── Pattern                                '{y, z}                 ✗
/// └── StreamingConcatenation                 {>>{y, z}}              ✗
/// ```
fn variable_lvalue(
    local: &Local,
    tree: &SyntaxTree,
    lvalue: &VariableLvalue,
) -> Result<Var, std::string::String> {
    match lvalue {
        VariableLvalue::Identifier(lvalue) => match &lvalue.nodes {
            (None, identifier, select) => match (&identifier.nodes.0.nodes, &select.nodes) {
                ((None, path, identifier), (None, bits, None))
                    if path.is_empty() && bits.nodes.0.is_empty() =>
                {
                    let Some(name) = tree.get_str_trim(identifier) else {
                        return Err(format!("no text for the name {:?}", identifier));
                    };
                    match local.get(name) {
                        Some(Entry::Intf(var) | Entry::Prvt(var)) => Ok(*var),
                        Some(Entry::Const(_) | Entry::Extl(_)) => {
                            Err(format!("{:?} is not assignable", name))
                        }
                        None => Err(format!("undeclared name {:?}", name)),
                    }
                }
                _ => todo!(),
            },
            _ => todo!(),
        },
        _ => todo!(),
    }
}

/// Declares, in the current scope of `local`, the names of the module or generate item
/// declaration `declaration`, in the syntax tree `tree` it belongs to, elaborated in the
/// global scope `global` and the local scope `local`. The reactive module of the
/// assignments of a net declaration, as `wire w = a & b`; the empty module otherwise.
///
/// ```text
/// ModuleOrGenerateItemDeclaration
/// ├── PackageOrGenerateItemDeclaration
/// │   ├── NetDeclaration                   → net_declaration
/// │   ├── DataDeclaration                  → data_declaration
/// │   ├── LocalParameterDeclaration        → local_parameter_declaration
/// │   ├── ParameterDeclaration             → parameter_declaration
/// │   ├── Empty                            ;                           ignored
/// │   ├── TaskDeclaration                  task t; ... endtask         ✗
/// │   ├── FunctionDeclaration              function f; ... endfunction ✗
/// │   ├── CheckerDeclaration               checker c; ... endchecker   not RTL
/// │   ├── DpiImportExport                  import "DPI-C" function f   not RTL
/// │   ├── ExternConstraintDeclaration      constraint C::c { ... }     not RTL
/// │   ├── ClassDeclaration                 class C; ... endclass       not RTL
/// │   ├── InterfaceClassDeclaration        interface class C; ...      not RTL
/// │   ├── ClassConstructorDeclaration      function C::new; ...        not RTL
/// │   ├── CovergroupDeclaration            covergroup g; ... endgroup  not RTL
/// │   └── AssertionItemDeclaration         property p; ..., sequence s; ..., let l = e
/// │                                                                    not RTL
/// ├── GenvarDeclaration                    genvar i
/// ├── ClockingDeclaration                  clocking cb @(posedge clk); ... endclocking
/// │                                                                    not RTL
/// ├── Clocking                             default clocking cb;        not RTL
/// └── Disable                              default disable iff rst;    not RTL
/// ```
fn module_or_generate_item_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &ModuleOrGenerateItemDeclaration,
) -> Result<Module, std::string::String> {
    match declaration {
        ModuleOrGenerateItemDeclaration::PackageOrGenerateItemDeclaration(declaration) => {
            match declaration.as_ref() {
                PackageOrGenerateItemDeclaration::NetDeclaration(declaration) => {
                    net_declaration(global, local, tree, declaration)
                }
                PackageOrGenerateItemDeclaration::DataDeclaration(declaration) => {
                    data_declaration(global, local, tree, declaration)
                }
                PackageOrGenerateItemDeclaration::LocalParameterDeclaration(declaration) => {
                    let (declaration, _) = declaration.as_ref();
                    local_parameter_declaration(global, local, tree, declaration)?;
                    Ok(Module::empty())
                }
                // overridable only where the module has no parameter port list, which
                // instantiations do not override yet
                PackageOrGenerateItemDeclaration::ParameterDeclaration(declaration) => {
                    let (declaration, _) = declaration.as_ref();
                    parameter_declaration(global, local, tree, declaration)?;
                    Ok(Module::empty())
                }
                // a stray `;`, declaring nothing
                PackageOrGenerateItemDeclaration::Empty(_) => Ok(Module::empty()),
                // `task t; ... endtask`, `function f; ... endfunction`
                PackageOrGenerateItemDeclaration::TaskDeclaration(_)
                | PackageOrGenerateItemDeclaration::FunctionDeclaration(_) => todo!(),
                _ => Err(rejected(tree, declaration.as_ref())),
            }
        }
        ModuleOrGenerateItemDeclaration::GenvarDeclaration(_) => todo!(),
        _ => Err(rejected(tree, declaration)),
    }
}

/// Declares, in the current scope of `local`, each variable of the data declaration
/// `declaration`, in the syntax tree `tree` it belongs to, as a fresh private variable
/// of the instance, of the sort of its type, evaluated in the global scope `global` and
/// the local scope `local`. The composition of the modules of its variables, of
/// [`variable_decl_assignment`].
///
/// ```text
/// DataDeclaration
/// ├── Variable  (Option<Const>, Option<Var>, Option<Lifetime>, DataTypeOrImplicit,
/// │              ListOfVariableDeclAssignments)
/// │   ├── Const                      const                           ✗
/// │   ├── Var                        var                             ignored
/// │   ├── Lifetime                   static, automatic               ✗
/// │   └── ListOfVariableDeclAssignments
/// │       └── List<VariableDeclAssignment>  r, r = 0           → variable_decl_assignment
/// ├── TypeDeclaration                typedef logic [7:0] byte_t      ✗
/// ├── PackageImportDeclaration       import pkg::*                   ✗
/// └── NetTypeDeclaration             nettype logic n                 ✗
/// ```
fn data_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &DataDeclaration,
) -> Result<Module, std::string::String> {
    match declaration {
        // a variable, neither constant nor of a given lifetime; `var` only says it is one
        DataDeclaration::Variable(declaration) => match &declaration.nodes {
            (None, _, None, dtype, assignments, _) => {
                let dtype = data_type_or_implicit(global, local, tree, dtype)?;
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    modules.push(variable_decl_assignment(
                        global, local, tree, dtype, assignment,
                    )?);
                }
                Module::compose(modules)
            }
            _ => todo!(),
        },
        _ => todo!(),
    }
}

/// Declares, in the current scope of `local`, the variable of the variable declaration
/// assignment `assignment`, in the syntax tree `tree` it belongs to, as a fresh private
/// variable of the instance, of the sort `dtype`, with its initial value, if any, which
/// must be constant. The empty module: the variable is written by the `always` block, or
/// the `assign`, that drives it, whose atom takes the initial value.
///
/// ```text
/// VariableDeclAssignment
/// ├── Variable  (VariableIdentifier, Vec<VariableDimension>, Option<(=, Expression)>)
/// │   ├── VariableIdentifier         r
/// │   ├── Vec<VariableDimension>     [3:0]                           ✗ if any
/// │   └── Option<(=, Expression)>
/// │       ├── None                   r                               the empty module
/// │       └── Some                   r = 0                           its initial value
/// ├── DynamicArray                   a[] = new[4]                    not RTL
/// └── Class                          c = new                         not RTL
/// ```
fn variable_decl_assignment(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    dtype: Words,
    assignment: &VariableDeclAssignment,
) -> Result<Module, std::string::String> {
    match assignment {
        // a name, without dimensions
        VariableDeclAssignment::Variable(variable) => match &variable.nodes {
            (identifier, dimensions, initializer) if dimensions.is_empty() => {
                let Some(name) = tree.get_str_trim(identifier) else {
                    return Err(format!("no text for the variable name {:?}", identifier));
                };
                let var = Var::new(dtype);
                match initializer {
                    None => local.insert(name, Entry::Prvt(var))?,
                    // `r = 0`, the initial value of `r`, for the atom that controls it: a
                    // constant, evaluated before `r` is declared
                    Some((_, init)) => {
                        let (wait, Expr::Signed(init_block) | Expr::Unsigned(init_block)) =
                            expression(global, local, tree, init)?;
                        if !wait.is_empty() {
                            return Err(format!("non-constant initial value of {:?}", name));
                        }
                        local.insert_with_init(name, Entry::Prvt(var), init_block)?;
                    }
                }
                Ok(Module::empty())
            }
            _ => todo!(),
        },
        _ => Err(rejected(tree, assignment)),
    }
}

/// Declares, in the current scope of `local`, each net of the net declaration
/// `declaration`, in the syntax tree `tree` it belongs to, as a fresh private variable
/// of the instance, of the sort of its type, evaluated in the global scope `global` and
/// the local scope `local`. The reactive module of the assignments of the nets, as
/// `wire w = a & b`, each driving its net as `assign w = a & b` would; the
/// empty module if there are none.
///
/// ```text
/// NetDeclaration
/// ├── NetType  (NetType, Option<Strength>, Option<VectorScalar>, DataTypeOrImplicit,
/// │             Option<Delay3>, ListOfNetDeclAssignments)
/// │   ├── NetType                    wire                            wire [7:0] w
/// │   │                              tri, wand, ...                  ✗
/// │   │                              trireg                          not RTL
/// │   ├── Strength                   (strong0, weak1), (small)       not RTL
/// │   ├── VectorScalar               vectored, scalared              ignored
/// │   ├── Delay3                     #2                              ✗
/// │   └── ListOfNetDeclAssignments
/// │       └── List<NetDeclAssignment>  w, w = a & b                 → net_decl_assignment
/// ├── NetTypeIdentifier              user-defined nettype            ✗
/// └── Interconnect                   interconnect w                  ✗
/// ```
fn net_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &NetDeclaration,
) -> Result<Module, std::string::String> {
    match declaration {
        // a `wire`, without strength or delay; `vectored` and `scalared` only restrict
        // the selects of the net
        NetDeclaration::NetType(declaration) => match &declaration.nodes {
            (NetType::Wire(_), None, _, dtype, None, assignments, _) => {
                let dtype = data_type_or_implicit(global, local, tree, dtype)?;
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    modules.push(net_decl_assignment(global, local, tree, dtype, assignment)?);
                }
                Module::compose(modules)
            }
            // charge storage, and strengths
            (NetType::Trireg(_), _, _, _, _, _, _) | (_, Some(_), _, _, _, _, _) => {
                Err(rejected(tree, declaration.as_ref()))
            }
            _ => todo!(),
        },
        _ => todo!(),
    }
}

/// Declares, in the current scope of `local`, the net of the net declaration assignment
/// `assignment`, in the syntax tree `tree` it belongs to, as a fresh private variable
/// of the instance, of the sort `dtype`. The reactive module of its assignment,
/// evaluated in the global scope `global` and the local scope `local`, as
/// `assign w = a & b` would; the empty module if it has none.
///
/// ```text
/// NetDeclAssignment  (NetIdentifier, Vec<UnpackedDimension>, Option<(=, Expression)>)
/// ├── NetIdentifier                  w
/// ├── Vec<UnpackedDimension>         [3:0]                           ✗ if any
/// └── Option<(=, Expression)>
///     ├── None                       w                               the empty module
///     └── Some                       w = a & b
/// ```
fn net_decl_assignment(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    dtype: Words,
    assignment: &NetDeclAssignment,
) -> Result<Module, std::string::String> {
    match &assignment.nodes {
        // a name, without unpacked dimensions
        (identifier, unpacked, driver) if unpacked.is_empty() => {
            let Some(name) = tree.get_str_trim(identifier) else {
                return Err(format!("no text for the net name {:?}", identifier));
            };
            let var = Var::new(dtype);
            local.insert(name, Entry::Prvt(var))?;
            match driver {
                None => Ok(Module::empty()),
                // `w = a & b`
                Some((_, driver)) => {
                    let (wait, Expr::Signed(assign) | Expr::Unsigned(assign)) =
                        expression(global, local, tree, driver)?;
                    Module::combinatorial([var], wait, assign)
                }
            }
        }
        _ => todo!(),
    }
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
fn expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<(Vec<Var>, Expr), std::string::String> {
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
) -> Result<(Vec<Var>, Expr), std::string::String> {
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
fn redxor(w: [Word; 1]) -> String<Words, BV> {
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
    let xor = String::lift(BV::Word(xor.into()));
    <String<Words, BV> as base::mono::Copy>::copy(w.into())
        .and_then(|copies| copies.then(hi * lo))
        .and_then(|halves| halves.then(xor))
        .and_then(|folded| folded.then(redxor([high])))
        .expect("the halves of a word, folded")
}

/// The diagram of the even parity of the bits of a word of the sort `w`: the boolean, of
/// its shape, that holds when an even number of them are set, the negation of
/// [`redxor`].
fn redxnor(w: [Word; 1]) -> String<Words, BV> {
    let [word] = w;
    let b = theory::bool::Bool::new(word.shape()).expect("a boolean of the shape of a word");
    let not = theory::bool::Not::with_dom([b]).expect("the negation of any boolean");
    let not = String::lift(BV::Bool(not.into()));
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
) -> Result<(Vec<Var>, Expr), std::string::String> {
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
) -> Result<(Vec<Var>, Expr), std::string::String> {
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
) -> Result<(Vec<Var>, Expr), std::string::String> {
    todo!()
}

/// The reactive module of the module instantiation `instantiation`, in the syntax tree
/// `tree` it belongs to, elaborated in the global scope `global`, where the module is
/// looked up, and the local scope `local`, where the parameter values and the port
/// connections are evaluated. The composition of its instances, each elaborated in a
/// fresh local scope of its own.
///
/// ```text
/// ModuleInstantiation  (ModuleIdentifier, Option<ParameterValueAssignment>, List<HierarchicalInstance>, ;)
/// │                     counter            #(.WIDTH(8))                       c1 (...), c2 (...)
/// ├── ParameterValueAssignment   #( Option<ListOfParameterAssignments> )
/// │   ├── Ordered                #(8, 4)
/// │   └── Named                  #(.WIDTH(8), .DEPTH())          an empty () keeps the default
/// └── HierarchicalInstance  (NameOfInstance, ( Option<ListOfPortConnections> ))
///     ├── NameOfInstance  (InstanceIdentifier, Vec<UnpackedDimension>)
///     │                    c                    [3:0]            an array of instances
///     └── ListOfPortConnections
///         ├── Ordered              (clk, rst, q)                 an empty entry is unconnected
///         └── Named
///             ├── Identifier       .clk(clk), .q(), .rst         .rst is short for .rst(rst)
///             └── Asterisk         .*                            connects every port by name
/// ```
fn module_instantiation(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    instantiation: &ModuleInstantiation,
) -> Result<Module, std::string::String> {
    todo!()
}

/// Declares, in the current scope of `local`, each parameter of the parameter port list
/// `parameters`, in the syntax tree `tree` it belongs to, in source order: its default
/// value, evaluated in the global scope `global` and in the local scope of the
/// parameters before it. A list of assignments without the `parameter` keyword may open
/// the list, followed by declarations; otherwise, the list is of declarations only.
/// Each declaration has a list of assignments, of [`param_assignments`].
///
/// ```text
/// ParameterPortList
/// ├── Empty                                  #()
/// ├── Declaration                            #(decl, decl, ...)          one or more
/// │   └── List<ParameterPortDeclaration>
/// └── Assignment                             #(A = 1, B = 2, decl, ...)
///     ├── ListOfParamAssignments             the bare A = 1, B = 2       one or more
///     └── Vec<ParameterPortDeclaration>      then decl, ...              zero or more
///
/// ParameterPortDeclaration
/// ├── ParameterDeclaration                                 → parameter_declaration
/// ├── LocalParameterDeclaration                            → local_parameter_declaration
/// ├── ParamList  (type, ListOfParamAssignments)              int N = 1
/// └── TypeList                                               type T = logic             ✗
/// ```
fn parameter_port_list(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    parameters: &ParameterPortList,
) -> Result<(), std::string::String> {
    let (assignments, declarations) = match parameters {
        ParameterPortList::Empty(_) => (None, Vec::new()),
        ParameterPortList::Declaration(list) => {
            let (_, list) = &list.nodes;
            let (_, declarations, _) = &list.nodes;
            (None, declarations.contents())
        }
        ParameterPortList::Assignment(list) => {
            let (_, list) = &list.nodes;
            let (_, (assignments, declarations), _) = &list.nodes;
            let declarations = declarations.iter().map(|(_, declaration)| declaration);
            (Some(assignments), declarations.collect())
        }
    };
    if let Some(assignments) = assignments {
        param_assignments(global, local, tree, assignments)?;
    }
    for declaration in declarations {
        match declaration {
            ParameterPortDeclaration::ParameterDeclaration(declaration) => {
                parameter_declaration(global, local, tree, declaration)?;
            }
            ParameterPortDeclaration::LocalParameterDeclaration(declaration) => {
                local_parameter_declaration(global, local, tree, declaration)?;
            }
            ParameterPortDeclaration::ParamList(declaration) => {
                let (_, assignments) = &declaration.nodes;
                param_assignments(global, local, tree, assignments)?;
            }
            ParameterPortDeclaration::TypeList(_) => todo!(),
        }
    }
    Ok(())
}

/// Declares, in the current scope of `local`, each parameter of the parameter
/// declaration `declaration`, in the syntax tree `tree` it belongs to, as a constant, of
/// [`param_assignments`]. The data type is ignored, as every parameter is an integer.
///
/// ```text
/// ParameterDeclaration
/// ├── Param  (parameter, type, ListOfParamAssignments)   parameter int N = 1
/// └── Type                                               parameter type T = logic   ✗
/// ```
fn parameter_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &ParameterDeclaration,
) -> Result<(), std::string::String> {
    match declaration {
        ParameterDeclaration::Param(param) => {
            let (_, _, assignments) = &param.nodes;
            param_assignments(global, local, tree, assignments)
        }
        _ => todo!(),
    }
}

/// Declares, in the current scope of `local`, each local parameter of the local
/// parameter declaration `declaration`, in the syntax tree `tree` it belongs to, as a
/// constant, of [`param_assignments`]. The data type is ignored, as every parameter is
/// an integer.
///
/// ```text
/// LocalParameterDeclaration
/// ├── Param  (localparam, type, ListOfParamAssignments)  localparam int N = 1
/// └── Type                                               localparam type T = logic  ✗
/// ```
fn local_parameter_declaration(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    declaration: &LocalParameterDeclaration,
) -> Result<(), std::string::String> {
    match declaration {
        LocalParameterDeclaration::Param(param) => {
            let (_, _, assignments) = &param.nodes;
            param_assignments(global, local, tree, assignments)
        }
        _ => todo!(),
    }
}

/// Declares, in the current scope of `local`, each parameter of the list of parameter
/// assignments `assignments`, in the syntax tree `tree` it belongs to: its default
/// value, evaluated in the global scope `global` and in the local scope of the
/// parameters before it. The data type of a parameter is ignored: every parameter is an
/// integer.
///
/// ```text
/// ListOfParamAssignments
/// └── List<ParamAssignment>
///     └── (name, unpacked dimensions ✗ if any, Option<(=, ConstantParamExpression)>)
///                                                             None ✗ (no default)
/// ConstantParamExpression
/// ├── ConstantMintypmaxExpression
/// │   ├── Unary(ConstantExpression)          → constant_expression
/// │   └── Ternary                            min:typ:max  ✗
/// ├── DataType                               ✗
/// └── Dollar                                 $  ✗
/// ```
fn param_assignments(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    assignments: &ListOfParamAssignments,
) -> Result<(), std::string::String> {
    let (assignments,) = &assignments.nodes;
    for assignment in assignments.contents() {
        let (identifier, dimensions, default) = &assignment.nodes;
        let Some(name) = tree.get_str_trim(identifier) else {
            return Err(format!("no text for the parameter name {:?}", identifier));
        };
        if !dimensions.is_empty() {
            todo!();
        }
        let Some((_, default)) = default else {
            return Err(format!("no value for parameter {:?}", name));
        };
        let ConstantParamExpression::ConstantMintypmaxExpression(default) = default else {
            todo!();
        };
        let ConstantMintypmaxExpression::Unary(default) = default.as_ref() else {
            todo!();
        };
        let value = constant_expression(global, local, tree, default)?;
        local.insert(name, Entry::Const(value))?;
    }
    Ok(())
}

/// Declares, in the current scope of `local`, each port of the list of port
/// declarations `ports`, in the syntax tree `tree` it belongs to, as a fresh variable of
/// the instance, of the sort of its type, evaluated in the global scope `global` and
/// the local scope `local`. Each port is declared in the light of the port before it,
/// whose direction and sort it may inherit. The variables of the inputs and of
/// the outputs, each in source order.
///
/// ```text
/// ListOfPortDeclarations
/// └── Paren<Option<List<(attributes, AnsiPortDeclaration)>>>
///
/// AnsiPortDeclaration
/// ├── Net                                     → net_port
/// ├── Variable                                → variable_port
/// └── Paren                                   .a(b)                ✗
///
/// PortDirection
/// ├── Input
/// ├── Output
/// ├── Inout                                                        ✗
/// └── Ref                                                          not RTL
/// ```
fn list_of_port_declarations(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    ports: &ListOfPortDeclarations,
) -> Result<(Vec<Var>, Vec<Var>), std::string::String> {
    let (ports,) = &ports.nodes;
    let (_, ports, _) = &ports.nodes;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let Some(ports) = ports else {
        return Ok((inputs, outputs));
    };
    // the direction and the variable of the port before, if any
    let mut previous = None;
    // the attributes are hints to tools
    for (_attributes, port) in ports.contents() {
        let (direction, var) = match port {
            AnsiPortDeclaration::Net(port) => net_port(global, local, tree, previous, port)?,
            AnsiPortDeclaration::Variable(port) => {
                variable_port(global, local, tree, previous, port)?
            }
            AnsiPortDeclaration::Paren(_) => todo!(),
        };
        // the inouts and refs are rejected by the port
        match direction {
            PortDirection::Input(_) => inputs.push(var),
            _ => outputs.push(var),
        }
        previous = Some((direction, var));
    }
    Ok((inputs, outputs))
}

/// Declares, in the current scope of `local`, the net port `port`, in the syntax tree
/// `tree` it belongs to, as a fresh variable of the instance, of the sort of its type,
/// evaluated in the global scope `global` and the local scope `local`. A port with a
/// type but no direction takes the direction of the port `previous` before it, and a
/// port with neither takes its direction and sort. An input is an external variable,
/// and an output an interface variable. The direction of the port, and its variable.
///
/// ```text
/// Net  (Option<header>, name, unpacked dimensions ✗ if any, default ✗ if Some)
/// └── NetPortHeaderOrInterfacePortHeader
///     ├── NetPortHeader  (Option<PortDirection>, NetPortType)
///     │   └── NetPortType
///     │       ├── DataType  (Option<NetType>, DataTypeOrImplicit)
///     │       │             None, wire        input logic a, input wire [3:0] a
///     │       │             tri, wand, ...                         ✗
///     │       │             trireg                                 not RTL
///     │       ├── NetTypeIdentifier           user-defined nettype ✗
///     │       └── Interconnect                interconnect a       ✗
///     └── InterfacePortHeader                 bus.slave a          ✗
/// ```
fn net_port<'a>(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    previous: Option<(&'a PortDirection, Var)>,
    port: &'a AnsiPortDeclarationNet,
) -> Result<(&'a PortDirection, Var), std::string::String> {
    let (header, identifier, unpacked, default) = &port.nodes;
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the port name {:?}", identifier));
    };
    if !unpacked.is_empty() {
        todo!();
    }
    if default.is_some() {
        todo!();
    }
    let (direction, dtype) = match header {
        None => {
            let Some((direction, var)) = previous else {
                return Err(format!("no direction for port {:?}", name));
            };
            (direction, *var.dtype())
        }
        Some(NetPortHeaderOrInterfacePortHeader::NetPortHeader(header)) => {
            let (direction, net) = &header.nodes;
            let direction = match (direction, previous) {
                (Some(direction), _) => direction,
                (None, Some((direction, _))) => direction,
                (None, None) => return Err(format!("no direction for port {:?}", name)),
            };
            if let PortDirection::Inout(_) = direction {
                todo!();
            }
            let (PortDirection::Input(_) | PortDirection::Output(_)) = direction else {
                return Err(rejected(tree, port));
            };
            let NetPortType::DataType(net) = net else {
                todo!()
            };
            let (net_type, dtype) = &net.nodes;
            match net_type {
                None | Some(NetType::Wire(_)) => {}
                // charge storage
                Some(NetType::Trireg(_)) => return Err(rejected(tree, port)),
                Some(_) => todo!(),
            }
            let dtype = data_type_or_implicit(global, local, tree, dtype)?;
            (direction, dtype)
        }
        Some(NetPortHeaderOrInterfacePortHeader::InterfacePortHeader(_)) => todo!(),
    };
    let var = Var::new(dtype);
    // the inouts and refs are rejected above
    let entry = match direction {
        PortDirection::Input(_) => Entry::Extl(var),
        _ => Entry::Intf(var),
    };
    local.insert(name, entry)?;
    Ok((direction, var))
}

/// Declares, in the current scope of `local`, the variable port `port`, in the syntax
/// tree `tree` it belongs to, as a fresh variable of the instance, of the sort of its
/// type, evaluated in the global scope `global` and the local scope `local`. A port
/// with a type but no direction takes the direction of the port `previous` before it,
/// and a port with neither takes its direction and sort. An input is an external
/// variable, and an output an interface variable. The direction of the port, and its
/// variable.
///
/// ```text
/// Variable  (Option<header>, name, unpacked dimensions ✗ if any, default ✗ if Some)
/// └── VariablePortHeader  (Option<PortDirection>, VariablePortType)
///     └── VarDataType
///         ├── DataType                        logic a
///         └── Var  (var, DataTypeOrImplicit)  var logic a
/// ```
fn variable_port<'a>(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    previous: Option<(&'a PortDirection, Var)>,
    port: &'a AnsiPortDeclarationVariable,
) -> Result<(&'a PortDirection, Var), std::string::String> {
    let (header, identifier, unpacked, default) = &port.nodes;
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the port name {:?}", identifier));
    };
    if !unpacked.is_empty() {
        todo!();
    }
    if default.is_some() {
        todo!();
    }
    let (direction, dtype) = match header {
        None => {
            let Some((direction, var)) = previous else {
                return Err(format!("no direction for port {:?}", name));
            };
            (direction, *var.dtype())
        }
        Some(header) => {
            let (direction, dtype) = &header.nodes;
            let direction = match (direction, previous) {
                (Some(direction), _) => direction,
                (None, Some((direction, _))) => direction,
                (None, None) => return Err(format!("no direction for port {:?}", name)),
            };
            if let PortDirection::Inout(_) = direction {
                todo!();
            }
            let (PortDirection::Input(_) | PortDirection::Output(_)) = direction else {
                return Err(rejected(tree, port));
            };
            let (dtype,) = &dtype.nodes;
            match dtype {
                VarDataType::DataType(dtype) => (direction, data_type(global, local, tree, dtype)?),
                VarDataType::Var(dtype) => {
                    let (_, dtype) = &dtype.nodes;
                    let dtype = data_type_or_implicit(global, local, tree, dtype)?;
                    (direction, dtype)
                }
            }
        }
    };
    let var = Var::new(dtype);
    // the inouts and refs are rejected above
    let entry = match direction {
        PortDirection::Input(_) => Entry::Extl(var),
        _ => Entry::Intf(var),
    };
    local.insert(name, entry)?;
    Ok((direction, var))
}

/// The sort of the data type, explicit or implicit, `dtype`, in the syntax tree `tree`
/// it belongs to, evaluated in the global scope `global` and the local scope `local`.
/// An implicit type is `logic`, with the packed dimensions given.
///
/// ```text
/// DataTypeOrImplicit
/// ├── DataType                                → data_type
/// └── ImplicitDataType  (Option<Signing>, Vec<PackedDimension>)
///                       None, unsigned        [3:0]  → packed_dimensions
///                       signed                signed [3:0]         ✗
/// ```
fn data_type_or_implicit(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    dtype: &DataTypeOrImplicit,
) -> Result<Words, std::string::String> {
    match dtype {
        DataTypeOrImplicit::DataType(dtype) => data_type(global, local, tree, dtype),
        DataTypeOrImplicit::ImplicitDataType(dtype) => {
            let (signing, dimensions) = &dtype.nodes;
            match signing {
                None | Some(Signing::Unsigned(_)) => {}
                Some(Signing::Signed(_)) => todo!(),
            }
            packed_dimensions(global, local, tree, dimensions)
        }
    }
}

/// The sort of the data type `dtype`, in the syntax tree `tree` it belongs to,
/// evaluated in the global scope `global` and the local scope `local`. Supported are
/// the unsigned vectors of `bit`, `logic` and `reg`, which are all words: values are
/// two-valued, without x or z.
///
/// ```text
/// DataType
/// ├── Vector  (IntegerVectorType, Option<Signing>, Vec<PackedDimension>)
/// │           bit, logic, reg
/// │           None, unsigned                  logic [3:0]  → packed_dimensions
/// │           signed                          logic signed [3:0]   ✗
/// ├── Atom                                    byte, int, integer, ...  ✗
/// ├── NonIntegerType                          real, shortreal      not RTL
/// ├── StructUnion                             struct packed {...}  ✗
/// ├── Enum                                    enum {...}           ✗
/// ├── String                                  string               not RTL
/// ├── Chandle                                 chandle              not RTL
/// ├── Virtual                                 virtual bus          not RTL
/// ├── Type                                    T, pkg::T            ✗
/// ├── ClassType                               cls                  not RTL
/// ├── Event                                   event                not RTL
/// ├── PsCovergroupIdentifier                  covergroup           not RTL
/// └── TypeReference                           type(a)              ✗
/// ```
fn data_type(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    dtype: &DataType,
) -> Result<Words, std::string::String> {
    match dtype {
        DataType::Vector(vector) => {
            let (_, signing, dimensions) = &vector.nodes;
            match signing {
                None | Some(Signing::Unsigned(_)) => {}
                Some(Signing::Signed(_)) => todo!(),
            }
            packed_dimensions(global, local, tree, dimensions)
        }
        DataType::Atom(_)
        | DataType::StructUnion(_)
        | DataType::Enum(_)
        | DataType::Type(_)
        | DataType::TypeReference(_) => todo!(),
        _ => Err(rejected(tree, dtype)),
    }
}

/// The sort of the words of the packed dimensions `dimensions`, in the syntax tree
/// `tree` they belong to, evaluated in the global scope `global` and the local scope
/// `local`: one bit without dimensions, and `n + 1` bits with the one range `[n:0]`.
/// Other ranges are rejected, as their bits would be numbered otherwise than those of
/// a word.
///
/// ```text
/// Vec<PackedDimension>
/// ├── []                                      1 bit
/// ├── [PackedDimension]
/// │   ├── Range  (Bracket<ConstantRange>)
/// │   │          (ConstantExpression, :, ConstantExpression)  → constant_expression
/// │   │          [n:0], n ≥ 0                 n + 1 bits
/// │   │          [7:4], [0:7], ...                                     ✗
/// │   └── UnsizedDimension                    []                       ✗
/// └── [PackedDimension, PackedDimension, ...] [3:0][7:0]               ✗
/// ```
fn packed_dimensions(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    dimensions: &Vec<PackedDimension>,
) -> Result<Words, std::string::String> {
    let width = match dimensions.as_slice() {
        [] => 1,
        [PackedDimension::Range(range)] => {
            let (bracket,) = &range.nodes;
            let (_, range, _) = &bracket.nodes;
            let (msb, _, lsb) = &range.nodes;
            let msb = constant_expression(global, local, tree, msb)?;
            let lsb = constant_expression(global, local, tree, lsb)?;
            let width = usize::try_from(msb).ok().and_then(|msb| msb.checked_add(1));
            match (width, lsb) {
                (Some(width), 0) => width,
                _ => todo!(),
            }
        }
        [PackedDimension::UnsizedDimension(_)] | [_, _, ..] => todo!(),
    };
    let word = Word::new(width, [1, 1]).map_err(|e| format!("{:?}", e))?;
    Ok(Words::Word(word))
}

/// The value of the constant expression `expression`, in the syntax tree `tree` it
/// belongs to, evaluated in the global scope `global` and the local scope `local`.
///
/// Every value is an integer, and the arithmetic is on `i64`, failing on overflow
/// rather than wrapping. Supported are the primaries of [`constant_primary`], the
/// unary operators of their own, the binary operators `+ - * / % ** << >>`, the
/// comparisons `== != < <= > >=`, the logical `&& ||`, and the conditional `?:`, of
/// which only the chosen branch is evaluated.
///
/// ```text
/// ConstantExpression
/// ├── ConstantPrimary                          → constant_primary
/// ├── Unary       (op, attributes, ConstantPrimary)
/// │               + - !                        → constant_primary
/// │               ~ & | ^ ~& ~| ~^ ...         ✗
/// ├── Binary      (ConstantExpression, op, attributes, ConstantExpression)
/// │               + - * / % ** << >>
/// │               == != < <= > >= && ||
/// │               & | ^ <<< >>> === ...        ✗
/// ├── Ternary     (ConstantExpression, ?, attributes, ConstantExpression, :, ConstantExpression)
/// └── Inside                                   a inside {...}  ✗
/// ```
fn constant_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &ConstantExpression,
) -> Result<i64, std::string::String> {
    match expression {
        ConstantExpression::ConstantPrimary(primary) => {
            constant_primary(global, local, tree, primary)
        }
        ConstantExpression::Unary(unary) => {
            let (operator, _, primary) = &unary.nodes;
            let x = constant_primary(global, local, tree, primary)?;
            match tree.get_str_trim(operator) {
                Some("+") => Ok(x),
                Some("-") => x.checked_neg().ok_or_else(|| overflow(tree, expression)),
                Some("!") => Ok((x == 0) as i64),
                _ => todo!(),
            }
        }
        ConstantExpression::Binary(binary) => {
            let (left, operator, _, right) = &binary.nodes;
            let x = constant_expression(global, local, tree, left)?;
            let y = constant_expression(global, local, tree, right)?;
            match tree.get_str_trim(operator) {
                Some("+") => x.checked_add(y).ok_or_else(|| overflow(tree, expression)),
                Some("-") => x.checked_sub(y).ok_or_else(|| overflow(tree, expression)),
                Some("*") => x.checked_mul(y).ok_or_else(|| overflow(tree, expression)),
                Some("/") if y == 0 => Err(format!(
                    "division by zero in constant expression {:?}",
                    tree.get_str_trim(expression).unwrap_or_default()
                )),
                Some("/") => x.checked_div(y).ok_or_else(|| overflow(tree, expression)),
                Some("%") if y == 0 => Err(format!(
                    "division by zero in constant expression {:?}",
                    tree.get_str_trim(expression).unwrap_or_default()
                )),
                Some("%") => x.checked_rem(y).ok_or_else(|| overflow(tree, expression)),
                Some("**") => match u32::try_from(y) {
                    Ok(y) => x.checked_pow(y).ok_or_else(|| overflow(tree, expression)),
                    Err(_) => todo!(),
                },
                // shifts of negative values depend on width and signedness
                Some("<<") if x >= 0 && y >= 0 => {
                    let y = u32::try_from(y).map_err(|_| overflow(tree, expression))?;
                    let shifted = 1i64.checked_shl(y).and_then(|p| x.checked_mul(p));
                    shifted.ok_or_else(|| overflow(tree, expression))
                }
                Some(">>") if x >= 0 && y >= 0 => Ok(x >> y.min(63)),
                Some("==") => Ok((x == y) as i64),
                Some("!=") => Ok((x != y) as i64),
                Some("<") => Ok((x < y) as i64),
                Some("<=") => Ok((x <= y) as i64),
                Some(">") => Ok((x > y) as i64),
                Some(">=") => Ok((x >= y) as i64),
                Some("&&") => Ok((x != 0 && y != 0) as i64),
                Some("||") => Ok((x != 0 || y != 0) as i64),
                _ => todo!(),
            }
        }
        ConstantExpression::Ternary(ternary) => {
            let (condition, _, _, then, _, otherwise) = &ternary.nodes;
            if constant_expression(global, local, tree, condition)? != 0 {
                constant_expression(global, local, tree, then)
            } else {
                constant_expression(global, local, tree, otherwise)
            }
        }
        ConstantExpression::Inside(_) => todo!(),
    }
}

/// The value of the constant primary `primary`, in the syntax tree `tree` it belongs
/// to, evaluated in the global scope `global` and the local scope `local`. Supported
/// are the literals of [`primary_literal`], the names of constants of
/// [`constant_primary_ps_parameter`] and [`constant_function_call`], and the
/// parenthesised expressions of [`constant_primary_mintypmax_expression`].
///
/// ```text
/// ConstantPrimary
/// ├── PrimaryLiteral                           → primary_literal
/// ├── PsParameter                              → constant_primary_ps_parameter
/// ├── ConstantFunctionCall                     → constant_function_call
/// ├── MintypmaxExpression                      → constant_primary_mintypmax_expression
/// ├── Specparam                                specify block      ✗
/// ├── GenvarIdentifier                         generate loop      ✗
/// ├── FormalPort                               let, sequence      ✗
/// ├── Enum                                     pkg::RED           ✗
/// ├── Concatenation                            {a, b}             ✗
/// ├── MultipleConcatenation                    {4{a}}             ✗
/// ├── ConstantLetExpression                    let                ✗
/// ├── ConstantCast                             int'(a), 8'(a)     ✗
/// ├── ConstantAssignmentPatternExpression      '{1, 2}            ✗
/// ├── TypeReference                            type(a)            ✗
/// ├── Null                                     null               not RTL
/// └── Dollar                                   $                  not RTL
/// ```
fn constant_primary(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    primary: &ConstantPrimary,
) -> Result<i64, std::string::String> {
    match primary {
        ConstantPrimary::PrimaryLiteral(literal) => primary_literal(tree, literal),
        ConstantPrimary::PsParameter(parameter) => {
            constant_primary_ps_parameter(global, local, tree, parameter)
        }
        // A plain name parses as a call of a function without arguments, which may
        // omit its parentheses: until names are resolved, the two are the same.
        ConstantPrimary::ConstantFunctionCall(call) => {
            constant_function_call(global, local, tree, call)
        }
        ConstantPrimary::MintypmaxExpression(expression) => {
            constant_primary_mintypmax_expression(global, local, tree, expression)
        }
        // `null`, of classes, and `$`, of queues and assertions
        ConstantPrimary::Null(_) | ConstantPrimary::Dollar(_) => Err(rejected(tree, primary)),
        _ => todo!(),
    }
}

/// The value of the literal `literal`, in the syntax tree `tree` it belongs to.
/// Supported are unsigned decimal numbers, without size or base, as in `8` or `1_000`.
///
/// ```text
/// PrimaryLiteral
/// ├── Number
/// │   ├── IntegralNumber
/// │   │   ├── DecimalNumber
/// │   │   │   ├── UnsignedNumber               8, 1_000
/// │   │   │   ├── BaseUnsigned                 8'd5               ✗
/// │   │   │   ├── BaseXNumber                  8'dx               ✗
/// │   │   │   └── BaseZNumber                  8'dz               ✗
/// │   │   ├── OctalNumber                      8'o17              ✗
/// │   │   ├── BinaryNumber                     4'b1010            ✗
/// │   │   └── HexNumber                        8'hff              ✗
/// │   └── RealNumber                           1.5, 1e3           ✗
/// ├── TimeLiteral                              10ns               not RTL
/// ├── UnbasedUnsizedLiteral                    '0 '1 'x 'z        ✗
/// └── StringLiteral                            "abc"              ✗
/// ```
fn primary_literal(
    tree: &SyntaxTree,
    literal: &PrimaryLiteral,
) -> Result<i64, std::string::String> {
    let number = match literal {
        PrimaryLiteral::Number(number) => number,
        // `10ns`
        PrimaryLiteral::TimeLiteral(_) => return Err(rejected(tree, literal)),
        _ => todo!(),
    };
    let Number::IntegralNumber(number) = number.as_ref() else {
        todo!()
    };
    let IntegralNumber::DecimalNumber(number) = number.as_ref() else {
        todo!()
    };
    let DecimalNumber::UnsignedNumber(number) = number.as_ref() else {
        todo!()
    };
    let Some(text) = tree.get_str_trim(number.as_ref()) else {
        return Err(format!("no text for the number {:?}", number));
    };
    // digits may be separated by underscores, as in `1_000`
    text.replace('_', "")
        .parse()
        .map_err(|e| format!("{:?}: {:?}", text, e))
}

/// The value of the parameter primary `parameter`, in the syntax tree `tree` it belongs
/// to, evaluated in the global scope `global` and the local scope `local`. Supported
/// are plain names of constants in `local`: neither scoped by a package or class, nor
/// within a generate block, nor selected from.
///
/// ```text
/// ConstantPrimaryPsParameter
/// ├── PsParameterIdentifier
/// │   ├── Scope       (Option<PackageScopeOrClassScope>, ParameterIdentifier)
/// │   │               None                     N   → local
/// │   │               Some                     pkg::N, cls::N     ✗
/// │   └── Generate                             blk[0].N           ✗
/// └── ConstantSelect
///     ├── Option<members>                      N.a.b              ✗ if Some
///     ├── ConstantBitSelect                    N[0]               ✗ if any
///     └── Option<ConstantPartSelectRange>      N[3:0]             ✗ if Some
/// ```
fn constant_primary_ps_parameter(
    _global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    parameter: &ConstantPrimaryPsParameter,
) -> Result<i64, std::string::String> {
    let (identifier, select) = &parameter.nodes;
    let identifier = match identifier {
        PsParameterIdentifier::Scope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::N`, `cls::N`
            (Some(_), _) => todo!(),
        },
        // `blk[0].N`
        PsParameterIdentifier::Generate(_) => todo!(),
    };
    // the members, as in `N.a.b`, the bits, as in `N[0]`, and the part, as in `N[3:0]`
    let (members, bits, part) = &select.nodes;
    let (bits,) = &bits.nodes;
    if members.is_some() || !bits.is_empty() || part.is_some() {
        todo!()
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl(_) | Entry::Intf(_) | Entry::Prvt(_)) => {
            Err(format!("{:?} is not a constant", name))
        }
        None => Err(format!("undeclared name {:?}", name)),
    }
}

/// The value of the function call `call`, in the syntax tree `tree` it belongs to,
/// evaluated in the global scope `global` and the local scope `local`. Supported are
/// plain names of constants in `local`: calls of a function neither scoped nor
/// hierarchical, without attributes, and without parentheses, hence without arguments.
///
/// ```text
/// ConstantFunctionCall
/// └── FunctionSubroutineCall
///     └── SubroutineCall
///         ├── TfCall  (PsOrHierarchicalTfIdentifier, attributes, Option<arguments>)
///         │   │                                attributes         ✗ if any
///         │   │                                f()                ✗ if Some
///         │   └── PsOrHierarchicalTfIdentifier
///         │       ├── PackageScope  (Option<scope>, TfIdentifier)
///         │       │                 None       f   → local
///         │       │                 Some       pkg::f, this.f     ✗
///         │       └── HierarchicalTfIdentifier a.b.f              ✗
///         ├── SystemTfCall                     $clog2(N)          ✗
///         ├── MethodCall                       a.f()              ✗
///         └── Randomize                        std::randomize(a)  not RTL
/// ```
fn constant_function_call(
    _global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    call: &ConstantFunctionCall,
) -> Result<i64, std::string::String> {
    let (function,) = &call.nodes;
    let (subroutine,) = &function.nodes;
    let (identifier, attributes, arguments) = match subroutine {
        SubroutineCall::TfCall(tf) => &tf.nodes,
        // `std::randomize(a)`
        SubroutineCall::Randomize(_) => return Err(rejected(tree, call)),
        // `$clog2(N)`, `a.f()`
        _ => todo!(),
    };
    let identifier = match identifier {
        PsOrHierarchicalTfIdentifier::PackageScope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::f`, `cls::f`, `this.f`
            (Some(_), _) => todo!(),
        },
        // `a.b.f`
        PsOrHierarchicalTfIdentifier::HierarchicalTfIdentifier(_) => todo!(),
    };
    // the attributes, as in `f (* keep *)`, and the arguments, as in `f()`
    if !attributes.is_empty() || arguments.is_some() {
        todo!()
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl(_) | Entry::Intf(_) | Entry::Prvt(_)) => {
            Err(format!("{:?} is not a constant", name))
        }
        None => Err(format!("undeclared name {:?}", name)),
    }
}

/// The value of the parenthesised expression `expression`, in the syntax tree `tree` it
/// belongs to, evaluated in the global scope `global` and the local scope `local`.
/// Supported are constant expressions, not min:typ:max triples.
///
/// ```text
/// ConstantPrimaryMintypmaxExpression
/// └── Paren   ( ConstantMintypmaxExpression )
///     ├── Unary(ConstantExpression)            (a)   → constant_expression
///     └── Ternary                              (1:2:3)            not RTL
/// ```
fn constant_primary_mintypmax_expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &ConstantPrimaryMintypmaxExpression,
) -> Result<i64, std::string::String> {
    let (parenthesised,) = &expression.nodes;
    let (_, inner, _) = &parenthesised.nodes;
    match inner {
        ConstantMintypmaxExpression::Unary(inner) => {
            constant_expression(global, local, tree, inner)
        }
        // `(1:2:3)`, of delays
        ConstantMintypmaxExpression::Ternary(_) => Err(rejected(tree, expression)),
    }
}

/// The error of the construct `node`, in the syntax tree `tree` it belongs to, that is
/// not RTL: it contains a construct that describes timing, verification, or simulation,
/// which synthesis does not take. Unreachable for RTL, which the matches leave to a
/// `todo!` until it is supported.
pub(crate) fn rejected<'a>(
    tree: &SyntaxTree,
    node: impl Into<RefNodes<'a>>,
) -> std::string::String {
    let RefNodes(nodes) = node.into();
    let text = tree
        .get_str_trim(RefNodes(nodes.clone()))
        .unwrap_or_default();
    for inner in Iter::new(RefNodes(nodes)) {
        match inner {
            // programs, configurations, binds, checkers, the DPI, and classes
            RefNode::ProgramDeclaration(_)
            | RefNode::ProgramInstantiation(_)
            | RefNode::ConfigDeclaration(_)
            | RefNode::BindDirective(_)
            | RefNode::CheckerDeclaration(_)
            | RefNode::DpiImportExport(_)
            | RefNode::ClassDeclaration(_)
            | RefNode::InterfaceClassDeclaration(_)
            | RefNode::ClassConstructorDeclaration(_)
            | RefNode::ExternConstraintDeclaration(_)
            | RefNode::VariableDeclAssignmentDynamicArray(_)
            | RefNode::VariableDeclAssignmentClass(_)
            // user-defined primitives, of cell libraries
            | RefNode::UdpDeclaration(_)
            | RefNode::UdpInstantiation(_)
            // specify blocks and specparams, of timing
            | RefNode::SpecifyBlock(_)
            | RefNode::NonPortModuleItemSpecparam(_)
            // assertions, properties, sequences, covergroups, and clocking blocks
            | RefNode::AssertionItem(_)
            | RefNode::AssertionItemDeclaration(_)
            | RefNode::CovergroupDeclaration(_)
            | RefNode::ClockingDeclaration(_)
            | RefNode::ModuleOrGenerateItemDeclarationClocking(_)
            | RefNode::ModuleOrGenerateItemDeclarationDisable(_)
            // the initial and final constructs, of simulation
            | RefNode::InitialConstruct(_)
            | RefNode::FinalConstruct(_)
            // drive and charge strengths, and charge storage, at switch level
            | RefNode::Strength(_)
            | RefNode::DriveStrength(_)
            // procedural continuous assignments, timing controls, waits, events,
            // disables, forks, procedural assertions, clocking drives, and
            // randomisation, of simulation and verification
            | RefNode::ProceduralContinuousAssignment(_)
            | RefNode::ProceduralTimingControlStatement(_)
            | RefNode::EventExpressionSequence(_)
            | RefNode::WaitStatement(_)
            | RefNode::EventTrigger(_)
            | RefNode::DisableStatement(_)
            | RefNode::ParBlock(_)
            | RefNode::ProceduralAssertionStatement(_)
            | RefNode::ClockingDrive(_)
            | RefNode::RandsequenceStatement(_)
            | RefNode::RandcaseStatement(_)
            | RefNode::ExpectPropertyStatement(_)
            | RefNode::NetType(NetType::Trireg(_))
            // ref ports
            | RefNode::PortDirection(PortDirection::Ref(_))
            // reals, strings, handles, virtual interfaces, classes, events, covergroups
            | RefNode::DataType(
                DataType::NonIntegerType(_)
                | DataType::String(_)
                | DataType::Chandle(_)
                | DataType::Virtual(_)
                | DataType::ClassType(_)
                | DataType::Event(_)
                | DataType::PsCovergroupIdentifier(_),
            )
            // `null`, of classes, and `$`, of queues and assertions
            | RefNode::ConstantPrimary(ConstantPrimary::Null(_) | ConstantPrimary::Dollar(_))
            // `10ns`, `std::randomize(a)`, and `1:2:3`, of delays
            | RefNode::TimeLiteral(_)
            | RefNode::SubroutineCall(SubroutineCall::Randomize(_))
            | RefNode::ConstantMintypmaxExpression(ConstantMintypmaxExpression::Ternary(_)) => {
                return format!("not RTL {:?}", text);
            }
            _ => {}
        }
    }
    unreachable!("{:?} is RTL", text)
}

/// The error of an overflow in the constant expression `node`, in the syntax tree
/// `tree` it belongs to.
fn overflow<'a>(tree: &SyntaxTree, node: impl Into<RefNodes<'a>>) -> std::string::String {
    format!(
        "overflow in constant expression {:?}",
        tree.get_str_trim(node).unwrap_or_default()
    )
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
