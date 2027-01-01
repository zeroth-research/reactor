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

mod constant_expression;
mod event;
mod expression;
mod scope;
mod statement;

use constant_expression::constant_expression;
use expression::Expr;
use expression::{synth_word, width};

/// The operations of a design, those of `QF_BV`, on matrices held in torch tensors.
pub type BV = theory::BV<theory::torch::Tensor>;

/// The sorts of a design: every signal is a word, or a matrix of words.
pub type Words = theory::Words;

/// A variable of a design.
pub type Var = reactive::Var<Words>;

/// A reactive module of a design: its init and next are tapes of [`Step`]s, whose paths a
/// procedural block chooses between, and its flow a string diagram, as the rates of words
/// are at rest whatever the paths.
pub type Module = reactive::Module<Tape<Words, Step>, Tape<Words, Step>, String<Words, BV>, Words>;

/// A step of the tape of a design: a string diagram, which computes on the values of one
/// path, the [`Test`](theory::bool::Test) of a scalar boolean, which chooses between two
/// paths, or [`Any`](theory::Any), which joins paths of the same values into one.
#[derive(Clone, Debug)]
pub enum Step {
    String(String<Words, BV>),
    Test(theory::bool::Test),
    Any(theory::Any),
}

impl From<String<Words, BV>> for Step {
    fn from(d: String<Words, BV>) -> Self {
        Step::String(d)
    }
}

impl From<theory::bool::Test> for Step {
    fn from(t: theory::bool::Test) -> Self {
        Step::Test(t)
    }
}

impl From<theory::Any> for Step {
    fn from(a: theory::Any) -> Self {
        Step::Any(a)
    }
}

/// The boundary of a step, in the sorts of words: a string diagram reads and writes one
/// summand, and the sorts of `Test` and `Any`, booleans and sorts of all theories, are
/// sorts of words, as the elaboration builds them.
impl poly::Boundary for Step {
    type Gen = Words;

    fn dom(&self) -> Poly<Words> {
        match self {
            Step::String(d) => base::mono::Boundary::dom(d).into(),
            Step::Test(t) => poly::Boundary::dom(t).map(Words::from),
            Step::Any(a) => {
                poly::Boundary::dom(a).map(|s| Words::try_from(s).expect("a sort of words"))
            }
        }
    }

    fn cod(&self) -> Poly<Words> {
        match self {
            Step::String(d) => base::mono::Boundary::cod(d).into(),
            Step::Test(t) => poly::Boundary::cod(t).map(Words::from),
            Step::Any(a) => {
                poly::Boundary::cod(a).map(|s| Words::try_from(s).expect("a sort of words"))
            }
        }
    }
}

/// The identity of the summand `x`: the identity diagram on its sorts, which never fails.
impl poly::Skip for Step {
    type Error = std::convert::Infallible;

    fn skip(x: base::mono::Mono<Words>) -> Result<Self, Self::Error> {
        Ok(Step::String(String::skip(x)))
    }
}

/// The product of steps, as tapes take it, which put only identities beside a step that is
/// not a string diagram: string diagrams side by side, a join with the sorts of the
/// identities beside it added to the word it joins, and a test with identities on no sorts
/// beside it. Panics on the product of a test with identities on some sorts, as a test has
/// no values beside it, or of a test or a join with anything but an identity, which debug
/// builds check.
impl std::iter::Product for Step {
    fn product<I: Iterator<Item = Self>>(steps: I) -> Self {
        // the sorts of an identity diagram
        let sorts = |d: String<Words, BV>| {
            let sorts = base::mono::Boundary::dom(&d);
            debug_assert_eq!(sorts, base::mono::Boundary::cod(&d), "an identity");
            sorts
        };
        // the word a join joins
        let word = |a: &theory::Any| {
            let cod = poly::Boundary::cod(a).map(|s| Words::try_from(s).expect("a sort of words"));
            base::mono::Mono::try_from(cod).expect("a join writes one summand")
        };
        let any = |n, word: base::mono::Mono<Words>| {
            Step::Any(theory::Any::new(n, word.map(theory::Sort::from)))
        };
        steps.fold(Step::String(String::skip([])), |a, b| match (a, b) {
            (Step::String(a), Step::String(b)) => Step::String(a * b),
            (Step::String(d), Step::Any(a)) => any(a.n(), sorts(d) * word(&a)),
            (Step::Any(a), Step::String(d)) => any(a.n(), word(&a) * sorts(d)),
            (Step::String(d), Step::Test(t)) | (Step::Test(t), Step::String(d)) => {
                assert!(sorts(d).is_unit(), "a test has no values beside it");
                Step::Test(t)
            }
            (a, b) => panic!("the product of {:?} and {:?}, neither an identity", a, b),
        })
    }
}

use base::poly::{self, Poly};
use dataflow::string::String;
use dataflow::tape::Tape;
use scope::{Entry, Global, Local, Signal, Visibility};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use sv_parser::{
    AnsiPortDeclaration, AnsiPortDeclarationNet, AnsiPortDeclarationVariable,
    ConstantMintypmaxExpression, ConstantParamExpression, ConstantPrimary, ContinuousAssign,
    DataDeclaration, DataType, DataTypeOrImplicit, Iter, ListOfParamAssignments,
    ListOfPortDeclarations, LocalParameterDeclaration, ModuleCommonItem, ModuleDeclaration,
    ModuleInstantiation, ModuleOrGenerateItem, ModuleOrGenerateItemDeclaration, NetDeclAssignment,
    NetDeclaration, NetLvalue, NetPortHeaderOrInterfacePortHeader, NetPortType, NetType,
    NonPortModuleItem, PackageOrGenerateItemDeclaration, PackedDimension, ParameterDeclaration,
    ParameterPortDeclaration, ParameterPortList, PortDirection, PsOrHierarchicalNetIdentifier,
    RefNode, RefNodes, Signing, SubroutineCall, SyntaxTree, VarDataType, VariableDeclAssignment,
    VariableLvalue, parse_sv,
};
use theory::word::Word;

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
/// ├── AlwaysConstruct                      always_comb y = a & b       ✗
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
        // `always_comb s`, `always_ff @(posedge clk) s`, `always_latch s`, `always @* s`
        ModuleCommonItem::AlwaysConstruct(_) => todo!(),
        ModuleCommonItem::LoopGenerateConstruct(_) => todo!(),
        ModuleCommonItem::ConditionalGenerateConstruct(_) => todo!(),
        // `bus_if b ()`, `alias a = b`, `$error("bad N")`
        ModuleCommonItem::InterfaceInstantiation(_)
        | ModuleCommonItem::NetAlias(_)
        | ModuleCommonItem::ElaborationSystemTask(_) => todo!(),
        _ => Err(rejected(tree, item)),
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
                    let signal = net_lvalue(local, tree, lvalue)?;
                    let Expr {
                        vars: wait,
                        diagram: assign,
                        ..
                    } = synth_word(global, local, tree, driver, signal.width())?;
                    modules.push(Module::combinatorial(
                        [signal.var],
                        wait,
                        Tape::lift(Step::String(assign)),
                    )?);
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
                    let signal = variable_lvalue(local, tree, lvalue)?;
                    let Expr {
                        vars: wait,
                        diagram: assign,
                        ..
                    } = synth_word(global, local, tree, driver, signal.width())?;
                    modules.push(Module::combinatorial(
                        [signal.var],
                        wait,
                        Tape::lift(Step::String(assign)),
                    )?);
                }
                Module::compose(modules)
            }
            _ => todo!(),
        },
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
) -> Result<Signal, std::string::String> {
    match lvalue {
        NetLvalue::Identifier(lvalue) => match &lvalue.nodes {
            (PsOrHierarchicalNetIdentifier::PackageScope(identifier), select) => {
                match (&identifier.nodes, &select.nodes) {
                    ((None, identifier), (None, bits, None)) if bits.nodes.0.is_empty() => {
                        let Some(name) = tree.get_str_trim(identifier) else {
                            return Err(format!("no text for the name {:?}", identifier));
                        };
                        match local.get(name) {
                            // a net that the module controls
                            Some(Entry::Net(signal)) if signal.is_ctrl() => Ok(*signal),
                            // a variable that the module controls, driven by this continuous
                            // assignment alone, which the parser reads as an assignment to a
                            // net, as the syntax does not tell them apart
                            Some(Entry::Var(signal, _)) if signal.is_ctrl() => Ok(*signal),
                            Some(_) => Err(format!("{:?} is not assignable", name)),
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
/// belongs to, looked up in the local scope `local`: an interface or private signal,
/// which the module controls, declared a variable. A net is written by continuous
/// assignments only, which the parser reads as assignments to nets, through
/// [`net_lvalue`].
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
) -> Result<Signal, std::string::String> {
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
                        Some(Entry::Var(signal, _)) if signal.is_ctrl() => Ok(*signal),
                        Some(_) => Err(format!("{:?} is not assignable", name)),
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
                let (dtype, signed) = data_type_or_implicit(global, local, tree, dtype)?;
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    modules.push(variable_decl_assignment(
                        global, local, tree, dtype, signed, assignment,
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
    signed: bool,
    assignment: &VariableDeclAssignment,
) -> Result<Module, std::string::String> {
    match assignment {
        // a name, without dimensions
        VariableDeclAssignment::Variable(variable) => match &variable.nodes {
            (identifier, dimensions, initializer) if dimensions.is_empty() => {
                let Some(name) = tree.get_str_trim(identifier) else {
                    return Err(format!("no text for the variable name {:?}", identifier));
                };
                let signal = Signal {
                    var: Var::new(dtype),
                    signed,
                    visibility: Visibility::Prvt,
                };
                match initializer {
                    None => local.insert(name, Entry::Var(signal, None))?,
                    // `r = 0`, the initial value of `r`, for the atom that controls it: a
                    // constant, evaluated before `r` is declared
                    Some((_, init)) => {
                        let Expr {
                            vars: wait,
                            diagram: init_block,
                            ..
                        } = synth_word(global, local, tree, init, signal.width())?;
                        if !wait.is_empty() {
                            return Err(format!("non-constant initial value of {:?}", name));
                        }
                        let entry = Entry::Var(signal, Some(init_block));
                        local.insert(name, entry)?;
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
                let (dtype, signed) = data_type_or_implicit(global, local, tree, dtype)?;
                let mut modules = Vec::new();
                for assignment in assignments.nodes.0.contents() {
                    modules.push(net_decl_assignment(
                        global, local, tree, dtype, signed, assignment,
                    )?);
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
    signed: bool,
    assignment: &NetDeclAssignment,
) -> Result<Module, std::string::String> {
    match &assignment.nodes {
        // a name, without unpacked dimensions
        (identifier, unpacked, driver) if unpacked.is_empty() => {
            let Some(name) = tree.get_str_trim(identifier) else {
                return Err(format!("no text for the net name {:?}", identifier));
            };
            let signal = Signal {
                var: Var::new(dtype),
                signed,
                visibility: Visibility::Prvt,
            };
            local.insert(name, Entry::Net(signal))?;
            match driver {
                None => Ok(Module::empty()),
                // `w = a & b`
                Some((_, driver)) => {
                    let Expr {
                        vars: wait,
                        diagram: assign,
                        ..
                    } = synth_word(global, local, tree, driver, signal.width())?;
                    Module::combinatorial([signal.var], wait, Tape::lift(Step::String(assign)))
                }
            }
        }
        _ => todo!(),
    }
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
    // the direction, the variable, the signedness, and the kind of entry, a variable or a
    // net, of the port before, if any
    let mut previous = None;
    // the attributes are hints to tools
    for (_attributes, port) in ports.contents() {
        let (direction, var, signed, entry) = match port {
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
        previous = Some((direction, var, signed, entry));
    }
    Ok((inputs, outputs))
}

/// How a signal is declared in the scope: a net, or a variable with no initial value, as a
/// port is.
type Declare = fn(Signal) -> Entry;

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
    previous: Option<(&'a PortDirection, Var, bool, Declare)>,
    port: &'a AnsiPortDeclarationNet,
) -> Result<(&'a PortDirection, Var, bool, Declare), std::string::String> {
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
    let (direction, (dtype, signed), entry) = match header {
        None => {
            let Some((direction, var, signed, entry)) = previous else {
                return Err(format!("no direction for port {:?}", name));
            };
            (direction, (*var.dtype(), signed), entry)
        }
        Some(NetPortHeaderOrInterfacePortHeader::NetPortHeader(header)) => {
            let (direction, net) = &header.nodes;
            let direction = match (direction, previous) {
                (Some(direction), _) => direction,
                (None, Some((direction, _, _, _))) => direction,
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
            // an output with a data type and no net type is a variable, as `output logic
            // q`, and any other port a net, as `input logic a`, `output wire q`, or
            // `output [3:0] q` (23.2.2.3)
            let entry: Declare = match (direction, net_type, dtype) {
                (PortDirection::Output(_), None, DataTypeOrImplicit::DataType(_)) => {
                    |signal| Entry::Var(signal, None)
                }
                _ => Entry::Net,
            };
            let dtype = data_type_or_implicit(global, local, tree, dtype)?;
            (direction, dtype, entry)
        }
        Some(NetPortHeaderOrInterfacePortHeader::InterfacePortHeader(_)) => todo!(),
    };
    let var = Var::new(dtype);
    // the inouts and refs are rejected above
    let visibility = match direction {
        PortDirection::Input(_) => Visibility::Extl,
        _ => Visibility::Intf,
    };
    let signal = Signal {
        var,
        signed,
        visibility,
    };
    local.insert(name, entry(signal))?;
    Ok((direction, var, signed, entry))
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
    previous: Option<(&'a PortDirection, Var, bool, Declare)>,
    port: &'a AnsiPortDeclarationVariable,
) -> Result<(&'a PortDirection, Var, bool, Declare), std::string::String> {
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
    let (direction, (dtype, signed), entry) = match header {
        None => {
            let Some((direction, var, signed, entry)) = previous else {
                return Err(format!("no direction for port {:?}", name));
            };
            (direction, (*var.dtype(), signed), entry)
        }
        Some(header) => {
            let (direction, dtype) = &header.nodes;
            let direction = match (direction, previous) {
                (Some(direction), _) => direction,
                (None, Some((direction, _, _, _))) => direction,
                (None, None) => return Err(format!("no direction for port {:?}", name)),
            };
            if let PortDirection::Inout(_) = direction {
                todo!();
            }
            let (PortDirection::Input(_) | PortDirection::Output(_)) = direction else {
                return Err(rejected(tree, port));
            };
            let (dtype,) = &dtype.nodes;
            let dtype = match dtype {
                VarDataType::DataType(dtype) => data_type(global, local, tree, dtype)?,
                VarDataType::Var(dtype) => {
                    let (_, dtype) = &dtype.nodes;
                    data_type_or_implicit(global, local, tree, dtype)?
                }
            };
            let entry: Declare = |signal| Entry::Var(signal, None);
            (direction, dtype, entry)
        }
    };
    let var = Var::new(dtype);
    // the inouts and refs are rejected above
    let visibility = match direction {
        PortDirection::Input(_) => Visibility::Extl,
        _ => Visibility::Intf,
    };
    let signal = Signal {
        var,
        signed,
        visibility,
    };
    local.insert(name, entry(signal))?;
    Ok((direction, var, signed, entry))
}

/// The sort of the data type, explicit or implicit, `dtype`, in the syntax tree `tree`
/// it belongs to, evaluated in the global scope `global` and the local scope `local`, and
/// whether it is signed.
/// An implicit type is `logic`, with the packed dimensions given.
///
/// ```text
/// DataTypeOrImplicit
/// ├── DataType                                → data_type
/// └── ImplicitDataType  (Option<Signing>, Vec<PackedDimension>)
///                       None, unsigned        [3:0]  → packed_dimensions, unsigned
///                       signed                signed [3:0]  → packed_dimensions, signed
/// ```
fn data_type_or_implicit(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    dtype: &DataTypeOrImplicit,
) -> Result<(Words, bool), std::string::String> {
    match dtype {
        DataTypeOrImplicit::DataType(dtype) => data_type(global, local, tree, dtype),
        DataTypeOrImplicit::ImplicitDataType(dtype) => {
            let (signing, dimensions) = &dtype.nodes;
            let signed = matches!(signing, Some(Signing::Signed(_)));
            Ok((packed_dimensions(global, local, tree, dimensions)?, signed))
        }
    }
}

/// The sort of the data type `dtype`, in the syntax tree `tree` it belongs to,
/// evaluated in the global scope `global` and the local scope `local`, and whether it is
/// signed. Supported are the vectors of `bit`, `logic` and `reg`, signed or unsigned,
/// which are all words: values are two-valued, without x or z.
///
/// ```text
/// DataType
/// ├── Vector  (IntegerVectorType, Option<Signing>, Vec<PackedDimension>)
/// │           bit, logic, reg
/// │           None, unsigned                  logic [3:0]  → packed_dimensions, unsigned
/// │           signed                          logic signed [3:0]  → packed_dimensions, signed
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
) -> Result<(Words, bool), std::string::String> {
    match dtype {
        DataType::Vector(vector) => {
            let (_, signing, dimensions) = &vector.nodes;
            let signed = matches!(signing, Some(Signing::Signed(_)));
            Ok((packed_dimensions(global, local, tree, dimensions)?, signed))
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
            | RefNode::DynamicArrayNew(_)
            | RefNode::ClassNew(_)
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
            // procedural continuous assignments, timing controls, intra-assignment delays
            // and events, waits, events, disables, forks, procedural assertions, clocking
            // drives, and randomisation, of simulation and verification
            | RefNode::ProceduralContinuousAssignment(_)
            | RefNode::ProceduralTimingControlStatement(_)
            | RefNode::DelayOrEventControl(_)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether each port of `header`, the header of a module with ANSI ports, by name, is
    /// declared a variable rather than a net.
    fn port_kinds(header: &str, names: &[&str]) -> Vec<bool> {
        let source = format!("module m {header}; endmodule");
        let defines = HashMap::new();
        let includes: [PathBuf; 0] = [];
        let (tree, _) =
            sv_parser::parse_sv_str(&source, "m.sv", &defines, &includes, false, false).unwrap();
        let trees = [tree];
        let global = Global::new(&trees).unwrap();
        let mut local = Local { frames: Vec::new() };
        local.push();
        let tree = &trees[0];
        let ports = tree
            .into_iter()
            .find_map(|node| match node {
                RefNode::ListOfPortDeclarations(ports) => Some(ports),
                _ => None,
            })
            .unwrap();
        list_of_port_declarations(&global, &mut local, tree, ports).unwrap();
        (names.iter())
            .map(|name| match local.get(name) {
                Some(Entry::Var(..)) => true,
                Some(Entry::Net(..)) => false,
                _ => panic!("no signal {name:?}"),
            })
            .collect()
    }

    /// An output with a data type and no net type is a variable, and any other port a
    /// net (IEEE 1800 23.2.2.3); a port with no header takes the kind of the one before.
    #[test]
    fn ports_are_nets_but_outputs_of_a_data_type() {
        let header = "(input logic a, input b, output logic q, output [3:0] y, output wire z,
            output var logic v, r)";
        let kinds = port_kinds(header, &["a", "b", "q", "y", "z", "v", "r"]);
        let (var, net) = (true, false);
        assert_eq!(kinds, [net, net, var, net, net, var, var]);
    }
}
