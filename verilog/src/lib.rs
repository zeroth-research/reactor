//! Verilog front end, on top of `sv-parser`.

pub mod scope;

/// The operations of a design, those of `QF_BV`, on matrices held in torch tensors.
pub type BV = theory::BV<theory::torch::Tensor>;

/// The sorts of a design: every signal is a word, or a matrix of words.
pub type Words = theory::Words;

/// A variable of a design.
pub type Var = reactive::Var<Words>;

/// A block of a design: its init, update, or flow.
pub type Block = dataflow::diagram::Block<BV, Words>;

/// A reactive module of a design.
pub type Module = reactive::Module<Block, Block, Block, Words>;

use scope::{Entry, Global, Local};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use sv_parser::{
    AnsiPortDeclaration, AnsiPortDeclarationNet, AnsiPortDeclarationVariable, ConstantExpression,
    ConstantFunctionCall, ConstantMintypmaxExpression, ConstantParamExpression, ConstantPrimary,
    ConstantPrimaryMintypmaxExpression, ConstantPrimaryPsParameter, DataType, DataTypeOrImplicit,
    DecimalNumber, Expression, IntegralNumber, Iter, ListOfParamAssignments,
    ListOfPortDeclarations, LocalParameterDeclaration, ModuleCommonItem, ModuleDeclaration,
    ModuleInstantiation, ModuleOrGenerateItem, ModuleOrGenerateItemDeclaration, NetDeclAssignment,
    NetDeclaration, NetPortHeaderOrInterfacePortHeader, NetPortType, NetType, NonPortModuleItem,
    Number, PackageOrGenerateItemDeclaration, PackedDimension, ParameterDeclaration,
    ParameterPortDeclaration, ParameterPortList, PortDirection, PrimaryLiteral,
    PsOrHierarchicalTfIdentifier, PsParameterIdentifier, RefNode, RefNodes, Signing,
    SubroutineCall, SyntaxTree, VarDataType, parse_sv,
};
use theory::word::Word;

/// Parses the files `paths` into their syntax trees, one per file, in order.
///
/// Each file is parsed with no include directories and no predefined macros, and the
/// macros a file defines are not carried to the next. A general front end would take
/// the include directories, searched by `` `include``, and the predefined macros, as
/// `+define+` on a command line, and would thread the macros through the files in
/// order, passing those `parse_sv` returns for one file to the next.
pub fn parse<P: AsRef<Path>>(paths: &[P]) -> Result<Vec<SyntaxTree>, String> {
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
pub fn module<P: AsRef<Path>>(paths: &[P], top: &str) -> Result<Module, String> {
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
) -> Result<Module, String> {
    let ModuleDeclaration::Ansi(declaration) = declaration else {
        return Err(rejected(tree, declaration));
    };
    // the timeunits only scale delays, which are not supported
    let (header, _timeunits, items, _, _) = &declaration.nodes;
    // the attributes are hints to tools, and the lifetime only concerns the tasks and
    // functions declared within, which are not supported
    let (_attributes, _, _lifetime, _, imports, parameters, ports, _) = &header.nodes;
    if let Some(import) = imports.first() {
        return Err(rejected(tree, import));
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
                _ => return Err(rejected(tree, item.as_ref())),
            },
            // `generate ... endgenerate`
            NonPortModuleItem::GenerateRegion(_) => todo!(),
            // the timeunits only scale delays, which are not supported
            NonPortModuleItem::TimeunitsDeclaration(_) => {}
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
/// ├── ContinuousAssign                     assign y = a & b
/// ├── AlwaysConstruct                      always_ff @(posedge clk) ..., always_comb ...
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
) -> Result<Module, String> {
    match item {
        ModuleCommonItem::ModuleOrGenerateItemDeclaration(declaration) => {
            module_or_generate_item_declaration(global, local, tree, declaration)
        }
        ModuleCommonItem::ContinuousAssign(_) => todo!(),
        ModuleCommonItem::AlwaysConstruct(_) => todo!(),
        ModuleCommonItem::LoopGenerateConstruct(_) => todo!(),
        ModuleCommonItem::ConditionalGenerateConstruct(_) => todo!(),
        _ => Err(rejected(tree, item)),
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
/// │   ├── DataDeclaration                  logic r, reg [7:0] r = 0, typedef ...
/// │   ├── LocalParameterDeclaration        localparam N = 2
/// │   ├── ParameterDeclaration             parameter N = 2
/// │   ├── Empty                            ;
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
) -> Result<Module, String> {
    match declaration {
        ModuleOrGenerateItemDeclaration::PackageOrGenerateItemDeclaration(declaration) => {
            match declaration.as_ref() {
                PackageOrGenerateItemDeclaration::NetDeclaration(declaration) => {
                    net_declaration(global, local, tree, declaration)
                }
                PackageOrGenerateItemDeclaration::DataDeclaration(_) => todo!(),
                PackageOrGenerateItemDeclaration::LocalParameterDeclaration(_) => todo!(),
                PackageOrGenerateItemDeclaration::ParameterDeclaration(_) => todo!(),
                PackageOrGenerateItemDeclaration::Empty(_) => todo!(),
                _ => Err(rejected(tree, declaration.as_ref())),
            }
        }
        ModuleOrGenerateItemDeclaration::GenvarDeclaration(_) => todo!(),
        _ => Err(rejected(tree, declaration)),
    }
}

/// Declares, in the current scope of `local`, each net of the net declaration
/// `declaration`, in the syntax tree `tree` it belongs to, as a fresh private controlled
/// variable of the instance, of the sort of its type, evaluated in the global scope
/// `global` and the local scope `local`. The reactive module of the assignments of the
/// nets, as `wire w = a & b`, each driving its net as `assign w = a & b` would; the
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
) -> Result<Module, String> {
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
            _ => Err(rejected(tree, declaration.as_ref())),
        },
        _ => Err(rejected(tree, declaration)),
    }
}

/// Declares, in the current scope of `local`, the net of the net declaration assignment
/// `assignment`, in the syntax tree `tree` it belongs to, as a fresh private controlled
/// variable of the instance, of the sort `dtype`. The reactive module of its
/// assignment, evaluated in the global scope `global` and the local scope `local`, as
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
) -> Result<Module, String> {
    match &assignment.nodes {
        // a name, without unpacked dimensions
        (identifier, unpacked, driver) if unpacked.is_empty() => {
            let Some(name) = tree.get_str_trim(identifier) else {
                return Err(format!("no text for the net name {:?}", identifier));
            };
            let var = Var::new(dtype);
            local.insert(name, Entry::Ctrl(var))?;
            match driver {
                None => Ok(Module::empty()),
                // `w = a & b`
                Some((_, driver)) => {
                    let (wait, assign) = expression(global, local, tree, driver)?;
                    Module::combinatorial([var], wait, assign)
                }
            }
        }
        _ => Err(rejected(tree, assignment)),
    }
}

/// The value of the expression `expression`, in the syntax tree `tree` it belongs to,
/// elaborated in the global scope `global` and the local scope `local`: the variables it
/// awaits, and the block from their values to its value.
fn expression(
    global: &Global,
    local: &Local,
    tree: &SyntaxTree,
    expression: &Expression,
) -> Result<(Vec<Var>, Block), String> {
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
) -> Result<Module, String> {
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
/// ├── ParameterDeclaration
/// │   ├── Param  (parameter, type, ListOfParamAssignments)   parameter int N = 1
/// │   └── Type                                               parameter type T = logic   ✗
/// ├── LocalParameterDeclaration
/// │   ├── Param  (localparam, type, ListOfParamAssignments)  localparam int N = 1
/// │   └── Type                                               localparam type T = logic  ✗
/// ├── ParamList  (type, ListOfParamAssignments)              int N = 1
/// └── TypeList                                               type T = logic             ✗
/// ```
fn parameter_port_list(
    global: &Global,
    local: &mut Local,
    tree: &SyntaxTree,
    parameters: &ParameterPortList,
) -> Result<(), String> {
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
                match declaration.as_ref() {
                    ParameterDeclaration::Param(declaration) => {
                        let (_, _, assignments) = &declaration.nodes;
                        param_assignments(global, local, tree, assignments)?;
                    }
                    ParameterDeclaration::Type(declaration) => {
                        return Err(rejected(tree, declaration.as_ref()));
                    }
                }
            }
            ParameterPortDeclaration::LocalParameterDeclaration(declaration) => {
                match declaration.as_ref() {
                    LocalParameterDeclaration::Param(declaration) => {
                        let (_, _, assignments) = &declaration.nodes;
                        param_assignments(global, local, tree, assignments)?;
                    }
                    LocalParameterDeclaration::Type(declaration) => {
                        return Err(rejected(tree, declaration.as_ref()));
                    }
                }
            }
            ParameterPortDeclaration::ParamList(declaration) => {
                let (_, assignments) = &declaration.nodes;
                param_assignments(global, local, tree, assignments)?;
            }
            ParameterPortDeclaration::TypeList(declaration) => {
                return Err(rejected(tree, declaration.as_ref()));
            }
        }
    }
    Ok(())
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
) -> Result<(), String> {
    let (assignments,) = &assignments.nodes;
    for assignment in assignments.contents() {
        let (identifier, dimensions, default) = &assignment.nodes;
        let Some(name) = tree.get_str_trim(identifier) else {
            return Err(format!("no text for the parameter name {:?}", identifier));
        };
        if !dimensions.is_empty() {
            return Err(format!(
                "unsupported unpacked dimensions of parameter {:?}",
                name
            ));
        }
        let Some((_, default)) = default else {
            return Err(format!("no value for parameter {:?}", name));
        };
        let ConstantParamExpression::ConstantMintypmaxExpression(default) = default else {
            return Err(format!("unsupported value of parameter {:?}", name));
        };
        let ConstantMintypmaxExpression::Unary(default) = default.as_ref() else {
            return Err(format!("unsupported value of parameter {:?}", name));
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
) -> Result<(Vec<Var>, Vec<Var>), String> {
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
            AnsiPortDeclaration::Paren(port) => {
                return Err(rejected(tree, port.as_ref()));
            }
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
) -> Result<(&'a PortDirection, Var), String> {
    let (header, identifier, unpacked, default) = &port.nodes;
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the port name {:?}", identifier));
    };
    if !unpacked.is_empty() {
        return Err(format!(
            "unsupported unpacked dimensions of port {:?}",
            name
        ));
    }
    if default.is_some() {
        return Err(format!("unsupported default value of port {:?}", name));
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
                return Err(format!(
                    "unsupported direction {:?} of port {:?}",
                    tree.get_str_trim(direction).unwrap_or_default(),
                    name
                ));
            }
            let (PortDirection::Input(_) | PortDirection::Output(_)) = direction else {
                return Err(rejected(tree, port));
            };
            let NetPortType::DataType(net) = net else {
                return Err(rejected(tree, net));
            };
            let (net_type, dtype) = &net.nodes;
            match net_type {
                None | Some(NetType::Wire(_)) => {}
                Some(net_type) => return Err(rejected(tree, net_type)),
            }
            let dtype = data_type_or_implicit(global, local, tree, dtype)?;
            (direction, dtype)
        }
        Some(NetPortHeaderOrInterfacePortHeader::InterfacePortHeader(header)) => {
            return Err(rejected(tree, header.as_ref()));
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
) -> Result<(&'a PortDirection, Var), String> {
    let (header, identifier, unpacked, default) = &port.nodes;
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the port name {:?}", identifier));
    };
    if !unpacked.is_empty() {
        return Err(format!(
            "unsupported unpacked dimensions of port {:?}",
            name
        ));
    }
    if default.is_some() {
        return Err(format!("unsupported default value of port {:?}", name));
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
                return Err(format!(
                    "unsupported direction {:?} of port {:?}",
                    tree.get_str_trim(direction).unwrap_or_default(),
                    name
                ));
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
) -> Result<Words, String> {
    match dtype {
        DataTypeOrImplicit::DataType(dtype) => data_type(global, local, tree, dtype),
        DataTypeOrImplicit::ImplicitDataType(dtype) => {
            let (signing, dimensions) = &dtype.nodes;
            match signing {
                None | Some(Signing::Unsigned(_)) => {}
                Some(Signing::Signed(_)) => {
                    return Err(rejected(tree, dtype.as_ref()));
                }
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
) -> Result<Words, String> {
    match dtype {
        DataType::Vector(vector) => {
            let (_, signing, dimensions) = &vector.nodes;
            match signing {
                None | Some(Signing::Unsigned(_)) => {}
                Some(Signing::Signed(_)) => {
                    return Err(rejected(tree, dtype));
                }
            }
            packed_dimensions(global, local, tree, dimensions)
        }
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
) -> Result<Words, String> {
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
                _ => {
                    return Err(format!(
                        "unsupported range {:?}, other than [n:0]",
                        tree.get_str_trim(bracket).unwrap_or_default()
                    ));
                }
            }
        }
        [PackedDimension::UnsizedDimension(_)] | [_, _, ..] => {
            return Err(rejected(tree, dimensions));
        }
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
) -> Result<i64, String> {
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
                _ => Err(rejected(tree, expression)),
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
                Some("**") => {
                    let y = u32::try_from(y).map_err(|_| rejected(tree, expression))?;
                    x.checked_pow(y).ok_or_else(|| overflow(tree, expression))
                }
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
                _ => Err(rejected(tree, expression)),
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
        ConstantExpression::Inside(_) => Err(rejected(tree, expression)),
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
) -> Result<i64, String> {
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
        _ => Err(rejected(tree, primary)),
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
fn primary_literal(tree: &SyntaxTree, literal: &PrimaryLiteral) -> Result<i64, String> {
    let PrimaryLiteral::Number(number) = literal else {
        return Err(rejected(tree, literal));
    };
    let Number::IntegralNumber(number) = number.as_ref() else {
        return Err(rejected(tree, literal));
    };
    let IntegralNumber::DecimalNumber(number) = number.as_ref() else {
        return Err(rejected(tree, literal));
    };
    let DecimalNumber::UnsignedNumber(number) = number.as_ref() else {
        return Err(rejected(tree, literal));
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
) -> Result<i64, String> {
    let (identifier, select) = &parameter.nodes;
    let identifier = match identifier {
        PsParameterIdentifier::Scope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::N`, `cls::N`
            (Some(_), _) => return Err(rejected(tree, parameter)),
        },
        // `blk[0].N`
        PsParameterIdentifier::Generate(_) => return Err(rejected(tree, parameter)),
    };
    // the members, as in `N.a.b`, the bits, as in `N[0]`, and the part, as in `N[3:0]`
    let (members, bits, part) = &select.nodes;
    let (bits,) = &bits.nodes;
    if members.is_some() || !bits.is_empty() || part.is_some() {
        return Err(rejected(tree, parameter));
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl(_) | Entry::Intf(_) | Entry::Ctrl(_)) => {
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
) -> Result<i64, String> {
    let (function,) = &call.nodes;
    let (subroutine,) = &function.nodes;
    let (identifier, attributes, arguments) = match subroutine {
        SubroutineCall::TfCall(tf) => &tf.nodes,
        _ => return Err(rejected(tree, call)),
    };
    let identifier = match identifier {
        PsOrHierarchicalTfIdentifier::PackageScope(identifier) => match &identifier.nodes {
            (None, identifier) => identifier,
            // `pkg::f`, `cls::f`, `this.f`
            (Some(_), _) => return Err(rejected(tree, call)),
        },
        // `a.b.f`
        PsOrHierarchicalTfIdentifier::HierarchicalTfIdentifier(_) => {
            return Err(rejected(tree, call));
        }
    };
    // the attributes, as in `f (* keep *)`, and the arguments, as in `f()`
    if !attributes.is_empty() || arguments.is_some() {
        return Err(rejected(tree, call));
    }
    let Some(name) = tree.get_str_trim(identifier) else {
        return Err(format!("no text for the name {:?}", identifier));
    };
    match local.get(name) {
        Some(Entry::Const(value)) => Ok(*value),
        Some(Entry::Extl(_) | Entry::Intf(_) | Entry::Ctrl(_)) => {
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
) -> Result<i64, String> {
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
/// rejected: not RTL if it contains a construct that describes timing, verification, or
/// simulation, which synthesis does not take; unsupported otherwise.
pub(crate) fn rejected<'a>(tree: &SyntaxTree, node: impl Into<RefNodes<'a>>) -> String {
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
    format!("unsupported {:?}", text)
}

/// The error of an overflow in the constant expression `node`, in the syntax tree
/// `tree` it belongs to.
fn overflow<'a>(tree: &SyntaxTree, node: impl Into<RefNodes<'a>>) -> String {
    format!(
        "overflow in constant expression {:?}",
        tree.get_str_trim(node).unwrap_or_default()
    )
}
