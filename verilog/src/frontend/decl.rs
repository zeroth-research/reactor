//! Modules, parameters, ports, declarations, instances and initial values.

use super::arrays::{element_at, resolve};
use super::design::ModuleDecl;
use super::{Cx, LARGEST, Phase, Result, VARIABLE_TARGET, has_tokens};
use crate::ast::{
    Array, Cast, Conn, Const, Decl, Dir, Elem, Elems, Error, Expr, ExprKind, Formal, Index, Init,
    Instance, Item, Lvalue, LvalueKind, Module, Name, OutOfRange, Override, Param, Port, Select,
    SignalId, Span, Stmt, StmtKind, Ty, UnOp, Warning, Written,
};
use crate::constant::{self, Failure};
use crate::value::BitVec;
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use std::collections::{BTreeMap, BTreeSet};
use sv_parser as sv;
use sv_parser::{Iter, RefNode, RefNodes};

/// If `text` is a literal that is x in every bit (`'x`, `4'bxxxx`, `1'hx`,
/// in parentheses or not), its size: `None` if unsized.
pub(super) fn unknown_value(text: &str) -> Option<Option<usize>> {
    let mut t: String = text
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .collect();
    while t.starts_with('(') && t.ends_with(')') {
        t = t[1..t.len() - 1].to_string();
    }
    let (size, rest) = t.split_once('\'')?;
    let size = match size {
        "" => None,
        n => Some(n.parse().ok()?),
    };
    let rest = rest.to_ascii_lowercase();
    let rest = rest.strip_prefix('s').unwrap_or(&rest);
    let digits = match rest.strip_prefix(['b', 'o', 'd', 'h']) {
        Some(d) if !d.is_empty() => d,
        _ => rest,
    };
    (!digits.is_empty() && digits.chars().all(|c| c == 'x')).then_some(size)
}

/// The declared type of a value parameter.
#[derive(Clone, Copy)]
enum ParamTy {
    /// None (`parameter N = 8`): the type of the final value.
    OfValue,
    /// A data type or a range (`parameter int N`, `parameter [3:0] K`).
    Typed(Ty),
    /// A signing but no range (`parameter signed P`): signed or unsigned as
    /// declared, with the width of the final value, overrides included
    /// (IEEE 1800-2017 §6.20.2); the bits are kept.
    Signing(bool),
}

/// A declared port: its direction (`None` for `inout`), name, type and
/// position, the size of its unpacked dimension and whether that is
/// descending (`a [3:0]`) if it has one, and whether the declaration gives
/// a data type or net type (`input logic a`, `input wire a`), as opposed to
/// a range or nothing (`output [3:0] q`): only a port without one may be
/// declared again in the body of a non-ANSI module (`reg [3:0] q;`).
pub(super) struct PortDecl {
    pub(super) dir: Option<Dir>,
    pub(super) name: Name,
    pub(super) ty: Ty,
    pub(super) span: Span,
    pub(super) array: Option<(usize, bool)>,
    pub(super) data_type: bool,
}

/// The ports of a module with a non-ANSI port list, while its body is read.
pub(super) struct NonAnsi {
    /// The names of the port list, with their positions.
    pub(super) listed: BTreeMap<Name, Span>,
    /// The ports declared so far.
    pub(super) ports: BTreeMap<Name, DeclaredPort>,
}

/// A port declared in the body of a non-ANSI module, and whether a
/// variable or net declaration has declared it again.
pub(super) struct DeclaredPort {
    pub(super) port: PortDecl,
    pub(super) redeclared: bool,
}

/// Whether a port type gives a data type or a net type (`logic`, `wire
/// [3:0]`), not only a signing and range.
fn has_data_type(t: &sv::NetPortType) -> bool {
    match t {
        sv::NetPortType::DataType(t) => {
            let (net, ty) = &t.nodes;
            net.is_some() || matches!(ty, sv::DataTypeOrImplicit::DataType(_))
        }
        _ => true,
    }
}

/// Whether the module item is a declaration (of parameters, signals or
/// arrays), which the first pass over a module body reads.
fn is_declaration(item: &sv::NonPortModuleItem) -> bool {
    let sv::NonPortModuleItem::ModuleOrGenerateItem(item) = item else {
        return false;
    };
    let sv::ModuleOrGenerateItem::ModuleItem(item) = item.as_ref() else {
        return false;
    };
    matches!(
        &item.nodes.1,
        sv::ModuleCommonItem::ModuleOrGenerateItemDeclaration(_)
    )
}

/// Whether the module item is a `parameter` or `localparam` declaration,
/// the only items a blackbox may have.
fn is_parameter_declaration(item: &sv::NonPortModuleItem) -> bool {
    let sv::NonPortModuleItem::ModuleOrGenerateItem(item) = item else {
        return false;
    };
    let sv::ModuleOrGenerateItem::ModuleItem(item) = item.as_ref() else {
        return false;
    };
    let sv::ModuleCommonItem::ModuleOrGenerateItemDeclaration(d) = &item.nodes.1 else {
        return false;
    };
    matches!(
        d.as_ref(),
        sv::ModuleOrGenerateItemDeclaration::PackageOrGenerateItemDeclaration(d)
            if matches!(
                d.as_ref(),
                sv::PackageOrGenerateItemDeclaration::LocalParameterDeclaration(_)
                    | sv::PackageOrGenerateItemDeclaration::ParameterDeclaration(_)
            )
    )
}

impl Cx<'_> {
    pub(super) fn module(&mut self, m: ModuleDecl) -> Result<Module> {
        match m {
            ModuleDecl::Ansi(m) => self.module_ansi(m),
            ModuleDecl::Nonansi(m) => self.module_nonansi(m),
        }
    }

    /// The module of the header parts, without ports and items yet.
    fn begin(
        &mut self,
        attrs: &[sv::AttributeInstance],
        lifetime: &Option<sv::Lifetime>,
        name: &sv::ModuleIdentifier,
        imports: &Vec<sv::PackageImportDeclaration>,
        timeunits: &Option<sv::TimeunitsDeclaration>,
        params: &Option<sv::ParameterPortList>,
    ) -> Result<Module> {
        let blackbox = self.module_attributes(attrs)?;
        self.absent(lifetime, "lifetime")?;
        self.absent(imports, "package import")?;
        self.absent(timeunits, "timeunits declaration")?;
        let mut module = Module {
            name: self.identifier(&name.nodes.0)?,
            params: Vec::new(),
            ports: Vec::new(),
            decls: Vec::new(),
            arrays: Vec::new(),
            items: Vec::new(),
            inits: Vec::new(),
            pins: Vec::new(),
            blackbox,
            warnings: Vec::new(),
            tristates: Vec::new(),
            out_of_range: OutOfRange::default(),
        };
        if let Some(params) = params {
            self.parameter_port_list(params, &mut module)?;
        }
        Ok(module)
    }

    /// Checks that a blackbox has no body other than parameter
    /// declarations (`item`).
    fn blackbox_body<'a>(
        &self,
        m: &Module,
        item: impl Into<RefNodes<'a>>,
        parameter: bool,
    ) -> Result<()> {
        if m.blackbox && !parameter {
            return self.err(
                item,
                format!(
                    "the blackbox `{}` has a body: a blackbox declares only its ports and \
                     parameters",
                    m.name
                ),
            );
        }
        Ok(())
    }

    fn module_ansi(&mut self, m: &sv::ModuleDeclarationAnsi) -> Result<Module> {
        let (header, timeunits, items, _, _) = &m.nodes;
        let (attrs, _, lifetime, name, imports, params, ports, _) = &header.nodes;
        let mut module = self.begin(attrs, lifetime, name, imports, timeunits, params)?;
        if let Some(ports) = ports
            && let Some(list) = &ports.nodes.0.nodes.1
        {
            let mut prev = None;
            for (attrs, port) in list.contents() {
                self.absent(attrs, "attribute")?;
                let p = if module.blackbox {
                    self.blackbox_port(port, prev, &module.name)?
                } else {
                    self.port(port, prev)?
                };
                prev = Some((p.dir, p.ty));
                self.add_port(&mut module, p)?;
            }
        }
        // with a parameter port list, a `parameter` in the body is local
        let body_overridable = params.is_none();
        for item in items {
            self.blackbox_body(&module, item, is_parameter_declaration(item))?;
            self.module_item(item, &mut module, body_overridable)?;
        }
        self.state.phase = Phase::Items;
        for item in items {
            self.module_item(item, &mut module, body_overridable)?;
        }
        self.finish(module)
    }

    /// A module with a non-ANSI port list: the header names the ports,
    /// declarations in the body (`input logic [7:0] a;`) give their
    /// directions and types. A port declared without a data type (`output
    /// [3:0] q;`, `output q;`) may be declared again as a variable or net
    /// of the same type (`reg [3:0] q;`, Verilog's style), which may give
    /// it an initial value. The ports keep the order of the header.
    fn module_nonansi(&mut self, m: &sv::ModuleDeclarationNonansi) -> Result<Module> {
        let (header, timeunits, items, _, _) = &m.nodes;
        let (attrs, _, lifetime, name, imports, params, ports, _) = &header.nodes;
        let mut module = self.begin(attrs, lifetime, name, imports, timeunits, params)?;
        let mut order: Vec<(Name, Span)> = Vec::new();
        let list = ports.nodes.0.nodes.1.contents();
        // `module m();` has one empty port
        let empty = matches!(list.as_slice(), [sv::Port::NonNamed(p)] if p.nodes.0.is_none());
        for p in list.into_iter().filter(|_| !empty) {
            let id = match p {
                sv::Port::NonNamed(p) => match &p.nodes.0 {
                    Some(sv::PortExpression::PortReference(r)) => {
                        let (id, select) = &r.nodes;
                        if has_tokens(select) {
                            return self.not_supported(
                                p.as_ref(),
                                "a select in a non-ANSI port list not supported",
                            );
                        }
                        id
                    }
                    Some(e) => {
                        return self
                            .not_supported(e, "concatenations in a port list not supported");
                    }
                    None => return self.not_supported(p.as_ref(), "empty port not supported"),
                },
                sv::Port::Named(p) => {
                    return self.not_supported(
                        p.as_ref(),
                        "explicitly named ports (`.a(x)`) in a port list not supported",
                    );
                }
            };
            let name = self.identifier(&id.nodes.0)?;
            let span = self.span(id);
            if let Some((_, prev)) = order.iter().find(|(n, _)| *n == name) {
                return self.err(id, format!("port `{name}` already listed at {prev}"));
            }
            order.push((name, span));
        }
        self.state.nonansi = Some(NonAnsi {
            listed: order.iter().cloned().collect(),
            ports: BTreeMap::new(),
        });
        let body_overridable = params.is_none();
        for item in items {
            match item {
                sv::ModuleItem::PortDeclaration(d) => {
                    let (d, _) = d.as_ref();
                    for p in self.port_declaration(d)? {
                        let nonansi = self.state.nonansi.as_mut().expect("set above");
                        if !nonansi.listed.contains_key(&p.name) {
                            return Err(Error::new(
                                p.span,
                                format!(
                                    "`{}` is not in the port list of `{}`",
                                    p.name, module.name
                                ),
                            ));
                        }
                        if let Some(prev) = nonansi.ports.get(&p.name) {
                            return Err(Error::new(
                                p.span,
                                format!("port `{}` already declared at {}", p.name, prev.port.span),
                            ));
                        }
                        nonansi.ports.insert(
                            p.name.clone(),
                            DeclaredPort {
                                port: p,
                                redeclared: false,
                            },
                        );
                    }
                }
                sv::ModuleItem::NonPortModuleItem(item) => {
                    self.blackbox_body(&module, item.as_ref(), is_parameter_declaration(item))?;
                    self.module_item(item, &mut module, body_overridable)?;
                }
            }
        }
        // the ports, with their arrays, before the items use them
        let mut nonansi = self.state.nonansi.take().expect("set above");
        for (name, span) in order {
            let Some(declared) = nonansi.ports.remove(&name) else {
                return Err(Error::new(
                    span,
                    format!("port `{name}` has no declaration (`input`, `output` or `inout`)"),
                ));
            };
            self.add_port(&mut module, declared.port)?;
        }
        self.state.phase = Phase::Items;
        for item in items {
            if let sv::ModuleItem::NonPortModuleItem(item) = item {
                self.module_item(item, &mut module, body_overridable)?;
            }
        }
        self.finish(module)
    }

    /// What the items have left to do once they are read: arrays, initial
    /// values, constants, and the overrides that name no parameter.
    fn finish(&mut self, mut module: Module) -> Result<Module> {
        module.arrays = std::mem::take(&mut self.state.arrays);
        module.inits = std::mem::take(&mut self.state.inits);
        self.unknown_values(&module)?;
        resolve(&mut module, std::mem::take(&mut self.state.loads))?;
        complete_enum_cases(&mut module, &self.state.enums);
        constants(&mut module);
        merge_bit_assigns(&mut module);
        for o in self.overrides {
            if !self.state.used.contains(&o.name) {
                let msg = if module.params.iter().any(|p| p.name == o.name) {
                    format!("parameter `{}` of `{}` is local", o.name, module.name)
                } else {
                    format!("`{}` has no parameter `{}`", module.name, o.name)
                };
                return Err(Error::at(o.span, msg));
            }
        }
        Ok(module)
    }

    /// Adds the port `p` to `m`: an `inout` port to the pins, a port with
    /// an unpacked dimension as one port per element (`a[0]`, `a[1]`, …,
    /// in the order of their addresses) and an array, like the elements of
    /// an array declared in the body.
    fn add_port(&mut self, m: &mut Module, p: PortDecl) -> Result<()> {
        let Some((size, descending)) = p.array else {
            let decl = Decl::new(SignalId::signal(p.name), p.ty, p.span);
            match p.dir {
                Some(dir) => m.ports.push(Port { dir, decl }),
                None => m.pins.push(decl),
            }
            return Ok(());
        };
        let Some(dir) = p.dir else {
            return Err(Error::unsupported(
                p.span,
                format!(
                    "`inout` port `{}` with an unpacked dimension not supported",
                    p.name
                ),
            ));
        };
        if m.blackbox {
            return Err(Error::unsupported(
                p.span,
                format!(
                    "port `{}` of the blackbox `{}` has an unpacked dimension: not supported",
                    p.name, m.name
                ),
            ));
        }
        for k in 0..size {
            let decl = Decl::new(SignalId::element(p.name.clone(), k), p.ty, p.span);
            m.ports.push(Port { dir, decl });
        }
        self.state.arrays.push(Array {
            name: p.name,
            ty: p.ty,
            size,
            descending,
            span: p.span,
            rom: None,
        });
        Ok(())
    }

    /// The attributes of a module: only `(* blackbox *)`, without a value.
    /// Whether it is there.
    pub(super) fn module_attributes(&self, attrs: &[sv::AttributeInstance]) -> Result<bool> {
        let mut blackbox = false;
        self.attributes(attrs, "blackbox", |spec| {
            if spec.nodes.1.is_some() {
                return self.err(spec, "`blackbox` takes no value");
            }
            blackbox = true;
            Ok(())
        })?;
        Ok(blackbox)
    }

    /// A port of the blackbox `module`: its width must not depend on a
    /// parameter, since the values given to the parameters of a blackbox
    /// are not used.
    fn blackbox_port(
        &mut self,
        p: &sv::AnsiPortDeclaration,
        prev: Option<(Option<Dir>, Ty)>,
        module: &str,
    ) -> Result<PortDecl> {
        let decl = self.port(p, prev)?;
        // the first parameter named in the declaration, other than by the
        // port's own name
        let param = Iter::new(p.into()).find_map(|n| match n {
            RefNode::SimpleIdentifier(x) => {
                let span = self.span(x);
                let name = self.text(x);
                (span != decl.span && self.state.params.contains_key(&name)).then_some(span)
            }
            _ => None,
        });
        match param {
            Some(span) => Err(Error::new(
                span,
                format!(
                    "the width of port `{}` of the blackbox `{module}` depends on a \
                     parameter: the widths of blackbox ports must be constants",
                    decl.name
                ),
            )),
            None => Ok(decl),
        }
    }

    /// `#(parameter N = 8, localparam M = N + 1, …)` or `#(N = 8, …)`.
    fn parameter_port_list(&mut self, l: &sv::ParameterPortList, m: &mut Module) -> Result<()> {
        match l {
            sv::ParameterPortList::Assignment(a) => {
                let (first, rest) = &a.nodes.1.nodes.1;
                self.param_assignments(ParamTy::OfValue, first, true, m)?;
                for (_, d) in rest {
                    self.parameter_port_declaration(d, m)?;
                }
                Ok(())
            }
            sv::ParameterPortList::Declaration(d) => {
                for d in d.nodes.1.nodes.1.contents() {
                    self.parameter_port_declaration(d, m)?;
                }
                Ok(())
            }
            sv::ParameterPortList::Empty(_) => Ok(()),
        }
    }

    fn parameter_port_declaration(
        &mut self,
        d: &sv::ParameterPortDeclaration,
        m: &mut Module,
    ) -> Result<()> {
        match d {
            sv::ParameterPortDeclaration::ParameterDeclaration(p) => {
                self.parameter_declaration(p, true, m)
            }
            sv::ParameterPortDeclaration::LocalParameterDeclaration(p) => match p.as_ref() {
                sv::LocalParameterDeclaration::Param(p) => {
                    let (_, ty, list) = &p.nodes;
                    let ty = self.param_type(ty)?;
                    self.param_assignments(ty, list, false, m)
                }
                p => self.not_supported(p, "type parameters not supported"),
            },
            sv::ParameterPortDeclaration::ParamList(p) => {
                let (ty, list) = &p.nodes;
                let ty = self.param_data_type(ty)?;
                self.param_assignments(ParamTy::Typed(ty), list, true, m)
            }
            d => self.not_supported(d, "type parameters not supported"),
        }
    }

    fn parameter_declaration(
        &mut self,
        p: &sv::ParameterDeclaration,
        overridable: bool,
        m: &mut Module,
    ) -> Result<()> {
        match p {
            sv::ParameterDeclaration::Param(p) => {
                let (_, ty, list) = &p.nodes;
                let ty = self.param_type(ty)?;
                self.param_assignments(ty, list, overridable, m)
            }
            p => self.not_supported(p, "type parameters not supported"),
        }
    }

    /// The declared type of a parameter (see [`ParamTy`]).
    fn param_type(&self, t: &sv::DataTypeOrImplicit) -> Result<ParamTy> {
        match t {
            sv::DataTypeOrImplicit::DataType(t) => self.param_data_type(t).map(ParamTy::Typed),
            sv::DataTypeOrImplicit::ImplicitDataType(t) => match &t.nodes {
                (None, dims) if dims.is_empty() => Ok(ParamTy::OfValue),
                (Some(signing), dims) if dims.is_empty() => {
                    Ok(ParamTy::Signing(matches!(signing, sv::Signing::Signed(_))))
                }
                (signing, dims) => self.vector(signing, dims).map(ParamTy::Typed),
            },
        }
    }

    /// `int`, or a vector type.
    fn param_data_type(&self, t: &sv::DataType) -> Result<Ty> {
        match t {
            sv::DataType::Atom(a) => match &a.nodes {
                (sv::IntegerAtomType::Int(_), None) => Ok(Ty::INT),
                _ => self.not_supported(
                    t,
                    format!(
                        "parameter type `{}` not supported, use `int` or `logic`",
                        self.text(t)
                    ),
                ),
            },
            t => self.data_type(t),
        }
    }

    /// `N = v, M = w, …` of a parameter declaration with type `ty`. An
    /// overridable parameter takes the value of the instance if it gives
    /// one.
    fn param_assignments(
        &mut self,
        ty: ParamTy,
        list: &sv::ListOfParamAssignments,
        overridable: bool,
        m: &mut Module,
    ) -> Result<()> {
        for a in list.nodes.0.contents() {
            let (id, dims, default) = &a.nodes;
            self.absent(dims, "unpacked dimension")?;
            let name = self.identifier(&id.nodes.0)?;
            let span = self.span(id);
            if let Some(prev) = m.params.iter().find(|p| p.name == name) {
                return self.err(id, format!("`{name}` already declared at {}", prev.span));
            }
            let given = self.overrides.iter().find(|o| o.name == name);
            let (value, at) = match (given, default) {
                (Some(o), _) if overridable => {
                    self.state.used.insert(name.clone());
                    (o.value.clone(), o.span)
                }
                (_, Some((_, e))) => {
                    let e = match e {
                        sv::ConstantParamExpression::ConstantMintypmaxExpression(m) => {
                            match m.as_ref() {
                                sv::ConstantMintypmaxExpression::Unary(e) => e,
                                m => {
                                    return self
                                        .not_supported(m, "min:typ:max expression not supported");
                                }
                            }
                        }
                        sv::ConstantParamExpression::Dollar(d) => {
                            return self.not_supported(
                                d.as_ref(),
                                "`$` not supported as a parameter value",
                            );
                        }
                        e => return self.not_supported(e, "type parameters not supported"),
                    };
                    (self.const_expression(e)?, Some(self.span(e)))
                }
                (_, None) => {
                    return self.err(
                        id,
                        format!(
                            "parameter `{name}` has no value: give it a default or set it \
                             in the instance"
                        ),
                    );
                }
            };
            // a typed parameter takes its value as in an assignment; an
            // untyped one has the type of its value
            let failed = |f| match f {
                Failure::NotConstant(why) => Err(Error::at(
                    at,
                    format!("expected a constant expression, got `{value}`: {why}"),
                )),
                // a value from outside the design has no position in it
                Failure::Error(e) if at.is_none() => Err(Error { span: None, ..e }),
                Failure::Error(e) => Err(e),
            };
            let value = match ty {
                ParamTy::Typed(ty) => constant::assigned(&value, ty).or_else(failed)?,
                ParamTy::OfValue => constant::value(&value).or_else(failed)?,
                ParamTy::Signing(signed) => {
                    let c = constant::value(&value).or_else(failed)?;
                    Const {
                        ty: Ty { signed, ..c.ty },
                        value: c.value,
                    }
                }
            };
            let ty = value.ty;
            self.state.params.insert(name.clone(), value.clone());
            m.params.push(Param {
                name,
                ty,
                value: value.value,
                overridable,
                span,
            });
        }
        Ok(())
    }

    /// A port of the ANSI header, with its direction (`None` for `inout`).
    /// Direction and type are inherited from the previous port (`prev`)
    /// where omitted (`input logic [7:0] a, b`).
    pub(super) fn port(
        &mut self,
        p: &sv::AnsiPortDeclaration,
        prev: Option<(Option<Dir>, Ty)>,
    ) -> Result<PortDecl> {
        let (dir, ty, id, dims, default) = match p {
            sv::AnsiPortDeclaration::Net(n) => {
                let (header, id, dims, default) = &n.nodes;
                let dims: Vec<&sv::UnpackedDimension> = dims.iter().collect();
                match header {
                    None => (None, None, id, dims, default),
                    Some(sv::NetPortHeaderOrInterfacePortHeader::NetPortHeader(h)) => {
                        let (dir, ty) = &h.nodes;
                        let ty = self.net_port_type(ty)?;
                        (dir.as_ref(), Some(ty), id, dims, default)
                    }
                    Some(h) => return self.unsupported(h),
                }
            }
            sv::AnsiPortDeclaration::Variable(v) => {
                let (header, id, dims, default) = &v.nodes;
                let dims = self.unpacked(dims)?;
                match header {
                    None => (None, None, id, dims, default),
                    Some(h) => {
                        let (dir, ty) = &h.nodes;
                        let ty = self.variable_port_type(ty)?;
                        (dir.as_ref(), Some(ty), id, dims, default)
                    }
                }
            }
            p => return self.unsupported(p),
        };
        let dir = match dir {
            Some(d) => self.direction(d)?,
            None => match prev {
                Some((dir, _)) => dir,
                None => return self.err(id, "port without direction"),
            },
        };
        let ty = match (ty, prev) {
            (Some(ty), _) => ty,
            (None, Some((_, ty))) => ty,
            (None, None) => unreachable!("the first port has a header"),
        };
        let name = self.identifier(&id.nodes.0)?;
        let array = self.array_size(&id.nodes.0, &dims)?;
        if let Some((_, value)) = default {
            self.port_initializer(dir, &name, self.span(id), array, value)?;
        }
        Ok(PortDecl {
            dir,
            name,
            ty,
            span: self.span(id),
            array,
            data_type: true,
        })
    }

    /// The direction of a port (`None` for `inout`).
    fn direction(&self, d: &sv::PortDirection) -> Result<Option<Dir>> {
        match d {
            sv::PortDirection::Input(_) => Ok(Some(Dir::Input)),
            sv::PortDirection::Output(_) => Ok(Some(Dir::Output)),
            sv::PortDirection::Inout(_) => Ok(None),
            d => self.unsupported(d),
        }
    }

    /// The type of a net port, `[wire] logic [7:0]` or `[7:0]`.
    fn net_port_type(&self, t: &sv::NetPortType) -> Result<Ty> {
        match t {
            sv::NetPortType::DataType(t) => {
                let (net, ty) = &t.nodes;
                if let Some(net) = net {
                    self.net_type(net)?;
                }
                self.data_type_or_implicit(ty)
            }
            t => self.unsupported(t),
        }
    }

    /// The type of a variable port, `logic [7:0]` or `var [7:0]`.
    fn variable_port_type(&self, t: &sv::VariablePortType) -> Result<Ty> {
        match &t.nodes.0 {
            sv::VarDataType::DataType(t) => self.data_type(t),
            sv::VarDataType::Var(v) => self.data_type_or_implicit(&v.nodes.1),
        }
    }

    /// The unpacked dimensions among `dims` (the others are rejected).
    pub(super) fn unpacked<'d>(
        &self,
        dims: &'d [sv::VariableDimension],
    ) -> Result<Vec<&'d sv::UnpackedDimension>> {
        dims.iter()
            .map(|d| match d {
                sv::VariableDimension::UnpackedDimension(d) => Ok(d.as_ref()),
                d => self.not_supported(d, "dynamic, associative and queue arrays not supported"),
            })
            .collect()
    }

    /// The initial value `value` of the port `name` declared at `span`
    /// (`output logic q = 1'b0`), an array if `array` gives its size: only
    /// outputs have one.
    fn port_initializer(
        &mut self,
        dir: Option<Dir>,
        name: &Name,
        span: Span,
        array: Option<(usize, bool)>,
        value: &sv::ConstantExpression,
    ) -> Result<()> {
        match dir {
            Some(Dir::Input) => {
                return self.not_supported(value, "default values of inputs not supported");
            }
            None => {
                return self.not_supported(value, "default values of `inout` ports not supported");
            }
            Some(Dir::Output) => {}
        }
        if array.is_some() {
            return self.not_supported(value, "initial values of array ports not supported");
        }
        // a constant expression in the grammar, so evaluated here
        let text = self.text(value);
        match unknown_value(&text) {
            Some(size) => self.state.unknown.push((name.clone(), size, span)),
            None => {
                // an initial value, like one in a declaration
                let e = self.const_expression(value)?;
                if let Some(x) = constant::signal(&e) {
                    return self.err(
                        value,
                        format!(
                            "expected a constant expression, got `{text}`: `{x}` is not a \
                             parameter"
                        ),
                    );
                }
                let id = SignalId::signal(name.clone());
                self.state.inits.push(Init::new(id, e, span));
            }
        }
        Ok(())
    }

    /// A port declaration in the body of a module with a non-ANSI port
    /// list: `input logic [7:0] a, b;`, `output reg q = 1'b0;`, `inout
    /// p;`, each name possibly with an unpacked dimension.
    fn port_declaration(&mut self, d: &sv::PortDeclaration) -> Result<Vec<PortDecl>> {
        // the type, whether a data type is given, and the names with their
        // dimensions and initial values
        type Names<'d> = Vec<(
            &'d sv::Identifier,
            Vec<&'d sv::UnpackedDimension>,
            Option<&'d sv::ConstantExpression>,
        )>;
        let (dir, ty, data_type, names): (Option<Dir>, Ty, bool, Names) = match d {
            sv::PortDeclaration::Input(i) => {
                let (attrs, d) = &i.nodes;
                self.absent(attrs, "attribute")?;
                match d {
                    sv::InputDeclaration::Net(n) => {
                        let (_, ty, list) = &n.nodes;
                        let names = list.nodes.0.contents().into_iter();
                        let names =
                            names.map(|(id, dims)| (&id.nodes.0, dims.iter().collect(), None));
                        (
                            Some(Dir::Input),
                            self.net_port_type(ty)?,
                            has_data_type(ty),
                            names.collect(),
                        )
                    }
                    sv::InputDeclaration::Variable(v) => {
                        let (_, ty, list) = &v.nodes;
                        let mut names = Vec::new();
                        for (id, dims) in list.nodes.0.contents() {
                            names.push((&id.nodes.0, self.unpacked(dims)?, None));
                        }
                        (Some(Dir::Input), self.variable_port_type(ty)?, true, names)
                    }
                }
            }
            sv::PortDeclaration::Output(o) => {
                let (attrs, d) = &o.nodes;
                self.absent(attrs, "attribute")?;
                match d {
                    sv::OutputDeclaration::Net(n) => {
                        let (_, ty, list) = &n.nodes;
                        let names = list.nodes.0.contents().into_iter();
                        let names =
                            names.map(|(id, dims)| (&id.nodes.0, dims.iter().collect(), None));
                        (
                            Some(Dir::Output),
                            self.net_port_type(ty)?,
                            has_data_type(ty),
                            names.collect(),
                        )
                    }
                    sv::OutputDeclaration::Variable(v) => {
                        let (_, ty, list) = &v.nodes;
                        let mut names = Vec::new();
                        for (id, dims, value) in list.nodes.0.contents() {
                            names.push((
                                &id.nodes.0,
                                self.unpacked(dims)?,
                                value.as_ref().map(|(_, e)| e),
                            ));
                        }
                        (Some(Dir::Output), self.variable_port_type(ty)?, true, names)
                    }
                }
            }
            sv::PortDeclaration::Inout(i) => {
                let (attrs, d) = &i.nodes;
                self.absent(attrs, "attribute")?;
                let (_, ty, list) = &d.nodes;
                let names = list.nodes.0.contents().into_iter();
                let names = names.map(|(id, dims)| (&id.nodes.0, dims.iter().collect(), None));
                (
                    None,
                    self.net_port_type(ty)?,
                    has_data_type(ty),
                    names.collect(),
                )
            }
            d => return self.unsupported(d),
        };
        let mut out = Vec::new();
        for (id, dims, value) in names {
            let name = self.identifier(id)?;
            let span = self.span(id);
            let array = self.array_size(id, &dims)?;
            if let Some(value) = value {
                self.port_initializer(dir, &name, span, array, value)?;
            }
            out.push(PortDecl {
                dir,
                name,
                ty,
                span,
                array,
                data_type,
            });
        }
        Ok(out)
    }

    fn net_type(&self, net: &sv::NetType) -> Result<()> {
        match net {
            sv::NetType::Wire(_) => Ok(()),
            n => self.not_supported(n, format!("net type `{}` not supported", self.text(n))),
        }
    }

    fn data_type_or_implicit(&self, t: &sv::DataTypeOrImplicit) -> Result<Ty> {
        match t {
            sv::DataTypeOrImplicit::DataType(t) => self.data_type(t),
            sv::DataTypeOrImplicit::ImplicitDataType(t) => {
                let (signing, dims) = &t.nodes;
                self.vector(signing, dims)
            }
        }
    }

    fn data_type(&self, t: &sv::DataType) -> Result<Ty> {
        match t {
            sv::DataType::Vector(v) => {
                let (kind, signing, dims) = &v.nodes;
                // `reg`, `logic` and `bit` are the same 2-state vector here
                // (`reg` and `logic` are one 4-state type in the standard)
                let _ = kind;
                self.vector(signing, dims)
            }
            t => self.not_supported(t, format!("type `{}` not supported", self.text(t))),
        }
    }

    /// `[signed|unsigned] [hi:0]`, at most one packed dimension.
    pub(super) fn vector(
        &self,
        signing: &Option<sv::Signing>,
        dims: &[sv::PackedDimension],
    ) -> Result<Ty> {
        let signed = matches!(signing, Some(sv::Signing::Signed(_)));
        let width = match dims {
            [] => 1,
            [sv::PackedDimension::Range(r)] => {
                let (hi, _, lo) = &r.nodes.0.nodes.1.nodes;
                let (hi, lo) = (self.const_int(hi)?, self.const_int(lo)?);
                if lo != 0 || hi < lo {
                    return self.not_supported(
                        r.as_ref(),
                        format!("range [{hi}:{lo}] not supported, only [N-1:0]"),
                    );
                }
                hi + 1
            }
            [d] => return self.unsupported(d),
            [_, d, ..] => {
                return self.not_supported(d, "more than one packed dimension not supported");
            }
        };
        Ok(Ty { width, signed })
    }

    /// A non-negative integer given by a constant expression of the grammar.
    pub(super) fn const_int(&self, e: &sv::ConstantExpression) -> Result<usize> {
        self.int_of(e, &self.const_expression(e)?)
    }

    /// The constant expression `e`, written at `node`, as a non-negative
    /// integer (see [`constant::int`]).
    pub(super) fn int_of<'a>(
        &self,
        node: impl Into<RefNodes<'a>> + Copy,
        e: &Expr,
    ) -> Result<usize> {
        let text = self.text(node);
        match constant::int(e) {
            Ok(n) if n > LARGEST as i64 => self.not_supported(
                node,
                format!(
                    "`{text}` is {n}: widths, sizes, counts and bounds up to {LARGEST} are \
                     supported (IEEE 1800 lets tools limit vectors to that many bits)"
                ),
            ),
            Ok(n) => usize::try_from(n)
                .or_else(|_| self.err(node, format!("`{text}` is negative ({n})"))),
            Err(Failure::NotConstant(why)) => self.err(
                node,
                format!("expected a constant integer, got `{text}`: {why}"),
            ),
            Err(Failure::Error(e)) => Err(e),
        }
    }

    /// An item of the module body; `overridable` says whether a
    /// `parameter` there can be set by instances. In the first pass
    /// ([`Phase::Declarations`]) only declarations are read.
    fn module_item(
        &mut self,
        item: &sv::NonPortModuleItem,
        m: &mut Module,
        overridable: bool,
    ) -> Result<()> {
        if self.state.phase == Phase::Declarations && !is_declaration(item) {
            return Ok(());
        }
        let sv::NonPortModuleItem::ModuleOrGenerateItem(item) = item else {
            if let sv::NonPortModuleItem::GenerateRegion(g) = item {
                return self.not_supported(g.as_ref(), "generate regions not supported");
            }
            return self.unsupported(item);
        };
        let item = match item.as_ref() {
            sv::ModuleOrGenerateItem::ModuleItem(i) => i,
            sv::ModuleOrGenerateItem::Module(i) => {
                let (attrs, i) = &i.nodes;
                self.absent(attrs, "attribute")?;
                return self.instantiation(i, m);
            }
            sv::ModuleOrGenerateItem::Parameter(p) => {
                return self.not_supported(p.as_ref(), "`defparam` not supported, use `#(.N(…))`");
            }
            i => return self.unsupported(i),
        };
        let (attrs, item) = &item.nodes;
        self.absent(attrs, "attribute")?;
        match item {
            sv::ModuleCommonItem::ModuleOrGenerateItemDeclaration(d) => match d.as_ref() {
                sv::ModuleOrGenerateItemDeclaration::PackageOrGenerateItemDeclaration(d) => {
                    self.declaration(d, m, overridable)
                }
                d => self.unsupported(d),
            },
            sv::ModuleCommonItem::ContinuousAssign(a) => match a.as_ref() {
                sv::ContinuousAssign::Net(a) => {
                    let (_, strength, delay, list, _) = &a.nodes;
                    self.absent(strength, "drive strength")?;
                    self.absent(delay, "delay")?;
                    for a in list.nodes.0.contents() {
                        let (lhs, _, rhs) = &a.nodes;
                        if self.tristate(lhs, rhs, m)? {
                            continue;
                        }
                        if let Some(target) = self.whole_net_array(lhs)? {
                            // one driver of the whole array, which assigns
                            // every element: a combinational block
                            let span = self.span(lhs);
                            let values = self.array_value(&target, rhs)?.into_iter();
                            let stmts = values
                                .enumerate()
                                .map(|(k, rhs)| {
                                    let kind =
                                        LvalueKind::Elem(Box::new(element_at(&target.name, k)));
                                    let lhs = Lvalue { kind, span };
                                    Stmt {
                                        kind: StmtKind::Blocking { lhs, rhs },
                                        span,
                                    }
                                })
                                .collect();
                            m.items.push(Item::AlwaysComb {
                                body: Stmt {
                                    kind: StmtKind::Block(stmts),
                                    span,
                                },
                                span,
                                written: Written::Keyword,
                            });
                            continue;
                        }
                        let lhs = self.net_lvalue(lhs)?;
                        let rhs = self.expr(rhs)?;
                        let span = lhs.span;
                        m.items.push(Item::Assign { lhs, rhs, span });
                    }
                    Ok(())
                }
                a => self.not_supported(a, "delay not supported"),
            },
            sv::ModuleCommonItem::AlwaysConstruct(a) => {
                m.items.push(self.always(a)?);
                Ok(())
            }
            sv::ModuleCommonItem::InitialConstruct(i) => self.initial(i),
            i => self.unsupported(i),
        }
    }

    /// `module #(.N(v), …) u1 (.a(x), …), u2 (…);`: parameter values and
    /// ports by name only.
    pub(super) fn instantiation(&self, i: &sv::ModuleInstantiation, m: &mut Module) -> Result<()> {
        let (module, values, list, _) = &i.nodes;
        let module = self.identifier(&module.nodes.0)?;
        let mut params = Vec::new();
        if let Some(values) = values {
            match &values.nodes.1.nodes.1 {
                None => {}
                Some(sv::ListOfParameterAssignments::Ordered(o)) => {
                    return self.not_supported(
                        o.as_ref(),
                        "positional parameter values not supported, write `#(.N(…))`",
                    );
                }
                Some(sv::ListOfParameterAssignments::Named(n)) => {
                    for a in n.nodes.0.contents() {
                        let (_, id, value) = &a.nodes;
                        let name = self.identifier(&id.nodes.0)?;
                        let Some(e) = &value.nodes.1 else {
                            return self.err(a, format!("no value for parameter `{name}`"));
                        };
                        if params.iter().any(|o: &Override| o.name == name) {
                            return self.err(id, format!("parameter `{name}` given twice"));
                        }
                        let value = match e {
                            sv::ParamExpression::MintypmaxExpression(m) => match m.as_ref() {
                                sv::MintypmaxExpression::Expression(x) => self.expr(x)?,
                                m => {
                                    return self
                                        .not_supported(m, "min:typ:max expression not supported");
                                }
                            },
                            sv::ParamExpression::Dollar(d) => {
                                return self
                                    .err(d.as_ref(), "`$` not supported as a parameter value");
                            }
                            e => return self.not_supported(e, "type parameters not supported"),
                        };
                        // evaluated where the parameter is declared, at its type
                        if let Some(x) = constant::signal(&value) {
                            return self.err(
                                e,
                                format!(
                                    "expected a constant expression, got `{}`: `{x}` is not a \
                                     parameter",
                                    self.text(e)
                                ),
                            );
                        }
                        params.push(Override {
                            name,
                            value,
                            span: Some(self.span(id)),
                        });
                    }
                }
            }
        }
        for h in list.contents() {
            let (name, conns) = &h.nodes;
            let (id, dims) = &name.nodes;
            self.absent(dims, "instance array")?;
            let mut out = Vec::new();
            match &conns.nodes.1 {
                None => {}
                Some(sv::ListOfPortConnections::Ordered(o)) => {
                    let list = o.nodes.0.contents();
                    // `u ()` has one empty connection, and no ports
                    let empty = list.iter().all(|c| !has_tokens(*c));
                    for (k, c) in list.into_iter().enumerate().filter(|_| !empty) {
                        let (attrs, e) = &c.nodes;
                        self.absent(attrs, "attribute")?;
                        let span = self.span(c);
                        let actual = match e {
                            Some(e) => Some(self.actual(e)?),
                            None => None,
                        };
                        let span = actual.as_ref().map_or(span, |e: &Expr| e.span);
                        out.push(Conn {
                            port: String::new(),
                            position: Some(k),
                            actual,
                            span,
                            formal: None,
                        });
                    }
                }
                Some(sv::ListOfPortConnections::Named(n)) => {
                    for c in n.nodes.0.contents() {
                        let c = match c {
                            sv::NamedPortConnection::Identifier(c) => c,
                            sv::NamedPortConnection::Asterisk(c) => {
                                return self.not_supported(
                                    c.as_ref(),
                                    "`.*` not supported, connect each port by name",
                                );
                            }
                        };
                        let (attrs, _, port, actual) = &c.nodes;
                        self.absent(attrs, "attribute")?;
                        let name = self.identifier(&port.nodes.0)?;
                        let span = self.span(port);
                        let actual = match actual {
                            // `.a` is `.a(a)`
                            None => Some(Expr {
                                kind: ExprKind::Var(name.clone()),
                                span,
                            }),
                            Some(p) => match &p.nodes.1 {
                                None => None,
                                Some(e) => Some(self.actual(e)?),
                            },
                        };
                        out.push(Conn {
                            port: name,
                            position: None,
                            actual,
                            span,
                            formal: None,
                        });
                    }
                }
            }
            m.items.push(Item::Instance(Instance {
                module: module.clone(),
                name: self.identifier(&id.nodes.0)?,
                params: params.clone(),
                conns: out,
                pins: Vec::new(),
                span: self.span(id),
            }));
        }
        Ok(())
    }

    /// The expression connected to a port: any expression, or the bare
    /// name of an array (for an array port).
    fn actual(&self, e: &sv::Expression) -> Result<Expr> {
        if let Some((a, addresses)) = self.array_operand(e)? {
            if addresses.len() != a.size || (0..a.size).any(|k| addresses[k] != a.address(k)) {
                return self.not_supported(
                    e,
                    "a slice connected to a port not supported: connect the whole array",
                );
            }
            return Ok(Expr {
                kind: ExprKind::Var(a.name),
                span: self.span(e),
            });
        }
        self.expr(e)
    }

    pub(super) fn declaration(
        &mut self,
        d: &sv::PackageOrGenerateItemDeclaration,
        m: &mut Module,
        overridable: bool,
    ) -> Result<()> {
        let parameter = matches!(
            d,
            sv::PackageOrGenerateItemDeclaration::LocalParameterDeclaration(_)
                | sv::PackageOrGenerateItemDeclaration::ParameterDeclaration(_)
        );
        if parameter && self.state.phase == Phase::Items {
            return Ok(());
        }
        match d {
            sv::PackageOrGenerateItemDeclaration::LocalParameterDeclaration(p) => {
                return match &p.0 {
                    sv::LocalParameterDeclaration::Param(p) => {
                        let (_, ty, list) = &p.nodes;
                        let ty = self.param_type(ty)?;
                        self.param_assignments(ty, list, false, m)
                    }
                    p => self.not_supported(p, "type parameters not supported"),
                };
            }
            sv::PackageOrGenerateItemDeclaration::ParameterDeclaration(p) => {
                return self.parameter_declaration(&p.0, overridable, m);
            }
            _ => {}
        }
        match d {
            sv::PackageOrGenerateItemDeclaration::NetDeclaration(n) => match n.as_ref() {
                sv::NetDeclaration::NetType(n) => {
                    let (net, strength, vs, ty, delay, list, _) = &n.nodes;
                    self.net_type(net)?;
                    self.absent(strength, "strength")?;
                    self.absent(vs, "`vectored`/`scalared`")?;
                    self.absent(delay, "delay")?;
                    let ty = self.data_type_or_implicit(ty)?;
                    for a in list.nodes.0.contents() {
                        let (id, dims, init) = &a.nodes;
                        let value = init.as_ref().map(|(_, e)| e);
                        self.declare(m, &id.nodes.0, ty, dims.iter().collect(), value, true)?;
                    }
                    Ok(())
                }
                n => self.unsupported(n),
            },
            sv::PackageOrGenerateItemDeclaration::DataDeclaration(d) => match d.as_ref() {
                sv::DataDeclaration::Variable(v) => {
                    let (konst, _, lifetime, ty, list, _) = &v.nodes;
                    self.absent(konst, "`const`")?;
                    self.absent(lifetime, "lifetime")?;
                    let (ty, members) = match ty {
                        sv::DataTypeOrImplicit::DataType(t)
                            if let sv::DataType::Enum(e) = t.as_ref() =>
                        {
                            let (ty, members) = self.enum_type(e, m)?;
                            (ty, Some(members))
                        }
                        ty => (self.data_type_or_implicit(ty)?, None),
                    };
                    if let Some(members) = &members {
                        for a in list.nodes.0.contents() {
                            if let sv::VariableDeclAssignment::Variable(a) = a {
                                let name = self.identifier(&a.nodes.0.nodes.0)?;
                                self.state.enums.insert(name, members.clone());
                            }
                        }
                    }
                    for a in list.nodes.0.contents() {
                        match a {
                            sv::VariableDeclAssignment::Variable(a) => {
                                let (id, dims, init) = &a.nodes;
                                let mut unpacked = Vec::new();
                                for d in dims {
                                    match d {
                                        sv::VariableDimension::UnpackedDimension(d) => {
                                            unpacked.push(d.as_ref())
                                        }
                                        d => {
                                            return self.not_supported(
                                                d,
                                                "dynamic, associative and queue arrays not \
                                                 supported",
                                            );
                                        }
                                    }
                                }
                                let value = init.as_ref().map(|(_, e)| e);
                                self.declare(m, &id.nodes.0, ty, unpacked, value, false)?;
                            }
                            a => return self.unsupported(a),
                        }
                    }
                    Ok(())
                }
                d => self.unsupported(d),
            },
            sv::PackageOrGenerateItemDeclaration::Empty(_) => Ok(()),
            d => self.unsupported(d),
        }
    }

    /// Declares the signal `id` of type `ty` in `m`, with the unpacked
    /// dimensions `dims` (an array) and the value `value` (a net's is an
    /// `assign`, a variable's an initial value).
    fn declare(
        &mut self,
        m: &mut Module,
        id: &sv::Identifier,
        ty: Ty,
        dims: Vec<&sv::UnpackedDimension>,
        value: Option<&sv::Expression>,
        net: bool,
    ) -> Result<()> {
        let name = self.identifier(id)?;
        let span = self.span(id);
        if self.state.phase == Phase::Items {
            return self.declared_value(m, name, span, value, net);
        }
        let array = self.array_size(id, &dims)?;
        let port = self.redeclared_port(&name, ty, span, array.is_some())?;
        let Some((size, descending)) = array else {
            if !port {
                m.decls
                    .push(Decl::new(SignalId::signal(name.clone()), ty, span));
            }
            return Ok(());
        };
        for k in 0..size {
            m.decls
                .push(Decl::new(SignalId::element(name.clone(), k), ty, span));
        }
        self.state.arrays.push(Array {
            name,
            ty,
            size,
            descending,
            span,
            rom: None,
        });
        Ok(())
    }

    /// The type of an anonymous enum (`enum logic [2:0] {IDLE, RUN = 3,
    /// DONE}`), its base type, with the values of its members. In the
    /// first pass each member is declared as a local parameter of the base
    /// type: the first is 0 unless given, each further one the previous
    /// plus 1 unless given; values must fit the base type and differ. The
    /// base type is `int` if none is given.
    fn enum_type(&mut self, e: &sv::DataTypeEnum, m: &mut Module) -> Result<(Ty, Vec<BitVec>)> {
        let (_, base, members, dims) = &e.nodes;
        if let Some(d) = dims.first() {
            return self.not_supported(d, "packed dimensions after an enum not supported");
        }
        let ty = match base {
            None => Ty::INT,
            Some(sv::EnumBaseType::Atom(a)) => match &a.nodes {
                (sv::IntegerAtomType::Int(_), signing) => Ty {
                    signed: !matches!(signing, Some(sv::Signing::Unsigned(_))),
                    ..Ty::INT
                },
                _ => {
                    return self.not_supported(
                        a.as_ref(),
                        format!("enum base type `{}` not supported", self.text(a.as_ref())),
                    );
                }
            },
            Some(sv::EnumBaseType::Vector(v)) => {
                let (_, signing, dim) = &v.nodes;
                let dims: Vec<sv::PackedDimension> = dim.iter().cloned().collect();
                self.vector(signing, &dims)?
            }
            Some(b) => {
                return self.not_supported(b, "enum base types named by a type not supported");
            }
        };
        let fits = |v: &BigInt| {
            let (lo, hi) = if ty.signed {
                let half = BigInt::one() << (ty.width - 1);
                (-half.clone(), half - 1)
            } else {
                (BigInt::zero(), (BigInt::one() << ty.width) - 1)
            };
            lo <= *v && *v <= hi
        };
        let mut values: Vec<BitVec> = Vec::new();
        let mut next = Some(BigInt::zero());
        for d in members.nodes.1.contents() {
            let (id, range, value) = &d.nodes;
            if let Some(r) = range {
                return self.not_supported(r, "enum member ranges (`A[3]`) not supported");
            }
            let name = self.identifier(&id.nodes.0)?;
            let v = match value {
                Some((_, e)) => {
                    let x = self.const_expression(e)?;
                    match constant::int(&x) {
                        Ok(v) => BigInt::from(v),
                        Err(Failure::NotConstant(why)) => {
                            return self.err(
                                e,
                                format!("expected a constant, got `{}`: {why}", self.text(e)),
                            );
                        }
                        Err(Failure::Error(e)) => return Err(e),
                    }
                }
                None => match &next {
                    Some(v) => v.clone(),
                    None => {
                        return self.err(
                            id,
                            format!("`{name}` would follow the largest value of the enum's type"),
                        );
                    }
                },
            };
            if !fits(&v) {
                return self.err(
                    id,
                    format!("the value {v} of `{name}` does not fit the enum's type `{ty}`"),
                );
            }
            let value = BitVec::from_signed(ty.width, v.clone());
            if let Some(k) = values.iter().position(|w| *w == value) {
                return self.err(
                    id,
                    format!(
                        "`{name}` has the value {v}, like the member number {} before",
                        k + 1
                    ),
                );
            }
            let n = v + 1;
            next = fits(&n).then_some(n);
            values.push(value.clone());
            if self.state.phase == Phase::Declarations {
                if let Some(prev) = m.params.iter().find(|p| p.name == name) {
                    return self.err(id, format!("`{name}` already declared at {}", prev.span));
                }
                self.state.params.insert(
                    name.clone(),
                    Const {
                        ty,
                        value: value.clone(),
                    },
                );
                m.params.push(Param {
                    name,
                    ty,
                    value,
                    overridable: false,
                    span: self.span(id),
                });
            }
        }
        Ok((ty, values))
    }

    /// The value `value` of the signal or array `name` declared at `span`,
    /// in the second pass: `wire y = e;` is `assign y = e;`, a variable's
    /// value its initial value.
    fn declared_value(
        &mut self,
        m: &mut Module,
        name: Name,
        span: Span,
        value: Option<&sv::Expression>,
        net: bool,
    ) -> Result<()> {
        let Some(e) = value else {
            return Ok(());
        };
        if let Some(a) = self.state.arrays.iter().find(|a| a.name == name).cloned() {
            if net {
                return self.not_supported(
                    e,
                    "a net array with a value not supported (declare it, then assign it)",
                );
            }
            return self.array_initializer(&a, e);
        }
        if net {
            let lhs = Lvalue {
                kind: LvalueKind::Var(name),
                span,
            };
            let rhs = self.expr(e)?;
            m.items.push(Item::Assign { lhs, rhs, span });
            return Ok(());
        }
        self.initializer(SignalId::signal(name), span, e)
    }

    /// Whether `name`, declared as a variable or net of type `ty` at
    /// `span` (`array` if with an unpacked dimension), is a port of a
    /// non-ANSI module declared without a data type (`output [3:0] q;`
    /// followed by `reg [3:0] q;`), which the declaration completes: the
    /// types must agree, and a port is declared again at most once.
    fn redeclared_port(&mut self, name: &Name, ty: Ty, span: Span, array: bool) -> Result<bool> {
        let Some(nonansi) = self.state.nonansi.as_mut() else {
            return Ok(false);
        };
        let Some(declared) = nonansi.ports.get_mut(name) else {
            if nonansi.listed.contains_key(name) {
                return Err(Error::new(
                    span,
                    format!(
                        "port `{name}` is declared here before its direction: declare it \
                         with `input`, `output` or `inout` first"
                    ),
                ));
            }
            return Ok(false);
        };
        let p = &declared.port;
        if p.data_type || declared.redeclared {
            return Err(Error::new(
                span,
                format!("`{name}` already declared at {}", p.span),
            ));
        }
        if array || p.array.is_some() {
            return Err(Error::unsupported(
                span,
                format!("port `{name}` declared again with an unpacked dimension: not supported"),
            ));
        }
        if p.ty != ty {
            return Err(Error::new(
                span,
                format!(
                    "`{name}` is declared as `{ty}` here and as a port of type `{}` at {}: \
                     declare both with the same type",
                    p.ty, p.span
                ),
            ));
        }
        declared.redeclared = true;
        Ok(true)
    }

    /// Reads `assign lhs = rhs;` if it drives an `inout` port `P` of `m`
    /// as a tristate, `c ? 'z : v` or `c ? v : 'z` (an open-drain or
    /// bidirectional pin): `P` becomes the input that is the value on the
    /// wire, and the outputs `P@oe` (`!c`, resp. `c`) and `P@out` (`v`)
    /// say what the module drives (see [`Module::tristates`]). The wire
    /// itself, with its other drivers and its pull-up, is the environment:
    /// `P` may take any value in every round, a sound over-approximation
    /// that a model of the bus refines (`P@oe → P == P@out` for a sole
    /// driver).
    fn tristate(
        &mut self,
        lhs: &sv::NetLvalue,
        rhs: &sv::Expression,
        m: &mut Module,
    ) -> Result<bool> {
        let sv::NetLvalue::Identifier(lv) = lhs else {
            return Ok(false);
        };
        let (id, select) = &lv.nodes;
        let id = match id {
            sv::PsOrHierarchicalNetIdentifier::PackageScope(p) if !has_tokens(&p.nodes.0) => {
                &p.nodes.1.nodes.0
            }
            sv::PsOrHierarchicalNetIdentifier::HierarchicalNetIdentifier(h) => {
                match self.simple_hierarchical(&h.nodes.0) {
                    Ok(id) => id,
                    Err(_) => return Ok(false),
                }
            }
            _ => return Ok(false),
        };
        let name = self.identifier(id)?;
        let span = self.span(lhs);
        if let Some((_, prev)) = m.tristates.iter().find(|(p, _)| *p == name) {
            return Err(Error::new(
                span,
                format!("`{name}` already driven at {prev}"),
            ));
        }
        let Some(k) = m.pins.iter().position(|p| p.name == name) else {
            return Ok(false);
        };
        let sv::Expression::ConditionalExpression(c) = rhs else {
            return self.not_supported(
                rhs,
                format!(
                    "`{name}` is an `inout` port: it may only be driven as a tristate, \
                     `assign {name} = c ? 'z : v;`"
                ),
            );
        };
        if has_tokens(select) {
            return self.not_supported(
                select,
                format!("a tristate drives all of `{name}`: no selects"),
            );
        }
        let (pred, _, attrs, then, _, els) = &c.nodes;
        self.absent(attrs, "attribute")?;
        let pred = match pred.nodes.0.contents().as_slice() {
            [sv::ExpressionOrCondPattern::Expression(p)] => p.as_ref(),
            _ => return self.not_supported(pred, "`&&&` and patterns not supported"),
        };
        let cond = self.expr(pred)?;
        let (enabled, value) = match (self.is_z(then), self.is_z(els)) {
            (true, false) => {
                let span = cond.span;
                let kind = ExprKind::Unary(UnOp::LogNot, Box::new(cond));
                (Expr { kind, span }, self.expr(els)?)
            }
            (false, true) => (cond, self.expr(then)?),
            _ => {
                return self.not_supported(
                    rhs,
                    format!(
                        "`{name}` is an `inout` port: it may only be driven as a tristate, \
                         with `'z` in exactly one branch (`c ? 'z : v`)"
                    ),
                );
            }
        };
        let pin = m.pins.remove(k);
        let ty = pin.ty;
        let output = |suffix: &str, ty: Ty, rhs: Expr| {
            let id = SignalId::signal(format!("{name}@{suffix}"));
            let lhs = Lvalue {
                kind: LvalueKind::Var(id.name()),
                span,
            };
            let port = Port {
                dir: Dir::Output,
                decl: Decl::new(id, ty, span),
            };
            (port, Item::Assign { lhs, rhs, span })
        };
        let (oe, oe_assign) = output("oe", Ty::BIT, enabled);
        let (out, out_assign) = output("out", ty, value);
        m.ports.push(Port {
            dir: Dir::Input,
            decl: pin,
        });
        m.ports.extend([oe, out]);
        m.items.extend([oe_assign, out_assign]);
        m.tristates.push((name, span));
        Ok(true)
    }

    /// Whether `e` is a literal all of whose digits are `z` (`'z`,
    /// `1'bz`, `8'hzz`, `4'b????`).
    fn is_z(&self, e: &sv::Expression) -> bool {
        let t: String = self
            .text(e)
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let Some((_, digits)) = t.split_once('\'') else {
            return false;
        };
        let digits = digits.trim_start_matches(['s', 'S']);
        let digits = match digits.chars().next() {
            Some('b' | 'B' | 'o' | 'O' | 'h' | 'H' | 'd' | 'D') => &digits[1..],
            _ => digits,
        };
        !digits.is_empty() && digits.chars().all(|c| matches!(c, 'z' | 'Z' | '?' | '_'))
    }

    /// The array that the target of an `assign` names as a whole, if it is
    /// the bare name of an array.
    fn whole_net_array(&self, lv: &sv::NetLvalue) -> Result<Option<Array>> {
        let sv::NetLvalue::Identifier(lv) = lv else {
            return Ok(None);
        };
        let (id, select) = &lv.nodes;
        let id = match id {
            sv::PsOrHierarchicalNetIdentifier::PackageScope(p) => {
                let (scope, id) = &p.nodes;
                if has_tokens(scope) {
                    return Ok(None);
                }
                &id.nodes.0
            }
            sv::PsOrHierarchicalNetIdentifier::HierarchicalNetIdentifier(h) => {
                self.simple_hierarchical(&h.nodes.0)?
            }
        };
        let id = self.identifier(id)?;
        Ok(self.whole_array_target(&id, has_tokens(select)))
    }

    /// The array `x` if it is one and assigned without a select
    /// (`selected` is false).
    pub(super) fn whole_array_target(&self, x: &str, selected: bool) -> Option<Array> {
        if selected {
            return None;
        }
        self.state.arrays.iter().find(|a| a.name == x).cloned()
    }

    /// The target of `assign`: like [`variable_lvalue`](Self::variable_lvalue),
    /// with constant selects only.
    fn net_lvalue(&self, lv: &sv::NetLvalue) -> Result<Lvalue> {
        let span = self.span(lv);
        let lv = match lv {
            sv::NetLvalue::Identifier(lv) => lv,
            sv::NetLvalue::Lvalue(c) => {
                let ls = c.nodes.0.nodes.1.contents();
                let ls = ls.into_iter().map(|l| self.net_lvalue(l));
                let kind = LvalueKind::Concat(ls.collect::<Result<_>>()?);
                return Ok(Lvalue { kind, span });
            }
            lv => return self.not_supported(lv, "assignment patterns not supported"),
        };
        let (id, select) = &lv.nodes;
        let id = match id {
            sv::PsOrHierarchicalNetIdentifier::PackageScope(p) => {
                let (scope, id) = &p.nodes;
                self.absent(scope, "package scope")?;
                &id.nodes.0
            }
            sv::PsOrHierarchicalNetIdentifier::HierarchicalNetIdentifier(h) => {
                self.simple_hierarchical(&h.nodes.0)?
            }
        };
        let id = self.identifier(id)?;
        let (member, bits, part) = &select.nodes;
        self.absent(member, "member select")?;
        let index = |e: &sv::ConstantExpression| {
            let x = self.const_expression(e)?;
            match constant::signal(&x) {
                Some(_) => self.not_supported(e, VARIABLE_TARGET),
                None => self.int_of(e, &x).map(Index::Const),
            }
        };
        let bits = &bits.nodes.0;
        let range = |p: &sv::ConstantPartSelectRange| -> Result<Select> {
            Ok(match p {
                sv::ConstantPartSelectRange::ConstantRange(r) => {
                    let (hi, _, lo) = &r.nodes;
                    Select::Part {
                        hi: self.const_int(hi)?,
                        lo: self.const_int(lo)?,
                    }
                }
                sv::ConstantPartSelectRange::ConstantIndexedRange(r) => {
                    let (base, op, width) = &r.nodes;
                    self.indexed(index(base)?, op, self.const_int(width)?)
                }
            })
        };
        if self.is_array(&id) {
            let (i, sel) = match (bits.as_slice(), part) {
                ([b], None) => (index(&b.nodes.1)?, None),
                ([b, c], None) => (index(&b.nodes.1)?, Some(Select::Bit(index(&c.nodes.1)?))),
                ([b], Some(p)) => (index(&b.nodes.1)?, Some(range(&p.nodes.1)?)),
                _ => return self.not_supported(select, self.whole_array(&id)),
            };
            let elem = Elem {
                array: id,
                index: i,
                sel,
                elems: Elems::Unresolved,
            };
            let kind = LvalueKind::Elem(Box::new(elem));
            return Ok(Lvalue { kind, span });
        }
        let sel = match (bits.as_slice(), part) {
            ([], None) => None,
            ([b], None) => Some(Select::Bit(index(&b.nodes.1)?)),
            ([], Some(p)) => Some(range(&p.nodes.1)?),
            _ => return self.not_supported(select, "multi-dimensional selects not supported"),
        };
        let kind = match sel {
            None => LvalueKind::Var(id),
            Some(sel) => LvalueKind::Select(id, sel),
        };
        Ok(Lvalue { kind, span })
    }

    /// `initial` with blocking assignments of initial values, `q = c;` or
    /// `m[3] = c;`, and `$readmemb("file", m);` or `$readmemh(…)` calls
    /// (one statement, or several in `begin … end`).
    pub(super) fn initial(&mut self, i: &sv::InitialConstruct) -> Result<()> {
        let only = "`initial` may only give signals initial values (`q = 8'd0;`) and load \
                    arrays from files (`$readmemb(\"file\", m);`)";
        let (_, s) = &i.nodes;
        let stmts: Vec<&sv::Statement> = match s {
            sv::StatementOrNull::Statement(s) => match &s.nodes.2 {
                sv::StatementItem::SeqBlock(b) => {
                    let stmts = self.seq_block(b, only)?;
                    let mut out = Vec::new();
                    for s in stmts {
                        match s {
                            sv::StatementOrNull::Statement(s) => out.push(s.as_ref()),
                            sv::StatementOrNull::Attribute(a) => self.absent(a, "attribute")?,
                        }
                    }
                    out
                }
                _ => vec![s],
            },
            sv::StatementOrNull::Attribute(a) => {
                self.absent(a, "attribute")?;
                Vec::new()
            }
        };
        for s in stmts {
            let (label, attrs, item) = &s.nodes;
            self.absent(label, "statement label")?;
            self.absent(attrs, "attribute")?;
            match item {
                sv::StatementItem::BlockingAssignment(a) => {
                    self.initial_assignment(&a.0, only)?;
                }
                sv::StatementItem::NonblockingAssignment(_) => {
                    return self.not_supported(
                        s,
                        "`initial` gives initial values with blocking assignments (`q = 8'd0;`), \
                         not `<=`",
                    );
                }
                sv::StatementItem::SubroutineCallStatement(c) => self.load(c, only)?,
                _ => return self.not_supported(s, only),
            }
        }
        Ok(())
    }

    /// `q = c;` or `m[3] = c;` in `initial`.
    fn initial_assignment(&mut self, a: &sv::BlockingAssignment, only: &str) -> Result<()> {
        let sv::BlockingAssignment::OperatorAssignment(a) = a else {
            return self.not_supported(a, only);
        };
        let (lhs, op, rhs) = &a.nodes;
        if self.text(op) != "=" {
            return self.not_supported(op, format!("`{}` not supported", self.text(op)));
        }
        let l = self.variable_lvalue(lhs)?;
        let target = match &l.kind {
            LvalueKind::Var(x) => SignalId::signal(x.clone()),
            LvalueKind::Elem(e) if e.sel.is_none() => match e.index {
                Index::Const(k) => SignalId::element(e.array.clone(), k),
                Index::Expr(_) => {
                    return self.not_supported(
                        lhs,
                        "the initial value of an element needs a constant address (`m[3] = \
                         8'd0;`)",
                    );
                }
            },
            _ => {
                return self.not_supported(
                    lhs,
                    "initial values are given to whole signals and elements (`q = 8'd0;`, \
                     `m[3] = 8'd0;`), not to selects or concatenations",
                );
            }
        };
        self.initializer(target, l.span, rhs)
    }

    /// The initial value `e` of `target` at `span`.
    fn initializer(&mut self, target: SignalId, span: Span, e: &sv::Expression) -> Result<()> {
        match unknown_value(&self.text(e)) {
            Some(size) => self.state.unknown.push((target.name(), size, span)),
            None => {
                let value = self.expr(e)?;
                self.state.inits.push(Init::new(target, value, span));
            }
        }
        Ok(())
    }

    /// Checks the initial values that are x in every bit: an x literal
    /// narrower than its signal is extended with zeros, so it would say
    /// that some bits are 0; and no signal has two initial values.
    fn unknown_values(&self, m: &Module) -> Result<()> {
        let signals = m.ports.iter().map(|p| &p.decl).chain(&m.decls);
        let widths: BTreeMap<&Name, usize> = signals.map(|d| (&d.name, d.ty.width)).collect();
        for (y, size, span) in self.state.unknown.iter() {
            if let (Some(n), Some(w)) = (size, widths.get(y))
                && n < w
            {
                return Err(Error::unsupported(
                    *span,
                    format!(
                        "the initial value of `{y}` has {n} x bits, but `{y}` has {w} bits, so \
                         the others would be 0: values are 2-state, x is accepted only as the \
                         whole initial value (`'x`), meaning none"
                    ),
                ));
            }
        }
        let unknown = &self.state.unknown;
        let mut all: Vec<(&Name, Span)> = (m.inits.iter().map(|i| (&i.target, i.span)))
            .chain(unknown.iter().map(|(y, _, span)| (y, *span)))
            .collect();
        all.sort_by_key(|(_, span)| *span);
        let mut seen: BTreeMap<&Name, Span> = BTreeMap::new();
        for (y, span) in all {
            if let Some(prev) = seen.insert(y, span) {
                return Err(Error::new(
                    span,
                    format!("`{y}` already has an initial value at {prev}"),
                ));
            }
        }
        Ok(())
    }
}

/// Makes every initialized signal that nothing drives a constant: its
/// initializer becomes an `assign` of the value (`logic [15:0] c =
/// 16'h392b;` and nothing writes `c`). A signal connected to an
/// instance whose ports are not known yet is left alone, as are values
/// that read signals, the elements of arrays (an array that is never written is a ROM, loaded
/// from a file) and inputs; [`typing::check`](crate::typing::check)
/// rejects what remains on a signal that is no register. Applying it
/// again changes nothing.
pub(crate) fn constants(m: &mut Module) {
    let mut driven: BTreeSet<Name> = BTreeSet::new();
    for item in &m.items {
        match item {
            // an output drives its actual; with the ports not known
            // yet, any connected name may be driven
            Item::Instance(i) => {
                for c in &i.conns {
                    if let (
                        Some(ExprKind::Var(y)),
                        None
                        | Some(Formal {
                            dir: Dir::Output, ..
                        }),
                    ) = (c.actual.as_ref().map(|e| &e.kind), &c.formal)
                    {
                        driven.insert(y.clone());
                    }
                }
            }
            _ => driven.extend(item.targets().into_iter().cloned()),
        }
    }
    let inputs: BTreeSet<&Name> = (m.ports.iter())
        .filter(|p| p.dir == Dir::Input)
        .map(|p| &p.decl.name)
        .collect();
    let (constants, inits): (Vec<Init>, Vec<Init>) =
        std::mem::take(&mut m.inits).into_iter().partition(|i| {
            let mut reads = Vec::new();
            i.value.reads(&mut reads);
            reads.is_empty()
                && i.id.index.is_none()
                && !driven.contains(&i.target)
                && !inputs.contains(&i.target)
        });
    m.inits = inits;
    for i in constants {
        let lhs = Lvalue {
            kind: LvalueKind::Var(i.target),
            span: i.span,
        };
        m.items.push(Item::Assign {
            lhs,
            rhs: i.value,
            span: i.span,
        });
    }
}

/// The position of an `assign` among the items and the bits `(hi, lo)` it
/// drives (the addresses, for elements of an array).
type Part = (usize, (usize, usize));

/// Merges the `assign`s that drive parts of one signal (`assign y[0] = a;
/// assign y[1] = b;`), or the elements of one array (`assign m[0] = a;
/// assign m[1] = b;`), into one driver, a combinational block of the same
/// assignments, at the position of the first: when their constant selects
/// cover the signal exactly, each bit once (each element once). A signal
/// and an array have one driver, so otherwise they stay apart, for the
/// checks to report.
fn merge_bit_assigns(m: &mut Module) {
    let decl = |y: &str| {
        (m.ports.iter().map(|p| &p.decl))
            .chain(&m.decls)
            .find(|d| d.name == y)
    };
    // the number of bits of a signal, of elements of an array
    let width = |y: &str| match m.arrays.iter().find(|a| a.name == y) {
        Some(a) => Some(a.size),
        None => decl(y).map(|d| d.ty.width),
    };
    // the parts of each signal or array, by the positions of their
    // `assign`s
    let mut parts: BTreeMap<Name, Vec<Part>> = BTreeMap::new();
    for (k, item) in m.items.iter().enumerate() {
        let Item::Assign { lhs, .. } = item else {
            continue;
        };
        let part = match &lhs.kind {
            LvalueKind::Select(y, sel) => match sel.constant() {
                Some(Some(bits)) if decl(y).is_some_and(|d| !d.is_element()) => {
                    Some((y.clone(), bits))
                }
                _ => None,
            },
            LvalueKind::Var(y) => decl(y).and_then(|d| {
                let a = d.id.index?;
                Some((d.id.base.clone(), (a, a)))
            }),
            LvalueKind::Elem(e) => match (&e.index, &e.sel) {
                (Index::Const(a), None) => Some((e.array.clone(), (*a, *a))),
                _ => None,
            },
            _ => None,
        };
        if let Some((y, bits)) = part {
            parts.entry(y).or_default().push((k, bits));
        }
    }
    let mut merged: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (y, ps) in parts {
        let Some(w) = width(&y) else { continue };
        let mut covered = vec![0u32; w];
        for (_, (hi, lo)) in &ps {
            for b in *lo..=*hi {
                if let Some(c) = covered.get_mut(b) {
                    *c += 1;
                }
            }
        }
        let exact = ps.iter().all(|(_, (hi, _))| *hi < w) && covered.iter().all(|c| *c == 1);
        if ps.len() > 1 && exact {
            let ks: Vec<usize> = ps.iter().map(|(k, _)| *k).collect();
            merged.insert(ks[0], ks);
        }
    }
    if merged.is_empty() {
        return;
    }
    let mut items: Vec<Option<Item>> = std::mem::take(&mut m.items).into_iter().map(Some).collect();
    for (first, ks) in merged {
        let mut stmts = Vec::new();
        let mut at = None;
        for k in ks {
            let Some(Item::Assign { lhs, rhs, span }) = items[k].take() else {
                unreachable!("an `assign`")
            };
            at.get_or_insert(span);
            stmts.push(Stmt {
                kind: StmtKind::Blocking { lhs, rhs },
                span,
            });
        }
        let span = at.expect("two parts");
        items[first] = Some(Item::AlwaysComb {
            body: Stmt {
                kind: StmtKind::Block(stmts),
                span,
            },
            span,
            written: Written::Keyword,
        });
    }
    m.items = items.into_iter().flatten().collect();
}

/// The name of the built-in blackbox with one output `y` of `width` bits
/// that [`complete_enum_cases`] instantiates; no module of a design has a
/// name starting with `$`.
pub(crate) fn any_name(width: usize) -> Name {
    format!("$any{width}")
}

/// The width of the built-in blackbox `name` (see [`any_name`]), if it is
/// one.
pub(crate) fn any_width(name: &str) -> Option<usize> {
    let w = name.strip_prefix("$any")?;
    if w.starts_with('0') {
        return None;
    }
    w.parse().ok().filter(|w| *w > 0)
}

/// The built-in blackbox `$any<width>` (see [`any_name`]): its output `y`
/// takes any value in every round.
pub(crate) fn any_module(width: usize) -> Module {
    let decl = Decl::new(SignalId::signal("y"), Ty::unsigned(width), Span::default());
    Module {
        name: any_name(width),
        params: Vec::new(),
        ports: vec![Port {
            dir: Dir::Output,
            decl,
        }],
        decls: Vec::new(),
        arrays: Vec::new(),
        items: Vec::new(),
        inits: Vec::new(),
        pins: Vec::new(),
        blackbox: true,
        warnings: Vec::new(),
        tristates: Vec::new(),
        out_of_range: OutOfRange::default(),
    }
}

/// Completes the `case`s of the combinational blocks of `m` that list
/// every member of the enum type of their selector, a signal of `enums`,
/// and have no `default`: the selector may still hold any other value of
/// its base type (its power-on value is any value, see
/// [`lower`](crate::lower)), and then, by IEEE 1800, no item runs and the
/// signals the `case` assigns keep their old values, a latch. Synthesis
/// tools that recognise the state machine treat those values as
/// unreachable instead. Both are refined by the `default` added here, in
/// which every signal the `case` assigns takes any value in every round:
/// the value of `y@any`, the output of an instance `any@y` of the built-in
/// blackbox `$any<w>` (see [`any_module`]), free like every blackbox
/// output. A `case` in an `always_ff` block needs no `default`: the
/// registers keep their values, as the standard says.
fn complete_enum_cases(m: &mut Module, enums: &BTreeMap<Name, Vec<BitVec>>) {
    let mut free: Vec<(Name, Span)> = Vec::new();
    let mut warnings = Vec::new();
    let types: BTreeMap<Name, Ty> = (m.ports.iter().map(|p| &p.decl))
        .chain(&m.decls)
        .map(|d| (d.name.clone(), d.ty))
        .collect();
    for item in &mut m.items {
        if let Item::AlwaysComb { body, .. } = item {
            complete_in(body, enums, &types, &mut free, &mut warnings);
        }
    }
    for (y, span) in free {
        let ty = types[&y];
        let any = format!("{y}@any");
        if m.decls.iter().any(|d| d.name == any) {
            continue;
        }
        m.decls.push(Decl::new(
            SignalId::signal(any.clone()),
            Ty::unsigned(ty.width),
            span,
        ));
        m.items.push(Item::Instance(Instance {
            module: any_name(ty.width),
            name: format!("any@{y}"),
            params: Vec::new(),
            conns: vec![Conn {
                port: "y".to_string(),
                position: None,
                actual: Some(Expr {
                    kind: ExprKind::Var(any),
                    span,
                }),
                span,
                formal: None,
            }],
            pins: Vec::new(),
            span,
        }));
    }
    m.warnings.extend(warnings);
}

/// Completes the `case`s in `s` (see [`complete_enum_cases`]), adding the
/// signals given a free value, with the position of the first `case`, to
/// `free`.
fn complete_in(
    s: &mut Stmt,
    enums: &BTreeMap<Name, Vec<BitVec>>,
    types: &BTreeMap<Name, Ty>,
    free: &mut Vec<(Name, Span)>,
    warnings: &mut Vec<Warning>,
) {
    let span = s.span;
    match &mut s.kind {
        StmtKind::Block(stmts) => {
            for s in stmts {
                complete_in(s, enums, types, free, warnings);
            }
        }
        StmtKind::If(_, a, b) => {
            complete_in(a, enums, types, free, warnings);
            complete_in(b, enums, types, free, warnings);
        }
        StmtKind::Case {
            sel,
            items,
            default,
            ..
        } => {
            for i in items.iter_mut() {
                complete_in(&mut i.body, enums, types, free, warnings);
            }
            if let Some(d) = default {
                complete_in(d, enums, types, free, warnings);
                return;
            }
            let ExprKind::Var(x) = &sel.kind else { return };
            let Some(members) = enums.get(x) else { return };
            let labels: BTreeSet<_> = (items.iter())
                .flat_map(|i| &i.labels)
                .filter_map(|l| constant::value(l).ok())
                .map(|c| c.value.unsigned().clone())
                .collect();
            if !members.iter().all(|v| labels.contains(v.unsigned())) {
                return;
            }
            let Some(width) = types.get(x).map(|t| t.width) else {
                return;
            };
            let mut targets = Vec::new();
            for i in items.iter() {
                i.body.targets(&mut targets);
            }
            let targets: Vec<Name> = (targets.into_iter())
                .filter(|y| types.contains_key(*y))
                .cloned()
                .collect();
            if targets.is_empty() {
                return;
            }
            let distinct: BTreeSet<_> = members.iter().map(|v| v.unsigned()).collect();
            let others = (BigUint::one() << width) - BigUint::from(distinct.len());
            if others.is_zero() {
                return;
            }
            let stmts = (targets.iter())
                .map(|y| {
                    let lhs = Lvalue {
                        kind: LvalueKind::Var(y.clone()),
                        span,
                    };
                    let rhs = Expr {
                        kind: ExprKind::Var(format!("{y}@any")),
                        span,
                    };
                    let rhs = match types[y] {
                        Ty { signed: true, .. } => Expr {
                            kind: ExprKind::Cast(Cast::Signed, Box::new(rhs)),
                            span,
                        },
                        _ => rhs,
                    };
                    Stmt {
                        kind: StmtKind::Blocking { lhs, rhs },
                        span,
                    }
                })
                .collect();
            *default = Some(Box::new(Stmt {
                kind: StmtKind::Block(stmts),
                span,
            }));
            let names: Vec<String> = targets.iter().map(|y| format!("`{y}`")).collect();
            warnings.push(Warning::new(
                span,
                format!(
                    "this `case` lists every member of the enum type of `{x}` and has no \
                     `default`: for the {others} other values of `{x}` (its power-on value may \
                     be one) {} {} any value in every round (IEEE 1800 keeps the old value, a \
                     latch; synthesis may treat them as unreachable)",
                    names.join(", "),
                    if names.len() == 1 { "takes" } else { "take" },
                ),
            ));
            for y in targets {
                if !free.iter().any(|(f, _)| *f == y) {
                    free.push((y, span));
                }
            }
        }
        StmtKind::NonBlocking { .. } | StmtKind::Blocking { .. } | StmtKind::Unknown { .. } => {}
    }
}
