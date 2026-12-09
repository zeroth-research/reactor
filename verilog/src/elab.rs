/*!
# Elaborating a module hierarchy

[`elaborate`] turns a [`Design`] into a tree of instances: the top module,
elaborated with its parameter values, and for each of its instances the
instantiated module, elaborated with the values the instance gives, and so
on. Every instance is a separate copy, so two instances of a module never
share signals. Recursive instantiation is rejected.

Elaboration also fills in the [`Formal`] of every connection, so that the
instantiating module can be checked on its own: a connection must name a
port, at most once. A connection by position (`m u (a, b);`) connects the
ports in the order of the module's header. Outputs may be left
unconnected (`.y()`, empty, or not mentioned). An input left unconnected
reads 0 in every time step: in the standard it floats (z, read as x), and
synthesis tools tie it to a constant, Quartus and Verilator to 0, so the
translation follows them and warns ([`Module::warnings`]). A clock port
left unconnected is then a clock without edges: the registers it clocks
keep their power-on values (see [`typing::domains`]).

A port with an unpacked dimension (an array port, whose elements are ports
of their own, see [`crate::frontend`]) is connected to the bare name of an
array of the instantiating module with as many elements of the same width,
element by element from the left, as IEEE 1800 connects unpacked arrays.

[`Module::warnings`]: crate::ast::Module::warnings
[`typing::domains`]: crate::typing::domains

A blackbox (a module marked `(* blackbox *)`, see
[`Module::blackbox`](crate::ast::Module::blackbox)) is elaborated like any
module, but the values given to its parameters have no effect (its port
widths are constants). Its `inout` ports go to
[`Instance::pins`](crate::ast::Instance::pins), each connected to a pin of
the instantiating module or to nothing; only the top module and
blackboxes have `inout` ports. A module that drives a pin as a tristate
([`Module::tristates`](crate::ast::Module::tristates)) is never
instantiated: its pins are the boundary of the design.

The signals of a hierarchy have *paths*: `x` in the top module, `u.x` in
its instance `u`, `u.v.x` deeper down. Several paths may denote the same
signal: a port connected to the name of a signal of its width is that
signal. [`Inst::naming`] gives every path its *name* in the translated
module: the path of the
outermost signal it is connected to. So the ports of the top module keep
their names, and the other names are paths, which simulators accept as
hierarchical names (`dut.u.x`). An input connected to any other
expression, or to a name of another width, keeps its own path, `u.a`; the
instantiating module drives it. The ports of a blackbox are no signals and
have no paths: the signals connected to its outputs are free values.
*/

use crate::ast::{
    Array, Conn, Dir, Error, ErrorKind, Expr, ExprKind, Formal, Instance, Item, Message, Module,
    Name, OutOfRange, Override, SignalId, Span, Warning,
};
use crate::frontend::{self, Design};
use crate::value::BitVec;
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, Error>;

/// An elaborated module and its instances.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Inst {
    pub module: Module,
    /// The elaborated instances, by instance name, in source order.
    pub children: Vec<(Name, Inst)>,
}

/// The path of an instance in the hierarchy: empty for the top module, `u`
/// for its instance `u`, `u.v` for the instance `v` of `u`. The signal `x`
/// of the instance has the path `u.v.x` ([`Path::signal`]).
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Path {
    /// `""` or the names of the instances, each followed by `.`.
    prefix: String,
}

impl Path {
    /// The path of the top module.
    pub fn top() -> Self {
        Self::default()
    }

    pub fn is_top(&self) -> bool {
        self.prefix.is_empty()
    }

    /// The path of the instance `u` of this instance.
    pub fn child(&self, u: &str) -> Self {
        Self {
            prefix: format!("{}{u}.", self.prefix),
        }
    }

    /// The path of the signal (or port) `x` of this instance: `u.v.x`.
    pub fn signal(&self, x: &str) -> Name {
        format!("{}{x}", self.prefix)
    }
}

/// `u.v`, empty for the top module.
impl std::fmt::Display for Path {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.prefix.trim_end_matches('.'))
    }
}

/// Parses a file and elaborates its top module with the default parameter
/// values.
pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Inst> {
    let d = frontend::parse_design_file(path)?;
    elaborate(&d, &d.top()?, &[])
}

/// Parses `source` and elaborates its top module with the default
/// parameter values.
pub fn load(source: &str, path: impl AsRef<std::path::Path>) -> Result<Inst> {
    let d = frontend::parse_design(source, path)?;
    elaborate(&d, &d.top()?, &[])
}

/// Elaborates the module `top` of `d` with the parameter values
/// `overrides`, and all instances below it.
pub fn elaborate(d: &Design, top: &str, overrides: &[Override]) -> Result<Inst> {
    if d.is_blackbox(top) {
        return Err(Error::unlocated(
            ErrorKind::User,
            format!("`{top}` is a blackbox: it cannot be the top module"),
        ));
    }
    let top = inst(d, top, overrides, &Path::top(), &mut Vec::new())?;
    debug_assert!(connected(&top), "a connection without its port");
    Ok(top)
}

/// Whether every connection of every instance in the hierarchy has its
/// [`Formal`] (what elaboration fills in).
fn connected(inst: &Inst) -> bool {
    let module = inst.module.instances();
    module.flat_map(|i| &i.conns).all(|c| c.formal.is_some())
        && inst.children.iter().all(|(_, c)| connected(c))
}

/// Adds the path of the instance to an error from inside it.
pub(crate) fn context<M: Message>(e: M, path: &Path) -> M {
    if path.is_top() {
        e
    } else {
        Message::map_msg(e, |msg| format!("{msg} (in instance `{path}`)"))
    }
}

/// Moves the connections of the `inout` ports of `child` (pins of a
/// blackbox) from `i`'s connections to [`Instance::pins`], checking that
/// each is connected to one of the `pins` of the module `module_name`;
/// adds the ports to `seen`.
fn connect_pins(
    i: &mut Instance,
    child: &Inst,
    pins: &BTreeMap<Name, usize>,
    module_name: &str,
    seen: &mut BTreeSet<Name>,
) -> Result<()> {
    let err = |span: Span, msg: String| Err(Error::new(span, msg));
    // `inout` ports are accepted only as pins of blackboxes
    let unsupported_err = |span: Span, msg: String| Err(Error::unsupported(span, msg));
    let child_pins = &child.module.pins;
    if let (false, Some(p)) = (child.module.blackbox, child_pins.first()) {
        return unsupported_err(
            i.span,
            format!(
                "`{}` has an `inout` port `{}`: only blackboxes and the top module may \
                 have `inout` ports",
                i.module, p.name
            ),
        );
    }
    let (pin_conns, conns): (Vec<_>, Vec<_>) = std::mem::take(&mut i.conns)
        .into_iter()
        .partition(|c| child_pins.iter().any(|p| p.name == c.port));
    i.conns = conns;
    for c in &pin_conns {
        if !seen.insert(c.port.clone()) {
            return err(c.span, format!("port `{}` connected twice", c.port));
        }
        let Some(e) = &c.actual else { continue };
        let formal = child_pins.iter().find(|p| p.name == c.port).expect("a pin");
        match &e.kind {
            ExprKind::Var(x) if pins.contains_key(x) => {
                if pins[x] != formal.ty.width {
                    return err(
                        e.span,
                        format!(
                            "`inout` port `{}` of `{}` has {}, `{x}` {}",
                            c.port,
                            i.name,
                            bits(formal.ty.width),
                            pins[x]
                        ),
                    );
                }
            }
            _ => {
                return unsupported_err(
                    e.span,
                    format!(
                        "`inout` port `{}` of `{}` must be connected to an `inout` port of \
                         `{module_name}` (or left unconnected)",
                        c.port, i.name
                    ),
                );
            }
        }
    }
    i.pins = pin_conns;
    Ok(())
}

/// The ports of `m` as its header lists them: the elements of an array
/// port make one port, named by the array.
fn header_ports(m: &Module) -> Vec<&Name> {
    let mut out: Vec<&Name> = Vec::new();
    for p in &m.ports {
        let base = &p.decl.id.base;
        if p.decl.id.index.is_none() || out.last() != Some(&base) {
            out.push(base);
        }
    }
    out
}

/// Names the ports of the connections by position of `i`, an instance of
/// `child` (see [`header_ports`]).
fn positional(i: &mut Instance, child: &Inst) -> Result<()> {
    if !i.conns.iter().any(|c| c.position.is_some()) {
        return Ok(());
    }
    let m = &child.module;
    if let Some(p) = m.pins.first() {
        return Err(Error::unsupported(
            i.span,
            format!(
                "`{}` has an `inout` port `{}`: connect its ports by name",
                i.module, p.name
            ),
        ));
    }
    let ports = header_ports(m);
    for c in &mut i.conns {
        let Some(k) = c.position else { continue };
        let Some(p) = ports.get(k) else {
            return Err(Error::new(
                c.span,
                format!(
                    "`{}` has {} ports, this is connection {}",
                    i.module,
                    ports.len(),
                    k + 1
                ),
            ));
        };
        c.port = (*p).clone();
    }
    Ok(())
}

/// Replaces the connection of every array port of `child` in `i` by one
/// connection per element: the actual is the name of an array among
/// `arrays` (of the instantiating module) of the same shape, connected from
/// the left. A connection of the name of an array to any other port is
/// rejected.
fn array_ports(i: &mut Instance, child: &Inst, arrays: &BTreeMap<Name, Array>) -> Result<()> {
    let child_arrays: BTreeMap<&Name, &Array> = (child.module.arrays.iter())
        .filter(|a| {
            child
                .module
                .ports
                .iter()
                .any(|p| p.decl.id.base == a.name && p.decl.is_element())
        })
        .map(|a| (&a.name, a))
        .collect();
    let mut out = Vec::new();
    for c in std::mem::take(&mut i.conns) {
        let actual = match c.actual.as_ref().map(|e| &e.kind) {
            Some(ExprKind::Var(x)) => arrays.get(x),
            _ => None,
        };
        let Some(formal) = child_arrays.get(&c.port) else {
            if let Some(a) = actual {
                return Err(Error::new(
                    c.span,
                    format!(
                        "`{}` is an array: it can only be connected to an array port, and \
                         `{}` of `{}` is none",
                        a.name, c.port, i.module
                    ),
                ));
            }
            out.push(c);
            continue;
        };
        let shape = |a: &Array| format!("{} elements of {} bits", a.size, a.ty.width);
        match (actual, &c.actual) {
            (_, None) => {
                for k in 0..formal.size {
                    out.push(Conn {
                        port: SignalId::element(formal.name.clone(), k).name(),
                        actual: None,
                        ..c.clone()
                    });
                }
            }
            (Some(a), Some(e)) if a.size == formal.size && a.ty.width == formal.ty.width => {
                for k in 0..formal.size {
                    let x = SignalId::element(a.name.clone(), a.address(k)).name();
                    out.push(Conn {
                        port: SignalId::element(formal.name.clone(), formal.address(k)).name(),
                        actual: Some(Expr {
                            kind: ExprKind::Var(x),
                            span: e.span,
                        }),
                        ..c.clone()
                    });
                }
            }
            (Some(a), Some(e)) => {
                return Err(Error::new(
                    e.span,
                    format!(
                        "port `{}` of `{}` has {}, `{}` {}",
                        c.port,
                        i.name,
                        shape(formal),
                        a.name,
                        shape(a)
                    ),
                ));
            }
            (None, Some(e)) => {
                return Err(Error::unsupported(
                    e.span,
                    format!(
                        "port `{}` of `{}` is an array of {}: connect it to the name of an \
                         array of the same shape",
                        c.port,
                        i.name,
                        shape(formal)
                    ),
                ));
            }
        }
    }
    i.conns = out;
    Ok(())
}

/// Connects the instance `i` of `child`, in a module with the signals
/// `widths`, the arrays `arrays` and the pins `pins` (`inout` ports) named
/// `module_name`: fills in the formal of each connection, moves the
/// connections of pins to [`Instance::pins`], and connects every input left
/// unconnected to 0, with a warning in `warnings`.
fn connect(
    i: &mut Instance,
    child: &Inst,
    widths: &BTreeMap<Name, usize>,
    arrays: &BTreeMap<Name, Array>,
    pins: &BTreeMap<Name, usize>,
    module_name: &str,
    warnings: &mut Vec<Warning>,
) -> Result<()> {
    let err = |span: Span, msg: String| Err(Error::new(span, msg));
    positional(i, child)?;
    let ports = &child.module.ports;
    let clocks = child.module.clocks();
    let mut seen = BTreeSet::new();
    connect_pins(i, child, pins, module_name, &mut seen)?;
    array_ports(i, child, arrays)?;
    let formal = |p: &crate::ast::Port, shared: bool| Formal {
        dir: p.dir,
        ty: p.decl.ty,
        clock: clocks.contains(&p.decl.name),
        shared,
        blackbox: child.module.blackbox,
    };
    for c in &mut i.conns {
        let width = |x: &Name| widths.get(x).copied();
        let Some(p) = ports.iter().find(|p| p.decl.name == c.port) else {
            return err(c.span, format!("`{}` has no port `{}`", i.module, c.port));
        };
        if !seen.insert(c.port.clone()) {
            return err(c.span, format!("port `{}` connected twice", c.port));
        }
        let shared = match c.actual.as_ref().map(|e| &e.kind) {
            Some(ExprKind::Var(x)) => width(x) == Some(p.decl.ty.width),
            _ => false,
        };
        c.formal = Some(formal(p, shared));
    }
    for p in ports.iter().filter(|p| p.dir == Dir::Input) {
        let connected = i
            .conns
            .iter()
            .any(|c| c.port == p.decl.name && c.actual.is_some());
        if connected || child.module.blackbox {
            continue;
        }
        let zero = Expr {
            kind: ExprKind::Lit {
                ty: p.decl.ty,
                value: BitVec::zero(p.decl.ty.width),
            },
            span: i.span,
        };
        let clock = if clocks.contains(&p.decl.name) {
            ", so it has no edges and the registers it clocks keep their power-on values"
        } else {
            ""
        };
        warnings.push(Warning::new(
            i.span,
            format!(
                "input `{}` of `{}` is not connected: it reads 0 here{clock} (in the \
                 standard it floats, which synthesis tools resolve: Quartus and Verilator tie \
                 it to 0)",
                p.decl.name, i.name
            ),
        ));
        i.conns.retain(|c| c.port != p.decl.name);
        i.conns.push(Conn {
            port: p.decl.name.clone(),
            position: None,
            actual: Some(zero),
            span: i.span,
            formal: Some(formal(p, false)),
        });
    }
    Ok(())
}

/// Elaborates the module `name` at `prefix`; `stack` holds the modules
/// instantiating it.
fn inst(
    d: &Design,
    name: &str,
    overrides: &[Override],
    prefix: &Path,
    stack: &mut Vec<Name>,
) -> Result<Inst> {
    let mut module = d.module(name, overrides).map_err(|e| context(e, prefix))?;
    stack.push(name.to_string());
    let widths: BTreeMap<Name, usize> = (module.ports.iter().map(|p| &p.decl))
        .chain(&module.decls)
        .map(|d| (d.name.clone(), d.ty.width))
        .collect();
    let pins: BTreeMap<Name, usize> = (module.pins.iter())
        .map(|d| (d.name.clone(), d.ty.width))
        .collect();
    let module_name = module.name.clone();
    let arrays: BTreeMap<Name, Array> = (module.arrays.iter())
        .map(|a| (a.name.clone(), a.clone()))
        .collect();
    let mut warnings = Vec::new();
    let mut children = Vec::new();
    for item in &mut module.items {
        let Item::Instance(i) = item else {
            continue;
        };
        let err = |span: Span, msg: String| Err(context(Error::new(span, msg), prefix));
        if !d.has(&i.module) {
            return err(
                i.span,
                format!(
                    "no module `{}` (for a vendor cell or another module defined outside the \
                     design, declare a stub with its ports, marked `(* blackbox *)`: its \
                     outputs are then free in every time step)",
                    i.module
                ),
            );
        }
        if stack.contains(&i.module) {
            let msg = format!("recursive instantiation of `{}`", i.module);
            return Err(context(Error::unsupported(i.span, msg), prefix));
        }
        let child = inst(d, &i.module, &i.params, &prefix.child(&i.name), stack)?;
        if let Some((p, at)) = child.module.tristates.first() {
            let msg = format!(
                "`{}` drives its `inout` port `{p}` as a tristate (at {at}): only the top \
                 module may (its pins are the boundary of the design)",
                i.module
            );
            return Err(context(Error::unsupported(i.span, msg), prefix));
        }
        connect(
            i,
            &child,
            &widths,
            &arrays,
            &pins,
            &module_name,
            &mut warnings,
        )
        .map_err(|e| context(e, prefix))?;
        children.push((i.name.clone(), child));
    }
    module.warnings.extend(warnings);
    // with the ports known, the signals connected to instances too
    frontend::constants(&mut module);
    stack.pop();
    Ok(Inst { module, children })
}

/// `n` bits, as in messages: `1 bit`, `2 bits`.
fn bits(n: usize) -> String {
    if n == 1 {
        "1 bit".to_string()
    } else {
        format!("{n} bits")
    }
}

impl Inst {
    /// A module without instances.
    pub fn leaf(module: Module) -> Self {
        Self {
            module,
            children: Vec::new(),
        }
    }

    /// Every instance of the hierarchy with its path, the top module first,
    /// each module before its instances, the instances in source order.
    pub fn iter(&self) -> impl Iterator<Item = (Path, &Inst)> {
        let mut stack = vec![(Path::top(), self)];
        std::iter::from_fn(move || {
            let (path, inst) = stack.pop()?;
            for (u, child) in inst.children.iter().rev() {
                stack.push((path.child(u), child));
            }
            Some((path, inst))
        })
    }

    /// The name in the translated module of every signal path, in order:
    /// the signals of a module (ports, internal signals) before those of
    /// its instances.
    pub fn naming(&self) -> Vec<(Name, Name)> {
        let mut out = Vec::new();
        let mut map = BTreeMap::new();
        // the names given to the ports of each instance by its parent
        let mut given: BTreeMap<Path, BTreeMap<Name, Name>> = BTreeMap::new();
        // the ports of a blackbox are no signals of the design: its
        // outputs are the signals they are connected to (and a blackbox
        // has no instances)
        for (path, inst) in self.iter().filter(|(_, i)| !i.module.blackbox) {
            let ports = given.remove(&path).unwrap_or_default();
            let m = &inst.module;
            for d in m.ports.iter().map(|p| &p.decl).chain(&m.decls) {
                let signal = path.signal(&d.name);
                let name = ports
                    .get(&d.name)
                    .cloned()
                    .unwrap_or_else(|| signal.clone());
                map.insert(signal.clone(), name.clone());
                out.push((signal, name));
            }
            for i in m.instances() {
                let mut connected = BTreeMap::new();
                for c in &i.conns {
                    if let Some(y) = c.shared() {
                        connected.insert(c.port.clone(), map[&path.signal(y)].clone());
                    }
                }
                given.insert(path.child(&i.name), connected);
            }
        }
        out
    }

    /// The signals connected to outputs of blackboxes, by name (see
    /// [`Inst::naming`]), in order (a module's before its instances').
    pub fn blackbox_outputs(&self) -> Vec<Name> {
        let naming: BTreeMap<Name, Name> = self.naming().into_iter().collect();
        let mut out = Vec::new();
        for (path, i) in self.iter() {
            for u in i.module.instances() {
                for (c, _) in u.conns(Dir::Output).filter(|(_, f)| f.blackbox) {
                    if let Some(y) = c.shared() {
                        out.push(naming[&path.signal(y)].clone());
                    }
                }
            }
        }
        out
    }

    /// The warnings of every module of the hierarchy ([`Module::warnings`]),
    /// with the instance path, in order (a module's before its instances').
    ///
    /// [`Module::warnings`]: crate::ast::Module::warnings
    pub fn warnings(&self) -> Vec<Warning> {
        let mut out = Vec::new();
        for (path, i) in self.iter() {
            out.extend(i.module.warnings.iter().map(|w| context(w.clone(), &path)));
        }
        out
    }

    /// The paths of the registers, in order (a module's before its
    /// instances').
    pub fn registers(&self) -> Vec<Name> {
        let registers = |(path, i): (Path, &Inst)| {
            let qs = i.module.registers().into_iter();
            qs.map(|q| path.signal(q)).collect::<Vec<_>>()
        };
        self.iter().flat_map(registers).collect()
    }

    /// The paths of the registers with an initial value, in order (a
    /// module's before its instances').
    pub fn initialized(&self) -> Vec<Name> {
        let initialized = |(path, i): (Path, &Inst)| {
            let m = &i.module;
            let inits: BTreeSet<&Name> = m.inits.iter().map(|i| &i.target).collect();
            let qs = m.registers().into_iter().filter(|q| inits.contains(q));
            qs.map(|q| path.signal(q)).collect::<Vec<_>>()
        };
        self.iter().flat_map(initialized).collect()
    }

    /// Drops the initial values of all registers, so that they start with
    /// any value (constants and ROMs keep their values): for hardware that
    /// does not keep initial values, such as ASICs.
    pub fn ignore_initializers(&mut self) {
        let m = &mut self.module;
        let registers: BTreeSet<Name> = m.registers().into_iter().cloned().collect();
        m.inits.retain(|i| !registers.contains(&i.target));
        for (_, child) in &mut self.children {
            child.ignore_initializers();
        }
    }

    /// Makes every element read or written with an index beyond the
    /// addresses of its array, in every instance, mean what `mode` says.
    pub fn set_out_of_range(&mut self, mode: OutOfRange) {
        self.module.out_of_range = mode;
        for (_, child) in &mut self.children {
            child.set_out_of_range(mode);
        }
    }

    /// The module at the path `prefix` (`""` or ending in `.`).
    pub fn at(&self, prefix: &str) -> &Inst {
        match prefix.split_once('.') {
            None => self,
            Some((u, rest)) => {
                let child = &self
                    .children
                    .iter()
                    .find(|(n, _)| n == u)
                    .expect("a path")
                    .1;
                child.at(rest)
            }
        }
    }
}
