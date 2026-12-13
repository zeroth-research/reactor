//! Helpers shared by the `atom` and `module` integration tests: the
//! uninterpreted `Ops` theory and the example modules built over it.
#![allow(dead_code)]

use base::differentiable::{Differentiable, T};
use base::mono::Mono;
use base::poly::{Boundary, Poly};
use dataflow::diagram::Wire;
use dataflow::diagram::{Block, Term};
use reactive::var::Var;
use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fmt::{Display, Formatter};
use theory::{Differential, Sequential};

/// The sorts of the tests, named by strings: each its own tangent sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sort(pub &'static str);

impl Differentiable for Sort {
    type Tangent = Self;

    fn tangent(self) -> Self {
        self
    }
}

impl Display for Sort {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The uninterpreted instructions of the tests: a name, and the sorts it reads
/// and writes, which [`function`] takes from the wires it reads and the sorts it
/// is given.
#[derive(Clone, Debug)]
#[allow(unused)]
pub struct Ops {
    pub name: &'static str,
    pub dom: Vec<Sort>,
    pub cod: Vec<Sort>,
}

impl Sequential<Sort> for Ops {
    fn skip(range: &Sort) -> Self {
        Ops::new("SKIP", vec![*range], vec![*range])
    }
}

impl Differential<Sort> for Ops {
    fn zero(range: &Sort) -> Self {
        Ops::new("ZERO", vec![], vec![*range])
    }
}

impl Display for Ops {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

impl Ops {
    pub fn new(name: &'static str, dom: Vec<Sort>, cod: Vec<Sort>) -> Self {
        Ops { name, dom, cod }
    }
}

impl Boundary for Ops {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        self.dom.iter().copied().collect::<Mono<_>>().into()
    }

    fn cod(&self) -> Poly<Sort> {
        self.cod.iter().copied().collect::<Mono<_>>().into()
    }
}

thread_local! {
    /// The wires of the variables of the tests, by variable id: latched,
    /// next, and derivative, minted on first use. Variables carry no wires;
    /// the tests give them some to write their terms with.
    static WIRES: RefCell<HashMap<usize, [Wire<Sort>; 3]>> = RefCell::new(HashMap::new());
}

/// The latched, next, and derivative wires of the variable.
fn wires_of(var: &Var<Sort>) -> [Wire<Sort>; 3] {
    WIRES.with(|wires| {
        let mut wires = wires.borrow_mut();
        let dtype = *var.dtype();
        *wires
            .entry(var.id())
            .or_insert_with(|| [Wire::new(dtype), Wire::new(dtype), Wire::new(T(dtype))])
    })
}

/// The latched wire of the variable.
pub fn latched(var: impl Borrow<Var<Sort>>) -> Wire<Sort> {
    wires_of(var.borrow())[0]
}

/// The next wire of the variable.
#[allow(non_snake_case)]
pub fn X(var: impl Borrow<Var<Sort>>) -> Wire<Sort> {
    wires_of(var.borrow())[1]
}

/// The derivative wire of the variable.
pub fn d(var: impl Borrow<Var<Sort>>) -> Wire<Sort> {
    wires_of(var.borrow())[2]
}

/// What a term position takes: a wire, or a variable standing for its
/// latched wire.
pub trait IntoWire {
    fn into_wire(self) -> Wire<Sort>;
}

impl IntoWire for Wire<Sort> {
    fn into_wire(self) -> Wire<Sort> {
        self
    }
}

impl IntoWire for Var<Sort> {
    fn into_wire(self) -> Wire<Sort> {
        latched(self)
    }
}

impl IntoWire for &Var<Sort> {
    fn into_wire(self) -> Wire<Sort> {
        latched(self)
    }
}

fn wires<D: IntoWire>(wires: impl IntoIterator<Item = D>) -> Vec<Wire<Sort>> {
    wires.into_iter().map(IntoWire::into_wire).collect()
}

fn sorts(wires: &[Wire<Sort>]) -> Vec<Sort> {
    wires.iter().map(|w| *w.dtype()).collect()
}

/// The term of the instruction `name`, reading `read` and writing new wires,
/// one of each sort of `cod`: its domain is the sorts of `read`.
pub fn function<D: IntoWire>(
    name: &'static str,
    cod: impl IntoIterator<Item = Sort>,
    read: impl IntoIterator<Item = D>,
) -> Result<Term<Ops, Sort>, String> {
    let read = wires(read);
    let itype = Ops::new(name, sorts(&read), cod.into_iter().collect());
    Term::function(itype, read)
}

/// The term of the instruction `name`, reading nothing and writing new
/// wires, one of each sort of `cod`.
pub fn constant(
    name: &'static str,
    cod: impl IntoIterator<Item = Sort>,
) -> Result<Term<Ops, Sort>, String> {
    Term::constant(Ops::new(name, vec![], cod.into_iter().collect()))
}

/// The wire a term of a single output writes.
pub fn wire<T>(term: &Term<T, Sort>) -> Wire<Sort> {
    term.write()[0]
}

/// The block of `terms` over the ports of an init (or of an assignment),
/// `wait -> ctrl`: the next wires of `wait` to the outputs `write`.
pub fn init_block<T>(
    wait: &[Var<Sort>],
    write: impl IntoIterator<Item = Wire<Sort>>,
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    Block::new(wait.iter().map(X), write, terms.into_iter().map(Ok))
}

/// The block of `terms` over the ports of a next, `read * wait -> ctrl`:
/// the latched wires of `read` and the next wires of `wait` to the outputs
/// `write`.
pub fn next_block<T>(
    read: &[Var<Sort>],
    wait: &[Var<Sort>],
    write: impl IntoIterator<Item = Wire<Sort>>,
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    let read = read.iter().map(latched).chain(wait.iter().map(X));
    Block::new(read, write, terms.into_iter().map(Ok))
}

/// The block of `terms` over the ports of a flow, `read * T(wait) ->
/// T(ctrl)`: the latched wires of `read` and the derivative wires of `wait`
/// to the outputs `write`.
pub fn flow_block<T>(
    read: &[Var<Sort>],
    wait: &[Var<Sort>],
    write: impl IntoIterator<Item = Wire<Sort>>,
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    let read = read.iter().map(latched).chain(wait.iter().map(d));
    Block::new(read, write, terms.into_iter().map(Ok))
}

pub type Module = reactive::Module<Ops, Ops, Ops, Sort>;
pub type Atom = reactive::Atom<Ops, Ops, Ops, Sort>;

pub fn example_counter() -> Result<(Module, HashMap<Var<Sort>, String>), String> {
    let (real, bool) = (Sort("real"), Sort("bool"));
    let x = Var::new(real);
    let y = Var::new(real);
    let z = Var::new(real);
    let y0 = Var::new(real);
    let z0 = Var::new(real);

    let zero = constant("ZERO", [real])?;
    let ix = function("ID", [real], [wire(&zero)])?;
    let abs_y = function("ABS", [bool], [X(y0)])?;
    let iy = function("ID", [real], [wire(&abs_y)])?;
    let abs_z = function("ABS", [bool], [X(z0)])?;
    let iz = function("ID", [real], [wire(&abs_z)])?;
    let init_out = [wire(&ix), wire(&iy), wire(&iz)];
    let init = [zero, ix, abs_y, iy, abs_z, iz];

    let zero = constant("ZERO", [real])?;
    let leq_y = function("LEQ", [bool], [x, y])?;
    let leq_z = function("LEQ", [bool], [x, z])?;
    let or = function("OR", [bool], [wire(&leq_y), wire(&leq_z)])?;
    let one = constant("ONE", [real])?;
    let add = function("ADD", [real], [latched(x), wire(&one)])?;
    let nx = function("ITE", [real], [wire(&or), wire(&add), wire(&zero)])?;
    let ny = function("ID", [real], [y0])?;
    let nz = function("ID", [real], [z0])?;
    let next_out = [wire(&nx), wire(&ny), wire(&nz)];
    let next = [zero, leq_y, leq_z, or, one, add, nx, ny, nz];

    // init awaits the inputs y0 and z0
    let (read, wait, ctrl) = ([x, y, z, y0, z0], [y0, z0], [x, y, z]);
    let init = init_block(&wait, init_out, init)?;
    let next = next_block(&read, &wait, next_out, next)?;
    let module = Module::sequential(ctrl, read, wait, init, next)?;
    // every module variable needs a name: the display indexes them all
    let varnames = [(x, "x"), (y, "y"), (z, "z"), (y0, "y0"), (z0, "z0")]
        .into_iter()
        .map(|(var, name)| (var, name.to_string()))
        .collect();

    Ok((module, varnames))
}

pub fn example_peterson1() -> Result<Module, String> {
    let (stype, bool) = (Sort("{outCS, reqCS, inCS}"), Sort("bool"));
    let pc1 = Var::new(stype);
    let x1 = Var::new(bool);
    let pc2 = Var::new(stype);
    let x2 = Var::new(bool);

    let init_pc1 = constant("CONST(outCS)", [stype])?;
    let init_x1 = constant("CONST(true)", [bool])?;
    let init_out = [wire(&init_pc1), wire(&init_x1)];
    let init = [init_pc1, init_x1];

    let out_cs = constant("CONST(outCS)", [stype])?;
    let cond1 = function("EQ", [bool], [wire(&out_cs), latched(pc1)])?;

    let req_cs = constant("CONST(reqCS)", [stype])?;
    let tmp11 = function("EQ", [bool], [wire(&req_cs), latched(pc1)])?;
    let tmp12 = function("EQ", [bool], [wire(&out_cs), latched(pc2)])?;
    let tmp13 = function("NEQ", [bool], [x1, x2])?;
    let tmp14 = function("OR", [bool], [wire(&tmp12), wire(&tmp13)])?;
    let cond2 = function("AND", [bool], [wire(&tmp14), wire(&tmp11)])?;

    let in_cs = constant("CONST(inCS)", [stype])?;
    let cond3 = function("EQ", [bool], [wire(&in_cs), latched(pc1)])?;

    let const_true = constant("CONST(true)", [bool])?;

    let case = function(
        "CASE",
        [stype, bool],
        [
            wire(&cond1),
            wire(&req_cs),
            latched(x2),
            wire(&cond2),
            wire(&in_cs),
            latched(x1),
            wire(&cond3),
            wire(&out_cs),
            latched(x1),
            wire(&const_true),
            latched(pc1),
            latched(x1),
        ],
    )?;
    let next_out = case.write().to_vec();
    let next = [
        out_cs, cond1, req_cs, tmp11, tmp12, tmp13, tmp14, cond2, in_cs, cond3, const_true, case,
    ];

    let (read, ctrl) = ([pc2, x2, pc1, x1], [pc1, x1]);
    let init = init_block(&[], init_out, init)?;
    let next = next_block(&read, &[], next_out, next)?;
    Module::sequential(ctrl, read, [], init, next)
}

pub fn example_tiny1(
    external: Var<Sort>,
    interface: Var<Sort>,
    wait: bool,
) -> Result<Module, String> {
    let tny = Sort("Tny");
    let private = Var::new(tny);
    let cod = [*interface.dtype(), *private.dtype()];

    let cons = constant("CONST", [tny])?;
    let next = if wait {
        function("AWAIT", cod, [X(external), latched(private), wire(&cons)])?
    } else {
        function(
            "SEQ",
            cod,
            [latched(external), latched(private), wire(&cons)],
        )?
    };
    let next_out = next.write().to_vec();

    let init = constant("INIT", cod)?;
    let init_out = init.write().to_vec();

    let prvt = [private];
    let ctrl = [interface, private];

    let (read, wait) = if wait {
        (vec![private], vec![external])
    } else {
        (vec![external, private], vec![])
    };
    let init = init_block(&wait, init_out, [init])?;
    let next = next_block(&read, &wait, next_out, [cons, next])?;
    let atom = Atom::sequential(ctrl, read, wait, init, next)?;
    Module::partially_observable([atom], |v| prvt.contains(v))
}
