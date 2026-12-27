//! Helpers shared by the `atom` and `module` integration tests: the
//! uninterpreted `Ops` theory and the example modules built over it.
#![allow(dead_code)]

use base::differentiable::{Differentiable, T};
use base::mono::Mono;
use base::ops;
use base::ops::{Boundary, Init, Rest};
use dataflow::diagram::Wire;
use dataflow::diagram::{Block, Term};
use reactive::var::Var;
use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fmt::{Display, Formatter};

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
/// and writes, which [`term!`] takes from the wires of its term.
#[derive(Clone, Debug)]
#[allow(unused)]
pub struct Ops {
    pub name: &'static str,
    pub dom: Vec<Sort>,
    pub cod: Vec<Sort>,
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

impl ops::Boundary for Ops {
    type Gen = Sort;
    type Dom = Mono<Sort>;
    type Cod = Mono<Sort>;

    fn dom(&self) -> Mono<Sort> {
        self.dom.iter().copied().collect()
    }

    fn cod(&self) -> Mono<Sort> {
        self.cod.iter().copied().collect()
    }
}

impl ops::Skip for Ops {
    type Error = std::convert::Infallible;

    fn skip(range: Sort) -> Result<Self, Self::Error> {
        Ok(Ops::new("SKIP", vec![range], vec![range]))
    }
}

/// Every sort has an initial value, but `Sort("opaque")`.
impl Init for Ops {
    type Error = String;

    fn init(range: Sort) -> Result<Self, String> {
        match range {
            Sort("opaque") => Err(format!("{:?} has no initial value", range)),
            _ => Ok(Ops::new("INIT", vec![], vec![range])),
        }
    }
}

impl Rest for Ops {
    type Error = std::convert::Infallible;

    fn rest(range: Sort) -> Result<Self, Self::Error> {
        Ok(Ops::new("REST", vec![], vec![T(range)]))
    }
}

impl ops::Drop for Ops {
    type Error = std::convert::Infallible;

    fn drop(range: Sort) -> Result<Self, Self::Error> {
        Ok(Ops::new("DROP", vec![range], vec![]))
    }
}

/// An instruction that takes its boundary from the sorts of the wires it
/// reads, `dom`, and writes, `cod`.
pub trait Typed {
    fn typed(self, dom: Vec<Sort>, cod: Vec<Sort>) -> Self;
}

impl Typed for Ops {
    fn typed(self, dom: Vec<Sort>, cod: Vec<Sort>) -> Self {
        Ops { dom, cod, ..self }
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

/// `Term::function` of `itype` typed by the sorts of its wires.
pub fn function<T, D, U>(
    itype: T,
    write: impl IntoIterator<Item = D>,
    read: impl IntoIterator<Item = U>,
) -> Result<Term<T, Sort>, String>
where
    T: Typed + Boundary<Gen = Sort>,
    D: IntoWire,
    U: IntoWire,
{
    let (write, read) = (wires(write), wires(read));
    Term::function(itype.typed(sorts(&read), sorts(&write)), write, read)
}

/// `Term::constant` of `itype` typed by the sorts of its wires.
pub fn constant<T, D>(itype: T, write: impl IntoIterator<Item = D>) -> Result<Term<T, Sort>, String>
where
    T: Typed + Boundary<Gen = Sort>,
    D: IntoWire,
{
    let write = wires(write);
    Term::constant(itype.typed(vec![], sorts(&write)), write)
}

/// The wires `wires`, each repetition replaced by a fresh wire of its sort: the
/// inputs of a block are distinct, and the terms read the first.
fn distinct(wires: impl IntoIterator<Item = Wire<Sort>>) -> Vec<Wire<Sort>> {
    let mut seen = Vec::new();
    wires
        .into_iter()
        .map(|w| {
            if seen.contains(&w) {
                Wire::new(*w.dtype())
            } else {
                seen.push(w);
                w
            }
        })
        .collect()
}

/// The block of `terms` over the ports of an init (or of an assignment),
/// `wait -> ctrl`: the next wires of `wait` to those of `ctrl`.
pub fn init_block<T>(
    wait: &[Var<Sort>],
    ctrl: &[Var<Sort>],
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    let read = distinct(wait.iter().map(X));
    Block::new(read, ctrl.iter().map(X), terms.into_iter().map(Ok))
}

/// The block of `terms` over the ports of an update, `read * wait -> ctrl`:
/// the latched wires of `read` and the next wires of `wait` to the next
/// wires of `ctrl`.
pub fn next_block<T>(
    read: &[Var<Sort>],
    wait: &[Var<Sort>],
    ctrl: &[Var<Sort>],
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    let read = distinct(read.iter().map(latched).chain(wait.iter().map(X)));
    Block::new(read, ctrl.iter().map(X), terms.into_iter().map(Ok))
}

/// The block of `terms` over the ports of a flow, `read * T(wait) ->
/// T(ctrl)`: the latched wires of `read` and the derivative wires of `wait`
/// to the derivative wires of `ctrl`.
pub fn flow_block<T>(
    read: &[Var<Sort>],
    wait: &[Var<Sort>],
    ctrl: &[Var<Sort>],
    terms: impl IntoIterator<Item = Term<T, Sort>>,
) -> Result<Block<T, Sort>, String> {
    let read = distinct(read.iter().map(latched).chain(wait.iter().map(d)));
    Block::new(read, ctrl.iter().map(d), terms.into_iter().map(Ok))
}

/// The blocks of the tests, of `Ops` over `Sort`.
pub type B = Block<Ops, Sort>;
pub type Module = reactive::Module<B, B, B, Sort>;
pub type Atom = reactive::Atom<B, B, B, Sort>;

/// An instruction of the given name, of the sorts of the wires of the term
/// that [`term!`] builds of it.
pub fn mk_op(name: &'static str) -> Ops {
    Ops::new(name, vec![], vec![])
}

/// The term of an instruction writing `$write`, and reading `$read` when
/// given, typed by the sorts of these wires.
#[macro_export]
macro_rules! term {
    ($itype:expr, $write:expr $(,)?) => {
        $crate::common::constant($itype, $write)
    };

    ($itype:expr, $write:expr, $read:expr $(,)?) => {
        $crate::common::function($itype, $write, $read)
    };
}

#[allow(clippy::vec_init_then_push)]
pub fn example_counter() -> Result<(Module, HashMap<Var<Sort>, String>), String> {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));
    let y0 = Var::new(Sort("real"));
    let z0 = Var::new(Sort("real"));

    let mut init: Vec<Term<Ops, Sort>> = Vec::new();

    let tmp1 = Wire::new(Sort("real"));
    init.push(term!(mk_op("ZERO"), [tmp1])?);

    let tmp2 = Wire::new(Sort("bool"));
    let tmp3 = Wire::new(Sort("bool"));
    init.push(term!(mk_op("ID"), [X(x)], [tmp1])?);
    init.push(term!(mk_op("ABS"), [tmp2], [X(y0)])?);
    init.push(term!(mk_op("ID"), [X(y)], [tmp2])?);
    init.push(term!(mk_op("ABS"), [tmp3], [X(z0)])?);
    init.push(term!(mk_op("ID"), [X(z)], [tmp3])?);

    let mut next: Vec<Term<Ops, Sort>> = Vec::new();

    let tmp4 = Wire::new(Sort("bool"));
    let tmp5 = Wire::new(Sort("bool"));
    let tmp6 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("ZERO"), [tmp1])?);
    next.push(term!(mk_op("LEQ"), [tmp4], [x, y])?);
    next.push(term!(mk_op("LEQ"), [tmp5], [x, z])?);
    next.push(term!(mk_op("OR"), [tmp6], [tmp4, tmp5])?);

    let tmp7 = Wire::new(Sort("real"));
    let tmp8 = Wire::new(Sort("real"));
    next.push(term!(mk_op("ONE"), [tmp7])?);
    next.push(term!(mk_op("ADD"), [tmp8], [latched(x), tmp7])?);

    next.push(term!(mk_op("ITE"), [X(x)], [tmp6, tmp8, tmp1])?);
    next.push(term!(mk_op("ID"), [X(y)], [y0])?);
    next.push(term!(mk_op("ID"), [X(z)], [z0])?);

    // init awaits the inputs y0 and z0
    let (read, wait, ctrl) = ([x, y, z, y0, z0], [y0, z0], [x, y, z]);
    let init = init_block(&wait, &ctrl, init)?;
    let next = next_block(&read, &wait, &ctrl, next)?;
    let module = Module::sequential(ctrl, read, wait, init, next)?;
    // every module variable needs a name: the display indexes them all
    let varnames = [(x, "x"), (y, "y"), (z, "z"), (y0, "y0"), (z0, "z0")]
        .into_iter()
        .map(|(var, name)| (var, name.to_string()))
        .collect();

    Ok((module, varnames))
}

#[allow(clippy::vec_init_then_push)]
pub fn example_peterson1() -> Result<Module, String> {
    let stype = Sort("{outCS, reqCS, inCS}");
    let pc1 = Var::new(stype);
    let x1 = Var::new(Sort("bool"));
    let pc2 = Var::new(stype);
    let x2 = Var::new(Sort("bool"));

    let mut init: Vec<Term<Ops, Sort>> = Vec::new();
    init.push(term!(mk_op("CONST(outCS)"), [X(pc1)]).unwrap());
    init.push(term!(mk_op("CONST(true)"), [X(x1)]).unwrap());

    let mut next: Vec<Term<Ops, Sort>> = Vec::new();
    let out_cs = Wire::new(stype);
    let cond1 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("CONST(outCS)"), [out_cs]).unwrap());
    next.push(term!(mk_op("EQ"), [cond1], [out_cs, latched(pc1)]).unwrap());

    let req_cs = Wire::new(stype);
    let cond2 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("CONST(reqCS)"), [req_cs]).unwrap());
    let tmp11 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("EQ"), [tmp11], [req_cs, latched(pc1)]).unwrap());

    let tmp12 = Wire::new(Sort("bool"));
    let tmp13 = Wire::new(Sort("bool"));
    let tmp14 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("EQ"), [tmp12], [out_cs, latched(pc2)]).unwrap());
    next.push(term!(mk_op("NEQ"), [tmp13], [x1, x2]).unwrap());
    next.push(term!(mk_op("OR"), [tmp14], [tmp12, tmp13]).unwrap());
    next.push(term!(mk_op("AND"), [cond2], [tmp14, tmp11]).unwrap());

    let in_cs = Wire::new(stype);
    let cond3 = Wire::new(Sort("bool"));
    next.push(term!(mk_op("CONST(inCS)"), [in_cs]).unwrap());
    next.push(term!(mk_op("EQ"), [cond3], [in_cs, latched(pc1)]).unwrap());

    let const_true = Wire::new(Sort("bool"));
    next.push(term!(mk_op("CONST(true)"), [const_true]).unwrap());

    next.push(
        term!(
            mk_op("CASE"),
            [X(pc1), X(x1)],
            [
                cond1,
                req_cs,
                latched(x2),
                cond2,
                in_cs,
                latched(x1),
                cond3,
                out_cs,
                latched(x1),
                const_true,
                latched(pc1),
                latched(x1),
            ]
        )
        .unwrap(),
    );

    let (read, ctrl) = ([pc2, x2, pc1, x1], [pc1, x1]);
    let init = init_block(&[], &ctrl, init)?;
    let next = next_block(&read, &[], &ctrl, next)?;
    Module::sequential(ctrl, read, [], init, next)
}

pub fn example_tiny1(
    external: Var<Sort>,
    interface: Var<Sort>,
    wait: bool,
) -> Result<Module, String> {
    let private = Var::new(Sort("Tny"));
    let temp = Wire::new(Sort("Tny"));

    let cons = term!(mk_op("CONST"), [temp]).unwrap();

    let next = if wait {
        term!(
            mk_op("AWAIT"),
            [X(interface), X(private)],
            [X(external), latched(private), temp],
        )
        .unwrap()
    } else {
        term!(
            mk_op("SEQ"),
            [X(interface), X(private)],
            [latched(external), latched(private), temp],
        )
        .unwrap()
    };

    let init = term!(mk_op("INIT"), [X(interface), X(private)]).unwrap();

    let obs = [interface, external];
    let ctrl = [interface, private];

    let (read, wait) = if wait {
        (vec![private], vec![external])
    } else {
        (vec![external, private], vec![])
    };
    let init = init_block(&wait, &ctrl, [init])?;
    let next = next_block(&read, &wait, &ctrl, [cons, next])?;
    let atom = Atom::sequential(ctrl, read, wait, init, next)?;
    Module::new([atom], obs)
}
