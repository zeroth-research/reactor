//! Tests for module-level structure: partial observability and parallel
//! composition.

mod common;

use base::mono;
use base::mono::{Mono, Rest, Skip};
use common::{
    Atom, Module, Ops, Sort, Typed, X, d, example_counter, example_peterson1, example_tiny1,
    flow_block, init_block, latched, mk_op, next_block,
};
use dataflow::diagram::Term;
use dataflow::diagram::Wire;
use reactive::var::Var;
use std::convert::Infallible;
use std::fmt;

#[test]
fn can_instantiate_partially_observable_module() {
    let (m, _) = example_counter().unwrap();
    let vars = m.obs().clone();
    let mut obs: Vec<Var<Sort>> = Vec::new();
    let mut prvt: Vec<Var<Sort>> = Vec::new();
    for var in vars {
        if var.id() == 0 {
            prvt.push(var);
        } else {
            obs.push(var);
        }
    }

    let m = Module::partially_observable(m.atoms().iter().cloned(), |v| prvt.contains(v));
    //print!("{}", m);
    assert!(m.is_ok());
}

#[test]
fn cannot_instantiate_external_unobservable_wire() {
    let (m, _) = example_counter().unwrap();
    let vars = m.obs().clone();
    // the fourth observable is an external variable: making it private must
    // fail, privates have to be controlled
    let target = vars.iter().nth(3).unwrap().id();
    let mut obs: Vec<Var<Sort>> = Vec::new();
    let mut prvt: Vec<Var<Sort>> = Vec::new();
    for var in vars {
        if var.id() == target {
            prvt.push(var);
        } else {
            obs.push(var);
        }
    }

    let m = Module::partially_observable(m.atoms().iter().cloned(), |v| prvt.contains(v));
    print!("{:?}", m);

    assert!(m.is_err());
}

#[test]
fn can_compose_example_peterson1_with_empty_module() {
    let m1 = example_peterson1().unwrap();
    let m2 = Module::empty();

    let _m3 = Module::compose([m1, m2]).unwrap();
}

#[test]
fn can_instantiate_example_tiny1_0123() {
    let x = Var::new(Sort("Tny"));
    let y = Var::new(Sort("Tny"));
    let m = example_tiny1(x, y, true).unwrap();
    assert!(m.is_open());
}

#[test]
fn can_instantiate_example_tiny1_2301() {
    let x = Var::new(Sort("Tny"));
    let y = Var::new(Sort("Tny"));
    let m = example_tiny1(y, x, true).unwrap();
    assert!(m.is_open());
}

#[test]
fn can_compose_example_tiny1() {
    let x = Var::new(Sort("x"));
    let y = Var::new(Sort("y"));
    let m1 = example_tiny1(x, y, false).unwrap();
    let m2 = example_tiny1(y, x, false).unwrap();

    let m3 = Module::compose([m1, m2]);
    assert!(m3.is_ok());
}

#[test]
fn cannot_compose_example_tiny1_with_cyclic_await() {
    let x = Var::new(Sort("Tny"));
    let y = Var::new(Sort("Tny"));
    let m1 = example_tiny1(x, y, true).unwrap();
    let m2 = example_tiny1(y, x, true).unwrap();

    let m3 = Module::compose([m1, m2]);
    assert!(m3.is_err());
}

#[test]
fn can_compose_example_tiny1_without_cyclic_await_and_overlapping_prvt() {
    let x = Var::new(Sort("Tny"));
    let y = Var::new(Sort("Tny"));
    let m1 = example_tiny1(x, y, true).unwrap();
    let m2 = example_tiny1(y, x, false).unwrap();

    let m3 = Module::compose([m1, m2]);
    assert!(m3.is_ok());
}

#[test]
fn can_compose_three_tiny1_without_cyclic_await_and_overlapping_prvt() {
    let x = Var::new(Sort("Tny"));
    let y = Var::new(Sort("Tny"));
    let z = Var::new(Sort("Tny"));
    let m1 = example_tiny1(x, y, true).unwrap();
    let m2 = example_tiny1(y, x, false).unwrap();
    let m3 = example_tiny1(y, z, false).unwrap();

    let m4 = Module::compose([m1, m2, m3]);
    assert!(m4.is_ok());
}

#[test]
fn compose_seq() {
    // define two modules:
    //  M1: read external "y" and write it to "x"
    //  M2: read external "x" and write it to "z"
    //
    //  M1 and M2 are compatible (disjoint interface variables and acyclic waiting dependencies),
    //  and we test that they are composable
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));

    let assign: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(x)], [X(y)]).unwrap()].to_vec();
    let m1 = Module::combinatorial([x], [y], init_block(&[y], &[x], assign).unwrap()).unwrap();

    let assign: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(z)], [X(x)]).unwrap()].to_vec();
    let m2 = Module::combinatorial([z], [x], init_block(&[x], &[z], assign).unwrap()).unwrap();

    Module::compose([m1, m2]).unwrap();
}

/// Composes two coupled modules while hiding their shared variable.
///
/// ```text
///     M1: x' = X(y)   (controls x, reads external y)
///     M2: z' = X(x)   (controls z, reads x)
/// ```
///
/// Hiding `x` at composition keeps the coupling between the components but
/// makes `x` private in the composite: only `z` remains on the interface,
/// with `y` still external. The pure composition `comp` is the special case
/// hiding nothing, and hiding an *external* variable is rejected — privates
/// must be controlled.
#[test]
fn compose_hiding() {
    let x = &Var::new(Sort("real"));
    let y = &Var::new(Sort("real"));
    let z = &Var::new(Sort("real"));

    let assign: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(x)], [X(y)]).unwrap()].to_vec();
    let m1 = Module::combinatorial([*x], [*y], init_block(&[*y], &[*x], assign).unwrap()).unwrap();

    let assign: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(z)], [X(x)]).unwrap()].to_vec();
    let m2 = Module::combinatorial([*z], [*x], init_block(&[*x], &[*z], assign).unwrap()).unwrap();

    // hiding the shared variable privatises it in the composite
    let m = Module::compose_hiding([m1.clone(), m2.clone()], |v| v == x).unwrap();
    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.prvt()), vec![x.id()]);
    assert_eq!(ids(m.intf()), vec![z.id()]);
    assert_eq!(ids(m.extl()), vec![y.id()]);
    // the hidden variable leaves the observables but stays controlled
    assert_eq!(ids(m.obs()), vec![y.id(), z.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), z.id()]);

    // the pure composition is the special case that hides nothing
    let m = Module::compose([m1.clone(), m2.clone()]).unwrap();
    assert_eq!(m.prvt().len(), 0);
    assert_eq!(ids(m.intf()), vec![x.id(), z.id()]);
    assert_eq!(ids(m.extl()), vec![y.id()]);

    // an external variable cannot be hidden
    assert!(Module::compose_hiding([m1, m2], |v| v == y).is_err());
}

/// Chains an atomic constructor with the unary hiding operator: the
/// constructors are fully observable, and `hiding` is the intentional step
/// that makes variables private.
///
/// ```text
///     M: x' = p, p' = e   (controls x and p, reads external e)
/// ```
#[test]
fn constructor_then_hiding() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).unwrap();

    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.intf()), vec![x.id(), p.id()]);
    assert_eq!(m.prvt().len(), 0);

    // hiding privatises the controlled variable and keeps the rest
    let m = m.clone().hide(|v| v == p).unwrap();
    assert_eq!(ids(m.prvt()), vec![p.id()]);
    assert_eq!(ids(m.intf()), vec![x.id()]);
    assert_eq!(ids(m.extl()), vec![e.id()]);

    // hiding nothing is the identity on the interface
    let m = m.hide(|_| false).unwrap();
    assert_eq!(ids(m.prvt()), vec![p.id()]);
    assert_eq!(ids(m.intf()), vec![x.id()]);

    // an external variable cannot be hidden
    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).and_then(|m| m.hide(|v| v == e));
    assert!(m.is_err());
}

#[test]
fn compose_seq_2() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));
    let y0 = Var::new(Sort("real"));
    let z0 = Var::new(Sort("real"));
    let inv = Var::new(Sort("real"));

    // class Module(smt.Module):
    //     def init(self, extl) -> None:
    //         y0, z0 = extl
    //         return Int(0), X(y0), X(z0)  # = x, y, z
    //
    //     def update(self, ctrl, extl) -> None:
    //         x, y, z = ctrl
    //
    //         cond = Or(x < y, x < z)
    //         xn = Ite(cond, x + Int(1), Int(0))
    //
    //         return xn, y, z
    //
    let init: Vec<Term<Ops, Sort>> = [
        term!(mk_op("Const(0)"), [X(x)]).unwrap(),
        term!(mk_op("Id"), [X(y)], [X(y0)]).unwrap(),
        term!(mk_op("Id"), [X(z)], [X(z0)]).unwrap(),
    ]
    .to_vec();

    let tmps = [
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
    ];
    let next: Vec<Term<Ops, Sort>> = [
        term!(mk_op("Lt"), [tmps[0]], [x, y]).unwrap(),
        term!(mk_op("Lt"), [tmps[1]], [x, z]).unwrap(),
        term!(mk_op("Or"), [tmps[2]], [tmps[0], tmps[1]]).unwrap(),
        term!(mk_op("Const(0)"), [tmps[3]]).unwrap(),
        term!(mk_op("Const(1)"), [tmps[4]]).unwrap(),
        term!(mk_op("Add"), [tmps[5]], [latched(x), tmps[4]]).unwrap(),
        term!(mk_op("Ite"), [X(x)], [tmps[2], tmps[5], tmps[3]]).unwrap(),
        term!(mk_op("Id"), [X(y)], [y]).unwrap(),
        term!(mk_op("Id"), [X(z)], [z]).unwrap(),
    ]
    .to_vec();
    // init awaits the inputs y0 and z0
    let (read, wait, ctrl) = ([x, y, z], [y0, z0], [x, y, z]);
    let init = init_block(&wait, &ctrl, init).unwrap();
    let next = next_block(&read, &wait, &ctrl, next).unwrap();
    let m1 = Module::sequential(ctrl, read, wait, init, next).unwrap();

    //
    // class Inv(smt.Module):
    //     def init(self, extl) -> None:
    //         x, y, z = extl
    //         return Or(X(x) <= X(y), X(x) <= X(z))
    //
    //     def update(self, inv, extl) -> None:
    //         x, y, z = extl
    //         return Or(X(x) <= X(y), X(x) <= X(z))
    let tmps = [
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
        Wire::new(Sort("real")),
    ];
    let assign: Vec<Term<Ops, Sort>> = [
        term!(mk_op("Le"), [tmps[0]], [X(x), X(y)]).unwrap(),
        term!(mk_op("Le"), [tmps[1]], [X(x), X(z)]).unwrap(),
        term!(mk_op("Or"), [tmps[2]], [tmps[0], tmps[1]]).unwrap(),
        term!(mk_op("Id"), [X(inv)], [tmps[2]]).unwrap(),
    ]
    .to_vec();

    let (wait, ctrl) = ([x, y, z], [inv]);
    let block = init_block(&wait, &ctrl, assign.clone()).unwrap();
    let m2 = Module::combinatorial(ctrl, wait, block).unwrap();

    Module::compose([m1.clone(), m2]).unwrap();

    // the same assignments as a sequential atom awaiting x, y, z
    let init = init_block(&wait, &ctrl, assign.clone()).unwrap();
    let next = next_block(&[], &wait, &ctrl, assign).unwrap();
    let m2 = Module::sequential(ctrl, [], wait, init, next).unwrap();
    let _m = Module::compose([m1, m2]).unwrap();
    println!("{:?}", _m);
}

#[test]
fn more_controlled_than_external() {
    let y = &Var::new(Sort("B"));
    let z = &Var::new(Sort("C"));

    let init = term!(mk_op("A"), [X(y), X(z)]).unwrap();
    let next = term!(mk_op("A"), [X(y), X(z)], [*y, *z]).unwrap();

    let (read, ctrl) = ([*y, *z], [*y, *z]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let a = Atom::sequential(ctrl, read, [], init, next);
    assert!(a.is_ok());
    let m = Module::partially_observable([a.unwrap()], |v| v == y || v == z);
    assert!(m.is_ok());
}

#[allow(unused)]
#[derive(Clone)]
struct SeqOps(Ops);
#[allow(unused)]
#[derive(Clone)]
struct DifOps(Ops);

impl mono::Boundary for SeqOps {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        mono::Boundary::dom(&self.0)
    }

    fn cod(&self) -> Mono<Sort> {
        mono::Boundary::cod(&self.0)
    }
}

impl mono::Boundary for DifOps {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        mono::Boundary::dom(&self.0)
    }

    fn cod(&self) -> Mono<Sort> {
        mono::Boundary::cod(&self.0)
    }
}

impl mono::Skip for SeqOps {
    type Error = Infallible;

    fn skip(range: Sort) -> Result<Self, Infallible> {
        <Ops as mono::Skip>::skip(range).map(Self)
    }
}

impl mono::Drop for SeqOps {
    type Error = Infallible;

    fn drop(range: Sort) -> Result<Self, Infallible> {
        <Ops as mono::Drop>::drop(range).map(Self)
    }
}

impl Rest for DifOps {
    type Error = Infallible;

    fn rest(range: Sort) -> Result<Self, Infallible> {
        Ops::rest(range).map(Self)
    }
}

impl mono::Drop for DifOps {
    type Error = Infallible;

    fn drop(range: Sort) -> Result<Self, Infallible> {
        <Ops as mono::Drop>::drop(range).map(Self)
    }
}

impl Typed for SeqOps {
    fn typed(self, dom: Vec<Sort>, cod: Vec<Sort>) -> Self {
        Self(self.0.typed(dom, cod))
    }
}

impl fmt::Display for DifOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl fmt::Display for SeqOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The visibility sets of a constructed module, compared against the exact
/// expected variables:
///
/// ```text
///     M: x' = p, p' = e   (controls x and p, reads external e)
/// ```
///
/// The read-only `e` must land in `extl` and not in `intf`; the controlled
/// `x` and `p` in `intf`; and the derived sets must be exactly
/// `obs = extl U intf` and `ctrl = intf U prvt` (interfaces are ordered by
/// variable creation). Exact comparison guards the construction against
/// regressions — a leaked, dropped, or misclassified variable fails here.
#[test]
fn constructor_interfaces_are_exact() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).unwrap();

    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.extl()), vec![e.id()]);
    assert_eq!(ids(m.intf()), vec![x.id(), p.id()]);
    assert_eq!(ids(m.prvt()), Vec::<usize>::new());
    assert_eq!(ids(m.obs()), vec![x.id(), p.id(), e.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);
}

/// Hiding must move the hidden variable exactly: `p` leaves `intf` and `obs`
/// and enters `prvt`, while staying in `ctrl`; every other set is untouched.
#[test]
fn hiding_interfaces_are_exact() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next)
        .unwrap()
        .hide(|v| v == p)
        .unwrap();

    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.extl()), vec![e.id()]);
    assert_eq!(ids(m.intf()), vec![x.id()]);
    assert_eq!(ids(m.prvt()), vec![p.id()]);
    assert_eq!(ids(m.obs()), vec![x.id(), e.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);
}

/// A variable presented twice, or both external and controlled, must not
/// duplicate any interface entry: the module equals the one built from the
/// plain declaration.
#[test]
fn duplicate_scope_variable_is_collapsed() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).unwrap();

    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.extl()), vec![e.id()]);
    assert_eq!(ids(m.intf()), vec![x.id(), p.id()]);
    assert_eq!(ids(m.prvt()), Vec::<usize>::new());
    assert_eq!(ids(m.obs()), vec![x.id(), p.id(), e.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);
}

/// A declared external variable is external even if no term reads it: the
/// interfaces are declared, not inferred from the terms.
#[test]
fn unused_external_variable_is_declared() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));
    let unused = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *unused, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).unwrap();

    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.extl()), vec![e.id(), unused.id()]);
    assert_eq!(ids(m.intf()), vec![x.id(), p.id()]);
    assert_eq!(ids(m.prvt()), Vec::<usize>::new());
    assert_eq!(ids(m.obs()), vec![x.id(), p.id(), e.id(), unused.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);
}

#[test]
#[allow(non_snake_case)]
fn heterogeneous_composition() {
    let x = Var::new(Sort("A"));
    let y = Var::new(Sort("B"));
    let z = Var::new(Sort("C"));

    let init = Term::constant(SeqOps(Ops::new("HAVOC", vec![], vec![Sort("A")])), [X(x)]).unwrap();
    let jump = Term::function(SeqOps::skip(Sort("A")).unwrap(), [X(x)], [latched(x)]).unwrap();
    let init = init_block(&[], &[x], [init]).unwrap();
    let jump = next_block(&[x], &[], &[x], [jump]).unwrap();
    let P = reactive::Module::sequential([x], [x], [], init, jump).unwrap();

    let init = Term::constant(SeqOps(Ops::new("HAVOC", vec![], vec![Sort("B")])), [X(y)]).unwrap();
    let rate = Term::constant(DifOps::rest(Sort("B")).unwrap(), [d(y)]).unwrap();
    let init = init_block(&[], &[y], [init]).unwrap();
    let flow = flow_block(&[y], &[], &[y], [rate]).unwrap();
    let Q = reactive::Module::differential([y], [y], [], init, flow).unwrap();

    let comb = term!(SeqOps(mk_op("+")), [X(z)], [X(x), X(y)]).unwrap();
    let comb = init_block(&[x, y], &[z], [comb]).unwrap();
    let R = reactive::Module::combinatorial([z], [x, y], comb).unwrap();

    let S = reactive::Module::compose([P, Q, R]);
    assert!(S.is_ok());
}

/// `observe` sets the observables of a module: it hides a controlled
/// variable left out, unhides a private variable put back, and widens the
/// externals with an unused variable, and collapses an observable given
/// twice; an external variable cannot be left out.
#[test]
fn observe_hides_unhides_and_widens() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));
    let w = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let m = Module::sequential(ctrl, read, [], init, next).unwrap();
    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();

    // leaving out a controlled variable hides it
    let m = m.observe([*x, *e]).unwrap();
    assert_eq!(ids(m.prvt()), vec![p.id()]);
    assert_eq!(ids(m.intf()), vec![x.id()]);
    assert_eq!(ids(m.extl()), vec![e.id()]);
    assert_eq!(ids(m.obs()), vec![x.id(), e.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);

    // putting a private variable back unhides it
    let m = m.observe([*x, *p, *e]).unwrap();
    assert_eq!(m.prvt().len(), 0);
    assert_eq!(ids(m.intf()), vec![x.id(), p.id()]);

    // adding an unused variable widens the externals
    let m = m.observe([*x, *p, *e, *w]).unwrap();
    assert_eq!(ids(m.extl()), vec![e.id(), w.id()]);

    // an observable given twice is collapsed
    let m = m.observe([*x, *p, *e, *w, *x]).unwrap();
    assert_eq!(ids(m.obs()), vec![x.id(), p.id(), e.id(), w.id()]);

    // an external variable cannot be left out
    assert!(m.observe([*x, *p, *w]).is_err());
}

/// `Module::new` infers the rest from the observables: the observed
/// controlled `x` is interface, the observed `e` and the unused `w` are
/// external, and the unobserved controlled `p` is private.
#[test]
fn new_infers_interfaces_from_observables() {
    let x = &Var::new(Sort("real"));
    let p = &Var::new(Sort("real"));
    let e = &Var::new(Sort("real"));
    let w = &Var::new(Sort("real"));

    let init = term!(mk_op("INIT"), [X(x), X(p)]).unwrap();
    let next = term!(mk_op("STEP"), [X(x), X(p)], [*p, *e]).unwrap();
    let (read, ctrl) = ([*e, *x, *p], [*x, *p]);
    let init = init_block(&[], &ctrl, [init]).unwrap();
    let next = next_block(&read, &[], &ctrl, [next]).unwrap();
    let atom = Atom::sequential(ctrl, read, [], init, next).unwrap();

    let m = Module::new([atom.clone()], [*e, *x, *w]).unwrap();
    let ids = |i: &reactive::module::Interface<_>| i.iter().map(|v| v.id()).collect::<Vec<_>>();
    assert_eq!(ids(m.extl()), vec![e.id(), w.id()]);
    assert_eq!(ids(m.intf()), vec![x.id()]);
    assert_eq!(ids(m.prvt()), vec![p.id()]);
    assert_eq!(ids(m.obs()), vec![x.id(), e.id(), w.id()]);
    assert_eq!(ids(m.ctrl()), vec![x.id(), p.id()]);

    // an external variable cannot be left out
    assert!(Module::new([atom], [*x]).is_err());
}
