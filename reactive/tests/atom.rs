//! Tests for atomic modules: modules made of a single atom, built through
//! the `sequential`, `differential`, and related constructors.

mod common;

use base::mono::Mono;
use common::{
    Atom, Module, Ops, Sort, X, d, example_counter, example_peterson1, flow_block, init_block,
    latched, mk_op, next_block,
};
use dataflow::diagram::Wire;
use dataflow::diagram::{Block, Term};
use reactive::var::Var;

#[test]
fn can_instantiate_and_print_sequential_module() {
    let (module, names) = example_counter().unwrap();
    // the naming function makes totality explicit: unnamed variables fall
    // back to their id instead of panicking
    print!("{}", module.with_varnames(|v| names[v].as_str()));

    let atom = &module.atoms()[0];
    print!("{}", atom.with_varnames(|v| names[v].as_str()));
}

#[test]
fn can_instantiate_example_peterson1() {
    let m = example_peterson1().unwrap();

    assert!(m.is_open());
    assert_eq!(m.extl().len(), 2);
    assert_eq!(m.intf().len(), 2);
}

#[test]
fn module_write_all_ctrl() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let x0 = Var::new(Sort("real"));

    let next: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(x)], [x]).unwrap()].to_vec();

    // x and y are controlled and read latched; init awaits x0
    let module = |init: Vec<Term<Ops, Sort>>, next: Vec<Term<Ops, Sort>>| {
        let (read, wait, ctrl) = ([x, y], [x0], [x, y]);
        let init = init_block(&wait, &ctrl, init)?;
        let next = next_block(&read, &wait, &ctrl, next)?;
        Module::sequential(ctrl, read, wait, init, next)
    };

    let m = module(vec![], next.clone());
    assert!(m.is_err());

    let init: Vec<Term<Ops, Sort>> = [term!(mk_op("ID"), [X(x0)], [X(x)]).unwrap()].to_vec();
    let m = module(init, next.clone());
    assert!(m.is_err());

    let init: Vec<Term<Ops, Sort>> = [
        term!(mk_op("ID"), [X(x)], [X(x0)]).unwrap(),
        term!(mk_op("ID"), [X(y)], [X(x0)]).unwrap(),
    ]
    .to_vec();

    let m = module(init.clone(), next);
    assert!(m.is_err());

    let next: Vec<Term<Ops, Sort>> = [
        term!(mk_op("ID"), [X(x)], [x]).unwrap(),
        term!(mk_op("ID"), [X(y)], [y]).unwrap(),
    ]
    .to_vec();

    let m = module(init, next);
    assert!(m.is_ok());
}

#[test]
fn atom_with_invalid_read() {
    let x = Var::new(Sort("A"));
    let y = Var::new(Sort("B"));
    let z = Var::new(Sort("C"));
    let p = Wire::new(Sort("P"));

    let init = term!(mk_op("i"), [X(y), X(z)], [p, X(x)]).unwrap();
    let next = term!(mk_op("u"), [X(y), X(z)], [p, X(x), latched(y), latched(z)]).unwrap();

    // the wire `p` is no input of either block
    let (read, wait, ctrl) = ([y, z], [x], [y, z]);
    let a = init_block(&wait, &ctrl, [init]).and_then(|init| {
        let next = next_block(&read, &wait, &ctrl, [next])?;
        Atom::sequential(ctrl, read, wait, init, next)
    });
    println!("{:?}", a);
    assert!(a.is_err());
    // the failure carries over: an invalid atom cannot be promoted to a module
    let m = a.and_then(|a| Module::partially_observable([a], |v| v == &y || v == &z));
    assert!(m.is_err());
}

/// Builds an open differential module encoding the drifting clocks
///
/// ```text
///     dx = 2 dt
///     dy = 1 dt
/// ```
///
/// where `t` is an *input*: the module does not control it, so it is
/// external and the module is open. The clocks `x` and `y` drift at
/// rates 2 and 1 relative to `t`, expressed by flow terms that *await* the
/// input's derivative `d(t)`: `d(x) = d(t) + d(t)` and `d(y) = Id(d(t))`.
/// Since the rates are relative to the input clock rather than constant in
/// absolute time, these are drifting clocks and not a linear ODE.
#[test]
fn differential_drifting_clocks() {
    use std::collections::HashSet;

    // The input clock, and the two clocks drifting relative to it.
    let t = Var::new(Sort("real"));
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));

    // flow: the derivatives, both driven by the input's derivative `d(t)`.
    let flow = [
        // dx = 2 dt, as dt + dt
        term!(mk_op("ADD"), [d(x)], [d(t), d(t)]).unwrap(),
        // dy = 1 dt
        term!(mk_op("ID"), [d(y)], [d(t)]).unwrap(),
    ];

    // init: the initial derivatives are left unconstrained (Havoc). Every
    // controlled wire must be written by the init block too.
    let init = [
        term!(mk_op("HAVOC"), [X(x)]).unwrap(),
        term!(mk_op("HAVOC"), [X(y)]).unwrap(),
    ];

    // The atom controls x and y and awaits t: the flow reads `d(t)`.
    let (read, wait, ctrl) = ([x, y], [t], [x, y]);
    let init = init_block(&wait, &ctrl, init).unwrap();
    let flow = flow_block(&read, &wait, &ctrl, flow).unwrap();
    let module = Module::differential(ctrl, read, wait, init, flow)
        .expect("differential module should be well-formed");

    // An open module: the input clock is external.
    assert!(module.is_open());
    let extl: HashSet<usize> = module.extl().iter().map(|v| v.id()).collect();
    assert_eq!(extl, HashSet::from([t.id()]));

    // The clocks are controlled by the module, hence interface variables.
    let intf: HashSet<usize> = module.intf().iter().map(|v| v.id()).collect();
    assert_eq!(intf, HashSet::from([x.id(), y.id()]));

    // The differential constructor produces exactly one atom.
    assert_eq!(module.atoms().len(), 1);
    let atom = &module.atoms()[0];

    // The atom controls the clocks and awaits the input.
    let ctrl: HashSet<usize> = atom.ctrl().iter().map(|v| v.id()).collect();
    assert_eq!(ctrl, HashSet::from([x.id(), y.id()]));

    let wait: HashSet<usize> = atom.wait().iter().map(|v| v.id()).collect();
    assert_eq!(wait, HashSet::from([t.id()]));

    // Block sizes: 2 derivative terms, 2 init terms, and the update
    // synthesised by the constructor: a skip per controlled variable, and a
    // drop of the awaited input.
    assert_eq!(atom.flow().len(), 2);
    assert_eq!(atom.init().len(), 2);
    assert_eq!(atom.next().len(), 3);

    // All three variables are observable.
    assert_eq!(module.obs().len(), 3);
}

/// The synthesised SKIP update of differential atoms reads the
/// controlled variables, so they must be read: an unread one is rejected.
#[test]
fn skip_requires_ctrl_read() {
    let x = Var::new(Sort("real"));

    let init = || init_block(&[], &[x], [term!(mk_op("CONST(0)"), [X(x)]).unwrap()]).unwrap();
    let flow = |read: &[Var<Sort>]| {
        flow_block(read, &[], &[x], [term!(mk_op("ONE"), [d(x)]).unwrap()]).unwrap()
    };

    assert!(Atom::differential([x], [], [], init(), flow(&[])).is_err());
    assert!(Atom::differential([x], [x], [], init(), flow(&[x])).is_ok());
}

/// The synthesised update of differential atoms keeps the read ports in their
/// order, so the controlled variables must be read in the order of `ctrl`;
/// every other read port, a repetition included, is dropped.
#[test]
fn skip_requires_ctrl_read_in_order() {
    let real = Sort("real");
    let (x, y, z) = (Var::new(real), Var::new(real), Var::new(real));

    let init = || {
        let terms = [
            term!(mk_op("CONST(0)"), [X(x)]).unwrap(),
            term!(mk_op("CONST(0)"), [X(y)]).unwrap(),
        ];
        init_block(&[], &[x, y], terms).unwrap()
    };
    let flow = |read: &[Var<Sort>]| {
        let terms = [
            term!(mk_op("ONE"), [d(x)]).unwrap(),
            term!(mk_op("ONE"), [d(y)]).unwrap(),
        ];
        flow_block(read, &[], &[x, y], terms).unwrap()
    };

    let ok = |read: &[Var<Sort>]| Atom::differential([x, y], read.to_vec(), [], init(), flow(read));
    assert!(ok(&[x, y]).is_ok());
    assert!(ok(&[z, x, z, y]).is_ok());
    assert_eq!(ok(&[x, x, y]).unwrap().next().len(), 3);
    assert!(ok(&[y, x]).is_err());
}

/// The update of a sequential module must drive next wires; writing a
/// latched wire is rejected.
#[test]
fn sequential_module_rejects_latched_write() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));

    let init = init_block(&[], &[x], [term!(mk_op("CONST(0)"), [X(x)]).unwrap()]).unwrap();
    // writes the latched wire `x` instead of the next wire `X(x)`
    let next = [term!(mk_op("ID"), [x], [y]).unwrap()];
    let m = next_block(&[y, x], &[], &[x], next)
        .and_then(|next| Module::sequential([x], [y, x], [], init, next));
    assert!(m.is_err());
}

/// A constant module: only the init is given, the variable is held by a
/// synthesised SKIP update and a synthesised flow at rest.
#[test]
fn constant_module_ok() {
    let x = Var::new(Sort("real"));

    let init = [term!(mk_op("CONST(0)"), [X(x)]).unwrap()];
    let init = init_block(&[], &[x], init).unwrap();
    let m = Module::constant([x], [], init).unwrap();

    assert!(m.is_closed());
    assert_eq!(m.atoms().len(), 1);
    let atom = &m.atoms()[0];

    // The explicit init, next to one synthesised SKIP update and a
    // synthesised flow that drops the read variable and rests the
    // controlled one, the same single variable.
    assert_eq!(atom.init().len(), 1);
    assert_eq!(atom.next().len(), 1);
    assert_eq!(atom.flow().len(), 2);
}

/// The init of a constant module must drive next wires; writing a latched
/// wire is rejected.
#[test]
fn constant_module_rejects_latched_write() {
    let x = Var::new(Sort("real"));

    // writes the latched wire `x` instead of the next wire `X(x)`
    let init = [term!(mk_op("CONST(0)"), [x]).unwrap()];
    let m = init_block(&[], &[x], init).and_then(|init| Module::constant([x], [], init));
    assert!(m.is_err());
}

/// A hybrid module encoding a simple timed automaton: a switch with one
/// clock.
///
/// ```text
///     loc ∈ {off, on},  clock x
///
///     init:  loc = off, x = 0
///     flow:  dx = 1, dloc = 0
///     jump:  when x >= 1, toggle loc and reset x; otherwise hold
/// ```
///
/// All three blocks are explicit: the discrete jump drives the next wires,
/// the continuous flow drives the derivatives — the clock at rate 1, the
/// location with zero drift, since it only changes at jumps.
#[test]
fn simple_timed_automaton() {
    let x = Var::new(Sort("real"));
    let loc = Var::new(Sort("{off, on}"));

    // init: loc = off, x = 0
    let init = [
        term!(mk_op("CONST(off)"), [X(loc)]).unwrap(),
        term!(mk_op("CONST(0)"), [X(x)]).unwrap(),
    ];

    // jump: guard x >= 1; toggle the location and reset the clock when it
    // fires, hold both otherwise
    let guard = Wire::new(Sort("bool"));
    let next = [
        term!(mk_op("GEQ(1)"), [guard], [x]).unwrap(),
        term!(mk_op("TOGGLE_IF"), [X(loc)], [guard, latched(loc)]).unwrap(),
        term!(mk_op("RESET_IF"), [X(x)], [guard, latched(x)]).unwrap(),
    ];

    // flow: dx = 1, dloc = 0
    let flow = [
        term!(mk_op("ONE"), [d(x)]).unwrap(),
        term!(mk_op("ZERO"), [d(loc)]).unwrap(),
    ];

    let (read, ctrl) = ([x, loc], [x, loc]);
    let init = init_block(&[], &ctrl, init).unwrap();
    let next = next_block(&read, &[], &ctrl, next).unwrap();
    let flow = flow_block(&read, &[], &ctrl, flow).unwrap();
    let m = Module::hybrid(ctrl, read, [], init, next, flow).unwrap();

    // A closed module controlling both the clock and the location.
    assert!(m.is_closed());
    assert_eq!(m.intf().len(), 2);
    assert_eq!(m.atoms().len(), 1);
    let atom = &m.atoms()[0];
    assert_eq!(atom.ctrl().len(), 2);

    // Nothing is synthesised: exactly the three explicit blocks, with the
    // guard as a temporary wire of the update.
    assert_eq!(atom.init().len(), 2);
    assert_eq!(atom.next().len(), 3);
    assert_eq!(atom.flow().len(), 2);
}

/// A hybrid module synthesises nothing: forgetting the zero drift of the
/// discrete location leaves its derivative unwritten, and the timed
/// automaton is rejected.
#[test]
fn hybrid_rejects_missing_flow() {
    let x = Var::new(Sort("real"));
    let loc = Var::new(Sort("{off, on}"));

    let init = [
        term!(mk_op("CONST(off)"), [X(loc)]).unwrap(),
        term!(mk_op("CONST(0)"), [X(x)]).unwrap(),
    ];

    let guard = Wire::new(Sort("bool"));
    let next = [
        term!(mk_op("GEQ(1)"), [guard], [x]).unwrap(),
        term!(mk_op("TOGGLE_IF"), [X(loc)], [guard, latched(loc)]).unwrap(),
        term!(mk_op("RESET_IF"), [X(x)], [guard, latched(x)]).unwrap(),
    ];

    // flow: dx = 1, but no dloc = 0
    let flow = [term!(mk_op("ONE"), [d(x)]).unwrap()];

    let (read, ctrl) = ([x, loc], [x, loc]);
    let init = init_block(&[], &ctrl, init).unwrap();
    let next = next_block(&read, &[], &ctrl, next).unwrap();
    let m = flow_block(&read, &[], &ctrl, flow)
        .and_then(|flow| Module::hybrid(ctrl, read, [], init, next, flow));
    assert!(m.is_err());
}

#[test]
fn coupled_atoms_can_construct_module() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));

    let u1 = term!(mk_op("u1"), [X(y)], [x]).unwrap();
    let u1 = next_block(&[x], &[], &[y], [u1]).unwrap();
    let i1 = init_block(&[], &[y], [term!(mk_op("CONST(0)"), [X(y)]).unwrap()]).unwrap();
    let a1 = Atom::sequential([y], [x], [], i1, u1).unwrap();

    let u2 = term!(mk_op("u2"), [X(z)], [y]).unwrap();
    let u2 = next_block(&[y], &[], &[z], [u2]).unwrap();
    let i2 = init_block(&[], &[z], [term!(mk_op("CONST(0)"), [X(z)]).unwrap()]).unwrap();
    let a2 = Atom::sequential([z], [y], [], i2, u2).unwrap();

    let m = Module::observable([a1, a2]);
    assert!(m.is_ok());
}

/// An atom interface keeps the declaration order, not the creation order of
/// its variables, and still answers membership.
#[test]
fn interface_keeps_declaration_order() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));

    let i = reactive::atom::Interface::from_iter([z, x, y]);

    assert_eq!(i.iter().copied().collect::<Vec<_>>(), vec![z, x, y]);
    assert_eq!(i.get(0), Some(&z));
    assert_eq!(i.get(1), Some(&x));
    assert_eq!(i.get(3), None);
    assert!(i.contains(&z));
    assert_eq!(i.into_iter().collect::<Vec<_>>(), vec![z, x, y]);
}

/// An atom interface keeps repeated variables, each at its declared
/// position.
#[test]
fn interface_keeps_duplicates() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));

    let i: reactive::atom::Interface<_> = [y, x, y, x].into_iter().collect();
    assert_eq!(i.len(), 4);
    assert_eq!(i.iter().copied().collect::<Vec<_>>(), vec![y, x, y, x]);
    assert_eq!(i.get(2), Some(&y));
    assert!(i.contains(&x));
}

/// Membership and disjointness do not depend on the declaration order.
#[test]
fn interface_membership_and_disjointness() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));
    let z = Var::new(Sort("real"));

    let xy = reactive::atom::Interface::from_iter([y, x]);
    let zy = reactive::atom::Interface::from_iter([z, y]);
    let z_ = reactive::atom::Interface::from_iter([z]);
    let empty = reactive::atom::Interface::<Sort>::empty();

    assert!(!xy.contains(&z) & zy.contains(&y));
    assert!(!xy.is_disjoint(&zy) & !zy.is_disjoint(&xy));
    assert!(xy.is_disjoint(&z_) & z_.is_disjoint(&xy));
    assert!(empty.is_empty() & empty.is_disjoint(&xy) & xy.is_disjoint(&empty));
    assert!(!empty.contains(&x));
}

/// Builds a block of the test theory with the declared inputs and outputs.
fn block(
    read: Vec<Wire<Sort>>,
    write: Vec<Wire<Sort>>,
    terms: Vec<Term<Ops, Sort>>,
) -> Block<Ops, Sort> {
    Block::new(read, write, terms.into_iter().map(Ok)).unwrap()
}

/// `new` takes the interfaces as declared, in declaration order: `r`
/// steps by the read input `b` and the awaited input `t`. The blocks'
/// ports line up with the declaration: init `t → r`, update `b * t → r`,
/// flow `b * T(t) → T(r)`.
#[test]
fn new_keeps_declared_interfaces() {
    let b = Var::new(Sort("bool"));
    let t = Var::new(Sort("int"));
    let r = Var::new(Sort("real"));

    let init = block(
        vec![X(t)],
        vec![X(r)],
        vec![term!(mk_op("INIT"), [X(r)], [X(t)]).unwrap()],
    );
    let next = block(
        vec![latched(b), X(t)],
        vec![X(r)],
        vec![term!(mk_op("STEP"), [X(r)], [latched(b), X(t)]).unwrap()],
    );
    let flow = block(
        vec![latched(b), d(t)],
        vec![d(r)],
        vec![term!(mk_op("FLOW"), [d(r)], [latched(b), d(t)]).unwrap()],
    );

    let atom = Atom::hybrid([r], [b], [t], init, next, flow).unwrap();

    assert_eq!(atom.read().iter().copied().collect::<Vec<_>>(), vec![b]);
    assert_eq!(atom.wait().iter().copied().collect::<Vec<_>>(), vec![t]);
    assert_eq!(atom.ctrl().iter().copied().collect::<Vec<_>>(), vec![r]);
}

/// The declaration order must match the declared order of the blocks'
/// ports, whatever the creation order of the variables.
#[test]
fn new_checks_declaration_order() {
    let b = Var::new(Sort("bool"));
    let r = Var::new(Sort("real"));

    let init = || {
        block(
            vec![],
            vec![X(r)],
            vec![term!(mk_op("INIT"), [X(r)]).unwrap()],
        )
    };
    let step = || term!(mk_op("STEP"), [X(r)], [b, r]).unwrap();
    let rate = || term!(mk_op("FLOW"), [d(r)], [b, r]).unwrap();

    // the blocks take `r` then `b`, against the creation order
    let next = || block(vec![latched(r), latched(b)], vec![X(r)], vec![step()]);
    let flow = || block(vec![latched(r), latched(b)], vec![d(r)], vec![rate()]);

    assert!(Atom::hybrid([r], [r, b], [], init(), next(), flow()).is_ok());
    assert!(Atom::hybrid([r], [b, r], [], init(), next(), flow()).is_err());
}

/// Each block's domain is exactly the declared inputs: an awaited variable
/// is an input of every block, a read variable of update and flow.
#[test]
fn new_rejects_domain_mismatch() {
    let b = Var::new(Sort("bool"));
    let t = Var::new(Sort("int"));
    let r = Var::new(Sort("real"));

    let init_term = || term!(mk_op("INIT"), [X(r)], [X(t)]).unwrap();
    let step = || term!(mk_op("STEP"), [X(r)], [latched(b), X(t)]).unwrap();
    let rate = || term!(mk_op("FLOW"), [d(r)], [latched(b), d(t)]).unwrap();

    let init = || block(vec![X(t)], vec![X(r)], vec![init_term()]);
    let next = || block(vec![latched(b), X(t)], vec![X(r)], vec![step()]);
    let flow = || block(vec![latched(b), d(t)], vec![d(r)], vec![rate()]);

    // init does not take the awaited `t`
    let konst = term!(mk_op("INIT"), [X(r)]).unwrap();
    let bad = block(vec![], vec![X(r)], vec![konst]);
    assert!(Atom::hybrid([r], [b], [t], bad, next(), flow()).is_err());

    // update does not take the read `b`
    let bad = block(
        vec![X(t)],
        vec![X(r)],
        vec![term!(mk_op("STEP"), [X(r)], [X(t)]).unwrap()],
    );
    assert!(Atom::hybrid([r], [b], [t], init(), bad, flow()).is_err());

    // flow takes an undeclared input
    let bad = block(vec![latched(b), d(t), latched(r)], vec![d(r)], vec![rate()]);
    assert!(Atom::hybrid([r], [b], [t], init(), next(), bad).is_err());

    // all declared: accepted
    assert!(Atom::hybrid([r], [b], [t], init(), next(), flow()).is_ok());

    // an input need not be read: init takes `t` without reading it
    let konst = term!(mk_op("INIT"), [X(r)]).unwrap();
    let unread = block(vec![X(t)], vec![X(r)], vec![konst]);
    assert!(Atom::hybrid([r], [b], [t], unread, next(), flow()).is_ok());
}

/// Each block's codomain is exactly the controlled variables: an
/// unwritten one, or an extra output, is rejected; local temporaries that
/// are not outputs are fine.
#[test]
fn new_rejects_codomain_mismatch() {
    let x = Var::new(Sort("real"));
    let tmp = Wire::new(Sort("real"));

    let konst = |w: Wire<Sort>| term!(mk_op("CONST(0)"), [w]).unwrap();
    let init = || block(vec![], vec![X(x)], vec![konst(X(x))]);
    let next = || block(vec![], vec![X(x)], vec![konst(X(x))]);
    let flow = || {
        block(
            vec![],
            vec![d(x)],
            vec![term!(mk_op("ZERO"), [d(x)]).unwrap()],
        )
    };

    // a controlled variable not written
    let none = || block(vec![], vec![], vec![]);
    assert!(Atom::hybrid([x], [], [], none(), next(), flow()).is_err());
    assert!(Atom::hybrid([x], [], [], init(), none(), flow()).is_err());
    assert!(Atom::hybrid([x], [], [], init(), next(), none()).is_err());

    // through a local temporary: accepted
    let via_tmp = || vec![konst(tmp), term!(mk_op("ID"), [X(x)], [tmp]).unwrap()];
    let local = block(vec![], vec![X(x)], via_tmp());
    assert!(Atom::hybrid([x], [], [], init(), local, flow()).is_ok());

    // the temporary declared an output: an extra output
    let extra = block(vec![], vec![tmp, X(x)], via_tmp());
    assert!(Atom::hybrid([x], [], [], init(), extra, flow()).is_err());
}

/// A variable is not both awaited and controlled; it may be both read and
/// controlled, the usual case.
#[test]
fn new_rejects_awaited_and_controlled() {
    let x = Var::new(Sort("real"));

    let init = || {
        block(
            vec![],
            vec![X(x)],
            vec![term!(mk_op("CONST(0)"), [X(x)]).unwrap()],
        )
    };
    let next = || {
        block(
            vec![latched(x)],
            vec![X(x)],
            vec![term!(mk_op("STEP"), [X(x)], [x]).unwrap()],
        )
    };
    let flow = || {
        block(
            vec![latched(x)],
            vec![d(x)],
            vec![term!(mk_op("FLOW"), [d(x)], [x]).unwrap()],
        )
    };

    // rejected on the interfaces, before the blocks are looked at
    assert!(Atom::hybrid([x], [], [x], init(), next(), flow()).is_err());
    assert!(Atom::hybrid([x], [x], [], init(), next(), flow()).is_ok());
}

/// A controlled variable is declared once: it has a single writer.
#[test]
fn new_rejects_duplicate_ctrl() {
    let x = Var::new(Sort("real"));

    let init = || {
        block(
            vec![],
            vec![X(x)],
            vec![term!(mk_op("CONST(0)"), [X(x)]).unwrap()],
        )
    };
    let next = || {
        block(
            vec![],
            vec![X(x)],
            vec![term!(mk_op("CONST(0)"), [X(x)]).unwrap()],
        )
    };
    let flow = || {
        block(
            vec![],
            vec![d(x)],
            vec![term!(mk_op("ZERO"), [d(x)]).unwrap()],
        )
    };

    assert!(Atom::hybrid([x, x], [], [], init(), next(), flow()).is_err());
}

/// The tuple type of an interface is the sorts of its variables, in
/// declaration order.
#[test]
fn interface_dtype() {
    let b = Var::new(Sort("bool"));
    let r = Var::new(Sort("real"));

    let i: reactive::atom::Interface<_> = [r, b, r].into_iter().collect();
    let expected: Mono<_> = Mono::from_iter([Sort("real"), Sort("bool"), Sort("real")]);
    assert_eq!(i.dtype(), expected);
    assert_eq!(
        reactive::atom::Interface::<Sort>::empty().dtype(),
        Mono::from_iter([])
    );
}

/// The `*_implicit` constructors of `Atom` and `Module` synthesise the
/// init: the dropping of each awaited variable and the initial value of each
/// controlled one, beside the blocks of the constructors of the same name.
mod implicit {
    use super::common::{Atom, Module, Sort, X, d, flow_block, latched, mk_op, next_block};
    use crate::term;
    use base::mono::{Boundary, Mono};
    use reactive::var::Var;

    #[test]
    fn sequential_initialises_the_controlled_variables() {
        let real = Sort("real");
        let (x, y) = (Var::new(real), Var::new(real));

        // x' = y: x is controlled, y is external
        let t = term!(mk_op("ID"), [X(x)], [latched(y)]).unwrap();
        let next = next_block(&[y, x], &[], &[x], [t]).unwrap();
        let m = Module::sequential_implicit([x], [y, x], [], next).unwrap();

        assert!(m.is_open());
        let atom = &m.atoms()[0];
        assert_eq!(atom.init().len(), 1);
        assert_eq!(atom.init().dom(), Mono::from_iter([]));
        assert_eq!(atom.init().cod(), Mono::from_iter([real]));
        assert_eq!(atom.next().len(), 1);
    }

    #[test]
    fn hybrid_drops_the_awaited_variables() {
        let real = Sort("real");
        let (x, t) = (Var::new(real), Var::new(real));

        // x' = t', and x drifts with t
        let u = term!(mk_op("ID"), [X(x)], [X(t)]).unwrap();
        let next = next_block(&[], &[t], &[x], [u]).unwrap();
        let r = term!(mk_op("ONE"), [d(x)]).unwrap();
        let flow = flow_block(&[], &[t], &[x], [r]).unwrap();
        let a = Atom::hybrid_implicit([x], [], [t], next, flow).unwrap();

        // init : t -> x, dropping t and initialising x
        assert_eq!(a.init().len(), 2);
        assert_eq!(a.init().dom(), Mono::from_iter([real]));
        assert_eq!(a.init().cod(), Mono::from_iter([real]));
    }

    #[test]
    fn differential_initialises_and_skips_the_controlled_variables() {
        let real = Sort("real");
        let x = Var::new(real);

        let r = term!(mk_op("ONE"), [d(x)]).unwrap();
        let flow = flow_block(&[x], &[], &[x], [r]).unwrap();
        let a = Atom::differential_implicit([x], [x], [], flow).unwrap();

        assert_eq!(a.init().len(), 1);
        assert_eq!(a.next().len(), 1);
        assert_eq!(a.flow().len(), 1);
    }

    #[test]
    fn constant_takes_no_block() {
        let real = Sort("real");
        let (x, y) = (Var::new(real), Var::new(real));

        let m = Module::constant_implicit([x, y]).unwrap();
        assert!(m.is_closed());
        let a = &m.atoms()[0];
        // init each, skip each, and drop and rest each
        assert_eq!(a.init().len(), 2);
        assert_eq!(a.next().len(), 2);
        assert_eq!(a.flow().len(), 4);
    }

    #[test]
    fn rejects_a_sort_with_no_initial_value() {
        let x = Var::new(Sort("opaque"));
        let a = Atom::constant_implicit([x]);
        assert!(a.err().unwrap().contains("has no initial value"));
    }
}
