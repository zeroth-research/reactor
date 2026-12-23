//! Tests of the modules of `reactive`, written as the Lean definitions of
//! their atoms and of their rounds.

mod common;

use base::differentiable::Differentiable;
use base::mono::{Boundary, Mono};
use common::{B, Lit, check, flip, follow, real, sign, wire};
use dataflow::diagram::{Block, Term, Wire};
use lean::{Lean, Sorts, theory_file};
use reactive::{Atom, Module, Var};
use std::fmt;
use std::fmt::Write;
use theory::bool::Bool;
use theory::r#enum::Enum;
use theory::event::Event;
use theory::{Any, Bools, Enums, Op, r#enum as e, event as ev};

type M = Module<B, B, B, Any>;

/// The boolean sort of `[1, 1]` matrices.
fn boolean() -> Bool {
    Bool::new([1, 1]).unwrap()
}

/// The term of `op`, writing `write` and reading `read`.
fn term(op: impl Into<Op<Lit>>, write: &[&Wire<Any>], read: &[&Wire<Any>]) -> Term<Op<Lit>, Any> {
    let write: Vec<Wire<Any>> = write.iter().map(|&w| w.clone()).collect();
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    if read.is_empty() {
        Term::constant(op.into(), write).unwrap()
    } else {
        Term::function(op.into(), write, read).unwrap()
    }
}

/// The block of `terms`, reading `read` and writing `write`.
fn block(read: &[&Wire<Any>], write: &Wire<Any>, terms: Vec<Term<Op<Lit>, Any>>) -> B {
    let read: Vec<Wire<Any>> = read.iter().map(|&w| w.clone()).collect();
    Block::new(read, [write.clone()], terms.into_iter().map(Ok)).unwrap()
}

/// The member `name` of `e`, written into `w`.
fn member(e: &Enum, name: &str, w: &Wire<Any>) -> Term<Op<Lit>, Any> {
    term(e::Op::from(e.get(name).unwrap()), &[w], &[])
}

/// The module that reads `x`, and controls `positive`, whether `x` is, and
/// `y`, which follows `x`, hiding `y` if `hide`.
fn open(x: &Var<Any>, positive: &Var<Any>, y: &Var<Any>, hide: bool) -> M {
    let atoms = [sign(positive, x), follow(y, x)];
    Module::partially_observable(atoms, |v| hide && v == y).unwrap()
}

/// The module of a variable of the enumeration `status`, which starts at its
/// member `end` and goes to `idle` from `busy` and to `busy` otherwise; of a
/// boolean, whether two members of the enumeration `other` are equal, which no
/// variable has; and of an event, which happens when that boolean held.
fn enumerations(status: &Enum, other: &Enum) -> M {
    let (mode, same) = (
        Var::new(Any::from(status.clone())),
        Var::new(Any::from(boolean())),
    );
    let event = Event::new();
    let tick = Var::new(Any::from(event));
    let enumeration = |e: &Enum| wire(e.clone());

    let m0 = enumeration(status);
    let init = block(&[], &m0, vec![member(status, "end", &m0)]);
    let (m, busy, idle, next) = (
        enumeration(status),
        enumeration(status),
        enumeration(status),
        enumeration(status),
    );
    let is_busy = wire(boolean());
    let eq = e::Eq::with_dom([status.clone(), status.clone()]).unwrap();
    let ite = e::Ite::with_dom([
        Enums::Bool(boolean()),
        status.clone().into(),
        status.clone().into(),
    ])
    .unwrap();
    let update = block(
        &[&m],
        &next,
        vec![
            member(status, "busy", &busy),
            term(e::Op::from(eq), &[&is_busy], &[&m, &busy]),
            member(status, "idle", &idle),
            term(e::Op::from(ite), &[&next], &[&is_busy, &idle, &busy]),
        ],
    );
    let moving = Atom::sequential([mode.clone()], [mode.clone()], [], init, update).unwrap();

    let (a, b, s) = (enumeration(other), enumeration(other), wire(boolean()));
    let eq = e::Eq::with_dom([other.clone(), other.clone()]).unwrap();
    let assign = block(
        &[],
        &s,
        vec![
            member(other, "a", &a),
            member(other, "a", &b),
            term(e::Op::from(eq), &[&s], &[&a, &b]),
        ],
    );
    let comparing = Atom::combinatorial([same.clone()], [], assign).unwrap();

    let t0 = wire(event);
    let init = block(
        &[],
        &t0,
        vec![term(ev::Op::from(ev::Even::with_cod([event])), &[&t0], &[])],
    );
    let (t, held, flipped) = (wire(event), wire(boolean()), wire(event));
    let xor = ev::Xor::with_dom([event.into(), Bools::Bool(boolean())]).unwrap();
    let update = block(
        &[&t, &held],
        &flipped,
        vec![term(ev::Op::from(xor), &[&flipped], &[&t, &held])],
    );
    let ticking = Atom::sequential([tick.clone()], [tick, same], [], init, update).unwrap();

    Module::observable([moving, comparing, ticking]).unwrap()
}

/// A part of an atom that is no block: its Lean code, given whole, of the type
/// of its boundary, and the sorts it uses inside, besides those of its
/// boundary.
#[derive(Clone, Debug)]
struct Code {
    dom: Vec<Any>,
    cod: Vec<Any>,
    inside: Vec<Any>,
    code: String,
}

impl Boundary for Code {
    type Gen = Any;

    fn dom(&self) -> Mono<Any> {
        self.dom.iter().cloned().collect()
    }

    fn cod(&self) -> Mono<Any> {
        self.cod.iter().cloned().collect()
    }
}

/// Its code is Lean's, and of the file of the operations: it has no semantics
/// of its own.
impl Lean for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.code)
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl Sorts for Code {
    fn sorts(&self) -> Vec<Any> {
        (self.dom.iter())
            .chain(&self.cod)
            .chain(&self.inside)
            .cloned()
            .collect()
    }
}

/// The hybrid atom of `x`, of parts that are no blocks: it starts at 0, is
/// negated at each step unless two members of `status` are equal, which they
/// are not, and flows as `ẋ = x`, the product of `x` and the constant rate of
/// change 1, of degree 1. Only its update uses `status`, inside.
fn coded(x: &Var<Any>, status: &Enum) -> Atom<Code, Code, Code, Any> {
    let (r, m) = (Any::from(real()), "Matrix (Fin 1) (Fin 1) ℝ");
    let init = Code {
        dom: vec![],
        cod: vec![r.clone()],
        inside: vec![],
        code: "0".to_string(),
    };
    let next = Code {
        dom: vec![r.clone()],
        cod: vec![r.clone()],
        inside: vec![status.clone().into()],
        code: format!("fun (x : {m}) =>\n  if {status}.m_idle = {status}.m_busy then x else -x"),
    };
    let flow = Code {
        dom: vec![r.clone()],
        cod: vec![r.clone().tangent()],
        inside: vec![],
        code: format!("fun (x : {m}) => NRA.Mul 1 0 1 1 (NRA.Num 1 1 1 !![1]) x"),
    };
    Atom::hybrid([x.clone()], [x.clone()], [], init, next, flow).unwrap()
}

/// The Lean code of `x`.
fn lean(x: &impl Lean) -> String {
    x.lean().to_string()
}

#[test]
fn a_module_runs_its_atoms_in_each_round() {
    let (x, positive, y) = (
        Var::new(Any::from(real())),
        Var::new(Any::from(boolean())),
        Var::new(Any::from(real())),
    );
    let code = lean(&open(&x, &positive, &y, true));
    let rounds = &code[code.rfind("end atom1\n").unwrap() + "end atom1\n".len()..];
    let (r, b) = ("Matrix (Fin 1) (Fin 1) ℝ", "Matrix (Fin 1) (Fin 1) Bool");
    let (dr, db) = (format!("Tangent ({r})"), format!("Tangent ({b})"));
    let (x, p, y) = (x.id(), positive.id(), y.id());
    let expected = format!(
        "
/-- The initial action of the module, from the external `v{x}'` to the controlled `v{p}'`, `v{y}'`, of which `v{y}'` is private. -/
def init : {r} → {b} × {r} :=
  fun (v{x}' : {r}) =>
    let v{p}' := atom0.init v{x}'
    let v{y}' := atom1.init v{x}'
    (v{p}', v{y}')

/-- The update of the module, from the external `v{x}`, the controlled `v{p}`, `v{y}` and the external `v{x}'` to the controlled `v{p}'`, `v{y}'`, of which `v{y}'` is private. -/
def next : {r} → {b} → {r} → {r} → {b} × {r} :=
  fun (_ : {r}) (_ : {b}) (v{y} : {r}) (v{x}' : {r}) =>
    let v{p}' := atom0.next v{x}'
    let v{y}' := atom1.next v{y} v{x}'
    (v{p}', v{y}')

/-- The flow of the module, from the external `v{x}`, the controlled `v{p}`, `v{y}` and the external `dv{x}` to the controlled `dv{p}`, `dv{y}`, of which `dv{y}` is private. -/
def flow : {r} → {b} → {r} → {dr} → {db} × {dr} :=
  fun (_ : {r}) (_ : {b}) (v{y} : {r}) (dv{x} : {dr}) =>
    let dv{p} := atom0.flow dv{x}
    let dv{y} := atom1.flow v{y} dv{x}
    (dv{p}, dv{y})

end
"
    );
    assert_eq!(rounds, expected);
    assert!(code.starts_with("noncomputable section\n\nnamespace atom0\n\n"));
}

#[test]
fn the_empty_module_has_rounds_of_nothing() {
    let code = lean(&M::empty());
    let expected = "noncomputable section

/-- The initial action of the module, from no variable to no variable. -/
def init : Unit :=
  ()

/-- The update of the module, from no variable to no variable. -/
def next : Unit :=
  ()

/-- The flow of the module, from no variable to no variable. -/
def flow : Unit :=
  ()

end
";
    assert_eq!(code, expected);
}

#[test]
fn each_enumeration_is_declared_once() {
    let (status, other) = (
        Enum::new(["idle", "busy", "end"]).unwrap(),
        Enum::new(["a", "b"]).unwrap(),
    );
    let code = lean(&enumerations(&status, &other));
    for e in [&status, &other] {
        assert_eq!(
            code.matches(&format!("inductive {e} where")).count(),
            1,
            "{e}"
        );
    }
    let declarations = code.find("inductive").unwrap();
    assert!(declarations < code.find("namespace atom0").unwrap());
}

/// Each module's definitions have, in Lean, the types of their rounds,
/// against the file of the operations, each module in a namespace of its own,
/// and Lean says nothing of them.
#[test]
fn a_module_has_the_lean_types_of_its_rounds() {
    let (x, positive, y) = (
        Var::new(Any::from(real())),
        Var::new(Any::from(boolean())),
        Var::new(Any::from(real())),
    );
    let closed = Module::observable([flip(&x), sign(&positive, &x), follow(&y, &x)]).unwrap();
    let (status, other) = (
        Enum::new(["idle", "busy", "end"]).unwrap(),
        Enum::new(["a", "b"]).unwrap(),
    );
    let modules: [M; 5] = [
        closed,
        open(&x, &positive, &y, false),
        open(&x, &positive, &y, true),
        enumerations(&status, &other),
        M::empty(),
    ];
    let mut source = theory_file();
    for (i, module) in modules.iter().enumerate() {
        writeln!(
            source,
            "\nnamespace module{i}\n\n{}\nend module{i}",
            module.lean()
        )
        .unwrap();
    }
    check::lean(&source);
}

/// A module of atoms whose parts are no blocks declares the enumeration that
/// they use inside only, and has, in Lean, the types of its rounds, of which
/// Lean says nothing.
#[test]
fn a_module_of_parts_other_than_blocks_declares_the_sorts_they_use() {
    let x = Var::new(Any::from(real()));
    let status = Enum::new(["idle", "busy"]).unwrap();
    let code = lean(&Module::observable([coded(&x, &status)]).unwrap());
    let declaration = format!("inductive {status} where");
    assert_eq!(code.matches(&declaration).count(), 1);
    assert!(code.find(&declaration).unwrap() < code.find("namespace atom0").unwrap());
    let m = "Matrix (Fin 1) (Fin 1) ℝ";
    let next = format!("def next : {m} → {m} :=\n  fun (x : {m}) =>\n    if {status}.m_idle");
    assert!(code.contains(&next), "{next}\nnot in\n{code}");
    let mut source = theory_file();
    writeln!(source, "\n{code}").unwrap();
    check::lean(&source);
}

/// The rounds of a module of 300 atoms, more `let`s, binders and items of the
/// tuple of their results than Lean elaborates by default, each raise
/// `maxRecDepth` for themselves, and Lean says nothing of them.
#[test]
fn the_rounds_of_many_atoms_raise_the_depth_of_recursion() {
    let vars: Vec<Var<Any>> = (0..300).map(|_| Var::new(Any::from(real()))).collect();
    let module: M = Module::observable(vars.iter().map(flip)).unwrap();
    let code = lean(&module);
    let rounds = &code[code.rfind("end atom299\n").unwrap()..];
    for round in ["initial action", "update", "flow"] {
        let raised = format!(" in\n/-- The {round} of the module,");
        let at = rounds.find(&raised).expect(&raised);
        let line = &rounds[rounds[..at].rfind('\n').unwrap() + 1..at];
        assert!(line.starts_with("set_option maxRecDepth "), "{line}");
    }
    assert_eq!(code.matches("set_option").count(), 3);
    let mut source = theory_file();
    writeln!(source, "\n{code}").unwrap();
    check::lean(&source);
}
