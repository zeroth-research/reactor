//! Tests of the atoms of `reactive`, written as the Lean definitions of their
//! blocks.

mod common;

use common::{check, column, flip, follow, negations, real, sequential, sign};
use lean::{Lean, theory_file};
use reactive::Var;
use std::fmt::Write;
use theory::Any;
use theory::bool::Bool;

/// The Lean code of `x`.
fn lean(x: &impl Lean) -> String {
    x.lean().to_string()
}

/// The Lean code of `x`, as the body of a definition: each line but the first
/// indented by two spaces.
fn body(x: &impl Lean) -> String {
    lean(x).replace('\n', "\n  ")
}

#[test]
fn an_atom_is_the_definitions_of_its_blocks() {
    let x = Var::new(Any::from(real()));
    let atom = flip(&x);
    let (m, dm, x) = (
        "Matrix (Fin 1) (Fin 1) ℝ",
        "Tangent (Matrix (Fin 1) (Fin 1) ℝ)",
        x.id(),
    );
    let (init, next, flow) = (body(atom.init()), body(atom.next()), body(atom.flow()));
    let expected = format!(
        "/-- The initial action, from no variable to the controlled `v{x}'`. -/
def init : {m} :=
  {init}

/-- The update, from the read `v{x}` to the controlled `v{x}'`. -/
def next : {m} → {m} :=
  {next}

/-- The flow, from the read `v{x}` to the controlled `dv{x}`. -/
def flow : {m} → {dm} :=
  {flow}
"
    );
    assert_eq!(lean(&atom), expected);
}

#[test]
fn the_documentation_names_each_role_of_the_variables() {
    let (y, x) = (Var::new(Any::from(real())), Var::new(Any::from(real())));
    let code = lean(&follow(&y, &x));
    let (y, x) = (y.id(), x.id());
    for doc in [
        format!("/-- The initial action, from the awaited `v{x}'` to the controlled `v{y}'`. -/"),
        format!(
            "/-- The update, from the read `v{y}` and the awaited `v{x}'` to the controlled `v{y}'`. -/"
        ),
        format!(
            "/-- The flow, from the read `v{y}` and the awaited `dv{x}` to the controlled `dv{y}`. -/"
        ),
    ] {
        assert!(code.contains(&doc), "{doc}\nnot in\n{code}");
    }
}

/// Each atom's definitions have, in Lean, the types of their boundaries,
/// against the file of the operations, each atom in a namespace of its own,
/// and Lean says nothing of them.
#[test]
fn an_atom_has_the_lean_types_of_its_blocks() {
    let (x, y) = (Var::new(Any::from(real())), Var::new(Any::from(real())));
    let positive = Var::new(Any::from(Bool::new([1, 1]).unwrap()));
    let atoms = [flip(&x), sign(&positive, &x), follow(&y, &x)];
    let mut source = theory_file();
    writeln!(source, "\nnoncomputable section\n").unwrap();
    for (i, atom) in atoms.iter().enumerate() {
        writeln!(
            source,
            "namespace atom{i}\n\n{}\nend atom{i}\n",
            atom.lean()
        )
        .unwrap();
    }
    writeln!(source, "end").unwrap();
    check::lean(&source);
}

/// The definition of a block of 600 terms, more `let`s than Lean elaborates
/// by default, raises `maxRecDepth` for itself; that of a short block does
/// not, and Lean says nothing of either.
#[test]
fn the_definition_of_a_long_block_raises_the_depth_of_recursion() {
    let x = Var::new(Any::from(real()));
    let code = lean(&sequential(&x, negations(600)));
    let (init, update) = code.split_once("\n\n").unwrap();
    assert!(!init.contains("set_option"), "{init}");
    assert!(update.starts_with("set_option maxRecDepth "), "{update}");
    assert!(update.contains(" in\n/-- The update,"), "{update}");
    assert_eq!(code.matches("set_option").count(), 1);
    let mut source = theory_file();
    writeln!(source, "\nnoncomputable section\n\n{code}\nend").unwrap();
    check::lean(&source);
}

/// The definition of a block holding a constant of a column of 600 entries,
/// more rows than Lean elaborates by default, raises `maxRecDepth` for
/// itself, and Lean says nothing of it.
#[test]
fn the_definition_of_a_large_constant_raises_the_depth_of_recursion() {
    let x = Var::new(Any::from(real()));
    let code = lean(&sequential(&x, column(600)));
    let (init, update) = code.split_once("\n\n").unwrap();
    assert!(!init.contains("set_option"), "{init}");
    assert!(update.starts_with("set_option maxRecDepth "), "{update}");
    assert_eq!(code.matches("set_option").count(), 1);
    let mut source = theory_file();
    writeln!(source, "\nnoncomputable section\n\n{code}\nend").unwrap();
    check::lean(&source);
}
