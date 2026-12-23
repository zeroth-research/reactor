//! Atoms of the crate `reactive`, each the Lean definitions of its blocks.

use crate::{FunctionType, Lean, definition};
use base::mono::Boundary;
use reactive::Atom;
use reactive::atom::Interface;
use std::fmt;
use std::fmt::Write;

/// The definitions `init`, `next` and `flow` of its blocks, in order, each of
/// the type of its block's boundary, and documented by the variables it reads
/// and writes:
///
/// ```lean
/// /-- The initial action, from the awaited `v2'` to the controlled `v3'`. -/
/// def init : Matrix (Fin 1) (Fin 1) ℝ → Matrix (Fin 1) (Fin 1) ℝ :=
///   fun (w7 : Matrix (Fin 1) (Fin 1) ℝ) =>
///     let w8 := NRA.Neg 0 1 1 w7
///     w8
///
/// /-- The update, from the read `v3` and the awaited `v2'` to the controlled `v3'`. -/
/// def next : … :=
///   …
///
/// /-- The flow, from the read `v3` and the awaited `dv2` to the controlled `dv3`. -/
/// def flow : … :=
///   …
/// ```
///
/// A variable is named by its id: `v3` is its latched value, `v3'` its next
/// one, and `dv3` its derivative. So the types are those of the interfaces:
///
/// ```text
///     init : wait → ctrl
///     next : read → wait → ctrl
///     flow : read → T(wait) → T(ctrl)
/// ```
///
/// where a tuple of sorts stands for the arguments of their types, as an
/// argument, and for the product of their types, as the result (`Unit` for
/// none), and `T` for the tangents, the sorts of the rates of change: of a
/// real, the real of one degree higher, as `Matrix (Fin 1) (Fin 1) (Tan ℝ)`
/// of `Matrix (Fin 1) (Fin 1) ℝ`, and of every other sort `Unit`. The
/// definitions use the operations of [`theory_file`] and the enumerations'
/// types, as [`Declare`] declares them; they are noncomputable
/// where they use the reals, so that Lean reads them in a `noncomputable
/// section`, and are written in a namespace of the atom's own, as `init` is
/// in that of every atom. A definition of a long block, of hundreds of terms
/// or of wires that it reads or writes, or of a block holding a constant of
/// hundreds of entries in a row or a column, raises Lean's `maxRecDepth` for
/// itself, which it would exceed, by `set_option maxRecDepth N in` before it.
/// It writes lines, each ended, and fails where a block does.
///
/// The parts need not be blocks: each is written as its Lean code, which
/// must be a term of the type of its boundary, as [`Sorts`] says.
///
/// It has no semantics of its own: its definitions are made of the code of
/// its parts, whose semantics give them their meaning.
///
/// [`theory_file`]: crate::theory_file
/// [`Declare`]: crate::Declare
/// [`Sorts`]: crate::Sorts
impl<I, X, F, S> Lean for Atom<I, X, F, S>
where
    I: Lean + Boundary<Gen = S>,
    X: Lean + Boundary<Gen = S>,
    F: Lean + Boundary<Gen = S>,
    S: Lean,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let latched = |id: usize| format!("v{id}");
        let next = |id: usize| format!("v{id}'");
        let rate = |id: usize| format!("dv{id}");
        let (ctrl, read, wait) = (self.ctrl(), self.read(), self.wait());

        let doc = documentation(
            "The initial action",
            &[("awaited", wait, &next)],
            ctrl,
            &next,
        );
        def(f, &doc, "init", self.init())?;
        f.write_char('\n')?;
        let from: [Role<'_, S>; 2] = [("read", read, &latched), ("awaited", wait, &next)];
        def(
            f,
            &documentation("The update", &from, ctrl, &next),
            "next",
            self.next(),
        )?;
        f.write_char('\n')?;
        let from: [Role<'_, S>; 2] = [("read", read, &latched), ("awaited", wait, &rate)];
        def(
            f,
            &documentation("The flow", &from, ctrl, &rate),
            "flow",
            self.flow(),
        )
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// The variables of an interface in the role named, and how a value of each
/// is named, by its id.
type Role<'a, S> = (&'a str, &'a Interface<S>, &'a dyn Fn(usize) -> String);

/// `{what}, from the read `v1` and the awaited `v2'` to the controlled `v3'`.`:
/// the variables of `from`, in their roles, each named as its role names
/// them, and the controlled ones, `ctrl`, named by `name`.
fn documentation<S>(
    what: &str,
    from: &[Role<'_, S>],
    ctrl: &Interface<S>,
    name: &dyn Fn(usize) -> String,
) -> String {
    let named = |role: &str, vars: &Interface<S>, name: &dyn Fn(usize) -> String| {
        let names: Vec<String> = vars.iter().map(|v| format!("`{}`", name(v.id()))).collect();
        (!names.is_empty()).then(|| format!("the {role} {}", names.join(", ")))
    };
    let from: Vec<String> = from
        .iter()
        .filter_map(|&(role, vars, name)| named(role, vars, name))
        .collect();
    let from = if from.is_empty() {
        "no variable".to_string()
    } else {
        from.join(" and ")
    };
    let to = named("controlled", ctrl, name).unwrap_or_else(|| "no variable".to_string());
    format!("{what}, from {from} to {to}.")
}

/// Writes the definition `name` of `block`, of the type of its boundary,
/// documented by `doc`, as [`definition`] does.
fn def<B, S>(f: &mut fmt::Formatter<'_>, doc: &str, name: &str, block: &B) -> fmt::Result
where
    B: Lean + Boundary<Gen = S>,
    S: Lean,
{
    let ty = FunctionType {
        dom: block.dom(),
        cod: block.cod(),
    };
    let mut body = String::new();
    write!(body, "{}", block.lean())?;
    definition(f, doc, name, &ty, &body)
}
