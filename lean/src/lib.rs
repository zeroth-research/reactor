//! Translation of reactive modules into Lean 4.
//!
//! [`Lean`] writes a value as Lean 4 code, as [`fmt::Display`] writes it for
//! people: `x.lean()` displays the Lean code of `x`, so that it can be
//! formatted, `format!("{}", x.lean())`, or written, `write!(out, "{}",
//! x.lean())`. It states the semantics of the type of the value too, the Lean
//! declarations that its code refers to, which [`semantics`] displays.
//!
//! The sorts of the crate `theory` are types of Lean, with Mathlib, and its
//! operations definitions of the Lean file that [`theory_file`] writes, in
//! the namespaces of their theories, as `NRA.Add` (see [`theories`]): the
//! file is the semantics of the sorts and of the operations. A block of the
//! crate `dataflow` is the Lean function of its terms, and an atom of the
//! crate `reactive` the definitions `init`, `next` and `flow` of its blocks.
//! A module is the definitions of its atoms, each in a namespace of its own,
//! and those of its rounds, which run its atoms in order: written after the
//! file of the operations, it is a Lean file. The parts of an atom need not
//! be blocks: atoms and modules are written whatever their parts, each
//! [`Lean`] and [`Sorts`].
//!
//! With the feature `pyo3`, on by default, the module `python` is the Python
//! layer of the crate: the Lean code of the sorts, the operations and the file
//! of the operations, as Python functions, and the Lean code of any value as a
//! Python result, which the crate `python` gives its blocks, atoms and modules
//! by.

use base::mono::Boundary;
use std::fmt;
use std::fmt::Write;
use std::marker::PhantomData;

mod dataflow;
#[cfg(feature = "pyo3")]
pub mod python;
mod reactive;
pub mod theories;

pub use theories::{Declaration, Declare, theory_file};

/// A value with a counterpart in Lean 4, which [`fmt`](Lean::fmt) writes as
/// Lean code, as [`fmt::Display`] writes a value for people, and whose type
/// gives that code its meaning in Lean, which
/// [`semantics`](Lean::semantics) writes. A value that has both writes the
/// one or the other: name the trait at the call, `Lean::fmt(x, f)`, where
/// both are in scope.
///
/// It fails, with [`fmt::Error`], when the formatter fails, or when the value
/// has no counterpart in Lean, which the implementation documents. Formatting
/// it into a `String`, as `to_string` does, then panics: write it with
/// `write!` instead, which returns the error.
pub trait Lean {
    /// Writes `self` as Lean 4 code into `f`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;

    /// Writes the semantics of the type in Lean 4 into `f`: the declarations
    /// of its own that the code of its values refers to and that Lean does
    /// not have, as the definition of a function that the code applies, each
    /// a command after a blank line, so that the semantics of several types
    /// follow one another; nothing where it has none. Code made of the code of
    /// values of other types, as that of a list of them would be, refers to
    /// their declarations too, which the semantics of their types write. The
    /// code of a value has its meaning after the semantics of the types it
    /// refers to.
    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result
    where
        Self: Sized;

    /// The Lean code of `self`, displayed: a borrowing adapter whose
    /// [`fmt::Display`] is [`Lean::fmt`].
    fn lean(&self) -> Display<'_, Self> {
        Display(self)
    }
}

/// The Lean code of a value, displayed: it borrows the value, and its
/// [`fmt::Display`] writes the value by [`Lean::fmt`]. Made by
/// [`Lean::lean`].
pub struct Display<'a, T: ?Sized>(&'a T);

impl<T: Lean + ?Sized> fmt::Display for Display<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Lean::fmt(self.0, f)
    }
}

/// The semantics of the type `T` in Lean, displayed: its [`fmt::Display`]
/// writes them by [`Lean::semantics`].
pub fn semantics<T: Lean>() -> Semantics<T> {
    Semantics(PhantomData)
}

/// The semantics of a type in Lean, displayed: its [`fmt::Display`] writes
/// them by [`Lean::semantics`]. Made by [`semantics`].
pub struct Semantics<T>(PhantomData<fn() -> T>);

impl<T: Lean> fmt::Display for Semantics<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        T::semantics(f)
    }
}

/// A reference is written as the value it refers to, of the semantics of its
/// type.
impl<T: Lean> Lean for &T {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Lean::fmt(*self, f)
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        T::semantics(f)
    }
}

/// A part of an atom (its initial action, its update or its flow), with the
/// sorts it uses: those of its boundary, and those it uses inside, as a block
/// does on its wires. A module declares, before its atoms, the types of the
/// sorts that need it, the enumerations, which no boundary may show.
///
/// A module is written in Lean when the parts of its atoms are [`Lean`] and
/// `Sorts`, as a [`Block`] is. The Lean code of a part is a term of the type
/// of its boundary, `X₁ → … → Xₖ → Y`: from the types of the sorts it reads,
/// in order (no function where it reads none), to `Unit` where it writes no
/// sort, the type of the sort for one, and the product `Y₁ × … × Yₗ` for
/// several, given as a tuple. It may take several lines, which keep their
/// meaning when those after the first are indented.
///
/// [`Block`]: ::dataflow::diagram::Block
pub trait Sorts: Boundary {
    /// The sorts that `self` uses, those of its boundary included, in any
    /// order and each any number of times.
    fn sorts(&self) -> Vec<Self::Gen>;
}

/// The Lean type of a function from the types `dom` to the types `cod`:
/// `X₁ → … → Xₖ → Y`, where the result `Y` is `Unit` for no type, the type for
/// one, and the product `Y₁ × … × Yₗ` for several. It fails where a type
/// does. Lean has the functions and the products, so that it has no semantics
/// of its own.
pub(crate) struct FunctionType<T> {
    pub(crate) dom: Vec<T>,
    pub(crate) cod: Vec<T>,
}

/// The type of a value of a variable of the sort `S`, which a definition of an
/// atom or of a module reads or writes: that of the sort, for its latched or
/// its next value, or that of the tangent of the sort, for its rate of change.
/// It has no semantics of its own: the semantics of the sorts declare
/// `Tangent`, and the types of the sorts.
pub(crate) enum VarType<'a, S> {
    /// The type of the sort.
    Sort(&'a S),
    /// The type of the tangent of the sort, `Tangent X`, of the type `X` of
    /// the sort: the file of the operations gives each type of a sort its
    /// tangent, by an instance of `HasTangent`, and Lean takes `Tangent X` for
    /// the type of the tangent sort.
    Tangent(&'a S),
}

/// Copied as the reference it holds, whatever the sort.
impl<S> Clone for VarType<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for VarType<'_, S> {}

impl<S: Lean> Lean for VarType<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VarType::Sort(s) => Lean::fmt(*s, f),
            VarType::Tangent(s) => write!(f, "Tangent {}", theories::argument(*s)?),
        }
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl<T: Lean> Lean for FunctionType<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for x in &self.dom {
            write!(f, "{} → ", x.lean())?;
        }
        match self.cod.as_slice() {
            [] => f.write_str("Unit"),
            [y, ys @ ..] => {
                Lean::fmt(y, f)?;
                for y in ys {
                    write!(f, " × {}", y.lean())?;
                }
                Ok(())
            }
        }
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// Lean's default of the option `maxRecDepth`: the depth of recursion at which
/// it gives up elaborating a command.
const MAX_REC_DEPTH: usize = 512;

/// Writes the definition `name`, of the type `ty`, documented by `doc`, whose
/// body is `body`, each line after the first indented as the first is:
///
/// ```lean
/// /-- {doc} -/
/// def {name} : {ty} :=
///   {body}
/// ```
///
/// preceded by `set_option maxRecDepth N in` where it needs more than Lean's
/// default (see [`max_rec_depth`]), so that it raises it for the definition
/// alone. It writes lines, each ended, and fails where `ty` does.
pub(crate) fn definition<T: Lean>(
    f: &mut fmt::Formatter<'_>,
    doc: &str,
    name: &str,
    ty: &FunctionType<T>,
    body: &str,
) -> fmt::Result {
    let mut ty_code = String::new();
    write!(ty_code, "{}", ty.lean())?;
    if let Some(depth) = max_rec_depth(&[&ty_code, body]) {
        writeln!(f, "set_option maxRecDepth {depth} in")?;
    }
    writeln!(f, "/-- {doc} -/")?;
    writeln!(f, "def {name} : {ty_code} :=")?;
    f.write_str("  ")?;
    write!(Indented { f, pad: "  " }, "{body}")?;
    f.write_char('\n')
}

/// The levels of recursion that Lean's elaborator takes, at the most, for an
/// item of a sequence (see [`max_rec_depth`]).
const LEVELS_PER_ITEM: usize = 3;

/// The `maxRecDepth` that a definition of the parts `code` (its type and its
/// body) needs, where Lean's default does not do: none for at most 128 items
/// of their sequences, and otherwise the default and [`LEVELS_PER_ITEM`] per
/// item.
///
/// Lean's elaborator takes a level of recursion, or a few, for each item of a
/// sequence, as it elaborates the rest of the sequence under it: each `let`
/// of a body, a line each, as a block writes a term and a round an atom; each
/// binder of a `fun`, after a `(`; each item of a tuple, or of the pattern of
/// one, after a `,`; each factor of a function type, after a `→` or a `×`;
/// and each entry of a matrix literal, as a constant holds, after a `,` in
/// its row or a `;` between its rows. With Lean 4.34, none takes more than
/// 2.5 levels: a block of about 500 terms exceeds the default, as does a
/// round of a module of a few hundred atoms, or of variables, and a constant
/// of a few hundred entries in a row, or rows. Counting the lines and those
/// characters bounds the items, and the default leaves room for the rest, of
/// a few levels, after 128 of them.
fn max_rec_depth(code: &[&str]) -> Option<usize> {
    let items: usize = (code.iter())
        .map(|code| {
            code.lines().count()
                + code
                    .chars()
                    .filter(|c| matches!(c, '(' | ',' | ';' | '→' | '×'))
                    .count()
        })
        .sum();
    (items > 128).then_some(MAX_REC_DEPTH + LEVELS_PER_ITEM * items)
}

/// A writer into `f` that indents by `pad` each line it writes but the first:
/// code written into it, of several lines, keeps its layout where it starts
/// indented, as a definition's body does.
pub(crate) struct Indented<'a, 'b> {
    pub(crate) f: &'a mut fmt::Formatter<'b>,
    pub(crate) pad: &'a str,
}

impl fmt::Write for Indented<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut lines = s.split('\n');
        if let Some(first) = lines.next() {
            self.f.write_str(first)?;
        }
        for line in lines {
            write!(self.f, "\n{}{line}", self.pad)?;
        }
        Ok(())
    }
}
