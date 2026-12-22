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

use base::mono::{Boundary, Mono};
use std::fmt;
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

/// The Lean type of a function from the sorts of `dom` to those of `cod`:
/// `X₁ → … → Xₖ → Y`, where the result `Y` is `Unit` for no sort, the type of
/// the sort for one, and the product `Y₁ × … × Yₗ` for several. It fails
/// where a sort does. Lean has the functions and the products, so that it has
/// no semantics of its own.
pub(crate) struct FunctionType<S> {
    pub(crate) dom: Mono<S>,
    pub(crate) cod: Mono<S>,
}

impl<S: Lean> Lean for FunctionType<S> {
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
