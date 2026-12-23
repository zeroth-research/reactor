//! The sorts and the operations of the crate `theory` in Lean.
//!
//! # Sorts
//!
//! Each sort is a type of Lean, with Mathlib, but for the enumerations, the
//! events and the rates of change:
//!
//! | Sort | Lean type |
//! |---|---|
//! | `Real([m, n])` | `Matrix (Fin m) (Fin n) ℝ` |
//! | `T(Real([m, n]))`, of degree 1 | `Matrix (Fin m) (Fin n) (Tan ℝ)` |
//! | `T^d(Real([m, n]))`, of the degree `d` | `Matrix (Fin m) (Fin n) (Tan (… (Tan ℝ)))`, of `d` tangents |
//! | `Int([m, n])` | `Matrix (Fin m) (Fin n) ℤ` |
//! | `Bool([m, n])` | `Matrix (Fin m) (Fin n) Bool` |
//! | `Word(w, [m, n])` | `Matrix (Fin m) (Fin n) (BitVec w)` |
//! | an [`Enum`] | the inductive type of its members, named as the enumeration: `Enum3`, whose member `idle` is `Enum3.m_idle` |
//! | an [`Event`] | `Event`, the inductive type of its two values, `Event.even` and `Event.odd` |
//! | [`Real0`] | `Unit` |
//!
//! The rates of change of a real are its tangent, `Tan`, entry by entry, as
//! they are in the theory, `T`: a structure of a value of the type it is the
//! tangent of, so that the reals of each degree are a type of their own, and a
//! rate of change is never taken for the value that changes, nor for a rate
//! of another order. The tangent of every other sort, [`Real0`], is `Unit`.
//!
//! The tangent itself is `Tangent X`, of the type `X` of a sort: the type of
//! the tangent sort, as an instance of the class `HasTangent X Y` gives it,
//! `Y`, for each type of a sort, which Lean takes `Tangent X` for, and so does
//! `simp`. A flow is typed by it, from the values of the variables it reads
//! and the rates of change of those it awaits, `Tangent X`, to the rates of
//! change of those it controls, so that its type says which of its values are
//! rates of change, and of which variables.
//!
//! The semantics of the sorts, by [`Lean::semantics`], declare what Lean does
//! not have: that of each set of sorts, as [`Any`], the class `HasTangent`,
//! and that of each sort the tangent of its type, by an instance of the class;
//! the semantics of the reals declares the structure `Tan` too, and that of
//! the events the type `Event`, of every event. An enumeration's inductive
//! type, with its tangent, is declared by the code that uses it, which
//! [`Declare`] writes.
//!
//! # Operations
//!
//! Each operation is a definition of the Lean file that [`theory_file`] writes,
//! in the namespace of its theory, which is named after the enum of the
//! theory's operations, and named after its variant in that enum: `real::Add`,
//! the variant `Add` of [`real::NRA`](theory::real::NRA), is `NRA.Add`. The
//! definition is the semantics of the operation, which its [`Lean`] gives with
//! its code, and the semantics of an enum of operations is the namespace of
//! the definitions of its variants.
//!
//! | Operations | Namespace |
//! |---|---|
//! | [`real::NRA`](theory::real::NRA) | `NRA` |
//! | [`int::NIA`](theory::int::NIA) | `NIA` |
//! | [`bool::Prop`](theory::bool::Prop) | `Prop`, declared as `«Prop»`, as `Prop` is a keyword of Lean |
//! | [`word::BV`](theory::word::BV) | `BV` |
//! | [`enum::Op`](EnumOp) | `Enum` |
//! | [`event::Op`](theory::event::Op) | `Event` |
//! | [`Skip`], [`Drop`] and [`zero::Zero`], of [`Op`] | `Op` |
//!
//! An operation is written as its definition applied to the parameters that
//! determine its boundary, in the order of the definition: the degrees of its
//! reals, the sizes `m n` of its matrices, and for the words their width `w`,
//! after any indices, and the matrices it holds. Its Lean term then has the
//! type `X₁ → … → Xₖ → Y`, from the types `X₁ … Xₖ` of the sorts it reads to
//! the type `Y` of the sort it writes, or `Unit` when it writes none:
//! `real::Add` of `[2, 3]` matrices is `NRA.Add 0 2 3`, of the type
//! `Matrix (Fin 2) (Fin 3) ℝ → Matrix (Fin 2) (Fin 3) ℝ → Matrix (Fin 2) (Fin
//! 3) ℝ`, and `real::Mul` of a plain `[2, 3]` matrix and a rate of change is
//! `NRA.Mul 0 1 2 3`, which writes a `Matrix (Fin 2) (Fin 3) (Tan.iter (0 + 1)
//! ℝ)`, that is, a `Matrix (Fin 2) (Fin 3) (Tan ℝ)`: the definitions' entries
//! of the degree `d` are `Tan.iter d ℝ`, `Tan` applied `d` times to `ℝ`, which
//! unfolds to the entries of the sorts. The terms are applications, so that the
//! values an operation reads can follow it as further arguments.
//!
//! The definition and the term come from one statement of the operation, by
//! `define!`: the definition's parameters are named, and the term gives
//! their values, from one list, and the types of the definition are written as
//! those of the sorts, of the names of the parameters for their degrees and
//! sizes.
//!
//! The matrices an operation holds, of its type `T`, are written by the
//! [`Lean`] of `T`, which must write a term that needs no parentheses as an
//! argument, such as Mathlib's literal `!![1, 2; 3, 4]`; Lean reads its entries
//! as the entries of the sort. Their semantics is the same whatever `T`. With
//! the feature `pyo3`, the torch tensors that Python's operations hold,
//! `theory::torch::Tensor`, are written so.
//!
//! The probability distributions of [`random`](theory::random) have no
//! counterpart in Lean yet: writing one fails, as does writing an [`Op`]
//! holding one, and they have no semantics.

mod bool;
mod r#enum;
mod event;
mod int;
mod real;
#[cfg(feature = "pyo3")]
mod torch;
mod word;

use crate::{Lean, semantics};
use base::mono::Boundary;
use std::fmt::{self, Write};
#[cfg(doc)]
use theory::r#enum::{Enum, Op as EnumOp};
use theory::event::Event;
use theory::zero::Real0;
use theory::{
    Any, BV, Bools, Drop, EReals, Enums, Ints, LIA, LRA, Matrix, NIA, NRA, Nums, Op, Prop, Reals,
    Skip, Words, zero,
};

/// The Lean file of the operations of all theories, each a definition in the
/// namespace of its theory, on Mathlib (see the [module
/// documentation](self)): the semantics of the sorts and of the operations,
/// by [`Lean::semantics`], of [`Any`] and of [`Op`]. It opens no namespace:
/// code that imports it writes the operations by their full names, as
/// `NRA.Add`.
pub fn theory_file() -> String {
    format!(
        "{HEADER}{}{}\nend\n",
        semantics::<Any>(),
        semantics::<Op<NoMatrix>>()
    )
}

/// The imports and the documentation of the file of the operations, which
/// opens a `noncomputable section` that the file closes.
const HEADER: &str = r"import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.MinMax
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Hadamard
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# The operations of the theories

Each operation of the theories of reactor, a definition in the namespace of its theory,
named after its variant in the enum of the theory's operations: `real::Add`, the variant
`Add` of `real::NRA`, is `NRA.Add`. A definition takes the degrees of its reals and the
sizes of its matrices first, then the matrices that the operation holds, then the values
it reads, and gives the value it writes. A real `m × n` matrix of the degree `d`, a `d`-th
order rate of change, is a `Matrix (Fin m) (Fin n) (Tan.iter d ℝ)`, of the entries of `ℝ`
under `d` tangents, `Tan`.

Written by the Rust crate `lean` (`lean::theory_file`), from the semantics that it gives
each sort and each operation, with its Lean code.
-/

noncomputable section

open Matrix
";

/// No matrix: the semantics of an operation is the same whatever the type of
/// the matrices it holds, so that the file of the operations is that of the
/// operations of this type, which has no values.
enum NoMatrix {}

impl Matrix for NoMatrix {
    fn shape(&self) -> [usize; 2] {
        match *self {}
    }
}

impl Lean for NoMatrix {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {}
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

//============================================================
// Helpers
//============================================================

/// The Lean type of the natural numbers: of the sizes of the matrices, and of
/// the widths and the indices of the words, that a definition takes.
const NAT: &str = "ℕ";

/// The Lean type of the types: of the type of a sort that a definition takes.
const TYPE: &str = "Type";

/// The Lean type of `[m, n]` matrices of `entry`: `Matrix (Fin m) (Fin n)
/// entry`, of the sizes `m` and `n`, numbers, of a sort, or the names of the
/// parameters of a definition, in its types.
fn matrix(m: impl fmt::Display, n: impl fmt::Display, entry: impl fmt::Display) -> String {
    format!("Matrix (Fin {m}) (Fin {n}) {entry}")
}

/// The code `x` displays, or the error of its [`fmt::Display`], where a
/// [`Lean`] that it writes fails.
fn code(x: &impl fmt::Display) -> Result<String, fmt::Error> {
    let mut out = String::new();
    write!(out, "{x}")?;
    Ok(out)
}

/// The Lean code of `x`, as an argument: in parentheses, unless it is a
/// single token, as `Unit` and `Enum3` are.
pub(crate) fn argument(x: &impl Lean) -> Result<String, fmt::Error> {
    Ok(parenthesized(code(&x.lean())?))
}

/// `code` as an argument: in parentheses, unless it is a single token.
fn parenthesized(code: String) -> String {
    if code.contains(char::is_whitespace) {
        format!("({code})")
    } else {
        code
    }
}

/// The sorts of the matrix theories, each of a shape.
trait Shaped {
    /// The `[rows, cols]` shape of the matrices of the sort.
    fn shape(&self) -> [usize; 2];
}

/// The shape of the `i`-th sort that `op` reads.
///
/// Panics unless `op` reads at least `i + 1` sorts, the `i`-th of a shape:
/// the boundary of each operation fixes how many sorts it reads, and which.
fn shape_in<O>(op: &O, i: usize) -> [usize; 2]
where
    O: Boundary,
    O::Gen: Shaped,
{
    Boundary::dom(op).as_slice()[i].shape()
}

/// The shape of the only sort that `op` writes; panics as [`shape_in`] does.
fn shape_out<O>(op: &O) -> [usize; 2]
where
    O: Boundary,
    O::Gen: Shaped,
{
    Boundary::cod(op).as_slice()[0].shape()
}

/// The sizes `(m, n)` of the `[m, n]` matrices of the `i`-th sort that `op`
/// reads; panics as [`shape_in`] does.
fn sizes<O>(op: &O, i: usize) -> (usize, usize)
where
    O: Boundary,
    O::Gen: Shaped,
{
    let [m, n] = shape_in(op, i);
    (m, n)
}

/// The sizes `(m, n)` of the `[m, n]` matrices of the only sort that `op`
/// writes; panics as [`shape_in`] does.
fn sizes_out<O>(op: &O) -> (usize, usize)
where
    O: Boundary,
    O::Gen: Shaped,
{
    let [m, n] = shape_out(op);
    (m, n)
}

/// The `i`-th sort that `op` reads; panics as [`shape_in`] does.
fn sort_in<O: Boundary>(op: &O, i: usize) -> O::Gen
where
    O::Gen: Clone,
{
    Boundary::dom(op).as_slice()[i].clone()
}

/// Panics, naming the sort that an operation of a matrix theory reads or
/// writes where its boundary has a sort of a shape.
fn shapeless(sort: impl fmt::Display) -> ! {
    unreachable!(
        "the operations of the matrix theories read and write no {sort} where they have a shape"
    )
}

//============================================================
// Definitions
//============================================================

/// The width of the lines of a definition's header, which it wraps.
const WIDTH: usize = 100;

/// A definition of the file of the operations: the semantics of an
/// operation, whose code is the definition applied to the values of its
/// parameters. It holds its parameters' names, of the definition, or their
/// values, of the code of an operation, as [`define!`] makes it: the one or
/// the other is written, and the types, written in the names, are written
/// only in the definition.
struct Definition {
    /// The namespace of the definition, as a term names it: `NRA`.
    namespace: &'static str,
    /// The name of the definition, in its namespace: `Add`.
    name: &'static str,
    /// The documentation of the definition, its docstring, in lines, each
    /// after a space.
    doc: &'static [&'static str],
    /// The parameters, which the code of an operation gives the definition:
    /// of each its name, or its value, and its type.
    params: Vec<(String, String)>,
    /// The instances that the definition takes after its parameters, as
    /// `DecidableEq α`.
    instances: Vec<String>,
    /// The values that the operation reads, each named, and of its type.
    args: Vec<(&'static str, String)>,
    /// The type of the value that the operation writes.
    cod: String,
    /// The body, in lines, those after the first indented relative to it.
    body: &'static str,
}

impl Definition {
    /// Writes the definition, after a blank line: its docstring, its header,
    /// whose binders group the consecutive names of a type, in the order of
    /// the parameters, the instances and the values read, wrapped at [`WIDTH`]
    /// with the lines after the first indented by four spaces, and its body,
    /// indented by two:
    ///
    /// ```lean
    /// /-- `int::Add`: pointwise addition `x + y`. -/
    /// def Add (m n : ℕ) (x y : Matrix (Fin m) (Fin n) ℤ) : Matrix (Fin m) (Fin n) ℤ :=
    ///   x + y
    /// ```
    fn write(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let doc: Vec<&str> = (self.doc.iter())
            .map(|line| line.strip_prefix(' ').unwrap_or(line))
            .collect();
        writeln!(f, "\n/-- {} -/", doc.join("\n"))?;
        let mut binders: Vec<String> = Vec::new();
        let mut groups: Vec<(Vec<&str>, &str)> = Vec::new();
        for (name, ty) in &self.params {
            group(&mut groups, name, ty);
        }
        if !self.instances.is_empty() {
            binders.extend(groups.drain(..).map(explicit));
            binders.extend(self.instances.iter().map(|ty| format!("[{ty}]")));
        }
        for (name, ty) in &self.args {
            group(&mut groups, name, ty);
        }
        binders.extend(groups.into_iter().map(explicit));
        let mut lines = vec![format!("def {}", self.name)];
        let count = binders.len();
        for (i, binder) in binders.iter().enumerate() {
            // The last binder leaves room for the ` :` that may follow it.
            let room = if i + 1 == count { width(" :") } else { 0 };
            push(&mut lines, binder, room);
        }
        let last = lines.last_mut().expect("a definition is named");
        let tail = format!(" : {} :=", self.cod);
        if width(last) + width(&tail) <= WIDTH {
            last.push_str(&tail);
        } else {
            last.push_str(" :");
            lines.push(format!("    {} :=", self.cod));
        }
        for line in lines {
            writeln!(f, "{line}")?;
        }
        for line in self.body.lines() {
            writeln!(f, "  {line}")?;
        }
        Ok(())
    }

    /// Writes the definition applied to its parameters, as the code of an
    /// operation: its full name and the values, each after a space,
    /// `NRA.Add 2 3`.
    fn apply(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.namespace, self.name)?;
        for (value, _) in &self.params {
            write!(f, " {value}")?;
        }
        Ok(())
    }
}

/// Adds the binder `name` of the type `ty` to `groups`: to the last group,
/// of names of the same type, or as a group of its own.
fn group<'a>(groups: &mut Vec<(Vec<&'a str>, &'a str)>, name: &'a str, ty: &'a str) {
    match groups.last_mut() {
        Some((names, last)) if *last == ty => names.push(name),
        _ => groups.push((vec![name], ty)),
    }
}

/// The explicit binder of the names of a type: `(x y : α)`.
fn explicit((names, ty): (Vec<&str>, &str)) -> String {
    format!("({} : {ty})", names.join(" "))
}

/// Adds `binder` to the last of `lines`, after a space, or as a line of its
/// own, indented by four spaces, where it would make the last one wider than
/// [`WIDTH`] less `room`, the width to leave after it.
fn push(lines: &mut Vec<String>, binder: &str, room: usize) {
    let last = lines.last_mut().expect("a definition is named");
    if width(last) + 1 + width(binder) + room <= WIDTH {
        last.push(' ');
        last.push_str(binder);
    } else {
        lines.push(format!("    {binder}"));
    }
}

/// The Lean name of a parameter named `name` in Rust: `α` of `alpha`, as
/// Lean names a type, and `name` itself otherwise.
fn lean_name(name: &'static str) -> &'static str {
    match name {
        "alpha" => "α",
        name => name,
    }
}

/// The width of `line`, in characters.
fn width(line: &str) -> usize {
    line.chars().count()
}

/// Writes, by `definitions`, the definitions of a namespace, `ns` as Lean
/// declares it, after a blank line, and its end after another.
fn namespace(
    f: &mut fmt::Formatter<'_>,
    ns: &str,
    definitions: impl FnOnce(&mut fmt::Formatter<'_>) -> fmt::Result,
) -> fmt::Result {
    writeln!(f, "\nnamespace {ns}")?;
    definitions(f)?;
    writeln!(f, "\nend {ns}")
}

/// The [`Lean`] of each operation, in the namespace `$ns`, from one
/// statement of its definition, its semantics, and of the values of the
/// definition's parameters, of which its code is an application:
///
/// ```ignore
/// define! { NS;
///     /// `int::Linear`: the linear map `x ↦ a * x` of the constant `a`.
///     Linear<T> (m n k : NAT) (a : int(m, n)) | (x : int(n, k)) : int(m, k),
///         |op| (op.a().shape()[0], op.a().shape()[1], shape_in(op, 0)[1], op.a().lean())
///         => "a * x";
/// }
/// ```
///
/// Each statement is the documentation of the definition, which is its
/// docstring and the documentation of the [`Lean`] of the operation; the
/// type of the operation, `Linear<T>` of the matrices it holds, generic over
/// them, `Add`, or `broadcast::Ite as BroadcastIte`, of a module of the
/// theory, which names the definition; the parameters, each group of a type,
/// as `(m n k : NAT)`, and the instances the definition takes, as
/// `[format!("DecidableEq {alpha}")]`; after `|`, the values that the operation
/// reads, each group of a type; after `:`, the type of the value it writes;
/// and, after `,`, the values of the parameters, of an operation `op`, in
/// their order, a tuple of them, or one; and after `=>`, the body. The types
/// are Rust expressions displaying the Lean types, of the parameters, which
/// are bound to their names in the definition (see [`lean_name`]: the type
/// `alpha` is `α`), and to their values, which
/// may be any [`fmt::Display`], in the code of an operation, so that the
/// definition and its applications have one list of parameters. A value that
/// fails to display, as a constant of an infinity does, fails the code.
macro_rules! define {
    (@row $ns:ident; [$($doc:literal)+] $name:ident [$($ty:tt)+] [$($t:ident)?];
        $(($($p:ident)+ : $pt:expr))* $([$i:expr])* | $(($($a:ident)+ : $at:expr))* : $cod:expr,
        |$s:tt| $values:expr => $body:expr; $($rest:tt)*
    ) => {
        $(#[doc = $doc])+
        impl<$($t: $crate::Lean + ::theory::Matrix)?> $crate::Lean for $($ty)+ {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                let $s = self;
                #[allow(unused_parens)]
                let ($($($p),+),*) = $values;
                define!(@definition $ns; [$($doc)+] $name; $(($($p)+ : $pt))* $([$i])*
                    | $(($($a)+ : $at))* : $cod => $body)
                .apply(f)
            }

            fn semantics(f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                #[allow(unused_parens)]
                let ($($($p),+),*) = ($($($crate::theories::lean_name(stringify!($p))),+),*);
                define!(@definition $ns; [$($doc)+] $name; $(($($p)+ : $pt))* $([$i])*
                    | $(($($a)+ : $at))* : $cod => $body)
                .write(f)
            }
        }

        define!($ns; $($rest)*);
    };
    (@definition $ns:ident; [$($doc:literal)+] $name:ident;
        $(($($p:ident)+ : $pt:expr))* $([$i:expr])* | $(($($a:ident)+ : $at:expr))* : $cod:expr
        => $body:expr
    ) => {
        $crate::theories::Definition {
            namespace: $ns,
            name: stringify!($name),
            doc: &[$($doc),+],
            params: vec![$($(($crate::theories::code(&$p)?, $crate::theories::code(&$pt)?),)+)*],
            instances: vec![$($crate::theories::code(&$i)?),*],
            args: vec![$($((stringify!($a), $crate::theories::code(&$at)?),)+)*],
            cod: $crate::theories::code(&$cod)?,
            body: $body,
        }
    };
    ($ns:ident;) => {};
    ($ns:ident; $(#[doc = $doc:literal])+ $m:ident :: $op:ident as $name:ident $($rest:tt)*) => {
        define!(@row $ns; [$($doc)+] $name [$m::$op] []; $($rest)*);
    };
    ($ns:ident; $(#[doc = $doc:literal])+ $op:ident < $t:ident > $($rest:tt)*) => {
        define!(@row $ns; [$($doc)+] $op [$op<$t>] [$t]; $($rest)*);
    };
    ($ns:ident; $(#[doc = $doc:literal])+ $op:ident $($rest:tt)*) => {
        define!(@row $ns; [$($doc)+] $op [$op] []; $($rest)*);
    };
}

use define;

//============================================================
// Sorts
//============================================================

/// The Lean declarations of the types of sorts that Lean does not have, which
/// the code that uses them declares: the inductive type of an
/// [enumeration](Enum), with its tangent. They are those of each sort, as the
/// semantics of the sorts, by [`Lean::semantics`], are those of each type of
/// sorts.
pub trait Declare {
    /// Writes the Lean declaration of the type of `self`, as a command, if
    /// Lean has no such type, and nothing otherwise. Two sorts of the same
    /// type write the same declaration.
    fn declare(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;

    /// The Lean declaration of the type of `self`, displayed: a borrowing
    /// adapter whose [`fmt::Display`] is [`Declare::declare`].
    fn declaration(&self) -> Declaration<'_, Self> {
        Declaration(self)
    }
}

/// The Lean declaration of the type of a sort, displayed: it borrows the
/// sort, and its [`fmt::Display`] writes the declaration by
/// [`Declare::declare`]. Made by [`Declare::declaration`].
pub struct Declaration<'a, S: ?Sized>(&'a S);

impl<S: Declare + ?Sized> fmt::Display for Declaration<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.declare(f)
    }
}

/// Lean has the type of every sort but an enumeration, an event and a rate of
/// change, and the semantics of the reals and of the events declare the types
/// `Tan`, of the rates of change, and `Event`.
macro_rules! declared_by_lean {
    ($($sort:ty),*) => {$(
        impl Declare for $sort {
            fn declare(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
                Ok(())
            }
        }
    )*};
}

declared_by_lean!(
    theory::real::Real,
    theory::int::Int,
    theory::bool::Bool,
    theory::word::Word,
    Event,
    Real0
);

/// `ℝ⁰` has exactly one value, as `Unit` does, which Lean has. Its semantics
/// gives `Unit` its tangent, `Unit` itself.
impl Lean for Real0 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Unit")
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let doc = "The tangent of `Real0`, of the type `Unit`, is `Real0` itself.";
        tangent(f, doc, "", "Unit", "Unit")
    }
}

/// The tangent `T` of the sorts in Lean, as
/// [`Differentiable`](base::differentiable::Differentiable) states it in
/// Rust: `Tangent α`, the type of the rates of change of the values of the
/// type `α` of a sort, which an instance `HasTangent α β` gives as `β`, the
/// type of the tangent sort. `Tangent α` is reducible, so that Lean, and
/// `simp`, take it for `β`. The semantics of each set of sorts declares it,
/// before the instances that those of its sorts give.
const TANGENT: &str = r"
/-- The sorts of the type `α`, whose tangent, the sort of their rates of change, is of the
type `β`. -/
class HasTangent (α : Type) (β : outParam Type) : Prop

/-- `T(s)`: the type of the rates of change of the values of the type `α` of the sort `s`,
the type of its tangent sort. -/
@[reducible]
def Tangent (α : Type) {β : Type} [HasTangent α β] : Type :=
  β
";

/// Writes the instance of `HasTangent` that gives the type `x` of a sort its
/// tangent, of the type `tx`, for all values of `binders`, which may be none
/// (`""`), documented by `doc`, as a command after a blank line, its header
/// wrapped at [`WIDTH`] as a definition's is:
///
/// ```lean
/// /-- {doc} -/
/// instance (m n : ℕ) : HasTangent (Matrix (Fin m) (Fin n) ℤ) Unit :=
///   ⟨⟩
/// ```
fn tangent(f: &mut fmt::Formatter<'_>, doc: &str, binders: &str, x: &str, tx: &str) -> fmt::Result {
    let head = match binders {
        "" => "instance :".to_string(),
        _ => format!("instance {binders} :"),
    };
    let (x, tx) = (parenthesized(x.to_string()), parenthesized(tx.to_string()));
    let class = format!("HasTangent {x} {tx} :=");
    writeln!(f, "\n/-- {doc} -/")?;
    if width(&head) + 1 + width(&class) <= WIDTH {
        writeln!(f, "{head} {class}")?;
    } else {
        writeln!(f, "{head}\n    {class}")?;
    }
    writeln!(f, "  ⟨⟩")
}

/// The sorts of each subset are written, and declared, as those of `Any`, and
/// its semantics are the tangent of the sorts, [`TANGENT`], and the semantics
/// of the types of its sorts, in order, which give those types their tangents.
macro_rules! subset {
    ($($subset:ident: $($variant:ident($sort:ty)),+);* $(;)?) => {$(
        impl Lean for $subset {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $($subset::$variant(s) => Lean::fmt(s, f),)+
                }
            }

            fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(TANGENT)?;
                $(<$sort as Lean>::semantics(f)?;)+
                Ok(())
            }
        }

        impl Declare for $subset {
            fn declare(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $($subset::$variant(s) => Declare::declare(s, f),)+
                }
            }
        }
    )*};
}

subset!(
    Any: Real(theory::real::Real), Int(theory::int::Int), Bool(theory::bool::Bool),
        Word(theory::word::Word), Enum(theory::r#enum::Enum), Event(Event), Zero(Real0);
    Bools: Bool(theory::bool::Bool), Event(Event), Zero(Real0);
    Reals: Real(theory::real::Real), Bool(theory::bool::Bool), Zero(Real0);
    Ints: Int(theory::int::Int), Bool(theory::bool::Bool), Zero(Real0);
    Nums: Real(theory::real::Real), Int(theory::int::Int), Bool(theory::bool::Bool), Zero(Real0);
    Words: Word(theory::word::Word), Bool(theory::bool::Bool), Zero(Real0);
    Enums: Enum(theory::r#enum::Enum), Bool(theory::bool::Bool), Event(Event), Zero(Real0);
    EReals: Real(theory::real::Real), Enum(theory::r#enum::Enum), Bool(theory::bool::Bool),
        Event(Event), Zero(Real0);
);

//============================================================
// Operations
//============================================================

/// Writes each operation of an enum of operations as the operation it holds,
/// and its semantics as the namespace `$ns`, as Lean declares it, of the
/// definitions of its variants, in order: the semantics of each.
macro_rules! namespaced {
    ($ns:literal; $($op:ident$(<$t:ident>)?: $($variant:ident($ty:ty)),+);* $(;)?) => {$(
        impl<$($t: $crate::Lean + ::theory::Matrix)?> $crate::Lean for $op$(<$t>)? {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                match self {
                    $($op::$variant(op) => $crate::Lean::fmt(op, f),)+
                }
            }

            fn semantics(f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                $crate::theories::namespace(f, $ns, |f| {
                    $(<$ty as $crate::Lean>::semantics(f)?;)+
                    Ok(())
                })
            }
        }
    )*};
}

use namespaced;

/// Writes each operation of a theory enum as the operation it holds, and its
/// semantics as those of its theories, in order.
macro_rules! theory_enum {
    ($($op:ident: $($variant:ident($ty:ty)),+);* $(;)?) => {$(
        impl<T: Lean + Matrix> Lean for $op<T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $($op::$variant(op) => Lean::fmt(op, f),)+
                }
            }

            fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
                $(<$ty as Lean>::semantics(f)?;)+
                Ok(())
            }
        }
    )*};
}

theory_enum!(
    NRA: Real(theory::real::NRA<T>), Bool(theory::bool::Prop<T>);
    LRA: Real(theory::real::LRA<T>), Bool(theory::bool::Prop<T>);
    NIA: Int(theory::int::NIA<T>), Bool(theory::bool::Prop<T>);
    LIA: Int(theory::int::LIA<T>), Bool(theory::bool::Prop<T>);
    Prop: Bool(theory::bool::Prop<T>);
    BV: Word(theory::word::BV<T>), Bool(theory::bool::Prop<T>);
);

/// Each operation as the operation of its theory, or its structural one. Fails
/// for a probability distribution, which has no counterpart in Lean yet. Its
/// semantics are those of the theories, in order, and the namespace `Op` of
/// the structural operations; a probability distribution has none.
impl<T: Lean + Matrix> Lean for Op<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Op::Real(op) => Lean::fmt(op, f),
            Op::Int(op) => Lean::fmt(op, f),
            Op::Bool(op) => Lean::fmt(op, f),
            Op::Word(op) => Lean::fmt(op, f),
            Op::Enum(op) => Lean::fmt(op, f),
            Op::Event(op) => Lean::fmt(op, f),
            Op::Random(_) => Err(fmt::Error),
            Op::Skip(op) => Lean::fmt(op, f),
            Op::Drop(op) => Lean::fmt(op, f),
            Op::Zero(op) => Lean::fmt(op, f),
        }
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        theory::real::NRA::<T>::semantics(f)?;
        theory::int::NIA::<T>::semantics(f)?;
        theory::bool::Prop::<T>::semantics(f)?;
        theory::word::BV::<T>::semantics(f)?;
        theory::r#enum::Op::semantics(f)?;
        theory::event::Op::semantics(f)?;
        namespace(f, OP, |f| {
            Skip::semantics(f)?;
            Drop::semantics(f)?;
            zero::Zero::semantics(f)
        })
    }
}

/// The namespace of the structural operations, which belong to no theory: the
/// variants of [`Op`] that hold no theory's operations.
const OP: &str = "Op";

define! { OP;
    /// `Skip`: the identity of the type `α`.
    Skip (alpha : TYPE) | (x : alpha) : alpha, |op| argument(&sort_in(op, 0))? => "x";

    /// `Drop`: drops a value of the type `α`.
    Drop (alpha : TYPE) | (_x : alpha) : "Unit", |op| argument(&sort_in(op, 0))? => "()";

    /// `zero::Zero`: the only value of `Real0`, whose type is `Unit`.
    zero::Zero as Zero | : "Unit", |_| () => "()";
}
