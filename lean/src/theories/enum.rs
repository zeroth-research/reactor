//! Enumerations, `theory::enum`: each an inductive type of its members,
//! which the code using it declares, and the operations of [`Op`], each a
//! definition in the namespace `Enum`, of the type of its enumeration. A
//! member is the constructor named `m_` and its name, `Enum3.m_idle`.

use super::bool::boolean;
use super::{Declare, TYPE, argument, define, namespaced, sort_in, tangent};
use crate::Lean;
use base::mono::Boundary;
use std::fmt;
use theory::Enums;
use theory::r#enum::{Enum, Eq, Ite, Member, Ne, Op};

/// The namespace of the operations, as a term names it.
const NS: &str = "Enum";

/// The inductive type of its members, named as the enumeration, by its
/// identity: `Enum3`. It has no semantics of its own: the code that uses an
/// enumeration declares its type, by [`Declare`].
impl Lean for Enum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// The inductive type of its members, in the order of their declaration, with
/// decidable equality, which `Enum.Eq` and `Enum.Ne` need, and its tangent,
/// `Unit`, of `Real0`, as an enumeration does not change continuously:
///
/// ```lean
/// inductive Enum3 where
///   | m_idle
///   | m_end
///   deriving DecidableEq
///
/// /-- The tangent of `Enum3`, which does not change continuously, is `Real0`. -/
/// instance : HasTangent Enum3 Unit :=
///   ⟨⟩
/// ```
///
/// Each member is the constructor named `m_` and its name, so that a member
/// named as a keyword of Lean, as `end` is, or as a declaration that Lean adds
/// to every inductive type, as `rec` and `casesOn` are, or that the derived
/// equality adds, as `ofNat` is, is a constructor of its own all the same.
impl Declare for Enum {
    fn declare(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "inductive {self} where")?;
        for member in self.members() {
            writeln!(f, "  | {}", constructor(member.name()))?;
        }
        writeln!(f, "  deriving DecidableEq")?;
        let doc =
            format!("The tangent of `{self}`, which does not change continuously, is `Real0`.");
        tangent(f, &doc, "", &self.to_string(), "Unit")
    }
}

/// The constructor of the member named `name`, `m_` and its name, `m_idle`:
/// no keyword of Lean, nor any name of the declarations that Lean adds to an
/// inductive type, starts with `m_`, and as the names of the members are
/// identifiers, so are their constructors, none the same as another.
fn constructor(name: &str) -> String {
    format!("m_{name}")
}

/// The enumeration that the `i`-th sort `op` reads.
///
/// Panics unless that sort is an [`Enum`]: the boundary of each operation fixes
/// which sorts it reads.
fn enumeration<O: Boundary<Gen = Enums>>(op: &O, i: usize) -> Enum {
    match sort_in(op, i) {
        Enums::Enum(e) => e,
        s => unreachable!("an operation of enumerations reads an enumeration, not {s}, at {i}"),
    }
}

/// The type of `member`'s enumeration and the member, `Enum3.m_busy`, its
/// constructor, as the declaration of the enumeration names it.
fn member(member: &Member) -> Result<(String, String), fmt::Error> {
    let e = argument(&Boundary::cod(member).as_slice()[0])?;
    let name = format!("{e}.{}", constructor(member.name()));
    Ok((e, name))
}

define! { NS;
    /// `enum::Member`: the member `a` of the enumeration `α`.
    Member (alpha : TYPE) (a : alpha) | : alpha, |op| member(op)? => "a";

    /// `enum::Eq`: equality `x = y`, written as a boolean `[1, 1]` matrix.
    Eq (alpha : TYPE) [format!("DecidableEq {alpha}")] | (x y : alpha) : boolean(1, 1),
        |op| argument(&enumeration(op, 0))? => "Matrix.of fun _ _ => decide (x = y)";

    /// `enum::Ne`: disequality `x ≠ y`, written as a boolean `[1, 1]` matrix.
    Ne (alpha : TYPE) [format!("DecidableEq {alpha}")] | (x y : alpha) : boolean(1, 1),
        |op| argument(&enumeration(op, 0))? => "Matrix.of fun _ _ => decide (x ≠ y)";

    /// `enum::Ite`: choice `if c then x else y`, by the only entry of `c`.
    Ite (alpha : TYPE) | (c : boolean(1, 1)) (x y : alpha) : alpha,
        |op| argument(&enumeration(op, 1))?
        => "if c 0 0 then x else y";
}

namespaced! { "Enum";
    Op: Member(Member), Eq(Eq), Ne(Ne), Ite(Ite);
}
