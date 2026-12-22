//! Tests of the trait `Lean`.

use lean::{Lean, semantics};
use std::fmt;
use std::fmt::Write;

/// A natural number, written in Lean as a numeral of the type `ℕ`, and
/// for people as the plain number.
struct Nat(u32);

/// Lean has `ℕ`, so that it has no semantics of its own.
impl Lean for Nat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} : ℕ)", self.0)
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl fmt::Display for Nat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Lean has no counterpart of it.
struct Nothing;

impl Lean for Nothing {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Err(fmt::Error)
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// A side of a coin, of the type `Coin`, which Lean does not have and its
/// semantics declares.
struct Side(bool);

impl Lean for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0 { "Coin.heads" } else { "Coin.tails" })
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\ninductive Coin where\n  | heads\n  | tails\n")
    }
}

#[test]
fn lean_displays_the_lean_code() {
    assert_eq!(Nat(3).lean().to_string(), "(3 : ℕ)");
    assert_eq!(format!("[{}]", Nat(3).lean()), "[(3 : ℕ)]");
}

#[test]
fn display_and_lean_are_told_apart() {
    assert_eq!(Nat(3).to_string(), "3");
    assert_eq!(Nat(3).lean().to_string(), "(3 : ℕ)");
}

#[test]
fn a_reference_is_written_as_its_value() {
    let n = Nat(4);
    let r = &n;
    assert_eq!(<&Nat as Lean>::lean(&r).to_string(), "(4 : ℕ)");
    assert_eq!(<&&Nat as Lean>::lean(&&r).to_string(), "(4 : ℕ)");
}

#[test]
fn semantics_displays_the_declarations_of_a_type() {
    let coin = "\ninductive Coin where\n  | heads\n  | tails\n";
    assert_eq!(semantics::<Side>().to_string(), coin);
    assert_eq!(
        format!("{}{}", semantics::<Nat>(), semantics::<Side>()),
        coin
    );
    assert_eq!(Side(true).lean().to_string(), "Coin.heads");
}

#[test]
fn a_reference_has_the_semantics_of_its_value() {
    assert_eq!(
        semantics::<&Side>().to_string(),
        semantics::<Side>().to_string()
    );
}

#[test]
fn write_returns_the_error_of_a_value_lean_has_no_counterpart_of() {
    let mut out = String::new();
    assert_eq!(write!(out, "{}", Nothing.lean()), Err(fmt::Error));
}
