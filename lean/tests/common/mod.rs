//! Helpers shared by the tests: the Lean check, and the matrices of Lean
//! literals that the operations hold.
#![allow(dead_code)]

pub mod check;

use base::mono::Mono;
use lean::Lean;
use std::fmt;
use theory::Matrix;

/// A matrix of the Lean literals of its entries, row by row, written as
/// Mathlib's `!![a, b; c, d]`.
#[derive(Clone, Debug)]
pub struct Lit(pub Vec<Vec<&'static str>>);

impl Matrix for Lit {
    fn shape(&self) -> [usize; 2] {
        [self.0.len(), self.0[0].len()]
    }
}

/// Mathlib has the literals, so that they have no semantics of their own.
impl Lean for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows: Vec<String> = self.0.iter().map(|row| row.join(", ")).collect();
        write!(f, "!![{}]", rows.join("; "))
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// Shown to people as written in Lean, for the messages of the tests.
impl fmt::Display for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Lean::fmt(self, f)
    }
}

/// The Lean type of a function from the sorts of `dom` to those of `cod`:
/// `X₁ → … → Xₖ → Y`, where the result `Y` is `Unit` for no sort, the type of
/// the sort for one, and the product `Y₁ × … × Yₗ` for several.
pub fn function_type<S: Lean>(dom: &Mono<S>, cod: &Mono<S>) -> String {
    let mut out = String::new();
    for x in dom {
        out.push_str(&format!("{} → ", x.lean()));
    }
    match cod.as_slice() {
        [] => out.push_str("Unit"),
        ys => {
            let ys: Vec<String> = ys.iter().map(|y| y.lean().to_string()).collect();
            out.push_str(&ys.join(" × "));
        }
    }
    out
}
