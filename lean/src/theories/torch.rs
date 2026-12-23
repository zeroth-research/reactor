//! The torch tensors that Python's operations hold, [`Tensor`], each written
//! as the Mathlib literal of its entries.

use crate::Lean;
use std::fmt;
use tch::Kind;
use theory::Matrix;
use theory::torch::Tensor;

/// Mathlib's literal `!![a, b; c, d]` of its entries, row by row, each written
/// as Lean reads an entry of the sort that holds it:
///
/// - a boolean as `true` or `false`;
/// - an integer in decimal, which Lean reads as an integer, or, in a word, as
///   the bit-vector of it modulo `2 ^ w`;
/// - a floating-point number as the shortest decimal that reads back as it, in
///   its own precision for a `float32` and in that of a `float64` otherwise:
///   the number as it was written, `0.1` for the `float32` nearest to `0.1`,
///   which Lean reads exactly, as a real.
///
/// It fails for an infinity or a NaN, which the reals do not have, and for an
/// element kind that no sort holds, as a complex one. Mathlib has the
/// literals, so that it has no semantics of its own.
///
/// Lean elaborates a literal of a few hundred entries in a row, or of as many
/// rows, only where its option `maxRecDepth` is raised above the default, as
/// the definitions of atoms and modules do for the constants they hold.
impl Lean for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [m, n] = self.shape();
        f.write_str("!![")?;
        for i in 0..m {
            if i > 0 {
                f.write_str("; ")?;
            }
            for j in 0..n {
                if j > 0 {
                    f.write_str(", ")?;
                }
                entry(f, self, [i as i64, j as i64])?;
            }
        }
        f.write_str("]")
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// Writes the entry of `tensor` at `index`, as [`Tensor`]'s [`Lean`] does.
fn entry(f: &mut fmt::Formatter<'_>, tensor: &tch::Tensor, index: [i64; 2]) -> fmt::Result {
    match tensor.kind() {
        Kind::Bool => write!(f, "{}", tensor.int64_value(&index) != 0),
        Kind::Uint8 | Kind::Int8 | Kind::Int16 | Kind::Int | Kind::Int64 => {
            write!(f, "{}", tensor.int64_value(&index))
        }
        Kind::Float => finite(f, tensor.double_value(&index) as f32),
        _ if tensor.is_floating_point() => finite(f, tensor.double_value(&index)),
        _ => Err(fmt::Error),
    }
}

/// Writes `x` as the shortest decimal that reads back as it, as
/// [`fmt::Display`] does, which uses no exponent; fails unless it is finite.
fn finite<X: fmt::Display + Into<f64> + Copy>(f: &mut fmt::Formatter<'_>, x: X) -> fmt::Result {
    if x.into().is_finite() {
        write!(f, "{x}")
    } else {
        Err(fmt::Error)
    }
}
