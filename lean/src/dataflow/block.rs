//! Blocks of the crate `dataflow`, each the Lean function of its terms.

use crate::{Lean, Sorts};
use dataflow::diagram::{Block, Wire};
use std::collections::HashSet;
use std::fmt;
use std::fmt::Write;

/// The Lean function from the values of its read interface to those of its
/// write interface, a `let` per term, in order:
///
/// ```lean
/// fun (w0 : Matrix (Fin 2) (Fin 3) ℝ) (w1 : Matrix (Fin 2) (Fin 3) ℝ) =>
///   let w2 := NRA.Add 0 2 3 w0 w1
///   let w3 := NRA.Neg 0 2 3 w2
///   (w2, w3)
/// ```
///
/// Each wire is named `w{id}`, by its id, as [`Wire`] shows it as `#{id}`.
/// Each term binds the wires it writes to its instruction applied to those it
/// reads: one as `let w2 :=`, several as `let (w2, w3) :=`, of a product,
/// and none as `let _ :=`. A wire whose value is not used, by a later term or
/// by the write interface, is bound as `_`, and so is an input after its
/// first port, as the inputs may repeat: its value is that of the first. The
/// function gives the outputs, `()` for none, the value for one, and their
/// tuple for several. A block of no inputs is no function, but its `let`s and
/// its outputs.
///
/// It writes several lines, the first unindented, and the next indented as
/// that one is, so that it may be indented as a whole. Its type is
/// `X₁ → … → Xₖ → Y`, from the types of its inputs to that of its outputs:
/// `Unit` for none, the type for one, and the product `Y₁ × … × Yₗ` for
/// several. It fails where an instruction or a sort does.
///
/// Lean elaborates a block of about 500 terms or more, of hundreds of wires
/// that it reads or writes, or holding a constant of hundreds of entries in a
/// row or a column, only where its option `maxRecDepth` is raised above the
/// default, as an atom's definitions do.
///
/// It has no semantics of its own: its code is made of those of its
/// instructions and its sorts, whose semantics give it its meaning.
impl<T: Lean, S: Lean> Lean for Block<T, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let used: HashSet<usize> = self
            .iter()
            .flat_map(|term| term.read())
            .chain(self.write())
            .map(Wire::id)
            .collect();
        let binder = |w: &Wire<S>| {
            if used.contains(&w.id()) {
                format!("w{}", w.id())
            } else {
                "_".to_string()
            }
        };

        let indent = if self.read().is_empty() {
            ""
        } else {
            f.write_str("fun")?;
            let mut bound = HashSet::new();
            for w in self.read() {
                let name = if bound.insert(w.id()) {
                    binder(w)
                } else {
                    "_".to_string()
                };
                write!(f, " ({name} : {})", w.dtype().lean())?;
            }
            f.write_str(" =>\n")?;
            "  "
        };
        for term in self {
            let names: Vec<String> = term.write().iter().map(binder).collect();
            let pattern = match names.as_slice() {
                names if names.iter().all(|name| name == "_") => "_".to_string(),
                [name] => name.clone(),
                names => format!("({})", names.join(", ")),
            };
            write!(f, "{indent}let {pattern} := {}", term.itype().lean())?;
            for w in term.read() {
                write!(f, " w{}", w.id())?;
            }
            f.write_char('\n')?;
        }
        f.write_str(indent)?;
        match self.write() {
            [] => f.write_str("()"),
            [w] => write!(f, "w{}", w.id()),
            ws => {
                let names: Vec<String> = ws.iter().map(|w| format!("w{}", w.id())).collect();
                write!(f, "({})", names.join(", "))
            }
        }
    }

    fn semantics(_: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

/// The sorts of its wires: those of its inputs, and those its terms write,
/// which its outputs are among.
impl<T, S: Clone> Sorts for Block<T, S> {
    fn sorts(&self) -> Vec<S> {
        self.read()
            .iter()
            .chain(self.iter().flat_map(|term| term.write()))
            .map(|w| w.dtype().clone())
            .collect()
    }
}
