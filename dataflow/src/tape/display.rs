//! A plain-text listing of a tape, for reading and for tests.

use super::{Operation, RouteKind, Tape, Target, Value};
use base::mono::Mono;
use base::poly::Boundary;
use std::fmt::{self, Display, Formatter, Write};

/// Writes `items` separated by `sep`.
fn join<T: Display>(f: &mut Formatter<'_>, items: &[T], sep: &str) -> fmt::Result {
    for (k, item) in items.iter().enumerate() {
        if k > 0 {
            f.write_str(sep)?;
        }
        write!(f, "{item}")?;
    }
    Ok(())
}

/// Lists the tape block by block. The first line is the boundary. Each
/// block then lists, after its header, its parameters, its nodes and its
/// routes, one per line, in storage order (so the root is the last route).
/// The header names the input summands the block is the entry of, if any,
/// and the product of its parameters:
///
/// ```text
/// (R ⊗ D) ⊕ I → R ⊕ I
/// block b0, entry 0: R ⊗ D
///   in v0: R, v1: D
///   n0  v2 = gt0(v0)
///   n1  v3 = sample(v1)
///   r0  end 0 (v0)
///   r1  end 1 ()
///   r2  bind n1; split v3 ? r0 : r1
///   r3  split v2 ? r2 : r1
/// block b1, entry 1: I
///   in (none)
///   n2  v0 = 0()
///   r4  end 0 (v0)
/// ```
///
/// A split `split c ? hi : lo` continues with `hi` when `c` is true. An end
/// node that jumps to another block is printed `jump b0 (v2)`. Draws are
/// printed as any other node: the routes that bind them say where they are
/// made.
impl<O: Operation + Display> Display for Tape<O>
where
    O::Gen: Display,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        // The input summands each block is the entry of, in order.
        let parts = self.as_parts();
        let mut entry_of: Vec<Vec<usize>> = vec![Vec::new(); parts.blocks.len()];
        for (j, b) in parts.entries.iter().enumerate() {
            entry_of[b.index()].push(j);
        }
        writeln!(f, "{} → {}", self.dom(), self.cod())?;
        for block in self.blocks() {
            write!(f, "block {}", block.id())?;
            let of = &entry_of[block.id().index()];
            if !of.is_empty() {
                f.write_str(if of.len() == 1 {
                    ", entry "
                } else {
                    ", entries "
                })?;
                join(f, of, ", ")?;
            }
            writeln!(f, ": {}", Mono::from_iter(block.params().iter().cloned()))?;
            f.write_str("  in ")?;
            if block.params().is_empty() {
                f.write_str("(none)")?;
            }
            for (k, sort) in block.params().iter().enumerate() {
                let sep = if k > 0 { ", " } else { "" };
                write!(f, "{sep}{}: {sort}", Value(k as u32))?;
            }
            f.write_char('\n')?;

            for node in block.nodes() {
                let outputs: Vec<Value> = node.outputs().collect();
                write!(f, "  {:<3} ", node.id().to_string())?;
                if outputs.is_empty() {
                    f.write_str("()")?;
                } else {
                    join(f, &outputs, ", ")?;
                }
                write!(f, " = {}(", node.op())?;
                join(f, node.args(), ", ")?;
                f.write_str(")\n")?;
            }

            for route in block.routes() {
                write!(f, "  {:<3} ", route.id().to_string())?;
                let binds = route.binds();
                if !binds.is_empty() {
                    f.write_str("bind ")?;
                    join(f, binds, ", ")?;
                    f.write_str("; ")?;
                }
                match route.route().kind {
                    RouteKind::Split { cond, hi, lo } => {
                        write!(f, "split {cond} ? {hi} : {lo}")?;
                    }
                    RouteKind::End { target } => {
                        match target {
                            Target::Output(i) => write!(f, "end {} (", i.0)?,
                            Target::Block(b) => write!(f, "jump {b} (")?,
                        }
                        join(f, route.uses(), ", ")?;
                        f.write_char(')')?;
                    }
                }
                f.write_char('\n')?;
            }
        }
        Ok(())
    }
}
