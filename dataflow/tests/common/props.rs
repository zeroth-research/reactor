//! Properties of tapes, as checks that give the first violation found. Fixed
//! tests apply them to the tapes of the corpus; random tests, to random
//! tapes.

use super::Op;
use dataflow::tape::{Tape, Value};

/// Checks that the views of `t` agree with its arrays: in each block, the
/// values are the parameters, then the outputs of the nodes in order, each
/// defined by its node; the root is the last route; and the children of a
/// split are earlier routes of its block.
pub fn views_are_consistent(t: &Tape<Op>) -> Result<(), String> {
    for block in t.blocks() {
        let b = block.id();
        let mut next = block.params().len() as u32;
        for v in 0..next {
            if block.definer(Value(v)).is_some() {
                return Err(format!("{b}: parameter v{v} has a definer"));
            }
        }
        for node in block.nodes() {
            if node.block() != b {
                return Err(format!("{}: listed in {b}", node.id()));
            }
            for v in node.outputs() {
                if v != Value(next) {
                    return Err(format!("{}: defines {v}, not v{next}", node.id()));
                }
                if block.definer(v) != Some(node) {
                    return Err(format!("{b}: {v} is not defined by {}", node.id()));
                }
                next += 1;
            }
        }
        let routes: Vec<_> = block.routes().collect();
        if routes.last() != Some(&block.root()) {
            return Err(format!("{b}: the root is not the last route"));
        }
        for route in &routes {
            if route.block() != b {
                return Err(format!("{}: listed in {b}", route.id()));
            }
            if let Some((hi, lo)) = route.children() {
                for child in [hi, lo] {
                    if child.block() != b || child.id() >= route.id() {
                        return Err(format!(
                            "{}: child {} is not an earlier route of {b}",
                            route.id(),
                            child.id()
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Checks that every array of `t` has no room to spare.
pub fn has_no_room_to_spare(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    let arrays = [
        ("entries", p.entries.len(), p.entries.capacity()),
        ("blocks", p.blocks.len(), p.blocks.capacity()),
        ("params", p.params.len(), p.params.capacity()),
        ("nodes", p.nodes.len(), p.nodes.capacity()),
        ("args", p.args.len(), p.args.capacity()),
        ("routes", p.routes.len(), p.routes.capacity()),
        ("bound", p.bound.len(), p.bound.capacity()),
        ("outs", p.outs.len(), p.outs.capacity()),
    ];
    match arrays.iter().find(|(_, len, capacity)| len != capacity) {
        Some((name, len, capacity)) => Err(format!(
            "{name} has {len} elements, but room for {capacity}"
        )),
        None => Ok(()),
    }
}
