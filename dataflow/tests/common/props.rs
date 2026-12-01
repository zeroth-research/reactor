//! Properties of tapes, as checks that give the first violation found. Fixed
//! tests apply them to the tapes of the corpus; random tests, to random
//! tapes.

use super::Op;
use dataflow::tape::{
    BlockId, NodeId, Operation, RouteId, RouteKind, Rule, Rules, TapeParts, Target,
};
use dataflow::tape::{Tape, Value};
use std::collections::HashSet;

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

/// The blocks that the routes of block `b` of `p` jump to, in route order.
fn jumps(p: &TapeParts<Op>, b: usize) -> impl Iterator<Item = usize> + '_ {
    p.routes_of(BlockId(b as u32))
        .filter_map(|r| match p.routes[r].target() {
            Some(Target::Block(c)) => Some(c.index()),
            _ => None,
        })
}

/// Whether each block of `p` is an entry.
fn entries(p: &TapeParts<Op>) -> Vec<bool> {
    let mut entry = vec![false; p.blocks.len()];
    p.entries.iter().for_each(|b| entry[b.index()] = true);
    entry
}

/// The values that the routes of block `b` read: their conditions and the
/// values of their ends.
fn read_by_routes(p: &TapeParts<Op>, b: BlockId) -> Vec<Value> {
    let mut read = Vec::new();
    for r in p.routes_of(b) {
        if let RouteKind::Split { cond, .. } = p.routes[r].kind {
            read.push(cond);
        }
        read.extend_from_slice(&p.outs[p.outs_of(RouteId(r as u32))]);
    }
    read
}

/// Whether each value of block `b` is read by a route, directly or through
/// other nodes.
fn read_values(p: &TapeParts<Op>, b: BlockId) -> Vec<bool> {
    let n_values = p.params_of(b).len()
        + p.nodes[p.nodes_of(b)]
            .iter()
            .map(|n| n.n_outs as usize)
            .sum::<usize>();
    let mut read = vec![false; n_values];
    for v in read_by_routes(p, b) {
        read[v.index()] = true;
    }
    let mut first = n_values;
    for k in p.nodes_of(b).rev() {
        let n_outs = p.nodes[k].n_outs as usize;
        first -= n_outs;
        if read[first..first + n_outs].contains(&true) {
            for &v in &p.args[p.args_of(NodeId(k as u32))] {
                read[v.index()] = true;
            }
        }
    }
    read
}

/// Checks that an entry reaches every block of `t`: the postcondition of
/// [`Rule::PruneBlocks`].
pub fn every_block_reached(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    let mut reached = entries(p);
    for b in (0..p.blocks.len()).rev() {
        if !reached[b] {
            return Err(format!("no entry reaches {}", BlockId(b as u32)));
        }
        for c in jumps(p, b) {
            reached[c] = true;
        }
    }
    Ok(())
}

/// Checks that a route reads every node of `t`, directly or through other
/// nodes: a postcondition of [`Rule::PruneNodes`].
pub fn every_node_read(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for b in 0..p.blocks.len() {
        let b = BlockId(b as u32);
        let read = read_values(p, b);
        let mut first = p.params_of(b).len();
        for k in p.nodes_of(b) {
            let n_outs = p.nodes[k].n_outs as usize;
            if !read[first..first + n_outs].contains(&true) {
                return Err(format!("nothing reads {}", NodeId(k as u32)));
            }
            first += n_outs;
        }
    }
    Ok(())
}

/// Checks that every route of `t` binds only draws that it or a route below
/// it reads, directly or through other nodes: a postcondition of
/// [`Rule::PruneNodes`].
pub fn every_binder_needed(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for b in 0..p.blocks.len() {
        let b = BlockId(b as u32);
        let (params, nodes, routes) = (p.params_of(b), p.nodes_of(b), p.routes_of(b));
        // the draws each value depends on
        let mut deps: Vec<HashSet<u32>> = vec![HashSet::new(); params.len()];
        for k in nodes.clone() {
            let mut d = HashSet::new();
            for &v in &p.args[p.args_of(NodeId(k as u32))] {
                d.extend(&deps[v.index()]);
            }
            if p.nodes[k].is_draw() {
                d.insert(k as u32);
            }
            for _ in 0..p.nodes[k].n_outs {
                deps.push(d.clone());
            }
        }
        // the draws each route, or a route below it, reads; children come
        // before their parents
        let mut needed: Vec<HashSet<u32>> = Vec::new();
        for r in routes.clone() {
            let rid = RouteId(r as u32);
            let route = &p.routes[r];
            let mut here = HashSet::new();
            if let Some((hi, lo)) = route.children() {
                here.extend(&needed[hi.index() - routes.start]);
                here.extend(&needed[lo.index() - routes.start]);
            }
            let mut uses = p.outs[p.outs_of(rid)].to_vec();
            if let RouteKind::Split { cond, .. } = route.kind {
                uses.push(cond);
            }
            for v in uses {
                here.extend(&deps[v.index()]);
            }
            let mut binds = p.bound[p.binds_of(rid)].to_vec();
            binds.sort_by(|a, b| b.cmp(a));
            for n in binds {
                if !here.contains(&n.0) {
                    return Err(format!("{rid} binds {n}, which no path through it reads"));
                }
                for &v in &p.args[p.args_of(n)] {
                    here.extend(&deps[v.index()]);
                }
            }
            needed.push(here);
        }
    }
    Ok(())
}

/// Checks that `t` is numbered canonically: a pass with no rule changes
/// nothing.
pub fn numbered_canonically(t: &Tape<Op>) -> Result<(), String> {
    match t.compact_step(Rules::NONE) {
        None => Ok(()),
        Some(renumbered) => Err(format!("not numbered canonically:\n{renumbered}")),
    }
}

/// The postcondition of `rule`: what holds of a tape that `rule` leaves
/// unchanged.
pub fn postcondition(rule: Rule) -> fn(&Tape<Op>) -> Result<(), String> {
    fn pruned(t: &Tape<Op>) -> Result<(), String> {
        every_node_read(t)?;
        every_binder_needed(t)
    }
    match rule {
        Rule::PruneBlocks => every_block_reached,
        Rule::PruneNodes => pruned,
    }
}

/// Checks that `t` is compact, clause by clause of the definition, rather
/// than through [`Tape::compact`]: the postcondition of every rule, and the
/// canonical numbering.
pub fn is_compact(t: &Tape<Op>) -> Result<(), String> {
    for &rule in &Rule::ALL {
        postcondition(rule)(t).map_err(|e| format!("{rule:?}: {e}"))?;
    }
    numbered_canonically(t)
}
