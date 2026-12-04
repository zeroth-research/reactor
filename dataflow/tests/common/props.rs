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

/// The operation and arguments of each node of block `b`.
fn node_keys(p: &TapeParts<Op>, b: BlockId) -> Vec<(Op, Vec<Value>)> {
    p.nodes_of(b)
        .map(|k| {
            let args = p.args[p.args_of(NodeId(k as u32))].to_vec();
            (p.nodes[k].op.clone(), args)
        })
        .collect()
}

/// The kind, binders and values of each route of block `b`, with routes and
/// nodes numbered from the first of the block.
fn route_keys(p: &TapeParts<Op>, b: BlockId) -> Vec<(RouteKind, Vec<u32>, Vec<Value>)> {
    let (nodes, routes) = (p.nodes_of(b), p.routes_of(b));
    let relative = |r: RouteId| RouteId(r.0 - routes.start as u32);
    routes
        .clone()
        .map(|r| {
            let rid = RouteId(r as u32);
            let kind = match p.routes[r].kind {
                RouteKind::Split { cond, hi, lo } => RouteKind::Split {
                    cond,
                    hi: relative(hi),
                    lo: relative(lo),
                },
                end => end,
            };
            let binds = p.bound[p.binds_of(rid)]
                .iter()
                .map(|n| n.0 - nodes.start as u32)
                .collect();
            (kind, binds, p.outs[p.outs_of(rid)].to_vec())
        })
        .collect()
}

/// Checks that no two deterministic nodes of a block of `t` have the same
/// operation and arguments: the postcondition of [`Rule::ShareNodes`].
pub fn no_equal_nodes(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for b in 0..p.blocks.len() {
        let b = BlockId(b as u32);
        let mut seen = HashSet::new();
        for (k, key) in p.nodes_of(b).zip(node_keys(p, b)) {
            if key.0.is_deterministic() && !seen.insert(key) {
                return Err(format!("{} repeats an earlier node", NodeId(k as u32)));
            }
        }
    }
    Ok(())
}

/// Checks that no two routes of a block of `t` have the same kind, binders
/// and values: the postcondition of [`Rule::ShareRoutes`].
pub fn no_equal_routes(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for b in 0..p.blocks.len() {
        let b = BlockId(b as u32);
        let mut seen = HashSet::new();
        for (r, key) in p.routes_of(b).zip(route_keys(p, b)) {
            if !seen.insert(key) {
                return Err(format!("{} repeats an earlier route", RouteId(r as u32)));
            }
        }
    }
    Ok(())
}

/// Checks that no two blocks of `t` have the same parameters, nodes and
/// routes: the postcondition of [`Rule::ShareBlocks`].
pub fn no_equal_blocks(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    let mut seen = HashSet::new();
    for b in 0..p.blocks.len() {
        let b = BlockId(b as u32);
        let n_outs: Vec<u32> = p.nodes[p.nodes_of(b)].iter().map(|n| n.n_outs).collect();
        let key = (
            p.params[p.params_of(b)].to_vec(),
            node_keys(p, b),
            n_outs,
            route_keys(p, b),
        );
        if !seen.insert(key) {
            return Err(format!("{b} repeats an earlier block"));
        }
    }
    Ok(())
}

/// Checks that no split of `t` that binds no draw has the same two
/// children: the postcondition of [`Rule::CollapseSplits`].
pub fn no_split_into_one_route(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for (r, route) in p.routes.iter().enumerate() {
        let rid = RouteId(r as u32);
        if let Some((hi, lo)) = route.children()
            && hi == lo
            && p.binds_of(rid).is_empty()
        {
            return Err(format!("{rid} splits into one route"));
        }
    }
    Ok(())
}

/// Checks that every block of `t` but the entries reads all its parameters,
/// in a node or a route: the postcondition of [`Rule::DropParams`].
pub fn every_parameter_read(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    for (b, entry) in entries(p).into_iter().enumerate() {
        let id = BlockId(b as u32);
        if entry {
            continue;
        }
        let mut read = vec![false; p.params_of(id).len()];
        let args = p
            .nodes_of(id)
            .flat_map(|k| &p.args[p.args_of(NodeId(k as u32))]);
        for v in args.copied().chain(read_by_routes(p, id)) {
            if let Some(param) = read.get_mut(v.index()) {
                *param = true;
            }
        }
        if read.contains(&false) {
            return Err(format!("{id} does not read all its parameters"));
        }
    }
    Ok(())
}

/// Checks that no route of `t` jumps to a block that is not an entry and
/// has no node and a single route: the postcondition of [`Rule::Forward`].
pub fn no_jump_to_a_block_that_passes_values_on(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    let entry = entries(p);
    for b in 0..p.blocks.len() {
        for c in jumps(p, b) {
            let id = BlockId(c as u32);
            if !entry[c] && p.nodes_of(id).is_empty() && p.routes_of(id).len() == 1 {
                return Err(format!("routes jump to {id}, which only passes values on"));
            }
        }
    }
    Ok(())
}

/// Checks that no block of `t` but the entries has a single route jumping
/// to it: the postcondition of [`Rule::Inline`].
pub fn no_single_jump_to_a_block(t: &Tape<Op>) -> Result<(), String> {
    let p = t.as_parts();
    let entry = entries(p);
    let mut preds = vec![0; p.blocks.len()];
    for b in 0..p.blocks.len() {
        for c in jumps(p, b) {
            preds[c] += 1;
        }
    }
    match (0..p.blocks.len()).find(|&b| !entry[b] && preds[b] == 1) {
        Some(b) => Err(format!(
            "{} has a single route jumping to it",
            BlockId(b as u32)
        )),
        None => Ok(()),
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
        Rule::ShareNodes => no_equal_nodes,
        Rule::ShareRoutes => no_equal_routes,
        Rule::ShareBlocks => no_equal_blocks,
        Rule::CollapseSplits => no_split_into_one_route,
        Rule::DropParams => every_parameter_read,
        Rule::Forward => no_jump_to_a_block_that_passes_values_on,
        Rule::Inline => no_single_jump_to_a_block,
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
