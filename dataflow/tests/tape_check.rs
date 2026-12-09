//! Tests for `Tape::new`: the well-formedness check, clause by clause, on
//! tapes written by hand and on broken variants of them.

mod common;

use base::poly::Boundary;
use common::*;
use dataflow::tape::{Block, BlockId, Node, NodeId, Tape, TapeParts, Value};

/// Asserts that `Tape::new` rejects `parts` with an error containing `what`.
fn rejects(parts: TapeParts<Op>, what: &str) {
    let e = Tape::new(parts).expect_err("the tape should be ill formed");
    assert!(e.contains(what), "expected {what:?} in {e:?}");
}

#[test]
fn accepts_the_corpus() {
    for (name, parts) in fixtures() {
        Tape::new(parts).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The lists of each kind partition their arrays.
mod lists {
    use super::*;

    #[test]
    fn rejects_lists_that_end_before_they_start() {
        let mut parts = program();
        parts.nodes[3].args_end = 5;
        rejects(parts, "n3: its arguments end at 5, before they start at 6");
    }

    #[test]
    fn rejects_lists_that_do_not_cover_their_array() {
        let mut parts = sampled_guard();
        parts.args.push(Value(0));
        rejects(parts, "the arguments end at 2, but there are 3 of them");
    }

    #[test]
    fn rejects_a_split_with_values() {
        let mut parts = sampled_guard();
        parts.routes[2].outs_end = 2;
        parts.routes[3].outs_end = 2;
        parts.routes[4].outs_end = 3;
        parts.outs.push(Value(0));
        rejects(parts, "r2: a split has values");
    }

    #[test]
    fn accepts_empty_lists() {
        // `I → R`: a block with no parameters, a node with no arguments, and
        // a route with no binders
        Tape::new(constant()).unwrap();
    }
}

/// Every block has a route, and every entry is a block.
mod blocks {
    use super::*;

    #[test]
    fn rejects_a_block_without_routes() {
        let mut parts = sampled_guard();
        parts.blocks.push(Block {
            params_end: 2,
            nodes_end: 3,
            routes_end: 5,
        });
        rejects(parts, "b2 has no routes");
    }

    #[test]
    fn rejects_an_entry_to_no_block() {
        let mut parts = sampled_guard();
        parts.entries[1] = BlockId(5);
        rejects(parts, "entry 1: there is no block b5");
    }

    #[test]
    fn accepts_an_unreachable_block() {
        let mut parts = joined();
        parts.entries = vec![BlockId(1), BlockId(1)];
        Tape::new(parts).unwrap();
    }

    #[test]
    fn accepts_entries_that_share_a_block() {
        let tape = Tape::new(shared_entry()).unwrap();
        assert_eq!(tape.dom(), poly(&[&[R], &[R]]));
    }

    #[test]
    fn accepts_the_empty_tape() {
        // `0 → 0`: no entry and no block
        Tape::new(empty()).unwrap();
    }

    #[test]
    fn accepts_a_block_without_nodes() {
        Tape::new(disjunction(true)).unwrap();
    }
}

/// Every argument is defined before its node, of the sort its operation
/// reads, and every node has as many outputs as its operation writes.
mod nodes {
    use super::*;

    #[test]
    fn rejects_forward_argument() {
        let mut parts = sampled_guard();
        parts.args[0] = Value(3); // gt0 reads a later value of its block
        rejects(parts, "n0: argument v3 is not defined before the node");
    }

    #[test]
    fn rejects_an_argument_defined_by_the_node_itself() {
        let mut parts = sampled_guard();
        parts.args[0] = Value(2); // gt0 reads its own output
        rejects(parts, "n0: argument v2 is not defined before the node");
    }

    #[test]
    fn rejects_wrong_argument_sort() {
        let mut parts = sampled_guard();
        parts.args[0] = Value(1); // gt0 reads the distribution `d`
        rejects(
            parts,
            "n0: the arguments have sorts D, but the node reads R",
        );
    }

    #[test]
    fn rejects_a_wrong_number_of_outputs() {
        let mut parts = sampled_guard();
        parts.nodes[0] = Node {
            n_outs: 2,
            ..parts.nodes[0].clone()
        };
        rejects(parts, "n0: n_outs is 2, but the node writes B");
    }

    #[test]
    fn accepts_a_node_without_outputs() {
        Tape::new(ticked_fork()).unwrap();
    }

    #[test]
    fn checks_a_long_block_with_a_late_draw() {
        // 100,000 values depend on a draw made after 50,000 nodes
        let tape = Tape::new(late_draw(50_000)).unwrap();
        assert_eq!(tape.as_parts().nodes.len(), 100_003);
    }
}

/// Splits have earlier children of their block and a boolean condition of
/// it, every route is reachable from its root, and ends carry values of the
/// sorts of their target, an output summand or an earlier block.
mod routes {
    use super::*;

    #[test]
    fn rejects_child_in_another_block() {
        let mut parts = sampled_guard();
        parts.routes[3] = split(1, 1, 2, 4, 0); // r4 belongs to b1
        rejects(parts, "child r4 is not an earlier route of b0");
    }

    #[test]
    fn rejects_a_child_stored_after_its_parent() {
        let mut parts = sampled_guard();
        parts.routes[2] = split(1, 1, 3, 3, 1); // r3 is the parent of r2
        rejects(parts, "r2: child r3 is not an earlier route of b0");
    }

    #[test]
    fn rejects_unreachable_route() {
        let mut parts = sampled_guard();
        // neither split leads to r0 any more
        parts.routes[2] = split(1, 1, 3, 1, 1);
        rejects(parts, "r0 is not reachable from the root of its block");
    }

    #[test]
    fn rejects_non_boolean_condition() {
        let mut parts = sampled_guard();
        parts.routes[3] = split(1, 1, 0, 2, 0); // splits on `x`, a number
        rejects(parts, "r3: condition v0 has sort R, not the boolean sort");
    }

    #[test]
    fn rejects_a_condition_outside_the_block() {
        let mut parts = sampled_guard();
        parts.routes[3] = split(1, 1, 9, 2, 1);
        rejects(parts, "r3: condition: v9 is not a value of b0");
    }

    #[test]
    fn accepts_a_parameter_as_condition() {
        Tape::new(disjunction(true)).unwrap();
    }

    #[test]
    fn rejects_an_end_to_no_output() {
        let mut parts = sampled_guard();
        parts.routes[1] = end(0, 2, 1);
        rejects(parts, "r1: there is no output summand 2");
    }

    #[test]
    fn rejects_end_values_of_the_wrong_sort() {
        let mut parts = sampled_guard();
        parts.outs[0] = Value(2); // a boolean into `R`
        rejects(parts, "r0: the values have sorts B, but output 0 is R");
    }

    #[test]
    fn rejects_jumps_that_go_forward() {
        let mut parts = joined();
        parts.routes[3] = jump(0, 2, 2);
        rejects(parts, "r3: b2 is not a block stored before b1");
    }

    #[test]
    fn rejects_jumps_to_their_own_block() {
        let mut parts = joined();
        parts.routes[3] = jump(0, 1, 2);
        rejects(parts, "r3: b1 is not a block stored before b1");
    }

    #[test]
    fn rejects_jumps_with_values_of_the_wrong_sort() {
        let mut parts = joined();
        parts.routes[4] = jump(0, 0, 2); // no value for b0's parameter
        parts.outs.truncate(2);
        rejects(parts, "r4: the values have sorts I, but b0 reads R");
    }

    #[test]
    fn accepts_a_jump_to_a_block_without_parameters() {
        Tape::new(jump_to_constant()).unwrap();
    }
}

/// Only draws of the block are bound, once per route, and on every path a
/// draw is made at most once, after the draws its arguments depend on, and
/// before any use.
mod binders {
    use super::*;

    #[test]
    fn rejects_binding_a_deterministic_node() {
        let mut parts = sampled_guard();
        parts.bound[0] = NodeId(0);
        rejects(parts, "r2: binds n0, which is not a draw of b0");
    }

    #[test]
    fn rejects_binding_a_draw_of_another_block() {
        let mut parts = sampled_guard();
        parts.routes[4].binds_end = 2;
        parts.bound.push(NodeId(1));
        rejects(parts, "r4: binds n1, which is not a draw of b1");
    }

    #[test]
    fn rejects_a_route_binding_a_draw_twice() {
        let mut parts = sampled_guard();
        parts.bound = vec![NodeId(1), NodeId(1)];
        parts.routes[2] = split(2, 1, 3, 0, 1);
        parts.routes[3] = split(2, 1, 2, 2, 1);
        parts.routes[4] = end(2, 0, 2);
        rejects(parts, "r2 binds n1 twice");
    }

    #[test]
    fn rejects_a_draw_made_twice_on_a_path() {
        // the end r0 draws the sample again, after the split r2 that drew it
        let mut parts = sampled_guard();
        parts.bound = vec![NodeId(1), NodeId(1)];
        parts.routes[0] = end(1, 0, 1);
        parts.routes[1] = end(1, 1, 1);
        parts.routes[2] = split(2, 1, 3, 0, 1);
        parts.routes[3] = split(2, 1, 2, 2, 1);
        parts.routes[4] = end(2, 0, 2);
        rejects(parts, "r0: n1 is drawn twice on a path");
    }

    #[test]
    fn rejects_a_draw_made_before_the_draws_it_reads() {
        // noise(noise(x)), with both draws at the root, the outer one first
        let mut parts = double_noise();
        parts.bound = vec![NodeId(1), NodeId(0)];
        rejects(
            parts,
            "r0: n1 is drawn before a draw its arguments depend on",
        );
    }

    #[test]
    fn accepts_draws_made_after_the_draws_they_read() {
        Tape::new(double_noise()).unwrap();
    }

    #[test]
    fn rejects_use_of_a_draw_never_made() {
        let mut parts = sampled_guard();
        // r2 no longer draws the sample it tests
        parts.bound.clear();
        parts.routes[2] = split(0, 1, 3, 0, 1);
        parts.routes[3] = split(0, 1, 2, 2, 1);
        parts.routes[4] = end(0, 0, 2);
        rejects(parts, "r2: v3 depends on a draw not made on every path");
    }

    #[test]
    fn rejects_use_before_draw() {
        // the sample is bound at the end `r0`, below the split `r2` that
        // reads it
        let mut parts = sampled_guard();
        parts.routes[0] = end(1, 0, 1);
        parts.routes[1] = end(1, 1, 1);
        parts.routes[2] = split(1, 1, 3, 0, 1);
        rejects(parts, "r2: v3 depends on a draw not made on every path");
    }

    #[test]
    fn rejects_a_draw_made_on_only_some_paths_to_its_use() {
        // the end `r3` reads `t`, which only the root's `hi` branch draws
        let mut parts = two_samples();
        parts.outs[1] = Value(3);
        rejects(parts, "r3: v3 depends on a draw not made on every path");
    }

    #[test]
    fn accepts_a_split_on_a_draw_it_binds() {
        // a route makes its draws before it tests
        Tape::new(sampled_split()).unwrap();
    }

    #[test]
    fn accepts_one_draw_bound_on_exclusive_paths() {
        Tape::new(bound_on_both_branches()).unwrap();
    }

    #[test]
    fn accepts_a_route_reached_at_different_depths() {
        Tape::new(reached_at_two_depths()).unwrap();
    }

    #[test]
    fn accepts_an_unbound_unused_draw() {
        let mut parts = sampled_guard();
        // a second sample of `d`, never read nor bound
        parts.nodes.insert(2, node(Op::Sample, 3));
        parts.args.insert(2, Value(1));
        parts.blocks[0].nodes_end = 3;
        parts.blocks[1].nodes_end = 4;
        parts.nodes[3].args_end = 3;
        Tape::new(parts).unwrap();
    }
}

/// Broken arrays, rejected with an error rather than a panic.
mod garbage {
    use super::*;
    use base::poly::Poly;
    use dataflow::tape::{BlockId, NodeId};

    /// `D → B`: draw a sample at the end.
    fn tiny() -> TapeParts<Op> {
        TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 1,
                nodes_end: 1,
                routes_end: 1,
            }],
            params: vec![D],
            nodes: vec![node(Op::Sample, 1)],
            args: vec![Value(0)],
            routes: vec![end(1, 0, 1)],
            bound: vec![NodeId(0)],
            outs: vec![Value(1)],
        }
    }

    #[test]
    fn rejects_garbage_without_panicking() {
        let mut cases: Vec<(&str, TapeParts<Op>)> = Vec::new();
        let mut case = |what, change: &dyn Fn(&mut TapeParts<Op>)| {
            let mut t = tiny();
            change(&mut t);
            cases.push((what, t));
        };
        case("huge argument", &|t| t.args[0] = Value(u32::MAX));
        case("huge argument end", &|t| t.nodes[0].args_end = u32::MAX);
        case("huge block nodes", &|t| t.blocks[0].nodes_end = u32::MAX);
        case("huge block routes", &|t| t.blocks[0].routes_end = u32::MAX);
        case("huge block params", &|t| t.blocks[0].params_end = u32::MAX);
        case("arguments that belong to no node", &|t| {
            t.args.push(Value(0))
        });
        case("values that end before they start", &|t| {
            t.routes.insert(0, end(0, 0, 1));
            t.routes[1].outs_end = 0;
            t.blocks[0].routes_end = 2;
        });
        case("a split with values", &|t| {
            t.routes.push(split(1, 2, 1, 0, 0));
            t.outs.push(Value(1));
            t.blocks[0].routes_end = 2;
        });
        case("huge entry", &|t| t.entries[0] = BlockId(u32::MAX));
        case("huge jump", &|t| t.routes[0] = jump(1, u32::MAX, 1));
        case("jump to itself", &|t| t.routes[0] = jump(1, 0, 1));
        case("huge bound node", &|t| t.bound[0] = NodeId(u32::MAX));
        case("huge binders", &|t| t.routes[0].binds_end = u32::MAX);
        case("huge output", &|t| t.routes[0] = end(1, u32::MAX, 1));
        case("huge value", &|t| t.outs[0] = Value(u32::MAX));
        case("self loop", &|t| {
            t.routes.push(split(1, 1, 1, 0, 1));
            t.blocks[0].routes_end = 2;
        });
        case("huge child", &|t| {
            t.routes.push(split(1, 1, 1, 0, u32::MAX));
            t.blocks[0].routes_end = 2;
        });
        case("bound twice at one route", &|t| {
            t.bound.push(NodeId(0));
            t.routes[0] = end(2, 0, 1);
        });
        case("huge n_outs", &|t| t.nodes[0].n_outs = u32::MAX);
        case("no blocks", &|t| t.blocks.clear());
        case("an empty codomain", &|t| t.cod = Poly::zero());
        for (what, parts) in cases {
            let result = std::panic::catch_unwind(|| Tape::new(parts).map(|_| ()));
            match result {
                Ok(Err(_)) => {}
                Ok(Ok(())) => panic!("{what}: accepted"),
                Err(_) => panic!("{what}: panicked"),
            }
        }
    }
}
