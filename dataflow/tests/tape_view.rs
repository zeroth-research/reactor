//! Tests for reading tapes: the accessors of `Tape`, and the views of its
//! blocks, nodes and routes.

mod common;

use base::mono;
use base::poly::Boundary;
use common::*;
use dataflow::tape::{BlockId, InputId, NodeId, OutputId, RouteId, Tape, Target, Value};

#[test]
fn views_are_consistent_on_the_corpus() {
    for (name, parts) in fixtures() {
        let t = Tape::new(parts).unwrap();
        props::views_are_consistent(&t).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The accessors of a tape.
mod tape {
    use super::*;

    #[test]
    fn dom_is_the_parameters_of_the_entries() {
        let tape = Tape::new(sampled_guard()).unwrap();
        assert_eq!(tape.dom(), poly(&[&[R, D], &[]]));
        assert_eq!(tape.input(InputId(0)), &[R, D]);
        assert_eq!(tape.input(InputId(1)), &[]);
    }

    #[test]
    fn cod_is_stored() {
        let tape = Tape::new(sampled_guard()).unwrap();
        assert_eq!(tape.cod(), poly(&[&[R], &[]]));
        assert_eq!(tape.output(OutputId(0)), &[R]);
        assert_eq!(tape.output(OutputId(1)), &[]);
    }

    #[test]
    fn the_empty_tape_has_empty_boundaries() {
        let tape = Tape::new(empty()).unwrap();
        assert_eq!(tape.dom(), poly(&[]));
        assert_eq!(tape.cod(), poly(&[]));
        assert_eq!(tape.entries().len(), 0);
        assert_eq!(tape.blocks().len(), 0);
    }

    #[test]
    fn gives_its_parts_back() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let parts = tape.as_parts();
        assert_eq!(parts.nodes_of(BlockId(1)), 2..3);
        assert_eq!(parts.args_of(NodeId(1)), 1..2);
        assert!(parts.nodes[1].is_draw());
        assert!(!parts.nodes[0].is_draw());
        assert_eq!(tape.into_parts(), sampled_guard());
    }

    #[test]
    fn entries_are_in_the_order_of_the_domain() {
        let tape = Tape::new(joined()).unwrap();
        let entries: Vec<BlockId> = tape.entries().map(|b| b.id()).collect();
        assert_eq!(entries, vec![BlockId(1), BlockId(2)]);
        assert_eq!(tape.entry(InputId(1)).id(), BlockId(2));
    }

    #[test]
    fn a_shared_block_is_the_entry_of_each_of_its_summands() {
        let tape = Tape::new(shared_entry()).unwrap();
        let entries: Vec<BlockId> = tape.entries().map(|b| b.id()).collect();
        assert_eq!(entries, vec![BlockId(0), BlockId(0)]);
    }

    #[test]
    fn blocks_are_in_storage_order() {
        let tape = Tape::new(joined()).unwrap();
        let blocks: Vec<BlockId> = tape.blocks().map(|b| b.id()).collect();
        assert_eq!(blocks, vec![BlockId(0), BlockId(1), BlockId(2)]);
    }

    #[test]
    #[should_panic(expected = "no such input summand")]
    fn input_out_of_range_panics() {
        Tape::new(sampled_guard()).unwrap().input(InputId(2));
    }

    #[test]
    #[should_panic(expected = "no such input summand")]
    fn entry_out_of_range_panics() {
        Tape::new(sampled_guard()).unwrap().entry(InputId(2));
    }

    #[test]
    #[should_panic(expected = "no such output summand")]
    fn output_out_of_range_panics() {
        Tape::new(sampled_guard()).unwrap().output(OutputId(2));
    }

    #[test]
    #[should_panic(expected = "no such block")]
    fn block_out_of_range_panics() {
        Tape::new(joined()).unwrap().block(BlockId(3));
    }
}

/// The view of a block, and of the nodes of its diagram.
mod block_ref {
    use super::*;

    #[test]
    fn reads_its_parameters_and_ends_anywhere() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        assert_eq!(entry.id(), BlockId(0));
        assert_eq!(entry.params(), &[R, D]);
        assert_eq!(entry.dom(), poly(&[&[R, D]]));
        assert_eq!(entry.cod(), poly(&[&[R], &[]]));
        assert_eq!(tape.entry(InputId(1)).dom(), poly(&[&[]]));
    }

    #[test]
    fn lists_routes_children_first() {
        let tape = Tape::new(program()).unwrap();
        let block = tape.entry(InputId(0));
        let routes: Vec<RouteId> = block.routes().map(|r| r.id()).collect();
        assert_eq!(routes, (0..7).map(RouteId).collect::<Vec<_>>());
        assert_eq!(block.root().id(), RouteId(6));
    }

    #[test]
    fn numbers_node_outputs_after_the_parameters() {
        let tape = Tape::new(program()).unwrap();
        let block = tape.entry(InputId(0));
        let first: Vec<Value> = block.nodes().map(|n| n.outputs().next().unwrap()).collect();
        assert_eq!(first, (3..16).map(Value).collect::<Vec<_>>());
    }

    #[test]
    fn finds_nodes_by_id() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        let draw = entry.node(NodeId(1));
        assert_eq!(draw.id(), NodeId(1));
        assert_eq!(draw.op(), &Op::Sample);
    }

    #[test]
    fn finds_the_node_that_defines_a_value() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        assert_eq!(entry.definer(Value(3)), Some(entry.node(NodeId(1))));
        assert_eq!(entry.definer(Value(2)), Some(entry.node(NodeId(0))));
        // the second block has no parameters, so its first node defines `v0`
        let second = tape.block(BlockId(1));
        assert_eq!(second.definer(Value(0)), Some(second.node(NodeId(2))));
    }

    #[test]
    fn the_definer_of_a_parameter_is_none() {
        let tape = Tape::new(sampled_guard()).unwrap();
        assert_eq!(tape.entry(InputId(0)).definer(Value(1)), None);
    }

    #[test]
    fn a_node_without_outputs_defines_no_value() {
        let tape = Tape::new(ticked_fork()).unwrap();
        let block = tape.entry(InputId(0));
        let defined = |v| block.definer(Value(v)).map(|n| n.id());
        assert_eq!(defined(1), Some(NodeId(1)));
        assert_eq!(defined(2), Some(NodeId(3)));
        assert_eq!(defined(3), Some(NodeId(3)));
        assert_eq!(block.node(NodeId(2)).outputs().count(), 0);
    }

    #[test]
    fn a_node_lists_its_outputs_in_order() {
        let tape = Tape::new(ticked_fork()).unwrap();
        let outputs: Vec<Value> = tape.block(BlockId(0)).node(NodeId(3)).outputs().collect();
        assert_eq!(outputs, values(&[2, 3]));
    }

    #[test]
    fn a_node_has_the_boundary_of_its_operation() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let draw = tape.entry(InputId(0)).node(NodeId(1));
        assert_eq!(mono::Boundary::dom(&draw), mono(&[D]));
        assert_eq!(mono::Boundary::cod(&draw), mono(&[B]));
        // and, as any product, a sum of one summand
        assert_eq!(draw.dom(), poly(&[&[D]]));
        assert_eq!(draw.cod(), poly(&[&[B]]));
    }

    #[test]
    fn a_node_gives_its_parts() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        let draw = entry.node(NodeId(1));
        assert_eq!(draw.block(), BlockId(0));
        assert_eq!(draw.args(), &[Value(1)]);
        assert_eq!(draw.node(), &tape.as_parts().nodes[1]);
        assert!(draw.is_draw());
        assert!(!entry.node(NodeId(0)).is_draw());
    }

    #[test]
    #[should_panic(expected = "no such node in the block")]
    fn a_node_of_another_block_panics() {
        let tape = Tape::new(sampled_guard()).unwrap();
        tape.block(BlockId(1)).node(NodeId(0));
    }

    #[test]
    #[should_panic(expected = "no such value in the block")]
    fn a_value_out_of_range_panics() {
        let tape = Tape::new(sampled_guard()).unwrap();
        tape.block(BlockId(0)).definer(Value(4));
    }
}

/// The view of a route.
mod route_ref {
    use super::*;

    #[test]
    fn a_split_has_children_and_no_values() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let root = tape.entry(InputId(0)).root();
        let (hi, lo) = root.children().unwrap();
        assert_eq!((hi.id(), lo.id()), (RouteId(2), RouteId(1)));
        assert_eq!(root.outs(), None);
        assert_eq!(root.target(), None);
        assert_eq!(root.jump(), None);
    }

    #[test]
    fn a_split_uses_its_condition() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let (hi, _) = tape.entry(InputId(0)).root().children().unwrap();
        assert_eq!(hi.uses(), &[Value(3)]);
    }

    #[test]
    fn a_route_lists_its_binders() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let root = tape.entry(InputId(0)).root();
        let (hi, _) = root.children().unwrap();
        assert_eq!(hi.binds(), &[NodeId(1)]);
        assert_eq!(root.binds(), &[]);
    }

    #[test]
    fn an_end_has_values_and_no_children() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let end = tape.block(BlockId(0)).routes().next().unwrap();
        assert_eq!(end.outs(), Some(&[Value(0)][..]));
        assert_eq!(end.uses(), &[Value(0)]);
        assert!(end.children().is_none());
        assert_eq!(end.target(), Some(Target::Output(OutputId(0))));
    }

    #[test]
    fn a_split_ends_anywhere_and_an_end_in_its_summand() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let root = tape.entry(InputId(0)).root();
        assert_eq!(root.cod(), poly(&[&[R], &[]]));
        let (hi, _) = root.children().unwrap();
        let (to_r, to_i) = hi.children().unwrap();
        assert_eq!(to_r.dom(), poly(&[&[R, D]]));
        assert_eq!(to_r.cod(), poly(&[&[R]]));
        assert_eq!(to_i.cod(), poly(&[&[]]));
    }

    #[test]
    fn a_jump_may_still_end_anywhere() {
        let tape = Tape::new(joined()).unwrap();
        let root = tape.entry(InputId(0)).root();
        assert_eq!(root.block(), BlockId(1));
        assert_eq!(root.cod(), poly(&[&[R], &[]]));
    }

    #[test]
    fn a_jump_leads_to_its_block() {
        let tape = Tape::new(joined()).unwrap();
        let root = tape.entry(InputId(0)).root();
        assert_eq!(root.target(), Some(Target::Block(BlockId(0))));
        assert_eq!(root.jump(), Some(tape.block(BlockId(0))));
    }

    #[test]
    fn an_end_to_an_output_leads_to_no_block() {
        let tape = Tape::new(joined()).unwrap();
        let (hi, _) = tape.block(BlockId(0)).root().children().unwrap();
        assert_eq!(hi.target(), Some(Target::Output(OutputId(0))));
        assert_eq!(hi.jump(), None);
    }

    #[test]
    fn is_jump_only_for_ends_to_a_block() {
        let tape = Tape::new(joined()).unwrap();
        let jump = tape.entry(InputId(0)).root();
        let split = tape.block(BlockId(0)).root();
        let (to_output, _) = split.children().unwrap();
        assert!(jump.route().is_jump());
        assert!(!split.route().is_jump());
        assert!(!to_output.route().is_jump());
    }
}

/// Views are copied, and compare as parts of one tape.
mod views {
    use super::*;

    #[test]
    fn blocks_of_one_tape_compare_by_id() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        let copy = entry;
        assert_eq!(copy, entry);
        assert_eq!(entry, tape.block(BlockId(0)));
        assert_ne!(entry, tape.block(BlockId(1)));
    }

    #[test]
    fn nodes_of_one_tape_compare_by_id() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let block = tape.block(BlockId(0));
        assert_eq!(block.node(NodeId(0)), block.node(NodeId(0)));
        assert_ne!(block.node(NodeId(0)), block.node(NodeId(1)));
    }

    #[test]
    fn routes_of_one_tape_compare_by_id() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let block = tape.block(BlockId(0));
        assert_eq!(block.root(), block.routes().last().unwrap());
        assert_ne!(block.root(), block.routes().next().unwrap());
    }

    #[test]
    fn views_of_equal_tapes_differ() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let other = tape.clone();
        let (a, b) = (tape.block(BlockId(0)), other.block(BlockId(0)));
        assert_ne!(a, b);
        assert_ne!(a.node(NodeId(0)), b.node(NodeId(0)));
        assert_ne!(a.root(), b.root());
    }

    #[test]
    fn debug_shows_ids() {
        let tape = Tape::new(sampled_guard()).unwrap();
        let entry = tape.entry(InputId(0));
        assert_eq!(format!("{entry:?}"), "BlockRef { id: BlockId(0) }");
        assert_eq!(
            format!("{:?}", entry.node(NodeId(1))),
            "NodeRef { id: NodeId(1), block: BlockId(0) }"
        );
        assert_eq!(
            format!("{:?}", entry.root()),
            "RouteRef { id: RouteId(3), block: BlockId(0) }"
        );
    }
}
