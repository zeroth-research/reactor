//! Tests for the writer: tapes written part by part, the parts it rejects,
//! and rewrites of tapes as copies through a writer.

mod common;

use base::mono::{Boundary, Mono};
use common::*;
use dataflow::tape::{
    Block, BlockId, NodeId, Operation, OutputId, RouteId, Tape, TapeParts, TapeWriter, Target,
    Value,
};
use std::collections::HashMap;

/// A writer of `R → R` whose first block, `b0: R`, is finished, with a node
/// that no route reads, so that the next block starts at `n1`.
fn writer() -> TapeWriter<Op> {
    let mut w = TapeWriter::new(poly(&[&[R]]));
    let mut b = w.block([R]);
    b.node(Op::Lit(1), &[]).unwrap();
    b.end(&[], Target::Output(OutputId(0)), &[Value(0)])
        .unwrap();
    b.finish().unwrap();
    w
}

/// The tape writer.
mod tape_writer {
    use super::*;

    #[test]
    fn writes_the_sampled_guard() -> Result<(), String> {
        let mut w = TapeWriter::new(poly(&[&[R], &[]]));

        // inl (x, d) => if gt0(x) then (let b = sample(d); if b then inl x
        // else inr ()) else inr ()
        let mut b = w.block([R, D]);
        let (x, d) = (b.param(0), b.param(1));
        let gt0 = b.node(Op::Gt0, &[x])?;
        let sample = b.node(Op::Sample, &[d])?;
        let to_r = b.end(&[], Target::Output(OutputId(0)), &[x])?;
        let to_i = b.end(&[], Target::Output(OutputId(1)), &[])?;
        let test = b.split(&[sample.node()], sample.value(0), to_r, to_i)?;
        b.split(&[], gt0.value(0), test, to_i)?;
        let guard = b.finish()?;

        // inr () => inl 0
        let mut b = w.block([]);
        let zero = b.node(Op::Lit(0), &[])?;
        b.end(&[], Target::Output(OutputId(0)), &[zero.value(0)])?;
        let constant = b.finish()?;

        w.entry(guard)?;
        w.entry(constant)?;
        assert_eq!(w.finish()?, Tape::new(sampled_guard())?);
        Ok(())
    }

    #[test]
    fn writes_the_empty_tape() {
        let w = TapeWriter::new(poly(&[]));
        assert_eq!(w.finish().unwrap(), Tape::new(empty()).unwrap());
    }

    #[test]
    fn gives_the_parts_written() {
        let w = writer();
        assert_eq!(w.parts().blocks.len(), 1);
        assert_eq!(w.parts().nodes.len(), 1);
        assert!(w.parts().entries.is_empty());
    }

    #[test]
    fn entry_returns_the_next_summand() {
        let mut w = writer();
        assert_eq!(w.entry(BlockId(0)).unwrap().0, 0);
        assert_eq!(w.entry(BlockId(0)).unwrap().0, 1);
    }

    #[test]
    fn entry_rejects_a_block_not_written() {
        let mut w = writer();
        assert_eq!(
            w.entry(BlockId(1)).unwrap_err(),
            "entry: b1 is not written yet"
        );
    }

    #[test]
    fn checks_the_paths_when_it_finishes() {
        // a sample read where it is not drawn
        let mut w = TapeWriter::new(poly(&[&[B]]));
        let mut b = w.block([D]);
        let sample = b.node(Op::Sample, &[b.param(0)]).unwrap();
        b.end(&[], Target::Output(OutputId(0)), &[sample.value(0)])
            .unwrap();
        let block = b.finish().unwrap();
        w.entry(block).unwrap();
        assert_eq!(
            w.finish().unwrap_err(),
            "r0: v1 depends on a draw not made on every path"
        );
    }

    #[test]
    fn takes_back_an_unfinished_block() {
        let mut w = TapeWriter::new(poly(&[&[R]]));
        {
            let mut b = w.block([R, D]);
            b.node(Op::Gt0, &[Value(0)]).unwrap();
            b.end(&[], Target::Output(OutputId(0)), &[Value(0)])
                .unwrap();
            // dropped
        }
        assert_eq!(w.parts(), TapeWriter::new(poly(&[&[R]])).parts());
        assert_eq!(w.block([R]).id(), BlockId(0));
    }

    #[test]
    fn takes_back_the_last_block() {
        let mut w = writer();
        let before = w.parts().clone();
        // a block with a node and binders, taken back whole
        let mut b = w.block([D]);
        let flip = b.node(Op::Flip, &[]).unwrap();
        let one = b.node(Op::Lit(1), &[]).unwrap();
        let to = b
            .end(&[], Target::Block(BlockId(0)), &[one.value(0)])
            .unwrap();
        b.split(&[flip.node()], flip.value(0), to, to).unwrap();
        let last = b.finish().unwrap();
        assert_eq!(w.pop_block(), Ok(last));
        assert_eq!(w.parts(), &before);
    }

    #[test]
    fn pop_block_rejects_an_empty_tape() {
        let mut w: TapeWriter<Op> = TapeWriter::new(poly(&[&[R]]));
        assert_eq!(w.pop_block().unwrap_err(), "pop_block: there is no block");
    }

    #[test]
    fn pop_block_rejects_an_entry() {
        let mut w = writer();
        w.entry(BlockId(0)).unwrap();
        assert_eq!(w.pop_block().unwrap_err(), "pop_block: b0 is an entry");
    }
}

/// The block writer: one test per part it rejects, each checking that
/// nothing was written.
mod block_writer {
    use super::*;

    #[test]
    fn numbers_values_after_the_parameters() {
        let mut w = writer();
        let mut b = w.block([R, D]);
        assert_eq!(b.id(), BlockId(1));
        assert_eq!(b.params().collect::<Vec<_>>(), values(&[0, 1]));
        let fork = b.node(Op::Fork, &[b.param(0)]).unwrap();
        assert_eq!(fork.node(), NodeId(1));
        assert_eq!(fork.values().collect::<Vec<_>>(), values(&[2, 3]));
        assert_eq!(fork.value(1), Value(3));
    }

    #[test]
    fn knows_the_sort_of_each_value_written() {
        let mut w = writer();
        let mut b = w.block([R, D]);
        let gt0 = b.node(Op::Gt0, &[Value(0)]).unwrap();
        assert_eq!(b.sort(Value(1)), Some(&D));
        assert_eq!(b.sort(gt0.value(0)), Some(&B));
        assert_eq!(b.sort(Value(3)), None);
    }

    #[test]
    #[should_panic(expected = "the block has no parameter 2")]
    fn param_out_of_range_panics() {
        let mut w = writer();
        w.block([R, D]).param(2);
    }

    #[test]
    #[should_panic(expected = "the node has no output 1")]
    fn value_out_of_range_panics() {
        let mut w = writer();
        let mut b = w.block([R]);
        b.node(Op::Gt0, &[Value(0)]).unwrap().value(1);
    }

    #[test]
    fn rejects_an_argument_not_written() {
        let mut w = writer();
        let mut b = w.block([R, D]);
        assert_eq!(
            b.node(Op::Gt0, &[Value(2)]).unwrap_err(),
            "b1: argument 0 of n1 is v2, which is not written yet"
        );
        assert_eq!(b.node(Op::Gt0, &[Value(0)]).unwrap().node(), NodeId(1));
    }

    #[test]
    fn rejects_an_argument_of_the_wrong_sort() {
        let mut w = writer();
        let mut b = w.block([R, D]);
        assert_eq!(
            b.node(Op::Gt0, &[Value(1)]).unwrap_err(),
            "b1: argument 0 of n1 is v1 of sort D, but its operation reads R"
        );
        assert_eq!(b.node(Op::Gt0, &[Value(0)]).unwrap().node(), NodeId(1));
    }

    #[test]
    fn rejects_a_wrong_number_of_arguments() {
        let mut w = writer();
        let mut b = w.block([R, D]);
        assert_eq!(
            b.node(Op::Add, &[Value(0)]).unwrap_err(),
            "b1: n1 has 1 arguments, but its operation reads 2"
        );
        assert_eq!(b.node(Op::Gt0, &[Value(0)]).unwrap().node(), NodeId(1));
    }

    #[test]
    fn rejects_a_condition_not_written() {
        let mut w = writer();
        let mut b = w.block([R]);
        let to = b.end(&[], Target::Output(OutputId(0)), &[Value(0)]);
        let to = to.unwrap();
        assert_eq!(
            b.split(&[], Value(1), to, to).unwrap_err(),
            "b1: the condition of r2 is v1, which is not written yet"
        );
        let gt0 = b.node(Op::Gt0, &[Value(0)]).unwrap();
        assert_eq!(b.split(&[], gt0.value(0), to, to), Ok(RouteId(2)));
    }

    #[test]
    fn rejects_a_condition_that_is_not_a_boolean() {
        let mut w = writer();
        let mut b = w.block([R]);
        let to = b.end(&[], Target::Output(OutputId(0)), &[Value(0)]);
        let to = to.unwrap();
        assert_eq!(
            b.split(&[], Value(0), to, to).unwrap_err(),
            "b1: the condition of r2 is v0 of sort R, not a boolean"
        );
    }

    #[test]
    fn rejects_a_child_not_written() {
        let mut w = writer();
        let mut b = w.block([R]);
        let gt0 = b.node(Op::Gt0, &[Value(0)]).unwrap();
        assert_eq!(
            b.split(&[], gt0.value(0), RouteId(0), RouteId(0))
                .unwrap_err(),
            "b1: r1 continues with r0, which is not a route of the block"
        );
        assert_eq!(
            b.split(&[], gt0.value(0), RouteId(1), RouteId(1))
                .unwrap_err(),
            "b1: r1 continues with r1, which is not a route of the block"
        );
    }

    #[test]
    fn rejects_binding_a_deterministic_node() {
        let mut w = writer();
        let mut b = w.block([R]);
        let gt0 = b.node(Op::Gt0, &[Value(0)]).unwrap();
        assert_eq!(
            b.end(&[gt0.node()], Target::Output(OutputId(0)), &[Value(0)])
                .unwrap_err(),
            "b1: r1 binds n1, which is not a draw"
        );
    }

    #[test]
    fn rejects_binding_a_node_of_another_block() {
        let mut w = writer();
        let mut b = w.block([R]);
        assert_eq!(
            b.end(&[NodeId(0)], Target::Output(OutputId(0)), &[Value(0)])
                .unwrap_err(),
            "b1: r1 binds n0, which is not a node of the block"
        );
    }

    #[test]
    fn rejects_binding_a_draw_twice() {
        let mut w = writer();
        let mut b = w.block([R]);
        let flip = b.node(Op::Flip, &[]).unwrap();
        let draw = flip.node();
        assert_eq!(
            b.end(&[draw, draw], Target::Output(OutputId(0)), &[Value(0)])
                .unwrap_err(),
            "b1: r1 binds n1 twice"
        );
        let bound = b.end(&[draw], Target::Output(OutputId(0)), &[Value(0)]);
        assert_eq!(bound, Ok(RouteId(1)));
    }

    #[test]
    fn rejects_a_value_not_written() {
        let mut w = writer();
        let mut b = w.block([R]);
        assert_eq!(
            b.end(&[], Target::Output(OutputId(0)), &[Value(1)])
                .unwrap_err(),
            "b1: value 0 of r1 is v1, which is not written yet"
        );
    }

    #[test]
    fn rejects_an_output_the_tape_does_not_have() {
        let mut w = writer();
        let mut b = w.block([R]);
        assert_eq!(
            b.end(&[], Target::Output(OutputId(1)), &[]).unwrap_err(),
            "b1: r1 ends in output 1, which the tape does not have"
        );
    }

    #[test]
    fn rejects_a_jump_to_a_block_not_written() {
        let mut w = writer();
        let mut b = w.block([R]);
        assert_eq!(
            b.end(&[], Target::Block(BlockId(1)), &[Value(0)])
                .unwrap_err(),
            "b1: r1 jumps to b1, which is not written before it"
        );
    }

    #[test]
    fn rejects_values_of_the_wrong_sort() {
        let mut w = writer();
        let mut b = w.block([R]);
        let gt0 = b.node(Op::Gt0, &[Value(0)]).unwrap();
        assert_eq!(
            b.end(&[], Target::Block(BlockId(0)), &[gt0.value(0)])
                .unwrap_err(),
            "b1: value 0 of r1 is v1 of sort B, but its target reads R"
        );
    }

    #[test]
    fn rejects_a_wrong_number_of_values() {
        let mut w = writer();
        let mut b = w.block([R]);
        assert_eq!(
            b.end(&[], Target::Output(OutputId(0)), &[]).unwrap_err(),
            "b1: r1 carries 0 values, but its target reads 1"
        );
        let r = b.end(&[], Target::Block(BlockId(0)), &[Value(0)]);
        assert_eq!(r, Ok(RouteId(1)));
    }

    #[test]
    fn finish_rejects_a_block_without_routes() {
        let mut w = writer();
        let b = w.block([R]);
        assert_eq!(b.finish().unwrap_err(), "b1: the block has no routes");
        assert_eq!(w.parts().blocks.len(), 1);
    }

    #[test]
    fn drops_unused_parameters() {
        let mut w = TapeWriter::new(poly(&[&[R]]));
        let mut b = w.block([B, R, D, R]);
        let sum = b.node(Op::Add, &[Value(1), Value(3)]).unwrap();
        b.end(&[], Target::Output(OutputId(0)), &[sum.value(0)])
            .unwrap();
        let (only, kept) = b.finish_without_unused_params().unwrap();
        assert_eq!(kept, vec![false, true, false, true]);
        w.entry(only).unwrap();
        // R ⊗ R → R
        // block b0, entry 0: R ⊗ R
        //   in v0: R, v1: R
        //   n0  v2 = add(v0, v1)
        //   r0  end 0 (v2)
        assert_tape(
            &w.finish().unwrap(),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 1,
                }],
                params: vec![R, R],
                nodes: vec![node(Op::Add, 2)],
                args: values(&[0, 1]),
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[2]),
            },
        );
    }
}

/// `Tape::map_ops`, and rewrites as copies through a writer.
mod map_ops {
    use super::*;

    #[test]
    fn copies_the_corpus_through_a_checked_writer() {
        for (name, parts) in fixtures() {
            let t = Tape::new(parts).unwrap();
            assert_eq!(t.map_ops(|op| op.clone()).unwrap(), t, "{name}");
        }
    }

    #[test]
    fn maps_to_operations_of_the_same_boundary() {
        let t = Tape::new(program()).unwrap();
        let mapped = t
            .map_ops(|op| if op == &Op::Lt { Op::Eq } else { op.clone() })
            .unwrap();
        let lts = |t: &Tape<Op>| t.as_parts().nodes.iter().filter(|n| n.op == Op::Lt).count();
        assert_eq!((lts(&t), lts(&mapped)), (2, 0));
    }

    #[test]
    fn rejects_an_operation_of_another_boundary() {
        let t = Tape::new(program()).unwrap();
        let e = t
            .map_ops(|op| if op == &Op::Lt { Op::Add } else { op.clone() })
            .unwrap_err();
        assert_eq!(e, "b0: the new operation of n0 has another boundary");
    }

    #[test]
    fn rejects_binding_a_node_that_is_no_longer_a_draw() {
        // `I → B`: a flip made at the root, which becomes `false`
        let mut w = TapeWriter::new(poly(&[&[B]]));
        let mut b = w.block([]);
        let flip = b.node(Op::Flip, &[]).unwrap();
        b.end(
            &[flip.node()],
            Target::Output(OutputId(0)),
            &[flip.value(0)],
        )
        .unwrap();
        let block = b.finish().unwrap();
        w.entry(block).unwrap();
        let t = w.finish().unwrap();
        let e = t
            .map_ops(|op| {
                if op == &Op::Flip {
                    Op::False
                } else {
                    op.clone()
                }
            })
            .unwrap_err();
        assert_eq!(e, "b0: r0 binds n0, which is not a draw");
    }

    /// The operations of the tests, with `R` as their boolean sort.
    #[derive(Clone, Debug, PartialEq)]
    struct RealBooleans(Op);

    impl Boundary for RealBooleans {
        type Gen = Sort;

        fn dom(&self) -> Mono<Sort> {
            self.0.dom()
        }

        fn cod(&self) -> Mono<Sort> {
            self.0.cod()
        }
    }

    impl Operation for RealBooleans {
        fn is_deterministic(&self) -> bool {
            self.0.is_deterministic()
        }

        fn boolean() -> Sort {
            R
        }
    }

    #[test]
    fn rejects_another_boolean_sort() {
        let t = Tape::new(sampled_guard()).unwrap();
        let e = t.map_ops(|op| RealBooleans(op.clone())).unwrap_err();
        assert_eq!(e, "b0: the condition of r2 is v3 of sort B, not a boolean");
    }

    /// `t` with every `gt0(x)` written as `0 < x`. One node becomes two, so
    /// the values and nodes after it move: the copy maps the old values,
    /// nodes, routes and blocks to the new ones as it goes.
    fn expand_gt0(t: &Tape<Op>) -> Tape<Op> {
        let mut w = TapeWriter::new(t.as_parts().cod.clone());
        let mut blocks = HashMap::new();
        for block in t.blocks() {
            let mut b = w.block(block.params().iter().copied());
            let mut values: Vec<Value> = b.params().collect();
            let mut nodes = HashMap::new();
            for n in block.nodes() {
                let args: Vec<Value> = n.args().iter().map(|v| values[v.index()]).collect();
                let outs = if n.op() == &Op::Gt0 {
                    let zero = b.node(Op::Lit(0), &[]).unwrap();
                    b.node(Op::Lt, &[zero.value(0), args[0]]).unwrap()
                } else {
                    b.node(n.op().clone(), &args).unwrap()
                };
                nodes.insert(n.id(), outs.node());
                values.extend(outs.values());
            }
            let mut routes = HashMap::new();
            for r in block.routes() {
                let binds: Vec<NodeId> = r.binds().iter().map(|n| nodes[n]).collect();
                let new = match (r.route().children(), r.target()) {
                    (Some((hi, lo)), _) => {
                        let cond = values[r.uses()[0].index()];
                        b.split(&binds, cond, routes[&hi], routes[&lo]).unwrap()
                    }
                    (None, Some(target)) => {
                        let target = match target {
                            Target::Block(old) => Target::Block(blocks[&old]),
                            out => out,
                        };
                        let outs: Vec<Value> = r.uses().iter().map(|v| values[v.index()]).collect();
                        b.end(&binds, target, &outs).unwrap()
                    }
                    (None, None) => unreachable!("a route is a split or an end"),
                };
                routes.insert(r.id(), new);
            }
            blocks.insert(block.id(), b.finish().unwrap());
        }
        for e in &t.as_parts().entries {
            w.entry(blocks[e]).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn a_rewrite_that_adds_nodes_keeps_the_meaning() {
        for (name, parts) in fixtures() {
            let t = Tape::new(parts).unwrap();
            let expanded = expand_gt0(&t);
            let gt0s = t
                .as_parts()
                .nodes
                .iter()
                .filter(|n| n.op == Op::Gt0)
                .count();
            assert_eq!(
                expanded.as_parts().nodes.len(),
                t.as_parts().nodes.len() + gt0s,
                "{name}"
            );
            assert!(expanded.as_parts().nodes.iter().all(|n| n.op != Op::Gt0));
            assert_same_meaning(&t, &expanded);
        }
    }
}
