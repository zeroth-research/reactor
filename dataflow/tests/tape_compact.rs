//! Tests for compaction: sets of rules, the canonical numbering, each rule
//! on its own, the properties every pass keeps, `Tape::compact`, and the
//! laws it turns into equalities.

mod common;

use common::*;
use dataflow::tape::{Block, BlockId, NodeId, Rule, Rules, Tape, TapeParts, Value};

/// Every selection of rules.
fn selections() -> Vec<Rules> {
    (0..1 << Rule::ALL.len()).map(rules_of_mask).collect()
}

/// `rule` alone.
fn only(rule: Rule) -> Rules {
    Rules::NONE.with(rule)
}

/// The tape after one pass of `rules` over `t`, or `t` itself if the pass
/// changes nothing.
fn pass(t: &Tape<Op>, rules: Rules) -> Tape<Op> {
    t.compact_step(rules).unwrap_or_else(|| t.clone())
}

/// The size of `t`: its number of blocks, routes, nodes and parameters.
fn size(t: &Tape<Op>) -> usize {
    let p = t.as_parts();
    p.blocks.len() + p.routes.len() + p.nodes.len() + p.params.len()
}

/// Asserts that the fixpoint of `rule` alone satisfies its postcondition on
/// every tape of the corpus.
fn assert_postcondition(rule: Rule) {
    for (name, t) in corpus() {
        let fixpoint = t.compact_with(only(rule));
        props::postcondition(rule)(&fixpoint).unwrap_or_else(|e| panic!("{name}: {e}\n{fixpoint}"));
    }
}

/// Sets of rules.
mod rules {
    use super::*;

    #[test]
    fn all_holds_every_rule() {
        assert!(Rule::ALL.iter().all(|&r| Rules::ALL.contains(r)));
    }

    #[test]
    fn none_holds_no_rule() {
        assert!(Rule::ALL.iter().all(|&r| !Rules::NONE.contains(r)));
    }

    #[test]
    fn default_is_all() {
        assert_eq!(Rules::default(), Rules::ALL);
    }

    #[test]
    fn with_adds_one_rule() {
        let prune_blocks = Rules::NONE.with(Rule::PruneBlocks);
        assert!(prune_blocks.contains(Rule::PruneBlocks));
        assert!(!prune_blocks.contains(Rule::PruneNodes));
        assert_eq!(prune_blocks.with(Rule::PruneBlocks), prune_blocks);
    }

    #[test]
    fn without_removes_one_rule() {
        let all_but_one = Rules::ALL.without(Rule::PruneNodes);
        assert!(!all_but_one.contains(Rule::PruneNodes));
        assert!(all_but_one.contains(Rule::PruneBlocks));
        assert_eq!(all_but_one.with(Rule::PruneNodes), Rules::ALL);
    }

    #[test]
    fn collects_from_rules() {
        assert_eq!(Rule::ALL.into_iter().collect::<Rules>(), Rules::ALL);
        assert_eq!(std::iter::empty().collect::<Rules>(), Rules::NONE);
    }

    #[test]
    fn debug_lists_the_rules_in_the_set() {
        assert_eq!(format!("{:?}", Rules::NONE), "{}");
        assert_eq!(format!("{:?}", only(Rule::PruneNodes)), "{PruneNodes}");
        let all = format!("{:?}", Rules::ALL);
        assert!(all.starts_with("{PruneBlocks, PruneNodes"), "{all}");
    }
}

/// The canonical numbering, which every pass writes, whatever its rules.
mod numbering {
    use super::*;

    #[test]
    fn blocks_come_after_the_blocks_they_jump_to() {
        // b0 is stored first, but the entries come in order, each right
        // after the blocks it jumps to
        let parts = TapeParts {
            entries: vec![BlockId(2), BlockId(1)],
            ..joined()
        };
        let t = Tape::new(parts).unwrap();
        // R ⊕ R → R ⊕ I
        // block b0: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   r0  end 0 (v0)
        //   r1  end 1 ()
        //   r2  split v1 ? r0 : r1
        // block b1, entry 0: R
        //   in v0: R
        //   r3  jump b0 (v0)
        // block b2, entry 1: R
        //   in v0: R
        //   n1  v1 = add(v0, v0)
        //   r4  jump b0 (v1)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R], &[]]),
                entries: vec![BlockId(1), BlockId(2)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 1,
                        routes_end: 3,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 1,
                        routes_end: 4,
                    },
                    Block {
                        params_end: 3,
                        nodes_end: 2,
                        routes_end: 5,
                    },
                ],
                params: vec![R, R, R],
                nodes: vec![node(Op::Gt0, 1), node(Op::Add, 3)],
                args: values(&[0, 0, 0]),
                routes: vec![
                    end(0, 0, 1),
                    end(0, 1, 1),
                    split(0, 1, 1, 0, 1),
                    jump(0, 0, 2),
                    jump(0, 0, 3),
                ],
                bound: vec![],
                outs: values(&[0, 0, 1]),
            },
        );
    }

    #[test]
    fn routes_are_in_post_order_from_the_root() {
        let t = Tape::new(program()).unwrap();
        // R ⊗ R ⊗ R → R ⊗ R ⊗ B ⊗ B
        // block b0, entry 0: R ⊗ R ⊗ R
        //   in v0: R, v1: R, v2: R
        //   n0  v3 = 1()
        //   n1  v4 = add(v0, v3)
        //   n2  v5 = eq(v4, v1)
        //   n3  v6 = eq(v4, v2)
        //   n4  v7 = or(v5, v6)
        //   n5  v8 = false()
        //   n6  v9 = 0()
        //   n7  v10 = eq(v9, v1)
        //   n8  v11 = eq(v9, v2)
        //   n9  v12 = or(v10, v11)
        //   n10 v13 = lt(v0, v1)
        //   n11 v14 = lt(v0, v2)
        //   n12 v15 = or(v13, v14)
        //   r0  end 0 (v4, v3, v7, v8)
        //   r1  end 0 (v4, v9, v7, v8)
        //   r2  split v7 ? r0 : r1
        //   r3  end 0 (v9, v3, v12, v8)
        //   r4  end 0 (v9, v9, v12, v8)
        //   r5  split v12 ? r3 : r4
        //   r6  split v15 ? r2 : r5
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R, R, B, B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 3,
                    nodes_end: 13,
                    routes_end: 7,
                }],
                params: vec![R, R, R],
                nodes: vec![
                    node(Op::Lit(1), 0),
                    node(Op::Add, 2),
                    node(Op::Eq, 4),
                    node(Op::Eq, 6),
                    node(Op::Or, 8),
                    node(Op::False, 8),
                    node(Op::Lit(0), 8),
                    node(Op::Eq, 10),
                    node(Op::Eq, 12),
                    node(Op::Or, 14),
                    node(Op::Lt, 16),
                    node(Op::Lt, 18),
                    node(Op::Or, 20),
                ],
                args: values(&[
                    0, 3, 4, 1, 4, 2, 5, 6, 9, 1, 9, 2, 10, 11, 0, 1, 0, 2, 13, 14,
                ]),
                routes: vec![
                    end(0, 0, 4),
                    end(0, 0, 8),
                    split(0, 8, 7, 0, 1),
                    end(0, 0, 12),
                    end(0, 0, 16),
                    split(0, 16, 12, 3, 4),
                    split(0, 16, 15, 2, 5),
                ],
                bound: vec![],
                outs: values(&[4, 3, 7, 8, 4, 9, 7, 8, 9, 3, 12, 8, 9, 9, 12, 8]),
            },
        );
    }

    #[test]
    fn nodes_are_in_the_order_routes_read_them() {
        // the sample is read by the split below the root, which comes first
        let t = Tape::new(sampled_guard()).unwrap();
        // (R ⊗ D) ⊕ I → R ⊕ I
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   n0  v2 = sample(v1)
        //   n1  v3 = gt0(v0)
        //   r0  end 0 (v0)
        //   r1  end 1 ()
        //   r2  bind n0; split v2 ? r0 : r1
        //   r3  split v3 ? r2 : r1
        // block b1, entry 1: I
        //   in (none)
        //   n2  v0 = 0()
        //   r4  end 0 (v0)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R], &[]]),
                entries: vec![BlockId(0), BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 2,
                        nodes_end: 2,
                        routes_end: 4,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 3,
                        routes_end: 5,
                    },
                ],
                params: vec![R, D],
                nodes: vec![node(Op::Sample, 1), node(Op::Gt0, 2), node(Op::Lit(0), 2)],
                args: values(&[1, 0]),
                routes: vec![
                    end(0, 0, 1),
                    end(0, 1, 1),
                    split(1, 1, 2, 0, 1),
                    split(1, 1, 3, 2, 1),
                    end(1, 0, 2),
                ],
                bound: vec![NodeId(0)],
                outs: values(&[0, 0]),
            },
        );
    }

    #[test]
    fn binders_are_sorted_by_node() {
        let t = Tape::new(crossed_draws()).unwrap();
        // D ⊗ D → B ⊗ B
        // block b0, entry 0: D ⊗ D
        //   in v0: D, v1: D
        //   n0  v2 = sample(v1)
        //   n1  v3 = sample(v0)
        //   r0  bind n0, n1; end 0 (v2, v3)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[B, B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 2,
                    routes_end: 1,
                }],
                params: vec![D, D],
                nodes: vec![node(Op::Sample, 1), node(Op::Sample, 2)],
                args: values(&[1, 0]),
                routes: vec![end(2, 0, 2)],
                bound: vec![NodeId(0), NodeId(1)],
                outs: values(&[2, 3]),
            },
        );
    }

    #[test]
    fn a_draw_only_bound_is_numbered_at_its_binder() {
        // `D → R`: a tick of `d`, stored first, that the end binds but does
        // not read
        let parts = TapeParts {
            cod: poly(&[&[R]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 1,
                nodes_end: 2,
                routes_end: 1,
            }],
            params: vec![D],
            nodes: vec![node(Op::Tick, 1), node(Op::Lit(1), 1)],
            args: values(&[0]),
            routes: vec![end(1, 0, 1)],
            bound: vec![NodeId(0)],
            outs: values(&[1]),
        };
        let t = Tape::new(parts).unwrap();
        // D → R
        // block b0, entry 0: D
        //   in v0: D
        //   n0  v1 = 1()
        //   n1  () = tick(v0)
        //   r0  bind n1; end 0 (v1)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 1,
                    nodes_end: 2,
                    routes_end: 1,
                }],
                params: vec![D],
                nodes: vec![node(Op::Lit(1), 0), node(Op::Tick, 1)],
                args: values(&[0]),
                routes: vec![end(1, 0, 1)],
                bound: vec![NodeId(1)],
                outs: values(&[1]),
            },
        );
    }

    #[test]
    fn unreached_parts_come_last_in_storage_order() {
        // `R → R`: a block no entry reaches, stored first, and a node no
        // route reads, stored before the one the end reads
        let parts = TapeParts {
            cod: poly(&[&[R]]),
            entries: vec![BlockId(1)],
            blocks: vec![
                Block {
                    params_end: 1,
                    nodes_end: 0,
                    routes_end: 1,
                },
                Block {
                    params_end: 2,
                    nodes_end: 2,
                    routes_end: 2,
                },
            ],
            params: vec![R, R],
            nodes: vec![node(Op::Lit(1), 0), node(Op::Add, 2)],
            args: values(&[0, 0]),
            routes: vec![end(0, 0, 1), end(0, 0, 2)],
            bound: vec![],
            outs: values(&[0, 2]),
        };
        let t = Tape::new(parts).unwrap();
        // R → R
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = add(v0, v0)
        //   n1  v2 = 1()
        //   r0  end 0 (v1)
        // block b1: R
        //   in v0: R
        //   r1  end 0 (v0)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 2,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 2,
                        routes_end: 2,
                    },
                ],
                params: vec![R, R],
                nodes: vec![node(Op::Add, 2), node(Op::Lit(1), 2)],
                args: values(&[0, 0]),
                routes: vec![end(0, 0, 1), end(0, 0, 2)],
                bound: vec![],
                outs: values(&[1, 0]),
            },
        );
    }

    #[test]
    fn a_canonical_tape_is_left_unchanged() {
        for (name, t) in corpus() {
            for rules in selections() {
                let once = t.compact_step(rules).unwrap_or_else(|| t.clone());
                assert_eq!(
                    once.compact_step(Rules::NONE),
                    None,
                    "{name}, {rules:?}\n{once}"
                );
            }
        }
    }

    #[test]
    fn does_not_depend_on_storage_order() {
        // independent nodes, routes and blocks stored in reverse order, and
        // in their order reversed twice over
        let picks: [fn(usize) -> usize; 2] = [|n| n - 1, |n| n / 2];
        for (name, t) in corpus() {
            let expected = t.compact();
            for (k, pick) in picks.iter().enumerate() {
                let reordered = Tape::new(reorder(t.as_parts(), pick)).unwrap();
                assert_same_meaning(&t, &reordered);
                assert_eq!(
                    reordered.compact(),
                    expected,
                    "{name}, order {k}\n{reordered}"
                );
            }
        }
    }
}

/// `PruneBlocks`: drop the blocks that no entry reaches.
mod prune_blocks {
    use super::*;

    #[test]
    fn drops_blocks_no_entry_reaches() {
        // `inl ; merge`: no entry reaches the second entry block of `merge`
        let t = built_one("inl_then_merge");
        // R → R
        // block b0: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1, entry 0: R
        //   in v0: R
        //   r1  jump b0 (v0)
        // block b2: R
        //   in v0: R
        //   r2  end 0 (v0)
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 2,
                    },
                    Block {
                        params_end: 3,
                        nodes_end: 0,
                        routes_end: 3,
                    },
                ],
                params: vec![R, R, R],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), jump(0, 0, 2), end(0, 0, 3)],
                bound: vec![],
                outs: values(&[0, 0, 0]),
            },
        );
        // R → R
        // block b0: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1, entry 0: R
        //   in v0: R
        //   r1  jump b0 (v0)
        assert_tape(
            &pass(&t, only(Rule::PruneBlocks)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 2,
                    },
                ],
                params: vec![R, R],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), jump(0, 0, 2)],
                bound: vec![],
                outs: values(&[0, 0]),
            },
        );
    }

    #[test]
    fn keeps_blocks_reached_through_jumps() {
        let t = Tape::new(joined()).unwrap();
        assert_eq!(t.compact_step(only(Rule::PruneBlocks)), None);
    }

    #[test]
    fn leaves_every_block_reached() {
        assert_postcondition(Rule::PruneBlocks);
    }
}

/// `PruneNodes`: drop the nodes no route reads, and the binders of the draws
/// among them.
mod prune_nodes {
    use super::*;

    #[test]
    fn drops_unread_nodes() {
        let t = Tape::new(pruned()).unwrap();
        // R ⊗ D → I ⊕ I
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   n0  v2 = gt0(v0)
        //   n1  v3 = sample(v1)
        //   n2  () = tick(v1)
        //   n3  v4 = 1()
        //   n4  v5 = add(v4, v0)
        //   r0  end 0 ()
        //   r1  end 1 ()
        //   r2  bind n1, n2; split v2 ? r0 : r1
        assert_tape(
            &pass(&t, Rules::NONE),
            &TapeParts {
                cod: poly(&[&[], &[]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 5,
                    routes_end: 3,
                }],
                params: vec![R, D],
                nodes: vec![
                    node(Op::Gt0, 1),
                    node(Op::Sample, 2),
                    node(Op::Tick, 3),
                    node(Op::Lit(1), 3),
                    node(Op::Add, 5),
                ],
                args: values(&[0, 1, 1, 4, 0]),
                routes: vec![end(0, 0, 0), end(0, 1, 0), split(2, 0, 2, 0, 1)],
                bound: vec![NodeId(1), NodeId(2)],
                outs: vec![],
            },
        );
        // R ⊗ D → I ⊕ I
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   n0  v2 = gt0(v0)
        //   r0  end 0 ()
        //   r1  end 1 ()
        //   r2  split v2 ? r0 : r1
        assert_tape(
            &pass(&t, only(Rule::PruneNodes)),
            &TapeParts {
                cod: poly(&[&[], &[]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 3,
                }],
                params: vec![R, D],
                nodes: vec![node(Op::Gt0, 1)],
                args: values(&[0]),
                routes: vec![end(0, 0, 0), end(0, 1, 0), split(0, 0, 2, 0, 1)],
                bound: vec![],
                outs: vec![],
            },
        );
    }

    #[test]
    fn keeps_nodes_read_through_other_nodes() {
        let t = Tape::new(program()).unwrap();
        let pruned = t.compact_with(only(Rule::PruneNodes));
        assert_eq!(pruned.as_parts().nodes.len(), t.as_parts().nodes.len());
    }

    #[test]
    fn keeps_draws_that_routes_read() {
        let t = Tape::new(two_samples()).unwrap();
        let pruned = t.compact_with(only(Rule::PruneNodes));
        assert_eq!(pruned, t.compact_with(Rules::NONE));
    }

    #[test]
    fn drops_binders_off_the_paths_that_read_the_draw() {
        // the end `r0` reads the draw, but no path through the split `r3`,
        // which binds it too, does
        let t = Tape::new(bound_on_two_paths()).unwrap();
        // B ⊗ D → B
        // block b0, entry 0: B ⊗ D
        //   in v0: B, v1: D
        //   n0  v2 = sample(v1)
        //   r0  bind n0; end 0 (v2)
        //   r1  end 0 (v0)
        //   r2  end 0 (v0)
        //   r3  split v0 ? r1 : r2
        //   r4  split v0 ? r0 : r3
        assert_tape(
            &pass(&t, only(Rule::PruneNodes)),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 5,
                }],
                params: vec![B, D],
                nodes: vec![node(Op::Sample, 1)],
                args: values(&[1]),
                routes: vec![
                    end(1, 0, 1),
                    end(1, 0, 2),
                    end(1, 0, 3),
                    split(1, 3, 0, 1, 2),
                    split(1, 3, 0, 0, 3),
                ],
                bound: vec![NodeId(0)],
                outs: values(&[2, 0, 0]),
            },
        );
    }

    #[test]
    fn leaves_every_node_read_and_every_binder_needed() {
        assert_postcondition(Rule::PruneNodes);
    }
}

/// `ShareNodes`: keep one deterministic node per operation and arguments in
/// a block.
mod share_nodes {
    use super::*;

    #[test]
    fn keeps_one_node_per_operation_and_arguments() {
        let t = Tape::new(repeated()).unwrap();
        // R ⊗ D → R ⊗ B ⊗ R ⊗ B ⊗ B ⊗ B
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   n0  v2 = add(v0, v0)
        //   n1  v3 = gt0(v0)
        //   n2  v4 = sample(v1)
        //   n3  v5 = sample(v1)
        //   r0  bind n2, n3; end 0 (v2, v3, v2, v3, v4, v5)
        assert_tape(
            &pass(&t, only(Rule::ShareNodes)),
            &TapeParts {
                cod: poly(&[&[R, B, R, B, B, B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 4,
                    routes_end: 1,
                }],
                params: vec![R, D],
                nodes: vec![
                    node(Op::Add, 2),
                    node(Op::Gt0, 3),
                    node(Op::Sample, 4),
                    node(Op::Sample, 5),
                ],
                args: values(&[0, 0, 0, 1, 1]),
                routes: vec![end(2, 0, 6)],
                bound: vec![NodeId(2), NodeId(3)],
                outs: values(&[2, 3, 2, 3, 4, 5]),
            },
        );
    }

    #[test]
    fn never_shares_draws() {
        let t = Tape::new(two_samples()).unwrap();
        let shared = t.compact_with(only(Rule::ShareNodes));
        assert_eq!(shared.as_parts().nodes.len(), 2);
    }

    #[test]
    fn keeps_nodes_whose_arguments_differ_in_order() {
        // `R ⊗ R → B ⊗ B`: `x < y` and `y < x`
        let parts = TapeParts {
            cod: poly(&[&[B, B]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 2,
                routes_end: 1,
            }],
            params: vec![R, R],
            nodes: vec![node(Op::Lt, 2), node(Op::Lt, 4)],
            args: values(&[0, 1, 1, 0]),
            routes: vec![end(0, 0, 2)],
            bound: vec![],
            outs: values(&[2, 3]),
        };
        let t = Tape::new(parts).unwrap();
        assert_eq!(
            t.compact_with(only(Rule::ShareNodes))
                .as_parts()
                .nodes
                .len(),
            2
        );
    }

    #[test]
    fn does_not_share_across_blocks() {
        // `case ; (gt0 ⊕ gt0) ; merge` computes `gt0` in two blocks
        let t = built_one("same_after_case");
        let shared = t.compact_with(only(Rule::ShareNodes));
        assert_eq!(shared.as_parts().nodes.len(), 2);
    }

    #[test]
    fn leaves_no_equal_nodes() {
        assert_postcondition(Rule::ShareNodes);
    }
}

/// `ShareRoutes`: keep one route per kind, binders and values in a block.
mod share_routes {
    use super::*;

    #[test]
    fn keeps_one_route_per_kind_binders_and_values() {
        let t = Tape::new(same_branches(false)).unwrap();
        // R ⊗ B → R
        // block b0, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   r0  end 0 (v0)
        //   r1  split v1 ? r0 : r0
        assert_tape(
            &pass(&t, only(Rule::ShareRoutes)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 0,
                    routes_end: 2,
                }],
                params: vec![R, B],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), split(0, 1, 1, 0, 0)],
                bound: vec![],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn keeps_routes_whose_binders_differ() {
        // `D ⊗ B → I`: two ends, one of which ticks `d`
        let parts = TapeParts {
            cod: poly(&[&[]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 1,
                routes_end: 3,
            }],
            params: vec![D, B],
            nodes: vec![node(Op::Tick, 1)],
            args: values(&[0]),
            routes: vec![end(1, 0, 0), end(1, 0, 0), split(1, 0, 1, 0, 1)],
            bound: vec![NodeId(0)],
            outs: vec![],
        };
        let t = Tape::new(parts).unwrap();
        assert_eq!(
            t.compact_with(only(Rule::ShareRoutes))
                .as_parts()
                .routes
                .len(),
            3
        );
    }

    #[test]
    fn leaves_no_equal_routes() {
        assert_postcondition(Rule::ShareRoutes);
    }
}

/// `ShareBlocks`: keep one block per parameters, nodes and routes.
mod share_blocks {
    use super::*;

    #[test]
    fn keeps_one_block_per_structure() {
        // the two entries of `merge` are equal, and then the two copies of
        // `gt0` that jump to them
        let t = built_one("same_after_case");
        // R ⊗ B → B
        // block b0: B
        //   in v0: B
        //   r0  end 0 (v0)
        // block b1: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   r1  jump b0 (v1)
        // block b2, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   r2  jump b1 (v0)
        //   r3  jump b1 (v0)
        //   r4  split v1 ? r2 : r3
        assert_tape(
            &pass(&t, only(Rule::ShareBlocks)),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(2)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 1,
                        routes_end: 2,
                    },
                    Block {
                        params_end: 4,
                        nodes_end: 1,
                        routes_end: 5,
                    },
                ],
                params: vec![B, R, R, B],
                nodes: vec![node(Op::Gt0, 1)],
                args: values(&[0]),
                routes: vec![
                    end(0, 0, 1),
                    jump(0, 0, 2),
                    jump(0, 1, 3),
                    jump(0, 1, 4),
                    split(0, 4, 1, 2, 3),
                ],
                bound: vec![],
                outs: values(&[0, 1, 0, 0]),
            },
        );
    }

    #[test]
    fn shares_equal_entry_blocks() {
        // `merge : R ⊕ B ⊕ R ⊕ B → R ⊕ B`: entries 0 and 2 are equal, and so
        // are entries 1 and 3
        let t = built_one("merge");
        // R ⊕ B ⊕ R ⊕ B → R ⊕ B
        // block b0, entries 0, 2: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1, entries 1, 3: B
        //   in v0: B
        //   r1  end 1 (v0)
        assert_tape(
            &pass(&t, only(Rule::ShareBlocks)),
            &TapeParts {
                cod: poly(&[&[R], &[B]]),
                entries: vec![BlockId(0), BlockId(1), BlockId(0), BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 2,
                    },
                ],
                params: vec![R, B],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), end(0, 1, 2)],
                bound: vec![],
                outs: values(&[0, 0]),
            },
        );
    }

    #[test]
    fn leaves_no_equal_blocks() {
        assert_postcondition(Rule::ShareBlocks);
    }
}

/// `CollapseSplits`: replace a split whose children are one route by that
/// route, unless it binds a draw that route may read.
mod collapse_splits {
    use super::*;

    #[test]
    fn replaces_a_split_by_its_only_child() {
        let t = Tape::new(split_into_one_route()).unwrap();
        // R ⊗ B → R
        // block b0, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   r0  end 0 (v0)
        assert_tape(
            &pass(&t, only(Rule::CollapseSplits)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 0,
                    routes_end: 1,
                }],
                params: vec![R, B],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn needs_the_children_shared() {
        // without sharing routes, the children of the split are two routes
        let t = Tape::new(same_branches(false)).unwrap();
        assert_eq!(t.compact_step(only(Rule::CollapseSplits)), None);
        let rules = only(Rule::ShareRoutes).with(Rule::CollapseSplits);
        assert_eq!(t.compact_with(rules).as_parts().routes.len(), 1);
    }

    #[test]
    fn keeps_a_split_that_binds_a_draw() {
        let t = Tape::new(same_branches(true)).unwrap();
        let rules = only(Rule::ShareRoutes).with(Rule::CollapseSplits);
        // R ⊗ D → R
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   n0  v2 = sample(v1)
        //   r0  end 0 (v0)
        //   r1  bind n0; split v2 ? r0 : r0
        assert_tape(
            &t.compact_with(rules),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 2,
                }],
                params: vec![R, D],
                nodes: vec![node(Op::Sample, 1)],
                args: values(&[1]),
                routes: vec![end(0, 0, 1), split(1, 1, 2, 0, 0)],
                bound: vec![NodeId(0)],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn keeps_a_split_whose_child_reads_its_draw() {
        // `D ⊗ B → B`: a split on `c` draws the sample its only child ends
        // with
        let parts = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 1,
                routes_end: 2,
            }],
            params: vec![D, B],
            nodes: vec![node(Op::Sample, 1)],
            args: values(&[0]),
            routes: vec![end(0, 0, 1), split(1, 1, 1, 0, 0)],
            bound: vec![NodeId(0)],
            outs: values(&[2]),
        };
        let t = Tape::new(parts).unwrap();
        let rules = only(Rule::PruneNodes).with(Rule::CollapseSplits);
        assert_eq!(t.compact_step(rules), None);
    }

    #[test]
    fn drops_a_split_and_the_draw_only_its_condition_reads() {
        let t = Tape::new(same_branches(true)).unwrap();
        let rules = only(Rule::PruneNodes)
            .with(Rule::ShareRoutes)
            .with(Rule::CollapseSplits);
        // R ⊗ D → R
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   r0  end 0 (v0)
        assert_tape(
            &t.compact_with(rules),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 0,
                    routes_end: 1,
                }],
                params: vec![R, D],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn drops_a_draw_only_collapsed_splits_read() {
        // once the routes are shared, the inner split goes, and nothing
        // reads the sample any more
        let t = Tape::new(guarded_by_unused_sample()).unwrap();
        let rules = only(Rule::PruneNodes)
            .with(Rule::ShareRoutes)
            .with(Rule::CollapseSplits);
        let once = t.compact_step(rules).unwrap();
        // R ⊗ D ⊗ B → R
        // block b0, entry 0: R ⊗ D ⊗ B
        //   in v0: R, v1: D, v2: B
        //   r0  end 0 (v0)
        assert_tape(
            &once,
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 3,
                    nodes_end: 0,
                    routes_end: 1,
                }],
                params: vec![R, D, B],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[0]),
            },
        );
        assert_eq!(once.compact_step(rules), None);
    }

    #[test]
    fn collapses_a_split_whose_draw_only_another_path_reads() {
        // the end `r0` reads the draw, but no path through the split `r3`,
        // which binds it too, does
        let t = Tape::new(bound_on_two_paths()).unwrap();
        let rules = only(Rule::PruneNodes)
            .with(Rule::ShareRoutes)
            .with(Rule::CollapseSplits);
        // B ⊗ D → B
        // block b0, entry 0: B ⊗ D
        //   in v0: B, v1: D
        //   n0  v2 = sample(v1)
        //   r0  bind n0; end 0 (v2)
        //   r1  end 0 (v0)
        //   r2  split v0 ? r0 : r1
        assert_tape(
            &pass(&t, rules),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 3,
                }],
                params: vec![B, D],
                nodes: vec![node(Op::Sample, 1)],
                args: values(&[1]),
                routes: vec![end(1, 0, 1), end(1, 0, 2), split(1, 2, 0, 0, 1)],
                bound: vec![NodeId(0)],
                outs: values(&[2, 0]),
            },
        );
    }

    #[test]
    fn leaves_no_split_into_one_route() {
        assert_postcondition(Rule::CollapseSplits);
    }
}

/// `DropParams`: drop the parameters a block reads nowhere, and the values
/// jumps carry for them, except on entry blocks.
mod drop_params {
    use super::*;
    use dataflow::tape::InputId;

    #[test]
    fn drops_unread_parameters_and_their_values() {
        // the jump to b0 no longer carries `gt0(x)`, which is left unread
        let t = Tape::new(discarded()).unwrap();
        // R → R
        // block b0: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1: R ⊗ R
        //   in v0: R, v1: R
        //   n0  v2 = gt0(v1)
        //   r1  jump b0 (v0)
        // block b2, entry 0: R
        //   in v0: R
        //   r2  jump b1 (v0, v0)
        assert_tape(
            &pass(&t, only(Rule::DropParams)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(2)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 3,
                        nodes_end: 1,
                        routes_end: 2,
                    },
                    Block {
                        params_end: 4,
                        nodes_end: 1,
                        routes_end: 3,
                    },
                ],
                params: vec![R, R, R, R],
                nodes: vec![node(Op::Gt0, 1)],
                args: values(&[1]),
                routes: vec![end(0, 0, 1), jump(0, 0, 2), jump(0, 1, 4)],
                bound: vec![],
                outs: values(&[0, 0, 0, 0]),
            },
        );
    }

    #[test]
    fn prunes_the_nodes_that_only_computed_dropped_values() {
        // with unread nodes pruned, b1 no longer reads its second parameter
        let t = Tape::new(discarded()).unwrap();
        let rules = only(Rule::DropParams).with(Rule::PruneNodes);
        // R → R
        // block b0: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1: R
        //   in v0: R
        //   r1  jump b0 (v0)
        // block b2, entry 0: R
        //   in v0: R
        //   r2  jump b1 (v0)
        assert_tape(
            &pass(&t, rules),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(2)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 2,
                    },
                    Block {
                        params_end: 3,
                        nodes_end: 0,
                        routes_end: 3,
                    },
                ],
                params: vec![R, R, R],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), jump(0, 0, 2), jump(0, 1, 3)],
                bound: vec![],
                outs: values(&[0, 0, 0]),
            },
        );
    }

    #[test]
    fn keeps_the_parameters_of_entries() {
        // `R ⊗ D → I ⊕ I`: the entry reads its distribution nowhere
        let t = Tape::new(pruned()).unwrap();
        let dropped = t.compact_with(only(Rule::DropParams).with(Rule::PruneNodes));
        assert_eq!(dropped.entry(InputId(0)).params(), &[R, D]);
    }

    #[test]
    fn drops_a_parameter_along_a_long_chain() {
        // a chain of 100,000 blocks of `B ⊗ R`, each negating the boolean
        // and passing the real on to the block before it, which reads it
        // nowhere: every block but the entry drops a parameter, each in
        // time of its own size
        //
        //   block bk: B ⊗ R
        //     n   v2 = not(v0)
        //     r   jump b(k - 1) (v2, v1)
        let n = 100_000u32;
        let chain = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(n - 1)],
            blocks: (0..n)
                .map(|k| Block {
                    params_end: 2 * (k + 1),
                    nodes_end: k,
                    routes_end: k + 1,
                })
                .collect(),
            params: (0..n).flat_map(|_| [B, R]).collect(),
            nodes: (1..n).map(|k| node(Op::Not, k)).collect(),
            args: vec![Value(0); n as usize - 1],
            routes: std::iter::once(end(0, 0, 1))
                .chain((1..n).map(|k| jump(0, k - 1, 1 + 2 * k)))
                .collect(),
            bound: vec![],
            outs: std::iter::once(Value(0))
                .chain((1..n).flat_map(|_| values(&[2, 1])))
                .collect(),
        };
        let chain = Tape::new(chain).unwrap();
        let dropped = chain.compact_with(only(Rule::DropParams));
        let n = n as usize;
        assert_eq!(sizes(&dropped), [n, n + 1, n - 1, n - 1, n, 0]);
    }

    #[test]
    fn leaves_every_parameter_read() {
        assert_postcondition(Rule::DropParams);
    }
}

/// `Forward`: send a jump to a block with no node and a single end where
/// that end goes, and drop the block, except entry blocks.
mod forward {
    use super::*;

    #[test]
    fn sends_jumps_past_blocks_that_pass_values_on() {
        // `swap ; swap` is the identity: each entry ends where it starts
        let t = built_one("swap_twice");
        // R ⊕ B ⊕ I → R ⊕ B ⊕ I
        // block b0, entry 0: R
        //   in v0: R
        //   r0  end 0 (v0)
        // block b1, entry 1: B
        //   in v0: B
        //   r1  end 1 (v0)
        // block b2, entry 2: I
        //   in (none)
        //   r2  end 2 ()
        assert_tape(
            &pass(&t, only(Rule::Forward)),
            &TapeParts {
                cod: poly(&[&[R], &[B], &[]]),
                entries: vec![BlockId(0), BlockId(1), BlockId(2)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 0,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 2,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 0,
                        routes_end: 3,
                    },
                ],
                params: vec![R, B],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1), end(0, 1, 2), end(0, 2, 2)],
                bound: vec![],
                outs: values(&[0, 0]),
            },
        );
    }

    #[test]
    fn drops_the_blocks_of_a_merge() {
        // both branches end in output 0
        let t = built_one("merge_after_sum");
        // R ⊕ B → B
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   r0  end 0 (v1)
        // block b1, entry 1: B
        //   in v0: B
        //   n1  v1 = not(v0)
        //   r1  end 0 (v1)
        assert_tape(
            &pass(&t, only(Rule::Forward)),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(0), BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 1,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 2,
                        routes_end: 2,
                    },
                ],
                params: vec![R, B],
                nodes: vec![node(Op::Gt0, 1), node(Op::Not, 2)],
                args: values(&[0, 0]),
                routes: vec![end(0, 0, 1), end(0, 0, 2)],
                bound: vec![],
                outs: values(&[1, 1]),
            },
        );
    }

    #[test]
    fn through_a_copy_lengthens_the_values_of_ends() {
        // the jump from the entry carries the copy
        let t = built_one("copy_then_add");
        // R → R
        // block b0: R ⊗ R
        //   in v0: R, v1: R
        //   n0  v2 = add(v0, v1)
        //   r0  end 0 (v2)
        // block b1, entry 0: R
        //   in v0: R
        //   r1  jump b0 (v0, v0)
        assert_tape(
            &pass(&t, only(Rule::Forward)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 2,
                        nodes_end: 1,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 3,
                        nodes_end: 1,
                        routes_end: 2,
                    },
                ],
                params: vec![R, R, R],
                nodes: vec![node(Op::Add, 2)],
                args: values(&[0, 1]),
                routes: vec![end(0, 0, 1), jump(0, 0, 3)],
                bound: vec![],
                outs: values(&[2, 0, 0]),
            },
        );
    }

    #[test]
    fn resolves_a_chain_in_one_pass() {
        let t = built_one("ids");
        let once = t.compact_step(only(Rule::Forward)).unwrap();
        // R → R
        // block b0, entry 0: R
        //   in v0: R
        //   r0  end 0 (v0)
        assert_tape(
            &once,
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 1,
                    nodes_end: 0,
                    routes_end: 1,
                }],
                params: vec![R],
                nodes: vec![],
                args: vec![],
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn keeps_blocks_with_nodes() {
        let t = built_one("sequence");
        assert_eq!(t.compact_step(only(Rule::Forward)), None);
    }

    #[test]
    fn keeps_entry_blocks() {
        // entry 1 only passes its boolean on, and entry 0 jumps to it
        let t = Tape::new(jump_to_entry()).unwrap();
        assert_eq!(t.compact_step(only(Rule::Forward)), None);
    }

    #[test]
    fn leaves_no_jump_to_a_block_that_passes_values_on() {
        assert_postcondition(Rule::Forward);
    }
}

/// `Inline`: splice a block that a single route jumps to into the block of
/// that route, except entry blocks.
mod inline {
    use super::*;
    use dataflow::tape::Builder;

    #[test]
    fn splices_a_block_one_route_jumps_to() {
        let t = built_one("sequence");
        // R → B
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   n1  v2 = not(v1)
        //   r0  end 0 (v2)
        assert_tape(
            &pass(&t, only(Rule::Inline)),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 1,
                    nodes_end: 2,
                    routes_end: 1,
                }],
                params: vec![R],
                nodes: vec![node(Op::Gt0, 1), node(Op::Not, 2)],
                args: values(&[0, 1]),
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[2]),
            },
        );
    }

    #[test]
    fn takes_the_values_of_the_jump_as_parameters() {
        let t = built_one("copy_then_add");
        // R → R
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = add(v0, v0)
        //   r0  end 0 (v1)
        assert_tape(
            &pass(&t, only(Rule::Inline)),
            &TapeParts {
                cod: poly(&[&[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 1,
                    nodes_end: 1,
                    routes_end: 1,
                }],
                params: vec![R],
                nodes: vec![node(Op::Add, 2)],
                args: values(&[0, 0]),
                routes: vec![end(0, 0, 1)],
                bound: vec![],
                outs: values(&[1]),
            },
        );
    }

    #[test]
    fn binds_the_draws_of_the_spliced_root() {
        // each `flip` is bound by the jump to the `case` on it, then by the
        // split that the jump becomes
        let t = built_one("tensor_of_branches");
        // R → R ⊕ R ⊕ R ⊕ R
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = flip()
        //   n1  v2 = flip()
        //   n2  v3 = gt0(v0)
        //   r0  end 0 (v0)
        //   r1  end 1 (v0)
        //   r2  bind n0; split v1 ? r0 : r1
        //   r3  end 2 (v0)
        //   r4  end 3 (v0)
        //   r5  bind n1; split v2 ? r3 : r4
        //   r6  split v3 ? r2 : r5
        assert_tape(
            &pass(&t, only(Rule::Inline)),
            &TapeParts {
                cod: poly(&[&[R], &[R], &[R], &[R]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 1,
                    nodes_end: 3,
                    routes_end: 7,
                }],
                params: vec![R],
                nodes: vec![node(Op::Flip, 0), node(Op::Flip, 0), node(Op::Gt0, 1)],
                args: values(&[0]),
                routes: vec![
                    end(0, 0, 1),
                    end(0, 1, 2),
                    split(1, 2, 1, 0, 1),
                    end(1, 2, 3),
                    end(1, 3, 4),
                    split(2, 4, 2, 3, 4),
                    split(2, 4, 3, 2, 5),
                ],
                bound: vec![NodeId(0), NodeId(1)],
                outs: values(&[0, 0, 0, 0]),
            },
        );
    }

    #[test]
    fn keeps_a_block_two_routes_jump_to() {
        // the block of `flip` is jumped to from both entries of `merge`
        let t = built_one("case_then_merge");
        // R → B
        // block b0: I
        //   in (none)
        //   n0  v0 = flip()
        //   r0  bind n0; end 0 (v0)
        // block b1, entry 0: R
        //   in v0: R
        //   n1  v1 = gt0(v0)
        //   r1  jump b0 ()
        //   r2  jump b0 ()
        //   r3  split v1 ? r1 : r2
        assert_tape(
            &pass(&t, only(Rule::Inline)),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 0,
                        nodes_end: 1,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 1,
                        nodes_end: 2,
                        routes_end: 4,
                    },
                ],
                params: vec![R],
                nodes: vec![node(Op::Flip, 0), node(Op::Gt0, 1)],
                args: values(&[0]),
                routes: vec![
                    end(1, 0, 1),
                    jump(1, 0, 1),
                    jump(1, 0, 1),
                    split(1, 1, 1, 1, 2),
                ],
                bound: vec![NodeId(0)],
                outs: values(&[0]),
            },
        );
    }

    #[test]
    fn keeps_entry_blocks() {
        // b0 is an entry, so the jump to it stays though it is the only one
        let t = Tape::new(jump_to_entry()).unwrap();
        assert_eq!(t.compact_step(only(Rule::Inline)), None);
    }

    #[test]
    fn splices_a_chain_in_one_pass() {
        let mut b: Builder<Op> = Builder::new();
        let not = b.lift(Op::Not);
        let chain = b.seq([not, not, not, not]).unwrap();
        let t = b.build(chain);
        let once = t.compact_step(only(Rule::Inline)).unwrap();
        assert_eq!(sizes(&once), [1, 1, 4, 4, 1, 0]);
        assert_eq!(once.compact_step(only(Rule::Inline)), None);
    }

    #[test]
    fn splices_a_long_chain_of_blocks() {
        // a chain of 100,000 blocks, each jumping to the next, into its
        // entry block, in one pass and without deep recursion
        let mut b: Builder<Op> = Builder::new();
        let not = b.lift(Op::Not);
        let mut acc = b.id(poly(&[&[B]]));
        for _ in 0..100_000 {
            acc = b.compose(acc, not).unwrap();
        }
        let chain = b.build(acc);
        let inlined = chain.compact_with(only(Rule::Inline));
        assert_eq!(sizes(&inlined), [1, 1, 100_000, 100_000, 1, 0]);
    }

    #[test]
    fn leaves_no_single_jump_to_a_block() {
        assert_postcondition(Rule::Inline);
    }
}

/// What every pass keeps, over every selection of rules and every tape of
/// the corpus.
mod passes {
    use super::*;

    /// Applies `check` to the output of one pass and of the fixpoint of
    /// every selection of rules on every tape of the corpus.
    fn for_every_pass(check: impl Fn(&Tape<Op>, &Tape<Op>) -> Result<(), String>) {
        for (name, t) in corpus() {
            for rules in selections() {
                let once = t.compact_step(rules).unwrap_or_else(|| t.clone());
                let fixpoint = t.compact_with(rules);
                for (what, out) in [("one pass", once), ("fixpoint", fixpoint)] {
                    check(&t, &out)
                        .unwrap_or_else(|e| panic!("{name}, {what} of {rules:?}: {e}\n{t}\n{out}"));
                }
            }
        }
    }

    #[test]
    fn keep_well_formedness() {
        for_every_pass(|_, out| Tape::new(out.as_parts().clone()).map(|_| ()));
    }

    #[test]
    fn keep_meaning() {
        for_every_pass(|t, out| {
            assert_same_meaning(t, out);
            Ok(())
        });
    }

    #[test]
    fn grow_no_array_but_outs() {
        for_every_pass(|t, out| {
            match sizes(out)
                .into_iter()
                .zip(sizes(t))
                .position(|(a, b)| a > b)
            {
                Some(k) => Err(format!("array {k} grows")),
                None => Ok(()),
            }
        });
    }

    #[test]
    fn reach_their_fixpoint() {
        for (name, t) in corpus() {
            for rules in selections() {
                let fixpoint = t.compact_with(rules);
                assert_eq!(fixpoint.compact_step(rules), None, "{name}, {rules:?}");
            }
        }
    }

    #[test]
    fn reach_it_in_one_pass_without_inline() {
        for (name, t) in corpus() {
            for rules in selections() {
                if rules.contains(Rule::Inline) {
                    continue;
                }
                let once = t.compact_step(rules).unwrap_or_else(|| t.clone());
                assert_eq!(once.compact_step(rules), None, "{name}, {rules:?}\n{once}");
            }
        }
    }

    #[test]
    fn the_corpus_exercises_every_rule() {
        for &rule in &Rule::ALL {
            let changes = corpus().into_iter().any(|(_, t)| {
                let renumbered = t.compact_with(Rules::NONE);
                renumbered.compact_step(only(rule)).is_some()
            });
            assert!(changes, "no tape of the corpus changes under {rule:?}");
        }
    }
}

/// `Tape::compact`.
mod compact {
    use super::*;
    use dataflow::tape::Builder;

    #[test]
    fn keeps_a_deep_diagram() {
        // a block with a diagram 100,000 nodes deep
        let n = 100_000u32;
        let deep = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 1,
                nodes_end: n,
                routes_end: 1,
            }],
            params: vec![B],
            nodes: (1..=n).map(|k| node(Op::Not, k)).collect(),
            args: (0..n).map(Value).collect(),
            routes: vec![end(0, 0, 1)],
            bound: vec![],
            outs: vec![Value(n)],
        };
        let deep = Tape::new(deep).unwrap();
        assert_eq!(deep.compact_step(Rules::ALL), None);
    }

    #[test]
    fn keeps_a_long_block_with_a_late_draw() {
        // 100,000 values depend on a draw made after 50,000 nodes
        let late = Tape::new(late_draw(50_000)).unwrap();
        assert_eq!(late.compact_step(Rules::ALL), None);
    }

    #[test]
    fn is_idempotent() {
        for (name, t) in corpus() {
            let compacted = t.compact();
            assert_eq!(compacted.compact(), compacted, "{name}");
        }
    }

    #[test]
    fn makes_a_bounded_number_of_passes() {
        for (name, t) in corpus() {
            let mut passes = 0;
            let mut tape = t.clone();
            while let Some(next) = tape.compact_step(Rules::ALL) {
                tape = next;
                passes += 1;
            }
            assert!(passes <= size(&t) + 2, "{name}: {passes} passes");
        }
    }

    #[test]
    fn gives_compact_tapes() {
        for (name, t) in corpus() {
            let compacted = t.compact();
            props::is_compact(&compacted).unwrap_or_else(|e| panic!("{name}: {e}\n{compacted}"));
        }
    }

    #[test]
    fn shares_blocks_before_inlining_them() {
        // `(f ⊕ g) ; merge ; s` and `((f ; s) ⊕ (g ; s)) ; merge`
        let mut b: Builder<Op> = Builder::new();
        let f = b.lift(Op::Gt0);
        let g = b.lift(Op::Not);
        let s = b.lift(Op::Not);
        let merge = b.merge(poly(&[&[B]]));
        let both = b.sum(f, g);
        let after = b.seq([both, merge, s]).unwrap();
        let fs = b.compose(f, s).unwrap();
        let gs = b.compose(g, s).unwrap();
        let both = b.sum(fs, gs);
        let before = b.compose(both, merge).unwrap();
        let (after, before) = (b.build(after), b.build(before));
        // the two copies of `s` are shared, so both branches jump to one
        // R ⊕ B → B
        // block b0: B
        //   in v0: B
        //   n0  v1 = not(v0)
        //   r0  end 0 (v1)
        // block b1, entry 0: R
        //   in v0: R
        //   n1  v1 = gt0(v0)
        //   r1  jump b0 (v1)
        // block b2, entry 1: B
        //   in v0: B
        //   n2  v1 = not(v0)
        //   r2  jump b0 (v1)
        let shared = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(1), BlockId(2)],
            blocks: vec![
                Block {
                    params_end: 1,
                    nodes_end: 1,
                    routes_end: 1,
                },
                Block {
                    params_end: 2,
                    nodes_end: 2,
                    routes_end: 2,
                },
                Block {
                    params_end: 3,
                    nodes_end: 3,
                    routes_end: 3,
                },
            ],
            params: vec![B, R, B],
            nodes: vec![node(Op::Not, 1), node(Op::Gt0, 2), node(Op::Not, 3)],
            args: values(&[0, 0, 0]),
            routes: vec![end(0, 0, 1), jump(0, 0, 2), jump(0, 0, 3)],
            bound: vec![],
            outs: values(&[1, 1, 1]),
        };
        assert_tape(&after.compact(), &shared);
        assert_tape(&before.compact(), &shared);
        // with every rule in every pass, each copy of `s` has a single
        // predecessor in the first pass, and is spliced into it
        // R ⊕ B → B
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   n1  v2 = not(v1)
        //   r0  end 0 (v2)
        // block b1, entry 1: B
        //   in v0: B
        //   n2  v1 = not(v0)
        //   n3  v2 = not(v1)
        //   r1  end 0 (v2)
        assert_tape(
            &before.compact_with(Rules::ALL),
            &TapeParts {
                cod: poly(&[&[B]]),
                entries: vec![BlockId(0), BlockId(1)],
                blocks: vec![
                    Block {
                        params_end: 1,
                        nodes_end: 2,
                        routes_end: 1,
                    },
                    Block {
                        params_end: 2,
                        nodes_end: 4,
                        routes_end: 2,
                    },
                ],
                params: vec![R, B],
                nodes: vec![
                    node(Op::Gt0, 1),
                    node(Op::Not, 2),
                    node(Op::Not, 3),
                    node(Op::Not, 4),
                ],
                args: values(&[0, 1, 0, 1]),
                routes: vec![end(0, 0, 1), end(0, 0, 2)],
                bound: vec![],
                outs: values(&[2, 2]),
            },
        );
    }

    #[test]
    fn turns_a_chain_of_blocks_into_one_block() {
        // `f ; g ; h`
        let mut b: Builder<Op> = Builder::new();
        let f = b.lift(Op::Gt0);
        let g = b.lift(Op::Not);
        let h = b.case(mono(&[]));
        let d = b.seq([f, g, h]).unwrap();
        assert_eq!(b.build(d).compact().as_parts().blocks.len(), 1);
    }

    #[test]
    fn does_not_reorder_splits() {
        // `(case ⊗ id) ; (id ⊗ case)` splits on the first boolean first, and
        // `(id ⊗ case) ; (case ⊗ id)` on the second: the two stay distinct,
        // with the same meaning
        let mut b: Builder<Op> = Builder::new();
        let two = poly(&[&[], &[]]);
        let case = b.case(mono(&[]));
        let id_b = b.id(poly(&[&[B]]));
        let id_two = b.id(two);
        let first = b.tensor(case, id_b);
        let then = b.tensor(id_two, case);
        let left = b.compose(first, then).unwrap();
        let first = b.tensor(id_b, case);
        let then = b.tensor(case, id_two);
        let right = b.compose(first, then).unwrap();
        let (left, right) = (b.build(left), b.build(right));
        assert_same_meaning(&left, &right);
        // B ⊗ B → I ⊕ I ⊕ I ⊕ I
        // block b0, entry 0: B ⊗ B
        //   in v0: B, v1: B
        //   r0  end 0 ()
        //   r1  end 1 ()
        //   r2  split v1 ? r0 : r1
        //   r3  end 2 ()
        //   r4  end 3 ()
        //   r5  split v1 ? r3 : r4
        //   r6  split v0 ? r2 : r5
        assert_tape(
            &left.compact(),
            &TapeParts {
                cod: poly(&[&[], &[], &[], &[]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 0,
                    routes_end: 7,
                }],
                params: vec![B, B],
                nodes: vec![],
                args: vec![],
                routes: vec![
                    end(0, 0, 0),
                    end(0, 1, 0),
                    split(0, 0, 1, 0, 1),
                    end(0, 2, 0),
                    end(0, 3, 0),
                    split(0, 0, 1, 3, 4),
                    split(0, 0, 0, 2, 5),
                ],
                bound: vec![],
                outs: vec![],
            },
        );
        // B ⊗ B → I ⊕ I ⊕ I ⊕ I
        // block b0, entry 0: B ⊗ B
        //   in v0: B, v1: B
        //   r0  end 0 ()
        //   r1  end 2 ()
        //   r2  split v0 ? r0 : r1
        //   r3  end 1 ()
        //   r4  end 3 ()
        //   r5  split v0 ? r3 : r4
        //   r6  split v1 ? r2 : r5
        assert_tape(
            &right.compact(),
            &TapeParts {
                cod: poly(&[&[], &[], &[], &[]]),
                entries: vec![BlockId(0)],
                blocks: vec![Block {
                    params_end: 2,
                    nodes_end: 0,
                    routes_end: 7,
                }],
                params: vec![B, B],
                nodes: vec![],
                args: vec![],
                routes: vec![
                    end(0, 0, 0),
                    end(0, 2, 0),
                    split(0, 0, 0, 0, 1),
                    end(0, 1, 0),
                    end(0, 3, 0),
                    split(0, 0, 0, 3, 4),
                    split(0, 0, 1, 2, 5),
                ],
                bound: vec![],
                outs: vec![],
            },
        );
    }
}

/// The laws that compaction turns into equalities, one test per law, each
/// on drafts chosen to exercise it: both sides compact to equal tapes.
mod laws {
    use super::*;
    use dataflow::tape::Builder;

    /// Asserts that the tapes of `sides` compact to equal tapes.
    fn assert_compact_alike(b: &Builder<Op>, sides: &[dataflow::tape::Draft]) {
        let tapes: Vec<Tape<Op>> = sides.iter().map(|&d| b.build(d)).collect();
        let first = tapes[0].compact();
        for (k, t) in tapes.iter().enumerate().skip(1) {
            assert_eq!(t.compact(), first, "side {k}\n{t}\n---\n{}", tapes[0]);
        }
    }

    #[test]
    fn associativity_of_compose() {
        let mut b: Builder<Op> = Builder::new();
        let sample = b.lift(Op::Sample); // D → B
        let case = b.case(mono(&[])); // B → I ⊕ I
        let merge = b.merge(poly(&[&[]])); // I ⊕ I → I
        let left = b.compose(sample, case).unwrap();
        let left = b.compose(left, merge).unwrap();
        let right = b.compose(case, merge).unwrap();
        let right = b.compose(sample, right).unwrap();
        assert_compact_alike(&b, &[left, right]);
    }

    #[test]
    fn identity_is_a_unit_of_compose() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let case = b.case(mono(&[]));
        let t = b.compose(gt0, case).unwrap();
        let id_r = b.id(poly(&[&[R]]));
        let id_ii = b.id(poly(&[&[], &[]]));
        let before = b.compose(id_r, t).unwrap();
        let after = b.compose(t, id_ii).unwrap();
        assert_compact_alike(&b, &[t, before, after]);
    }

    #[test]
    fn units_and_associativity_of_sum() {
        let mut b: Builder<Op> = Builder::new();
        let x = b.lift(Op::Gt0);
        let y = b.lift(Op::Sample);
        let z = b.case(mono(&[R]));
        let xy = b.sum(x, y);
        let left = b.sum(xy, z);
        let yz = b.sum(y, z);
        let right = b.sum(x, yz);
        assert_compact_alike(&b, &[left, right]);
        let zero = b.id(poly(&[]));
        let before = b.sum(zero, x);
        let after = b.sum(x, zero);
        assert_compact_alike(&b, &[x, before, after]);
    }

    #[test]
    fn units_of_tensor() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let case = b.case(mono(&[]));
        let t = b.compose(gt0, case).unwrap();
        let one = b.id(poly(&[&[]]));
        let before = b.tensor(one, t);
        let after = b.tensor(t, one);
        assert_compact_alike(&b, &[t, before, after]);
    }

    #[test]
    fn associativity_of_tensor() {
        let mut b: Builder<Op> = Builder::new();
        let x = b.lift(Op::Gt0);
        let y = b.lift(Op::Sample);
        let z = b.case(mono(&[]));
        let xy = b.tensor(x, y);
        let left = b.tensor(xy, z);
        let yz = b.tensor(y, z);
        let right = b.tensor(x, yz);
        assert_compact_alike(&b, &[left, right]);
    }

    #[test]
    fn swap_is_an_involution() {
        let mut b: Builder<Op> = Builder::new();
        let (p, q) = (poly(&[&[R], &[]]), poly(&[&[B, D]]));
        let there = b.swap(p.clone(), q.clone());
        let back = b.swap(q.clone(), p.clone());
        let twice = b.compose(there, back).unwrap();
        let id = b.id(p + q);
        assert_compact_alike(&b, &[twice, id]);
    }

    /// `fork ; add : R → R`, deterministic with no split.
    fn deterministic(b: &mut Builder<Op>) -> dataflow::tape::Draft {
        let fork = b.lift(Op::Fork);
        let add = b.lift(Op::Add);
        b.compose(fork, add).unwrap()
    }

    #[test]
    fn copy_after_a_deterministic_draft() {
        let mut b: Builder<Op> = Builder::new();
        let f = deterministic(&mut b);
        let copy = b.copy(mono(&[R]));
        let left = b.compose(f, copy).unwrap();
        let ff = b.tensor(f, f);
        let right = b.compose(copy, ff).unwrap();
        assert_compact_alike(&b, &[left, right]);
    }

    #[test]
    fn discard_after_a_deterministic_draft() {
        let mut b: Builder<Op> = Builder::new();
        let f = deterministic(&mut b);
        let discard = b.discard(mono(&[R]));
        let left = b.compose(f, discard).unwrap();
        assert_compact_alike(&b, &[left, discard]);
    }

    #[test]
    fn tensor_factors_slide_past_each_other() {
        let mut b: Builder<Op> = Builder::new();
        let t = b.lift(Op::Gt0); // R → B
        let s = deterministic(&mut b); // R → R
        let t_first = b.whisker(mono(&[]), t, mono(&[R]));
        let then_s = b.whisker(mono(&[B]), s, mono(&[]));
        let left = b.compose(t_first, then_s).unwrap();
        let middle = b.tensor(t, s);
        let s_first = b.whisker(mono(&[R]), s, mono(&[]));
        let then_t = b.whisker(mono(&[]), t, mono(&[R]));
        let right = b.compose(s_first, then_t).unwrap();
        assert_compact_alike(&b, &[left, middle, right]);
    }

    #[test]
    fn case_into_equal_branches() {
        // case ; (f ⊕ f) ; merge = (id ⊗ discard) ; f, with `f` a sample
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[D]));
        let f = b.lift(Op::Sample);
        let ff = b.sum(f, f);
        let merge = b.merge(poly(&[&[B]]));
        let left = b.seq([case, ff, merge]).unwrap();
        let drop = b.wiring(mono(&[D, B]), &[0]).unwrap();
        let right = b.compose(drop, f).unwrap();
        assert_compact_alike(&b, &[left, right]);
    }

    #[test]
    fn merge_then_continue() {
        // (x ⊕ y) ; merge ; s = ((x ; s) ⊕ (y ; s)) ; merge
        let mut b: Builder<Op> = Builder::new();
        let x = b.lift(Op::Not);
        let y = {
            let copy = b.copy(mono(&[B]));
            let and = b.lift(Op::And);
            b.compose(copy, and).unwrap()
        };
        let s = b.case(mono(&[]));
        let merge = b.merge(poly(&[&[B]]));
        let xy = b.sum(x, y);
        let left = b.seq([xy, merge, s]).unwrap();
        let xs = b.compose(x, s).unwrap();
        let ys = b.compose(y, s).unwrap();
        let both = b.sum(xs, ys);
        let merge = b.merge(poly(&[&[], &[]]));
        let right = b.compose(both, merge).unwrap();
        assert_compact_alike(&b, &[left, right]);
    }
}
