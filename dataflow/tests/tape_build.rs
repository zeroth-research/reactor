//! Tests for the builder: the boundaries of drafts, the misfits it rejects,
//! and the tape each combinator translates to, by its listing and by its
//! meaning.

mod common;

use Val::{B as Bool, D as Coin, R as Num};
use base::poly::Boundary;
use common::*;
use dataflow::tape::BlockId;
use dataflow::tape::{Block, Builder, Draft, NodeId, Tape, TapeParts};
use std::collections::BTreeMap;

/// The single, certain outcome of `t` on `vals` in summand `j`.
fn certain(t: &Tape<Op>, j: usize, vals: &[Val]) -> (usize, Vec<Val>) {
    let outcomes: Vec<_> = meaning(t, j, vals).into_iter().collect();
    match &outcomes[..] {
        [(out, p)] if (*p - 1.0).abs() < 1e-12 => out.clone(),
        other => panic!("not a certain outcome: {other:?}\n{t}"),
    }
}

/// `n` compositions of `step`, nested to the left if `left`, to the right
/// otherwise.
fn chain(b: &mut Builder<Op>, step: Draft, n: usize, left: bool) -> Draft {
    let mut acc = b.id(b.dom(step).clone());
    for _ in 0..n {
        acc = if left {
            b.compose(acc, step).unwrap()
        } else {
            b.compose(step, acc).unwrap()
        };
    }
    acc
}

/// Properties of every built tape of the corpus.
mod corpus {
    use super::*;

    #[test]
    fn built_tapes_are_well_formed() {
        for (name, t) in built() {
            Tape::new(t.into_parts()).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn built_tapes_have_no_room_to_spare() {
        for (name, t) in built() {
            props::has_no_room_to_spare(&t).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn built_tapes_have_consistent_views() {
        for (name, t) in built() {
            props::views_are_consistent(&t).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn built_tapes_import_back_to_themselves() {
        for (name, t) in built() {
            let mut b = Builder::new();
            let d = b.import(t.clone());
            assert_eq!(b.build(d), t, "{name}");
        }
    }
}

/// Drafts, and the builder that owns them.
mod drafts {
    use super::*;

    #[test]
    fn default_is_new() {
        let mut a: Builder<Op> = Builder::default();
        let gt0 = a.lift(Op::Gt0);
        assert_eq!(a.dom(gt0), &poly(&[&[R]]));
    }

    #[test]
    #[should_panic(expected = "the draft was created by another builder")]
    fn build_rejects_drafts_of_another_builder() {
        let mut a: Builder<Op> = Builder::new();
        let b: Builder<Op> = Builder::new();
        let gt0 = a.lift(Op::Gt0);
        b.build(gt0);
    }

    #[test]
    #[should_panic(expected = "the draft was created by another builder")]
    fn dom_rejects_drafts_of_another_builder() {
        let mut a: Builder<Op> = Builder::new();
        let b: Builder<Op> = Builder::new();
        let gt0 = a.lift(Op::Gt0);
        b.dom(gt0);
    }

    #[test]
    #[should_panic(expected = "the draft was created by another builder")]
    fn compose_rejects_drafts_of_another_builder() {
        let mut a: Builder<Op> = Builder::new();
        let mut b: Builder<Op> = Builder::new();
        let gt0 = a.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let _ = b.compose(gt0, not);
    }

    #[test]
    fn building_leaves_the_draft_usable() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let first = b.build(gt0);
        let not = b.lift(Op::Not);
        let both = b.compose(gt0, not).unwrap();
        assert_eq!(b.build(gt0), first);
        assert_eq!(
            certain(&b.build(both), 0, &[Num(1)]),
            (0, vec![Bool(false)])
        );
    }

    #[test]
    fn a_built_tape_has_the_boundary_of_its_draft() {
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[R, D]));
        let swap = b.swap(poly(&[&[R, D]]), poly(&[&[R, D]]));
        let d = b.compose(case, swap).unwrap();
        let tape = b.build(d);
        assert_eq!(&tape.dom(), b.dom(d));
        assert_eq!(&tape.cod(), b.cod(d));
    }
}

/// `lift`: one operation.
mod lift {
    use super::*;

    #[test]
    fn has_the_boundary_of_its_operation() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        assert_eq!((b.dom(gt0), b.cod(gt0)), (&poly(&[&[R]]), &poly(&[&[B]])));
    }

    #[test]
    fn is_one_block() {
        let mut b: Builder<Op> = Builder::new();
        let fork = b.lift(Op::Fork);
        // R → R ⊗ R
        // block b0, entry 0: R
        //   in v0: R
        //   n0  v1, v2 = fork(v0)
        //   r0  end 0 (v1, v2)
        let expected = TapeParts {
            cod: poly(&[&[R, R]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 1,
                nodes_end: 1,
                routes_end: 1,
            }],
            params: vec![R],
            nodes: vec![node(Op::Fork, 1)],
            args: values(&[0]),
            routes: vec![end(0, 0, 2)],
            bound: vec![],
            outs: values(&[1, 2]),
        };
        assert_tape(&b.build(fork), &expected);
    }

    #[test]
    fn binds_a_draw_at_the_root() {
        let mut b: Builder<Op> = Builder::new();
        let sample = b.lift(Op::Sample);
        // D → B
        // block b0, entry 0: D
        //   in v0: D
        //   n0  v1 = sample(v0)
        //   r0  bind n0; end 0 (v1)
        let expected = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 1,
                nodes_end: 1,
                routes_end: 1,
            }],
            params: vec![D],
            nodes: vec![node(Op::Sample, 1)],
            args: values(&[0]),
            routes: vec![end(1, 0, 1)],
            bound: vec![NodeId(0)],
            outs: values(&[1]),
        };
        assert_tape(&b.build(sample), &expected);
    }

    #[test]
    fn computes_its_operation() {
        let mut b: Builder<Op> = Builder::new();
        let fork = b.lift(Op::Fork);
        assert_eq!(
            certain(&b.build(fork), 0, &[Num(2)]),
            (0, vec![Num(2), Num(3)])
        );
    }
}

/// `case`: a split on a boolean.
mod case {
    use super::*;

    #[test]
    fn has_two_copies_of_its_values_as_codomain() {
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[R, D]));
        assert_eq!(b.dom(case), &poly(&[&[R, D, B]]));
        assert_eq!(b.cod(case), &poly(&[&[R, D], &[R, D]]));
    }

    #[test]
    fn is_one_split() {
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[R]));
        // R ⊗ B → R ⊕ R
        // block b0, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   r0  end 0 (v0)
        //   r1  end 1 (v0)
        //   r2  split v1 ? r0 : r1
        let expected = TapeParts {
            cod: poly(&[&[R], &[R]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 0,
                routes_end: 3,
            }],
            params: vec![R, B],
            nodes: vec![],
            args: vec![],
            routes: vec![end(0, 0, 1), end(0, 1, 2), split(0, 2, 1, 0, 1)],
            bound: vec![],
            outs: values(&[0, 0]),
        };
        assert_tape(&b.build(case), &expected);
    }

    #[test]
    fn consumes_its_boolean() {
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[R, R]));
        let tape = b.build(case);
        let (x, y) = (Num(1), Num(2));
        assert_eq!(
            certain(&tape, 0, &[x.clone(), y.clone(), Bool(true)]),
            (0, vec![x.clone(), y.clone()])
        );
        assert_eq!(
            certain(&tape, 0, &[x.clone(), y.clone(), Bool(false)]),
            (1, vec![x, y])
        );
    }
}

/// `wiring`, and its forms `copy`, `discard` and `cross`.
mod wiring {
    use super::*;

    #[test]
    fn names_its_outputs() {
        let mut b: Builder<Op> = Builder::new();
        let cases = [
            (vec![0, 1], vec![R, D]),
            (vec![1, 0], vec![D, R]),
            (vec![0, 1, 0], vec![R, D, R]),
            (vec![1], vec![D]),
            (vec![], vec![]),
        ];
        for (outputs, cod) in cases {
            let w = b.wiring(mono(&[R, D]), &outputs).unwrap();
            assert_eq!(b.cod(w), &poly(&[&cod]), "{outputs:?}");
        }
    }

    #[test]
    fn rejects_a_missing_input() {
        let mut b: Builder<Op> = Builder::new();
        let e = b.wiring(mono(&[R]), &[1]).unwrap_err();
        assert_eq!(e, "wiring: there is no input 1 in 1 inputs");
    }

    #[test]
    fn moves_values_in_one_end() {
        let mut b: Builder<Op> = Builder::new();
        let w = b.wiring(mono(&[R, D]), &[1, 0, 0]).unwrap();
        // R ⊗ D → D ⊗ R ⊗ R
        // block b0, entry 0: R ⊗ D
        //   in v0: R, v1: D
        //   r0  end 0 (v1, v0, v0)
        let expected = TapeParts {
            cod: poly(&[&[D, R, R]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 0,
                routes_end: 1,
            }],
            params: vec![R, D],
            nodes: vec![],
            args: vec![],
            routes: vec![end(0, 0, 3)],
            bound: vec![],
            outs: values(&[1, 0, 0]),
        };
        assert_tape(&b.build(w), &expected);
    }

    #[test]
    fn copy_duplicates_its_values() {
        let mut b: Builder<Op> = Builder::new();
        let copy = b.copy(mono(&[R, B]));
        assert_eq!(b.cod(copy), &poly(&[&[R, B, R, B]]));
        assert_eq!(
            certain(&b.build(copy), 0, &[Num(1), Bool(true)]),
            (0, vec![Num(1), Bool(true), Num(1), Bool(true)])
        );
    }

    #[test]
    fn discard_drops_its_values() {
        let mut b: Builder<Op> = Builder::new();
        let discard = b.discard(mono(&[R, B]));
        // R ⊗ B → I
        // block b0, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   r0  end 0 ()
        let expected = TapeParts {
            cod: poly(&[&[]]),
            entries: vec![BlockId(0)],
            blocks: vec![Block {
                params_end: 2,
                nodes_end: 0,
                routes_end: 1,
            }],
            params: vec![R, B],
            nodes: vec![],
            args: vec![],
            routes: vec![end(0, 0, 0)],
            bound: vec![],
            outs: vec![],
        };
        assert_tape(&b.build(discard), &expected);
    }

    #[test]
    fn cross_swaps_its_factors() {
        let mut b: Builder<Op> = Builder::new();
        let cross = b.cross(mono(&[R]), mono(&[D, B]));
        assert_eq!(b.dom(cross), &poly(&[&[R, D, B]]));
        assert_eq!(b.cod(cross), &poly(&[&[D, B, R]]));
        assert_eq!(
            certain(&b.build(cross), 0, &[Num(1), Coin(2), Bool(false)]),
            (0, vec![Coin(2), Bool(false), Num(1)])
        );
    }
}

/// The routings `id`, `swap` and `merge`.
mod routings {
    use super::*;

    #[test]
    fn swap_exchanges_its_sums() {
        let mut b: Builder<Op> = Builder::new();
        let swap = b.swap(poly(&[&[R]]), poly(&[&[B], &[]]));
        assert_eq!(b.dom(swap), &poly(&[&[R], &[B], &[]]));
        assert_eq!(b.cod(swap), &poly(&[&[B], &[], &[R]]));
    }

    #[test]
    fn merge_joins_two_copies_of_its_sum() {
        let mut b: Builder<Op> = Builder::new();
        let merge = b.merge(poly(&[&[R], &[B]]));
        assert_eq!(b.dom(merge), &poly(&[&[R], &[B], &[R], &[B]]));
        assert_eq!(b.cod(merge), &poly(&[&[R], &[B]]));
    }

    #[test]
    fn are_one_block_per_summand() {
        let mut b: Builder<Op> = Builder::new();
        let swap = b.swap(poly(&[&[R]]), poly(&[&[B]]));
        // R ⊕ B → B ⊕ R
        // block b0, entry 0: R
        //   in v0: R
        //   r0  end 1 (v0)
        // block b1, entry 1: B
        //   in v0: B
        //   r1  end 0 (v0)
        let expected = TapeParts {
            cod: poly(&[&[B], &[R]]),
            entries: vec![BlockId(0), BlockId(1)],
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
            routes: vec![end(0, 1, 1), end(0, 0, 2)],
            bound: vec![],
            outs: values(&[0, 0]),
        };
        assert_tape(&b.build(swap), &expected);
    }

    #[test]
    fn swap_moves_summands() {
        let mut b: Builder<Op> = Builder::new();
        let swap = b.swap(poly(&[&[R], &[B]]), poly(&[&[]]));
        let tape = b.build(swap);
        assert_eq!(certain(&tape, 0, &[Num(1)]), (1, vec![Num(1)]));
        assert_eq!(certain(&tape, 1, &[Bool(true)]), (2, vec![Bool(true)]));
        assert_eq!(certain(&tape, 2, &[]), (0, vec![]));
    }

    #[test]
    fn merge_sends_both_copies_to_one_summand() {
        let mut b: Builder<Op> = Builder::new();
        let merge = b.merge(poly(&[&[R], &[B]]));
        let tape = b.build(merge);
        assert_eq!(certain(&tape, 0, &[Num(4)]), (0, vec![Num(4)]));
        assert_eq!(certain(&tape, 2, &[Num(4)]), (0, vec![Num(4)]));
        assert_eq!(certain(&tape, 3, &[Bool(false)]), (1, vec![Bool(false)]));
    }

    #[test]
    fn id_keeps_each_summand() {
        let mut b: Builder<Op> = Builder::new();
        let id = b.id(poly(&[&[R], &[B]]));
        let tape = b.build(id);
        assert_eq!(certain(&tape, 1, &[Bool(true)]), (1, vec![Bool(true)]));
    }
}

/// `initial` and `sum`.
mod sum {
    use super::*;

    #[test]
    fn the_empty_sum_has_no_entries() {
        let mut b: Builder<Op> = Builder::new();
        let none = b.initial(poly(&[&[R], &[B]]));
        assert_eq!(
            (b.dom(none), b.cod(none)),
            (&poly(&[]), &poly(&[&[R], &[B]]))
        );
        let tape = b.build(none);
        // 0 → R ⊕ B
        assert_tape(
            &tape,
            &TapeParts {
                cod: poly(&[&[R], &[B]]),
                entries: vec![],
                blocks: vec![],
                params: vec![],
                nodes: vec![],
                args: vec![],
                routes: vec![],
                bound: vec![],
                outs: vec![],
            },
        );
    }

    #[test]
    fn puts_the_summands_of_its_parts_in_order() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let case = b.case(mono(&[R, D]));
        let sum = b.sum(gt0, case);
        assert_eq!(b.dom(sum), &poly(&[&[R], &[R, D, B]]));
        assert_eq!(b.cod(sum), &poly(&[&[B], &[R, D], &[R, D]]));
    }

    #[test]
    fn runs_its_summands_side_by_side() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let sum = b.sum(gt0, not);
        let tape = b.build(sum);
        assert_eq!(certain(&tape, 0, &[Num(3)]), (0, vec![Bool(true)]));
        assert_eq!(certain(&tape, 1, &[Bool(true)]), (1, vec![Bool(false)]));
    }
}

/// `compose` and `seq`.
mod compose {
    use super::*;

    #[test]
    fn has_the_domain_of_its_first_part_and_the_codomain_of_its_second() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let test = b.case(mono(&[]));
        let composed = b.compose(gt0, test).unwrap();
        assert_eq!(b.dom(composed), &poly(&[&[R]]));
        assert_eq!(b.cod(composed), &poly(&[&[], &[]]));
    }

    #[test]
    fn rejects_a_misfit() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let add = b.lift(Op::Add);
        assert_eq!(
            b.compose(gt0, add).unwrap_err(),
            "compose: a draft writing B cannot feed a draft reading R ⊗ R"
        );
    }

    #[test]
    fn rejects_a_misfit_between_sums() {
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[R, D]));
        let gt0 = b.lift(Op::Gt0);
        assert_eq!(
            b.compose(case, gt0).unwrap_err(),
            "compose: a draft writing (R ⊗ D) ⊕ (R ⊗ D) cannot feed a draft reading R"
        );
    }

    #[test]
    fn jumps_to_its_second_part() {
        let mut b: Builder<Op> = Builder::new();
        let fork = b.lift(Op::Fork);
        let add = b.lift(Op::Add);
        let d = b.compose(fork, add).unwrap();
        // `add` is translated first, so that `fork` can jump to it
        // R → R
        // block b0: R ⊗ R
        //   in v0: R, v1: R
        //   n0  v2 = add(v0, v1)
        //   r0  end 0 (v2)
        // block b1, entry 0: R
        //   in v0: R
        //   n1  v1, v2 = fork(v0)
        //   r1  jump b0 (v1, v2)
        let expected = TapeParts {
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
                    nodes_end: 2,
                    routes_end: 2,
                },
            ],
            params: vec![R, R, R],
            nodes: vec![node(Op::Add, 2), node(Op::Fork, 3)],
            args: values(&[0, 1, 0]),
            routes: vec![end(0, 0, 1), jump(0, 0, 3)],
            bound: vec![],
            outs: values(&[2, 1, 2]),
        };
        let tape = b.build(d);
        assert_tape(&tape, &expected);
        assert_eq!(certain(&tape, 0, &[Num(2)]), (0, vec![Num(5)]));
    }

    #[test]
    fn joins_both_branches_of_a_case() {
        // gt0 ; case ; merge ; flip: the two branches of the split go to the
        // two entries of the merge, which both jump to the one block of `flip`
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let case = b.case(mono(&[]));
        let merge = b.merge(poly(&[&[]]));
        let flip = b.lift(Op::Flip);
        let d = b.seq([gt0, case, merge, flip]).unwrap();
        let tape = b.build(d);
        // R → B
        // block b0: I
        //   in (none)
        //   n0  v0 = flip()
        //   r0  bind n0; end 0 (v0)
        // block b1: I
        //   in (none)
        //   r1  jump b0 ()
        // block b2: I
        //   in (none)
        //   r2  jump b0 ()
        // block b3: B
        //   in v0: B
        //   r3  jump b1 ()
        //   r4  jump b2 ()
        //   r5  split v0 ? r3 : r4
        // block b4, entry 0: R
        //   in v0: R
        //   n1  v1 = gt0(v0)
        //   r6  jump b3 (v1)
        let expected = TapeParts {
            cod: poly(&[&[B]]),
            entries: vec![BlockId(4)],
            blocks: vec![
                Block {
                    params_end: 0,
                    nodes_end: 1,
                    routes_end: 1,
                },
                Block {
                    params_end: 0,
                    nodes_end: 1,
                    routes_end: 2,
                },
                Block {
                    params_end: 0,
                    nodes_end: 1,
                    routes_end: 3,
                },
                Block {
                    params_end: 1,
                    nodes_end: 1,
                    routes_end: 6,
                },
                Block {
                    params_end: 2,
                    nodes_end: 2,
                    routes_end: 7,
                },
            ],
            params: vec![B, R],
            nodes: vec![node(Op::Flip, 0), node(Op::Gt0, 1)],
            args: values(&[0]),
            routes: vec![
                end(1, 0, 1),
                jump(1, 0, 1),
                jump(1, 0, 1),
                jump(1, 1, 1),
                jump(1, 2, 1),
                split(1, 1, 0, 3, 4),
                jump(1, 3, 2),
            ],
            bound: vec![NodeId(0)],
            outs: values(&[0, 1]),
        };
        assert_tape(&tape, &expected);
        assert_eq!(
            meaning(&tape, 0, &[Num(1)]),
            BTreeMap::from([((0, vec![Bool(false)]), 0.5), ((0, vec![Bool(true)]), 0.5)])
        );
    }

    #[test]
    fn keeps_an_entry_no_path_reaches() {
        // inl ; (id ⊕ gt0): the entry of `gt0` is translated, but nothing
        // jumps to it
        let mut b: Builder<Op> = Builder::new();
        let id = b.id(poly(&[&[R]]));
        let none = b.initial(poly(&[&[R]]));
        let inl = b.sum(id, none);
        let gt0 = b.lift(Op::Gt0);
        let right = b.sum(id, gt0);
        let d = b.compose(inl, right).unwrap();
        // R → R ⊕ B
        // block b0: R
        //   in v0: R
        //   n0  v1 = gt0(v0)
        //   r0  end 1 (v1)
        // block b1: R
        //   in v0: R
        //   r1  end 0 (v0)
        // block b2, entry 0: R
        //   in v0: R
        //   r2  jump b1 (v0)
        let expected = TapeParts {
            cod: poly(&[&[R], &[B]]),
            entries: vec![BlockId(2)],
            blocks: vec![
                Block {
                    params_end: 1,
                    nodes_end: 1,
                    routes_end: 1,
                },
                Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 2,
                },
                Block {
                    params_end: 3,
                    nodes_end: 1,
                    routes_end: 3,
                },
            ],
            params: vec![R, R, R],
            nodes: vec![node(Op::Gt0, 1)],
            args: values(&[0]),
            routes: vec![end(0, 1, 1), end(0, 0, 2), jump(0, 1, 3)],
            bound: vec![],
            outs: values(&[1, 0, 0]),
        };
        let tape = b.build(d);
        assert_tape(&tape, &expected);
        assert_eq!(certain(&tape, 0, &[Num(-1)]), (0, vec![Num(-1)]));
    }

    #[test]
    fn is_associative() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let case = b.case(mono(&[]));
        let left = b.compose(gt0, not).unwrap();
        let left = b.compose(left, case).unwrap();
        let right = b.compose(not, case).unwrap();
        let right = b.compose(gt0, right).unwrap();
        assert_same_meaning(&b.build(left), &b.build(right));
    }

    #[test]
    fn has_the_identities_as_units() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let id = b.id(poly(&[&[R]]));
        let before = b.compose(id, gt0).unwrap();
        assert_same_meaning(&b.build(before), &b.build(gt0));
        let id = b.id(poly(&[&[B]]));
        let after = b.compose(gt0, id).unwrap();
        assert_same_meaning(&b.build(after), &b.build(gt0));
    }

    #[test]
    fn joins_equal_branches_to_the_same_meaning() {
        // case ; (f ⊕ f) ; merge and discard(B) ; f, with `f` a sample
        let mut b: Builder<Op> = Builder::new();
        let case = b.case(mono(&[D]));
        let f = b.lift(Op::Sample);
        let ff = b.sum(f, f);
        let merge = b.merge(poly(&[&[B]]));
        let joined = b.seq([case, ff, merge]).unwrap();
        let drop = b.wiring(mono(&[D, B]), &[0]).unwrap();
        let direct = b.compose(drop, f).unwrap();
        let (joined, direct) = (b.build(joined), b.build(direct));
        assert_ne!(joined, direct);
        assert_same_meaning(&joined, &direct);
    }

    #[test]
    fn seq_composes_from_the_left() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let all = b.seq([gt0, not, not]).unwrap();
        let left = b.compose(gt0, not).unwrap();
        let left = b.compose(left, not).unwrap();
        assert_eq!(b.build(all), b.build(left));
    }

    #[test]
    fn seq_of_one_draft_is_that_draft() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        assert_eq!(b.seq([gt0]), Ok(gt0));
    }

    #[test]
    fn seq_rejects_a_misfit_naming_its_drafts() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let add = b.lift(Op::Add);
        assert_eq!(
            b.seq([gt0, not, add]).unwrap_err(),
            "seq: draft 1 writes B, but draft 2 reads R ⊗ R"
        );
    }

    #[test]
    fn seq_rejects_no_drafts() {
        let mut b: Builder<Op> = Builder::new();
        let e = b.seq(Vec::<Draft>::new()).unwrap_err();
        assert_eq!(e, "seq: no drafts to compose");
    }

    #[test]
    fn a_short_chain_means_its_steps() {
        let mut b: Builder<Op> = Builder::new();
        let not = b.lift(Op::Not);
        for left in [true, false] {
            let d = chain(&mut b, not, 5, left);
            let tape = b.build(d);
            assert_eq!(certain(&tape, 0, &[Bool(true)]), (0, vec![Bool(false)]));
        }
    }

    #[test]
    fn builds_long_chains_without_recursion() {
        // a hundred thousand negations, nested either way: one block for
        // each, and one for the identity
        let mut b: Builder<Op> = Builder::new();
        let not = b.lift(Op::Not);
        for left in [true, false] {
            let d = chain(&mut b, not, 100_000, left);
            let tape = b.build(d);
            let parts = tape.as_parts();
            assert_eq!(parts.blocks.len(), 100_001);
            assert_eq!(parts.nodes.len(), 100_000);
        }
    }
}

/// `tensor` and `whisker`.
mod tensor {
    use super::*;

    #[test]
    fn runs_its_left_factor_first() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let not = b.lift(Op::Not);
        let both = b.tensor(gt0, not);
        // `not` runs with the output of `gt0` on its left, and `gt0` with the
        // input of `not` on its right
        // R ⊗ B → B ⊗ B
        // block b0: B ⊗ B
        //   in v0: B, v1: B
        //   n0  v2 = not(v1)
        //   r0  end 0 (v0, v2)
        // block b1, entry 0: R ⊗ B
        //   in v0: R, v1: B
        //   n1  v2 = gt0(v0)
        //   r1  jump b0 (v2, v1)
        let expected = TapeParts {
            cod: poly(&[&[B, B]]),
            entries: vec![BlockId(1)],
            blocks: vec![
                Block {
                    params_end: 2,
                    nodes_end: 1,
                    routes_end: 1,
                },
                Block {
                    params_end: 4,
                    nodes_end: 2,
                    routes_end: 2,
                },
            ],
            params: vec![B, B, R, B],
            nodes: vec![node(Op::Not, 1), node(Op::Gt0, 2)],
            args: values(&[1, 0]),
            routes: vec![end(0, 0, 2), jump(0, 0, 4)],
            bound: vec![],
            outs: values(&[0, 2, 2, 1]),
        };
        let tape = b.build(both);
        assert_tape(&tape, &expected);
        assert_eq!(
            certain(&tape, 0, &[Num(1), Bool(true)]),
            (0, vec![Bool(true), Bool(false)])
        );
    }

    #[test]
    fn distributes_with_the_left_factor_major() {
        // (A₁ ⊕ A₂) ⊗ (C₁ ⊕ C₂): the entry of Aᵢ ⊗ Cⱼ is 2i + j, and the
        // output of Bₚ ⊗ D_q is 2p + q
        let mut b: Builder<Op> = Builder::new();
        let t = b.swap(poly(&[&[R]]), poly(&[&[B]])); // R ⊕ B → B ⊕ R
        let s = b.id(poly(&[&[D], &[]])); // D ⊕ I → D ⊕ I
        let ts = b.tensor(t, s);
        assert_eq!(b.dom(ts), &poly(&[&[R, D], &[R], &[B, D], &[B]]));
        assert_eq!(b.cod(ts), &poly(&[&[B, D], &[B], &[R, D], &[R]]));
        let tape = b.build(ts);
        assert_eq!(
            certain(&tape, 0, &[Num(1), Coin(1)]),
            (2, vec![Num(1), Coin(1)])
        );
        assert_eq!(certain(&tape, 1, &[Num(1)]), (3, vec![Num(1)]));
        assert_eq!(
            certain(&tape, 2, &[Bool(true), Coin(4)]),
            (0, vec![Bool(true), Coin(4)])
        );
        assert_eq!(certain(&tape, 3, &[Bool(false)]), (1, vec![Bool(false)]));
    }

    #[test]
    fn translates_each_factor_once_per_summand_of_the_other() {
        // `t` is translated once per summand of the domain of `s`, and `s`
        // once per summand of the codomain of `t`: 2 · 2 blocks each
        let mut b: Builder<Op> = Builder::new();
        let t = b.swap(poly(&[&[R]]), poly(&[&[B]]));
        let s = b.id(poly(&[&[D], &[]]));
        let ts = b.tensor(t, s);
        assert_eq!(b.build(ts).as_parts().blocks.len(), 8);
    }

    #[test]
    fn with_the_empty_sum_is_empty() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let none = b.initial(poly(&[&[R]]));
        let product = b.tensor(gt0, none);
        assert_eq!(b.dom(product), &poly(&[]));
        // 0 → B ⊗ R
        assert_tape(
            &b.build(product),
            &TapeParts {
                cod: poly(&[&[B, R]]),
                entries: vec![],
                blocks: vec![],
                params: vec![],
                nodes: vec![],
                args: vec![],
                routes: vec![],
                bound: vec![],
                outs: vec![],
            },
        );
    }

    #[test]
    fn interchange_holds_up_to_meaning() {
        // t ⊗ s = (t ⊗ id) ; (id ⊗ s), with both splitting
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let sample = b.lift(Op::Sample);
        let case = b.case(mono(&[]));
        let gt0_case = b.compose(gt0, case).unwrap(); // R → I ⊕ I
        let ts = b.tensor(gt0_case, sample);
        let id_d = b.id(poly(&[&[D]]));
        let t_id = b.tensor(gt0_case, id_d);
        let id_ii = b.id(poly(&[&[], &[]]));
        let id_s = b.tensor(id_ii, sample);
        let seq = b.compose(t_id, id_s).unwrap();
        assert_same_meaning(&b.build(ts), &b.build(seq));
    }

    #[test]
    fn is_associative_up_to_meaning() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let sample = b.lift(Op::Sample);
        let case = b.case(mono(&[]));
        let gt0_case = b.compose(gt0, case).unwrap();
        let x = b.tensor(gt0, sample);
        let left = b.tensor(x, gt0_case);
        let y = b.tensor(sample, gt0_case);
        let right = b.tensor(gt0, y);
        assert_eq!(b.dom(left), b.dom(right));
        assert_eq!(b.cod(left), b.cod(right));
        assert_same_meaning(&b.build(left), &b.build(right));
    }

    #[test]
    fn has_a_unit() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let case = b.case(mono(&[]));
        let gt0_case = b.compose(gt0, case).unwrap();
        let unit = b.id(poly(&[&[]]));
        let with_unit = b.tensor(unit, gt0_case);
        assert_same_meaning(&b.build(with_unit), &b.build(gt0_case));
    }

    #[test]
    fn whiskering_runs_strings_alongside() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let w = b.whisker(mono(&[D]), gt0, mono(&[B, R]));
        assert_eq!(b.dom(w), &poly(&[&[D, R, B, R]]));
        assert_eq!(b.cod(w), &poly(&[&[D, B, B, R]]));
        let tape = b.build(w);
        assert_eq!(
            certain(&tape, 0, &[Coin(1), Num(-1), Bool(true), Num(2)]),
            (0, vec![Coin(1), Bool(false), Bool(true), Num(2)])
        );
    }

    #[test]
    fn whiskering_with_nothing_means_the_tape() {
        let mut b: Builder<Op> = Builder::new();
        let gt0 = b.lift(Op::Gt0);
        let w = b.whisker(mono(&[]), gt0, mono(&[]));
        assert_eq!(b.dom(w), b.dom(gt0));
        assert_same_meaning(&b.build(w), &b.build(gt0));
    }

    #[test]
    fn builds_a_long_chain_of_whiskered_steps() {
        // x ↦ x + 1, a hundred thousand times
        let mut b: Builder<Op> = Builder::new();
        let one = b.lift(Op::Lit(1));
        let one = b.whisker(mono(&[R]), one, mono(&[])); // x ↦ x, 1
        let add = b.lift(Op::Add); // x, 1 ↦ x + 1
        let step = b.compose(one, add).unwrap();
        let d = chain(&mut b, step, 100_000, true);
        let tape = b.build(d);
        // per step: the whiskering `id(R) ⊗ 1 ⊗ id(I)` is three blocks, and
        // `add` one more; and one block for the identity the chain starts
        // from
        assert_eq!(tape.as_parts().blocks.len(), 400_001);
        assert_eq!(tape.as_parts().nodes.len(), 200_000);
        let d = chain(&mut b, step, 3, false);
        assert_eq!(certain(&b.build(d), 0, &[Num(2)]), (0, vec![Num(5)]));
    }
}

/// The hand-written fixtures, from combinators.
mod examples {
    use super::*;

    /// The sampled guard, from combinators. Comments give the draft each
    /// call makes: its type, or how the values flow.
    pub fn sampled_guard_built(b: &mut Builder<Op>) -> Result<Draft, String> {
        let rd = mono(&[R, D]);

        // inl (x, d) => if gt0(x) then (let b = sample(d); if b then inl x
        // else inr ()) else inr ()
        let copy_x = b.wiring(rd.clone(), &[0, 1, 0])?; // x, d ↦ x, d, x
        let gt0 = b.lift(Op::Gt0); // R → B
        let gt0 = b.whisker(rd.clone(), gt0, mono(&[])); // x, d, x ↦ x, d, gt0(x)
        let case = b.case(rd.clone()); // R ⊗ D ⊗ B → (R ⊗ D) ⊕ (R ⊗ D)
        let sample = b.lift(Op::Sample); // D → B
        let sample = b.whisker(mono(&[R]), sample, mono(&[])); // x, d ↦ x, sample(d)
        let case_r = b.case(mono(&[R])); // R ⊗ B → R ⊕ R
        let keep = b.id(poly(&[&[R]])); // R → R
        let drop = b.discard(mono(&[R])); // R → I
        let keep_or_drop = b.sum(keep, drop); // R ⊕ R → R ⊕ I
        let then = b.seq([sample, case_r, keep_or_drop])?; // R ⊗ D → R ⊕ I
        let drop_all = b.discard(rd); // R ⊗ D → I
        let no_r = b.initial(poly(&[&[R]])); // 0 → R
        let unit = b.id(poly(&[&[]])); // I → I
        let inr = b.sum(no_r, unit); // I → R ⊕ I
        let els = b.compose(drop_all, inr)?; // R ⊗ D → R ⊕ I
        let branches = b.sum(then, els); // (R ⊗ D) ⊕ (R ⊗ D) → R ⊕ I ⊕ R ⊕ I
        let join = b.merge(poly(&[&[R], &[]])); // R ⊕ I ⊕ R ⊕ I → R ⊕ I
        let left = b.seq([copy_x, gt0, case, branches, join])?; // R ⊗ D → R ⊕ I

        // inr () => inl 0
        let zero = b.lift(Op::Lit(0)); // I → R
        let keep = b.id(poly(&[&[R]])); // R → R
        let no_unit = b.initial(poly(&[&[]])); // 0 → I
        let inl = b.sum(keep, no_unit); // R → R ⊕ I
        let right = b.compose(zero, inl)?; // I → R ⊕ I

        let both = b.sum(left, right); // (R ⊗ D) ⊕ I → R ⊕ I ⊕ R ⊕ I
        let join = b.merge(poly(&[&[R], &[]])); // R ⊕ I ⊕ R ⊕ I → R ⊕ I
        b.compose(both, join) // (R ⊗ D) ⊕ I → R ⊕ I
    }

    /// The program, from combinators.
    fn program_built(b: &mut Builder<Op>) -> Result<Draft, String> {
        let s = [R, R, R];

        // if x < y or x < z
        let guard = {
            let copies = b.wiring(mono(&s), &[0, 1, 2, 0, 1, 0, 2])?; // x, y, z ↦ x, y, z, x, y, x, z
            let lt = b.lift(Op::Lt); // R ⊗ R → B
            let lt1 = b.whisker(mono(&s), lt, mono(&[R, R])); // ↦ x, y, z, x<y, x, z
            let lt2 = b.whisker(mono(&[R, R, R, B]), lt, mono(&[])); // ↦ x, y, z, x<y, x<z
            let or = b.lift(Op::Or); // B ⊗ B → B
            let or = b.whisker(mono(&s), or, mono(&[])); // ↦ x, y, z, x<y or x<z
            let case = b.case(mono(&s)); // R ⊗ R ⊗ R ⊗ B → (R ⊗ R ⊗ R) ⊕ (R ⊗ R ⊗ R)
            b.seq([copies, lt1, lt2, or, case])?
        };
        // new_x = x + 1
        let then = {
            let one = b.lift(Op::Lit(1)); // I → R
            let one = b.whisker(mono(&s), one, mono(&[])); // x, y, z ↦ x, y, z, 1
            let order = b.wiring(mono(&[R, R, R, R]), &[0, 3, 1, 2])?; // ↦ x, 1, y, z
            let add = b.lift(Op::Add); // R ⊗ R → R
            let add = b.whisker(mono(&[]), add, mono(&[R, R])); // ↦ x + 1, y, z
            b.seq([one, order, add])?
        };
        // new_x = 0
        let els = {
            let drop_x = b.wiring(mono(&s), &[1, 2])?; // x, y, z ↦ y, z
            let zero = b.lift(Op::Lit(0)); // I → R
            let zero = b.whisker(mono(&[]), zero, mono(&[R, R])); // y, z ↦ 0, y, z
            b.compose(drop_x, zero)?
        };
        let branches = b.sum(then, els);
        let join = b.merge(poly(&[&s]));
        // with x = new_x: t = at_target = x == y or x == z, then the reward
        let tail = {
            let copies = b.wiring(mono(&s), &[0, 0, 1, 0, 2])?; // x, y, z ↦ x, x, y, x, z
            let eq = b.lift(Op::Eq); // R ⊗ R → B
            let eq1 = b.whisker(mono(&[R]), eq, mono(&[R, R])); // ↦ x, x==y, x, z
            let eq2 = b.whisker(mono(&[R, B]), eq, mono(&[])); // ↦ x, x==y, x==z
            let or = b.lift(Op::Or); // B ⊗ B → B
            let or = b.whisker(mono(&[R]), or, mono(&[])); // ↦ x, t
            let copy_at = b.wiring(mono(&[R, B]), &[0, 1, 1])?; // x, t ↦ x, t, t
            let case = b.case(mono(&[R, B])); // R ⊗ B ⊗ B → (R ⊗ B) ⊕ (R ⊗ B)
            let mut reward = |lit| -> Result<Draft, String> {
                let value = b.lift(Op::Lit(lit)); // I → R
                let value = b.whisker(mono(&[R, B]), value, mono(&[])); // x, t ↦ x, t, r
                let truncated = b.lift(Op::False); // I → B
                let truncated = b.whisker(mono(&[R, B, R]), truncated, mono(&[])); // ↦ x, t, r, false
                let order = b.wiring(mono(&[R, B, R, B]), &[0, 2, 1, 3])?; // ↦ x, r, t, false
                b.seq([value, truncated, order])
            };
            let hit = reward(1)?;
            let miss = reward(0)?;
            let rewards = b.sum(hit, miss);
            let join = b.merge(poly(&[&[R, R, B, B]]));
            b.seq([copies, eq1, eq2, or, copy_at, case, rewards, join])?
        };
        b.seq([guard, branches, join, tail]) // R ⊗ R ⊗ R → R ⊗ R ⊗ B ⊗ B
    }

    #[test]
    fn rebuilds_the_sampled_guard() -> Result<(), String> {
        let mut b = Builder::new();
        let guard = sampled_guard_built(&mut b)?;
        assert_same_meaning(&b.build(guard), &Tape::new(sampled_guard())?);
        Ok(())
    }

    #[test]
    fn rebuilds_the_program() -> Result<(), String> {
        let mut b = Builder::new();
        let built = program_built(&mut b)?;
        assert_same_meaning(&b.build(built), &Tape::new(program())?);
        Ok(())
    }
}

/// `import`: an existing tape as a draft.
mod import {
    use super::*;

    #[test]
    fn copies_the_tape_as_it_is() {
        for (name, parts) in fixtures() {
            let tape = Tape::new(parts).unwrap();
            let mut b = Builder::new();
            let d = b.import(tape.clone());
            assert_eq!(b.dom(d), &tape.dom(), "{name}");
            assert_eq!(b.cod(d), &tape.cod(), "{name}");
            assert_eq!(b.build(d), tape, "{name}");
        }
    }

    #[test]
    fn keeps_unreachable_blocks() -> Result<(), String> {
        let mut parts = joined();
        parts.entries = vec![BlockId(1), BlockId(1)];
        let tape = Tape::new(parts)?;
        let mut b = Builder::new();
        let d = b.import(tape.clone());
        assert_eq!(b.build(d), tape);
        Ok(())
    }

    #[test]
    fn imports_a_tape_without_entries() {
        let tape = Tape::new(empty()).unwrap();
        let mut b = Builder::new();
        let d = b.import(tape.clone());
        assert_eq!(b.build(d), tape);
    }

    #[test]
    fn carries_the_strings_alongside() -> Result<(), String> {
        // `joined`, with a distribution on its left and a boolean on its
        // right, then the strings alongside are dropped
        let mut b = Builder::new();
        let joined = b.import(Tape::new(joined())?); // R ⊕ R → R ⊕ I
        let w = b.whisker(mono(&[D]), joined, mono(&[B])); // D ⊗ R ⊗ B ⊕ … → D ⊗ R ⊗ B ⊕ D ⊗ B
        let keep = b.wiring(mono(&[D, R, B]), &[1])?;
        let drop = b.discard(mono(&[D, B]));
        let back = b.sum(keep, drop);
        let d = b.compose(w, back)?;
        let tape = b.build(d);
        // the copy of the block that tests `y` has the two strings as extra
        // parameters
        let test = tape
            .blocks()
            .find(|block| block.nodes().any(|n| n.op() == &Op::Gt0))
            .unwrap();
        assert_eq!(test.params(), &[D, R, B]);
        assert_eq!(
            certain(&tape, 0, &[Coin(1), Num(1), Bool(true)]),
            (0, vec![Num(2)])
        );
        assert_eq!(
            certain(&tape, 1, &[Coin(1), Num(-1), Bool(false)]),
            (1, vec![])
        );
        Ok(())
    }

    #[test]
    fn ends_go_where_the_draft_continues() -> Result<(), String> {
        // the sampled guard, then a test of whether it ended in `inl`
        let mut b = Builder::new();
        let guard = b.import(Tape::new(sampled_guard())?); // (R ⊗ D) ⊕ I → R ⊕ I
        let gt0 = b.lift(Op::Gt0);
        let unit = b.id(poly(&[&[]]));
        let rest = b.sum(gt0, unit); // R ⊕ I → B ⊕ I
        let d = b.compose(guard, rest)?;
        let tape = b.build(d);
        assert_eq!(
            meaning(&tape, 0, &[Num(1), Coin(1)]),
            BTreeMap::from([((0, vec![Bool(true)]), 0.25), ((1, vec![]), 0.75)])
        );
        assert_eq!(certain(&tape, 1, &[]), (0, vec![Bool(false)]));
        Ok(())
    }

    #[test]
    fn imports_a_built_tape_again() -> Result<(), String> {
        let mut b = Builder::new();
        let guard = examples::sampled_guard_built(&mut b)?;
        let tape = b.build(guard);
        let again = b.import(tape.clone());
        let twice = b.sum(again, guard);
        let built = b.build(twice);
        assert_eq!(
            built.as_parts().blocks.len(),
            2 * tape.as_parts().blocks.len()
        );
        let other = Tape::new(sampled_guard())?;
        let mut c = Builder::new();
        let x = c.import(other.clone());
        let y = c.import(other);
        let both = c.sum(x, y);
        assert_same_meaning(&built, &c.build(both));
        Ok(())
    }
}
