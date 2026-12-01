//! Tests for the builder: the boundaries of drafts, the misfits it rejects,
//! and the tape each combinator translates to, by its listing and by its
//! meaning.

mod common;

use Val::{B as Bool, D as Coin, R as Num};
use base::poly::Boundary;
use common::*;
use dataflow::tape::{Block, BlockId, Builder, Draft, NodeId, Tape, TapeParts};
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
