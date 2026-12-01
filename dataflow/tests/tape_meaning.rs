//! Tests for what hand-written tapes mean, by the exact interpreter of the
//! test theory, which the other tests rely on.

mod common;

use Val::{B as Bool, D as Coin, R as Num};
use common::*;
use dataflow::tape::{Block, BlockId, Tape, TapeParts, Value};
use std::collections::BTreeMap;

#[test]
fn the_sampled_guard_means_what_it_computes() {
    let guard = Tape::new(sampled_guard()).unwrap();
    // x > 0: the sample of a coin showing `true` with probability 1/4
    assert_eq!(
        meaning(&guard, 0, &[Num(1), Coin(1)]),
        BTreeMap::from([((0, vec![Num(1)]), 0.25), ((1, vec![]), 0.75)])
    );
    // x ≤ 0: no sample
    assert_eq!(
        meaning(&guard, 0, &[Num(0), Coin(4)]),
        BTreeMap::from([((1, vec![]), 1.0)])
    );
    assert_eq!(
        meaning(&guard, 1, &[]),
        BTreeMap::from([((0, vec![Num(0)]), 1.0)])
    );
}

#[test]
fn the_program_means_what_it_computes() {
    let program = Tape::new(program()).unwrap();
    // x < y, so new_x = x + 1 = y, which is at the target
    let hit = vec![Num(1), Num(1), Bool(true), Bool(false)];
    assert_eq!(
        meaning(&program, 0, &[Num(0), Num(1), Num(5)]),
        BTreeMap::from([((0, hit), 1.0)])
    );
    // neither x < y nor x < z, so new_x = 0, which is neither y nor z
    let miss = vec![Num(0), Num(0), Bool(false), Bool(false)];
    assert_eq!(
        meaning(&program, 0, &[Num(3), Num(1), Num(2)]),
        BTreeMap::from([((0, miss), 1.0)])
    );
}

#[test]
fn both_entries_of_a_join_test_the_value_they_jump_with() {
    let tape = Tape::new(joined()).unwrap();
    assert_eq!(
        meaning(&tape, 0, &[Num(1)]),
        BTreeMap::from([((0, vec![Num(2)]), 1.0)])
    );
    assert_eq!(
        meaning(&tape, 1, &[Num(-1)]),
        BTreeMap::from([((1, vec![]), 1.0)])
    );
}

#[test]
fn two_samples_of_one_distribution_are_independent() {
    let tape = Tape::new(two_samples()).unwrap();
    // c is false: the first sample, `true` with probability 1/4
    assert_eq!(
        meaning(&tape, 0, &[Coin(1), Bool(false)]),
        BTreeMap::from([
            ((0, vec![Bool(true)]), 0.25),
            ((0, vec![Bool(false)]), 0.75)
        ])
    );
    // c is true: `inr` if the first sample is `true`, else the second
    assert_eq!(
        meaning(&tape, 0, &[Coin(1), Bool(true)]),
        BTreeMap::from([
            ((0, vec![Bool(false)]), 0.75 * 0.75),
            ((0, vec![Bool(true)]), 0.75 * 0.25),
            ((1, vec![]), 0.25),
        ])
    );
}

#[test]
fn a_value_used_twice_is_computed_once() {
    // v(k + 1) = and(vk, vk), 64 times: computing each use again would
    // take 2⁶⁴ steps
    let n = 64;
    let tape = Tape::new(TapeParts {
        cod: poly(&[&[B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 1,
            nodes_end: n,
            routes_end: 1,
        }],
        params: vec![B],
        nodes: (1..=n).map(|k| node(Op::And, 2 * k)).collect(),
        args: (0..n).flat_map(|k| [Value(k), Value(k)]).collect(),
        routes: vec![end(0, 0, 1)],
        bound: vec![],
        outs: values(&[n]),
    })
    .unwrap();
    for x in [false, true] {
        let expected = BTreeMap::from([((0, vec![Bool(x)]), 1.0)]);
        assert_eq!(meaning(&tape, 0, &[Bool(x)]), expected);
    }
}

#[test]
fn a_draw_made_at_another_route_means_the_same() {
    // the sample of the sampled guard made at the root instead of at the
    // split that tests it: since operations are total, a sample nobody
    // reads changes nothing
    let mut parts = sampled_guard();
    parts.routes[2] = split(0, 1, 3, 0, 1);
    let early = Tape::new(parts).unwrap();
    assert_ne!(early, Tape::new(sampled_guard()).unwrap());
    assert_same_meaning(&early, &Tape::new(sampled_guard()).unwrap());
}

#[test]
fn booleans_are_opaque() {
    // the tape does not know that `or` is a disjunction: the two tapes
    // differ, with the same meaning
    let opaque = Tape::new(disjunction(false)).unwrap();
    let nested = Tape::new(disjunction(true)).unwrap();
    assert_ne!(opaque, nested);
    assert_same_meaning(&opaque, &nested);
}
