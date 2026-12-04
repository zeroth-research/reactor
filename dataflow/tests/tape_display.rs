//! Tests for listings: how a tape displays, as plain text.

mod common;

use common::*;
use dataflow::tape::{BlockId, Tape};

#[test]
fn the_sampled_guard_listing() {
    let expected = "\
(R ⊗ D) ⊕ I → R ⊕ I
block b0, entry 0: R ⊗ D
  in v0: R, v1: D
  n0  v2 = gt0(v0)
  n1  v3 = sample(v1)
  r0  end 0 (v0)
  r1  end 1 ()
  r2  bind n1; split v3 ? r0 : r1
  r3  split v2 ? r2 : r1
block b1, entry 1: I
  in (none)
  n2  v0 = 0()
  r4  end 0 (v0)
";
    assert_eq!(Tape::new(sampled_guard()).unwrap().to_string(), expected);
}

#[test]
fn the_joined_listing() {
    let expected = "\
R ⊕ R → R ⊕ I
block b0: R
  in v0: R
  n0  v1 = gt0(v0)
  r0  end 0 (v0)
  r1  end 1 ()
  r2  split v1 ? r0 : r1
block b1, entry 0: R
  in v0: R
  n1  v1 = add(v0, v0)
  r3  jump b0 (v1)
block b2, entry 1: R
  in v0: R
  r4  jump b0 (v0)
";
    assert_eq!(Tape::new(joined()).unwrap().to_string(), expected);
}

#[test]
fn the_empty_tape_listing() {
    assert_eq!(Tape::new(empty()).unwrap().to_string(), "0 → 0\n");
}

#[test]
fn names_every_entry_of_a_shared_block() {
    let listing = Tape::new(shared_entry()).unwrap().to_string();
    assert!(listing.contains("block b0, entries 0, 1: R\n"), "{listing}");
}

#[test]
fn shows_a_block_no_entry_reaches() {
    let mut parts = joined();
    parts.entries = vec![BlockId(1), BlockId(1)];
    let listing = Tape::new(parts).unwrap().to_string();
    assert!(listing.contains("block b2: R\n"), "{listing}");
}

#[test]
fn shows_nodes_with_several_or_no_outputs() {
    let expected = "\
D → R
block b0, entry 0: D
  in v0: D
  n0  () = tick(v0)
  n1  v1 = 1()
  n2  () = tick(v0)
  n3  v2, v3 = fork(v1)
  r0  end 0 (v3)
";
    assert_eq!(Tape::new(ticked_fork()).unwrap().to_string(), expected);
}

#[test]
fn shows_the_binders_of_a_route() {
    let expected = "\
R → R
block b0, entry 0: R
  in v0: R
  n0  v1 = noise(v0)
  n1  v2 = noise(v1)
  r0  bind n0, n1; end 0 (v2)
";
    assert_eq!(Tape::new(double_noise()).unwrap().to_string(), expected);
}
