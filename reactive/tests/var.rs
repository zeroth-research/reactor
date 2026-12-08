mod common;

use common::Sort;
use reactive::Var;
use std::collections::HashSet;

#[test]
fn variables_are_globally_ordered_by_creation() {
    let x = Var::new(Sort("t"));
    let y = Var::new(Sort("t"));
    let z = Var::new(Sort("t"));

    // the id increases with creation
    assert!(x < y && y < z);
    assert!(x <= x && x == x);

    // sorting recovers the creation order
    let mut vars = [z, x, y];
    vars.sort();
    assert_eq!(vars, [x, y, z]);
}

/// A variable is an identity and a sort: its id is unique, equality and
/// hashing go through it, and the sort takes no part in identity.
#[test]
fn variable_is_an_identity_and_a_sort() {
    let x = Var::new(Sort("real"));
    let y = Var::new(Sort("real"));

    assert_ne!(x.id(), y.id());
    assert_ne!(x, y);
    assert_eq!(x.dtype(), y.dtype());

    // copies are the same variable
    let x2 = x;
    assert_eq!(x, x2);

    // hashing matches equality
    let set: HashSet<Var<Sort>> = [x, y, x2].into_iter().collect();
    assert_eq!(set.len(), 2);
}
