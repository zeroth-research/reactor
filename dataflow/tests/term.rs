//! Tests for terms: their wires are checked against the boundary of their
//! instruction.

use base::mono::Mono;
use base::poly::{Boundary, Poly};
use dataflow::diagram::{Term, Wire};

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sort {
    Bool,
    Int,
}

/// The instruction of the tests, `Int ⊗ Bool → Int`.
struct Gate;

impl Boundary for Gate {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        Mono::from_iter([Sort::Int, Sort::Bool]).into()
    }

    fn cod(&self) -> Poly<Sort> {
        Mono::from_iter([Sort::Int]).into()
    }
}

#[test]
fn function_reads_its_wires_and_mints_those_it_writes() {
    let (x, b) = (Wire::new(Sort::Int), Wire::new(Sort::Bool));
    let term = Term::function(Gate, [x, b]).unwrap();
    assert_eq!(term.read(), [x, b]);
    // one new wire of each sort of the codomain
    assert_eq!(term.write().len(), 1);
    assert_eq!(*term.write()[0].dtype(), Sort::Int);
    assert!(term.write()[0] != x && term.write()[0] != b);
    // another term writes another wire
    assert!(Term::function(Gate, [x, b]).unwrap().write() != term.write());
}

#[test]
fn function_rejects_reading_a_wire_of_the_wrong_sort() {
    let (x, b) = (Wire::new(Sort::Int), Wire::new(Sort::Int));
    assert!(Term::function(Gate, [x, b]).is_err());
}

#[test]
fn constant_rejects_an_instruction_that_reads() {
    assert!(Term::constant(Gate).is_err());
}
