//! Tests for terms: their wires are checked against the boundary of their
//! instruction.

use base::mono::Mono;
use base::ops::Boundary;
use base::poly::Poly;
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
    type Dom = Poly<Sort>;
    type Cod = Poly<Sort>;

    fn dom(&self) -> Poly<Sort> {
        Mono::from_iter([Sort::Int, Sort::Bool]).into()
    }

    fn cod(&self) -> Poly<Sort> {
        Mono::from_iter([Sort::Int]).into()
    }
}

#[test]
fn function_accepts_wires_of_the_sorts_of_its_boundary() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let term = Term::function(Gate, [y], [x, b]).unwrap();
    assert_eq!(term.read(), [x, b]);
    assert_eq!(term.write(), [y]);
}

#[test]
fn function_rejects_reading_a_wire_of_the_wrong_sort() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    assert!(Term::function(Gate, [y], [x, b]).is_err());
}
