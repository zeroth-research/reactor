//! Tests for blocks: their boundary is the sorts of their read and write
//! interfaces.

use base::mono::Mono;
use base::poly::{Boundary, Poly};
use dataflow::diagram::{Block, Term, Wire};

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
fn empty_block_is_unit_to_unit() {
    let block: Block<Gate, Sort> = Block::empty();
    assert_eq!(base::mono::Boundary::dom(&block), Mono::from_iter([]));
    assert_eq!(base::mono::Boundary::cod(&block), Mono::from_iter([]));
}

#[test]
fn boundary_is_the_sorts_of_the_read_and_write_interfaces() {
    let (x, b, y, z) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    // y is written by the first term and read by the second: internal to
    // the read side, so it shows only in the codomain
    let block: Block<Gate, Sort> = Block::try_from_iter([
        Term::function(Gate, [y], [x, b]),
        Term::function(Gate, [z], [y, b]),
    ])
    .unwrap();

    assert_eq!(block.read(), [x, b]);
    assert_eq!(block.write(), [y, z]);
    assert_eq!(block.dom(), Mono::from_iter([Sort::Int, Sort::Bool]).into());
    assert_eq!(block.cod(), Mono::from_iter([Sort::Int, Sort::Int]).into());
}

#[test]
fn ports_follow_wire_order_not_term_order() {
    // b is created before x, so it comes first among the read wires
    let (b, x, y) = (
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    let block: Block<Gate, Sort> =
        Block::try_from_iter([Term::function(Gate, [y], [x, b])]).unwrap();

    assert_eq!(block.read(), [b, x]);
    assert_eq!(block.dom(), Mono::from_iter([Sort::Bool, Sort::Int]).into());
}
