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
fn boundary_is_the_sorts_of_the_declared_interfaces() {
    let (x, b, y, z) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    // y is written by the first term and read by the second
    let terms = [
        Term::function(Gate, [y], [x, b]),
        Term::function(Gate, [z], [y, b]),
    ];
    let block: Block<Gate, Sort> = Block::new([x, b], [y, z], terms).unwrap();

    assert_eq!(block.read(), [x, b]);
    assert_eq!(block.write(), [y, z]);
    assert_eq!(block.dom(), Mono::from_iter([Sort::Int, Sort::Bool]).into());
    assert_eq!(block.cod(), Mono::from_iter([Sort::Int, Sort::Int]).into());
}

#[test]
fn ports_follow_the_declared_order() {
    // b is created after x, but declared first
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let block: Block<Gate, Sort> =
        Block::new([b, x], [y], [Term::function(Gate, [y], [x, b])]).unwrap();

    assert_eq!(block.read(), [b, x]);
    assert_eq!(block.dom(), Mono::from_iter([Sort::Bool, Sort::Int]).into());
}

#[test]
fn unlisted_writes_are_local() {
    let (x, b, y, z) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    // y is a local temporary: written, read, but not an output
    let terms = [
        Term::function(Gate, [y], [x, b]),
        Term::function(Gate, [z], [y, b]),
    ];
    let block: Block<Gate, Sort> = Block::new([x, b], [z], terms).unwrap();

    assert_eq!(block.write(), [z]);
    assert_eq!(block.cod(), Mono::from_iter([Sort::Int]).into());
}

#[test]
fn inputs_need_not_be_read() {
    let (x, b, y, u) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
    );
    let block: Block<Gate, Sort> =
        Block::new([u, x, b], [y], [Term::function(Gate, [y], [x, b])]).unwrap();

    assert_eq!(block.read(), [u, x, b]);
    assert_eq!(
        block.dom(),
        Mono::from_iter([Sort::Bool, Sort::Int, Sort::Bool]).into()
    );

    // a block of no terms with inputs only
    let no_terms: [Result<Term<Gate, Sort>, String>; 0] = [];
    let block: Block<Gate, Sort> = Block::new([u], [], no_terms).unwrap();
    assert!(block.is_empty());
    assert_eq!(block.dom(), Mono::from_iter([Sort::Bool]).into());
    assert_eq!(block.cod(), Mono::from_iter([]).into());
}

#[test]
fn rejects_reading_an_undeclared_wire() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let terms = [Term::function(Gate, [y], [x, b])];
    assert!(Block::<Gate, Sort>::new([x], [y], terms).is_err());
}

#[test]
fn rejects_writing_an_input() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let terms = [Term::function(Gate, [y], [x, b])];
    assert!(Block::<Gate, Sort>::new([x, b, y], [y], terms).is_err());
}

#[test]
fn rejects_an_unwritten_output() {
    let (x, b, y, u) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
        Wire::new(Sort::Int),
    );
    let terms = [Term::function(Gate, [y], [x, b])];
    assert!(Block::<Gate, Sort>::new([x, b], [y, u], terms).is_err());
}

#[test]
fn inputs_may_repeat_outputs_may_not() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let terms = || [Term::function(Gate, [y], [x, b])];

    // a repeated input is a port of its own
    let block = Block::<Gate, Sort>::new([x, b, x], [y], terms()).unwrap();
    assert_eq!(block.read(), [x, b, x]);
    assert_eq!(
        block.dom(),
        Mono::from_iter([Sort::Int, Sort::Bool, Sort::Int]).into()
    );

    assert!(Block::<Gate, Sort>::new([x, b], [y, y], terms()).is_err());
}

#[test]
fn rejects_writing_a_wire_twice() {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    let terms = [
        Term::function(Gate, [y], [x, b]),
        Term::function(Gate, [y], [x, b]),
    ];
    assert!(Block::<Gate, Sort>::new([x, b], [y], terms).is_err());
}

/// The instructions synthesised by `havoc`, `skip`, and `zero`, of their
/// fixed arities: one output, and for `SKIP` one input of the same sort.
#[derive(Clone, Copy)]
enum Synth {
    Havoc(Sort),
    Skip(Sort),
    Zero(Sort),
}

impl Boundary for Synth {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        match *self {
            Synth::Skip(s) => Mono::from_iter([s]).into(),
            Synth::Havoc(_) | Synth::Zero(_) => Mono::from_iter([]).into(),
        }
    }

    fn cod(&self) -> Poly<Sort> {
        match *self {
            Synth::Havoc(s) | Synth::Skip(s) | Synth::Zero(s) => Mono::from_iter([s]).into(),
        }
    }
}

impl theory::Combinatorial<Sort> for Synth {
    fn havoc(range: &Sort) -> Self {
        Synth::Havoc(*range)
    }
}

impl theory::Sequential<Sort> for Synth {
    fn skip(range: &Sort) -> Self {
        Synth::Skip(*range)
    }
}

impl theory::Differential<Sort> for Synth {
    fn zero(range: &Sort) -> Self {
        Synth::Zero(*range)
    }
}

#[test]
fn havoc_and_zero_take_their_inputs_unread() {
    let dom = Mono::from_iter([Sort::Int, Sort::Bool]);
    let cod = Mono::from_iter([Sort::Bool, Sort::Int, Sort::Bool]);

    let block = Block::<Synth, Sort>::havoc(dom.clone(), cod.clone()).unwrap();
    assert_eq!(block.dom(), dom.clone().into());
    assert_eq!(block.cod(), cod.clone().into());
    assert_eq!(block.len(), 3);

    let block = Block::<Synth, Sort>::zero(dom.clone(), cod.clone()).unwrap();
    assert_eq!(block.dom(), dom.into());
    assert_eq!(block.cod(), cod.into());
    assert_eq!(block.len(), 3);
}

#[test]
fn skip_copies_the_named_inputs() {
    let dom = Mono::from_iter([Sort::Int, Sort::Bool, Sort::Int]);

    // copies the third and the second input, in this order
    let block = Block::<Synth, Sort>::skip(dom.clone(), [2, 1]).unwrap();
    assert_eq!(block.dom(), dom.clone().into());
    assert_eq!(block.cod(), Mono::from_iter([Sort::Int, Sort::Bool]).into());
    assert_eq!(block.len(), 2);
    let first = block.get(0).unwrap();
    assert_eq!(first.read(), [block.read()[2]]);
    assert_eq!(first.write(), [block.write()[0]]);

    // a position out of the domain
    assert!(Block::<Synth, Sort>::skip(dom, [3]).is_err());
}
