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
#[derive(Clone)]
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

/// The block `x ⊗ b -> y` of one `Gate`.
fn gate() -> Block<Gate, Sort> {
    let (x, b, y) = (
        Wire::new(Sort::Int),
        Wire::new(Sort::Bool),
        Wire::new(Sort::Int),
    );
    Block::new([x, b], [y], [Term::function(Gate, [y], [x, b])]).unwrap()
}

#[test]
fn the_tensor_product_puts_blocks_side_by_side() {
    let (a, b) = (gate(), gate());
    let (ra, wa) = (a.read().to_vec(), a.write().to_vec());
    let (rb, wb) = (b.read().to_vec(), b.write().to_vec());
    let ab = a * b;

    assert_eq!(ab.read(), [ra.clone(), rb.clone()].concat());
    assert_eq!(ab.write(), [wa.clone(), wb.clone()].concat());
    let (int, bool) = (Sort::Int, Sort::Bool);
    assert_eq!(ab.dom(), Mono::from_iter([int, bool, int, bool]).into());
    assert_eq!(ab.cod(), Mono::from_iter([int, int]).into());
    // the terms of the first block, then those of the second, wired as before
    assert_eq!(ab.len(), 2);
    assert_eq!(ab.get(0).unwrap().read(), ra);
    assert_eq!(ab.get(0).unwrap().write(), wa);
    assert_eq!(ab.get(1).unwrap().read(), rb);
    assert_eq!(ab.get(1).unwrap().write(), wb);
}

#[test]
fn a_block_tensors_with_its_clone() {
    // a clone shares every wire of the block: the product is their disjoint union, the
    // wires of the second factor renamed, wired as before
    let a = gate();
    let (r, w) = (a.read().to_vec(), a.write().to_vec());
    let aa = a.clone() * a;
    assert_eq!(aa.len(), 2);
    assert_eq!(&aa.read()[..2], r.as_slice());
    assert_eq!(&aa.write()[..1], w.as_slice());
    let (r2, w2) = (&aa.read()[2..], &aa.write()[1..]);
    assert!(
        r2.iter()
            .chain(w2)
            .all(|v| !r.contains(v) && !w.contains(v))
    );
    assert_eq!(aa.get(1).unwrap().read(), r2);
    assert_eq!(aa.get(1).unwrap().write(), w2);
}

#[test]
fn the_empty_product_is_the_empty_block() {
    let none: Block<Gate, Sort> = std::iter::empty().product();
    assert!(none.is_empty() && none.read().is_empty() && none.write().is_empty());

    let three: Block<Gate, Sort> = [gate(), gate(), gate()].into_iter().product();
    assert_eq!(three.len(), 3);
    assert_eq!(three.cod(), Mono::from_iter([Sort::Int; 3]).into());
}

/// The instructions synthesised by `skip` and `zero`, of their fixed
/// arities: one output, and for `SKIP` one input of the same sort.
#[derive(Clone, Copy)]
enum Synth {
    Skip(Sort),
    Zero(Sort),
}

impl Boundary for Synth {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        match *self {
            Synth::Skip(s) => Mono::from_iter([s]).into(),
            Synth::Zero(_) => Mono::from_iter([]).into(),
        }
    }

    fn cod(&self) -> Poly<Sort> {
        match *self {
            Synth::Skip(s) | Synth::Zero(s) => Mono::from_iter([s]).into(),
        }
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
fn zero_takes_its_inputs_unread() {
    let dom = Mono::from_iter([Sort::Int, Sort::Bool]);
    let cod = Mono::from_iter([Sort::Bool, Sort::Int, Sort::Bool]);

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

/// The structural blocks of a single sort: `Init`, `Skip`, `Rest` and `Drop`, each the
/// block of one term of the structural operation of the same name.
mod structural {
    use base::differentiable::{Differentiable, T};
    use base::mono;
    use base::mono::{Boundary, Init, Mono, Rest, Skip};
    use dataflow::diagram::Block;

    /// The sorts of the tests: a boolean, discrete, whose tangent is `Zero`, and a real,
    /// whose tangent is `Rate`, its own tangent.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Sort {
        Bool,
        Real,
        Rate,
        Zero,
    }

    impl Differentiable for Sort {
        type Tangent = Sort;

        fn tangent(self) -> Sort {
            match self {
                Sort::Bool | Sort::Zero => Sort::Zero,
                Sort::Real | Sort::Rate => Sort::Rate,
            }
        }
    }

    /// The structural operations of the tests: only a boolean has an initial value.
    #[derive(Clone, Copy, Debug)]
    enum Op {
        Init(Sort),
        Skip(Sort),
        Rest(Sort),
        Drop(Sort),
    }

    impl Boundary for Op {
        type Gen = Sort;

        fn dom(&self) -> Mono<Sort> {
            match *self {
                Op::Skip(x) | Op::Drop(x) => base::mono![x],
                Op::Init(_) | Op::Rest(_) => base::mono![],
            }
        }

        fn cod(&self) -> Mono<Sort> {
            match *self {
                Op::Init(x) | Op::Skip(x) => base::mono![x],
                Op::Rest(x) => base::mono![T(x)],
                Op::Drop(_) => base::mono![],
            }
        }
    }

    impl Init for Op {
        type Error = String;

        fn init(x: Sort) -> Result<Self, String> {
            match x {
                Sort::Bool => Ok(Op::Init(x)),
                _ => Err(format!("{:?} has no initial value", x)),
            }
        }
    }

    impl Skip for Op {
        type Error = std::convert::Infallible;

        fn skip(x: Sort) -> Result<Self, Self::Error> {
            Ok(Op::Skip(x))
        }
    }

    impl Rest for Op {
        type Error = std::convert::Infallible;

        fn rest(x: Sort) -> Result<Self, Self::Error> {
            Ok(Op::Rest(x))
        }
    }

    impl mono::Drop for Op {
        type Error = std::convert::Infallible;

        fn drop(x: Sort) -> Result<Self, Self::Error> {
            Ok(Op::Drop(x))
        }
    }

    type B = Block<Op, Sort>;

    #[test]
    fn init_writes_the_initial_value_reading_nothing() {
        let block = <B as Init>::init(Sort::Bool).unwrap();
        assert_eq!(block.dom(), base::mono![]);
        assert_eq!(block.cod(), base::mono![Sort::Bool]);
        assert_eq!(block.len(), 1);
    }

    #[test]
    fn init_fails_where_its_operation_does() {
        let err = <B as Init>::init(Sort::Real).unwrap_err();
        assert!(err.contains("has no initial value"), "{err}");
    }

    #[test]
    fn skip_reads_and_writes_its_sort() {
        let block = <B as Skip>::skip(Sort::Real).unwrap();
        assert_eq!(block.dom(), base::mono![Sort::Real]);
        assert_eq!(block.cod(), base::mono![Sort::Real]);
        // the term reads the input and writes the output
        let term = block.get(0).unwrap();
        assert_eq!(term.read(), block.read());
        assert_eq!(term.write(), block.write());
    }

    #[test]
    fn rest_writes_the_tangent_reading_nothing() {
        for (x, t) in [(Sort::Real, Sort::Rate), (Sort::Bool, Sort::Zero)] {
            let block = <B as Rest>::rest(x).unwrap();
            assert_eq!(block.dom(), base::mono![]);
            assert_eq!(block.cod(), base::mono![t]);
        }
    }

    #[test]
    fn drop_reads_its_sort_and_writes_nothing() {
        let block = <B as mono::Drop>::drop(Sort::Real).unwrap();
        assert_eq!(block.dom(), base::mono![Sort::Real]);
        assert_eq!(block.cod(), base::mono![]);
        assert_eq!(block.len(), 1);
        assert!(block.get(0).unwrap().write().is_empty());
    }
}
