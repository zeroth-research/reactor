//! Tests for string diagrams through their public API: what equality, the
//! boundary and the errors of composition show of the combinators. The
//! tests that read the parts of a diagram are unit tests of its module.

use base::mono;
use base::mono::Mono;
use dataflow::tape::StringDiagram;

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Sort {
    Int,
    Bool,
}

use Sort::{Bool, Int};

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    /// `Int ⊗ Int → Bool`: whether the first is less than the second.
    Lt,
    /// `I → Int`: the constant.
    Const(i64),
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match self {
            Op::Lt => mono![Int, Int],
            Op::Const(_) => mono![],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match self {
            Op::Const(_) => mono![Int],
            Op::Lt => mono![Bool],
        }
    }
}

/// The diagrams of most tests.
type Diagram = StringDiagram<Sort, Op>;

/// The identity on a list of sorts.
mod identity {
    use super::*;

    #[test]
    fn takes_the_sorts_of_a_monomial() {
        assert_eq!(
            Diagram::identity(mono![Int, Bool]),
            Diagram::identity([Int, Bool])
        );
    }
}

/// Diagrams that rearrange their inputs.
mod wiring {
    use super::*;

    #[test]
    fn of_every_position_in_order_is_the_identity() {
        assert_eq!(
            Diagram::wiring([Int, Bool], [0, 1]),
            Diagram::identity([Int, Bool])
        );
    }

    #[test]
    #[should_panic(expected = "position 2 is out of range: the domain has 2 sorts")]
    fn a_position_out_of_range_panics() {
        let _ = Diagram::wiring([Int, Int], [0, 2]);
    }
}

/// The boundary of a diagram.
mod boundary {
    use super::*;
    use base::mono::Boundary;

    #[test]
    fn of_an_operation_is_the_boundary_of_the_operation() {
        let d = Diagram::operation(Op::Lt);
        assert_eq!((d.dom(), d.cod()), (Op::Lt.dom(), Op::Lt.cod()));
    }

    #[test]
    fn of_the_empty_diagram_is_the_unit() {
        let d = Diagram::identity([]);
        assert_eq!((d.dom(), d.cod()), (mono![], mono![]));
    }
}

/// Equality and hashing.
mod equality {
    use super::*;

    #[test]
    fn different_sorts_are_not_equal() {
        assert_ne!(Diagram::identity([Int]), Diagram::identity([Bool]));
        assert_ne!(
            Diagram::wiring([Int, Bool], []),
            Diagram::wiring([Int, Int], [])
        );
    }

    #[test]
    fn different_labels_are_not_equal() {
        assert_ne!(
            Diagram::operation(Op::Const(1)),
            Diagram::operation(Op::Const(2))
        );
    }
}
