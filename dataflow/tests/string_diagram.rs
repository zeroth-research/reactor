//! Tests for string diagrams through their public API: what equality, the
//! boundary and the errors of composition show of the combinators. The
//! tests that read the parts of a diagram are unit tests of its module.

use base::mono;
use base::mono::Mono;
use base::ops::Boundary;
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
    /// `Int ⊗ Int → Int`: the sum.
    Add,
    /// `Int → Int`: the opposite.
    Neg,
    /// `Int ⊗ Int → Bool`: whether the first is less than the second.
    Lt,
    /// `Bool → Bool`: the negation.
    Not,
    /// `I → Int`: the constant.
    Const(i64),
    /// `Int ⊗ Int → Int ⊗ Int`: the quotient and the remainder.
    DivMod,
}

impl Boundary for Op {
    type Gen = Sort;
    type Dom = Mono<Sort>;
    type Cod = Mono<Sort>;

    fn dom(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Lt | Op::DivMod => mono![Int, Int],
            Op::Neg => mono![Int],
            Op::Not => mono![Bool],
            Op::Const(_) => mono![],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Neg | Op::Const(_) => mono![Int],
            Op::Lt | Op::Not => mono![Bool],
            Op::DivMod => mono![Int, Int],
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
            Diagram::wiring([Int, Bool], [0, 1]).unwrap(),
            Diagram::identity([Int, Bool])
        );
    }

    #[test]
    fn a_position_out_of_range_is_an_error() {
        assert_eq!(
            Diagram::wiring([Int, Int], [0, 2, 3]).unwrap_err(),
            "position 2 is out of range: the domain has 2 sorts"
        );
    }
}

/// The boundary of a diagram.
mod boundary {
    use super::*;
    use base::ops::Boundary;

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
            Diagram::wiring([Int, Bool], []).unwrap(),
            Diagram::wiring([Int, Int], []).unwrap()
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

/// Sequential composition, which fails if the boundaries do not match.
mod compose {
    use super::*;
    use base::ops::Boundary;

    #[test]
    fn of_matching_diagrams_has_the_outer_boundary() {
        let d = (Diagram::operation(Op::Lt))
            .compose(Diagram::operation(Op::Not))
            .unwrap();
        assert_eq!((d.dom(), d.cod()), (mono![Int, Int], mono![Bool]));
    }

    #[test]
    fn of_different_lengths_says_so() {
        let error = Diagram::operation(Op::Neg)
            .compose(Diagram::operation(Op::Add))
            .unwrap_err();
        assert_eq!(
            error,
            "the first diagram has 1 outputs, but the second has 2 inputs"
        );
    }

    #[test]
    fn of_different_sorts_gives_the_first_position() {
        let f = Diagram::identity([Int, Bool, Int]);
        let g = Diagram::identity([Int, Int, Bool]);
        assert_eq!(
            f.compose(g).unwrap_err(),
            "output 1 of the first diagram and input 1 of the second have different sorts"
        );
    }
}

/// The derived combinators: copy, discard, swap and whisker.
mod derived {
    use super::*;

    #[test]
    fn copy_of_no_sorts_is_the_empty_diagram() {
        assert_eq!(Diagram::copy([]), Diagram::identity([]));
    }

    #[test]
    fn swap_with_nothing_is_the_identity() {
        assert_eq!(
            Diagram::swap([Int, Bool], []),
            Diagram::identity([Int, Bool])
        );
        assert_eq!(
            Diagram::swap([], [Int, Bool]),
            Diagram::identity([Int, Bool])
        );
    }

    #[test]
    fn swapping_back_is_the_identity() {
        let d = Diagram::swap([Int], [Bool, Bool])
            .compose(Diagram::swap([Bool, Bool], [Int]))
            .unwrap();
        assert_eq!(d, Diagram::identity([Int, Bool, Bool]));
    }

    #[test]
    fn whisker_by_nothing_changes_nothing() {
        let d = Diagram::operation(Op::DivMod);
        assert_eq!(d.clone().whisker([]), d);
    }

    #[test]
    fn whisker_twice_is_whisker_by_both() {
        let d = Diagram::operation(Op::Neg);
        assert_eq!(
            d.clone().whisker([Int]).whisker([Bool]),
            d.whisker([Int, Bool])
        );
    }
}
