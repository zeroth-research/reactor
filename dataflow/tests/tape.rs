//! Tests for tapes through their public API: what equality, the boundary and
//! the errors show of the combinators. The tests that read the parts of a
//! tape, or run it, are unit tests of its module.

use std::hash::{DefaultHasher, Hash, Hasher};

use base::mono;
use base::mono::Mono;
use base::poly::{self, Poly};
use dataflow::tape::{Boolean, StringDiagram, Tape};

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Sort {
    Int,
    Bool,
}

use Sort::{Bool, Int};

/// `Bool` is the sort that splits branch on.
impl Boolean for Sort {
    fn boolean() -> Self {
        Bool
    }
}

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    /// `Int ⊗ Int → Int`: the sum.
    Add,
    /// `Int ⊗ Int → Int`: the first less the second.
    Sub,
    /// `Int ⊗ Int → Int`: the product.
    Mul,
    /// `Int ⊗ Int → Bool`: whether the first is less than the second.
    Lt,
    /// `Int ⊗ Int → Int`: some function, opaque.
    F,
    /// `Int ⊗ Int → Int`: some other function, opaque.
    G,
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Sub | Op::Mul | Op::Lt | Op::F | Op::G => mono![Int, Int],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match self {
            Op::Add | Op::Sub | Op::Mul | Op::F | Op::G => mono![Int],
            Op::Lt => mono![Bool],
        }
    }
}

/// The diagrams of the tests.
type Diagram = StringDiagram<Sort, Op>;

/// The tapes of the tests.
type T = Tape<Sort, Diagram>;

/// The domain and codomain of `t`.
fn boundary(t: &T) -> (Poly<Sort>, Poly<Sort>) {
    (poly::Boundary::dom(t), poly::Boundary::cod(t))
}

/// The hash of `t`.
fn hash(t: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    t.hash(&mut hasher);
    hasher.finish()
}

/// The tape of one operation.
fn op(op: Op) -> T {
    T::diagram(Diagram::operation(op))
}

/// The identity on a list of summands.
mod identity {
    use super::*;

    #[test]
    fn takes_the_summands_of_a_polynomial() {
        assert_eq!(
            T::identity(mono![Int] + mono![Bool, Int]),
            T::identity([mono![Int], mono![Bool, Int]])
        );
    }

    #[test]
    fn is_the_route_of_every_position_in_order() {
        let summands = mono![Int] + mono![Bool];
        assert_eq!(
            T::route(summands.clone(), [0, 1]).unwrap(),
            T::identity(summands)
        );
    }
}

/// Tapes that send summands to positions.
mod route {
    use super::*;

    #[test]
    fn its_domain_is_the_summands_at_the_positions() {
        let t = T::route(mono![Int] + mono![Bool], [1, 1, 0]).unwrap();
        assert_eq!(
            boundary(&t),
            (
                Poly::from_iter([mono![Bool], mono![Bool], mono![Int]]),
                mono![Int] + mono![Bool]
            )
        );
    }

    #[test]
    fn a_position_out_of_range_is_an_error() {
        assert_eq!(
            T::route(mono![Int] + mono![Bool], [2]).unwrap_err(),
            "position 2 is out of range: the codomain has 2 summands"
        );
    }
}

/// The tapes of a single diagram and of a split.
mod steps {
    use super::*;

    #[test]
    fn a_diagram_goes_from_its_domain_to_its_codomain() {
        assert_eq!(
            boundary(&op(Op::Lt)),
            (mono![Int, Int].into(), mono![Bool].into())
        );
    }

    #[test]
    fn a_split_reads_a_boolean_at_its_position() {
        let t = T::split([Int, Int], 1).unwrap();
        assert_eq!(
            boundary(&t),
            (
                mono![Int, Bool, Int].into(),
                mono![Int, Int] + mono![Int, Int]
            )
        );
    }

    #[test]
    fn a_split_past_the_end_is_an_error() {
        assert_eq!(
            T::split([Int], 2).unwrap_err(),
            "position 2 is out of range: the boolean goes at a position from 0 to 1"
        );
    }
}

/// Equality, which looks past how a tape is stored.
mod equality {
    use super::*;

    #[test]
    fn the_same_tape_built_twice_is_equal_and_hashes_alike() {
        assert_eq!(op(Op::Add), op(Op::Add));
        assert_eq!(hash(&op(Op::Add)), hash(&op(Op::Add)));
    }

    #[test]
    fn different_diagrams_are_not_equal() {
        assert_ne!(op(Op::Add), op(Op::Lt));
    }

    #[test]
    fn splits_at_different_positions_are_not_equal() {
        assert_ne!(T::split([Bool], 0).unwrap(), T::split([Bool], 1).unwrap());
    }
}

/// The test of `Int ⊗ Int` that leaves at the first summand if the first
/// integer is less than the second, and at the second otherwise:
/// `Int ⊗ Int → I ⊕ I`.
fn less_than() -> T {
    op(Op::Lt).compose(T::split([], 0).unwrap()).unwrap()
}

/// Tapes side by side.
mod sum {
    use super::*;

    #[test]
    fn puts_the_summands_of_the_second_after_those_of_the_first() {
        let t = op(Op::Add).sum(less_than());
        assert_eq!(
            boundary(&t),
            (
                mono![Int, Int] + mono![Int, Int],
                Poly::from_iter([mono![Int], mono![], mono![]])
            )
        );
    }

    #[test]
    fn the_empty_tape_is_its_unit() {
        assert_eq!(op(Op::Add).sum(T::identity([])), op(Op::Add));
        assert_eq!(T::identity([]).sum(op(Op::Add)), op(Op::Add));
    }

    #[test]
    fn is_associative() {
        let (a, b, c) = (op(Op::Add), less_than(), op(Op::Lt));
        assert_eq!(a.clone().sum(b.clone()).sum(c.clone()), a.sum(b.sum(c)));
    }
}

/// Tapes in sequence.
mod compose {
    use super::*;

    #[test]
    fn the_identity_is_its_unit_on_either_side() {
        let t = less_than();
        let (dom, cod) = boundary(&t);
        assert_eq!(T::identity(dom).compose(t.clone()).unwrap(), t);
        assert_eq!(t.clone().compose(T::identity(cod)).unwrap(), t);
    }

    #[test]
    fn is_associative() {
        let merge = T::route([mono![]], [0, 0]).unwrap();
        let (a, b) = (op(Op::Lt), T::split([], 0).unwrap());
        assert_eq!(
            a.clone()
                .compose(b.clone())
                .unwrap()
                .compose(merge.clone())
                .unwrap(),
            a.compose(b.compose(merge).unwrap()).unwrap()
        );
    }

    #[test]
    fn of_different_lengths_says_so() {
        assert_eq!(
            less_than().compose(op(Op::Add)).unwrap_err(),
            "the first tape has 2 outputs, but the second has 1 inputs"
        );
    }

    #[test]
    fn of_different_summands_says_so() {
        assert_eq!(
            op(Op::Add).compose(op(Op::Add)).unwrap_err(),
            "output 0 of the first tape and input 0 of the second have different summands"
        );
    }
}

/// The right whisker, which carries values along every summand.
mod whisker {
    use super::*;

    #[test]
    fn appends_the_sorts_to_every_summand_of_the_boundary() {
        let t = less_than().whisker([Bool]);
        assert_eq!(
            boundary(&t),
            (mono![Int, Int, Bool].into(), mono![Bool] + mono![Bool])
        );
    }

    #[test]
    fn of_a_split_keeps_its_position() {
        assert_eq!(
            T::split([Int], 1).unwrap().whisker([Bool]),
            T::split([Int, Bool], 1).unwrap()
        );
    }

    #[test]
    fn of_a_diagram_whiskers_the_diagram() {
        assert_eq!(
            op(Op::Add).whisker([Bool]),
            T::diagram(Diagram::operation(Op::Add).whisker([Bool]))
        );
    }

    #[test]
    fn distributes_over_compose() {
        let (a, b) = (op(Op::Lt), T::split([], 0).unwrap());
        assert_eq!(
            a.clone().compose(b.clone()).unwrap().whisker([Int]),
            a.whisker([Int]).compose(b.whisker([Int])).unwrap()
        );
    }
}

/// The shorthands for common routes.
mod derived {
    use super::*;

    #[test]
    fn merge_is_the_route_of_both_copies_to_one() {
        let p = mono![Int] + mono![Bool];
        assert_eq!(T::merge(p.clone()), T::route(p, [0, 1, 0, 1]).unwrap());
    }

    #[test]
    fn initial_is_the_route_from_no_summand() {
        let t = T::initial(mono![Int] + mono![Bool]);
        assert_eq!(boundary(&t), (Poly::zero(), mono![Int] + mono![Bool]));
    }

    #[test]
    fn swap_exchanges_the_two_lists_of_summands() {
        let t = T::swap([mono![Int]], [mono![Bool], mono![]]);
        assert_eq!(
            boundary(&t),
            (
                Poly::from_iter([mono![Int], mono![Bool], mono![]]),
                Poly::from_iter([mono![Bool], mono![], mono![Int]])
            )
        );
    }

    #[test]
    fn merge_and_initial_are_a_commutative_monoid() {
        let p = || [mono![Int]];
        let id = || T::identity(p());
        let merge = || T::merge(p());
        let initial = || T::initial(p());
        let then = |a: T, b: T| a.compose(b).unwrap();
        assert_eq!(
            then(merge().sum(id()), merge()),
            then(id().sum(merge()), merge())
        );
        assert_eq!(then(initial().sum(id()), merge()), id());
        assert_eq!(then(T::swap(p(), p()), merge()), merge());
    }
}

/// A whole program: `y − x < x · x ? f(y, x) : g(y, x)` on a pair `(x, y)`,
/// with a second way in, a pair `(y, x)` that goes straight to `f`.
mod example {
    use super::*;

    /// The diagram of one operation.
    fn d(op: Op) -> Diagram {
        Diagram::operation(op)
    }

    /// `(x, y) ↦ (y − x < x · x, y, x)`: the condition, then the pair the
    /// branches read.
    fn condition() -> Diagram {
        let spread = Diagram::wiring([Int, Int], [1, 0, 0, 0, 1, 0]).unwrap();
        let compute = d(Op::Sub).tensor(d(Op::Mul)).whisker([Int, Int]);
        let compare = d(Op::Lt).whisker([Int, Int]);
        spread.compose(compute).unwrap().compose(compare).unwrap()
    }

    /// The pair of integers.
    fn pair() -> Mono<Sort> {
        mono![Int, Int]
    }

    /// The program, built step after step from the left.
    fn from_the_left() -> T {
        let enter = T::diagram(condition()).sum(T::identity([pair()]));
        let split = T::split([Int, Int], 0).unwrap().sum(T::identity([pair()]));
        let join_f = T::route([pair(), pair()], [0, 1, 0]).unwrap();
        let branches = T::diagram(d(Op::F)).sum(T::diagram(d(Op::G)));
        let merge = T::merge([mono![Int]]);
        enter
            .compose(split)
            .unwrap()
            .compose(join_f)
            .unwrap()
            .compose(branches)
            .unwrap()
            .compose(merge)
            .unwrap()
    }

    /// The same program, with its parts grouped otherwise: the test and the
    /// split first, the branches with their merge last.
    fn grouped() -> T {
        let test = T::diagram(condition())
            .compose(T::split([Int, Int], 0).unwrap())
            .unwrap();
        let entered = test.sum(T::identity([pair()]));
        let join_f = T::route([pair(), pair()], [0, 1, 0]).unwrap();
        let branches = T::diagram(d(Op::F))
            .sum(T::diagram(d(Op::G)))
            .compose(T::merge([mono![Int]]))
            .unwrap();
        entered.compose(join_f.compose(branches).unwrap()).unwrap()
    }

    #[test]
    fn goes_from_two_pairs_to_an_integer() {
        assert_eq!(
            boundary(&from_the_left()),
            (pair() + pair(), mono![Int].into())
        );
    }

    #[test]
    fn does_not_depend_on_how_its_parts_are_grouped() {
        assert_eq!(from_the_left(), grouped());
    }

    #[test]
    fn differs_from_the_program_with_its_branches_exchanged() {
        let enter = T::diagram(condition()).sum(T::identity([pair()]));
        let split = T::split([Int, Int], 0).unwrap().sum(T::identity([pair()]));
        let join_f = T::route([pair(), pair()], [0, 1, 0]).unwrap();
        let branches = T::diagram(d(Op::G)).sum(T::diagram(d(Op::F)));
        let exchanged = enter
            .compose(split)
            .unwrap()
            .compose(join_f)
            .unwrap()
            .compose(branches)
            .unwrap()
            .compose(T::merge([mono![Int]]))
            .unwrap();
        assert_ne!(from_the_left(), exchanged);
    }
}

/// The case on several booleans, whose branches merge.
mod case {
    use super::*;
    use dataflow::tape::Symmetric;

    #[test]
    fn on_one_boolean_is_the_split_then_the_branches_then_the_merge() {
        let (f, g) = (op(Op::F), op(Op::G));
        let t = T::case([Bool, Int, Int], [0], [1, 2], [f.clone(), g.clone()]).unwrap();
        let expected = T::split([Int, Int], 0)
            .unwrap()
            .compose(f.sum(g))
            .unwrap()
            .compose(T::merge([mono![Int]]))
            .unwrap();
        assert_eq!(t, expected);
    }

    #[test]
    fn goes_from_its_summand_to_the_summand_of_its_cases() {
        let cases = [op(Op::Add), op(Op::Sub), op(Op::Mul), op(Op::F)];
        let t = T::case([Int, Bool, Int, Bool], [3, 1], [2, 0], cases).unwrap();
        assert_eq!(
            boundary(&t),
            (mono![Int, Bool, Int, Bool].into(), mono![Int].into())
        );
    }

    #[test]
    fn with_the_positions_out_of_order_permutes_the_values_first() {
        let (f, g) = (op(Op::F), op(Op::G));
        let t = T::case([Int, Bool, Int], [1], [2, 0], [f.clone(), g.clone()]).unwrap();
        let permutation = Diagram::permutation([Int, Bool, Int], [1, 2, 0]).unwrap();
        let expected = T::diagram(permutation)
            .compose(T::case([Bool, Int, Int], [0], [1, 2], [f, g]).unwrap())
            .unwrap();
        assert_eq!(t, expected);
    }

    #[test]
    fn needs_two_to_the_number_of_conditions_cases() {
        let t = T::case([Bool, Bool, Int, Int], [0, 1], [2, 3], [op(Op::F)]);
        assert_eq!(
            t.unwrap_err(),
            "2 conditions need 2^2 cases, but there are 1"
        );
    }
}
