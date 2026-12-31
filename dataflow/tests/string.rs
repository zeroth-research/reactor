//! Tests of the public API of string diagrams, through equality, boundaries and
//! errors. The tests that read the parts of a diagram are unit tests of its
//! module.

use base::mono;
use base::mono::{Copy, Drop, Mono, Skip};
use dataflow::string::String;

/// The sorts of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Sort {
    Int,
    Bool,
    /// A sort whose values are neither copied nor dropped.
    Key,
}

use Sort::{Bool, Int, Key};

/// The operations of the tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    /// The sum, `Int ⊗ Int → Int`.
    Add,
    /// The opposite, `Int → Int`.
    Neg,
    /// Whether the first is less than the second, `Int ⊗ Int → Bool`.
    Lt,
    /// The negation, `Bool → Bool`.
    Not,
    /// The constant, `I → Int`.
    Const(i64),
    /// The quotient and the remainder, `Int ⊗ Int → Int ⊗ Int`.
    DivMod,
    /// The copy, `x → x ⊗ x`.
    Copy(Sort),
    /// The dropping, `x → I`.
    Drop(Sort),
}

impl mono::Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        match *self {
            Op::Add | Op::Lt | Op::DivMod => mono![Int, Int],
            Op::Neg => mono![Int],
            Op::Not => mono![Bool],
            Op::Const(_) => mono![],
            Op::Copy(x) | Op::Drop(x) => mono![x],
        }
    }

    fn cod(&self) -> Mono<Sort> {
        match *self {
            Op::Add | Op::Neg | Op::Const(_) => mono![Int],
            Op::Lt | Op::Not => mono![Bool],
            Op::DivMod => mono![Int, Int],
            Op::Copy(x) => mono![x; 2],
            Op::Drop(_) => mono![],
        }
    }
}

/// Every sort is copied but `Key`.
impl mono::Copy for Op {
    type Error = &'static str;

    fn copy(x: Sort) -> Result<Self, Self::Error> {
        match x {
            Key => Err("a key is not copied"),
            _ => Ok(Op::Copy(x)),
        }
    }
}

/// Every sort is dropped but `Key`.
impl mono::Drop for Op {
    type Error = &'static str;

    fn drop(x: Sort) -> Result<Self, Self::Error> {
        match x {
            Key => Err("a key is not dropped"),
            _ => Ok(Op::Drop(x)),
        }
    }
}

/// The diagrams of most tests.
type Diagram = String<Sort, Op>;

/// The diagram of one operation.
fn lift(op: Op) -> Diagram {
    Diagram::lift(op)
}

/// The permutation of `sorts` by `order`, which must be one.
fn permutation<const N: usize>(sorts: [Sort; N], order: [usize; N]) -> Diagram {
    Diagram::permutation(sorts, order).expect("a permutation")
}

/// Permutations, and the identity among them.
mod permutations {
    use super::*;

    #[test]
    fn the_identity_takes_the_sorts_of_a_monomial() {
        assert_eq!(
            Diagram::identity(mono![Int, Bool]),
            Diagram::identity([Int, Bool])
        );
    }

    #[test]
    fn every_position_in_order_is_the_identity() {
        let d = permutation([Int, Bool], [0, 1]);
        assert_eq!(d, Diagram::identity([Int, Bool]));
        assert_eq!(permutation([], []), Diagram::identity([]));
    }

    #[test]
    fn swapping_back_is_the_identity() {
        let d = permutation([Int, Bool], [1, 0]).then(permutation([Bool, Int], [1, 0]));
        assert_eq!(d.unwrap(), Diagram::identity([Int, Bool]));
    }

    #[test]
    fn one_after_the_other_is_one_permutation() {
        let d =
            permutation([Int, Bool, Key], [1, 2, 0]).then(permutation([Bool, Key, Int], [1, 0, 2]));
        assert_eq!(d.unwrap(), permutation([Int, Bool, Key], [2, 1, 0]));
    }

    #[test]
    fn an_order_that_is_none_says_why() {
        let error =
            |order: &[usize]| Diagram::permutation([Int, Int], order.iter().copied()).unwrap_err();
        assert_eq!(
            error(&[0, 2]),
            "position 2 is out of range: there are 2 sorts"
        );
        assert_eq!(error(&[1, 1]), "position 1 is given twice");
        assert_eq!(
            error(&[1]),
            "the order gives 1 positions, but there are 2 sorts"
        );
    }
}

/// The boundary of a diagram.
mod boundary {
    use super::*;
    use base::mono::Boundary;

    #[test]
    fn of_an_operation_alone_is_that_of_the_operation() {
        let d = lift(Op::Lt);
        assert_eq!((d.dom(), d.cod()), (Op::Lt.dom(), Op::Lt.cod()));
    }

    #[test]
    fn of_the_empty_diagram_is_the_unit() {
        let d = Diagram::identity([]);
        assert_eq!((d.dom(), d.cod()), (mono![], mono![]));
    }

    #[test]
    fn of_a_permutation_has_the_sorts_in_the_new_order() {
        let d = permutation([Int, Bool, Key], [2, 0, 1]);
        assert_eq!(
            (d.dom(), d.cod()),
            (mono![Int, Bool, Key], mono![Key, Int, Bool])
        );
    }
}

/// Equality.
mod equality {
    use super::*;

    #[test]
    fn different_sorts_are_not_equal() {
        assert_ne!(Diagram::identity([Int]), Diagram::identity([Bool]));
        assert_ne!(Diagram::drop(Int).unwrap(), Diagram::drop(Bool).unwrap());
    }

    #[test]
    fn different_operations_are_not_equal() {
        assert_ne!(lift(Op::Const(1)), lift(Op::Const(2)));
    }

    #[test]
    fn different_orders_of_outputs_are_not_equal() {
        assert_ne!(
            permutation([Int, Int], [1, 0]),
            Diagram::identity([Int, Int])
        );
    }

    #[test]
    fn different_numbers_of_operations_are_not_equal() {
        let twice = lift(Op::Neg).then(lift(Op::Neg)).unwrap();
        assert_ne!(twice, lift(Op::Neg));
    }

    #[test]
    fn independent_operations_in_another_order_are_not_equal() {
        let neg = || lift(Op::Neg);
        let not = || lift(Op::Not);
        let first = neg()
            .tensor(Diagram::identity([Bool]))
            .then(Diagram::identity([Int]).tensor(not()));
        let second = Diagram::identity([Int])
            .tensor(not())
            .then(neg().tensor(Diagram::identity([Bool])));
        assert_ne!(first.unwrap(), second.unwrap());
    }

    /// An operation on this many integers, giving this many, that is equal to
    /// every other.
    #[derive(Debug)]
    struct Alike(usize, usize);

    impl PartialEq for Alike {
        fn eq(&self, _: &Self) -> bool {
            true
        }
    }

    impl mono::Boundary for Alike {
        type Gen = Sort;

        fn dom(&self) -> Mono<Sort> {
            mono![Int; self.0]
        }

        fn cod(&self) -> Mono<Sort> {
            mono![Int; self.1]
        }
    }

    #[test]
    fn different_boundaries_are_not_equal_even_if_the_operations_are() {
        let lift = |dom, cod| String::lift(Alike(dom, cod));
        assert_eq!(lift(1, 2), lift(1, 2));
        assert_ne!(lift(1, 0), lift(0, 1));
        assert_ne!(lift(1, 2), lift(2, 1));
    }
}

/// Sequential and parallel composition.
mod composition {
    use super::*;
    use base::mono::Boundary;

    #[test]
    fn then_has_the_outer_boundary() {
        let d = lift(Op::Lt).then(lift(Op::Not)).unwrap();
        assert_eq!((d.dom(), d.cod()), (mono![Int, Int], mono![Bool]));
    }

    #[test]
    fn then_with_different_lengths_says_so() {
        assert_eq!(
            lift(Op::Neg).then(lift(Op::Add)).unwrap_err(),
            "the first diagram has 1 outputs, but the second has 2 inputs"
        );
    }

    #[test]
    fn then_with_different_sorts_gives_the_first_position() {
        let (f, g) = ([Int, Bool, Int], [Int, Int, Bool]);
        assert_eq!(
            Diagram::identity(f).then(Diagram::identity(g)).unwrap_err(),
            "output 1 of the first diagram and input 1 of the second have different sorts"
        );
    }

    #[test]
    fn then_is_associative_and_the_identity_is_its_unit() {
        let [f, g, h] = [Op::DivMod, Op::Add, Op::Neg].map(lift);
        let left = (f.clone().then(g.clone())).and_then(|fg| fg.then(h.clone()));
        let right = (g.then(h)).and_then(|gh| f.clone().then(gh));
        assert_eq!(left.unwrap(), right.unwrap());
        let id = || Diagram::identity([Int, Int]);
        assert_eq!(id().then(f.clone()).unwrap(), f);
        assert_eq!(f.clone().then(id()).unwrap(), f);
    }

    #[test]
    fn tensor_is_associative_and_the_empty_diagram_is_its_unit() {
        let [f, g, h] = [Op::DivMod, Op::Not, Op::Const(1)].map(lift);
        let left = f.clone().tensor(g.clone()).tensor(h.clone());
        assert_eq!(left, f.clone().tensor(g.tensor(h)));
        assert_eq!(Diagram::identity([]).tensor(f.clone()), f);
        assert_eq!(f.clone().tensor(Diagram::identity([])), f);
    }

    #[test]
    fn values_carried_along_a_sequence_are_carried_along_its_parts() {
        let beside = |d: Diagram| -> Diagram {
            let [left, right] = [Bool, Key].map(|x| Diagram::identity([x]));
            [left, d, right].into_iter().product()
        };
        let sequence = lift(Op::DivMod).then(lift(Op::Add)).unwrap();
        let parts = beside(lift(Op::DivMod)).then(beside(lift(Op::Add)));
        assert_eq!(beside(sequence), parts.unwrap());
    }

    #[test]
    fn the_product_is_the_tensor_of_all_in_order() {
        let [f, g, h] = [Op::DivMod, Op::Not, Op::Const(1)].map(lift);
        let product: Diagram = [f.clone(), g.clone(), h.clone()].into_iter().product();
        assert_eq!(product, f.tensor(g).tensor(h));
        assert_eq!([].into_iter().product::<Diagram>(), Diagram::identity([]));
    }

    #[test]
    fn the_product_of_diagrams_that_may_fail_is_the_first_failure() {
        let drop = |sorts: [Sort; 2]| {
            (sorts.into_iter().map(Diagram::drop)).product::<Result<Diagram, _>>()
        };
        let both = lift(Op::Drop(Int)).tensor(lift(Op::Drop(Bool)));
        assert_eq!(drop([Int, Bool]).unwrap(), both);
        assert_eq!(drop([Int, Key]).unwrap_err(), "\"a key is not dropped\"");
    }
}

/// The structural operations, which the operations have or not.
mod structural {
    use super::*;

    #[test]
    fn skip_is_the_identity_of_any_sort() {
        for x in [Int, Bool, Key] {
            assert_eq!(Diagram::skip(x).unwrap(), Diagram::identity([x]));
        }
    }

    #[test]
    fn a_copy_and_a_drop_are_their_operations_alone() {
        assert_eq!(Diagram::copy(Bool).unwrap(), lift(Op::Copy(Bool)));
        assert_eq!(Diagram::drop(Bool).unwrap(), lift(Op::Drop(Bool)));
    }

    #[test]
    fn they_fail_where_their_operation_does() {
        assert_eq!(Diagram::copy(Key).unwrap_err(), "\"a key is not copied\"");
        assert_eq!(Diagram::drop(Key).unwrap_err(), "\"a key is not dropped\"");
    }

    #[test]
    fn copying_the_first_copy_is_not_copying_the_second() {
        let copy = || Diagram::copy(Int).unwrap();
        let first = copy().then(copy().tensor(Diagram::identity([Int])));
        let second = copy().then(Diagram::identity([Int]).tensor(copy()));
        assert_ne!(first.unwrap(), second.unwrap());
    }

    #[test]
    fn a_copy_dropped_is_not_the_identity() {
        let drop = Diagram::identity([Int]).tensor(Diagram::drop(Int).unwrap());
        let d = Diagram::copy(Int).unwrap().then(drop).unwrap();
        assert_ne!(d, Diagram::identity([Int]));
    }
}

/// The rate at rest, for sorts that have a tangent.
mod rest {
    use base::differentiable::Differentiable;
    use base::mono;
    use base::mono::{Boundary, Mono, Rest};
    use dataflow::string::String;

    /// The sort of a real derived this many times.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Real(usize);

    impl Differentiable for Real {
        type Tangent = Real;

        fn tangent(self) -> Real {
            Real(self.0 + 1)
        }
    }

    /// The constant zero of a sort, `I → x`.
    #[derive(Debug, PartialEq)]
    struct Zero(Real);

    impl Boundary for Zero {
        type Gen = Real;

        fn dom(&self) -> Mono<Real> {
            mono![]
        }

        fn cod(&self) -> Mono<Real> {
            mono![self.0]
        }
    }

    /// Only a real that is not derived has a rate at rest.
    impl Rest for Zero {
        type Error = &'static str;

        fn rest(x: Real) -> Result<Self, Self::Error> {
            match x {
                Real(0) => Ok(Zero(x.tangent())),
                _ => Err("a derivative has no rate"),
            }
        }
    }

    #[test]
    fn is_its_operation_alone() {
        let d = String::<Real, Zero>::rest(Real(0)).unwrap();
        assert_eq!(d, String::lift(Zero(Real(1))));
        assert_eq!((d.dom(), d.cod()), (mono![], mono![Real(1)]));
    }

    #[test]
    fn fails_where_its_operation_does() {
        assert_eq!(
            String::<Real, Zero>::rest(Real(1)).unwrap_err(),
            "\"a derivative has no rate\""
        );
    }
}
