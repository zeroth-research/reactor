//! Tests for `Op`, the operations of all theories, and `Sort`, the sorts
//! of all theories.

use base::differentiable::T;
use base::mono;
use base::mono::Mono;
use base::poly::{Boundary, Poly};
use theory::zero::Real0;
use theory::{Bools, Matrix, Reals, Sort};
use theory::{bool::Bool, event, event::Event, int::Int, real, real::Real};

/// A matrix carrying its shape only, enough to compute boundaries.
#[derive(Debug)]
struct Mat([usize; 2]);

impl Matrix for Mat {
    fn shape(&self) -> [usize; 2] {
        self.0
    }
}

impl std::fmt::Display for Mat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mat({:?})", self.0)
    }
}

type Op = theory::Op<Mat>;

#[test]
fn each_sort_is_a_variant_of_any() {
    let r = Real::new_unchecked([2, 3]);
    assert_eq!(Sort::from(r), Sort::Real(r));
    let ev = Event::new();
    assert_eq!(Sort::from(ev), Sort::Event(ev));
    assert_eq!(Sort::from(Real0), Sort::Zero(Real0));
}

#[test]
fn the_subsets_hold_the_matrix_sorts_only() {
    let r = Real::new_unchecked([2, 3]);
    assert_eq!(Reals::try_from(Sort::Real(r)).ok(), Some(Reals::Real(r)));
    assert!(Reals::try_from(Sort::Event(Event::new())).is_err());
    // the subsets are `Copy`, as their sorts are, unlike `Sort`
    let s = Reals::from(r);
    let t = s;
    assert_eq!(s, t);
}

#[test]
fn the_bools_subset_holds_booleans_and_events() {
    let (ev, b) = (Event::new(), Bool::new_unchecked([1, 1]));
    assert_eq!(Bools::try_from(Sort::from(ev)).ok(), Some(Bools::Event(ev)));
    assert_eq!(Bools::try_from(Sort::from(b)).ok(), Some(Bools::Bool(b)));
    assert_eq!(
        Bools::try_from(Sort::Zero(Real0)).ok(),
        Some(Bools::Zero(Real0))
    );
    assert!(Bools::try_from(Sort::from(Real::new_unchecked([1, 1]))).is_err());
    // `Copy`, as its sorts are
    let s = Bools::from(ev);
    let t = s;
    assert_eq!(s, t);
    assert_eq!(s.to_string(), ev.to_string());
}

#[test]
fn tangents_are_taken_within_any() {
    let r = Real::new_unchecked([2, 3]);
    assert_eq!(T(Sort::from(r)), Sort::from(T(r)));
    // the discrete sorts, matrix or scalar, have the same tangent, Real0
    assert_eq!(T(Sort::from(Int::new_unchecked([2, 3]))), Sort::Zero(Real0));
    assert_eq!(T(Sort::from(Event::new())), Sort::Zero(Real0));
    assert_eq!(T(Sort::Zero(Real0)), Sort::Zero(Real0));
}

#[test]
fn the_operations_of_every_theory_lift_their_boundary() {
    // a matrix operation
    let r = Real::new_unchecked([2, 2]);
    let add: Op = real::NRA::from(real::Add::with_dom([r, r]).unwrap()).into();
    let real = Sort::from(r);
    assert_eq!(add.dom(), mono![real.clone(), real.clone()].into());
    assert_eq!(add.cod(), mono![real].into());

    // a scalar operation, whose difference writes a boolean of the shape [1, 1]
    let ev = Event::new();
    let diff = Op::Event(event::Xor::with_dom([ev.into(), ev.into()]).unwrap().into());
    assert_eq!(diff.dom(), mono![Sort::from(ev), Sort::from(ev)].into());
    assert_eq!(
        diff.cod(),
        mono![Sort::from(Bool::new_unchecked([1, 1]))].into()
    );
    assert_eq!(diff.to_string(), "Xor");

    // the zero rate of change of a discrete value writes the one Real0
    let zero = Op::Zero(theory::zero::Zero);
    assert_eq!(zero.dom(), Poly::unit());
    assert_eq!(zero.cod(), mono![Sort::Zero(Real0)].into());
}

/// The sorts of every kind that the structural operations are tested at.
fn sorts() -> [Sort; 3] {
    [
        Real::new_unchecked([2, 3]).into(),
        Event::new().into(),
        Sort::Zero(Real0),
    ]
}

#[test]
fn only_an_event_has_an_initial_value() {
    let e = Event::new();
    let op = <Op as mono::Init>::init(Sort::from(e)).unwrap();
    assert!(matches!(op, Op::Event(event::Op::Even(_))));
    assert_eq!(op.dom(), Poly::unit());
    assert_eq!(op.cod(), mono![Sort::from(e)].into());
    for s in [
        Real::new_unchecked([2, 3]).into(),
        Int::new_unchecked([1, 1]).into(),
        Sort::Zero(Real0),
    ] {
        assert!(<Op as mono::Init>::init(s).is_err());
    }
}

#[test]
fn skip_is_all_of_one_copy_the_identity_of_any_sort() {
    for s in sorts() {
        let op = <Op as mono::Skip>::skip(s.clone()).unwrap();
        assert!(matches!(&op, Op::All(a) if a.n() == 1));
        assert_eq!(op.dom(), mono![s.clone()].into());
        assert_eq!(op.cod(), mono![s].into());
    }
}

#[test]
fn copy_is_all_of_two_copies_of_any_sort() {
    for s in sorts() {
        let op = <Op as mono::Copy>::copy(s.clone()).unwrap();
        assert!(matches!(&op, Op::All(a) if a.n() == 2));
        assert_eq!(op.dom(), mono![s.clone()].into());
        assert_eq!(op.cod(), mono![s; 2].into());
    }
}

#[test]
fn drop_is_all_of_no_copies_reading_any_sort_and_writing_nothing() {
    for s in sorts() {
        let op = <Op as mono::Drop>::drop(s.clone()).unwrap();
        assert!(matches!(&op, Op::All(a) if a.n() == 0));
        assert_eq!(op.dom(), mono![s].into());
        assert_eq!(op.cod(), Poly::unit());
        assert_eq!(op.to_string(), "All");
    }
}

#[test]
fn all_copies_a_sort_n_times() {
    let s: Sort = Real::new_unchecked([2, 3]).into();
    let op = theory::All::new(3, s.clone());
    assert_eq!(op.dom(), mono![s.clone()].into());
    assert_eq!(op.cod(), mono![s.clone(); 3].into());
    assert_eq!((op.n(), op.sort()), (3, s.clone()));
    assert_eq!(op.to_string(), "All");
    // no copies drop the value, and one is the identity
    assert_eq!(theory::All::new(0, s.clone()).cod(), Poly::unit());
    assert_eq!(
        theory::All::new(1, s.clone()).cod(),
        mono![s.clone()].into()
    );
    // the same as given its codomain, which determines it unless empty
    assert_eq!(theory::All::with_cod(mono![s.clone(); 3]).unwrap(), op);
    assert_eq!(
        theory::All::with_cod(mono![s.clone()]).unwrap(),
        theory::All::new(1, s.clone())
    );
    assert!(theory::All::with_cod(Mono::unit()).is_err());
    // copies are of a single sort
    let e: Sort = Event::new().into();
    assert!(theory::All::with_cod(mono![s, e]).is_err());
}

#[test]
fn any_joins_n_branches_of_a_word_into_one() {
    let m = mono![Real::new_unchecked([2, 3]).into(), Event::new().into()];
    let op = theory::Any::new(3, m.clone());
    assert_eq!(op.dom(), m.clone() + m.clone() + m.clone().into());
    assert_eq!(op.cod(), m.clone().into());
    assert_eq!(op.n(), 3);
    assert_eq!(op.to_string(), "Any");
    // no branches read the empty type, and one is the identity
    assert_eq!(theory::Any::new(0, m.clone()).dom(), Poly::zero());
    assert_eq!(theory::Any::new(1, m.clone()).dom(), m.clone().into());
    // the same as given its domain, which determines it unless empty
    assert_eq!(theory::Any::with_dom(op.dom()).unwrap(), op);
    assert_eq!(
        theory::Any::with_dom(m.clone().into()).unwrap(),
        theory::Any::new(1, m.clone())
    );
    assert!(theory::Any::with_dom(Poly::zero()).is_err());
    // the codiagonal of two branches of the empty word joins those of a test
    let test = theory::bool::Test::with_dom([Bool::new_unchecked([1, 1])]).unwrap();
    let join = theory::Any::with_dom(test.cod().map(Sort::from)).unwrap();
    assert_eq!(join, theory::Any::new(2, Mono::unit()));
    assert_eq!(join.cod(), Poly::unit());
    // branches of different words are no domain of a codiagonal
    assert!(theory::Any::with_dom(m.clone() + Mono::unit()).is_err());
}

#[test]
fn the_rate_at_rest_is_the_zero_of_the_tangent() {
    // of a real, the zero matrix of the next degree
    let r = Real::new_unchecked([2, 3]);
    let op = <Op as mono::Rest>::rest(Sort::from(r)).unwrap();
    assert!(matches!(op, Op::Real(real::NRA::Zero(_))));
    assert_eq!(op.dom(), Poly::unit());
    assert_eq!(op.cod(), mono![Sort::from(T(r))].into());
    // of a discrete sort, and of Real0, the only value of Real0
    for s in [
        Int::new_unchecked([2, 3]).into(),
        Event::new().into(),
        Sort::Zero(Real0),
    ] {
        let op = <Op as mono::Rest>::rest(s).unwrap();
        assert!(matches!(op, Op::Zero(_)));
        assert_eq!(op.cod(), mono![Sort::Zero(Real0)].into());
    }
}
