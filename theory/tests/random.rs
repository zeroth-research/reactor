//! Tests for the distributions of `random`: their boundaries, read from the
//! shape of their parameters, and the parameters they reject.

use base::differentiable::T;
use base::mono;
use base::mono::Boundary;
use theory::bool::Bool;
use theory::int::Int;
use theory::random::{Bernoulli, Exponential, Poisson};
use theory::real::Real;

#[test]
fn bernoulli_samples_booleans_of_the_shape_of_its_probabilities() {
    let p = Real::new_unchecked([2, 3]);
    let op = Bernoulli::with_dom([p]).unwrap();
    assert_eq!(op.dom(), mono![p.into()]);
    assert_eq!(op.cod(), mono![Bool::new_unchecked([2, 3]).into()]);
    assert_eq!(
        op,
        Bernoulli::with_cod([Bool::new_unchecked([2, 3])]).unwrap()
    );
    assert_eq!(op.to_string(), "Bernoulli");
}

#[test]
fn exponential_samples_reals_of_the_shape_of_its_rates() {
    let rate = Real::new_unchecked([4, 1]);
    let op = Exponential::with_dom([rate]).unwrap();
    assert_eq!(op.dom(), mono![rate]);
    assert_eq!(op.cod(), mono![rate]);
    assert_eq!(op, Exponential::with_cod([rate]).unwrap());
    assert_eq!(op.to_string(), "Exponential");
}

#[test]
fn poisson_samples_integers_of_the_shape_of_its_rates() {
    let rate = Real::new_unchecked([3, 2]);
    let op = Poisson::with_dom([rate]).unwrap();
    assert_eq!(op.dom(), mono![rate.into()]);
    assert_eq!(op.cod(), mono![Int::new_unchecked([3, 2]).into()]);
    assert_eq!(op, Poisson::with_cod([Int::new_unchecked([3, 2])]).unwrap());
    assert_eq!(op.to_string(), "Poisson");
}

#[test]
fn the_parameters_and_samples_are_plain_reals() {
    let rate = T(Real::new_unchecked([1, 1]));
    assert!(Bernoulli::with_dom([rate]).is_err());
    assert!(Exponential::with_dom([rate]).is_err());
    assert!(Exponential::with_cod([rate]).is_err());
    assert!(Poisson::with_dom([rate]).is_err());
}

#[test]
fn the_distributions_are_operations_of_rand_and_of_all_theories() {
    use theory::{Any, Matrix, Nums, Op};

    /// A matrix carrying its shape only, enough to compute boundaries.
    struct Mat([usize; 2]);

    impl Matrix for Mat {
        fn shape(&self) -> [usize; 2] {
            self.0
        }
    }

    let p = Real::new_unchecked([2, 2]);
    let op = theory::random::Op::from(Bernoulli::with_dom([p]).unwrap());
    assert_eq!(op.dom(), mono![Nums::from(p)]);
    assert_eq!(op.cod(), mono![Bool::new_unchecked([2, 2]).into()]);
    let op = theory::random::Op::from(Poisson::with_dom([p]).unwrap());
    assert_eq!(op.cod(), mono![Int::new_unchecked([2, 2]).into()]);
    let op = theory::random::Op::from(Exponential::with_dom([p]).unwrap());
    assert_eq!(op.cod(), mono![Nums::from(p)]);
    let op: Op<Mat> = op.into();
    assert_eq!(op.dom(), mono![Any::from(p)]);
    assert_eq!(op.cod(), mono![Any::from(p)]);
}
