//! Tests for the distributions of `random`: their boundaries, read from the
//! shape of their parameters, and the parameters they reject.

use base::differentiable::T;
use base::mono;
use base::mono::Boundary;
use theory::bool::Bool;
use theory::r#enum::Enum;
use theory::int::Int;
use theory::random::{Bernoulli, Categorical, Exponential, Normal, Poisson};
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
    assert!(Normal::with_dom([rate, rate]).is_err());
    assert!(Normal::with_cod([rate]).is_err());
}

#[test]
fn normal_samples_reals_of_the_shape_of_its_means_and_standard_deviations() {
    let x = Real::new_unchecked([3, 2]);
    let op = Normal::with_dom([x, x]).unwrap();
    assert_eq!(op.dom(), mono![x; 2]);
    assert_eq!(op.cod(), mono![x]);
    assert_eq!(op, Normal::with_cod([x]).unwrap());
    assert_eq!(op.to_string(), "Normal");
    // the means and the standard deviations are of the same shape
    assert!(Normal::with_dom([x, Real::new_unchecked([2, 3])]).is_err());
    let op = theory::random::Op::from(op);
    assert_eq!(op.dom(), mono![theory::Sort::from(x); 2]);
}

#[test]
fn the_distributions_are_operations_of_rand_and_of_all_theories() {
    use theory::{Matrix, Op, Sort};

    /// A matrix carrying its shape only, enough to compute boundaries.
    struct Mat([usize; 2]);

    impl Matrix for Mat {
        fn shape(&self) -> [usize; 2] {
            self.0
        }
    }

    let p = Real::new_unchecked([2, 2]);
    let op = theory::random::Op::from(Bernoulli::with_dom([p]).unwrap());
    assert_eq!(op.dom(), mono![Sort::from(p)]);
    assert_eq!(op.cod(), mono![Bool::new_unchecked([2, 2]).into()]);
    let op = theory::random::Op::from(Poisson::with_dom([p]).unwrap());
    assert_eq!(op.cod(), mono![Int::new_unchecked([2, 2]).into()]);
    let op = theory::random::Op::from(Exponential::with_dom([p]).unwrap());
    assert_eq!(op.cod(), mono![Sort::from(p)]);
    let e = Enum::new(["idle", "busy"]).unwrap();
    let c = theory::random::Op::from(Categorical::with_cod([e.clone()]).unwrap());
    assert_eq!(c.cod(), mono![Sort::from(e)]);
    let op: Op<Mat> = op.into();
    assert_eq!(op.dom(), mono![Sort::from(p)]);
    assert_eq!(op.cod(), mono![Sort::from(p)]);
}

#[test]
fn categorical_samples_a_member_with_the_probability_of_its_scalar() {
    let e = Enum::new(["idle", "busy", "done"]).unwrap();
    let op = Categorical::with_cod([e.clone()]).unwrap();
    assert_eq!(op.dom(), mono![Real::new_unchecked([1, 1]).into(); 3]);
    assert_eq!(op.cod(), mono![e.into()]);
    assert_eq!(op.to_string(), "Categorical");
}

#[test]
fn categorical_tells_its_enumerations_apart() {
    let e = Enum::new(["idle", "busy"]).unwrap();
    let other = Enum::new(["idle", "busy"]).unwrap();
    assert_ne!(
        Categorical::with_cod([e]).unwrap(),
        Categorical::with_cod([other]).unwrap()
    );
}
