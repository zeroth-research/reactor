//! The booleans, `I ⊕ I`, as a type: the finite type of two values.

use crate::fin::Fin;
use crate::mono::Mono;
use crate::poly::Poly;
use std::ops::{Add, Mul};

/// The booleans, `I ⊕ I`, as a type: the finite type of two values, [`Fin`]`(2)`, where
/// summand `0` is true and summand `1` false, as every test makes its choice and every
/// branch reads it; the side of a boundary that is the booleans, a finite type and a
/// polynomial by `Into`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bool;

/// Converts into a Python tuple of its two summands, each the empty tuple, true and then
/// false, as the finite type of two values that it is converts.
#[cfg(feature = "pyo3")]
impl<'py> pyo3::IntoPyObject<'py> for Bool {
    type Target = pyo3::types::PyTuple;
    type Output = pyo3::Bound<'py, pyo3::types::PyTuple>;
    type Error = pyo3::PyErr;

    fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
        Fin::from(self).into_pyobject(py)
    }
}

/// The booleans as a finite type: of two values.
impl From<Bool> for Fin {
    fn from(_: Bool) -> Self {
        Fin(2)
    }
}

/// A finite type of two values is the booleans, and any other is given back.
///
/// The error gives the finite type back, as [`Mono`] does a sum type
/// of other than one variant: there is only one way to fail. It is no
/// [`std::error::Error`].
impl TryFrom<Fin> for Bool {
    type Error = Fin;

    fn try_from(fin: Fin) -> Result<Self, Self::Error> {
        match fin {
            Fin(2) => Ok(Bool),
            fin => Err(fin),
        }
    }
}

/// The booleans as a polynomial, over any base types: `I ⊕ I`, by the finite type.
impl<G> From<Bool> for Poly<G> {
    fn from(_: Bool) -> Self {
        Fin::from(Bool).into()
    }
}

/// A polynomial of two summands, each the empty tuple, is the booleans, and any other is
/// given back.
///
/// The error gives the polynomial back, as [`Mono`] does a sum type of
/// other than one variant: there is only one way to fail. It is no
/// [`std::error::Error`].
impl<G> TryFrom<Poly<G>> for Bool {
    type Error = Poly<G>;

    fn try_from(poly: Poly<G>) -> Result<Self, Self::Error> {
        // a finite type of other than two values gives back the same polynomial
        Bool::try_from(Fin::try_from(poly)?).map_err(Poly::from)
    }
}

/// `⊕` of the booleans with themselves: the finite type of four values.
impl Add for Bool {
    type Output = Fin;

    fn add(self, other: Bool) -> Fin {
        Fin::from(self) + Fin::from(other)
    }
}

/// `⊗` of the booleans with themselves: the finite type of four values, the pairs of
/// booleans, the first outermost, true and true, true and false, false and true, false
/// and false.
impl Mul for Bool {
    type Output = Fin;

    fn mul(self, other: Bool) -> Fin {
        Fin::from(self) * Fin::from(other)
    }
}

/// `⊕` of the booleans and a finite type: their two summands, then its.
impl Add<Fin> for Bool {
    type Output = Fin;

    fn add(self, fin: Fin) -> Fin {
        Fin::from(self) + fin
    }
}

/// `⊕` of a finite type and the booleans: its summands, then their two.
impl Add<Bool> for Fin {
    type Output = Fin;

    fn add(self, b: Bool) -> Fin {
        self + Fin::from(b)
    }
}

/// `⊗` of the booleans and a finite type: the pairs of a boolean and a value, the boolean
/// outermost.
impl Mul<Fin> for Bool {
    type Output = Fin;

    fn mul(self, fin: Fin) -> Fin {
        Fin::from(self) * fin
    }
}

/// `⊗` of a finite type and the booleans: the pairs of a value and a boolean, the value
/// outermost.
impl Mul<Bool> for Fin {
    type Output = Fin;

    fn mul(self, b: Bool) -> Fin {
        self * Fin::from(b)
    }
}

/// `⊕` of the booleans and a product type: their two summands, then the product type.
impl<G> Add<Mono<G>> for Bool {
    type Output = Poly<G>;

    fn add(self, m: Mono<G>) -> Poly<G> {
        Fin::from(self) + m
    }
}

/// `⊕` of a product type and the booleans: the product type, then their two summands.
impl<G> Add<Bool> for Mono<G> {
    type Output = Poly<G>;

    fn add(self, b: Bool) -> Poly<G> {
        self + Fin::from(b)
    }
}

/// `⊕` of the booleans and a sum type: their two summands, then the variants of the sum.
impl<G> Add<Poly<G>> for Bool {
    type Output = Poly<G>;

    fn add(self, p: Poly<G>) -> Poly<G> {
        Fin::from(self) + p
    }
}

/// `⊕` of a sum type and the booleans: the variants of the sum, then their two summands.
impl<G> Add<Bool> for Poly<G> {
    type Output = Poly<G>;

    fn add(self, b: Bool) -> Poly<G> {
        self + Fin::from(b)
    }
}

/// `⊗` of the booleans and a product type, distributed: the product type when true, then
/// when false, `m ⊕ m`.
impl<G: Clone> Mul<Mono<G>> for Bool {
    type Output = Poly<G>;

    fn mul(self, m: Mono<G>) -> Poly<G> {
        Fin::from(self) * m
    }
}

/// `⊗` of a product type and the booleans, distributed: the product type when true, then
/// when false, `m ⊕ m`, carried into either branch of a test.
impl<G: Clone> Mul<Bool> for Mono<G> {
    type Output = Poly<G>;

    fn mul(self, b: Bool) -> Poly<G> {
        self * Fin::from(b)
    }
}
