//! Finite types: `I ⊕ … ⊕ I`, the outcomes of a choice.

use crate::mono::Mono;
use crate::poly;
use crate::poly::Poly;
use std::ops::{Add, Mul};

/// A finite type of `n` values, `I ⊕ … ⊕ I` with `n` summands, each the empty tuple: the
/// outcome of an `n`-way choice, at one of which a run leaves, the summands numbered from
/// `0` and meaning nothing more; `Fin(1)` is the unit `I`, and `Fin(0)` the empty type
/// `0`. It is the side of a boundary that is a choice, a polynomial by `Into`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fin(pub usize);

/// Converts into a Python tuple of its `n` summands, each the empty tuple, as the
/// polynomial `I ⊕ … ⊕ I` that it is converts.
#[cfg(feature = "pyo3")]
impl<'py> pyo3::IntoPyObject<'py> for Fin {
    type Target = pyo3::types::PyTuple;
    type Output = pyo3::Bound<'py, pyo3::types::PyTuple>;
    type Error = pyo3::PyErr;

    fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
        pyo3::types::PyTuple::new(py, (0..self.0).map(|_| pyo3::types::PyTuple::empty(py)))
    }
}

/// A finite type as a polynomial, over any base types: `I ⊕ … ⊕ I`, its `n` summands.
impl<G> From<Fin> for Poly<G> {
    fn from(Fin(n): Fin) -> Self {
        poly![Mono::unit(); n]
    }
}

/// A polynomial whose summands are all the empty tuple is the finite type of as many
/// values, and any other is given back.
///
/// The error gives the polynomial back, as [`Mono`] does a sum type of other than one
/// variant: there is only one way to fail. It is no [`std::error::Error`].
impl<G> TryFrom<Poly<G>> for Fin {
    type Error = Poly<G>;

    fn try_from(poly: Poly<G>) -> Result<Self, Self::Error> {
        if poly.iter().all(Mono::is_unit) {
            Ok(Fin(poly.len()))
        } else {
            Err(poly)
        }
    }
}

/// A finite type of one value is the unit `I`, the empty tuple, and any other is given
/// back.
///
/// The error gives the finite type back, as [`Mono`] does a sum type of other than one
/// variant: there is only one way to fail. It is no [`std::error::Error`].
impl<G> TryFrom<Fin> for Mono<G> {
    type Error = Fin;

    fn try_from(fin: Fin) -> Result<Self, Self::Error> {
        match fin {
            Fin(1) => Ok(Mono::unit()),
            fin => Err(fin),
        }
    }
}

/// `⊕` of finite types: the finite type of the values of both, `m + n`.
impl Add for Fin {
    type Output = Fin;

    fn add(self, Fin(n): Fin) -> Fin {
        Fin(self.0 + n)
    }
}

/// `⊗` of finite types: the finite type of the pairs of their values, `m · n`, the first
/// outermost.
impl Mul for Fin {
    type Output = Fin;

    fn mul(self, Fin(n): Fin) -> Fin {
        Fin(self.0 * n)
    }
}

/// `⊕` of a finite type and a product type: its `n` summands, then the product type.
impl<G> Add<Mono<G>> for Fin {
    type Output = Poly<G>;

    fn add(self, m: Mono<G>) -> Poly<G> {
        Poly::from(self) + Poly::from(m)
    }
}

/// `⊕` of a product type and a finite type: the product type, then its `n` summands.
impl<G> Add<Fin> for Mono<G> {
    type Output = Poly<G>;

    fn add(self, fin: Fin) -> Poly<G> {
        Poly::from(self) + Poly::from(fin)
    }
}

/// `⊕` of a finite type and a sum type: its `n` summands, then the variants of the sum.
impl<G> Add<Poly<G>> for Fin {
    type Output = Poly<G>;

    fn add(self, p: Poly<G>) -> Poly<G> {
        Poly::from(self) + p
    }
}

/// `⊕` of a sum type and a finite type: the variants of the sum, then its `n` summands.
impl<G> Add<Fin> for Poly<G> {
    type Output = Poly<G>;

    fn add(self, fin: Fin) -> Poly<G> {
        self + Poly::from(fin)
    }
}

/// `⊗` of a finite type and a product type, distributed: the product type, once for each
/// of the `n` values, `m ⊕ … ⊕ m`.
impl<G: Clone> Mul<Mono<G>> for Fin {
    type Output = Poly<G>;

    fn mul(self, m: Mono<G>) -> Poly<G> {
        poly![m.clone(); self.0]
    }
}

/// `⊗` of a product type and a finite type, distributed: the product type, once for each
/// of the `n` values, `m ⊕ … ⊕ m`, carried into either branch of a choice.
impl<G: Clone> Mul<Fin> for Mono<G> {
    type Output = Poly<G>;

    fn mul(self, fin: Fin) -> Poly<G> {
        poly![self.clone(); fin.0]
    }
}
