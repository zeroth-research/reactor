/*!
# Random

Defines one type per probability distribution, each an operation that
samples a value of its distribution, pointwise, from parameters it reads as
plain real matrices, of degree 0:

- [`Bernoulli`] — reads the probabilities `p` of an `[m, n]` real matrix,
  and writes the boolean matrix of the same shape, each entry true with the
  probability of its own entry of `p`.
- [`Exponential`] — reads the rates `λ` of an `[m, n]` real matrix, and
  writes the real matrix of the same shape, each entry exponentially
  distributed with the rate of its own entry of `λ`, of mean `1 / λ`.
- [`Normal`] — reads the means `μ` and the standard deviations `σ` of two
  `[m, n]` real matrices, and writes the real matrix of the same shape, each
  entry normally distributed with the mean and the standard deviation of its
  own entries of `μ` and `σ`.
- [`Poisson`] — reads the rates `λ` of an `[m, n]` real matrix, and writes
  the integer matrix of the same shape, each entry Poisson distributed with
  the rate of its own entry of `λ`: the number of events in a unit of time,
  of mean `λ`.
- [`Categorical`] — reads the probabilities `p₀, …, pₙ₋₁` of `n` real
  scalars, of the shape `[1, 1]`, one per member of an enumeration of `n`
  members, in the order of their declaration, and writes a value of that
  enumeration, each member with its own probability.

The entries are sampled independently. The parameters are read, rather than
held as constants, so that a distribution can depend on the state; their
ranges, `0 ≤ p ≤ 1`, `λ > 0`, `σ > 0` and, for [`Categorical`], `Σ pᵢ = 1`,
are not checked by the sorts.

As [`Bernoulli`] writes booleans, its boundary is in [`Reals`], the sorts of
the theory of reals, as that of the comparisons is; as [`Poisson`] writes
integers, its boundary is in [`Nums`], the sorts of both kinds of numbers;
as [`Categorical`] reads reals and writes an enumeration, its boundary is in
[`EReals`], the sorts of the reals extended with the enumerations. [`Op`]
gathers the distributions, with their boundary in [`Sort`], as no smaller
subset holds both the integers and the enumerations.
*/

use crate::bool::Bool;
use crate::r#enum::Enum;
use crate::int::Int;
use crate::real::Real;
use crate::{EReals, Nums, Reals, Sort};
use base::mono;
use base::mono::Mono;
use derive_more::{Display, From};
#[cfg(feature = "pyo3")]
use pyo3::prelude::*;

/// The pointwise Bernoulli distribution: reads the probabilities `p` of an
/// `[m, n]` real matrix, and writes an `[m, n]` boolean matrix, each entry
/// independently true with the probability of its entry of `p`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Bernoulli")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.random")
)]
pub struct Bernoulli {
    shape: [usize; 2],
}

impl Bernoulli {
    /// The distribution reading the probabilities of `dom`; fails unless they
    /// are a plain real matrix, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Bernoulli { shape: s.shape() })
    }

    /// The distribution writing the boolean matrix of `cod`.
    pub fn with_cod(cod: [Bool; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Bernoulli { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Bernoulli {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: Real, cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom([dom]), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: the probabilities.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::new_unchecked(self.shape).into()]
    }

    /// The sorts it writes, as a tuple: the samples.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Bernoulli, Reals);

/// The pointwise exponential distribution: reads the rates `λ` of an
/// `[m, n]` real matrix, and writes an `[m, n]` real matrix, each entry
/// independently exponentially distributed with the rate of its entry of `λ`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Exponential")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.random")
)]
pub struct Exponential {
    shape: [usize; 2],
}

impl Exponential {
    /// The distribution reading the rates of `dom`; fails unless they are a
    /// plain real matrix, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Exponential { shape: s.shape() })
    }

    /// The distribution writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Exponential { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Exponential {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: Real, cod: Option<Real>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom([dom]), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: the rates.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple: the samples.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Exponential, Real);

/// The pointwise normal distribution: reads the means `μ` and the standard
/// deviations `σ` of two `[m, n]` real matrices, and writes an `[m, n]` real
/// matrix, each entry independently normally distributed with the mean and
/// the standard deviation of its entries of `μ` and `σ`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Normal")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.random")
)]
pub struct Normal {
    shape: [usize; 2],
}

impl Normal {
    /// The distribution reading the means and the standard deviations of
    /// `dom`, in this order; fails unless they are two plain real matrices,
    /// of degree 0, of the same shape.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let [mean, std] = dom;
        if mean != std || mean.degree() != 0 {
            return Err(crate::unexpected_dom(
                "2 plain real matrices of the same shape, of degree 0",
                &dom,
            ));
        }
        Ok(Normal {
            shape: mean.shape(),
        })
    }

    /// The distribution writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Normal { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Normal {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`, the means and the standard deviations; its
    /// codomain `cod`, when given, must be the one it writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Real>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: the means, then the standard
    /// deviations.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape); 2]
    }

    /// The sorts it writes, as a tuple: the samples.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Normal, Real);

/// The pointwise Poisson distribution: reads the rates `λ` of an `[m, n]`
/// real matrix, and writes an `[m, n]` integer matrix, each entry
/// independently Poisson distributed with the rate of its entry of `λ`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Poisson")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.random")
)]
pub struct Poisson {
    shape: [usize; 2],
}

impl Poisson {
    /// The distribution reading the rates of `dom`; fails unless they are a
    /// plain real matrix, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Poisson { shape: s.shape() })
    }

    /// The distribution writing the integer matrix of `cod`.
    pub fn with_cod(cod: [Int; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Poisson { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Poisson {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: Real, cod: Option<Int>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom([dom]), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: the rates.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Nums> {
        mono![Real::new_unchecked(self.shape).into()]
    }

    /// The sorts it writes, as a tuple: the samples.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Nums> {
        mono![Int::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Poisson, Nums);

/// The categorical distribution: reads the probabilities `p₀, …, pₙ₋₁` of
/// `n` real scalars, of the shape `[1, 1]`, and writes a value of an
/// enumeration of `n` members, the `i`-th member, in the order of their
/// declaration, with the probability `pᵢ`.
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Categorical")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.random")
)]
pub struct Categorical {
    sort: Enum,
}

impl Categorical {
    /// The distribution writing the enumeration of `cod`, reading one
    /// probability per member.
    pub fn with_cod(cod: [Enum; 1]) -> Result<Self, crate::Error> {
        let [sort] = cod;
        Ok(Categorical { sort })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Categorical {
    /// Python builds it from its codomain `cod`, the enumeration, which
    /// determines its domain, one real scalar per member.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (cod))]
    fn py_new(cod: Enum) -> Result<Self, crate::Error> {
        Self::with_cod([cod])
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: the probabilities, one real scalar per
    /// member of its enumeration.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<EReals> {
        mono![Real::new_unchecked([1, 1]).into(); self.sort.len()]
    }

    /// The sorts it writes, as a tuple: the sample, a value of its
    /// enumeration.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<EReals> {
        mono![self.sort.clone().into()]
    }
}

impl_boundary!(Categorical, EReals);

/// The probability distributions, with their boundary in [`Sort`].
#[derive(Clone, PartialEq, Debug, Eq, From, Display)]
pub enum Op {
    Bernoulli(Bernoulli),
    Exponential(Exponential),
    Normal(Normal),
    Poisson(Poisson),
    Categorical(Categorical),
}

impl_boundary!(Op, Sort; Bernoulli, Exponential, Normal, Poisson, Categorical);

/// Extracts a distribution from an instance of its class.
#[cfg(feature = "pyo3")]
impl<'a, 'py> FromPyObject<'a, 'py> for Op {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(op) = ob.extract::<Bernoulli>() {
            return Ok(Op::Bernoulli(op));
        }
        if let Ok(op) = ob.extract::<Exponential>() {
            return Ok(Op::Exponential(op));
        }
        if let Ok(op) = ob.extract::<Normal>() {
            return Ok(Op::Normal(op));
        }
        if let Ok(op) = ob.extract::<Poisson>() {
            return Ok(Op::Poisson(op));
        }
        if let Ok(op) = ob.extract::<Categorical>() {
            return Ok(Op::Categorical(op));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a probability distribution, got {}",
            ob.get_type()
        )))
    }
}

/// Converts a distribution into an instance of its class.
#[cfg(feature = "pyo3")]
impl<'py> IntoPyObject<'py> for Op {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Op::Bernoulli(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Exponential(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Normal(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Poisson(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Categorical(op) => op.into_pyobject(py).map(Bound::into_any),
        }
    }
}
