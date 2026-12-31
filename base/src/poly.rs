//! Polynomials and boundaries: the types of inputs and outputs (the domain
//! and codomain) of morphism-like objects.
//!
//! The boundary of a morphism is its domain and codomain. We represent the
//! domain and codomain as *polynomials over types*. "Polynomial" is meant
//! as in *algebraic data types*: the variables are base types, and `⊗` and `⊕`
//! build new types from old ones. With a base type `Real`, for example,
//! `Real ⊗ Real` is a pair of reals.
//!
//! More generally, the polynomials are built from base types `G` by two type
//! constructors and the type units. The constructors are
//!
//! - `⊗`, the product: a value of `x ⊗ y` is a value of `x` *and* a value of
//!   `y`, i.e., the tuple `(x, y)` (see [monomials](mod@crate::mono));
//! - `⊕`, the sum: a value of `x ⊕ y` is a value of `x` *or* a value of `y`,
//!   i.e., the variant, like `enum { A(x), B(y) }`.
//!
//! The type units are
//!
//! - `I`, the unit type: the empty product, with exactly one value, like `()`;
//! - `0`, the empty type: the empty sum, with no values, like `enum {}`.
//!
//! For example, `I ⊕ I` has two values and carries no data, like `bool`, and
//! `I ⊕ Real` is either nothing or a real, like `Option<Real>`.
//!
//! # Representation
//!
//! A [`Mono`] is a list of base types and a [`Poly`] is a list of `Mono`s.
//! Concatenation on lists is associative and thus admits a normal form.
//! Operation `⊗` on monomials concatenates their words, so [`Mono`]s are
//! kept in normal form, with the empty word as `I`.
//! Operation `⊕` on polynomials concatenates their lists of summands,
//! so [`Poly`]s are also kept in a normal form, with the empty list as
//! `0`.
//!
//! # Equality
//!
//! Types are compared structurally: two polynomials are equal iff they have
//! the same summands, in the same order, each the same word of base types.
//! Types that are isomorphic but not structurally equal are different: `x ⊕ y`
//! is not `y ⊕ x`, `x ⊗ y` is not `y ⊗ x`, and `I ⊕ I` is not `I`.
//!
//! # Boundaries
//!
//! There are two boundary traits, with methods of the same names:
//! [`mono::Boundary`](crate::mono::Boundary), whose `dom` and `cod` are
//! [`Mono`]s, and [`poly::Boundary`](Boundary), whose `dom` and `cod` are
//! [`Poly`]s. Every monomial boundary is a polynomial boundary too, by a
//! blanket implementation, so a type with a monomial boundary has both `dom`s
//! and both `cod`s.
//!
//! The names coincide on purpose. Code is expected to work in one context,
//! monomial or polynomial, and to import only the `Boundary` of that context;
//! `op.dom()` is then unambiguous. Mixing the two contexts is the exception,
//! and the compiler rejects it unless it is spelled out:
//!
//! - with both traits in scope, `op.dom()` on a type with a monomial boundary
//!   is ambiguous (`E0034`);
//! - in generic code, the bound decides which `dom` the method call `op.dom()`
//!   resolves to, whichever trait is imported.
//!
//! Where both boundaries are needed, import the modules rather than the
//! traits, and name the trait at each call:
//!
//! ```
//! use base::mono::{self, Mono};
//! use base::poly::{self, Poly};
//!
//! struct Swap;
//!
//! impl mono::Boundary for Swap {
//!     type Gen = char;
//!
//!     fn dom(&self) -> Mono<char> {
//!         base::mono!['x', 'y']
//!     }
//!
//!     fn cod(&self) -> Mono<char> {
//!         base::mono!['y', 'x']
//!     }
//! }
//!
//! let m: Mono<char> = mono::Boundary::dom(&Swap);
//! let p: Poly<char> = poly::Boundary::dom(&Swap);
//! assert_eq!(p, Poly::from(m));
//! ```

use crate::mono::Mono;

/// A polynomial type: a sum of product types, `m₁ ⊕ … ⊕ mₖ`. A value is a
/// value of exactly one of the summands. This is like a
/// Rust enum whose variants are tuples, except that the variants are
/// anonymous and told apart by position, so their order is part of the type
/// (see *Equality* in the [module documentation](crate::poly)). The
/// empty sum is the empty type `0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Poly<G>(Vec<Mono<G>>);

/// A product type is a sum type with a single variant.
impl<G> From<Mono<G>> for Poly<G> {
    fn from(m: Mono<G>) -> Self {
        Self(vec![m])
    }
}

/// A sum type of a single variant is that product type. Any other sum type,
/// of several variants or of none, the empty type `0`, is the error.
///
/// The error gives the sum type back, as `TryFrom<Vec<T>>` for arrays gives
/// back the vector: the conversion owns its input, which would otherwise be
/// lost, and there is only one way to fail. It is no [`std::error::Error`].
impl<G> TryFrom<Poly<G>> for Mono<G> {
    type Error = Poly<G>;

    fn try_from(mut p: Poly<G>) -> Result<Self, Self::Error> {
        if p.0.len() == 1 {
            Ok(p.0.pop().expect("one variant"))
        } else {
            Err(p)
        }
    }
}

/// Product types, taken as alternatives in order, form their sum type. No
/// alternatives give the empty type `0`.
impl<G> FromIterator<Mono<G>> for Poly<G> {
    fn from_iter<I: IntoIterator<Item = Mono<G>>>(summands: I) -> Self {
        Self(summands.into_iter().collect())
    }
}

impl<G> std::ops::Add for Mono<G> {
    type Output = Poly<G>;

    /// `⊕` of tuple types: the sum type with the variants `self` and
    /// `other`, in that order.
    fn add(self, other: Self) -> Poly<G> {
        Poly(vec![self, other])
    }
}

impl<G> Poly<G> {
    /// The empty type `0`: the sum with no variants, which has no values —
    /// the impossible boundary (a failed guard).
    pub fn zero() -> Self {
        Self(Vec::new())
    }

    /// The unit type `I`, as a sum: a single variant, the empty tuple.
    pub fn unit() -> Self {
        Self(vec![Mono::unit()])
    }

    /// Whether it is the empty type `0`: the sum with no variants.
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether it is the unit type `I`: a single variant, the empty tuple.
    pub fn is_unit(&self) -> bool {
        matches!(self.0.as_slice(), [m] if m.is_unit())
    }

    /// The number of variants of the sum: 0 for the empty type `0`, 1 for a
    /// product type, the unit type `I` among them.
    #[expect(
        clippy::len_without_is_empty,
        reason = "the empty variant is the empty type, told apart by `is_zero`"
    )]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The variants of the sum, each a product type, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, Mono<G>> {
        self.0.iter()
    }

    /// The variants of the sum, each a product type, in order, as a slice: so
    /// that a sum of a given number of variants can be matched by a slice
    /// pattern, as `[m]`.
    pub fn as_slice(&self) -> &[Mono<G>] {
        &self.0
    }

    /// The sum type with `f` applied to each base type of each variant, in
    /// order. With `f = H::from`, this converts the base types, which a
    /// `From` impl between polynomials cannot do, as it would overlap with
    /// `From<T> for T`.
    pub fn map<H>(self, mut f: impl FnMut(G) -> H) -> Poly<H> {
        Poly(self.0.into_iter().map(|m| m.map(&mut f)).collect())
    }
}

impl<G> IntoIterator for Poly<G> {
    type Item = Mono<G>;
    type IntoIter = std::vec::IntoIter<Mono<G>>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, G> IntoIterator for &'a Poly<G> {
    type Item = &'a Mono<G>;
    type IntoIter = std::slice::Iter<'a, Mono<G>>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<G> std::ops::Add for Poly<G> {
    type Output = Poly<G>;

    /// `⊕` of sum types: the variants of `self` followed by those of
    /// `other`.
    fn add(mut self, other: Self) -> Poly<G> {
        self.0.extend(other.0);
        self
    }
}

// The next trait impl is commented out because the result
// of `(a ⊕ b) ⊗ (c ⊕ d)` depends on whether we distribute from left or right
// (the results are isomorphic but not equal). To avoid bugs and surprises,
// a creator of `Poly` needs to decide how to distribute if it is necessary.
// (The implementation below is right-distribution).
//
// /// Distributing copies base types into several variants, hence `G: Clone`.
// impl<G: Clone> std::ops::Mul for Poly<G> {
//     type Output = Poly<G>;
//
//     /// `⊗` of sum types, distributed into a sum of products: one variant for
//     /// every pair of a variant of `self` and a variant of `other`, in that
//     /// order, so `(a ⊕ b) ⊗ (c ⊕ d) = a ⊗ c ⊕ a ⊗ d ⊕ b ⊗ c ⊕ b ⊗ d`.
//     fn mul(self, other: Self) -> Poly<G> {
//         self.iter()
//             .flat_map(|m| other.iter().map(|n| m.clone() * n.clone()))
//             .collect()
//     }
// }

// The `Sum` impls below fold with `⊕` from its unit, so that empty sums are
// `0`. Because `G` is generic, a `Mono` or a `Poly` may itself be a base
// type, and then more than one impl applies: name the base type of the
// result, as in `.sum::<Poly<Sort>>()`, rather than leaving it as
// `Poly<_>`.

/// `⊕` of base types: the sum type with one variant for each, a tuple of
/// that base type alone, in order. The empty sum is `0`.
impl<G> std::iter::Sum<G> for Poly<G> {
    fn sum<I: Iterator<Item = G>>(summands: I) -> Self {
        Self(summands.map(|g| std::iter::once(g).collect()).collect())
    }
}

/// `⊕` of tuple types: the sum type with them as its variants, in order.
/// The empty sum is `0`.
impl<G> std::iter::Sum<Mono<G>> for Poly<G> {
    fn sum<I: Iterator<Item = Mono<G>>>(summands: I) -> Self {
        Self(summands.collect())
    }
}

/// `⊕` of sum types: the sum type with their variants concatenated, in
/// order. The empty sum is `0`.
impl<G> std::iter::Sum for Poly<G> {
    fn sum<I: Iterator<Item = Self>>(summands: I) -> Self {
        Self(summands.flat_map(|p| p.0).collect())
    }
}

/// A sum type is the Python tuple of its variants, in order, each the tuple
/// of a product type, as a product type is: `(x ⊗ y) ⊕ z` is
/// `((x, y), (z,))`, the unit `I` is `((),)`, and the empty type `0` the
/// empty tuple `()`. Python's operators on tuples, which concatenate and
/// repeat them, are not the operations of the types.
#[cfg(feature = "pyo3")]
impl<'py, G> pyo3::IntoPyObject<'py> for Poly<G>
where
    G: pyo3::IntoPyObject<'py>,
{
    type Target = pyo3::types::PyTuple;
    type Output = pyo3::Bound<'py, pyo3::types::PyTuple>;
    type Error = pyo3::PyErr;

    fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
        pyo3::types::PyTuple::new(py, self.0)
    }
}

/// Prints the variants joined by `⊕`, or `0` for the empty type. Among two
/// or more variants, those of two or more base types are put in parentheses
/// (`(x ⊗ y) ⊕ z`); a single variant is printed as a [`Mono`] (`x ⊗ y`).
impl<G: std::fmt::Display> std::fmt::Display for Poly<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.as_slice() {
            [] => f.write_str("0"),
            [m] => write!(f, "{m}"),
            ms => {
                for (i, m) in ms.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" ⊕ ")?;
                    }
                    if m.as_slice().len() > 1 {
                        write!(f, "({m})")?;
                    } else {
                        write!(f, "{m}")?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// The boundary of a morphism: its domain, [`dom`](Self::dom), and its
/// codomain, [`cod`](Self::cod), both polynomials over the base types
/// [`Gen`](Self::Gen), compared structurally when type-checking (see
/// *Equality* in the [module documentation](crate::poly)).
///
/// When both sides are a single tuple, implement the
/// [monomial boundary](crate::mono::Boundary) instead: this one then
/// follows by a blanket implementation, of a single variant on either side.
///
/// `dom` and `cod` return by value on purpose: the boundary is computed
/// from the morphism on demand, so implementors need not store it.
pub trait Boundary {
    /// The base types, the generators of the polynomials: one type for each
    /// morphism, as its sorts (for a theory's operations).
    type Gen;

    /// The domain: the type of the morphism's inputs.
    fn dom(&self) -> Poly<Self::Gen>;

    /// The codomain: the type of the morphism's outputs.
    fn cod(&self) -> Poly<Self::Gen>;
}

/// A [monomial boundary](crate::mono::Boundary) is the polynomial boundary
/// of a single variant on either side.
///
/// A type with a polynomial boundary of several variants, or of none,
/// implements [`Boundary`] directly instead, which coherence allows as long
/// as it does not also implement the monomial one.
impl<B: crate::mono::Boundary> Boundary for B {
    type Gen = B::Gen;

    fn dom(&self) -> Poly<B::Gen> {
        crate::mono::Boundary::dom(self).into()
    }

    fn cod(&self) -> Poly<B::Gen> {
        crate::mono::Boundary::cod(self).into()
    }
}

/// The identity of `x`: a morphism `x -> x`, keeping the values it reads.
///
/// It is [`mono::Skip`](crate::mono::Skip) for a whole summand, and for types whose boundary
/// is not a monomial.
pub trait Skip: Boundary + Sized {
    /// The failure of [`skip`](Self::skip).
    type Error;

    /// The identity of the summand `x`, or an error if `x` has none.
    fn skip(x: Mono<Self::Gen>) -> Result<Self, Self::Error>;
}

/// The initial values of `x`: a morphism `I -> x`, reading nothing.
///
/// It is [`mono::Init`](crate::mono::Init) for a whole summand, and for types whose
/// boundary is not a monomial.
pub trait Init: Boundary + Sized {
    /// The failure of [`init`](Self::init).
    type Error;

    /// The initial values of the summand `x`, or an error if `x` has none.
    fn init(x: Mono<Self::Gen>) -> Result<Self, Self::Error>;
}

/// The rates of `x` at rest: a morphism `I -> T(x)`, reading nothing and writing the rates
/// of change of values of `x` that nothing drives.
///
/// It is [`mono::Rest`](crate::mono::Rest) for a whole summand, and for types whose
/// boundary is not a monomial.
pub trait Rest: Boundary + Sized
where
    Self::Gen: crate::differentiable::Differentiable<Tangent = Self::Gen>,
{
    /// The failure of [`rest`](Self::rest).
    type Error;

    /// The rates at rest of the summand `x`, or an error if `x` has none.
    fn rest(x: Mono<Self::Gen>) -> Result<Self, Self::Error>;
}

/// The dropping of `x`: a morphism `x -> I`, reading values and writing nothing. It
/// shadows `std::ops::Drop` where it is imported: name it `poly::Drop` there.
///
/// It is [`mono::Drop`](crate::mono::Drop) for a whole summand, and for types whose
/// boundary is not a monomial.
pub trait Drop: Boundary + Sized {
    /// The failure of [`drop`](Self::drop).
    type Error;

    /// The dropping of the summand `x`, or an error if `x` has none.
    fn drop(x: Mono<Self::Gen>) -> Result<Self, Self::Error>;
}

/// The fold of `x`, a morphism `x ⊕ x -> x` that reads a value of either summand and writes
/// it as it is. It forgets which of the two it was, and so joins the two branches of a choice.
///
/// It is to `⊕` what [`mono::Copy`](crate::mono::Copy) is to `⊗`, with the arrow reversed.
pub trait Fold: Boundary + Sized {
    /// The failure of [`fold`](Self::fold).
    type Error;

    /// The fold of the summand `x`, or an error if `x` has none.
    fn fold(x: Mono<Self::Gen>) -> Result<Self, Self::Error>;
}
