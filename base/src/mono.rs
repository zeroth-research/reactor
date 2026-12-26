//! Monomials: product types, the tuples of words of base types.
//!
//! A monomial over base types `G` is built by `⊗` from them and the unit
//! type `I`:
//!
//! - `⊗`, the product: a value of `x ⊗ y` is a value of `x` *and* a value of
//!   `y`, i.e., the tuple `(x, y)`;
//! - `I`, the unit type: the empty product, with exactly one value, like `()`.
//!
//! # Representation
//!
//! A [`Mono`] is a list of base types. Concatenation on lists is associative
//! and thus admits a normal form. Operation `⊗` on monomials concatenates
//! their words, so [`Mono`]s are kept in normal form, with the empty word as
//! `I`.
//!
//! # Equality
//!
//! Monomials are compared structurally: two monomials are equal iff they are
//! the same word of base types. Monomials that are isomorphic but not
//! structurally equal are different: `x ⊗ y` is not `y ⊗ x`.
//!
//! Sums of monomials are [polynomials](crate::poly).

use crate::differentiable::Differentiable;

/// A product type: the tuple of a word of base types, `g₁ ⊗ … ⊗ gₙ`. A value
/// has one component of each base type, in order, all at once; the
/// components are positional, as in an anonymous tuple. The empty word is
/// the unit type `I`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mono<G>(Vec<G>);

impl<G> Mono<G> {
    /// The unit type `I`: the empty tuple. It has exactly one value, and it
    /// is the unit of `⊗`.
    pub fn unit() -> Self {
        Self(Vec::new())
    }

    /// Whether it is the unit type `I`: the empty tuple, of no base types. A
    /// product type is never the empty type `0`, so it has no `is_zero`.
    pub fn is_unit(&self) -> bool {
        self.0.is_empty()
    }

    /// The number of base types of the tuple, its components: 0 for the unit
    /// type `I`.
    #[expect(
        clippy::len_without_is_empty,
        reason = "the empty tuple is the unit type, told apart by `is_unit`"
    )]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The base types of the tuple, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, G> {
        self.0.iter()
    }

    /// The base types of the tuple, in order, as a slice: so that a tuple of
    /// a given length can be matched by a slice pattern, as `[x, y]`.
    pub fn as_slice(&self) -> &[G] {
        &self.0
    }

    /// The tuple type with `f` applied to each base type, in order. With
    /// `f = H::from`, this converts the base types, which a `From` impl
    /// between monomials cannot do, as it would overlap with `From<T> for T`.
    pub fn map<H>(self, f: impl FnMut(G) -> H) -> Mono<H> {
        Mono(self.0.into_iter().map(f).collect())
    }
}

/// The base type at position `index` of the tuple, its component there; panics when the
/// tuple has no component there, as indexing a slice does.
impl<G> std::ops::Index<usize> for Mono<G> {
    type Output = G;

    fn index(&self, index: usize) -> &G {
        &self.0[index]
    }
}

impl<G> IntoIterator for Mono<G> {
    type Item = G;
    type IntoIter = std::vec::IntoIter<G>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, G> IntoIterator for &'a Mono<G> {
    type Item = &'a G;
    type IntoIter = std::slice::Iter<'a, G>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// A word of base types is the tuple type of them, in order.
impl<G> FromIterator<G> for Mono<G> {
    fn from_iter<I: IntoIterator<Item = G>>(word: I) -> Self {
        Self(word.into_iter().collect())
    }
}

/// The base types of a tuple of length `N`, in order, each converted to `H`, as
/// an array: so that an operation of a given arity can take them. It fails on
/// any other length, and on the first base type that does not convert.
impl<G, H, const N: usize> TryFrom<Mono<G>> for [H; N]
where
    H: TryFrom<G, Error: std::fmt::Debug>,
{
    type Error = String;

    fn try_from(mono: Mono<G>) -> Result<Self, Self::Error> {
        if mono.len() != N {
            return Err(format!(
                "expected {:?} base types, found {:?}",
                N,
                mono.len()
            ));
        }
        let array: Vec<H> = mono
            .into_iter()
            .map(H::try_from)
            .collect::<Result<_, _>>()
            .map_err(|e| format!("{:?}", e))?;
        Ok(array
            .try_into()
            .unwrap_or_else(|_| unreachable!("the length is checked above")))
    }
}

/// Creates a [`Mono`] from its base types, with the same forms as [`vec!`]:
///
/// - `mono![]` is the unit type `I`;
/// - `mono![x, y, z]` is the tuple type `x ⊗ y ⊗ z`, in order;
/// - `mono![x; n]` is the tuple type `x ⊗ … ⊗ x` of `n` copies of `x`,
///   which must implement [`Clone`].
#[macro_export]
macro_rules! mono {
    () => {
        $crate::mono::Mono::unit()
    };
    ($elem:expr; $n:expr) => {
        <$crate::mono::Mono<_> as ::core::iter::FromIterator<_>>::from_iter(
            ::std::vec![$elem; $n],
        )
    };
    ($($x:expr),+ $(,)?) => {
        <$crate::mono::Mono<_> as ::core::iter::FromIterator<_>>::from_iter(
            [$($x),+],
        )
    };
}

impl<G> std::ops::Mul for Mono<G> {
    type Output = Mono<G>;

    /// `⊗` of tuple types: the tuple type with the components of `self`
    /// followed by those of `other`.
    fn mul(mut self, other: Self) -> Mono<G> {
        self.0.extend(other.0);
        self
    }
}

// The `Product` impls below fold with `⊗` from its unit, so that empty
// products are `I`. Because `G` is generic, a `Mono` may itself be a base
// type, and then more than one impl applies: name the base type of the
// result, as in `.product::<Mono<Sort>>()`, rather than leaving it as
// `Mono<_>`.

/// `⊗` of base types: their tuple type, in order. The empty product is `I`.
impl<G> std::iter::Product<G> for Mono<G> {
    fn product<I: Iterator<Item = G>>(factors: I) -> Self {
        Self(factors.collect())
    }
}

/// `⊗` of tuple types: the tuple type with their components concatenated,
/// in order. The empty product is `I`.
impl<G> std::iter::Product for Mono<G> {
    fn product<I: Iterator<Item = Self>>(factors: I) -> Self {
        Self(factors.flat_map(|m| m.0).collect())
    }
}

/// A product type is the Python tuple of its base types, in order: `x ⊗ y`
/// is `(x, y)`, and the unit `I` the empty tuple `()`.
#[cfg(feature = "pyo3")]
impl<'py, G> pyo3::IntoPyObject<'py> for Mono<G>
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

/// Prints the base types joined by `⊗`, or `I` for the unit type.
impl<G: std::fmt::Display> std::fmt::Display for Mono<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            return f.write_str("I");
        }
        for (i, g) in self.iter().enumerate() {
            if i > 0 {
                f.write_str(" ⊗ ")?;
            }
            write!(f, "{g}")?;
        }
        Ok(())
    }
}

/// The boundary of a morphism whose inputs and outputs are each a single
/// tuple: its domain, [`dom`](Self::dom), and its codomain,
/// [`cod`](Self::cod), both monomials over the base types
/// [`Gen`](Self::Gen), as for an operation that reads and writes a fixed list
/// of sorts.
///
/// It is a [polynomial boundary](crate::poly::Boundary) too, by a blanket
/// implementation, of a single variant on either side. The two traits name
/// their methods alike, so import only one of them in a given scope, or name
/// the trait at each call, as in `mono::Boundary::dom(&op)` (see *Boundaries*
/// in the [module documentation](crate::poly#boundaries) of `poly`).
///
/// `dom` and `cod` return by value on purpose: the boundary is computed
/// from the morphism on demand, so implementors need not store it.
pub trait Boundary {
    /// The base types, the generators of the monomials: one type for each
    /// morphism, as its sorts (for a theory's operations).
    type Gen;

    /// The domain: the tuple of the morphism's inputs.
    fn dom(&self) -> Mono<Self::Gen>;

    /// The codomain: the tuple of the morphism's outputs.
    fn cod(&self) -> Mono<Self::Gen>;
}

// The structural morphisms of a single base type `x`, each a morphism with a monomial
// boundary. They create, keep, rate, copy and drop a value of `x`, and compute nothing.
// None is total: a type need not have them, and then the constructor fails, with the
// error of its trait; a constructor that never fails takes `std::convert::Infallible`.

/// The initial value of `x`: a morphism `I -> x`, reading nothing.
pub trait Init: Boundary + Sized {
    /// The failure of [`init`](Self::init).
    type Error;

    /// The initial value of `x`, or an error if `x` has none.
    fn init(x: Self::Gen) -> Result<Self, Self::Error>;
}

/// The identity of `x`: a morphism `x -> x`, keeping the value it reads.
pub trait Skip: Boundary + Sized {
    /// The failure of [`skip`](Self::skip).
    type Error;

    /// The identity of `x`, or an error if `x` has none.
    fn skip(x: Self::Gen) -> Result<Self, Self::Error>;
}

/// The rate of `x` at rest: a morphism `I -> T(x)`, reading nothing and writing the rate
/// of change of a value of `x` that nothing drives.
pub trait Rest: Boundary + Sized
where
    Self::Gen: Differentiable<Tangent = Self::Gen>,
{
    /// The failure of [`rest`](Self::rest).
    type Error;

    /// The rate at rest of `x`, or an error if `x` has none.
    fn rest(x: Self::Gen) -> Result<Self, Self::Error>;
}

/// The copy of `x`, a morphism `x -> x ⊗ x` that reads a value and writes it twice. Name it
/// `mono::Copy` where it would shadow `std::marker::Copy`.
pub trait Copy: Boundary + Sized {
    /// The failure of [`copy`](Self::copy).
    type Error;

    /// The copy of `x`, or an error if `x` has none.
    fn copy(x: Self::Gen) -> Result<Self, Self::Error>;
}

/// The dropping of `x`: a morphism `x -> I`, reading a value and writing nothing. It
/// shadows `std::ops::Drop` where it is imported: name it `mono::Drop` there.
pub trait Drop: Boundary + Sized {
    /// The failure of [`drop`](Self::drop).
    type Error;

    /// The dropping of `x`, or an error if `x` has none.
    fn drop(x: Self::Gen) -> Result<Self, Self::Error>;
}
