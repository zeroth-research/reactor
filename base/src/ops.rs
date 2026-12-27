//! Operations: their boundaries, the domain and the codomain of morphism-like objects,
//! and the structural morphisms of a single base type.
//!
//! The boundary of a morphism is [`Boundary`]: its `dom` and `cod` are each of a type of
//! their own, [`Dom`](Boundary::Dom) and [`Cod`](Boundary::Cod), a
//! [`Mono`](crate::mono::Mono), a [`Poly`], or the booleans, each a polynomial by
//! `Into`. The types of the sides say which kind of morphism it is, and a bound on them
//! asks for that kind, as a [`Mono`](crate::mono::Mono) on either side for an operation
//! that reads and writes a fixed list of sorts:
//!
//! ```
//! use base::ops::Boundary;
//! use base::mono::Mono;
//! use base::poly::Poly;
//!
//! struct Swap;
//!
//! impl Boundary for Swap {
//!     type Gen = char;
//!     type Dom = Mono<char>;
//!     type Cod = Mono<char>;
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
//! fn reads<S, O: Boundary<Gen = S, Dom = Mono<S>, Cod = Mono<S>>>(op: &O) -> Mono<S> {
//!     op.dom()
//! }
//!
//! assert_eq!(reads(&Swap), base::mono!['x', 'y']);
//! assert_eq!(Poly::from(Swap.cod()), Poly::from(base::mono!['y', 'x']));
//! ```

use crate::differentiable::Differentiable;
use crate::poly::Poly;

/// The boundary of a morphism: its domain, [`dom`](Self::dom), and its
/// codomain, [`cod`](Self::cod), over the base types [`Gen`](Self::Gen), each of a
/// type of its own, [`Dom`](Self::Dom) and [`Cod`](Self::Cod): a tuple, a sum, or the
/// booleans, each a polynomial by `Into`, and compared as polynomials when
/// type-checking (see *Equality* in the [module documentation](mod@crate::poly)).
///
/// The types of the sides say which kind of morphism it is: a
/// [`Mono`](crate::mono::Mono) on either side for an operation that reads and writes a
/// fixed list of sorts, and a [`Poly`] for one that branches or merges.
///
/// `dom` and `cod` return by value on purpose: the boundary is computed
/// from the morphism on demand, so implementors need not store it.
pub trait Boundary {
    /// The base types, the generators of the polynomials: one type for each
    /// morphism, as its sorts (for a theory's operations).
    type Gen;
    /// The domain: a tuple, a sum, or the booleans, each a polynomial by `Into`.
    type Dom: Into<Poly<Self::Gen>>;
    /// The codomain, likewise.
    type Cod: Into<Poly<Self::Gen>>;

    /// The domain: the type of the morphism's inputs.
    fn dom(&self) -> Self::Dom;

    /// The codomain: the type of the morphism's outputs.
    fn cod(&self) -> Self::Cod;
}

// The structural morphisms of a single base type `x`, each a morphism with a monomial
// boundary: they create, keep, rate and drop a value of `x`, and compute nothing.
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

/// The dropping of `x`: a morphism `x -> I`, reading a value and writing nothing. It
/// shadows `std::ops::Drop` where it is imported: name it `mono::Drop` there.
pub trait Drop: Boundary + Sized {
    /// The failure of [`drop`](Self::drop).
    type Error;

    /// The dropping of `x`, or an error if `x` has none.
    fn drop(x: Self::Gen) -> Result<Self, Self::Error>;
}
