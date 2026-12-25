/*!
# Theories

The operations of each theory, one type per operation, in a module per
theory: [`real`] and [`int`] for arithmetic, [`bool`](mod@bool) for
propositional logic, and [`word`] for fixed-size bit-vectors, whose
operations act on matrices; and [`event`] for the events, booleans whose change
signals them, each its own sort, whose operations act on values of no shape and read and write
the booleans of the shape `[1, 1]`. [`random`] holds the probability distributions,
[`random::Bernoulli`], [`random::Exponential`], [`random::Normal`],
[`random::Poisson`] and [`random::Categorical`], which sample booleans, reals,
integers and the members of enumerations from parameters they read as reals. Each module defines the sort of its
theory, with its operations, which read and write the sorts of [`Sort`] and
compute their own boundary.

The operations are organised in two levels. Each theory module gathers its
operations in an enum named after the logic of that theory alone:
[`real::NRA`], [`int::NIA`], [`bool::Prop`], [`word::BV`],
[`enum::Op`](r#enum::Op), [`event::Op`] and [`random::Op`]. The arithmetic ones mark their linear operations
with a subenum named after the linear logic: [`real::LRA`] and [`int::LIA`].
Here, [`Op`] holds the operations of all theories, one variant per
theory, and each logic picks the theories it combines, restricting
arithmetic to its linear operations where the logic is linear:

| Logic | Operations | SMT-LIB2 logic |
|---|---|---|
| [`Prop`] | [`bool::Prop`] | none: the `Core` theory alone |
| [`NRA`] | [`real::NRA`], [`bool::Prop`] | `QF_NRA` |
| [`LRA`] | [`real::LRA`], [`bool::Prop`] | `QF_LRA` |
| [`NIA`] | [`int::NIA`], [`bool::Prop`] | `QF_NIA` |
| [`LIA`] | [`int::LIA`], [`bool::Prop`] | `QF_LIA` |
| [`BV`] | [`word::BV`], [`bool::Prop`] | `QF_BV` |

The structural operations, [`All`] and [`zero::Zero`], belong to no
theory and so to no logic. [`All`], the diagonal, copies a value any number
of times: it drops it, copied none, and is the identity, copied once. Nor
does the codiagonal [`Any`], which joins the branches of a choice, such as
[`bool::Test`]; it is no variant of [`Op`], whose operations read a single
word, as the domain of [`Any`] is a sum.

The operations that carry data, the constants and the coefficients of the
affine maps, hold it in matrices of a type `T` implementing [`Matrix`], over
which every operation, theory enum and logic is generic. With the `torch`
feature, `torch::Tensor`, a `tch::Tensor` whose clone shares its storage,
implements it, converting to and from Python `torch.Tensor` objects (see
the `torch` module).

## Sorts

[`Sort`] holds the sorts of all theories, just as [`Op`] holds the
operations of all theories. `subenum` defines the sorts of the matrix
theories as subsets of them, and generates the casts between `Sort` and each
subset: `From` up to `Sort`, and `TryFrom` down from it.

### Naming the subsets

The subsets are named after the SMT-LIB2 *theories*, and not after the
*logics*, such as [`LRA`] or [`BV`], which name subsets of the
operations. A theory fixes the sorts, and each logic restricts its
operations: the `L` of `LRA` stands for linear, a restriction on the
operations, so `LRA` and a non-linear `NRA` would share the same sorts.

Each subset is the plural of the sort its theory adds, as in SMT-LIB2's
`Reals` and `Ints`, so that the singular names an individual sort and the
plural the sorts of a theory:

| Subset | Sorts | SMT-LIB2 theory |
|---|---|---|
| [`Bools`] | [`Bool`], [`Event`], [`Real0`] | `Core`, an event a `Bool` |
| [`Reals`] | [`Real`], [`Bool`], [`Real0`] | `Reals` |
| [`Ints`] | [`Int`], [`Bool`], [`Real0`] | `Ints` |
| [`Nums`] | [`Real`], [`Int`], [`Bool`], [`Real0`] | `Reals_Ints` |
| [`Words`] | [`Word`], [`Bool`], [`Real0`] | `FixedSizeBitVectors` |
| [`Enums`] | [`Enum`], [`Bool`], [`Event`], [`Real0`] | none: an enumeration a datatype of constants, an event a `Bool` |
| [`EReals`] | [`Real`], [`Enum`], [`Bool`], [`Event`], [`Real0`] | none: the reals extended with [`Enums`] |

[`Nums`], the sorts of both kinds of numbers, shortens `Reals_Ints`, and
[`Words`] follows our sort [`Word`] rather than SMT-LIB2's longer name.
[`Bools`] follows our sort [`Bool`] too: the theory of booleans is
SMT-LIB2's `Core`, a name too generic for its sorts, and the name of
propositional logic, [`Prop`], is taken by its operations.

Every subset includes [`Bool`], because every SMT-LIB2 theory includes the
Core theory, whose booleans are the sort that comparisons write. [`Bools`]
holds the events too, as SMT-LIB2 encodes an event as a `Bool`, so that
their operations, [`event::Op`], read and write the sorts of [`Bools`].

Every subset also includes [`Real0`], which is not an SMT-LIB2 sort, but
the trivial tangent of the discrete sorts [`Bool`], [`Int`] and [`Word`],
and its own tangent. With it, each subset holds the tangents of its sorts,
and so is closed under taking tangents, as [`Sort`] is.

The subsets hold sorts that are `Copy`, and so are `Copy` too, but for
[`Enums`]: it is only `Clone`, as [`Sort`] is, as an [`Enum`] shares the names
of its members with its copies.
*/

/// Implements the monomial [`Boundary`](base::mono::Boundary) of an
/// operation, over the sorts `$gen`, by its inherent `dom` and `cod`:
/// `impl_boundary!(And, Bool)`. An operation generic over `T` takes the bound
/// of its inherent `dom` and `cod`: `impl_boundary!(Truth<T: Matrix>, Bool)`.
///
/// Without an inherent `dom` or `cod`, the call would resolve to the trait
/// method itself, and recurse forever: that is denied, as an error.
///
/// An enum of operations, with its variants listed after `;`, takes the
/// boundary of the operation it holds, its sorts converted into `$gen`:
/// `impl_boundary!(Prop<T: Matrix>, Bool; Truth, And, Or)`. A variant left
/// out, or one that does not exist, is an error of the match.
///
/// Defined before the modules, so that all of them see it.
macro_rules! impl_boundary {
    ($op:ident $(<$t:ident: $bound:path>)?, $gen:ty; $($variant:ident),+ $(,)?) => {
        impl$(<$t: $bound>)? ::base::mono::Boundary for $op$(<$t>)? {
            type Gen = $gen;

            fn dom(&self) -> ::base::mono::Mono<$gen> {
                match self {
                    $(Self::$variant(op) => ::base::mono::Boundary::dom(op).map(::core::convert::Into::into),)+
                }
            }

            fn cod(&self) -> ::base::mono::Mono<$gen> {
                match self {
                    $(Self::$variant(op) => ::base::mono::Boundary::cod(op).map(::core::convert::Into::into),)+
                }
            }
        }
    };
    ($op:ident $(<$t:ident: $bound:path>)?, $gen:ty) => {
        #[deny(unconditional_recursion)]
        impl$(<$t: $bound>)? ::base::mono::Boundary for $op$(<$t>)? {
            type Gen = $gen;

            fn dom(&self) -> ::base::mono::Mono<$gen> {
                $op::dom(self)
            }

            fn cod(&self) -> ::base::mono::Mono<$gen> {
                $op::cod(self)
            }
        }
    };
}

pub mod bool;
pub mod r#enum;
pub mod event;
pub mod int;
pub mod matrix;
pub mod random;
pub mod real;
#[cfg(feature = "torch")]
pub mod torch;
pub mod word;
pub mod zero;

pub use matrix::Matrix;

use self::{bool::Bool, r#enum::Enum, event::Event, int::Int, real::Real, word::Word};
use base::differentiable::Differentiable;
use base::mono;
use base::mono::{Init, Mono, Rest};
use base::poly::Poly;
use derive_more::{Display, From};
#[cfg(feature = "pyo3")]
use pyo3::{exceptions::PyTypeError, prelude::*};
use std::fmt;
use subenum::subenum;
use zero::Real0;

/// The sorts of all theories: a value of `Sort` is a sort of one of them, or
/// [`Real0`], which they all share.
#[subenum(
    Bools(derive(Copy)),
    Reals(derive(Copy)),
    Ints(derive(Copy)),
    Nums(derive(Copy)),
    Words(derive(Copy)),
    Enums,
    EReals
)]
#[derive(Clone, PartialEq, Debug, Eq, From, Display)]
pub enum Sort {
    #[subenum(Reals, Nums, EReals)]
    Real(Real),
    #[subenum(Ints, Nums)]
    Int(Int),
    #[subenum(Bools, Reals, Ints, Nums, Words, Enums, EReals)]
    Bool(Bool),
    #[subenum(Words)]
    Word(Word),
    #[subenum(Enums, EReals)]
    Enum(Enum),
    #[subenum(Bools, Enums, EReals)]
    Event(Event),
    #[subenum(Bools, Reals, Ints, Nums, Words, Enums, EReals)]
    Zero(Real0),
}

/// Each sort's tangent, taken within `Sort`: a real of one degree higher, and
/// [`Real0`] for the discrete sorts and itself.
impl Differentiable for Sort {
    type Tangent = Sort;

    fn tangent(self) -> Sort {
        match self {
            Sort::Real(r) => r.tangent().into(),
            Sort::Int(i) => i.tangent().into(),
            Sort::Bool(b) => b.tangent().into(),
            Sort::Word(w) => w.tangent().into(),
            Sort::Enum(e) => e.tangent().into(),
            Sort::Event(e) => e.tangent().into(),
            Sort::Zero(z) => z.tangent().into(),
        }
    }
}

/// All the sorts of words are discrete, so their tangent is trivial: the singleton
/// sort [`Real0`], taken within `Words`, as the tangents of `Any` are within `Any`.
impl Differentiable for Words {
    type Tangent = Words;

    fn tangent(self) -> Words {
        Words::Zero(Real0)
    }
}

/// Extracts a sort from an instance of its class.
#[cfg(feature = "pyo3")]
impl<'a, 'py> FromPyObject<'a, 'py> for Sort {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = ob.extract::<Real>() {
            return Ok(Sort::Real(s));
        }
        if let Ok(s) = ob.extract::<Int>() {
            return Ok(Sort::Int(s));
        }
        if let Ok(s) = ob.extract::<Bool>() {
            return Ok(Sort::Bool(s));
        }
        if let Ok(s) = ob.extract::<Word>() {
            return Ok(Sort::Word(s));
        }
        if let Ok(s) = ob.extract::<Enum>() {
            return Ok(Sort::Enum(s));
        }
        if let Ok(s) = ob.extract::<Event>() {
            return Ok(Sort::Event(s));
        }
        if let Ok(s) = ob.extract::<Real0>() {
            return Ok(Sort::Zero(s));
        }
        Err(PyTypeError::new_err(format!(
            "expected a sort: Real, Int, Bool, Word, Enum, Event or Real0, got {}",
            ob.get_type()
        )))
    }
}

/// Extracts a sort of the theories of each subset from an instance of its
/// class, as a sort of [`Sort`] that the subset holds: the Python constructor
/// of `Ite`, of the matrix theories, of `event::Xor` and of the comparisons
/// of enumerations read them. Converts
/// it back into its class, as [`Sort`] does: the getters `dom` and `cod` of the
/// operations give the sorts of the subset of their theory.
#[cfg(feature = "pyo3")]
macro_rules! py_subset {
    ($($subset:ident),*) => {$(
        impl<'py> IntoPyObject<'py> for $subset {
            type Target = PyAny;
            type Output = Bound<'py, PyAny>;
            type Error = PyErr;

            fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
                Sort::from(self).into_pyobject(py)
            }
        }

        impl<'a, 'py> FromPyObject<'a, 'py> for $subset {
            type Error = PyErr;

            fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
                let sort = ob.extract::<Sort>()?;
                $subset::try_from(sort.clone()).map_err(|_| {
                    PyTypeError::new_err(format!(
                        "expected a sort of {}, got {sort}",
                        stringify!($subset)
                    ))
                })
            }
        }
    )*};
}

#[cfg(feature = "pyo3")]
py_subset!(Bools, Reals, Ints, Nums, Words, Enums, EReals);

/// Converts a sort into an instance of its class.
#[cfg(feature = "pyo3")]
impl<'py> IntoPyObject<'py> for Sort {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Sort::Real(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Int(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Bool(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Word(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Enum(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Event(s) => s.into_pyobject(py).map(Bound::into_any),
            Sort::Zero(s) => s.into_pyobject(py).map(Bound::into_any),
        }
    }
}

/// The operations of all theories: a value of `Op` is an operation of one
/// of them, on the sorts in [`Sort`], with the data of the matrix theories
/// held in matrices of type `T`; or one of the structural operations
/// [`All`] and [`zero::Zero`], which belong to no theory and so to no
/// logic.
///
/// `subenum` defines the logics that take whole theories: [`Prop`],
/// propositional logic; [`NRA`] and [`NIA`], non-linear real and integer
/// arithmetic; and [`BV`], the logic `QF_BV` of fixed-size bit-vectors. It
/// also generates their casts: `From` up to `Op`, and `TryFrom` down from
/// it. The linear logics [`LRA`] and [`LIA`] restrict a theory to its
/// linear operations, which `subenum` cannot express, so they are defined
/// on their own, with the same casts.
///
/// `Op` is cloneable when its matrix type `T` is, as are the operations and
/// logics of each theory.
#[subenum(NRA(derive(Copy)), NIA(derive(Copy)), Prop(derive(Copy)), BV)]
#[derive(Clone, Debug, From, Display)]
pub enum Op<T> {
    #[subenum(NRA)]
    Real(real::NRA<T>),
    #[subenum(NIA)]
    Int(int::NIA<T>),
    #[subenum(NRA, NIA, Prop, BV)]
    Bool(bool::Prop<T>),
    #[subenum(BV)]
    Word(word::BV<T>),
    Enum(r#enum::Op),
    Event(event::Op),
    Random(random::Op),
    #[subenum(BV)]
    All(All),
    #[subenum(BV)]
    Zero(zero::Zero),
}

/// Linear real arithmetic: the linear operations of [`real`], with the
/// boolean operations.
#[derive(Clone, Copy, Debug, From)]
pub enum LRA<T> {
    Real(real::LRA<T>),
    Bool(bool::Prop<T>),
}

/// Linear integer arithmetic: the linear operations of [`int`], with the
/// boolean operations.
#[derive(Clone, Copy, Debug, From)]
pub enum LIA<T> {
    Int(int::LIA<T>),
    Bool(bool::Prop<T>),
}

/// Reads a value of the sort `s` and writes `n` copies of it: the diagonal
/// `⟨id, …, id⟩ : s → s ⊗ … ⊗ s`. With `n = 0`, it drops the value, which
/// [`mono::Drop`] builds; with `n = 1`, it is the identity, which
/// [`mono::Skip`] builds; with `n = 2`, it copies, which
/// [`mono::Copy`] builds. Its dual is the codiagonal [`Any`].
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("All")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor")
)]
pub struct All {
    n: usize,
    sort: Sort,
}

impl All {
    /// The copies of the sort of `cod`, as many as it has; fails unless it
    /// has at least one sort, all equal. Its domain does not determine it,
    /// nor does an empty codomain, which determines no sort: build those
    /// with [`All::new`].
    pub fn with_cod(cod: Mono<Sort>) -> Result<Self, Error> {
        match cod.as_slice() {
            [s, rest @ ..] if rest.iter().all(|r| r == s) => Ok(All {
                n: cod.len(),
                sort: s.clone(),
            }),
            _ => Err(unexpected_cod("one or more equal sorts", cod.as_slice())),
        }
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl All {
    /// The `n` copies of the sort `sort`.
    #[cfg_attr(feature = "pyo3", new)]
    pub fn new(n: usize, sort: Sort) -> Self {
        All { n, sort }
    }

    /// The number of copies and the sort, then its domain and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str) {
        ("n", "sort", "dom", "cod")
    }

    /// The sort it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Sort> {
        mono![self.sort.clone()]
    }

    /// The sorts it writes, `n` copies of its sort, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Sort> {
        mono![self.sort.clone(); self.n]
    }

    /// The number of copies it writes.
    #[cfg_attr(feature = "pyo3", getter)]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The sort it copies.
    #[cfg_attr(feature = "pyo3", getter)]
    pub fn sort(&self) -> Sort {
        self.sort.clone()
    }
}

impl_boundary!(All, Sort);

/// Reads the word `m` in any of `n` branches, and writes it as it is: the
/// codiagonal `[id, …, id] : m ⊕ … ⊕ m → m`, which forgets the branch it came
/// from. With `n = 0`, it reads the empty type `0`, and is never run; with
/// `n = 1`, it is the identity; with `n = 2`, it joins the two branches of a
/// choice, such as the variants `I ⊕ I` of [`bool::Test`] when `m` is the
/// empty word `I`. Its dual is the diagonal [`All`].
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Any")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor")
)]
pub struct Any {
    n: usize,
    cod: Mono<Sort>,
}

impl Any {
    /// The codiagonal of the branches of `dom`, as many as it has; fails
    /// unless it has at least one, all the same word. Its codomain does not
    /// determine it, nor does the empty type `0`, which determines no word:
    /// build those with [`Any::new`].
    pub fn with_dom(dom: Poly<Sort>) -> Result<Self, Error> {
        match dom.as_slice() {
            [m, rest @ ..] if rest.iter().all(|r| r == m) => Ok(Any {
                n: dom.len(),
                cod: m.clone(),
            }),
            _ => Err(Error(format!(
                "expected a domain of one or more equal variants, got {dom}"
            ))),
        }
    }

    /// The codiagonal of `n` branches of the word `cod`.
    pub fn new(n: usize, cod: Mono<Sort>) -> Self {
        Any { n, cod }
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Any {
    /// Python builds it from the number of branches `n` and the word `cod`,
    /// a list of sorts.
    #[cfg(feature = "pyo3")]
    #[new]
    fn py_new(n: usize, cod: Vec<Sort>) -> Self {
        Self::new(n, cod.into_iter().collect())
    }

    /// The number of branches, then its domain and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str) {
        ("n", "dom", "cod")
    }

    /// The word it reads in any of `n` branches, as a tuple of the tuples of
    /// its variants.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Poly<Sort> {
        std::iter::repeat_n(self.cod.clone(), self.n).sum::<Poly<Sort>>()
    }

    /// The word it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Sort> {
        self.cod.clone()
    }

    /// The number of branches it joins.
    #[cfg_attr(feature = "pyo3", getter)]
    pub fn n(&self) -> usize {
        self.n
    }
}

/// The word in any of `n` branches, then the word.
impl base::poly::Boundary for Any {
    type Gen = Sort;

    fn dom(&self) -> Poly<Sort> {
        Any::dom(self)
    }

    fn cod(&self) -> Poly<Sort> {
        Any::cod(self).into()
    }
}

/// The failure of a `with_dom` constructor: `dom` is not the domain of an
/// instance of the operation, which reads the sorts described by `expected`.
pub(crate) fn unexpected_dom<S: fmt::Display>(expected: &str, dom: &[S]) -> Error {
    unexpected("domain", expected, dom)
}

/// The failure of a `with_cod` constructor: `cod` is not the codomain of an
/// instance of the operation, which writes the sorts described by `expected`.
pub(crate) fn unexpected_cod<S: fmt::Display>(expected: &str, cod: &[S]) -> Error {
    unexpected("codomain", expected, cod)
}

fn unexpected<S: fmt::Display>(boundary: &str, expected: &str, sorts: &[S]) -> Error {
    let sorts: Vec<String> = sorts.iter().map(ToString::to_string).collect();
    Error(format!(
        "expected a {boundary} of {expected}, got [{}]",
        sorts.join(", ")
    ))
}

/// Fails unless the sorts of `dom`, at least one, are all equal, and
/// returns that sort: the domain of an operation whose inputs share it.
pub(crate) fn same_sort<S: Copy + PartialEq + fmt::Display, const N: usize>(
    dom: [S; N],
) -> Result<S, Error> {
    let s = dom[0];
    if dom.iter().any(|t| *t != s) {
        return Err(unexpected_dom(&format!("{N} equal sorts"), &dom));
    }
    Ok(s)
}

/// The operation a Python constructor builds from its domain, `op`, checked
/// against its codomain `cod` when given: that must be the codomain of `op`.
#[cfg(feature = "pyo3")]
pub(crate) fn check_cod<Op, S, C>(op: Result<Op, Error>, cod: Option<C>) -> Result<Op, Error>
where
    Op: base::mono::Boundary<Gen = S>,
    S: Clone + PartialEq + fmt::Display,
    C: Into<S> + fmt::Display,
{
    let op = op?;
    if let Some(c) = cod {
        let expected: Mono<S> = base::mono![c.into()];
        if op.cod() != expected {
            return Err(Error(format!(
                "the operation reading this domain writes {}, not {expected}",
                op.cod()
            )));
        }
    }
    Ok(op)
}

/// The initial value of an event, [`event::Even`]; no other sort has one.
impl<T: Matrix> Init for Op<T> {
    type Error = Error;

    fn init(x: Sort) -> Result<Self, Error> {
        match x {
            Sort::Event(e) => Ok(Op::Event(event::Even::with_cod([e]).into())),
            _ => Err(Error(format!("{:?} has no initial value", x))),
        }
    }
}

/// The identity of any sort: [`All`] of one copy.
impl<T: Matrix> mono::Skip for Op<T> {
    type Error = std::convert::Infallible;

    fn skip(x: Sort) -> Result<Self, Self::Error> {
        Ok(Op::All(All::new(1, x)))
    }
}

/// The copy of any sort: [`All`] of two copies.
impl<T: Matrix> mono::Copy for Op<T> {
    type Error = std::convert::Infallible;

    fn copy(x: Sort) -> Result<Self, Self::Error> {
        Ok(Op::All(All::new(2, x)))
    }
}

/// The dropping of any sort: [`All`] of no copies.
impl<T: Matrix> mono::Drop for Op<T> {
    type Error = std::convert::Infallible;

    fn drop(x: Sort) -> Result<Self, Self::Error> {
        Ok(Op::All(All::new(0, x)))
    }
}

/// The rate at rest of any sort: the zero of its tangent, the zero matrix of a real
/// sort, of the next degree, and the only value of the singleton sort, the tangent of
/// the discrete sorts.
impl<T: Matrix> Rest for Op<T> {
    type Error = std::convert::Infallible;

    fn rest(x: Sort) -> Result<Self, Self::Error> {
        Ok(match x {
            Sort::Real(r) => Op::Real(
                real::Zero::with_cod([r.tangent()])
                    .expect("a zero real matrix")
                    .into(),
            ),
            _ => Op::Zero(zero::Zero),
        })
    }
}

// The boundary of each operation, lifted into the sorts of all theories.
impl_boundary!(Op<T: Matrix>, Sort; Real, Int, Bool, Word, Enum, Event, Random, All, Zero);

/// The boundary of each operation of `QF_BV`, in the sorts of words.
impl<T: Matrix> mono::Boundary for BV<T> {
    type Gen = Words;

    fn dom(&self) -> Mono<Words> {
        match self {
            BV::Bool(op) => mono::Boundary::dom(op).map(Into::into),
            BV::Word(op) => mono::Boundary::dom(op),
            BV::Zero(op) => mono::Boundary::dom(op).map(Into::into),
            BV::All(op) => {
                mono::Boundary::dom(op).map(|s| Words::try_from(s).expect("a sort of words"))
            }
        }
    }

    fn cod(&self) -> Mono<Words> {
        match self {
            BV::Bool(op) => mono::Boundary::cod(op).map(Into::into),
            BV::Word(op) => mono::Boundary::cod(op),
            BV::Zero(op) => mono::Boundary::cod(op).map(Into::into),
            BV::All(op) => {
                mono::Boundary::cod(op).map(|s| Words::try_from(s).expect("a sort of words"))
            }
        }
    }
}

/// The dropping of any sort of words, [`word::Drop`].
impl<T: Matrix> mono::Drop for BV<T> {
    type Error = std::convert::Infallible;

    fn drop(x: Words) -> Result<Self, Self::Error> {
        Ok(BV::Word(word::BV::Drop(
            word::Drop::with_dom([x]).expect("a drop of any sort of words"),
        )))
    }
}

/// The copying of any sort of words, [`All`] of two copies.
impl<T: Matrix> mono::Copy for BV<T> {
    type Error = std::convert::Infallible;

    fn copy(x: Words) -> Result<Self, Self::Error> {
        Ok(BV::All(All::new(2, x.into())))
    }
}

/// The rate at rest of any sort of words: the only value of the singleton sort, the
/// tangent of the discrete sorts.
impl<T: Matrix> Rest for BV<T> {
    type Error = std::convert::Infallible;

    fn rest(_: Words) -> Result<Self, Self::Error> {
        Ok(BV::Zero(zero::Zero))
    }
}

/// Extracts an operation from a Python object, trying each theory in turn
/// through its own extraction: real, integer, boolean, bit-vector,
/// enumeration and event operations, and distributions, and then the
/// structural ones.
/// The operations of each theory are distinct Python classes, so at most
/// one theory accepts a given object.
#[cfg(feature = "pyo3")]
impl<'a, 'py, T> FromPyObject<'a, 'py> for Op<T>
where
    real::NRA<T>: FromPyObject<'a, 'py>,
    int::NIA<T>: FromPyObject<'a, 'py>,
    bool::Prop<T>: FromPyObject<'a, 'py>,
    word::BV<T>: FromPyObject<'a, 'py>,
{
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(op) = ob.extract::<real::NRA<T>>() {
            return Ok(Op::Real(op));
        }
        if let Ok(op) = ob.extract::<int::NIA<T>>() {
            return Ok(Op::Int(op));
        }
        if let Ok(op) = ob.extract::<bool::Prop<T>>() {
            return Ok(Op::Bool(op));
        }
        if let Ok(op) = ob.extract::<word::BV<T>>() {
            return Ok(Op::Word(op));
        }
        if let Ok(op) = ob.extract::<r#enum::Op>() {
            return Ok(Op::Enum(op));
        }
        if let Ok(op) = ob.extract::<event::Op>() {
            return Ok(Op::Event(op));
        }
        if let Ok(op) = ob.extract::<random::Op>() {
            return Ok(Op::Random(op));
        }
        if let Ok(op) = ob.extract::<All>() {
            return Ok(Op::All(op));
        }
        if let Ok(op) = ob.extract::<zero::Zero>() {
            return Ok(Op::Zero(op));
        }
        Err(PyTypeError::new_err(format!(
            "expected an operation of a theory, or a structural one, got {}",
            ob.get_type()
        )))
    }
}

impl<T> From<LRA<T>> for Op<T> {
    fn from(op: LRA<T>) -> Self {
        match op {
            LRA::Real(op) => Op::Real(op.into()),
            LRA::Bool(op) => Op::Bool(op),
        }
    }
}

impl<T> TryFrom<Op<T>> for LRA<T> {
    type Error = String;

    fn try_from(op: Op<T>) -> Result<Self, Self::Error> {
        match op {
            Op::Real(op) => op
                .try_into()
                .map(LRA::Real)
                .map_err(|_| "LRA holds the linear real operations only".to_string()),
            Op::Bool(op) => Ok(LRA::Bool(op)),
            _ => Err("LRA holds real and boolean operations only".to_string()),
        }
    }
}

impl<T> From<LIA<T>> for Op<T> {
    fn from(op: LIA<T>) -> Self {
        match op {
            LIA::Int(op) => Op::Int(op.into()),
            LIA::Bool(op) => Op::Bool(op),
        }
    }
}

impl<T> TryFrom<Op<T>> for LIA<T> {
    type Error = String;

    fn try_from(op: Op<T>) -> Result<Self, Self::Error> {
        match op {
            Op::Int(op) => op
                .try_into()
                .map(LIA::Int)
                .map_err(|_| "LIA holds the linear integer operations only".to_string()),
            Op::Bool(op) => Ok(LIA::Bool(op)),
            _ => Err("LIA holds integer and boolean operations only".to_string()),
        }
    }
}

/// The sorts of the reals embedded into those of both kinds of numbers,
/// which `subenum` cannot express: it casts between `Sort` and each subset,
/// but not between two of them.
impl From<Reals> for Nums {
    fn from(sort: Reals) -> Self {
        match sort {
            Reals::Real(s) => Nums::Real(s),
            Reals::Bool(s) => Nums::Bool(s),
            Reals::Zero(s) => Nums::Zero(s),
        }
    }
}

/// The sort of words among the sorts of words, failing on [`Bool`] and [`Real0`]:
/// so that a front end can narrow the sorts it reads to those an operation takes.
impl TryFrom<Words> for Word {
    type Error = Error;

    fn try_from(sort: Words) -> Result<Self, Self::Error> {
        match sort {
            Words::Word(s) => Ok(s),
            _ => Err(Error(format!("{:?} is not a word", sort))),
        }
    }
}

/// The sort of booleans among the sorts of words, failing on [`Word`] and [`Real0`]:
/// so that a front end can narrow the sorts it reads to those an operation takes.
impl TryFrom<Words> for Bool {
    type Error = Error;

    fn try_from(sort: Words) -> Result<Self, Self::Error> {
        match sort {
            Words::Bool(s) => Ok(s),
            _ => Err(Error(format!("{:?} is not a boolean", sort))),
        }
    }
}

// The embeddings between logics, which `subenum` cannot express: it casts
// between `Op` and each logic, but not between two of them. `Prop` embeds
// into every other logic, and each linear logic into its non-linear one.
// Their inverses are absent, as nothing casts down between logics.
impl<T> From<Prop<T>> for NRA<T> {
    fn from(Prop::Bool(op): Prop<T>) -> Self {
        NRA::Bool(op)
    }
}

impl<T> From<Prop<T>> for NIA<T> {
    fn from(Prop::Bool(op): Prop<T>) -> Self {
        NIA::Bool(op)
    }
}

impl<T> From<Prop<T>> for LRA<T> {
    fn from(Prop::Bool(op): Prop<T>) -> Self {
        LRA::Bool(op)
    }
}

impl<T> From<Prop<T>> for LIA<T> {
    fn from(Prop::Bool(op): Prop<T>) -> Self {
        LIA::Bool(op)
    }
}

impl<T> From<Prop<T>> for BV<T> {
    fn from(Prop::Bool(op): Prop<T>) -> Self {
        BV::Bool(op)
    }
}

impl<T> From<LRA<T>> for NRA<T> {
    fn from(op: LRA<T>) -> Self {
        match op {
            LRA::Real(op) => NRA::Real(op.into()),
            LRA::Bool(op) => NRA::Bool(op),
        }
    }
}

impl<T> From<LIA<T>> for NIA<T> {
    fn from(op: LIA<T>) -> Self {
        match op {
            LIA::Int(op) => NIA::Int(op.into()),
            LIA::Bool(op) => NIA::Bool(op),
        }
    }
}

/// The failure of a partial constructor, with its message: raised in Python
/// as a `ValueError`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// The message of the failure, so that a caller reporting errors as strings can
/// propagate it with `?`.
impl From<Error> for String {
    fn from(e: Error) -> Self {
        format!("{:?}", e)
    }
}

#[cfg(feature = "pyo3")]
impl From<Error> for pyo3::PyErr {
    fn from(e: Error) -> Self {
        pyo3::exceptions::PyValueError::new_err(e.0)
    }
}
