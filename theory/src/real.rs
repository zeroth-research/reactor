/*!
# Real arithmetic

Defines one type per operation on the sort [`Real`] of real matrices. Every operation reads and writes real matrices, and carries enough
information to compute its [`Boundary`](base::mono::Boundary):

- [`Num`] — a constant real matrix literal.
- [`Scale`] — the pointwise product `C ⊙ x` with a constant real matrix `C`.
- [`Add`], [`Sub`] — pointwise addition and subtraction.
- [`Mul`] — pointwise multiplication `x ⊙ y`.
- [`Div`] — pointwise division `x / y`.
- [`Linear`]`(A)` — the linear map `x ↦ A·x`, with `A` a constant real
  matrix.
- [`Affine`]`(A, B)` — the affine map `x ↦ A·x + B`, with `A` and `B`
  constant real matrices of compatible shapes.
- [`Zero`] — the zero matrix of a degree: the zero rate of change.
- [`Neg`] — the pointwise negation `x ↦ -x`.
- [`Abs`] — the pointwise absolute value `x ↦ |x|`.
- [`ReLU`] — the shape-preserving rectified-linear map `x ↦ max(x, 0)`.
- [`Min`], [`Max`] — pointwise minimum and maximum.
- [`Transpose`] — matrix transposition.
- [`MatMul`] — the matrix product `x·y`.
- [`Argmax`] — the index of a maximal entry, counted row by row, as a
  `[1, 1]` matrix.
- [`Ite`] — the pointwise choice `if c then x else y`, by a boolean matrix `c`.
- [`broadcast::Ite`] — the choice of the whole matrices, by a scalar boolean
  `c` of the shape `[1, 1]`.
- [`Lt`], [`Le`], [`Gt`], [`Ge`], [`Eq`](struct@Eq), [`Ne`] — pointwise
  comparisons, which write boolean matrices of the same shape.

The comparisons are those of SMT-LIB2's `Reals` theory, `<`, `<=`, `>` and
`>=`, together with `=` and `distinct` of the Core theory, lifted pointwise
to matrices. As they write booleans, their boundary is in [`Reals`], the
sorts of the theory, rather than in [`Real`].
*/

use super::bool::Bool;
use crate::Matrix;
use base::differentiable::Differentiable;
use base::mono;
use base::mono::Mono;
use derive_more::{Display, From};
#[cfg(feature = "pyo3")]
use pyo3::prelude::*;
use std::fmt;
use subenum::subenum;

/// The sort of real matrices with the given `[rows, cols]` shape, graded by
/// their `degree`: values of degree `d` are `d`-th order rates of change,
/// and plain reals have degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq)]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, get_all, module = "reactor.real")
)]
pub struct Real {
    degree: u8,
    shape: [usize; 2],
}

impl Real {
    /// Real matrices of the given shape, of the given `degree`: the
    /// `degree`-th order rates of change of plain ones. Outside this crate,
    /// they are written with the tangent, `T(Real::new_unchecked(shape))`.
    pub(crate) fn with_degree(shape: [usize; 2], degree: u8) -> Self {
        Real { degree, shape }
    }

    /// Plain real matrices of the given shape, as [`Real::new`], but panics
    /// if `shape` is empty.
    pub fn new_unchecked(shape: [usize; 2]) -> Self {
        Self::new(shape).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn degree(&self) -> u8 {
        self.degree
    }

    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
}

/// Python matches a `Real` by `shape`.
#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Real {
    /// Plain real matrices of the given shape, of degree 0; those of a
    /// higher degree are their tangents, `T(Real(shape))`. Fails unless the
    /// shape has at least one row and one column.
    #[cfg_attr(feature = "pyo3", new)]
    pub fn new(shape: [usize; 2]) -> Result<Self, crate::Error> {
        crate::matrix::check_shape(shape)?;
        Ok(Real { degree: 0, shape })
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str,) {
        ("shape",)
    }
}

impl fmt::Display for Real {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [i, j] = self.shape;
        match self.degree {
            0 => write!(f, "Real([{i}, {j}])"),
            1 => write!(f, "T(Real([{i}, {j}]))"),
            d => write!(f, "T^{d}(Real([{i}, {j}]))"),
        }
    }
}

/// The rate of change of a real matrix is a real matrix of the same shape,
/// one degree higher.
impl Differentiable for Real {
    type Tangent = Real;

    fn tangent(self) -> Real {
        Real {
            degree: self
                .degree
                .checked_add(1)
                .expect("real sort degree out of range"),
            shape: self.shape,
        }
    }
}

/// The sorts of the theory, as in the signature of SMT-LIB2's `Reals`:
/// real matrices, and the booleans of the Core theory, which comparisons
/// write, together with [`Zero`](crate::zero::Real0). It is the subset
/// [`Reals`](Reals) of the sorts of all theories.
use crate::Reals;

/// A constant real matrix literal, held in a tensor of type `T`, of a
/// degree: a constant rate of change, such as the `1` of `ẋ = 1`, is of
/// degree 1.
#[derive(Clone, Copy, Debug, Display)]
#[display("{tensor}")]
pub struct Num<T> {
    tensor: T,
    degree: u8,
}

impl<T: Matrix> Num<T> {
    /// The constant held in `tensor`, writing the real matrix of `cod`; fails
    /// unless `tensor` is of its shape.
    pub fn with_cod(tensor: T, cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = cod;
        if tensor.shape() != x.shape() {
            return Err(crate::unexpected_cod(
                &format!("1 sort of the shape {:?} of the constant", tensor.shape()),
                &cod,
            ));
        }
        Ok(Num {
            tensor,
            degree: x.degree(),
        })
    }

    /// The sorts it reads: none.
    pub(crate) fn dom(&self) -> Mono<Real> {
        Mono::unit()
    }

    /// The sorts it writes.
    pub(crate) fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.tensor.shape(), self.degree)]
    }
}

impl_boundary!(Num<T: Matrix>, Real);

impl<T> Num<T> {
    /// The tensor holding the constant.
    pub fn tensor(&self) -> &T {
        &self.tensor
    }
}

/// The pointwise product `x ↦ C ⊙ x` of `[m, n]` matrices with a constant
/// `C` of shape `[m, n]`, held in a tensor of type `T`: linear in `x`, unlike
/// [`Mul`], which multiplies two variables.
///
/// `C` is a plain real, so the product keeps the degree of `x`.
#[derive(Clone, Copy, Debug, Display)]
#[display("Scale({tensor})")]
pub struct Scale<T> {
    tensor: T,
    degree: u8,
}

impl<T: Matrix> Scale<T> {
    /// The product with the constant held in `tensor`, reading the real
    /// matrix of `dom`, whose degree it keeps; fails unless `tensor` is of
    /// its shape.
    pub fn with_dom(tensor: T, dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = dom;
        if tensor.shape() != x.shape() {
            return Err(crate::unexpected_dom(
                &format!("1 sort of the shape {:?} of C", tensor.shape()),
                &dom,
            ));
        }
        Ok(Scale {
            tensor,
            degree: x.degree(),
        })
    }

    /// The product with the constant held in `tensor`, writing the real
    /// matrix of `cod`, whose degree it keeps; fails unless `tensor` is of its shape.
    pub fn with_cod(tensor: T, cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = cod;
        if tensor.shape() != x.shape() {
            return Err(crate::unexpected_cod(
                &format!("1 sort of the shape {:?} of C", tensor.shape()),
                &cod,
            ));
        }
        Ok(Scale {
            tensor,
            degree: x.degree(),
        })
    }

    /// The sorts it reads.
    pub(crate) fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.tensor.shape(), self.degree)]
    }

    /// The sorts it writes.
    pub(crate) fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.tensor.shape(), self.degree)]
    }
}

impl_boundary!(Scale<T: Matrix>, Real);

impl<T> Scale<T> {
    /// The tensor holding the constant `C`.
    pub fn tensor(&self) -> &T {
        &self.tensor
    }
}

/// Pointwise addition `x + y` of `[m, n]` matrices, of the same degree,
/// which the sum keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Add")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Add {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise subtraction `x - y` of `[m, n]` matrices, of the same degree,
/// which the difference keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Sub")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Sub {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise multiplication `x ⊙ y` of `[m, n]` matrices: the Hadamard
/// product, not the matrix product [`MatMul`]. The degrees of the factors
/// add up: the product of a rate of change by a plain real is a rate of
/// change, and that of two rates of change is of degree 2.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Mul")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Mul {
    shape: [usize; 2],
    /// The degrees `[p, q]` of the factors.
    ///
    /// Entry `i` belongs to input `i`, as indexed in the domain of the
    /// boundary: an array rather than one field per input, so that the
    /// two match by position.
    degrees: [u8; 2],
}

/// Pointwise division `x / y` of `[m, n]` matrices: the Hadamard division
/// `x ⊘ y`. As in SMT-LIB2, `x / 0` is unspecified.
///
/// SMT-LIB2: `(/ x y)`.
///
/// The degree of the divisor is taken off that of the dividend: dividing a
/// rate of change by a plain real is a rate of change, while dividing by a
/// rate of change of a higher degree than the dividend is not defined, as
/// degrees are not negative.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Div")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Div {
    shape: [usize; 2],
    /// The degrees `[p, q]` of the dividend and the divisor.
    ///
    /// Entry `i` belongs to input `i`, as indexed in the domain of the
    /// boundary: an array rather than one field per input, so that the
    /// two match by position.
    degrees: [u8; 2],
}

/// Pointwise square root `x ↦ √x` of `[m, n]` matrices; `√x` for `x < 0` is
/// unspecified, as in torch. Like [`Mul`] and [`Div`] it is not linear, and
/// unlike them it has no SMT-LIB2 `Reals` form, so an atom using it runs in
/// the interpreter but is not translatable to SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Sqrt")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Sqrt {
    shape: [usize; 2],
}

/// Pointwise sine `x ↦ sin x` of `[m, n]` matrices; not translatable to SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Sin")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Sin {
    shape: [usize; 2],
}

/// Pointwise cosine `x ↦ cos x` of `[m, n]` matrices; not translatable to
/// SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Cos")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Cos {
    shape: [usize; 2],
}

/// Pointwise tangent `x ↦ tan x` of `[m, n]` matrices; not translatable to
/// SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Tan")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Tan {
    shape: [usize; 2],
}

/// Pointwise arcsine `x ↦ asin x` of `[m, n]` matrices, in `[-π/2, π/2]`;
/// `asin x` for `|x| > 1` is unspecified, as in torch. Not translatable to
/// SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Asin")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Asin {
    shape: [usize; 2],
}

/// Pointwise arccosine `x ↦ acos x` of `[m, n]` matrices, in `[0, π]`;
/// `acos x` for `|x| > 1` is unspecified, as in torch. Not translatable to
/// SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Acos")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Acos {
    shape: [usize; 2],
}

/// Pointwise arctangent `x ↦ atan x` of `[m, n]` matrices, in `(-π/2, π/2)`;
/// [`Atan2`] gives the angle of a point. Not translatable to SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Atan")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Atan {
    shape: [usize; 2],
}

/// Pointwise exponential `x ↦ eˣ` of `[m, n]` matrices; not translatable to
/// SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Exp")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Exp {
    shape: [usize; 2],
}

/// Pointwise natural logarithm `x ↦ ln x` of `[m, n]` matrices; `ln x` for
/// `x ≤ 0` is unspecified, as in torch. Not translatable to SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Log")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Log {
    shape: [usize; 2],
}

/// Pointwise two-argument arctangent `atan2(y, x)` of `[m, n]` matrices,
/// writing the angle of the point `(x, y)` in `(-π, π]`. Like [`Sqrt`] it runs
/// in the interpreter but is not translatable to SMT.
///
/// Of plain reals, of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Atan2")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Atan2 {
    shape: [usize; 2],
}

/// The linear map `x ↦ A·x`, where `A` is a plain real constant, so the map
/// keeps the degree of `x`. `A` determines the rows of `x` but not its
/// columns, which the map holds.
#[derive(Clone, Copy, Debug, Display)]
#[display("Linear({a})")]
pub struct Linear<T> {
    a: T,
    cols: usize,
    degree: u8,
}

impl<T: Matrix> Linear<T> {
    /// The linear map `x ↦ A·x` reading the real matrix `x` of `dom`, whose
    /// degree it keeps; fails unless `a` is of shape `[m, n]` and `x` of
    /// shape `[n, k]`.
    pub fn with_dom(a: T, dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = dom;
        crate::matrix::check_shape(a.shape())?;
        let ([_, n], [rows, k]) = (a.shape(), x.shape());
        if rows != n {
            return Err(crate::unexpected_dom(
                &format!("1 sort of shape [{n}, k]"),
                &dom,
            ));
        }
        Ok(Linear {
            a,
            cols: k,
            degree: x.degree(),
        })
    }

    /// The linear map `x ↦ A·x` writing the real matrix of `cod`, whose
    /// degree it keeps; fails unless `a` is of shape `[m, n]` and that
    /// matrix of shape `[m, k]`.
    pub fn with_cod(a: T, cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = cod;
        crate::matrix::check_shape(a.shape())?;
        let ([m, _], [rows, k]) = (a.shape(), x.shape());
        if rows != m {
            return Err(crate::unexpected_cod(
                &format!("1 sort of shape [{m}, k]"),
                &cod,
            ));
        }
        Ok(Linear {
            a,
            cols: k,
            degree: x.degree(),
        })
    }

    /// The sorts it reads.
    pub(crate) fn dom(&self) -> Mono<Real> {
        let [_, n] = self.a.shape();
        mono![Real::with_degree([n, self.cols], self.degree)]
    }

    /// The sorts it writes.
    pub(crate) fn cod(&self) -> Mono<Real> {
        let [m, _] = self.a.shape();
        mono![Real::with_degree([m, self.cols], self.degree)]
    }
}

impl_boundary!(Linear<T: Matrix>, Real);

impl<T> Linear<T> {
    /// The tensor of `A`.
    pub fn a(&self) -> &T {
        &self.a
    }
}

/// The affine map `x ↦ A·x + B`, where `A` and `B` are constants: `A` a
/// plain real, and `B` of the degree of `x`, which the map keeps.
#[derive(Clone, Copy, Debug, Display)]
#[display("Affine({a}, {b})")]
pub struct Affine<T> {
    a: T,
    b: T,
    degree: u8,
}

impl<T: Matrix> Affine<T> {
    /// The affine map `x ↦ A·x + B` reading the real matrix `x` of `dom`,
    /// whose degree it keeps; fails unless `a` and `b` are of shapes
    /// `[m, n]` and `[m, k]`, and `x` of shape `[n, k]`.
    pub fn with_dom(a: T, b: T, dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = dom;
        crate::matrix::check_affine(a.shape(), b.shape())?;
        let op = Affine {
            a,
            b,
            degree: x.degree(),
        };
        let ([_, n], [_, k]) = (op.a.shape(), op.b.shape());
        if x.shape() != [n, k] {
            return Err(crate::unexpected_dom(
                &format!("1 sort of shape {:?}", [n, k]),
                &dom,
            ));
        }
        Ok(op)
    }

    /// The affine map `x ↦ A·x + B` writing the real matrix of `cod`, whose degree it keeps;
    /// fails unless `a` and `b` are of shapes `[m, n]` and `[m, k]`, and
    /// that matrix of shape `[m, k]`.
    pub fn with_cod(a: T, b: T, cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [x] = cod;
        crate::matrix::check_affine(a.shape(), b.shape())?;
        let op = Affine {
            a,
            b,
            degree: x.degree(),
        };
        if x.shape() != op.b.shape() {
            return Err(crate::unexpected_cod(
                &format!("1 sort of shape {:?}", op.b.shape()),
                &cod,
            ));
        }
        Ok(op)
    }

    /// The sorts it reads.
    pub(crate) fn dom(&self) -> Mono<Real> {
        let [_, n] = self.a.shape();
        let [_, k] = self.b.shape();
        mono![Real::with_degree([n, k], self.degree)]
    }

    /// The sorts it writes.
    pub(crate) fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.b.shape(), self.degree)]
    }
}

impl_boundary!(Affine<T: Matrix>, Real);

impl<T> Affine<T> {
    /// The tensor of `A`.
    pub fn a(&self) -> &T {
        &self.a
    }

    /// The tensor of `B`.
    pub fn b(&self) -> &T {
        &self.b
    }
}

/// The zero `[m, n]` matrix of a degree, reading nothing: of degree 1, the
/// rate of change of a real matrix that does not change.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Zero")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Zero {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise negation `x ↦ -x` of `[m, n]` matrices, of a degree which
/// the negation keeps.
///
/// SMT-LIB2: `(- x)`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Neg")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Neg {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise absolute value `x ↦ |x|` of `[m, n]` matrices. SMT-LIB2's
/// `Reals` has no `abs`, unlike `Ints`; it is `(ite (>= x 0) x (- x))`.
///
/// Of a degree, which the absolute value keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Abs")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Abs {
    shape: [usize; 2],
    degree: u8,
}

/// The rectified-linear map `x ↦ max(x, 0)`, applied pointwise to
/// `[m, n]` matrices.
///
/// Of a degree, which the map keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("ReLU")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct ReLU {
    shape: [usize; 2],
    degree: u8,
}

/// The index of a maximal entry of an `[m, n]` real matrix, counting its
/// entries row by row, written as a `[1, 1]` matrix of the same sort.
///
/// Of an operand of any degree: the index it writes is of degree 0.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Argmax")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Argmax {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise minimum `min(x, y)` of `[m, n]` matrices.
///
/// Of operands of the same degree, which the minimum keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Min")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Min {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise maximum `max(x, y)` of `[m, n]` matrices.
///
/// Of operands of the same degree, which the maximum keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Max")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Max {
    shape: [usize; 2],
    degree: u8,
}

/// Transposition `xᵀ` of `[m, n]` matrices.
///
/// Of a degree, which the transposition keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Transpose")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Transpose {
    shape: [usize; 2],
    degree: u8,
}

/// The matrix product `x·y` of an `[m, n]` matrix `x` and an `[n, k]`
/// matrix `y`, with the shapes given as `MatMul([[m, n], [n, k]])`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("MatMul")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct MatMul {
    /// The shapes `[[m, n], [n, k]]` of the factors.
    ///
    /// Entry `i` belongs to input `i`, as indexed in the domain of the
    /// boundary: an array rather than one field per input, so that the
    /// two match by position.
    shapes: [[usize; 2]; 2],
    /// The degrees `[p, q]` of the factors, which add up as for [`Mul`],
    /// matching the shapes by position.
    degrees: [u8; 2],
}

/// Pointwise comparison `x < y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(< x y)`.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Lt")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Lt {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise choice `if c then x else y` between `[m, n]` real matrices `x` and `y`,
/// by the boolean matrix `c`, read first.
///
/// SMT-LIB2: `(ite c x y)`.
///
/// Of branches of the same degree, which the choice keeps.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Ite")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Ite {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise comparison `x ≤ y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(<= x y)`.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Le")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Le {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise comparison `x > y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(> x y)`.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Gt")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Gt {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise comparison `x ≥ y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(>= x y)`.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Ge")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Ge {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise comparison `x = y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(= x y)`, of the Core theory.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Eq")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Eq {
    shape: [usize; 2],
    degree: u8,
}

/// Pointwise comparison `x ≠ y` of `[m, n]` matrices, writing an `[m, n]`
/// boolean matrix.
///
/// SMT-LIB2: `(distinct x y)`, of the Core theory.
///
/// Of operands of the same degree.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Ne")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real")
)]
pub struct Ne {
    shape: [usize; 2],
    degree: u8,
}

/// The operations of the theory of real arithmetic, SMT-LIB2's `Reals`,
/// with their boundary in [`Reals`].
///
/// `subenum` defines [`LRA`], the linear ones: all but `Mul`, `Div` and
/// `MatMul`, which multiply or divide two variables. It also generates the
/// casts between them: `From` up to `NRA`, and `TryFrom` down from it.
#[subenum(LRA)]
#[derive(Clone, Copy, Debug, From, Display)]
pub enum NRA<T> {
    #[subenum(LRA)]
    Num(Num<T>),
    #[subenum(LRA)]
    Scale(Scale<T>),
    #[subenum(LRA)]
    Add(Add),
    #[subenum(LRA)]
    Sub(Sub),
    Mul(Mul),
    Div(Div),
    Sqrt(Sqrt),
    Sin(Sin),
    Cos(Cos),
    Tan(Tan),
    Asin(Asin),
    Acos(Acos),
    Atan(Atan),
    Exp(Exp),
    Log(Log),
    Atan2(Atan2),
    #[subenum(LRA)]
    Linear(Linear<T>),
    #[subenum(LRA)]
    Affine(Affine<T>),
    #[subenum(LRA)]
    ReLU(ReLU),
    #[subenum(LRA)]
    Abs(Abs),
    #[subenum(LRA)]
    Neg(Neg),
    #[subenum(LRA)]
    Zero(Zero),
    #[subenum(LRA)]
    Argmax(Argmax),
    #[subenum(LRA)]
    Min(Min),
    #[subenum(LRA)]
    Max(Max),
    #[subenum(LRA)]
    Transpose(Transpose),
    MatMul(MatMul),
    #[subenum(LRA)]
    Lt(Lt),
    #[subenum(LRA)]
    Ite(Ite),
    #[subenum(LRA)]
    BroadcastIte(broadcast::Ite),
    #[subenum(LRA)]
    Le(Le),
    #[subenum(LRA)]
    Gt(Gt),
    #[subenum(LRA)]
    Ge(Ge),
    #[subenum(LRA)]
    Eq(Eq),
    #[subenum(LRA)]
    Ne(Ne),
}

impl_boundary!(NRA<T: Matrix>, Reals; Num, Scale, Add, Sub, Mul, Div, Sqrt, Sin, Cos, Tan, Asin, Acos, Atan, Exp, Log, Atan2, Linear, Affine, ReLU, Abs, Neg, Zero, Argmax, Min, Max, Transpose, MatMul, Lt, Ite, BroadcastIte, Le, Gt, Ge, Eq, Ne);
impl_boundary!(LRA<T: Matrix>, Reals; Num, Scale, Add, Sub, Linear, Affine, ReLU, Abs, Neg, Zero, Argmax, Min, Max, Transpose, Lt, Ite, BroadcastIte, Le, Gt, Ge, Eq, Ne);

/// The product with `C` of shape `[m, n]` maps `[m, n]` matrices to `[m, n]`
/// matrices.
/// Takes matrices of degrees `p` and `q` to one of degree `p + q`.
/// Takes matrices of degrees `p` and `q` to one of degree `p - q`.
/// With `A` of shape `[m, n]`, the map takes `x` of shape `[n, k]` to a
/// matrix of shape `[m, k]`.
/// With `A` of shape `[m, n]` and `B` of shape `[m, k]`, the map takes `x`
/// of shape `[n, k]` to a matrix of shape `[m, k]`.
/// Takes a matrix of shape `[m, n]` to one of shape `[n, m]`.
/// Takes matrices of shapes `[m, n]` and `[n, k]`, and degrees `p` and `q`,
/// to one of shape `[m, k]` and degree `p + q`.
/// Extracts an operation of real arithmetic from a Python object, trying
/// each operation in turn: those carrying no data through their own
/// classes, and [`Num`], [`Scale`], [`Linear`] and [`Affine`] through the extraction that the
/// tensor type `T` provides.
#[cfg(feature = "pyo3")]
impl<'a, 'py, T> pyo3::FromPyObject<'a, 'py> for NRA<T>
where
    Num<T>: pyo3::FromPyObject<'a, 'py>,
    Scale<T>: pyo3::FromPyObject<'a, 'py>,
    Linear<T>: pyo3::FromPyObject<'a, 'py>,
    Affine<T>: pyo3::FromPyObject<'a, 'py>,
{
    type Error = pyo3::PyErr;

    fn extract(ob: pyo3::Borrowed<'a, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        use pyo3::types::PyAnyMethods;

        if let Ok(op) = ob.extract::<Add>() {
            return Ok(NRA::Add(op));
        }
        if let Ok(op) = ob.extract::<Sub>() {
            return Ok(NRA::Sub(op));
        }
        if let Ok(op) = ob.extract::<Mul>() {
            return Ok(NRA::Mul(op));
        }
        if let Ok(op) = ob.extract::<Div>() {
            return Ok(NRA::Div(op));
        }
        if let Ok(op) = ob.extract::<Sqrt>() {
            return Ok(NRA::Sqrt(op));
        }
        if let Ok(op) = ob.extract::<Sin>() {
            return Ok(NRA::Sin(op));
        }
        if let Ok(op) = ob.extract::<Cos>() {
            return Ok(NRA::Cos(op));
        }
        if let Ok(op) = ob.extract::<Tan>() {
            return Ok(NRA::Tan(op));
        }
        if let Ok(op) = ob.extract::<Asin>() {
            return Ok(NRA::Asin(op));
        }
        if let Ok(op) = ob.extract::<Acos>() {
            return Ok(NRA::Acos(op));
        }
        if let Ok(op) = ob.extract::<Atan>() {
            return Ok(NRA::Atan(op));
        }
        if let Ok(op) = ob.extract::<Exp>() {
            return Ok(NRA::Exp(op));
        }
        if let Ok(op) = ob.extract::<Log>() {
            return Ok(NRA::Log(op));
        }
        if let Ok(op) = ob.extract::<Atan2>() {
            return Ok(NRA::Atan2(op));
        }
        if let Ok(op) = ob.extract::<ReLU>() {
            return Ok(NRA::ReLU(op));
        }
        if let Ok(op) = ob.extract::<Abs>() {
            return Ok(NRA::Abs(op));
        }
        if let Ok(op) = ob.extract::<Neg>() {
            return Ok(NRA::Neg(op));
        }
        if let Ok(op) = ob.extract::<Zero>() {
            return Ok(NRA::Zero(op));
        }
        if let Ok(op) = ob.extract::<Argmax>() {
            return Ok(NRA::Argmax(op));
        }
        if let Ok(op) = ob.extract::<Min>() {
            return Ok(NRA::Min(op));
        }
        if let Ok(op) = ob.extract::<Max>() {
            return Ok(NRA::Max(op));
        }
        if let Ok(op) = ob.extract::<Transpose>() {
            return Ok(NRA::Transpose(op));
        }
        if let Ok(op) = ob.extract::<MatMul>() {
            return Ok(NRA::MatMul(op));
        }
        if let Ok(op) = ob.extract::<Lt>() {
            return Ok(NRA::Lt(op));
        }
        if let Ok(op) = ob.extract::<Ite>() {
            return Ok(NRA::Ite(op));
        }
        if let Ok(op) = ob.extract::<broadcast::Ite>() {
            return Ok(NRA::BroadcastIte(op));
        }
        if let Ok(op) = ob.extract::<Le>() {
            return Ok(NRA::Le(op));
        }
        if let Ok(op) = ob.extract::<Gt>() {
            return Ok(NRA::Gt(op));
        }
        if let Ok(op) = ob.extract::<Ge>() {
            return Ok(NRA::Ge(op));
        }
        if let Ok(op) = ob.extract::<Eq>() {
            return Ok(NRA::Eq(op));
        }
        if let Ok(op) = ob.extract::<Ne>() {
            return Ok(NRA::Ne(op));
        }
        if let Ok(op) = ob.extract::<Num<T>>() {
            return Ok(NRA::Num(op));
        }
        if let Ok(op) = ob.extract::<Scale<T>>() {
            return Ok(NRA::Scale(op));
        }
        if let Ok(op) = ob.extract::<Linear<T>>() {
            return Ok(NRA::Linear(op));
        }
        if let Ok(op) = ob.extract::<Affine<T>>() {
            return Ok(NRA::Affine(op));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected an operation of real arithmetic, got {}",
            ob.get_type()
        )))
    }
}

// The Python constructors of the operations carrying no tensor: each takes
// its sizes positionally, in the order of its fields, the shape as a list.
impl Add {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Add {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Add {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Add {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Add, Real);

impl Sub {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Sub {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Sub {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Sub {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Sub, Real);

impl Mul {
    /// The operation reading the real matrices of `dom`; fails unless they are of the same shape.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let [x, y] = dom;
        if x.shape() != y.shape() {
            return Err(crate::unexpected_dom("2 sorts of the same shape", &dom));
        }
        let [p, q] = [x.degree(), y.degree()];
        if p.checked_add(q).is_none() {
            return Err(crate::Error(format!(
                "the product of reals of degrees {p} and {q} is of a degree out of range"
            )));
        }
        Ok(Mul {
            shape: x.shape(),
            degrees: [p, q],
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Mul {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        let [p, q] = self.degrees;
        mono![
            Real::with_degree(self.shape, p),
            Real::with_degree(self.shape, q)
        ]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        // in range: `with_dom` checks it
        let [p, q] = self.degrees;
        mono![Real::with_degree(self.shape, p + q)]
    }
}

impl_boundary!(Mul, Real);

impl Div {
    /// The operation reading the real matrices of `dom`; fails unless they are of the same shape.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let [x, y] = dom;
        if x.shape() != y.shape() {
            return Err(crate::unexpected_dom("2 sorts of the same shape", &dom));
        }
        let [p, q] = [x.degree(), y.degree()];
        if q > p {
            return Err(crate::Error(format!(
                "the quotient of reals of degrees {p} and {q} is of a negative degree"
            )));
        }
        Ok(Div {
            shape: x.shape(),
            degrees: [p, q],
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Div {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        let [p, q] = self.degrees;
        mono![
            Real::with_degree(self.shape, p),
            Real::with_degree(self.shape, q)
        ]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        // not negative: `with_dom` checks it
        let [p, q] = self.degrees;
        mono![Real::with_degree(self.shape, p - q)]
    }
}

impl_boundary!(Div, Real);

impl Sqrt {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Sqrt { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Sqrt { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Sqrt {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Sqrt, Real);

impl Sin {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Sin { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Sin { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Sin {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Sin, Real);

impl Cos {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Cos { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Cos { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Cos {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Cos, Real);

impl Tan {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Tan { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Tan { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Tan {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Tan, Real);

impl Asin {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Asin { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Asin { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Asin {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Asin, Real);

impl Acos {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Acos { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Acos { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Acos {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Acos, Real);

impl Atan {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Atan { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Atan { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Atan {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Atan, Real);

impl Exp {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Exp { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Exp { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Exp {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Exp, Real);

impl Log {
    /// The operation reading the real matrix of `dom`; fails unless it is
    /// plain, of degree 0.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = dom;
        if s.degree() != 0 {
            return Err(crate::unexpected_dom(
                "1 plain real matrix, of degree 0",
                &dom,
            ));
        }
        Ok(Log { shape: s.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Log { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Log {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Log, Real);

impl Atan2 {
    /// The operation reading the real matrices of `dom`; fails unless they are
    /// two plain real matrices, of degree 0, of the same shape.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let [y, x] = dom;
        if y != x || y.degree() != 0 {
            return Err(crate::unexpected_dom(
                "2 plain real matrices of the same shape, of degree 0",
                &dom,
            ));
        }
        Ok(Atan2 { shape: y.shape() })
    }

    /// The operation writing the real matrix of `cod`; fails unless it is
    /// plain, of degree 0.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        if s.degree() != 0 {
            return Err(crate::unexpected_cod(
                "1 plain real matrix, of degree 0",
                &cod,
            ));
        }
        Ok(Atan2 { shape: s.shape() })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Atan2 {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![
            Real::new_unchecked(self.shape),
            Real::new_unchecked(self.shape)
        ]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked(self.shape)]
    }
}

impl_boundary!(Atan2, Real);

impl Zero {
    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Zero {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Zero {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its codomain `cod`.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (cod))]
    fn py_new(cod: Real) -> Result<Self, crate::Error> {
        Self::with_cod([cod])
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str,) {
        ("cod",)
    }

    /// The sorts it reads, as a tuple: none.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        Mono::unit()
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Zero, Real);

impl Neg {
    /// The operation reading the real matrix of `dom`.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Neg {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Neg {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Neg {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Neg, Real);

impl Abs {
    /// The operation reading the real matrix of `dom`.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Abs {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Abs {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Abs {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Abs, Real);

impl ReLU {
    /// The operation reading the real matrix of `dom`.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(ReLU {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(ReLU {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl ReLU {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(ReLU, Real);

impl Argmax {
    /// The operation reading the real matrix of `dom`.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Argmax {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Argmax {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::new_unchecked([1, 1])]
    }
}

impl_boundary!(Argmax, Real);

impl Min {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Min {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Min {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Min {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Min, Real);

impl Max {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Max {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Max {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Max {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }
}

impl_boundary!(Max, Real);

impl Transpose {
    /// The operation reading the real matrix of `dom`.
    pub fn with_dom(dom: [Real; 1]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Transpose {
            shape: s.shape(),
            degree: s.degree(),
        })
    }

    /// The transposition writing the real matrix of `cod`, reading its transpose.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        let [m, n] = s.shape();
        Ok(Transpose {
            shape: [n, m],
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Transpose {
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        mono![Real::with_degree(self.shape, self.degree)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        mono![Real::with_degree(
            [self.shape[1], self.shape[0]],
            self.degree
        )]
    }
}

impl_boundary!(Transpose, Real);

impl MatMul {
    /// The product of the real matrices of `dom`; fails unless the columns of
    /// the first are the rows of the second.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let [x, y] = dom;
        let [lhs, rhs] = [x.shape(), y.shape()];
        if lhs[1] != rhs[0] {
            return Err(crate::Error(format!(
                "cannot multiply a {lhs:?} matrix by a {rhs:?} matrix"
            )));
        }
        let [p, q] = [x.degree(), y.degree()];
        if p.checked_add(q).is_none() {
            return Err(crate::Error(format!(
                "the product of reals of degrees {p} and {q} is of a degree out of range"
            )));
        }
        Ok(MatMul {
            shapes: [lhs, rhs],
            degrees: [p, q],
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl MatMul {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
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

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Real> {
        let [lhs, rhs] = self.shapes;
        let [p, q] = self.degrees;
        mono![Real::with_degree(lhs, p), Real::with_degree(rhs, q)]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Real> {
        let [[m, _], [_, k]] = self.shapes;
        // in range: `with_dom` checks it
        let [p, q] = self.degrees;
        mono![Real::with_degree([m, k], p + q)]
    }
}

impl_boundary!(MatMul, Real);

impl Lt {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Lt {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Lt {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Lt, Reals);

impl Ite {
    /// The choice reading the boolean condition and the branches of `dom`;
    /// fails unless the branches are of the same sort, and the condition of
    /// their shape.
    pub fn with_dom(dom: [Reals; 3]) -> Result<Self, crate::Error> {
        match dom {
            [Reals::Bool(c), Reals::Real(x), Reals::Real(y)]
                if x == y && c.shape() == x.shape() =>
            {
                Ok(Ite {
                    shape: x.shape(),
                    degree: x.degree(),
                })
            }
            _ => Err(crate::unexpected_dom(
                "a condition Bool and two branches Real of its shape",
                &dom,
            )),
        }
    }

    /// The operation writing the real matrix of `cod`.
    pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
        let [s] = cod;
        Ok(Ite {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Ite {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Reals; 3], cod: Option<Real>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![
            Bool::new_unchecked(self.shape).into(),
            Real::with_degree(self.shape, self.degree).into(),
            Real::with_degree(self.shape, self.degree).into()
        ]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into()]
    }
}

impl_boundary!(Ite, Reals);

impl Le {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Le {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Le {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Le, Reals);

impl Gt {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Gt {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Gt {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Gt, Reals);

impl Ge {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Ge {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Ge {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Ge, Reals);

impl Eq {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Eq {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Eq {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Eq, Reals);

impl Ne {
    /// The operation reading the real matrices of `dom`; fails unless they are equal.
    pub fn with_dom(dom: [Real; 2]) -> Result<Self, crate::Error> {
        let s = crate::same_sort(dom)?;
        Ok(Ne {
            shape: s.shape(),
            degree: s.degree(),
        })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Ne {
    /// Python builds it from the parameters that its boundary does not determine,
    /// and its domain `dom`; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Real; 2], cod: Option<Bool>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Reals> {
        mono![Real::with_degree(self.shape, self.degree).into(); 2]
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Reals> {
        mono![Bool::new_unchecked(self.shape).into()]
    }
}

impl_boundary!(Ne, Reals);

/// The operations of the theory that broadcast a scalar operand, of the
/// shape `[1, 1]`, to the shape of the others; the others are in the parent
/// module.
pub mod broadcast {
    use super::*;

    /// Choice `if c then x else y` between whole `[m, n]` real matrices `x` and
    /// `y`, by the scalar boolean `c`, of the shape `[1, 1]`, read first: the
    /// pointwise [`super::Ite`] by `c` broadcast to `[m, n]`.
    ///
    /// SMT-LIB2: `(ite c x y)`, by the only entry of `c`.
    ///
    /// Of branches of the same degree, which the choice keeps.
    #[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
    #[display("Ite")]
    #[cfg_attr(
        feature = "pyo3",
        pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.real.broadcast")
    )]
    pub struct Ite {
        shape: [usize; 2],
        degree: u8,
    }

    impl Ite {
        /// The choice reading the scalar boolean condition and the branches of
        /// `dom`; fails unless the condition is of the shape `[1, 1]` and the
        /// branches of the same sort.
        pub fn with_dom(dom: [Reals; 3]) -> Result<Self, crate::Error> {
            match dom {
                [Reals::Bool(c), Reals::Real(x), Reals::Real(y)]
                    if x == y && c.shape() == [1, 1] =>
                {
                    Ok(Ite {
                        shape: x.shape(),
                        degree: x.degree(),
                    })
                }
                _ => Err(crate::unexpected_dom(
                    "a condition Bool([1, 1]) and two branches Real of the same sort",
                    &dom,
                )),
            }
        }

        /// The choice writing the real matrix of `cod`.
        pub fn with_cod(cod: [Real; 1]) -> Result<Self, crate::Error> {
            let [s] = cod;
            Ok(Ite {
                shape: s.shape(),
                degree: s.degree(),
            })
        }
    }

    #[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
    impl Ite {
        /// Python builds it from the parameters that its boundary does not determine,
        /// and its domain `dom`; its codomain `cod`, when given, must be the one it
        /// writes.
        #[cfg(feature = "pyo3")]
        #[new]
        #[pyo3(signature = (dom, cod = None))]
        fn py_new(dom: [Reals; 3], cod: Option<Real>) -> Result<Self, crate::Error> {
            crate::check_cod(Self::with_dom(dom), cod)
        }

        /// The parameters that its boundary does not determine, then its domain, when it
        /// reads anything, and its codomain.
        #[cfg(feature = "pyo3")]
        #[classattr]
        fn __match_args__() -> (&'static str, &'static str) {
            ("dom", "cod")
        }

        /// The sorts it reads, as a tuple.
        #[cfg_attr(feature = "pyo3", getter)]
        fn dom(&self) -> Mono<Reals> {
            mono![
                Bool::new_unchecked([1, 1]).into(),
                Real::with_degree(self.shape, self.degree).into(),
                Real::with_degree(self.shape, self.degree).into()
            ]
        }

        /// The sorts it writes, as a tuple.
        #[cfg_attr(feature = "pyo3", getter)]
        fn cod(&self) -> Mono<Reals> {
            mono![Real::with_degree(self.shape, self.degree).into()]
        }
    }

    impl_boundary!(Ite, Reals);
}
