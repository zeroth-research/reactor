//! The Python class of the constants of fixed-size bit-vectors.

use crate::Words;
use crate::word::Word;
use base::mono::Mono;
use pyo3::prelude::*;
use pyo3_tch::PyTensor;

/// A constant matrix of bit-vectors of a width: a `torch.Tensor` of
/// integer elements, each holding a bit-vector in its low bits.
#[pyclass(frozen, name = "Num", module = "reactor.word")]
pub struct Num(super::Tensor, usize);

// SAFETY: the tensor is private to this module, which only reads its
// shape and element kind and takes shallow clones of it; libtorch makes
// these thread-safe, counting the references to a tensor atomically.
unsafe impl Sync for Num {}

#[pymethods]
impl Num {
    /// The constant held in `tensor`, writing `cod`. Fails when `tensor` is
    /// not a `torch.Tensor` of two dimensions and integer elements, or `cod`
    /// not of its shape.
    #[new]
    #[pyo3(signature = (tensor, /, cod))]
    fn new(tensor: PyTensor, cod: Word) -> Result<Self, crate::Error> {
        let tensor = super::Tensor(tensor.0);
        super::check_matrix(&tensor)?;
        if !super::is_integer(tensor.kind()) {
            return Err(crate::Error(format!(
                "expected a tensor of integer elements, got {:?}",
                tensor.kind()
            )));
        }
        let op = crate::word::Num::with_cod(tensor, [cod])?;
        Ok(Num(op.tensor().clone(), cod.width()))
    }

    #[getter]
    fn tensor(&self) -> PyTensor {
        PyTensor(self.0.shallow_clone())
    }

    /// The tensors it carries, then its domain, when it reads anything, and
    /// its codomain.
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("tensor", "cod")
    }

    /// The sorts it reads, as a tuple: none.
    #[getter]
    fn dom(slf: &Bound<'_, Self>) -> PyResult<Mono<Words>> {
        let op: crate::word::Num<super::Tensor> = slf.extract()?;
        Ok(op.dom())
    }

    /// The sorts it writes, as a tuple.
    #[getter]
    fn cod(slf: &Bound<'_, Self>) -> PyResult<Mono<Words>> {
        let op: crate::word::Num<super::Tensor> = slf.extract()?;
        Ok(op.cod())
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for crate::word::Num<super::Tensor> {
    type Error = PyErr;

    /// Fails when `ob` is not a [`Num`].
    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let constant = ob.cast::<Num>()?.get();
        let cod = crate::word::Word::new(constant.1, crate::Matrix::shape(&constant.0))?;
        Ok(crate::word::Num::with_cod(constant.0.clone(), [cod])?)
    }
}

impl crate::word::Num<super::Tensor> {
    /// The single `width`-bit word `value`, held as the Python class holds it: in the low
    /// bits of the one `int64` element of a `[1, 1]` tensor, a 64-bit word with its top
    /// bit set as a negative element, its two's complement. Fails unless `value` fits in
    /// `width` bits, at most 64.
    pub fn scalar(value: u64, width: usize) -> Result<Self, crate::Error> {
        if width > 64 {
            return Err(crate::Error(format!(
                "an int64 element holds words of at most 64 bits, got {width}"
            )));
        }
        if width < 64 && value >> width != 0 {
            return Err(crate::Error(format!(
                "the value {value} does not fit in a word of {width} bits"
            )));
        }
        let tensor = tch::Tensor::from_slice(&[value as i64]).reshape([1, 1]);
        Self::with_cod(super::Tensor(tensor), [Word::scalar(width)?])
    }
}

/// Converts an operation of the theory into its Python class: the
/// operations carrying tensors into the classes of this module, holding the
/// same tensors, and the others into their own classes.
impl<'py> IntoPyObject<'py> for crate::word::BV<super::Tensor> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        use crate::word::BV;

        match self {
            BV::Num(op) => {
                let Words::Word(cod) = super::sole(op.cod()) else {
                    unreachable!("a numeral writes a word")
                };
                Num(op.tensor().clone(), cod.width())
                    .into_pyobject(py)
                    .map(Bound::into_any)
            }
            BV::Drop(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Zero(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Fill(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Concat(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Extract(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Repeat(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Not(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::And(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Or(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Xor(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Nand(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Nor(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Xnor(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Neg(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Ite(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::BroadcastIte(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Add(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Sub(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Mul(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Shl(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::RotateLeft(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::RotateRight(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Eq(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Ne(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SDiv(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::Abs(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SRem(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SMod(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::AShr(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SignExtend(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SLt(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SLe(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SGt(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::SGe(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::UDiv(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::URem(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::LShr(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::ZeroExtend(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::ULt(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::ULe(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::UGt(op) => op.into_pyobject(py).map(Bound::into_any),
            BV::UGe(op) => op.into_pyobject(py).map(Bound::into_any),
        }
    }
}
