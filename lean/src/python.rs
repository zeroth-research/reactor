//! The Python layer of the crate, with the feature `pyo3`.
//!
//! [`register`] adds to a Python module the functions `theory_file`, the Lean
//! file of the operations, and `code`, the Lean code of a sort or of an
//! operation as Python holds them, its matrices torch tensors. [`code`] gives
//! the Lean code of any value as a Python result, raising where the value has
//! none: the crate `python` gives its blocks, atoms and modules their Lean
//! code by it, which Python reads as their method `lean()`.

use crate::Lean;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::fmt::{self, Write};
use theory::Any;
use theory::torch::Tensor;

/// The operations as Python holds them, their matrices torch tensors.
type Op = theory::Op<Tensor>;

/// The Lean code of `x`, or a `ValueError` where it has none, as where an
/// operation of it is a probability distribution, or a constant that holds an
/// infinity or a NaN.
pub fn code<T: Lean + ?Sized>(x: &T) -> PyResult<String> {
    let mut out = String::new();
    write!(out, "{}", x.lean()).map_err(|fmt::Error| {
        PyValueError::new_err(
            "no Lean code: an operation has no counterpart in Lean, as a probability \
             distribution, or a constant that holds an infinity or a NaN",
        )
    })?;
    Ok(out)
}

/// The Lean file of the operations of all theories, which the Lean code of a
/// module uses and must follow: [`theory_file`](crate::theory_file).
#[pyfunction]
#[pyo3(name = "theory_file")]
fn py_theory_file() -> String {
    crate::theory_file()
}

/// The Lean code of `x`: of a sort its Lean type, and of an operation its Lean
/// term, a definition of the file of the operations applied to the sizes of
/// its matrices. Raises a `TypeError` for anything else, and a `ValueError` as
/// [`code`] does.
#[pyfunction]
#[pyo3(name = "code")]
fn py_code(x: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(sort) = x.extract::<Any>() {
        return code(&sort);
    }
    if let Ok(op) = x.extract::<Op>() {
        return code(&op);
    }
    Err(PyTypeError::new_err(format!(
        "expected a sort or an operation, got {}",
        x.get_type()
    )))
}

/// Adds the functions `theory_file` and `code` to `module`.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_theory_file, module)?)?;
    module.add_function(wrap_pyfunction!(py_code, module)?)?;
    Ok(())
}
