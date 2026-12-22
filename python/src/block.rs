use crate::term::Term;
use crate::wire::Wire;
use crate::{Op, try_term_iter_cloned, try_wire_iter_cloned, wires_untyped_to_repr};
use base::mono::{Boundary, Mono};
use pyo3::exceptions::{PyException, PyIndexError};
use pyo3::prelude::*;
use theory::Any;

/// The Python class of a [`dataflow::diagram::Block`]: terms over declared
/// read and write interfaces, kept as given, as in
/// [`dataflow::diagram::Block::new`].
#[pyclass(module = "reactor", frozen, sequence)]
pub(crate) struct Block {
    base: dataflow::diagram::Block<Op, Any>,
}

// SAFETY: as for `Term`, the terms of the block may hold `tch::Tensor`s,
// which are only read and shallow-cloned here.
unsafe impl Sync for Block {}

#[pymethods]
impl Block {
    /// The block of `terms` with the declared inputs `read` and outputs
    /// `write`, checked as in [`dataflow::diagram::Block::new`].
    #[new]
    fn new(
        read: &Bound<'_, PyAny>,
        write: &Bound<'_, PyAny>,
        terms: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let read = try_wire_iter_cloned(read)?;
        let write = try_wire_iter_cloned(write)?;
        let terms = try_term_iter_cloned::<Op>(terms)?;

        match dataflow::diagram::Block::new(read, write, terms.map(Ok)) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// The inputs, in declared order.
    #[getter]
    fn read(&self) -> Vec<Wire> {
        self.base.read().iter().cloned().map(Wire::from).collect()
    }

    /// The outputs, in declared order.
    #[getter]
    fn write(&self) -> Vec<Wire> {
        self.base.write().iter().cloned().map(Wire::from).collect()
    }

    /// The domain: the sorts of the inputs.
    #[getter]
    fn dom(&self) -> Mono<Any> {
        self.base.dom()
    }

    /// The codomain: the sorts of the outputs.
    #[getter]
    fn cod(&self) -> Mono<Any> {
        self.base.cod()
    }

    fn __getitem__(&self, index: usize) -> PyResult<Term> {
        self.base
            .get(index)
            .map(|t| t.clone().into())
            .ok_or(PyIndexError::new_err("index out of bounds"))
    }

    fn __len__(&self) -> usize {
        self.base.len()
    }

    /// Its Lean code, as the crate `lean` writes it: the Lean function of its
    /// terms, from the values of its inputs to those of its outputs, which
    /// uses the operations of `reactor.lean.theory_file()`. Raises a
    /// `ValueError` where an operation has no counterpart in Lean.
    fn lean(&self) -> PyResult<String> {
        lean::python::code(&self.base)
    }

    fn __repr__(&self) -> String {
        let read = wires_untyped_to_repr(self.base.read());
        let write = wires_untyped_to_repr(self.base.write());
        format!(
            "Block({} -> {}, {:?})",
            read,
            write,
            self.base.iter().collect::<Vec<_>>()
        )
    }
}

impl Block {
    pub(crate) fn base(&self) -> &dataflow::diagram::Block<Op, Any> {
        &self.base
    }
}

impl From<dataflow::diagram::Block<Op, Any>> for Block {
    fn from(base: dataflow::diagram::Block<Op, Any>) -> Self {
        Self { base }
    }
}
