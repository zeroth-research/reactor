use crate::wire::Wire;
use crate::*;
use pyo3::exceptions::{PyException, PyIndexError};
use theory::Any;

#[pyclass(module = "reactor", frozen)]
pub(crate) struct Term {
    base: dataflow::diagram::Term<Op, Any>,
}

// SAFETY: the operations of the term may hold `tch::Tensor`s, which are not
// `Sync`, as libtorch tensors are pointers. Nothing here mutates them: they
// are only read and shallow-cloned, and libtorch counts the references to a
// tensor atomically, as for the classes of `theory::torch`.
unsafe impl Sync for Term {}

#[pymethods]
impl Term {
    /// The term of `itype` reading the wires `read`, and writing new wires, one of each
    /// sort of the codomain of `itype`, which it gives as `write`.
    #[staticmethod]
    fn function(itype: &Bound<'_, PyAny>, read: &Bound<'_, PyAny>) -> PyResult<Self> {
        let itype: Op = itype.extract()?;
        let read = try_wire_iter_cloned(read)?;

        match dataflow::diagram::Term::function(itype, read) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// The term of `itype` reading nothing, and writing new wires, as `function`.
    #[staticmethod]
    fn constant(itype: &Bound<'_, PyAny>) -> PyResult<Self> {
        let itype: Op = itype.extract()?;

        match dataflow::diagram::Term::constant(itype) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// The term of `itype` reading `read`, or nothing, and writing new wires.
    #[new]
    #[pyo3(signature = (itype, read = None))]
    fn new(itype: &Bound<'_, PyAny>, read: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match read {
            Some(read) => Self::function(itype, read),
            None => Self::constant(itype),
        }
    }

    #[getter]
    fn write(slf: PyRef<'_, Self>) -> PyResult<TermInterface> {
        Self::interface(slf, TermInterfaceType::Write)
    }

    #[getter]
    fn read(slf: PyRef<'_, Self>) -> PyResult<TermInterface> {
        Self::interface(slf, TermInterfaceType::Read)
    }

    #[getter]
    fn itype(&self) -> Op {
        self.base.itype().clone()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.base)
    }
}

impl Term {
    pub(crate) fn base(&self) -> &dataflow::diagram::Term<Op, Any> {
        &self.base
    }

    fn interface(slf: PyRef<'_, Self>, titype: TermInterfaceType) -> PyResult<TermInterface> {
        let py = slf.py();
        Ok(TermInterface {
            term: slf.into_pyobject(py)?.unbind(),
            interface: titype,
        })
    }
}

impl From<dataflow::diagram::Term<Op, Any>> for Term {
    fn from(base: dataflow::diagram::Term<Op, Any>) -> Self {
        Self { base }
    }
}

#[derive(Clone)]
pub(crate) enum TermInterfaceType {
    Read,
    Write,
}
#[pyclass(module = "reactor", sequence)]
struct TermInterface {
    term: Py<Term>,
    interface: TermInterfaceType,
}

impl TermInterface {
    fn base(&self) -> &[dataflow::diagram::Wire<Any>] {
        let base = &self.term.get().base;
        match self.interface {
            TermInterfaceType::Read => base.read(),
            TermInterfaceType::Write => base.write(),
        }
    }
}

#[pymethods]
impl TermInterface {
    fn __repr__(&self) -> String {
        wires_untyped_to_repr(self.base())
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let other = match try_iter_borrow::<Wire>(other) {
            Ok(other) => other,
            Err(_) => return false,
        };

        let mut this = self.base().iter();
        let mut other = other.into_iter();
        loop {
            match (this.next(), other.next()) {
                (Some(this), Some(Ok(other))) => {
                    if this != other.base() {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }

    fn __getitem__(&self, index: usize) -> PyResult<Wire> {
        self.base()
            .get(index)
            .map(|w| w.clone().into())
            .ok_or(PyIndexError::new_err("index out of bounds"))
    }

    fn __len__(&self) -> usize {
        self.base().len()
    }
}
