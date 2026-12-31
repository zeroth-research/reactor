use pyo3::prelude::*;
use theory::Sort;

/// The Python class of a [`reactive::Var`]: an identity and a sort, with no
/// wires. Equality, hashing and ordering go by the identity, as in Rust.
#[pyclass(module = "reactor", frozen, subclass, from_py_object, eq, hash, ord)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub(crate) struct Var {
    base: reactive::Var<Sort>,
}

#[pymethods]
impl Var {
    #[new]
    pub(crate) fn new(dtype: Sort) -> Self {
        let base = reactive::Var::new(dtype);
        Self { base }
    }

    /// Its process-unique identity.
    #[getter]
    fn id(&self) -> usize {
        self.base.id()
    }

    /// Its sort.
    #[getter]
    fn dtype(&self) -> Sort {
        self.base.dtype().clone()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.base)
    }
}

impl Var {
    pub(crate) fn base(&self) -> &reactive::Var<Sort> {
        &self.base
    }
}

/// For keying purposes, a python `Var` is its base var: the borrowed view
/// hashes and compares identically (the wrapper's `Hash`/`Eq`/`Ord` all
/// delegate to the base), so maps keyed by `Var` can be probed with a
/// `&reactive::Var<Sort>` directly.
impl std::borrow::Borrow<reactive::Var<Sort>> for Var {
    fn borrow(&self) -> &reactive::Var<Sort> {
        &self.base
    }
}

impl From<reactive::Var<Sort>> for Var {
    fn from(base: reactive::Var<Sort>) -> Self {
        Self { base }
    }
}
