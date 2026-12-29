use pyo3::prelude::*;
use theory::Any;

/// The Python class of a [`reactive::Var`]: an identity and a sort, with no
/// wires. Equality, hashing and ordering go by the identity, as in Rust.
#[pyclass(module = "reactor", frozen, subclass, from_py_object, eq, hash, ord)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub(crate) struct Var {
    base: reactive::Var<Any>,
}

#[pymethods]
impl Var {
    #[new]
    pub(crate) fn new(dtype: Any) -> Self {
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
    fn dtype(&self) -> Any {
        self.base.dtype().clone()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.base)
    }
}

impl Var {
    pub(crate) fn base(&self) -> &reactive::Var<Any> {
        &self.base
    }
}

/// For keying purposes, a python `Var` is its base var: the borrowed view
/// hashes and compares identically (the wrapper's `Hash`/`Eq`/`Ord` all
/// delegate to the base), so maps keyed by `Var` can be probed with a
/// `&reactive::Var<Any>` directly.
impl std::borrow::Borrow<reactive::Var<Any>> for Var {
    fn borrow(&self) -> &reactive::Var<Any> {
        &self.base
    }
}

impl From<reactive::Var<Any>> for Var {
    fn from(base: reactive::Var<Any>) -> Self {
        Self { base }
    }
}
