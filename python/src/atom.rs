use crate::Op;
use crate::block::Block;
use crate::var::Var;
use crate::{try_iter_borrow, try_var_iter_cloned};
use pyo3::exceptions::{PyException, PyIndexError, PyTypeError};
use pyo3::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use theory::Any;

#[pyclass(module = "reactor", frozen)]
#[allow(clippy::type_complexity)]
pub(crate) struct Atom {
    base: reactive::Atom<
        dataflow::diagram::Block<Op, Any>,
        dataflow::diagram::Block<Op, Any>,
        dataflow::diagram::Block<Op, Any>,
        Any,
    >,
}

// SAFETY: the operations of the atom may hold `tch::Tensor`s, which are not
// `Sync`, as libtorch tensors are pointers. Nothing here mutates them: they
// are only read and shallow-cloned, and libtorch counts the references to a
// tensor atomically, as for the classes of `theory::torch`.
unsafe impl Sync for Atom {}

impl
    From<
        reactive::Atom<
            dataflow::diagram::Block<Op, Any>,
            dataflow::diagram::Block<Op, Any>,
            dataflow::diagram::Block<Op, Any>,
            Any,
        >,
    > for Atom
{
    fn from(
        base: reactive::Atom<
            dataflow::diagram::Block<Op, Any>,
            dataflow::diagram::Block<Op, Any>,
            dataflow::diagram::Block<Op, Any>,
            Any,
        >,
    ) -> Self {
        Self { base }
    }
}

#[pymethods]
impl Atom {
    /// The atom controlling `ctrl`, by the constructor of the blocks given:
    ///
    /// - `init`, `next`, `flow`: [`Atom::hybrid`]
    /// - `init`, `next`: [`Atom::sequential`]
    /// - `init`, `flow`: [`Atom::differential`]
    /// - `init`: [`Atom::constant`]
    /// - `init`, and the same block as `next`: [`Atom::combinatorial`]
    ///
    /// and without `init`, by the constructor of the same name with an implicit
    /// init, [`Atom::hybrid_implicit`] and the others. A missing `read` or
    /// `wait` is empty. A constant atom reads its controlled variables only:
    /// its `read` is empty or `ctrl`; an implicit one awaits nothing, and a
    /// combinatorial one reads nothing.
    #[new]
    #[pyo3(signature = (ctrl, read = None, wait = None, init = None, next = None, flow = None))]
    pub(crate) fn new(
        ctrl: &Bound<'_, PyAny>,
        read: Option<&Bound<'_, PyAny>>,
        wait: Option<&Bound<'_, PyAny>>,
        init: Option<&Bound<'_, Block>>,
        next: Option<&Bound<'_, Block>>,
        flow: Option<&Bound<'_, Block>>,
    ) -> PyResult<Self> {
        let ctrl: Vec<_> = try_var_iter_cloned(ctrl)?.collect();
        let read: Vec<_> = match read {
            Some(read) => try_var_iter_cloned(read)?.collect(),
            None => Vec::new(),
        };
        let wait: Vec<_> = match wait {
            Some(wait) => try_var_iter_cloned(wait)?.collect(),
            None => Vec::new(),
        };
        let block = |b: &Bound<'_, Block>| b.get().base().clone();

        let atom = match (init, next, flow) {
            // the same block, by identity, as init and as next
            (Some(init), Some(next), None) if init.is(next) => {
                if !read.is_empty() {
                    return Err(PyTypeError::new_err("A combinatorial atom reads nothing"));
                }
                reactive::Atom::combinatorial(ctrl, wait, block(init))
            }
            (Some(init), Some(next), Some(flow)) => {
                reactive::Atom::hybrid(ctrl, read, wait, block(init), block(next), block(flow))
            }
            (Some(init), Some(next), None) => {
                reactive::Atom::sequential(ctrl, read, wait, block(init), block(next))
            }
            (Some(init), None, Some(flow)) => {
                reactive::Atom::differential(ctrl, read, wait, block(init), block(flow))
            }
            (Some(init), None, None) => {
                if !read.is_empty() && read != ctrl {
                    return Err(PyTypeError::new_err(
                        "A constant atom reads its controlled variables only",
                    ));
                }
                reactive::Atom::constant(ctrl, wait, block(init))
            }
            (None, Some(next), Some(flow)) => {
                reactive::Atom::hybrid_implicit(ctrl, read, wait, block(next), block(flow))
            }
            (None, Some(next), None) => {
                reactive::Atom::sequential_implicit(ctrl, read, wait, block(next))
            }
            (None, None, Some(flow)) => {
                reactive::Atom::differential_implicit(ctrl, read, wait, block(flow))
            }
            (None, None, None) => {
                if !read.is_empty() && read != ctrl {
                    return Err(PyTypeError::new_err(
                        "A constant atom reads its controlled variables only",
                    ));
                }
                if !wait.is_empty() {
                    return Err(PyTypeError::new_err(
                        "An atom with an implicit init and no update awaits nothing",
                    ));
                }
                reactive::Atom::constant_implicit(ctrl)
            }
        };
        atom.map(Into::into).map_err(PyException::new_err)
    }

    #[staticmethod]
    pub(crate) fn sequential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        next: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let next = next.get().base().clone();

        match reactive::Atom::sequential(ctrl, read, wait, init, next) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn differential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let flow = flow.get().base().clone();

        match reactive::Atom::differential(ctrl, read, wait, init, flow) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn hybrid(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        next: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let next = next.get().base().clone();
        let flow = flow.get().base().clone();

        match reactive::Atom::hybrid(ctrl, read, wait, init, next, flow) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn constant(
        ctrl: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();

        match reactive::Atom::constant(ctrl, wait, init) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn combinatorial(
        ctrl: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        assign: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let wait = try_var_iter_cloned(wait)?;
        let assign = assign.get().base().clone();

        match reactive::Atom::combinatorial(ctrl, wait, assign) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// [`reactive::Atom::hybrid_implicit`]
    #[staticmethod]
    pub(crate) fn hybrid_implicit(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        next: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let next = next.get().base().clone();
        let flow = flow.get().base().clone();

        match reactive::Atom::hybrid_implicit(ctrl, read, wait, next, flow) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// [`reactive::Atom::sequential_implicit`]
    #[staticmethod]
    pub(crate) fn sequential_implicit(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        next: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let next = next.get().base().clone();

        match reactive::Atom::sequential_implicit(ctrl, read, wait, next) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// [`reactive::Atom::differential_implicit`]
    #[staticmethod]
    pub(crate) fn differential_implicit(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        flow: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let flow = flow.get().base().clone();

        match reactive::Atom::differential_implicit(ctrl, read, wait, flow) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    /// [`reactive::Atom::constant_implicit`]
    #[staticmethod]
    pub(crate) fn constant_implicit(ctrl: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;

        match reactive::Atom::constant_implicit(ctrl) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[getter]
    fn read(slf: PyRef<'_, Self>) -> PyResult<AtomInterface> {
        Self::interface(slf, AtomInterfaceType::Read)
    }

    #[getter]
    fn ctrl(slf: PyRef<'_, Self>) -> PyResult<AtomInterface> {
        Self::interface(slf, AtomInterfaceType::Ctrl)
    }

    #[getter]
    fn wait(slf: PyRef<'_, Self>) -> PyResult<AtomInterface> {
        Self::interface(slf, AtomInterfaceType::Await)
    }

    #[getter]
    fn init(&self) -> Block {
        self.base.init().clone().into()
    }

    #[getter]
    fn next(&self) -> Block {
        self.base.next().clone().into()
    }

    #[getter]
    fn flow(&self) -> Block {
        self.base.flow().clone().into()
    }

    /// Renders the atom with variables named by `names`; variables
    /// without an entry print as `#{id}`. Don't rely on the fallback - it may change anytime
    fn show(&self, names: HashMap<Var, String>) -> String {
        self.base
            .with_varnames(|v| match names.get(v) {
                Some(name) => Cow::Borrowed(name.as_str()),
                None => Cow::Owned(format!("#{}", v.id())),
            })
            .to_string()
    }

    /// Its Lean code, as the crate `lean` writes it: the definitions `init`,
    /// `next` and `flow` of its blocks, which use the operations of
    /// `reactor.lean.theory_file()`. Raises a `ValueError` where an operation
    /// has no counterpart in Lean.
    fn lean(&self) -> PyResult<String> {
        lean::python::code(&self.base)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.base)
    }
}

impl Atom {
    #[allow(clippy::type_complexity)]
    pub(crate) fn base(
        &self,
    ) -> &reactive::Atom<
        dataflow::diagram::Block<Op, Any>,
        dataflow::diagram::Block<Op, Any>,
        dataflow::diagram::Block<Op, Any>,
        Any,
    > {
        &self.base
    }

    fn interface(slf: PyRef<'_, Self>, interface: AtomInterfaceType) -> PyResult<AtomInterface> {
        let py = slf.py();
        let atom = slf.into_pyobject(py)?.unbind();
        Ok(AtomInterface { atom, interface })
    }
}

#[derive(Clone)]
enum AtomInterfaceType {
    Read,
    Ctrl,
    Await,
}

#[pyclass(module = "reactor", sequence)]
struct AtomInterface {
    atom: Py<Atom>,
    interface: AtomInterfaceType,
}

impl AtomInterface {
    fn base(&self) -> &reactive::atom::Interface<Any> {
        let atom = &self.atom.get().base;
        match self.interface {
            AtomInterfaceType::Read => atom.read(),
            AtomInterfaceType::Await => atom.wait(),
            AtomInterfaceType::Ctrl => atom.ctrl(),
        }
    }
}
#[pymethods]
impl AtomInterface {
    fn __repr__(&self) -> String {
        format!("{:?}", self.base().iter().collect::<Vec<_>>())
    }

    fn __getitem__(&self, index: usize) -> PyResult<Var> {
        self.base()
            .get(index)
            .map(|v| Var::from(v.clone()))
            .ok_or(PyIndexError::new_err("index out of bounds"))
    }

    fn __len__(&self) -> usize {
        self.base().len()
    }

    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> bool {
        let other = match try_iter_borrow::<Var>(other) {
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

    fn __contains__(&self, item: &Bound<'_, PyAny>) -> bool {
        match item.extract::<PyRef<Var>>() {
            Ok(var) => self.base().contains(var.base()),
            Err(_) => false,
        }
    }
}
