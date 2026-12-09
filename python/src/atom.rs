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
pub(crate) struct Atom {
    base: reactive::Atom<Op, Op, Op, Any>,
}

// SAFETY: the operations of the atom may hold `tch::Tensor`s, which are not
// `Sync`, as libtorch tensors are pointers. Nothing here mutates them: they
// are only read and shallow-cloned, and libtorch counts the references to a
// tensor atomically, as for the classes of `theory::torch`.
unsafe impl Sync for Atom {}

impl From<reactive::Atom<Op, Op, Op, Any>> for Atom {
    fn from(base: reactive::Atom<Op, Op, Op, Any>) -> Self {
        Self { base }
    }
}

#[pymethods]
impl Atom {
    /// The atom controlling `ctrl`, by the constructor whose arguments
    /// are exactly those given, besides `ctrl`:
    ///
    /// - `read`, `wait`, `init`, `update`, `delay`: [`Atom::hybrid`]
    /// - `read`, `wait`, `init`, `update`: [`Atom::sequential`]
    /// - `read`, `wait`, `init`, `delay`: [`Atom::differential`]
    /// - `read`, `wait`, `update`: [`Atom::jump`]
    /// - `read`, `wait`, `update`, `delay`: [`Atom::uninitialized`]
    /// - `read`, `wait`, `delay`: [`Atom::flow`]
    /// - `wait`, `init`: [`Atom::constant`]
    /// - `wait`, `init`, `update`, the same block: [`Atom::combinatorial`]
    /// - none: [`Atom::hold`]
    ///
    /// Fails on any other combination.
    #[new]
    #[pyo3(signature = (ctrl, read = None, wait = None, init = None, update = None, delay = None))]
    pub(crate) fn new(
        ctrl: &Bound<'_, PyAny>,
        read: Option<&Bound<'_, PyAny>>,
        wait: Option<&Bound<'_, PyAny>>,
        init: Option<&Bound<'_, Block>>,
        update: Option<&Bound<'_, Block>>,
        delay: Option<&Bound<'_, Block>>,
    ) -> PyResult<Self> {
        match (read, wait, init, update, delay) {
            (Some(read), Some(wait), Some(init), Some(update), Some(delay)) => {
                Self::hybrid(ctrl, read, wait, init, update, delay)
            }
            (Some(read), Some(wait), Some(init), Some(update), None) => {
                Self::sequential(ctrl, read, wait, init, update)
            }
            (Some(read), Some(wait), Some(init), None, Some(delay)) => {
                Self::differential(ctrl, read, wait, init, delay)
            }
            (Some(read), Some(wait), None, Some(update), None) => {
                Self::jump(ctrl, read, wait, update)
            }
            (Some(read), Some(wait), None, Some(update), Some(delay)) => {
                Self::uninitialized(ctrl, read, wait, update, delay)
            }
            (Some(read), Some(wait), None, None, Some(delay)) => {
                Self::flow(ctrl, read, wait, delay)
            }
            (None, Some(wait), Some(init), None, None) => Self::constant(ctrl, wait, init),
            // the same block, by identity, as init and as update
            (None, Some(wait), Some(init), Some(update), None) if init.is(update) => {
                Self::combinatorial(ctrl, wait, init)
            }
            (None, None, None, None, None) => Self::hold(ctrl),
            _ => Err(PyTypeError::new_err(
                "No atom constructor takes these arguments",
            )),
        }
    }

    #[staticmethod]
    pub(crate) fn sequential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        update: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let update = update.get().base().clone();

        match reactive::Atom::sequential(ctrl, read, wait, init, update) {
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
        delay: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let delay = delay.get().base().clone();

        match reactive::Atom::differential(ctrl, read, wait, init, delay) {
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
        update: &Bound<'_, Block>,
        delay: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let init = init.get().base().clone();
        let update = update.get().base().clone();
        let delay = delay.get().base().clone();

        match reactive::Atom::hybrid(ctrl, read, wait, init, update, delay) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn jump(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        update: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let update = update.get().base().clone();

        match reactive::Atom::jump(ctrl, read, wait, update) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn uninitialized(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        update: &Bound<'_, Block>,
        delay: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let update = update.get().base().clone();
        let delay = delay.get().base().clone();

        match reactive::Atom::uninitialized(ctrl, read, wait, update, delay) {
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
    pub(crate) fn hold(ctrl: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;

        match reactive::Atom::hold(ctrl) {
            Ok(base) => Ok(base.into()),
            Err(msg) => Err(PyException::new_err(msg)),
        }
    }

    #[staticmethod]
    pub(crate) fn flow(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        delay: &Bound<'_, Block>,
    ) -> PyResult<Self> {
        let ctrl = try_var_iter_cloned(ctrl)?;
        let read = try_var_iter_cloned(read)?;
        let wait = try_var_iter_cloned(wait)?;
        let delay = delay.get().base().clone();

        match reactive::Atom::flow(ctrl, read, wait, delay) {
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
    fn update(&self) -> Block {
        self.base.update().clone().into()
    }

    #[getter]
    fn delay(&self) -> Block {
        self.base.delay().clone().into()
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

    fn __repr__(&self) -> String {
        format!("{:?}", self.base)
    }
}

impl Atom {
    pub(crate) fn base(&self) -> &reactive::Atom<Op, Op, Op, Any> {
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
