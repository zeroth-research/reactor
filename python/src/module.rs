use crate::*;
use pyo3::Py;
use pyo3::exceptions::{PyException, PyIndexError, PyTypeError};
use pyo3::types::{PyDict, PyTuple};
use std::borrow::Cow;
use std::collections::HashMap;
use theory::Any;

#[pyclass(module = "reactor", subclass, frozen)]
pub(crate) struct Module {
    pub(crate) base: reactive::Module<Op, Op, Op, Any>,
}

// SAFETY: the operations of the module may hold `tch::Tensor`s, which are not
// `Sync`, as libtorch tensors are pointers. Nothing here mutates them: they
// are only read and shallow-cloned, and libtorch counts the references to a
// tensor atomically, as for the classes of `theory::torch`.
unsafe impl Sync for Module {}

impl Module {
    fn partially_observable<A>(atoms: A, hide: &Bound<'_, PyAny>) -> PyResult<Self>
    where
        A: IntoIterator<Item = reactive::Atom<Op, Op, Op, Any>>,
    {
        let hide = Hide::try_from(hide)?;
        let module = reactive::Module::partially_observable(atoms, hide.as_fn());
        hide.err()
            .and_then(|()| module.map(Into::into).map_err(PyException::new_err))
    }

    /// The module of the single atom `atom`, hiding the `hide` variables
    /// when given.
    fn atomic(atom: Atom, hide: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let atom = atom.base().clone();
        if let Some(hide) = hide {
            Self::partially_observable([atom], hide)
        } else {
            Self::observable([atom])
        }
    }

    fn observable<A>(atoms: A) -> PyResult<Self>
    where
        A: IntoIterator<Item = reactive::Atom<Op, Op, Op, Any>>,
    {
        let module = reactive::Module::observable(atoms);
        module.map(Into::into).map_err(PyException::new_err)
    }
}

#[pymethods]
impl Module {
    /// Positional atoms build a single module of them, positional modules
    /// compose in parallel, and with `ctrl` the module is atomic, of the atom
    /// `Atom(ctrl, read, wait, init, update, delay)`; with nothing, the
    /// module is empty. The `hide` variables are hidden when given.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*args, ctrl = None, read = None, wait = None, init = None, update = None, delay = None, hide = None, **_kwargs))]
    fn new(
        args: &Bound<'_, PyTuple>,
        ctrl: Option<&Bound<'_, PyAny>>,
        read: Option<&Bound<'_, PyAny>>,
        wait: Option<&Bound<'_, PyAny>>,
        init: Option<&Bound<'_, Block>>,
        update: Option<&Bound<'_, Block>>,
        delay: Option<&Bound<'_, Block>>,
        hide: Option<&Bound<'_, PyAny>>,
        // accepted but unused: subclasses extending Module pass their own
        // keyword arguments through this constructor
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let atomic = ctrl.is_some()
            || read.is_some()
            || wait.is_some()
            || init.is_some()
            || update.is_some()
            || delay.is_some();
        if !args.is_empty() && !atomic && args.get_item(0)?.cast::<Module>().is_ok() {
            // a sequence of modules composes in parallel
            Self::compose(args, hide)
        } else if !args.is_empty() && !atomic && args.get_item(0)?.cast::<Atom>().is_ok() {
            // a sequence of atoms builds a single module
            let atoms: Vec<_> = try_iter_borrow::<Atom>(args)?.collect::<PyResult<_>>()?;
            let atoms = atoms.iter().map(|a| a.base().clone());
            if let Some(hide) = hide {
                Self::partially_observable(atoms, hide)
            } else {
                Self::observable(atoms)
            }
        } else if !args.is_empty() {
            Err(PyTypeError::new_err(
                "positional arguments take atoms or modules",
            ))
        } else if atomic {
            if let Some(ctrl) = ctrl {
                Self::atomic(Atom::new(ctrl, read, wait, init, update, delay)?, hide)
            } else {
                Err(PyTypeError::new_err(
                    "missing `ctrl`? An atomic module needs some",
                ))
            }
        } else {
            Ok(reactive::Module::empty().into())
        }
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, update, *, hide = None))]
    fn sequential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        update: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::sequential(ctrl, read, wait, init, update)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, delay, *, hide = None))]
    fn differential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        delay: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::differential(ctrl, read, wait, init, delay)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, update, delay, *, hide = None))]
    fn hybrid(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        update: &Bound<'_, Block>,
        delay: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::hybrid(ctrl, read, wait, init, update, delay)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, update, *, hide = None))]
    fn jump(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        update: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::jump(ctrl, read, wait, update)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, update, delay, *, hide = None))]
    fn uninitialized(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        update: &Bound<'_, Block>,
        delay: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::uninitialized(ctrl, read, wait, update, delay)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, delay, *, hide = None))]
    fn flow(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        delay: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::flow(ctrl, read, wait, delay)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, wait, init, *, hide = None))]
    fn constant(
        ctrl: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::constant(ctrl, wait, init)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, wait, assign, *, hide = None))]
    fn combinatorial(
        ctrl: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        assign: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::combinatorial(ctrl, wait, assign)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, *, hide = None))]
    fn hold(ctrl: &Bound<'_, PyAny>, hide: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Self::atomic(Atom::hold(ctrl)?, hide)
    }

    /// The parallel composition of a sequence of modules: all shared
    /// observable variables are coupled and the `hide` variables are hidden
    /// when provided.
    #[staticmethod]
    #[pyo3(signature = (*modules, hide = None))]
    fn compose(modules: &Bound<'_, PyTuple>, hide: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let modules: Vec<_> = try_iter_borrow::<Self>(modules)?.collect::<PyResult<_>>()?;
        let modules = modules.iter().map(|r| r.base.clone());
        if let Some(hide) = hide {
            let hide = Hide::try_from(hide)?;
            let module = reactive::Module::compose_hiding(modules, hide.as_fn());
            hide.err()
                .and_then(|()| module.map(Into::into).map_err(PyException::new_err))
        } else {
            let module = reactive::Module::compose(modules);
            module.map(Into::into).map_err(PyException::new_err)
        }
    }

    #[getter]
    fn extl(slf: PyRef<'_, Self>) -> PyResult<ModuleInterface> {
        Self::interface(slf, ModuleInterfaceType::Extl)
    }

    #[getter]
    fn intf(slf: PyRef<'_, Self>) -> PyResult<ModuleInterface> {
        Self::interface(slf, ModuleInterfaceType::Intf)
    }

    #[getter]
    fn prvt(slf: PyRef<'_, Self>) -> PyResult<ModuleInterface> {
        Self::interface(slf, ModuleInterfaceType::Prvt)
    }

    #[getter]
    fn obs(slf: PyRef<'_, Self>) -> PyResult<ModuleInterface> {
        Self::interface(slf, ModuleInterfaceType::Obs)
    }

    #[getter]
    fn ctrl(slf: PyRef<'_, Self>) -> PyResult<ModuleInterface> {
        Self::interface(slf, ModuleInterfaceType::Ctrl)
    }

    #[getter]
    fn atoms(slf: PyRef<'_, Self>) -> PyResult<ModuleAtoms> {
        let py = slf.py();
        let module = slf.into_pyobject(py)?.unbind();
        Ok(ModuleAtoms { module })
    }

    fn closed(&self) -> bool {
        self.base.is_closed()
    }

    fn open(&self) -> bool {
        self.base.is_open()
    }

    /// Renders the module with variables named by `names`; variables
    /// without an entry print as `#{id}`.
    fn with_varnames(&self, names: HashMap<Var, String>) -> String {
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

    fn __str__(&self) -> String {
        self.base
            .with_varnames(|v| Cow::Owned(format!("#{}", v.id())))
            .to_string()
    }

    fn __mul__(&self, other: PyRef<Module>) -> PyResult<Module> {
        let module = reactive::Module::compose([self.base.clone(), other.base.clone()]);
        module.map(Into::into).map_err(PyException::new_err)
    }

    fn hide(&self, hide: &Bound<'_, PyAny>) -> PyResult<Module> {
        let hide = Hide::try_from(hide)?;
        let module = self.base.clone().hide(hide.as_fn());
        hide.err()?;
        module.map(Into::into).map_err(PyException::new_err)
    }
}

impl From<reactive::Module<Op, Op, Op, Any>> for Module {
    fn from(base: reactive::Module<Op, Op, Op, Any>) -> Self {
        Self { base }
    }
}

impl Module {
    fn interface(
        slf: PyRef<'_, Self>,
        interface: ModuleInterfaceType,
    ) -> PyResult<ModuleInterface> {
        let py = slf.py();
        let module = slf.into_pyobject(py)?.unbind();
        Ok(ModuleInterface { module, interface })
    }
}

#[derive(Clone)]
enum ModuleInterfaceType {
    Extl,
    Intf,
    Prvt,
    Obs,
    Ctrl,
}
#[pyclass(module = "reactor", sequence)]
struct ModuleInterface {
    module: Py<Module>,
    interface: ModuleInterfaceType,
}

impl ModuleInterface {
    fn base(&self) -> &reactive::module::Interface<Any> {
        let module = &self.module.get().base;
        match self.interface {
            ModuleInterfaceType::Extl => module.extl(),
            ModuleInterfaceType::Intf => module.intf(),
            ModuleInterfaceType::Prvt => module.prvt(),
            ModuleInterfaceType::Obs => module.obs(),
            ModuleInterfaceType::Ctrl => module.ctrl(),
        }
    }
}
#[pymethods]
impl ModuleInterface {
    fn __repr__(&self) -> String {
        format!("{:?}", self.base().iter().collect::<Vec<_>>())
    }

    fn __getitem__(&self, index: usize) -> PyResult<Var> {
        self.base()
            .nth(index)
            .map(|v| Var::from(v.clone()))
            .ok_or(PyIndexError::new_err("index out of bounds"))
    }

    fn __len__(&self) -> usize {
        self.base().len()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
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

#[pyclass(module = "reactor", sequence)]
struct ModuleAtoms {
    module: Py<Module>,
}

#[pymethods]
impl ModuleAtoms {
    fn __getitem__(&self, index: usize) -> PyResult<Atom> {
        let module = &self.module.get().base;
        let atoms = module.atoms();
        let result = atoms.get(index).cloned().map(Into::into);
        result.ok_or(PyIndexError::new_err("index out of bounds"))
    }

    fn __len__(&self) -> usize {
        let module = &self.module.get().base;
        module.atoms().len()
    }
}
