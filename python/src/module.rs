use crate::*;
use pyo3::Py;
use pyo3::exceptions::{PyException, PyIndexError, PyTypeError};
use pyo3::types::{PyDict, PyIterator, PyTuple};
use std::borrow::Cow;
use std::collections::HashMap;
use theory::Sort;

#[pyclass(module = "reactor", subclass, frozen)]
#[allow(clippy::type_complexity)]
pub(crate) struct Module {
    pub(crate) base: reactive::Module<
        dataflow::diagram::Block<Op, Sort>,
        dataflow::diagram::Block<Op, Sort>,
        dataflow::diagram::Block<Op, Sort>,
        Sort,
    >,
}

// SAFETY: the operations of the module may hold `tch::Tensor`s, which are not
// `Sync`, as libtorch tensors are pointers. Nothing here mutates them: they
// are only read and shallow-cloned, and libtorch counts the references to a
// tensor atomically, as for the classes of `theory::torch`.
unsafe impl Sync for Module {}

impl Module {
    fn partially_observable<A>(atoms: A, hide: &Bound<'_, PyAny>) -> PyResult<Self>
    where
        A: IntoIterator<
            Item = reactive::Atom<
                dataflow::diagram::Block<Op, Sort>,
                dataflow::diagram::Block<Op, Sort>,
                dataflow::diagram::Block<Op, Sort>,
                Sort,
            >,
        >,
    {
        let hide = Hide::try_from(hide)?;
        let module = reactive::Module::observable(atoms).and_then(|m| m.hide(hide.as_fn()));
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
        A: IntoIterator<
            Item = reactive::Atom<
                dataflow::diagram::Block<Op, Sort>,
                dataflow::diagram::Block<Op, Sort>,
                dataflow::diagram::Block<Op, Sort>,
                Sort,
            >,
        >,
    {
        let module = reactive::Module::observable(atoms);
        module.map(Into::into).map_err(PyException::new_err)
    }
}

#[pymethods]
impl Module {
    /// Positional atoms build a single module of them, positional modules
    /// compose in parallel, and with `ctrl` the module is atomic, of the atom
    /// `Atom(ctrl, read, wait, init, next, flow)`; with nothing, the
    /// module is empty. When given, exactly the `obs` variables are
    /// observable, or the `hide` variables are hidden, but not both.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*args, ctrl = None, read = None, wait = None, init = None, next = None, flow = None, obs = None, hide = None, **_kwargs))]
    fn new(
        args: &Bound<'_, PyTuple>,
        ctrl: Option<&Bound<'_, PyAny>>,
        read: Option<&Bound<'_, PyAny>>,
        wait: Option<&Bound<'_, PyAny>>,
        init: Option<&Bound<'_, Block>>,
        next: Option<&Bound<'_, Block>>,
        flow: Option<&Bound<'_, Block>>,
        obs: Option<&Bound<'_, PyAny>>,
        hide: Option<&Bound<'_, PyAny>>,
        // accepted but unused: subclasses extending Module pass their own
        // keyword arguments through this constructor
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let atomic = ctrl.or(read).or(wait).is_some() || init.or(next).or(flow).is_some();

        if !args.is_empty() && atomic {
            return Err(PyTypeError::new_err(
                "positional arguments take atoms or modules, not the keywords of an atom",
            ));
        }

        let module = if !args.is_empty() {
            //============================================================
            // Construct composed module
            //============================================================
            if args.get_item(0)?.cast::<Module>().is_ok() {
                // a sequence of modules composes in parallel
                let modules: Vec<_> = try_iter_borrow::<Self>(args)?.collect::<PyResult<_>>()?;
                reactive::Module::compose(modules.iter().map(|m| m.base.clone()))
            } else if args.get_item(0)?.cast::<Atom>().is_ok() {
                // a sequence of atoms builds a single module
                let atoms: Vec<_> = try_iter_borrow::<Atom>(args)?.collect::<PyResult<_>>()?;
                reactive::Module::observable(atoms.iter().map(|a| a.base().clone()))
            } else {
                return Err(PyTypeError::new_err(
                    "positional arguments take atoms or modules",
                ));
            }
        } else if atomic {
            //============================================================
            // Construct atomic module
            //============================================================
            let Some(ctrl) = ctrl else {
                return Err(PyTypeError::new_err(
                    "missing `ctrl`? An atomic module needs some",
                ));
            };
            let atom = Atom::new(ctrl, read, wait, init, next, flow)?;
            reactive::Module::observable([atom.base().clone()])
        } else {
            Ok(reactive::Module::empty())
        };
        let module = module.map_err(PyException::new_err)?;

        //============================================================
        // Apply obs or hide
        //============================================================
        let module = match (obs, hide) {
            (Some(_), Some(_)) => {
                return Err(PyTypeError::new_err(
                    "give either `obs` or `hide`, not both",
                ));
            }
            (Some(obs), None) => module.observe(try_var_iter_cloned(obs)?),
            (None, Some(hide)) => {
                let hide = Hide::try_from(hide)?;
                let module = module.hide(hide.as_fn());
                hide.err()?;
                module
            }
            (None, None) => Ok(module),
        };

        module.map(Into::into).map_err(PyException::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, next, *, hide = None))]
    fn sequential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        next: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::sequential(ctrl, read, wait, init, next)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, flow, *, hide = None))]
    fn differential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::differential(ctrl, read, wait, init, flow)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, init, next, flow, *, hide = None))]
    fn hybrid(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        init: &Bound<'_, Block>,
        next: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::hybrid(ctrl, read, wait, init, next, flow)?, hide)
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
    #[pyo3(signature = (ctrl, read, wait, next, flow, *, hide = None))]
    fn default_hybrid(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        next: &Bound<'_, Block>,
        flow: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::default_hybrid(ctrl, read, wait, next, flow)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, next, *, hide = None))]
    fn default_sequential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        next: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::default_sequential(ctrl, read, wait, next)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, read, wait, flow, *, hide = None))]
    fn default_differential(
        ctrl: &Bound<'_, PyAny>,
        read: &Bound<'_, PyAny>,
        wait: &Bound<'_, PyAny>,
        flow: &Bound<'_, Block>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::default_differential(ctrl, read, wait, flow)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (ctrl, *, hide = None))]
    fn default_constant(
        ctrl: &Bound<'_, PyAny>,
        hide: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::atomic(Atom::default_constant(ctrl)?, hide)
    }

    #[staticmethod]
    #[pyo3(signature = (*modules))]
    fn compose(modules: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let modules: Vec<_> = try_iter_borrow::<Self>(modules)?.collect::<PyResult<_>>()?;
        let modules = modules.iter().map(|r| r.base.clone());
        let module = reactive::Module::compose(modules);
        module.map(Into::into).map_err(PyException::new_err)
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

    /// This module with exactly the `obs` variables observable: leaving out
    /// a controlled variable hides it, putting a private one back unhides
    /// it, and adding an unused one widens the externals.
    fn observe(&self, obs: &Bound<'_, PyAny>) -> PyResult<Module> {
        let module = self.base.clone().observe(try_var_iter_cloned(obs)?);
        module.map(Into::into).map_err(PyException::new_err)
    }
}

impl
    From<
        reactive::Module<
            dataflow::diagram::Block<Op, Sort>,
            dataflow::diagram::Block<Op, Sort>,
            dataflow::diagram::Block<Op, Sort>,
            Sort,
        >,
    > for Module
{
    fn from(
        base: reactive::Module<
            dataflow::diagram::Block<Op, Sort>,
            dataflow::diagram::Block<Op, Sort>,
            dataflow::diagram::Block<Op, Sort>,
            Sort,
        >,
    ) -> Self {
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
#[pyclass(module = "reactor")]
struct ModuleInterface {
    module: Py<Module>,
    interface: ModuleInterfaceType,
}

impl ModuleInterface {
    fn base(&self) -> &reactive::module::Interface<Sort> {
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

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let vars: Vec<Var> = self.base().iter().map(|v| Var::from(v.clone())).collect();
        PyTuple::new(py, vars)?.try_iter()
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
