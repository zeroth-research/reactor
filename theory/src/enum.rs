//! Enumerations: finite sets of members, each set a sort of its own.
//!
//! An enumeration declares its members by their names, such as `idle`,
//! `busy` and `done`, at least one, each an ASCII identifier, and none
//! starting and ending with `_`, as the dunders, such as `__len__`, and the
//! sunders, such as `_len_`, that Python reserves. It is *nominal*: each
//! declaration is a new enumeration, of a process-unique identity, as a wire is. Two enumerations
//! declared with the same names are different sorts, and so are their
//! members, which are told apart by the enumeration they belong to: the
//! `idle` of one is not the `idle` of another.
//!
//! # Equality
//!
//! Enumerations are compared by identity: two enumerations are equal iff
//! they are the same declaration, or its copies. The comparison is derived:
//! it reads the identity first, which settles it, as only the copies of an
//! enumeration share its identity, and with it its members.
//!
//! # Operations
//!
//! The operations on enumerations, one type per operation:
//!
//! - [`Member`] — a member of an enumeration.
//! - [`Eq`](struct@Eq), [`Ne`] — equality and disequality of two values of
//!   an enumeration.
//! - [`Ite`] — choice between two values of an enumeration, by a boolean.
//!
//! And one choice, from a value to the finite type of the members, [`Fin`],
//! which a run branches on:
//!
//! - [`Select`] — the select of the member of a value.
//!
//! Every operation carries the enumerations it reads or writes, and so
//! enough information to compute its [`Boundary`]. The
//! comparisons write, and the choice reads, a [`Bool`] of the shape
//! `[1, 1]`, so their boundary is in the sorts of [`Enums`]. [`Op`] gathers them all, with its boundary in
//! [`Enums`] too.

use crate::Enums;
use crate::bool::Bool;
use crate::zero::Real0;
use base::differentiable::Differentiable;
use base::fin::Fin;
use base::mono;
use base::mono::Mono;
use base::ops::Boundary;
use derive_more::{Display, From};
#[cfg(feature = "pyo3")]
use pyo3::prelude::*;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An enumeration: the sort of the members it declares, in the order of
/// their declaration.
///
/// Each enumeration has a process-unique identity, assigned at creation, and
/// is equal exactly to itself and its copies, which share the names of its
/// members, so that copying it is cheap.
#[derive(Clone, PartialEq, Debug, Eq)]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, hash, str, module = "reactor.enum")
)]
pub struct Enum {
    id: usize,
    /// The names of the members, in the order of their declaration, at
    /// least one and none repeated.
    members: Arc<[String]>,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn is_identifier(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(|c: char| c.is_ascii_digit())
        && s.chars().all(|c| c == '_' || c.is_ascii_alphanumeric())
}

impl Enum {
    /// A new enumeration, of a fresh identity, declaring the members named
    /// `members`, in order: a sort that no other enumeration is, whatever
    /// its names.
    ///
    /// Fails when it declares no member, or a name is repeated, or is not an
    /// ASCII identifier, `[A-Za-z_][A-Za-z0-9_]*`, or is reserved: starts and
    /// ends with `_`, as the dunders, such as `__len__`, and the sunders, such
    /// as `_len_`.
    pub fn new<I>(members: I) -> Result<Self, crate::Error>
    where
        I: IntoIterator,
        I::Item: Into<String>,
    {
        let members: Vec<String> = members.into_iter().map(Into::into).collect();
        if members.is_empty() {
            return Err(crate::Error(
                "an enumeration declares at least one member, got none".to_string(),
            ));
        }
        for (i, m) in members.iter().enumerate() {
            if members[..i].contains(m) {
                return Err(crate::Error(format!(
                    "the member {m:?} of an enumeration is repeated"
                )));
            }
            if !is_identifier(m.as_str()) {
                return Err(crate::Error(format!(
                    "the member {m:?} of an enumeration is not an identifier"
                )));
            }
            if m.starts_with('_') && m.ends_with('_') {
                return Err(crate::Error(format!(
                    "the member {m:?} of an enumeration is reserved"
                )));
            }
        }
        Ok(Enum {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            members: members.into(),
        })
    }

    /// Its members, in the order of their declaration.
    pub fn members(&self) -> impl Iterator<Item = Member> + '_ {
        (0..self.members.len()).map(|position| Member {
            sort: self.clone(),
            position,
        })
    }

    /// Its member named `name`, or `None` when it declares none of that
    /// name.
    pub fn get(&self, name: &str) -> Option<Member> {
        let position = self.members.iter().position(|m| m == name)?;
        Some(Member {
            sort: self.clone(),
            position,
        })
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }
}

/// Python builds it from the names of its members, each an argument,
/// `Enum("idle", "busy")`, a new enumeration, and matches it by nothing. It gives its members as its attributes, each by
/// its name: `e.idle`, and by indexing it with that name: `e["idle"]`, and
/// iterates over them, in the order of their declaration: `list(e)`.
#[cfg(feature = "pyo3")]
#[pymethods]
impl Enum {
    #[new]
    #[pyo3(signature = (*members))]
    fn py_new(members: Vec<String>) -> Result<Self, crate::Error> {
        Self::new(members)
    }

    #[classattr]
    fn __match_args__(py: Python<'_>) -> Bound<'_, pyo3::types::PyTuple> {
        pyo3::types::PyTuple::empty(py)
    }

    /// Writes it in angle brackets as `<reactor.enum Enum3>`.
    fn __repr__(&self) -> String {
        format!("<reactor.enum {self}>")
    }

    /// Its members, in the order of their declaration.
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
        self.members()
            .collect::<Vec<_>>()
            .into_pyobject(py)?
            .try_iter()
    }

    /// The number of its members.
    fn __len__(&self) -> usize {
        self.len()
    }

    /// Its member named `name`, by indexing: `e["idle"]`.
    fn __getitem__(&self, name: &str) -> PyResult<Member> {
        self.get(name).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!(
                "the enumeration {self} declares no member named {name:?}"
            ))
        })
    }

    /// Its member named `name`, as the attribute of that name. Python asks
    /// for it only when the class has no attribute of that name, which the
    /// members never are, as their names are neither dunders nor sunders.
    fn __getattr__(&self, name: &str) -> PyResult<Member> {
        self.get(name).ok_or_else(|| {
            pyo3::exceptions::PyAttributeError::new_err(format!(
                "the enumeration {self} declares no member named {name:?}"
            ))
        })
    }
}

/// Hashes it by its identity, which settles its equality.
impl Hash for Enum {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

/// Writes it by its identity: `Enum3`, a plain symbol, which the encodings,
/// as Z3's, name its sort by.
impl fmt::Display for Enum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Enum{}", self.id)
    }
}

/// The enumerations are discrete, so their tangent is trivial: the singleton
/// sort [`Real0`].
impl Differentiable for Enum {
    type Tangent = Real0;

    fn tangent(self) -> Real0 {
        Real0
    }
}

/// A member of an enumeration: the constant that writes it, got from its
/// enumeration by its name, with [`Enum::get`].
///
/// It holds its enumeration and the position of the member among those the
/// enumeration declares, in the order of their declaration, from 0: not its
/// name, which the enumeration keeps.
///
/// It is hashable, as its enumeration is, consistently with its equality:
/// by its enumeration and its position in it.
#[derive(Clone, PartialEq, Debug, Eq, Hash)]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, hash, str, module = "reactor.enum")
)]
pub struct Member {
    /// Its enumeration.
    sort: Enum,
    /// The position of the member in its enumeration.
    ///
    /// It is not exposed, intentionally: no getter gives it, in Rust or in
    /// Python, and no implementation should rely on it. A member is told
    /// apart by its identity, its enumeration and its name, and the position
    /// is only how it is stored, which may change.
    position: usize,
}

/// Writes it by its name, qualified by its enumeration, as Python's `enum`
/// writes its members: `Enum3.busy`, a plain symbol too, as the names of the
/// members are identifiers, which the encodings name the member by.
impl fmt::Display for Member {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.sort, self.name())
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Member {
    /// Python builds it from its name `name`, the parameter that its
    /// boundary does not determine, and its codomain `cod`, the enumeration
    /// declaring it, which gives it as the attribute of its name too; fails
    /// when `cod` declares no member of that name.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (name, /, cod))]
    fn py_new(name: &str, cod: Enum) -> Result<Self, crate::Error> {
        cod.get(name).ok_or_else(|| {
            crate::Error(format!(
                "the enumeration {cod} declares no member named {name:?}"
            ))
        })
    }

    /// The parameters that its boundary does not determine, then its domain, when it
    /// reads anything, and its codomain.
    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("name", "cod")
    }

    /// Writes it in angle brackets as `<reactor.enum Enum3.idle>`.
    #[cfg(feature = "pyo3")]
    fn __repr__(&self) -> String {
        format!("<reactor.enum {self}>")
    }

    /// Its name, as its enumeration declares it.
    #[cfg_attr(feature = "pyo3", getter)]
    pub fn name(&self) -> &str {
        &self.sort.members[self.position]
    }

    /// The sorts it reads, as a tuple: none.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Enum> {
        Mono::unit()
    }

    /// The sorts it writes, as a tuple: its enumeration.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Enum> {
        mono![self.sort.clone()]
    }
}

impl_boundary!(Member, Enum);

/// Equality `x = y` of two values of an enumeration, writing a [`Bool`] of
/// the shape `[1, 1]`.
///
/// SMT-LIB2: `(= x y)`.
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Eq")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.enum")
)]
pub struct Eq {
    sort: Enum,
}

/// Disequality `x ≠ y` of two values of an enumeration, writing a [`Bool`]
/// of the shape `[1, 1]`.
///
/// SMT-LIB2: `(distinct x y)`.
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Ne")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.enum")
)]
pub struct Ne {
    sort: Enum,
}

impl Eq {
    /// The comparison reading the enumerations of `dom`; fails unless they
    /// are the same enumeration.
    pub fn with_dom(dom: [Enum; 2]) -> Result<Self, crate::Error> {
        if dom[0] != dom[1] {
            return Err(crate::unexpected_dom("2 values of one enumeration", &dom));
        }
        let [x, _] = dom;
        Ok(Eq { sort: x })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Eq {
    /// Python builds it from its domain `dom`, two values of one
    /// enumeration; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Enum; 2], cod: Option<Enums>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: its enumeration, twice.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Enums> {
        mono![self.sort.clone().into(); 2]
    }

    /// The sorts it writes, as a tuple: a boolean of the shape `[1, 1]`.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Enums> {
        mono![Bool::new_unchecked([1, 1]).into()]
    }
}

impl_boundary!(Eq, Enums);

impl Ne {
    /// The comparison reading the enumerations of `dom`; fails unless they
    /// are the same enumeration.
    pub fn with_dom(dom: [Enum; 2]) -> Result<Self, crate::Error> {
        if dom[0] != dom[1] {
            return Err(crate::unexpected_dom("2 values of one enumeration", &dom));
        }
        let [x, _] = dom;
        Ok(Ne { sort: x })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Ne {
    /// Python builds it from its domain `dom`, two values of one
    /// enumeration; its codomain `cod`, when given, must be the one it
    /// writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Enum; 2], cod: Option<Enums>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: its enumeration, twice.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Enums> {
        mono![self.sort.clone().into(); 2]
    }

    /// The sorts it writes, as a tuple: a boolean of the shape `[1, 1]`.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Enums> {
        mono![Bool::new_unchecked([1, 1]).into()]
    }
}

impl_boundary!(Ne, Enums);

/// Choice `if c then x else y` between two values `x` and `y` of an
/// enumeration, by the scalar boolean `c`, of the shape `[1, 1]`, read
/// first.
///
/// SMT-LIB2: `(ite c x y)`.
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Ite")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.enum")
)]
pub struct Ite {
    sort: Enum,
}

impl Ite {
    /// The choice reading the scalar boolean condition and the branches of
    /// `dom`; fails unless the condition is of the shape `[1, 1]` and the
    /// branches of the same enumeration.
    pub fn with_dom(dom: [Enums; 3]) -> Result<Self, crate::Error> {
        match &dom {
            [Enums::Bool(c), Enums::Enum(x), Enums::Enum(y)] if x == y && c.shape() == [1, 1] => {
                Ok(Ite { sort: x.clone() })
            }
            _ => Err(crate::unexpected_dom(
                "a condition Bool([1, 1]) and two branches of the same enumeration",
                &dom,
            )),
        }
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Ite {
    /// Python builds it from its domain `dom`, the condition and the two
    /// branches; its codomain `cod`, when given, must be the one it writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Enums; 3], cod: Option<Enum>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: a boolean of the shape `[1, 1]`, then
    /// its enumeration, twice.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Enums> {
        mono![
            Bool::new_unchecked([1, 1]).into(),
            self.sort.clone().into(),
            self.sort.clone().into()
        ]
    }

    /// The sorts it writes, as a tuple: its enumeration.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Enums> {
        mono![self.sort.clone().into()]
    }
}

impl_boundary!(Ite, Enums);

/// The select of a value of an enumeration, `e → I ⊕ … ⊕ I`, one summand for each member,
/// in the order of their declaration: the select of a choice among the members, at the
/// summand of the member of the value. It computes the select only: the branches that
/// it selects among, and their merge, are not its own, as the inputs and the output of
/// a multiplexer are not its select.
#[derive(Clone, PartialEq, Debug, Eq, Display)]
#[display("Select")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.enum")
)]
pub struct Select {
    sort: Enum,
}

impl Select {
    /// The select of a value of the enumeration of `dom`.
    pub fn with_dom(dom: [Enum; 1]) -> Result<Self, crate::Error> {
        let [x] = dom;
        Ok(Select { sort: x })
    }

    /// The enumeration whose values it selects by.
    pub fn sort(&self) -> &Enum {
        &self.sort
    }
}

#[cfg(feature = "pyo3")]
#[pymethods]
impl Select {
    /// Python builds it from its domain `dom`, a value of an enumeration.
    #[new]
    fn py_new(dom: Enum) -> Result<Self, crate::Error> {
        Self::with_dom([dom])
    }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple: its enumeration.
    #[getter(dom)]
    fn py_dom(&self) -> Mono<Enum> {
        Boundary::dom(self)
    }

    /// The finite type of its outcomes, as a tuple of its summands: one empty tuple for
    /// each member, in the order of their declaration.
    #[getter(cod)]
    fn py_cod(&self) -> Fin {
        Boundary::cod(self)
    }
}

/// The boundary of a select: from a value of its enumeration to the finite type of its
/// members, [`Fin`], a choice by its codomain.
impl Boundary for Select {
    type Gen = Enum;
    type Dom = Mono<Enum>;
    type Cod = Fin;

    fn dom(&self) -> Mono<Enum> {
        mono![self.sort.clone()]
    }

    fn cod(&self) -> Fin {
        Fin(self.sort.len())
    }
}

/// The operations of the theory of enumerations, with their boundary in
/// [`Enums`].
#[derive(Clone, Debug, From, Display)]
pub enum Op {
    Member(Member),
    Eq(Eq),
    Ne(Ne),
    Ite(Ite),
}

impl_boundary!(Op, Enums; Member, Eq, Ne, Ite);

/// Extracts an operation of the theory of enumerations from a Python object,
/// trying each operation in turn, through its own class.
#[cfg(feature = "pyo3")]
impl<'a, 'py> FromPyObject<'a, 'py> for Op {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(op) = ob.extract::<Member>() {
            return Ok(Op::Member(op));
        }
        if let Ok(op) = ob.extract::<Eq>() {
            return Ok(Op::Eq(op));
        }
        if let Ok(op) = ob.extract::<Ne>() {
            return Ok(Op::Ne(op));
        }
        if let Ok(op) = ob.extract::<Ite>() {
            return Ok(Op::Ite(op));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected an operation of the theory of enumerations, got {}",
            ob.get_type()
        )))
    }
}

/// Converts an operation of the theory of enumerations into its Python
/// class.
#[cfg(feature = "pyo3")]
impl<'py> IntoPyObject<'py> for Op {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Op::Member(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Eq(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Ne(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Ite(op) => op.into_pyobject(py).map(Bound::into_any),
        }
    }
}
