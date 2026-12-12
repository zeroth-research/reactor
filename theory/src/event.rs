/*!
# Events

Defines the sorts [`Event`] of events, and their operations, [`Xor`] and
[`Init`]. An event is encoded as a boolean that flips when the event happens: a step
happens the event when it changes its value, and does not when it keeps it.
Its state alone, the parity of the number of times it happened, means nothing.

The values of an event form a torsor over the booleans: a value is shifted by
a boolean, and two values differ by one, but no boolean is a value. [`Xor`] is
both, chosen by its domain:

- the shift `e ⊕ c`, or `c ⊕ e`, of a value `e` of an event by a [`Bool`] `c`
  of the shape `[1, 1]`, a value of the same event: the event flipped, sent,
  when `c` holds, and kept when it does not;
- the difference `x ⊕ y` of two values of an event, a [`Bool`] of the shape
  `[1, 1]`: of its next and its latched value, `X(e) ⊕ e`, whether it happens.

Every other operation on events is one of these: the flip is `e ⊕ true`, the
comparisons `x ⊕ y` and its negation, and the choice between two values of an
event, `e ⊕ a` and `e ⊕ b`, the shift `e ⊕ ite(c, a, b)`. The event kept, so
that none happens, is the operation `Skip` of every sort, which keeps a value
in a step that does not write it.

## One sort per event

Each event is its own sort, with a fresh identity, as a wire is: two events
are never of the same sort. [`Xor`] reads values of a single event, so that its
values meet only those of the same event. This makes an event memoryless by its
typing: no value of an event is made of booleans alone, nor compared with,
chosen against or copied into another event, so that its state, which would
carry the parity of its past, is never observed but through its own change,
`X(e) ⊕ e`, and no event is flipped but by the step that owns it.

## The initial value

[`Init`] writes the initial value of an event, reading nothing: the one value
of an event made of nothing. As the state of an event is never observed, any
initial value would do, and [`Init`] fixes one. It belongs in an initial
action only: in an update, `X(e) = Init` would send the event exactly when its
latched value is not the initial one, observing the parity of its past.

In SMT-LIB2, an event is a `Bool`, [`Xor`] is `xor`, and [`Init`] is `false`.
*/

use crate::Bools;
use crate::bool::Bool;
use crate::zero::Real0;
use base::differentiable::Differentiable;
use base::mono;
use base::mono::Mono;
use derive_more::{Display, From};
#[cfg(feature = "pyo3")]
use pyo3::prelude::*;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The sort of an event: a value that, as a boolean, flips when the event
/// happens. Each event is its own sort, of a process-unique identity: two
/// events are equal exactly when they are the same event, or its copies.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, hash, str, module = "reactor.event")
)]
pub struct Event {
    id: usize,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

/// Python builds it from nothing, a new event, and matches it by nothing.
#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Event {
    /// A new event, of a fresh identity: a sort no other event has. It has no
    /// `Default`, which would make a fresh sort look like a common one.
    #[allow(clippy::new_without_default)]
    #[cfg_attr(feature = "pyo3", new)]
    pub fn new() -> Self {
        Event {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__(py: Python<'_>) -> Bound<'_, pyo3::types::PyTuple> {
        pyo3::types::PyTuple::empty(py)
    }
}

/// Writes it by its identity, as wires are: `Event#3`.
impl fmt::Display for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Event#{}", self.id)
    }
}

/// Events are discrete, so their tangent is trivial: the singleton sort
/// [`Real0`].
impl Differentiable for Event {
    type Tangent = Real0;

    fn tangent(self) -> Real0 {
        Real0
    }
}

/// The exclusive or `x ⊕ y` of a value of an event with a value of the same
/// event, writing their difference, a [`Bool`] of the shape `[1, 1]`, or with
/// such a boolean, in either order, writing the event shifted by it.
///
/// SMT-LIB2: `(xor x y)`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Xor")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.event")
)]
pub struct Xor {
    dom: [Bools; 2],
    cod: Bools,
}

impl Xor {
    /// The exclusive or reading the sorts of `dom`: two values of the same
    /// event, for their difference, or a value of an event and a boolean of the
    /// shape `[1, 1]`, in either order, for its shift. Fails otherwise.
    pub fn with_dom(dom: [Bools; 2]) -> Result<Self, crate::Error> {
        let cod = match &dom {
            // the difference of two values of an event
            [Bools::Event(x), Bools::Event(y)] if x == y => Bool::new_unchecked([1, 1]).into(),
            // the shift of an event by a boolean
            [Bools::Event(e), Bools::Bool(c)] | [Bools::Bool(c), Bools::Event(e)]
                if c.shape() == [1, 1] =>
            {
                (*e).into()
            }
            _ => {
                return Err(crate::unexpected_dom(
                    "two values of the same event, or an event and a Bool([1, 1]) in either order",
                    &dom,
                ));
            }
        };
        Ok(Xor { dom, cod })
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Xor {
    /// Python builds it from its domain `dom`, two values of the same event, or
    /// a value of an event and a boolean of the shape `[1, 1]`, in either
    /// order; its codomain `cod`, when given, must be the one it writes.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (dom, cod = None))]
    fn py_new(dom: [Bools; 2], cod: Option<Bools>) -> Result<Self, crate::Error> {
        crate::check_cod(Self::with_dom(dom), cod)
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("dom", "cod")
    }

    /// The sorts it reads, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Bools> {
        Mono::from_iter(self.dom.iter().cloned())
    }

    /// The sorts it writes, as a tuple.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Bools> {
        mono![self.cod]
    }
}

impl_boundary!(Xor, Bools);

/// The initial value of an event, reading nothing; it belongs in an initial
/// action only.
///
/// SMT-LIB2: `false`.
#[derive(Clone, Copy, PartialEq, Debug, Eq, Display)]
#[display("Init")]
#[cfg_attr(
    feature = "pyo3",
    pyo3::pyclass(frozen, from_py_object, eq, str, module = "reactor.event")
)]
pub struct Init {
    sort: Event,
}

impl Init {
    /// The initial value of the event `cod`.
    pub fn with_cod(cod: [Event; 1]) -> Self {
        let [sort] = cod;
        Init { sort }
    }
}

#[cfg_attr(feature = "pyo3", cfg_eval::cfg_eval, pymethods)]
impl Init {
    /// Python builds it from its codomain `cod`, an event.
    #[cfg(feature = "pyo3")]
    #[new]
    #[pyo3(signature = (cod))]
    fn py_new(cod: Event) -> Self {
        Self::with_cod([cod])
    }

    #[cfg(feature = "pyo3")]
    #[classattr]
    fn __match_args__() -> (&'static str,) {
        ("cod",)
    }

    /// The sorts it reads, as a tuple: none.
    #[cfg_attr(feature = "pyo3", getter)]
    fn dom(&self) -> Mono<Bools> {
        Mono::unit()
    }

    /// The sorts it writes, as a tuple: its event.
    #[cfg_attr(feature = "pyo3", getter)]
    fn cod(&self) -> Mono<Bools> {
        mono![self.sort.into()]
    }
}

impl_boundary!(Init, Bools);

/// The operations of the theory of events, with their boundary in [`Bools`].
#[derive(Clone, Copy, PartialEq, Debug, Eq, From, Display)]
pub enum Op {
    Xor(Xor),
    Init(Init),
}

impl_boundary!(Op, Bools; Xor, Init);

/// Extracts an operation of the theory of events from a Python object,
/// trying each operation in turn, through its own class.
#[cfg(feature = "pyo3")]
impl<'a, 'py> FromPyObject<'a, 'py> for Op {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(op) = ob.extract::<Xor>() {
            return Ok(Op::Xor(op));
        }
        if let Ok(op) = ob.extract::<Init>() {
            return Ok(Op::Init(op));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected an operation of the theory of events, got {}",
            ob.get_type()
        )))
    }
}

/// Converts an operation of the theory of events into its Python class.
#[cfg(feature = "pyo3")]
impl<'py> IntoPyObject<'py> for Op {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Op::Xor(op) => op.into_pyobject(py).map(Bound::into_any),
            Op::Init(op) => op.into_pyobject(py).map(Bound::into_any),
        }
    }
}
