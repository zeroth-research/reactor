"""``reactor.sugar``: author a reactive Module by subclassing (à la ``torch.nn.Module``).

Subclass ``sugar.Module``, pass the ``ctrl`` (and optional ``extl``)
variables — ``reactor.Var`` objects — and override any of ``init`` / ``update`` / ``delay``.
**Instantiating the subclass *is* a base Module** — the methods run symbolically and the
module is built in the constructor:

    from reactor import Var
    from reactor.int import Int
    from reactor.sugar import Module

    class Counter(Module):
        def init(self):         return 0
        def update(self, x):    return x + 1

    x = Var(Int([1, 1]))
    m = Counter(ctrl=(x,))      # a closed sequential base Module

The methods receive the variables **unpacked, as positional parameters**: ``init`` takes
the ``extl`` variables, ``update`` and ``delay`` take ``ctrl`` followed by ``extl`` (all
of them — arities are checked). A parameter reads as the variable's latched value;
``X(v)`` is its next and ``d(v)`` its derivative expression. Each method returns a tuple
aligned with ``ctrl`` (a single value for a single variable): entry *i* drives
``ctrl[i]``'s next wire (``init`` / ``update``) or its derivative wire (``delay``).

The **combination of overridden methods selects the module kind**, mirroring the base
constructors: ``init``+``update`` is sequential, ``init``+``delay`` differential, all
three hybrid, ``update`` alone jump, ``update``+``delay`` uninitialized, ``delay`` alone
flow, ``init`` alone constant, and none hold. For example, an open hybrid clock:

    class Clock(Module):
        def init(self, t):        return 0
        def update(self, x, t):   return ite(X(t) == 1, 0, x)   # discrete reset
        def delay(self, x, t):    return 1 * d(t)               # continuous drift

    x, t = Var(Real([1, 1])), Var(Real([1, 1]))
    m = Clock(ctrl=(x,), extl=(t,))

``ctrl`` and ``extl`` must be **ordered tuples**: their order is meaningful — it
determines how the variables bind to the positional parameters of ``init`` / ``update``
/ ``delay`` and how the returned values align with ``ctrl``. ``hide`` is only tested
for membership, so it can be any collection — preferably a ``set``. ``extl`` variables
are external inputs: declared but not driven here, so a module with ``extl`` is open;
``prvt`` hides the given variables in the built module (partially observable).

Config comes from **constructor kwargs** (``ctrl=``, ``extl=``, ``hide=``).
Two base-class constraints force this (both flagged for design review):
  * it cannot flow through ``super().__init__`` — the base Module is a frozen pyo3 class
    whose constructor runs at ``__new__`` (before any ``__init__``), so this builds there;
    and
  * config *class attributes* named ``ctrl``/``extl`` would shadow the base Module's own
    ``ctrl``/``extl`` getters, so those names can't be reused declaratively.
"""

import inspect

import reactor as _rr

from .expr import expr, cast, ite, relu, argmax, recv, bernoulli, exponential, normal, poisson, categorical, Havoc, collecting, Expr  # re-exported for authoring

# Public authoring surface: `from reactor.sugar import Module, expr, X, d, ite, cast, ...`
# The rate of change of a discrete variable, returned by ``delay`` for it: the operation
# ``reactor.zero.Zero()``, reading nothing.
from .zero import Zero
from .real import Real
from .int import Int
from .bool import Bool
from .word import Word
from .enum import Enum
from .event import Event
from .expr import IExpr, RExpr, BExpr, SExpr, UExpr, NExpr, EExpr, ZExpr


# ---------------------------------------------------------------------------
# Variables, one class for each class of Expr: each is an Expr of that class, which reads
# as its latched value, and a reactor.Var, of the sort it builds, whose identity and hash
# it takes. No term writes a variable: it is the input of its latched value, and it holds
# the inputs of its next value, of its class of Expr, and of its derivative, real for a
# real variable and a ZExpr otherwise. It is created by the reactor.Var, of its sort, and
# set up by its class of Expr.
# ---------------------------------------------------------------------------


class IVar(IExpr, _rr.Var):
    """A variable of the integer matrices of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, Int(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = IExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))


class RVar(RExpr, _rr.Var):
    """A variable of the real matrices of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, Real(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = RExpr(_rr.Wire(sort))
        self._der = RExpr(_rr.Wire(_rr.T(sort)))


class BVar(BExpr, _rr.Var):
    """A variable of the boolean matrices of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, Bool(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = BExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))


class SVar(SExpr, _rr.Var):
    """A variable of the matrices of signed words of `width` bits, of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, Word(width, list(shape)))

    def __init__(self, width, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = SExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))


class UVar(UExpr, _rr.Var):
    """A variable of the matrices of unsigned words of `width` bits, of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, Word(width, list(shape)))

    def __init__(self, width, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = UExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))


class NVar(NExpr, _rr.Var):
    """A variable of the members of the enumeration `enum`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, enum):
        return super().__new__(cls, enum)

    def __init__(self, enum):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = NExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))


class EVar(EExpr, _rr.Var):
    """A variable of a new event, its own sort."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls):
        return super().__new__(cls, Event())

    def __init__(self):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I read it from my wire
        super().__init__(_rr.Wire(sort))
        self._nxt = EExpr(_rr.Wire(sort))
        self._der = ZExpr(_rr.Wire(_rr.T(sort)))

def X(var) -> Expr:
    """The next value of the variable `var`, an input of its class of Expr."""
    return var._nxt


def d(var) -> Expr:
    """The derivative of the variable `var`, an input of the sort T of its sort: real for a
    real variable, and of Real0, a ZExpr, for any other."""
    return var._der

__all__ = ["Module", "expr", "cast", "ite", "relu", "argmax", "recv", "bernoulli", "exponential", "normal", "poisson", "categorical", "Havoc", "Expr", "X", "d", "Var", "Zero"]


def _as_tuple(r) -> tuple:
    if r is None:
        return ()
    if isinstance(r, tuple):
        return r
    if isinstance(r, list):
        return tuple(r)
    return (r,)


def _build_init_block(cls, ctrl, extl) -> list:
    fn = getattr(cls, "init", None)
    if fn is None:
        return None
    nparams = len(inspect.signature(fn).parameters)

    # we assume all arguments are taken , otherwise it's too ambiguous
    args = tuple(expr(v) for v in extl)
    if nparams != len(args) + 1:
        raise ValueError(f"init expects len(extl) == {len(args)} params, got {nparams - 1}")

    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(ctrl):
            raise ValueError(f"init expects {len(ctrl)} return values, got {len(vals)}")
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=var.dtype)
            terms.append(_rr.Term(_rr.Skip(var.dtype), [_rr.X(var)], [e.wire]))
        return terms


def _build_update_block(cls, ctrl, extl) -> list:
    fn = getattr(cls, "update", None)
    if fn is None:
        return None
    nparams = len(inspect.signature(fn).parameters)

    # we assume all arguments are taken, otherwise it's too ambiguous
    args = tuple(expr(v) for v in ctrl + extl)
    if nparams != len(args) + 1:
        raise ValueError(f"update expects len(ctrl + extl) == {len(args)} params, got {nparams - 1}")

    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(ctrl):
            raise ValueError(f"update expects {len(ctrl)} return values, got {len(vals)}")
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=var.dtype)
            terms.append(_rr.Term(_rr.Skip(var.dtype), [_rr.X(var)], [e.wire]))
        return terms


def _build_delay_block(cls, ctrl, extl) -> list:
    fn = getattr(cls, "delay", None)
    if fn is None:
        return None
    nparams = len(inspect.signature(fn).parameters)

    # we assume all arguments are taken, otherwise it's too ambiguous
    args = tuple(expr(v) for v in ctrl + extl)
    if nparams != len(args) + 1:
        raise ValueError(f"delay expects len(ctrl + extl) == {len(args)} params, got {nparams - 1}")

    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(ctrl):
            raise ValueError(f"delay expects {len(ctrl)} return values, got {len(vals)}")
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=_rr.T(var.dtype))
            terms.append(_rr.Term(_rr.Skip(_rr.T(var.dtype)), [_rr.d(var)], [e.wire]))
        return terms





class Module(_rr.Module):
    def __new__(cls, ctrl=(), extl=(), hide=frozenset()):
        ctrl = tuple(v for v in ctrl)
        extl = tuple(v for v in extl)

        init = _build_init_block(cls, ctrl, extl)
        update = _build_update_block(cls, ctrl, extl)
        delay = _build_delay_block(cls, ctrl, extl)

        self = super().__new__(
            cls, init=init, update=update, delay=delay, vars=ctrl + extl, hide=hide
        )
        return self
