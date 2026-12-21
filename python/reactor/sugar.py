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
of them — arities are checked). A method written with ``*args`` takes however many there
are, for a module whose variables are a list; it then owns the binding, and only the
number of returned values is checked. A parameter reads as the variable's latched value;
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
from .reactor import Module as _Module, Term as _Term, Var, Skip, T

from .expr import expr, cast, ite, relu, argmax, recv, bernoulli, exponential, normal, poisson, categorical, Havoc, collecting, Expr, X as expr_X, d as expr_d  # re-exported for authoring

# Public authoring surface: `from reactor.sugar import Module, expr, X, d, ite, cast, ...`
# The rate of change of a discrete variable, returned by ``delay`` for it: the operation
# ``reactor.zero.Zero()``, reading nothing.
from .zero import Zero

__all__ = ["Module", "expr", "cast", "ite", "relu", "argmax", "recv", "bernoulli", "exponential", "normal", "poisson", "categorical", "Havoc", "Expr", "X", "d", "Var", "Zero"]


def _as_tuple(r) -> tuple:
    if r is None:
        return ()
    if isinstance(r, tuple):
        return r
    if isinstance(r, list):
        return tuple(r)
    return (r,)


def _call(cls, name, ctrl, variables):
    """Run the method `name` of `cls` on one `Expr` per variable, bound positionally, and
    return its values, aligned with `ctrl`; `None` when the method is not defined."""
    fn = getattr(cls, name, None)
    if fn is None:
        return None
    params = list(inspect.signature(fn).parameters.values())
    variadic = any(p.kind is p.VAR_POSITIONAL for p in params)
    args = tuple(expr(v) for v in variables)
    fixed = len(params) - 1 - variadic
    if fixed > len(args) or (not variadic and fixed != len(args)):
        raise ValueError(f"{name} expects {len(args)} params, got {fixed}")
    vals = _as_tuple(fn(None, *args))
    if len(vals) != len(ctrl):
        raise ValueError(f"{name} expects {len(ctrl)} return values, got {len(vals)}")
    return vals


def _build_init_block(cls, ctrl, extl) -> list:
    with collecting() as terms:
        vals = _call(cls, "init", ctrl, extl)
        if vals is None:
            return None
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=var.dtype)
            terms.append(_Term(Skip(var.dtype), [_rr.X(var)], [e.wire]))
        return terms


def _build_update_block(cls, ctrl, extl) -> list:
    with collecting() as terms:
        vals = _call(cls, "update", ctrl, ctrl + extl)
        if vals is None:
            return None
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=var.dtype)
            terms.append(_Term(Skip(var.dtype), [_rr.X(var)], [e.wire]))
        return terms


def _build_delay_block(cls, ctrl, extl) -> list:
    with collecting() as terms:
        vals = _call(cls, "delay", ctrl, ctrl + extl)
        if vals is None:
            return None
        for var, val in zip(ctrl, vals):
            e = val if isinstance(val, Expr) else expr(val, sort=T(var.dtype))
            terms.append(_Term(Skip(T(var.dtype)), [_rr.d(var)], [e.wire]))
        return terms


def X(var):
    if isinstance(var, Expr):
        return expr_X(var)
    elif isinstance(var, Var):
        return _rr.X(var)
    else:
        raise ValueError(f"sugar.X expects Expr or Var, got {var}")


def d(var):
    if isinstance(var, Expr):
        return expr_d(var)
    elif isinstance(var, Var):
        return _rr.d(var)
    else:
        raise ValueError(f"sugar.d expects Expr or Var, got {var}")


class Module(_Module):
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

    @classmethod
    def from_methods(cls, methods, **config):
        """A module of a subclass of `cls` whose `init`, `update` and `delay` are the
        functions in `methods`, for a module whose shape is known at run time only: a
        transition with its arcs, an automaton with its states."""
        return Module.__new__(type(cls.__name__, (cls,), methods), **config)
