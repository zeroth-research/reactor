"""``reactor.sugar``: author a reactive Module by subclassing (à la ``torch.nn.Module``).

Subclass ``sugar.Module``, pass the ``ctrl`` (and optional ``extl``)
variables — ``IVar``, ``RVar``, ``BVar``, ``SVar``, ``UVar``, ``NVar`` or ``EVar``, each an
Expr of its class and a ``reactor.Var`` — and override any of ``init`` / ``update`` /
``delay``.
**Instantiating the subclass *is* a base Module** — the methods run symbolically and the
module is built in the constructor:

    from reactor.sugar import Module, IVar

    class Counter(Module):
        def init(self):         return 0
        def update(self, x):    return x + 1

    x = IVar()                  # a [1, 1] integer variable
    m = Counter(ctrl=(x,))      # a closed sequential base Module

The methods receive the variables **unpacked, as positional parameters**: ``init`` takes
the ``extl`` variables, ``update`` and ``delay`` take ``ctrl`` followed by ``extl`` (all
of them — arities are checked). A parameter reads as the variable's latched value;
``X(v)`` is its next and ``d(v)`` its derivative expression. Each method returns a tuple
aligned with ``ctrl`` (a single value for a single variable): entry *i* drives
``ctrl[i]``'s next wire (``init`` / ``update``) or its derivative wire (``delay``); a
discrete variable's derivative is ``0``, the only value of its sort Real0.

Every variable is read, and a variable of ``extl`` is **awaited** when a method uses its
``X(v)`` or ``d(v)``: the atom reads it in the same round. ``init`` reads no latched value,
only the awaited ones: it uses ``X(v)``, and a latched value there is an error.

The **combination of overridden methods selects the module kind**, mirroring the base
constructors: ``init``+``update`` is sequential, ``init``+``delay`` differential, all
three hybrid, ``update`` alone jump, ``update``+``delay`` uninitialized, ``delay`` alone
flow, ``init`` alone constant, and none hold. For example, an open hybrid clock:

    class Clock(Module):
        def init(self, t):        return 0.0
        def update(self, x, t):   return ite(X(t) == 1.0, 0.0, x)   # discrete reset, awaiting t
        def delay(self, x, t):    return 1.0 * d(t)                 # continuous drift

    x, t = RVar(), RVar()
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

# Public authoring surface: `from reactor.sugar import Module, IVar, X, d, ite, ...`
from .expr import ite, num, word, relu, argmax, bernoulli, exponential, normal, poisson, categorical, Havoc, collecting, Expr  # re-exported for authoring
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
        return super().__new__(cls, _rr.int.Int(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = IExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


class RVar(RExpr, _rr.Var):
    """A variable of the real matrices of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, _rr.real.Real(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = RExpr(dtype=sort)
        self._der = RExpr(dtype=_rr.T(sort))


class BVar(BExpr, _rr.Var):
    """A variable of the boolean matrices of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, _rr.bool.Bool(list(shape)))

    def __init__(self, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = BExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


class SVar(SExpr, _rr.Var):
    """A variable of the matrices of signed words of `width` bits, of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, _rr.word.Word(width, list(shape)))

    def __init__(self, width, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = SExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


class UVar(UExpr, _rr.Var):
    """A variable of the matrices of unsigned words of `width` bits, of the shape `shape`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, _rr.word.Word(width, list(shape)))

    def __init__(self, width, shape=(1, 1)):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = UExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


class NVar(NExpr, _rr.Var):
    """A variable of the members of the enumeration `enum`."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls, enum):
        return super().__new__(cls, enum)

    def __init__(self, enum):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = NExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


class EVar(EExpr, _rr.Var):
    """A new event: a variable of its own sort, which no other variable shares, so that the
    values of the event meet only its own."""

    __hash__ = _rr.Var.__hash__

    def __new__(cls):
        return super().__new__(cls, _rr.event.Event())

    def __init__(self):
        sort = _rr.Var.dtype.__get__(self)  # as a reactor.Var: as an Expr, I have none until initialised
        super().__init__(dtype=sort)
        self._nxt = EExpr(dtype=sort)
        self._der = ZExpr(dtype=_rr.T(sort))


# The variables by the names of their sorts, which they shadow here, for the models: the
# sorts are those of `reactor.int`, `reactor.real` and so on
Int = IVar
Real = RVar
Bool = BVar
Signed = SVar
Unsigned = UVar
Event = EVar


def var(sort) -> Expr:
    """A new variable of the sort `sort`, of its class: a real is of degree 0, as a latched
    value is. A word is not, its sort not telling whether it is signed: `SVar` or `UVar`
    is, nor an event, which `EVar` makes of its own sort."""
    match sort:
        case _rr.int.Int():
            return IVar(sort.shape)
        case _rr.real.Real() if sort.degree == 0:
            return RVar(sort.shape)
        case _rr.bool.Bool():
            return BVar(sort.shape)
        case _rr.word.Word():
            raise TypeError("a word is signed or unsigned, which its sort does not tell: make it by SVar or UVar")
        case _rr.enum.Enum():
            return NVar(sort)
        case _rr.event.Event():
            raise TypeError("an event is its own variable, made by EVar(): no other shares its sort")
    raise TypeError(f"no variable is of the sort {sort!r}")


def X(v) -> Expr:
    """The next value of the variable `v`, an input of its class of Expr."""
    return v._nxt


def d(v) -> Expr:
    """The derivative of the variable `v`, an input of the sort T of its sort: real for a
    real variable, and of Real0, a ZExpr, for any other."""
    return v._der


__all__ = [
    "Module", "var", "Int", "Real", "Bool", "Signed", "Unsigned", "Event", "X", "d",
    "ite", "num", "word", "relu", "argmax", "bernoulli", "exponential", "normal", "poisson", "categorical", "Havoc", "Expr",
]


def _as_tuple(r) -> tuple:
    if r is None:
        return ()
    if isinstance(r, tuple):
        return r
    if isinstance(r, list):
        return tuple(r)
    return (r,)


def _run(cls, name, outs, args) -> list | None:
    """The terms of the method `name` of `cls`, run on the variables `args`, with a `Skip`
    writing each value it returns to the input of `outs` it is aligned with, the next value
    or the derivative of a controlled variable; `None` if `cls` has no such method."""
    fn = getattr(cls, name, None)
    if fn is None:
        return None
    # we assume all arguments are taken, otherwise it's too ambiguous
    nparams = len(inspect.signature(fn).parameters)
    if nparams != len(args) + 1:
        raise ValueError(f"{name} expects {len(args)} params, got {nparams - 1}")

    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(outs):
            raise ValueError(f"{name} expects {len(outs)} return values, got {len(vals)}")
        for o, val in zip(outs, vals):
            if val is Havoc:
                # an arbitrary value, which leaves the variable uninitialised
                # TODO: Havoc is temporary, until we get rid of it
                val = type(o)(op=_rr.Havoc(o.dtype))
            elif not isinstance(val, Expr):
                # a literal, a constant of the class and the sort of `o`
                val = o._literal(val, o.dtype)
            if val._op is not None and val._wire is None:
                # an operation not emitted yet: its Term writes `o` itself
                val._emit(o._emit())
            else:
                # an input, or read already: copied to `o`
                terms.append(_rr.Term(_rr.Skip(o.dtype), [o._emit()], [val._emit()]))
    return terms


class Module(_rr.Module):
    def __new__(cls, ctrl=(), extl=(), hide=frozenset()):
        ctrl, extl = tuple(ctrl), tuple(extl)

        init = _run(cls, "init", [X(v) for v in ctrl], extl)
        update = _run(cls, "update", [X(v) for v in ctrl], ctrl + extl)
        delay = _run(cls, "delay", [d(v) for v in ctrl], ctrl + extl)

        # every variable of `ctrl` is read, as the atoms with no update need for the update
        # they synthesise; one of `extl` is read when a method reads its latched value, and
        # awaited when a method reads its next value or its derivative
        used = {w.id for terms in (init, update, delay) if terms for t in terms for w in t.read}

        read = ctrl + tuple(v for v in extl if v._emit().id in used)
        wait = tuple(v for v in extl if X(v)._emit().id in used or d(v)._emit().id in used)

        # the blocks, over the ports of the interfaces: `init` reads the next values of
        # `wait`, `update` the latched values of `read` and the next values of `wait`,
        # and `delay` the latched values of `read` and the derivatives of `wait`
        if init is not None:
            init = _rr.Block([X(v)._emit() for v in wait], [X(v)._emit() for v in ctrl], init)
        if update is not None:
            update = _rr.Block([v._emit() for v in read] + [X(v)._emit() for v in wait], [X(v)._emit() for v in ctrl], update)
        if delay is not None:
            delay = _rr.Block([v._emit() for v in read] + [d(v)._emit() for v in wait], [d(v)._emit() for v in ctrl], delay)

        # as the atom constructors take them: a constant atom reads nothing, and a hold
        # atom neither reads nor awaits
        if update is None and delay is None:
            read = None
            if init is None:
                wait = None
        return super().__new__(
            cls, ctrl=ctrl, read=read, wait=wait, init=init, update=update, delay=delay, hide=hide
        )
