"""The Module of ``reactor.sugar``, built from the methods of its subclass."""

import inspect
from collections.abc import Sequence

import reactor as _rr

from .expr import Even, collecting, Expr
from .var import X, d, _expr


def _as_tuple(r) -> tuple:
    if r is None:
        return ()
    if isinstance(r, tuple):
        return r
    if isinstance(r, list):
        return tuple(r)
    return (r,)


def _run(cls: type, name: str, outs: Sequence[Expr], args: Sequence[Expr]) -> list[_rr.Term] | None:
    """The terms of the method `name` of `cls`, run on the variables `args`, with a `Skip`
    writing each value it returns to the input of `outs` it is aligned with, the next value
    or the derivative of a controlled variable; `None` if `cls` has no such method."""
    fn = getattr(cls, name, None)
    if fn is None:
        return None
    # the method takes the variables as Python would bind them, `*args` included
    try:
        inspect.signature(fn).bind(None, *args)
    except TypeError as e:
        raise ValueError(f"{name} expects {len(args)} variables: {e}") from None

    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(outs):
            raise ValueError(f"{name} expects {len(outs)} return values, got {len(vals)}")
        for o, val in zip(outs, vals):
            if val is Even and name != "init":
                # the initial value of an event, which only `init` writes
                raise TypeError(f"{name}: Even is the initial value of an event, which only init writes")
            if not isinstance(val, Expr):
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
        # the variables as the methods read them, an expression each, made once so that the
        # three methods share its wires
        ctrl, extl = tuple(_expr(v) for v in ctrl), tuple(_expr(v) for v in extl)

        init = _run(cls, "init", [X(v) for v in ctrl], extl)
        nxt = _run(cls, "next", [X(v) for v in ctrl], ctrl + extl)
        flow = _run(cls, "flow", [d(v) for v in ctrl], ctrl + extl)

        # every variable of `ctrl` is read, as the atoms with no update need for the update
        # they synthesise; one of `extl` is read when a method reads its latched value, and
        # awaited when a method reads its next value or its derivative
        used = {w.id for terms in (init, nxt, flow) if terms for t in terms for w in t.read}

        read = ctrl + tuple(v for v in extl if v._emit().id in used)
        wait = tuple(v for v in extl if X(v)._emit().id in used or d(v)._emit().id in used)

        # the blocks, over the ports of the interfaces: `init` reads the next values of
        # `wait`, `next` the latched values of `read` and the next values of `wait`,
        # and `flow` the latched values of `read` and the derivatives of `wait`
        # with no init, the init is the default: each controlled variable starts at the initial
        # value of its sort, and the constructor fails for a sort that has none
        if init is not None:
            init = _rr.Block([X(v)._emit() for v in wait], [X(v)._emit() for v in ctrl], init)
        if nxt is not None:
            nxt = _rr.Block([v._emit() for v in read] + [X(v)._emit() for v in wait], [X(v)._emit() for v in ctrl], nxt)
        if flow is not None:
            flow = _rr.Block([v._emit() for v in read] + [d(v)._emit() for v in wait], [d(v)._emit() for v in ctrl], flow)

        # the variables, as the atom constructors take them
        ctrl, read, wait = [v._var for v in ctrl], [v._var for v in read], [v._var for v in wait]
        return super().__new__(
            cls, ctrl=ctrl, read=read, wait=wait, init=init, next=nxt, flow=flow, hide=hide
        )

    @classmethod
    def from_methods(cls, methods, **config):
        """A module of a subclass of `cls` whose `init`, `next` and `flow` are the
        functions in `methods`, for a module whose shape is known at run time only: a
        transition with its arcs, an automaton with its states."""
        return Module.__new__(type(cls.__name__, (cls,), methods), **config)
