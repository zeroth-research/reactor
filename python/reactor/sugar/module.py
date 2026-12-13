"""The Module of ``reactor.sugar``, built from the methods of its subclass."""

import inspect

import reactor as _rr

from .expr import collecting, Expr, EExpr
from .var import X, d


def _as_tuple(r) -> tuple:
    if r is None:
        return ()
    if isinstance(r, tuple):
        return r
    if isinstance(r, list):
        return tuple(r)
    return (r,)


def _run(cls, name, outs, args) -> tuple[list, list] | None:
    """The terms of the method `name` of `cls`, run on the variables `args`, and the wires
    of the values it returns, one for each of `outs`, the next values or the derivatives
    of the controlled variables, which give their sorts; `None` if `cls` has no such
    method. A value that is an input, or returned already, is copied by a `Skip`, so that
    each output is a wire of its own, written in the block."""
    fn = getattr(cls, name, None)
    if fn is None:
        return None
    # we assume all arguments are taken, otherwise it's too ambiguous
    nparams = len(inspect.signature(fn).parameters)
    if nparams != len(args) + 1:
        raise ValueError(f"{name} expects {len(args)} params, got {nparams - 1}")

    write = []
    with collecting() as terms:
        vals = _as_tuple(fn(None, *args))
        if len(vals) != len(outs):
            raise ValueError(f"{name} expects {len(outs)} return values, got {len(vals)}")
        for o, val in zip(outs, vals):
            if val is ...:
                # the initial value of an event, which only `init` writes
                if name != "init" or not isinstance(o.dtype, _rr.event.Event):
                    raise TypeError(f"{name}: ... is the initial value of an event, not of {o.dtype}")
                val = EExpr(op=_rr.event.Init(o.dtype))
            elif not isinstance(val, Expr):
                # a literal, a constant of the class and the sort of `o`
                val = o._literal(val, o.dtype)
            w = val._emit()
            if val._op is None or w in write:
                # an input, or a value returned already: copied to a wire of its own
                copy = _rr.Term(_rr.Skip(o.dtype), [w])
                terms.append(copy)
                w = copy.write[0]
            write.append(w)
    assert [w.dtype for w in write] == [o.dtype for o in outs]
    return terms, write


class Module(_rr.Module):
    def __new__(cls, ctrl=(), extl=(), hide=frozenset()):
        ctrl, extl = tuple(ctrl), tuple(extl)

        init_terms, init_write = _run(cls, "init", [X(v) for v in ctrl], extl) or (None, None)
        next_terms, next_write = _run(cls, "next", [X(v) for v in ctrl], ctrl + extl) or (None, None)
        flow_terms, flow_write = _run(cls, "flow", [d(v) for v in ctrl], ctrl + extl) or (None, None)

        # every variable of `ctrl` is read, as the atoms with no update need for the update
        # they synthesise; one of `extl` is read when a method reads its latched value, and
        # awaited when a method reads its next value or its derivative
        used = set()
        for terms in (init_terms or [], next_terms or [], flow_terms or []):
            used.update(w.id for term in terms for w in term.read)

        read = ctrl + tuple(v for v in extl if v._emit().id in used)
        wait = tuple(v for v in extl if X(v)._emit().id in used or d(v)._emit().id in used)

        # the ports of the blocks: `init` reads the next values of `wait`, `next` the latched
        # values of `read` and the next values of `wait`, and `flow` the latched values of
        # `read` and the derivatives of `wait`; each writes the wires of the values its
        # method returns
        init_read = [X(v)._emit() for v in wait]
        next_read = [v._emit() for v in read] + [X(v)._emit() for v in wait]
        flow_read = [v._emit() for v in read] + [d(v)._emit() for v in wait]

        if init_terms is None:
            raise TypeError(f"{cls.__name__} has no init")
        init_block = _rr.Block(init_read, init_write, init_terms)
        next_block = _rr.Block(next_read, next_write, next_terms) if next_terms is not None else None
        flow_block = _rr.Block(flow_read, flow_write, flow_terms) if flow_terms is not None else None
        # as the atom constructors take them: a constant atom reads nothing
        if next_terms is None and flow_terms is None:
            read = None
        return super().__new__(
            cls, ctrl=ctrl, read=read, wait=wait, init=init_block, next=next_block, flow=flow_block, hide=hide
        )
