"""The Module of ``reactor.sugar``, built from the methods of its subclass."""

import inspect

import reactor as _rr

from ..reactor import Module as _Module, Term as _Term, Var, Skip, T
from .expr import expr, collecting, Expr, X as expr_X, d as expr_d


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
            terms.append(_Term(Skip(var.dtype), [_rr.X(var)], [e.wire]))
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
            terms.append(_Term(Skip(var.dtype), [_rr.X(var)], [e.wire]))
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
