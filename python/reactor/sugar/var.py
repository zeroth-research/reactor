"""The variables of ``reactor.sugar``: each a ``reactor.Var``, of a class named by its sort, and, internally, the expressions a sugar Module reads them as, with `X`
and `d` for their next values and their derivatives."""

import reactor as _rr

from .expr import IExpr, RExpr, BExpr, SExpr, UExpr, NExpr, EExpr, ZExpr, Expr


# ---------------------------------------------------------------------------
# Variables: each a reactor.Var, compared, hashed and ordered by its identity, as in Rust.
# Each class builds them, of the sort it is named by; Signed and Unsigned also tell the
# signedness of a word, which its sort does not.
# ---------------------------------------------------------------------------


class Int(_rr.Var):
    """A variable of the integer matrices of the shape `shape`."""

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, _rr.int.Int(list(shape)))


class Real(_rr.Var):
    """A variable of the real matrices of the shape `shape`."""

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, _rr.real.Real(list(shape)))


class Bool(_rr.Var):
    """A variable of the boolean matrices of the shape `shape`."""

    def __new__(cls, shape=(1, 1)):
        return super().__new__(cls, _rr.bool.Bool(list(shape)))


class Signed(_rr.Var):
    """A variable of the matrices of signed words of `width` bits, of the shape `shape`."""

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, _rr.word.Word(width, list(shape)))


class Unsigned(_rr.Var):
    """A variable of the matrices of unsigned words of `width` bits, of the shape `shape`."""

    def __new__(cls, width, shape=(1, 1)):
        return super().__new__(cls, _rr.word.Word(width, list(shape)))


class Variant(_rr.Var):
    """A variable of the members of the enumeration `enum`, holding one at a time."""

    def __new__(cls, enum):
        return super().__new__(cls, enum)


class Event(_rr.Var):
    """A new event: a variable of its own sort, which no other variable shares, so that the
    values of the event meet only its own."""

    def __new__(cls):
        return super().__new__(cls, _rr.event.Event())


# ---------------------------------------------------------------------------
# The expressions of a variable, one class for each class of Expr: each is an input of that
# class, which reads as the latched value of the variable `_var`, and it holds the inputs of
# its next value, of its class of Expr, and of its derivative, real for a real variable and
# a ZExpr otherwise. A sugar Module makes one for each of its variables, so that its methods
# share their wires; they are no variables, and their == builds a predicate.
# ---------------------------------------------------------------------------


class IVar(IExpr):
    """The expression of the integer variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = IExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))


class RVar(RExpr):
    """The expression of the real variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = RExpr(dtype=var.dtype)
        self._der = RExpr(dtype=_rr.T(var.dtype))


class BVar(BExpr):
    """The expression of the boolean variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = BExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))


class SVar(SExpr):
    """The expression of the signed word variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = SExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))


class UVar(UExpr):
    """The expression of the unsigned word variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = UExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))


class NVar(NExpr):
    """The expression of the enumeration variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = NExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))


class EVar(EExpr):
    """The expression of the event variable `var`."""

    def __init__(self, var):
        super().__init__(dtype=var.dtype)
        self._var = var
        self._nxt = EExpr(dtype=var.dtype)
        self._der = ZExpr(dtype=_rr.T(var.dtype))

    @property
    def rx(self) -> BExpr:
        """Whether the event happens in this step: whether its next value differs from its
        latched one, ``X(e) != e``."""
        return self._nxt != self

    def tx(self, c=True) -> EExpr:
        """The event sent when the boolean ``c`` holds; with no ``c``, sent unconditionally.

        It is the next value of the event: return it for the event, among the values of
        the controlled variables, and the event happens in this step when ``c`` holds::

            class Ping(Module):
                def init(self, go):
                    return Even

                def update(self, ping, go):
                    return ping.tx(go)      # returned for `ping`: it happens when `go` holds

            ping, go = Event(), Bool()
            m = Ping(ctrl=(ping,), extl=(go,))

        A module that reads ``ping`` then sees ``ping.rx`` hold in each step it happens.

        Calling ``tx`` without returning its value sends nothing: the expression is
        dropped, the event keeps its value, and it does not happen."""
        if isinstance(c, EExpr):
            raise TypeError("tx() sends an event when a boolean holds, got an event")
        return self ^ c


def _expr(v: _rr.Var) -> Expr:
    """The expression a sugar Module reads the variable `v` as, by its sort, so that any
    variable will do, made by sugar or not, except for a word, whose sort does not tell its
    signedness: that must be made by Signed or Unsigned."""
    match v.dtype:
        case _rr.int.Int():
            return IVar(v)
        case _rr.real.Real():
            return RVar(v)
        case _rr.bool.Bool():
            return BVar(v)
        case _rr.enum.Enum():
            return NVar(v)
        case _rr.event.Event():
            return EVar(v)
        case _rr.word.Word():
            match v:
                case Signed():
                    return SVar(v)
                case Unsigned():
                    return UVar(v)
                case _:
                    raise TypeError(f"the word variable {v} has no signedness: make it with Signed or Unsigned")
        case dtype:
            raise TypeError(f"no expression for a variable of the sort {dtype}")


def X(v) -> Expr:
    """The next value of the variable `v`, an input of its class of Expr."""
    return v._nxt


def d(v) -> Expr:
    """The derivative of the variable `v`, an input of the sort T of its sort: real for a
    real variable, and of Real0, a ZExpr, for any other."""
    return v._der
