"""The variables of ``reactor.sugar``: one class for each class of Expr, with `var` to build
one of a sort, and `X` and `d` for its next value and its derivative."""

import reactor as _rr

from .expr import IExpr, RExpr, BExpr, SExpr, UExpr, NExpr, EExpr, ZExpr, Expr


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

    @property
    def rx(self) -> BExpr:
        """Whether the event happens in this step: whether its next value differs from its
        latched one, ``X(e) != e``."""
        return self._nxt != self

    def tx(self, c=True) -> EExpr:
        """The event sent when the boolean ``c`` holds, ``e ^ c``: always, by default.
        Returned for the event, it happens in this step when ``c`` holds."""
        if isinstance(c, EExpr):
            raise TypeError("tx() sends an event when a boolean holds, got an event")
        return self ^ c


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
