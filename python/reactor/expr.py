"""Expression: symbolic expressions for the DSL.

An ``Expr`` is a thin wrapper over a wire that lets you build ``Term``s by writing expressions
like ``x + 1`` or ``ite(x < y, x + 1, y)``: composing one immediately builds the underlying
``Term`` and **records it in the active collector** (see ``collecting``). Exprs
are split by *operation family* (the sort picks the class):

    IExpr  — Integer      Int            +  -  *  /  @   and comparisons (-> BExpr)
    RExpr  — Real         Real           +  -  *  /  @   and comparisons (-> BExpr)
    BExpr  — Boolean       Bool           &  |  ~  ^   and all(axis) / any(axis)
    SExpr  — Signed word   Word           arithmetic + bitwise + width, signed  // % and comparisons
    UExpr  — Unsigned word Word           arithmetic + bitwise + width, unsigned // % and comparisons
    NExpr  — Enumeration   Enum           == != (-> BExpr), with members e.idle or their names "idle"; each its own sort
    EExpr  — Event         Event          ^ a boolean (shift: send), ^ itself (-> BExpr), ~, recv(e); each its own sort

The operations are those of the namespace of the operands' sort, ``reactor.real``,
``.int``, ``.bool``, ``.word``, ``.enum`` or ``.event``, built from the operands' sorts,
their domain: ``x + y`` on ``Real([2, 3])`` builds ``real.Add([Real([2, 3]), Real([2, 3])])``, and writes the sort of
its codomain.

The probability distributions of ``reactor.random`` take their parameters as
expressions, and return an expression whose value is a random sample:

    bernoulli(p)            BExpr, true with probability p
    exponential(rate)       RExpr, exponentially distributed with the given rate
    normal(mean, std)       RExpr, normally distributed
    poisson(rate)           IExpr, Poisson distributed with the given rate
    categorical(e, probs)   NExpr, a member of the enumeration e, chosen by probs
                            (one real scalar per member), or uniformly without them

An ``Expr`` itself is a pure handle — it stores its wire, the ``next`` wire (for a
variable), and, for a constant, its tensor ``value``. It does **not** hold the term: terms
are gathered as they are built. To collect the terms of a block, build the exprs inside a
``with collecting() as terms:`` context; ``terms`` ends up holding every term in dependency
order (and a shared sub-expression appears once, because a term is emitted exactly when it
is created).

Construction and coercion go through ``expr()``:

    expr(var)                                  # a variable, or a bare wire
    expr(True)                                 # a Bool constant
    expr(3, sort=Real)                         # a numeric constant (sort is REQUIRED)
    expr(5, sort=Word(32, [1, 1]), signed=True)
    expr(e.idle)                               # a member of the enumeration e = Enum("idle", "busy")
    expr("idle", sort=e)                       # the same member, by its name
    expr(var, tag="x")                         # `tag` is a display label only, no meaning
    expr(Havoc, sort=Int([1, 1]))              # an arbitrary value, as with no init

``expr()`` is **not idempotent** — passing an existing ``Expr`` is an error. Operators coerce
a *raw* operand through it (using the sibling's sort) but never convert between sorts: mixing
sorts raises, and an explicit conversion is ``cast()``.

``==`` and ``!=`` build the equality predicates (as in z3 and gurobi); put the ``Expr`` on the
left, since a numpy array on the left broadcasts instead of deferring. Truth-testing
(``if e``, ``and``, ``or``, ``not``) **raises**: Python cannot give it a symbolic meaning, and
silently yielding a bool would make a wrong branch look correct — use ``ite()`` and
``&`` / ``|`` / ``~`` instead. An ``Expr`` generates terms rather than holding a value, so it
is also not hashable (no use as a dict key or in a set).
"""

from typing import override

import torch

import reactor as _rr
from .real import Real
from .int import Int
from .bool import Bool
from .word import Word
from .zero import Real0
from .enum import Enum
from .event import Event
from . import real as _rl
from .real import broadcast as _rb
from . import int as _ii
from .int import broadcast as _ib
from . import bool as _bl
from .bool import broadcast as _bb
from .bool import reduce as _br
from . import word as _ww
from .word import broadcast as _wb
from .word import signed as _ws
from .word import unsigned as _wu
from . import zero as _zz
from . import enum as _en
from . import event as _ev
from . import random as _rd
from .reactor import Term, Wire, Var

__all__ = [
    "collecting",
    "Expr",
    "AExpr",
    "IExpr",
    "RExpr",
    "BExpr",
    "WExpr",
    "SExpr",
    "UExpr",
    "NExpr",
    "EExpr",
    "expr",
    "cast",
    "X",
    "d",
    "ite",
    "relu",
    "argmax",
    "recv",
    "bernoulli",
    "exponential",
    "normal",
    "poisson",
    "categorical",
    "Havoc",
]


# ---------------------------------------------------------------------------
# Term collector: every Term is recorded, in creation (dependency) order, into
# the innermost active `collecting()` context. sugar.Module opens one per block.
# ---------------------------------------------------------------------------

_open_collectors: list[list[Term]] = []

def _family(sort) -> str:
    """A key identifying a sort's family (with its width, for words), ignoring its shape:
    two values may combine only if their families match."""
    match sort:
        case Real():
            return "Real"
        case Int():
            return "Int"
        case Bool():
            return "Bool"
        case Word(w):
            return f"Word{w}"
        # each enumeration and each event is its own sort: the values of two never meet
        case Enum() | Event():
            return str(sort)
    raise TypeError(f"unknown sort: {sort}")


class collecting:
    """Context manager: records every Term built inside it, in dependency order.

        with collecting() as terms:
            e = x + 1          # terms == [<Num 1>, <Add>]
    """

    def __enter__(self) -> list[Term]:
        _open_collectors.append([])
        return _open_collectors[-1]

    def __exit__(self, *exc):
        _open_collectors.pop()


def _emit(term: Term) -> Term:
    if not _open_collectors:
        raise RuntimeError("build Exprs inside a `with collecting():` block")
    _open_collectors[-1].append(term)
    return term


# --- result-sort -> subclass (the ONE place mapping sort to class) ----------


def _wrap(wire, *, next=None, value=None, signed=False, tag=None) -> "Expr":
    match wire.dtype:
        case Bool():
            return BExpr(wire, next=next, value=value, tag=tag)
        case Int():
            return IExpr(wire, next=next, value=value, tag=tag)
        case Real():
            return RExpr(wire, next=next, value=value, tag=tag)
        case Word() if signed:
            return SExpr(wire, next=next, value=value, tag=tag)
        case Word() if not signed:
            return UExpr(wire, next=next, value=value, tag=tag)
        case Enum():
            return NExpr(wire, next=next, value=value, tag=tag)
        case Event():
            return EExpr(wire, next=next, value=value, tag=tag)
        case Real0():
            # the singleton: a value with no operations, only ever written as is
            return Expr(wire, next=next, value=value, tag=tag)
    raise TypeError(f"no Expr class for sort {wire.dtype}")


# ---------------------------------------------------------------------------
# Base Expr
# ---------------------------------------------------------------------------


class Expr:
    """Shared plumbing; instances are always one of IExpr / RExpr / BExpr / SExpr / UExpr /
    NExpr / EExpr (via ``expr()``), or, of the sort Real0, an Expr itself."""

    def __init__(self, wire, *, next=None, value=None, tag=None):
        if next is not None and next.dtype != wire.dtype:
            raise TypeError(
                f"a variable's (latched, next) wires must have the same sort, "
                f"got {wire.dtype} and {next.dtype}"
            )
        self._wire = wire
        self._next = next  # next wire, for a variable leaf (nxt(v))
        self._value = value  # tensor, for a constant leaf
        self._tag = tag  # optional human label; carries NO logical meaning

    # --- accessors ---
    @property
    def wire(self) -> Wire:
        return self._wire

    @property
    def dtype(self) -> Real | Int | Bool | Word | Enum | Event | Real0:
        return self._wire.dtype

    @property
    def tag(self):
        """Optional label for display/debugging only — it has no logical meaning."""
        return self._tag

    # --- coercion (raw literal -> Expr of my sort; never converts an Expr) ---
    def _coerce(self, o) -> "Expr":
        """The other operand `o` of an operation of mine: an Expr as is, a raw literal as
        an Expr of my sort; either way, of my family and signedness, or it raises."""
        # a coerced literal inherits this expr's signedness (so `5 + xs` and `xs + 5`
        # agree for a signed word `xs`); it is ignored for other sorts. A scalar literal
        # is broadcast to my shape, as the operations are pointwise on equal shapes.
        if not isinstance(o, Expr):
            if self.shape != [1, 1]:
                if isinstance(o, torch.Tensor) and o.numel() == 1:
                    o = o.reshape(())
                if isinstance(o, (bool, int, float)) or (isinstance(o, torch.Tensor) and o.dim() == 0):
                    o = torch.as_tensor(o).expand(self.shape).clone()
            # a literal takes my sort, shape included: of another shape, as the other
            # factor of `@` may be, it is not coerced but built with `expr()`
            o = expr(o, sort=self.dtype, signed=isinstance(self, SExpr))
        if _family(self.dtype) != _family(o.dtype):
            raise TypeError(f"cannot combine {self.dtype} and {o.dtype} implicitly; use cast()")
        if isinstance(self, SExpr) != isinstance(o, SExpr):
            raise TypeError("cannot combine a signed and an unsigned word; make both the same")
        return o

    # --- truth-testing ---
    def __bool__(self):
        raise TypeError(
            "an Expr has no truth value: use ite(cond, a, b) instead of `if`/`and`/`or`, "
            "and & | ~ to combine predicates"
        )

    def __eq__(self, o):
        raise TypeError(f"the values of {self.dtype} have no comparison")

    def __ne__(self, o):
        raise TypeError(f"the values of {self.dtype} have no comparison")

    # --- build helpers (emit the term, writing a wire of the codomain of its operation,
    # and wrap that wire by its sort, with my signedness) ---
    @classmethod
    def _nullary(cls, op, *, value=None, tag=None) -> "Expr":
        """The constant Term of `op`, reading nothing, of the value `value`, with my
        signedness."""
        _emit(term := Term.constant(op, [Wire(s) for s in op.cod]))
        return _wrap(term.write[0], value=value, signed=issubclass(cls, SExpr), tag=tag)

    @classmethod
    def _apply(cls, op, operands) -> "Expr":
        """The Term of `op` reading `operands`, in order, with my signedness."""
        _emit(term := Term(op, [Wire(s) for s in op.cod], [o._wire for o in operands]))
        return _wrap(term.write[0], signed=issubclass(cls, SExpr))

    def _unary(self, op) -> "Expr":
        """The Term of `op` reading me."""
        _emit(term := Term(op, [Wire(s) for s in op.cod], [self._wire]))
        return _wrap(term.write[0], signed=isinstance(self, SExpr))

    def _binary(self, op, o: "Expr") -> "Expr":
        """The Term of `op` reading me and `o`."""
        _emit(term := Term(op, [Wire(s) for s in op.cod], [self._wire, o._wire]))
        return _wrap(term.write[0], signed=isinstance(self, SExpr))

    @override
    def __repr__(self) -> str:
        label = f"{self._tag!r} " if self._tag is not None else ""
        return f"{type(self).__name__}({label}#{self._wire.id}, {self._wire.dtype})"


# ---------------------------------------------------------------------------
# IExpr / RExpr — arithmetic (Int / Real): the operations of `int` / `real`
# ---------------------------------------------------------------------------


class AExpr(Expr):
    """The arithmetic shared by integers and reals: the product, by a variable or by a
    constant, and the operations with the operands reversed."""

    @property
    def shape(self) -> list:
        """The ``[rows, cols]`` matrix shape of my sort (always 2-D)."""
        return self.dtype.shape

    def __mul__(self, o):
        self_is_constant = self._value is not None
        o_is_constant = not isinstance(o, Expr) or o._value is not None

        # variable * variable: the pointwise product
        if not self_is_constant and not o_is_constant:
            return self._mul(o)
        # constant * variable: scale the variable `o` by my value
        elif self_is_constant and not o_is_constant:
            x, c = o, self._value
        # variable * constant: scale me by its value
        elif not self_is_constant and o_is_constant:
            x, c = self, (o._value if isinstance(o, Expr) else o)
        # constant * constant: scale my term by its value
        elif self_is_constant and o_is_constant:
            x, c = self, (o._value if isinstance(o, Expr) else o)

        # by a scalar, broadcast to its shape
        if isinstance(c, bool | int | float) or (isinstance(c, torch.Tensor) and c.dim() == 0):
            return x._scale(torch.as_tensor(c).expand(x.shape).clone())
        # by a tensor of its shape, sharing it
        else:
            return x._scale(c)

    def __radd__(self, o):  return self._coerce(o).__add__(self)

    def __rsub__(self, o):  return self._coerce(o).__sub__(self)

    def __rmul__(self, o):  return self.__mul__(o)  # pointwise, so it commutes

    def __rtruediv__(self, o):  return self._coerce(o).__truediv__(self)


class IExpr(AExpr):
    """Integer arithmetic (Int): the operations of `_rr.int`; `/` is Euclidean division."""

    def __add__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Add([self.dtype, o.dtype]), o)

    def __sub__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Sub([self.dtype, o.dtype]), o)

    def _mul(self, o) -> "Expr":
        """The pointwise product with the variable `o`."""
        assert isinstance(o, Expr) and o._value is None, "the other factor must be a variable"
        assert self._value is None, "a constant factor goes second, as a Scale"
        assert o.shape == self.shape, f"cannot multiply {self.shape} and {o.shape} pointwise"
        o = self._coerce(o)
        return self._binary(_ii.Mul([self.dtype, o.dtype]), o)

    def _scale(self, c) -> "Expr":
        """The linear map `x ↦ C ⊙ x` by the constant `c` of my shape, sharing its tensor
        unless its element kind is not of my sort."""
        assert isinstance(c, torch.Tensor), f"the constant must be a tensor, got {type(c)}"
        assert list(c.shape) == self.shape, f"cannot scale {self.shape} by a constant of {list(c.shape)}"
        integer = not c.is_floating_point() and c.dtype != torch.bool
        return self._unary(_ii.Scale(c if integer else c.long(), self.dtype))

    def __neg__(self):
        return self._unary(_ii.Neg(self.dtype))

    def __abs__(self):
        return self._unary(_ii.Abs(self.dtype))

    def __truediv__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Div([self.dtype, o.dtype]), o)

    def __matmul__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.MatMul([self.dtype, o.dtype]), o)

    # comparisons -> Bool -> BExpr
    def __eq__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Ne([self.dtype, o.dtype]), o)

    def __lt__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Ge([self.dtype, o.dtype]), o)


class RExpr(AExpr):
    """Real arithmetic (Real): the operations of `real`, which keep, add up or take
    off the degrees of their operands."""

    def __add__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Add([self.dtype, o.dtype]), o)

    def __sub__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Sub([self.dtype, o.dtype]), o)

    def _mul(self, o) -> "Expr":
        """The pointwise product with the variable `o`."""
        assert isinstance(o, Expr) and o._value is None, "the other factor must be a variable"
        assert self._value is None, "a constant factor goes second, as a Scale"
        assert o.shape == self.shape, f"cannot multiply {self.shape} and {o.shape} pointwise"
        o = self._coerce(o)
        # the degrees of the factors add up
        return self._binary(_rl.Mul([self.dtype, o.dtype]), o)

    def _scale(self, c) -> "Expr":
        """The linear map `x ↦ C ⊙ x` by the constant `c` of my shape, sharing its tensor
        unless its element kind is not of my sort."""
        assert isinstance(c, torch.Tensor), f"the constant must be a tensor, got {type(c)}"
        assert list(c.shape) == self.shape, f"cannot scale {self.shape} by a constant of {list(c.shape)}"
        return self._unary(_rl.Scale(c if c.is_floating_point() else c.float(), self.dtype))

    def __neg__(self):
        return self._unary(_rl.Neg(self.dtype))

    def __abs__(self):
        return self._unary(_rl.Abs(self.dtype))

    def __truediv__(self, o):
        o = self._coerce(o)
        # the degree of the divisor is taken off that of the dividend
        return self._binary(_rl.Div([self.dtype, o.dtype]), o)

    def __matmul__(self, o):
        o = self._coerce(o)
        # the degrees of the factors add up
        return self._binary(_rl.MatMul([self.dtype, o.dtype]), o)

    # comparisons -> Bool -> BExpr
    def __eq__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Ne([self.dtype, o.dtype]), o)

    def __lt__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Ge([self.dtype, o.dtype]), o)


# ---------------------------------------------------------------------------
# BExpr — boolean (Bool): the operations of `bool`
# ---------------------------------------------------------------------------


class BExpr(Expr):
    @property
    def shape(self) -> list:
        """The ``[rows, cols]`` matrix shape of my sort (always 2-D)."""
        return self.dtype.shape

    def __eq__(self, o):
        o = self._coerce(o)
        return self._binary(_bl.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._binary(_bl.Ne([self.dtype, o.dtype]), o)

    def _connective(self, op, o):
        """A connective with `o`, deferred to `o`'s own when `o` is no boolean value: a
        formula over booleans combines with one on its left."""
        if not isinstance(o, (Expr, bool, int, float, list, torch.Tensor)):
            return NotImplemented
        o = self._coerce(o)
        return self._binary(op([self.dtype, o.dtype]), o)

    def __and__(self, o):
        return self._connective(_bl.And, o)

    def __or__(self, o):
        return self._connective(_bl.Or, o)

    def __xor__(self, o):
        # an event, shifted by me
        if isinstance(o, EExpr):
            return self._binary(_ev.Xor([self.dtype, o.dtype]), o)
        return self._connective(_bl.Xor, o)

    def __invert__(self):
        return self._unary(_bl.Not(self.dtype))

    def all(self, axis: int | None = None) -> "BExpr":
        """Whether all my entries hold along `axis`, as in NumPy keeping both dimensions:
        in each column along 0, a ``[1, n]`` matrix, and in each row along 1, an ``[m, 1]``
        matrix; along both when `axis` is None, a ``[1, 1]`` matrix."""
        if axis is None:
            return self.all(0).all(1)
        return self._unary(_br.And(axis, self.dtype))

    def any(self, axis: int | None = None) -> "BExpr":
        """Whether any of my entries holds along `axis`, as in NumPy keeping both
        dimensions: in each column along 0, a ``[1, n]`` matrix, and in each row along 1,
        an ``[m, 1]`` matrix; along both when `axis` is None, a ``[1, 1]`` matrix."""
        if axis is None:
            return self.any(0).any(1)
        return self._unary(_br.Or(axis, self.dtype))


# ---------------------------------------------------------------------------
# SExpr / UExpr — word (Word): the operations of `word`, and of `word.signed` or
# `word.unsigned`
# ---------------------------------------------------------------------------


class WExpr(Expr):
    """The operations shared by signed and unsigned words: arithmetic modulo 2^width,
    equality and the bitwise operations, which do not depend on the sign."""

    @property
    def shape(self) -> list:
        """The ``[rows, cols]`` matrix shape of my sort (always 2-D)."""
        return self.dtype.shape

    @property
    def width(self) -> int:
        """The number of bits of the words of my sort."""
        return self.dtype.width

    def __eq__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Ne([self.dtype, o.dtype]), o)

    # arithmetic, modulo 2^width
    def __add__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Add([self.dtype, o.dtype]), o)

    def __sub__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Sub([self.dtype, o.dtype]), o)

    def __mul__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Mul([self.dtype, o.dtype]), o)

    def __radd__(self, o):  return self._coerce(o).__add__(self)

    def __rsub__(self, o):  return self._coerce(o).__sub__(self)

    def __rmul__(self, o):  return self._coerce(o).__mul__(self)

    def __neg__(self):
        return self._unary(_ww.Neg(self.dtype))

    # bitwise, width-preserving
    def __and__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.And([self.dtype, o.dtype]), o)

    def __or__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Or([self.dtype, o.dtype]), o)

    def __xor__(self, o):
        o = self._coerce(o)
        return self._binary(_ww.Xor([self.dtype, o.dtype]), o)

    def __invert__(self):
        return self._unary(_ww.Not(self.dtype))


class SExpr(WExpr):
    """Signed words (Word): two's complement division, remainder and comparisons, of
    `word.signed`."""

    def __floordiv__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Div([self.dtype, o.dtype]), o)

    def __mod__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Mod([self.dtype, o.dtype]), o)

    # comparisons write booleans
    def __lt__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Ge([self.dtype, o.dtype]), o)


class UExpr(WExpr):
    """Unsigned words (Word): the division, remainder and comparisons of
    `word.unsigned`."""

    def __floordiv__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Div([self.dtype, o.dtype]), o)

    def __mod__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Rem([self.dtype, o.dtype]), o)

    # comparisons write booleans
    def __lt__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Ge([self.dtype, o.dtype]), o)


# ---------------------------------------------------------------------------
# NExpr — enumeration (Enum): the operations of `enum`
# ---------------------------------------------------------------------------


class NExpr(Expr):
    """Enumerations (Enum): a value that is one of the members of its enumeration, and
    that is compared to another of it by ``==`` and ``!=``, writing a scalar boolean. A raw
    operand is a member of it, ``e.idle``, or the name of one, ``"idle"``, built as a
    constant of it. Each enumeration is its own sort, so that the values of an enumeration
    meet only its own: the ``idle`` of one is not the ``idle`` of another. The sorts are
    checked by the theory, which rejects the operands of any other."""

    @override
    def _coerce(self, o) -> "Expr":
        """The other operand `o` of a comparison of mine: an Expr as is, a member of my
        enumeration or its name as a constant of it."""
        return o if isinstance(o, Expr) else NExpr._member(o, self.dtype)

    @staticmethod
    def _member(value, sort, *, tag=None) -> "NExpr":
        """The constant of `value`, a member of an enumeration, or the name of a member of
        the enumeration `sort`; the theory rejects any other."""
        member = value if isinstance(value, _en.Member) else _en.Member(value, sort)
        return NExpr._nullary(member, value=member, tag=tag)

    def __eq__(self, o):
        o = self._coerce(o)
        return self._binary(_en.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._binary(_en.Ne([self.dtype, o.dtype]), o)


# ---------------------------------------------------------------------------
# EExpr — event (Event): the operations of `event`
# ---------------------------------------------------------------------------


class EExpr(Expr):
    """Events (Event): a value that flips when the event happens, and is kept when it does
    not; its state alone means nothing. Its values form a torsor over the booleans, both
    by ``^``, the exclusive or of the theory: ``e ^ c``, or ``c ^ e``, is the event shifted
    by the boolean ``c``, flipped when it holds, which, returned for it, sends it on ``c``;
    and ``x ^ y`` is the difference of two values of it, a boolean. ``~e`` is ``e ^ True``,
    the event always sent, and ``recv(e)`` is ``X(e) ^ e``, whether it happens in this step.
    Two values of it compare by their difference: ``x != y`` is ``x ^ y``, and ``x == y``
    its negation, so that ``X(e) != e`` is ``recv(e)``.
    Each event is its own sort, so that the values of an event meet only its own: an event
    has no constants, and is shifted into no other event."""

    # the exclusive or of the theory, whose domain chooses its typing, and which rejects
    # any other; a raw value is built as `expr()` makes it, a raw boolean a scalar one
    def __xor__(self, o) -> "EExpr | BExpr":
        o = o if isinstance(o, Expr) else expr(o)
        return self._binary(_ev.Xor([self.dtype, o.dtype]), o)

    def __rxor__(self, o) -> "EExpr":
        o = expr(o)
        return o._binary(_ev.Xor([o.dtype, self.dtype]), self)

    def __invert__(self) -> "EExpr":
        """The event flipped, `e ^ True`: returned for it, it is sent."""
        return self ^ True

    def __ne__(self, o) -> "BExpr":
        return self._difference(o)

    def __eq__(self, o) -> "BExpr":
        return ~self._difference(o)

    def _difference(self, o: "EExpr") -> "BExpr":
        """The difference ``self ^ o``. Raises if `o` is not an ``Event``. """
        if not isinstance(o, EExpr):
            raise TypeError(
                "an event compares only with another events; to flip it by a boolean `c`, write `e ^ c`"
            )
        return self ^ o


# ---------------------------------------------------------------------------
# expr() — single construction / coercion entry point
# ---------------------------------------------------------------------------


class _Havoc:
    """The value `Havoc`: an arbitrary value of the sort it is built of, by `expr(Havoc,
    sort=...)`, written by the operation `reactor.Havoc` of that sort, as the variables of
    a module with no init start from. Returned by `init`, it leaves a variable
    uninitialised, as an event, whose initial state is never observed, may be."""

    def __repr__(self) -> str:
        return "Havoc"


Havoc = _Havoc()


def expr(value, *, sort=None, signed=False, tag=None) -> Expr:
    if isinstance(value, Expr):
        raise TypeError("expr() builds from a raw value; got an Expr already")

    if isinstance(value, (Wire, Var)):  # a variable, or a bare wire
        return _wrap(value, signed=signed, tag=tag)
    elif isinstance(value, bool) and sort is None:
        return _const(value, Bool, signed=signed, tag=tag)
    elif isinstance(value, _en.Member):  # a member carries its enumeration
        if sort is not None and sort != value.cod[0]:
            raise TypeError(f"expr(): {value!r} is a member of {value.cod[0]}, not of {sort!r}")
        return NExpr._member(value, None, tag=tag)
    else:
        return _const(value, sort, signed=signed, tag=tag)


def _term_from_torch(value, sort):
    """The constant of the tensor `value`, of the sort `sort`: a concrete sort, its codomain,
    which the constant checks against the tensor, or a family (Real/Int/Bool), whose sort the
    constant takes from the tensor."""
    assert isinstance(value, torch.Tensor)

    # make it 2D to make the theory crate happy
    match len(value.shape):
        case 0:
            shape = [1, 1]
            value = value.reshape(shape)
        case 1:
            shape = [1, value.shape[-1]]
            value = value.reshape(shape)
        case 2:
            shape = list(value.shape)
        case _:
            raise TypeError(f"expr() requires shape at most 2d; got {value.shape}")

    # a family leaves the codomain to the constant; a concrete sort is its codomain
    if sort in (Bool, Real, Int):
        family, cod = sort, None
    elif sort is Word:
        raise TypeError("expr(): a word literal needs a width: pass sort=Word(width, [...])")
    elif isinstance(sort, Real | Int | Bool | Word):
        family, cod = type(sort), sort
    else:
        raise TypeError(f"expr(): unsupported sort {sort}")

    # the tensor is kept as given: no conversion of its elements
    integer = value.dtype in (torch.int, torch.long)
    if family is Bool and value.dtype == torch.bool:
        op = _bl.Truth(value, cod)
    elif family is Real and (value.dtype in (torch.half, torch.float, torch.double) or integer):
        op = _rl.Num(value, cod)
    elif family is Int and integer:
        op = _ii.Num(value, cod)
    elif family is Word and integer:
        op = _ww.Num(value, cod)
    else:
        raise TypeError(f"expr() unsupported literal type {value.dtype} / {sort}")
    return Term.constant(op, [Wire(s) for s in op.cod]), value


def _term_from_other(value, sort):
    """The constant of the Python value `value` (a number, a boolean or a nested list), of
    the sort `sort`, as `_term_from_torch`."""
    family = sort if isinstance(sort, type) else type(sort)

    # a boolean is not a number: no conversion of `True` to 1
    if family is not Bool and torch.tensor(value).dtype == torch.bool:
        raise TypeError(f"expr(): a boolean value {value!r} cannot be given the sort {family.__name__}")

    if family is Bool:
        dtype = torch.bool
    elif family is Real:
        dtype = torch.float
    else:
        dtype = torch.int64

    return _term_from_torch(torch.tensor(value, dtype=dtype), sort)


def _const(value, sort, *, signed, tag=None) -> Expr:
    # a sort is either None, or a type/family, or a concrete sort instance
    if sort is None:
        raise TypeError("expr(): a numeric literal needs an explicit sort= ")

    # an arbitrary value of a sort, of which it needs the concrete sort
    if value is Havoc:
        if isinstance(sort, type):
            raise TypeError(f"expr(): an arbitrary value needs a concrete sort, got {sort.__name__}")
        _emit(term := Term.constant(_rr.Havoc(sort), [Wire(sort)]))
        return _wrap(term.write[0], signed=signed, tag=tag)

    # the singleton sort, the rate of change of discrete values: its only value is
    # written by the operation `Zero()`, given as is, unambiguously, and no literal
    if sort is Real0 or isinstance(sort, Real0):
        if not isinstance(value, _zz.Zero):
            raise TypeError(
                f"expr(): the rate of change of discrete values, of the sort Real0, is "
                f"written `Zero()`, got {value!r}"
            )
        term = Term.constant(_zz.Zero(), [Wire(Real0())])
        _emit(term)
        return _wrap(term.write[0], value=value, tag=tag)

    # a member of an enumeration, by its name
    if sort is Enum or isinstance(sort, Enum):
        return NExpr._member(value, sort, tag=tag)

    # an event has no constants: its state alone means nothing
    if sort is Event or isinstance(sort, Event):
        raise TypeError(f"expr(): an event has no constants, got {value!r}")

    # build term
    if isinstance(value, torch.Tensor):
        term, value = _term_from_torch(value, sort)
    elif isinstance(value, int | float | bool | list):
        term, value = _term_from_other(value, sort)
    else:
        raise TypeError(f"expr() unsupported value type {type(value)}")

    # emit into collector
    _emit(term)

    return _wrap(term.write[0], value=value, signed=signed, tag=tag)


# ---------------------------------------------------------------------------
# Cast ops
# ---------------------------------------------------------------------------

def _resolve_sort(sort, shape) -> Real | Int | Bool | Word:
    """The sort `sort` of `shape`: a family (Real/Int/Bool) made of it, or a sort of it."""
    if sort is Word:
        raise TypeError("a word needs a width: pass sort=Word(width, [...])")
    if sort in (Bool, Int, Real):
        return sort(shape)
    if sort.shape != shape:
        raise TypeError(f"the sort {sort} is not of the shape {shape}")
    return sort


def cast(e: Expr, sort) -> Expr:
    """Explicit sort conversion: only trivial (same-sort) casts, for now; a genuine
    conversion op between the matrix sorts is not yet in the IR."""
    if isinstance(e, EExpr) and sort == e.dtype:
        return e
    if isinstance(e, EExpr) or isinstance(sort, Event) or sort is Event:
        raise TypeError(f"cannot cast {e.dtype} to {sort}")
    target = _resolve_sort(sort, e.shape)
    if e.dtype == target:
        return e
    raise NotImplementedError(f"cast {e.dtype} -> {target} is not supported yet")


# ---------------------------------------------------------------------------
# Non-operator ops
# ---------------------------------------------------------------------------


def X(v: Expr) -> Expr:
    """The `next` wire of a variable expr."""
    if isinstance(v, Expr):
        return _wrap(_rr.X(v._wire), signed=isinstance(v, SExpr))
    else:
        raise ValueError(f"expr.X expects an expression, got {v}")


def d(v: Expr) -> Expr:
    """The `derived` wire of a variable expr."""
    return _wrap(_rr.d(v._wire), signed=isinstance(v, SExpr))


def ite(cond: "BExpr", iftrue, iffalse) -> Expr:
    if not isinstance(cond, BExpr):
        raise TypeError(f"ite(): the condition must be a boolean expression, got {cond!r}")
    a, b = iftrue, iffalse
    # two booleans are of the scalar boolean sort, as `expr()` makes them
    if isinstance(a, bool) and isinstance(b, bool):
        a, b = expr(a), expr(b)
    # a member carries its enumeration, so it needs no other branch to take its sort
    if isinstance(a, _en.Member) and isinstance(b, _en.Member):
        a, b = expr(a), expr(b)
    if not isinstance(a, Expr) and not isinstance(b, Expr):
        raise TypeError("ite(): at least one branch must be an Expr")
    if not isinstance(a, Expr):
        a = expr(a, sort=b.dtype, signed=isinstance(b, SExpr))
    if not isinstance(b, Expr):
        b = expr(b, sort=a.dtype, signed=isinstance(a, SExpr))
    if _family(a.dtype) != _family(b.dtype):
        raise TypeError(f"ite branches have different sorts {a.dtype}, {b.dtype}; use cast()")
    # a condition of the shape of the branches chooses pointwise; a scalar one, the whole
    # matrix, by the choice of the theory that broadcasts it
    match a:
        case RExpr() if cond.shape == a.shape:
            choice = _rl.Ite
        case RExpr() if cond.shape == [1, 1]:
            choice = _rb.Ite
        case IExpr() if cond.shape == a.shape:
            choice = _ii.Ite
        case IExpr() if cond.shape == [1, 1]:
            choice = _ib.Ite
        case BExpr() if cond.shape == a.shape:
            choice = _bl.Ite
        case BExpr() if cond.shape == [1, 1]:
            choice = _bb.Ite
        case WExpr() if cond.shape == a.shape:
            choice = _ww.Ite
        case WExpr() if cond.shape == [1, 1]:
            choice = _wb.Ite
        case NExpr():
            choice = _en.Ite
        case EExpr():
            raise TypeError(
                "ite(): an event is not chosen between: shift it by the condition, e ^ c"
            )
        case _:
            raise TypeError(
                f"ite(): the condition must be of the shape {a.shape} of the branches, "
                f"choosing pointwise, or a scalar, [1, 1], choosing the whole matrix; "
                f"got {cond.shape}"
            )
    op = choice([cond.dtype, a.dtype, b.dtype])
    _emit(term := Term(op, [Wire(s) for s in op.cod], [cond.wire, a.wire, b.wire]))
    return _wrap(term.write[0], signed=isinstance(a, SExpr))


def recv(e: "EExpr") -> "BExpr":
    """Whether the event `e` is received: whether it happens in this step, the difference
    of its next value and its latched one, ``X(e) ^ e``."""
    if not isinstance(e, EExpr):
        raise TypeError(f"recv() needs an event, got {e!r}")
    return X(e) ^ e


def relu(e: Expr) -> Expr:
    match e:
        case RExpr():
            return e._unary(_rl.ReLU(e.dtype))
        case IExpr():
            return e._unary(_ii.ReLU(e.dtype))
        case _:
            raise TypeError(f"relu() needs a Real or Int operand, got {e.dtype}")


def argmax(e: Expr) -> Expr:
    """The index of a maximal entry, as a [1, 1] matrix of the operand's sort."""
    match e:
        case RExpr():
            # the index is a plain real
            return e._unary(_rl.Argmax(e.dtype))
        case IExpr():
            return e._unary(_ii.Argmax(e.dtype))
        case _:
            raise TypeError(f"argmax() needs a Real or Int operand, got {e.dtype}")


def bernoulli(p) -> "BExpr":
    """Draw an independent Bernoulli sample for each entry of `p`.

    Returns a boolean matrix with the same shape as `p`. Each entry
    is an independent boolean outcome that is true with the probability
    given by the corresponding entry of `p`."""
    if not isinstance(p, Expr):
        p = expr(p, sort=Real)
    if not isinstance(p, RExpr):
        raise TypeError(f"bernoulli() needs a Real operand, got {p!r}")
    return p._unary(_rd.Bernoulli(p.dtype))


def exponential(rate) -> "RExpr":
    """Draw an independent exponential sample for each entry of `rate`.

    Returns a real matrix with the same shape as `rate`. Each entry is
    a random waiting time until the next independent event, when events
    happen at a mean waiting time of the corresponding ``1 / rate``."""
    if not isinstance(rate, Expr):
        rate = expr(rate, sort=Real)
    if not isinstance(rate, RExpr):
        raise TypeError(f"exponential() needs a Real operand, got {rate!r}")
    return rate._unary(_rd.Exponential(rate.dtype))


def normal(mean, std) -> "RExpr":
    """Draw an independent normal sample for each entry of `mean` and `std`.

    Returns a real matrix with the same shape as `mean` and `std`, which are of the same
    shape. Each entry is normally distributed with the mean and the standard deviation
    given by the corresponding entries of `mean` and `std`. A raw number is a real
    constant, broadcast to the shape of the other operand when that is an expression."""
    for x in (mean, std):
        if isinstance(x, Expr) and not isinstance(x, RExpr):
            raise TypeError(f"normal() needs Real operands, got {x!r}")
    if not isinstance(mean, Expr):
        mean = std._coerce(mean) if isinstance(std, Expr) else expr(mean, sort=Real)
    if not isinstance(std, Expr):
        std = mean._coerce(std)
    if mean.shape != std.shape:
        raise TypeError(
            f"normal() needs a mean and a standard deviation of the same shape, "
            f"got {mean.shape} and {std.shape}"
        )
    return RExpr._apply(_rd.Normal([mean.dtype, std.dtype]), [mean, std])


def poisson(rate) -> "IExpr":
    """Draw an independent Poisson sample for each entry of `rate`.

    Returns an integer matrix with the same shape as `rate`. Each entry is a random
    number of independent events in a time interval, when events happen at an average
    rate per interval given by the corresponding entry of `rate`."""
    if not isinstance(rate, Expr):
        rate = expr(rate, sort=Real)
    if not isinstance(rate, RExpr):
        raise TypeError(f"poisson() needs a Real operand, got {rate!r}")
    return rate._unary(_rd.Poisson(rate.dtype))


def categorical(sort, probs=None) -> "NExpr":
    """Draw a member of the enumeration `sort`, each with its own probability.

    `probs` holds one real scalar per member of `sort`, in the order of their declaration,
    an expression or a raw number; when it is not given, each member has the same
    probability, `1 / len(sort)`. The member it draws is the value of the returned
    expression."""
    if probs is None:
        probs = [1 / len(sort)] * len(sort)
    probs = [p if isinstance(p, Expr) else expr(p, sort=Real) for p in probs]
    if len(probs) != len(sort):
        raise TypeError(f"categorical() needs {len(sort)} probabilities, one per member, got {len(probs)}")
    for p in probs:
        if not isinstance(p, RExpr) or p.shape != [1, 1]:
            raise TypeError(f"categorical() needs Real scalar probabilities, got {p!r}")
    return NExpr._apply(_rd.Categorical(sort), probs)
