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
    EExpr  — Event         Event          ^ a boolean (shift: send), ^ itself (-> BExpr), ~; each its own sort
    ZExpr  — Zero          Real0          none: its only value, 0, written by Zero, is the rate of change of a discrete value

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

An ``Expr`` is its wire, which holds its value, with the operation writing it and its
arguments, the exprs that operation reads, in order: a constant reads none. An input,
whose wire no term writes, has no operation. It knows no variables. The terms are
gathered as they are built:
to collect the terms of a block, build the exprs inside a ``with collecting() as terms:``
context; ``terms`` ends up holding every term in dependency order (and a shared
sub-expression appears once, because a term is emitted exactly when it is created).

Each class builds its own constants, by its literal: operators coerce a *raw* operand
into a literal of the sibling's class and sort, but never convert between sorts: mixing
sorts raises. A number with no sibling is built by ``num()`` or ``word()``.

``==`` and ``!=`` build the equality predicates (as in z3 and gurobi); put the ``Expr`` on the
left, since a numpy array on the left broadcasts instead of deferring. Truth-testing
(``if e``, ``and``, ``or``, ``not``) **raises**: Python cannot give it a symbolic meaning, and
silently yielding a bool would make a wrong branch look correct — use ``ite()`` and
``&`` / ``|`` / ``~`` instead. An ``Expr`` generates terms rather than holding a value, so it
is also not hashable (no use as a dict key or in a set).
"""

from typing import Literal, overload, override

import torch

from ..real import Real
from ..int import Int
from ..bool import Bool
from ..word import Word
from ..zero import Real0
from ..enum import Enum
from ..event import Event
from .. import real as _rl
from .. import int as _ii
from .. import bool as _bb
from .. import word as _ww
from ..word import signed as _ws
from ..word import unsigned as _wu
from .. import enum as _en
from .. import event as _ev
from .. import zero as _zz
from .. import random as _rd
from ..reactor import Term, Wire


# ---------------------------------------------------------------------------
# Term collector: every Term is recorded, in creation (dependency) order, into
# the innermost active `collecting()` context. sugar.Module opens one per block.
# ---------------------------------------------------------------------------

_open_collectors: list[list[Term]] = []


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


def _matrix(value):
    """The literal `value` as a matrix, a 2-D tensor: a tensor as given, and a Python value
    (a number, a boolean or a nested list) as torch infers its elements, unconverted, so
    that the constant operation checks them. A scalar is a ``[1, 1]`` matrix, and a vector
    a ``[1, n]`` one, as `torch.atleast_2d` makes them."""
    value = torch.atleast_2d(torch.as_tensor(value))
    if value.dim() > 2:
        raise TypeError(f"a literal is at most a matrix, of 2 dimensions; got {list(value.shape)}")
    return value


# ---------------------------------------------------------------------------
# Base Expr
# ---------------------------------------------------------------------------


class Expr:
    """Shared plumbing; instances are always one of IExpr / RExpr / BExpr / SExpr / UExpr /
    NExpr / EExpr / ZExpr."""

    def __init__(self, *, op=None, args=(), dtype=None):
        """The output of `op` reading `args`, or, with no `op`, an input of the sort `dtype`.
        Nothing is emitted until it is read."""
        assert (op is None) != (dtype is None), "an Expr is of an operation or, an input, of a sort"
        self._wire, self._op, self._args = None, op, tuple(args)
        self._dtype = dtype if op is None else op.cod[0]

    def _emit(self, wire=None) -> Wire:
        """The wire of the expression, emitting it and its arguments first if not yet: to
        `wire` if given, else to a fresh one. An input is only bound to its wire."""
        if self._wire is not None and wire is not None:
            raise ValueError(f"{self} is emitted already, to {self._wire}: it cannot be emitted to {wire}")
        if self._wire is None and self._op is not None and not _open_collectors:
            raise RuntimeError("build Exprs inside a `with collecting():` block")
        if self._wire is None:
            read = [a._emit() for a in self._args]
            self._wire = wire if wire is not None else Wire(self._dtype)
            if self._op is not None:
                _open_collectors[-1].append(Term(self._op, [self._wire], read))
        return self._wire

    # --- accessors ---
    @property
    def dtype(self) -> Real | Int | Bool | Word | Enum | Event:
        return self._dtype

    # --- truth-testing ---
    def __bool__(self):
        raise TypeError(
            "an Expr has no truth value: use ite(cond, a, b) instead of `if`/`and`/`or`, "
            "and & | ~ to combine predicates"
        )

    def __eq__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no comparison")

    def __ne__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no comparison")

    def __lt__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no order")

    def __le__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no order")

    def __gt__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no order")

    def __ge__(self, o):
        raise TypeError(f"the expressions of {self.dtype} have no order")

    def _relu(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no relu")

    def _argmax(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no argmax")

    def _sqrt(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no sqrt")

    def _atan2(self, o) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no atan2")

    def _sin(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no sin")

    def _cos(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no cos")

    def _tan(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no tan")

    def _asin(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no asin")

    def _acos(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no acos")

    def _atan(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no atan")

    def _exp(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no exp")

    def _log(self) -> "Expr":
        raise TypeError(f"the expressions of {self.dtype} have no log")

    # Helper for the predicates, which return a boolean; the constructor raises if the
    # operation writes another sort.
    def _predicate(self, op, o: "Expr") -> "BExpr":
        """The predicate `op` of the expression and `o`."""
        return BExpr(op=op, args=(self, o))

    @override
    def __str__(self) -> str:
        """The expression, written recursively as ``Add(Num, Num)``; an input by its wire,
        ``#3``, or ``#?`` before it is emitted."""
        if self._op is None:
            return f"#{self._wire.id if self._wire is not None else '?'}"
        if self._args:
            return f"{self._op}({', '.join(str(a) for a in self._args)})"
        else:
            return f"{self._op}"

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self}, {self.dtype})"


# ---------------------------------------------------------------------------
# MExpr — matrices (Int / Real / Bool / Word): their shape and their raw operands
# ---------------------------------------------------------------------------


class MExpr(Expr):
    """Matrices of integers, reals, booleans or words."""

    @property
    def shape(self) -> list:
        """The ``[rows, cols]`` shape."""
        return self.dtype.shape

    def _coerce(self, o) -> "Expr":
        """`o` as is if an Expr, else as a constant of this sort, a scalar broadcast."""
        if not isinstance(o, Expr):
            # operations are pointwise: a scalar is broadcast
            o = _matrix(o)
            if o.numel() == 1:
                o = o.expand(self.shape)
            o = self._literal(o, self.dtype)
        return o


# ---------------------------------------------------------------------------
# IExpr / RExpr — arithmetic (Int / Real): the operations of `int` / `real`; a product by
# a constant is the linear map `Scale`, any other the pointwise `Mul`
# ---------------------------------------------------------------------------


class IExpr(MExpr):
    """Integer arithmetic (Int): the operations of `reactor.int`; `/` is Euclidean division."""

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Int), f"{type(self).__name__} is of Int, got {self.dtype}"

    # the operations closed under the sort; the constructor rejects any other
    def _unary(self, op) -> "IExpr":
        """The operation `op` of the expression."""
        return IExpr(op=op, args=(self,))

    def _binary(self, op, o: "Expr") -> "IExpr":
        """The operation `op` of the expression and `o`."""
        return IExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort=None) -> "IExpr":
        """The constant of the integer sort `sort` of `value`: a tensor, a Python value
        or a nested list of them, of integers; with no sort, of the shape of `value`."""
        op = _ii.Num(_matrix(value), sort)
        return IExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "IExpr":
        """The expression where `cond` holds, else `o`; a scalar `cond` chooses whole matrices."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        choice = _ii.Ite if cond.shape == self.shape else _ii.broadcast.Ite
        op = choice([cond.dtype, self.dtype, o.dtype])
        return IExpr(op=op, args=(cond, self, o))

    def _relu(self) -> "IExpr":
        """The expression where positive, else 0."""
        op = _ii.ReLU(self.dtype)
        return IExpr(op=op, args=(self,))

    def _argmax(self) -> "IExpr":
        """The index of a maximal entry, as a [1, 1] integer."""
        op = _ii.Argmax(self.dtype)
        return IExpr(op=op, args=(self,))

    def __add__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Add([self.dtype, o.dtype]), o)

    def __sub__(self, o):
        o = self._coerce(o)
        return self._binary(_ii.Sub([self.dtype, o.dtype]), o)


    @property
    def _value(self):
        """The tensor of an integer constant, else `None`."""
        return self._op.tensor if isinstance(self._op, _ii.Num) else None

    def __mul__(self, o):
        o = self._coerce(o)
        # by a constant, on either side: the linear map scaling the other factor
        if (c := o._value) is not None:
            return self._unary(_ii.Scale(c, self.dtype))
        if (c := self._value) is not None:
            return o._unary(_ii.Scale(c, o.dtype))
        return self._binary(_ii.Mul([self.dtype, o.dtype]), o)

    def __radd__(self, o):  return self._coerce(o).__add__(self)

    def __rsub__(self, o):  return self._coerce(o).__sub__(self)

    def __rmul__(self, o):  return self._coerce(o).__mul__(self)

    def __rtruediv__(self, o):  return self._coerce(o).__truediv__(self)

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
        return self._predicate(_ii.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._predicate(_ii.Ne([self.dtype, o.dtype]), o)

    def __lt__(self, o):
        o = self._coerce(o)
        return self._predicate(_ii.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._predicate(_ii.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._predicate(_ii.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._predicate(_ii.Ge([self.dtype, o.dtype]), o)


class RExpr(MExpr):
    """Real arithmetic (Real): the operations of `real`, which keep, add up or take
    off the degrees of their operands."""

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Real), f"{type(self).__name__} is of Real, got {self.dtype}"

    # the operations closed under the sort; the constructor rejects any other
    def _unary(self, op) -> "RExpr":
        """The operation `op` of the expression."""
        return RExpr(op=op, args=(self,))

    def _binary(self, op, o: "Expr") -> "RExpr":
        """The operation `op` of the expression and `o`."""
        return RExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort=None) -> "RExpr":
        """The constant of the real sort `sort` of `value`: a tensor, a Python value or a
        nested list of them, of floating-point numbers; with no sort, of the shape of
        `value` and of degree 0. An integer is rejected: a real is written as one, ``1.0``."""
        op = _rl.Num(_matrix(value), sort)
        return RExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "RExpr":
        """The expression where `cond` holds, else `o`; a scalar `cond` chooses whole matrices."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        choice = _rl.Ite if cond.shape == self.shape else _rl.broadcast.Ite
        op = choice([cond.dtype, self.dtype, o.dtype])
        return RExpr(op=op, args=(cond, self, o))

    def _relu(self) -> "RExpr":
        """The expression where positive, else 0."""
        op = _rl.ReLU(self.dtype)
        return RExpr(op=op, args=(self,))

    def _argmax(self) -> "RExpr":
        """The index of a maximal entry, as a [1, 1] real."""
        op = _rl.Argmax(self.dtype)
        return RExpr(op=op, args=(self,))

    def _sqrt(self) -> "RExpr":
        """The square root, pointwise."""
        return self._unary(_rl.Sqrt(self.dtype))

    def _atan2(self, o) -> "RExpr":
        """The angle of the point `(o, self)`, pointwise."""
        o = self._coerce(o)
        return self._binary(_rl.Atan2([self.dtype, o.dtype]), o)

    def _sin(self) -> "RExpr":
        """The sine, pointwise."""
        return self._unary(_rl.Sin(self.dtype))

    def _cos(self) -> "RExpr":
        """The cosine, pointwise."""
        return self._unary(_rl.Cos(self.dtype))

    def _tan(self) -> "RExpr":
        """The tangent, pointwise."""
        return self._unary(_rl.Tan(self.dtype))

    def _asin(self) -> "RExpr":
        """The arcsine, pointwise."""
        return self._unary(_rl.Asin(self.dtype))

    def _acos(self) -> "RExpr":
        """The arccosine, pointwise."""
        return self._unary(_rl.Acos(self.dtype))

    def _atan(self) -> "RExpr":
        """The arctangent, pointwise."""
        return self._unary(_rl.Atan(self.dtype))

    def _exp(self) -> "RExpr":
        """The exponential, pointwise."""
        return self._unary(_rl.Exp(self.dtype))

    def _log(self) -> "RExpr":
        """The natural logarithm, pointwise."""
        return self._unary(_rl.Log(self.dtype))

    def __add__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Add([self.dtype, o.dtype]), o)

    def __sub__(self, o):
        o = self._coerce(o)
        return self._binary(_rl.Sub([self.dtype, o.dtype]), o)


    @property
    def _value(self):
        """The tensor of a real constant, else `None`."""
        return self._op.tensor if isinstance(self._op, _rl.Num) else None

    def __mul__(self, o):
        o = self._coerce(o)
        # by a constant, on either side: the linear map scaling the other factor
        if (c := o._value) is not None:
            return self._unary(_rl.Scale(c, self.dtype))
        if (c := self._value) is not None:
            return o._unary(_rl.Scale(c, o.dtype))
        # the degrees of the factors add up
        return self._binary(_rl.Mul([self.dtype, o.dtype]), o)

    def __radd__(self, o):  return self._coerce(o).__add__(self)

    def __rsub__(self, o):  return self._coerce(o).__sub__(self)

    def __rmul__(self, o):  return self._coerce(o).__mul__(self)

    def __rtruediv__(self, o):  return self._coerce(o).__truediv__(self)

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
        return self._predicate(_rl.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._predicate(_rl.Ne([self.dtype, o.dtype]), o)

    def __lt__(self, o):
        o = self._coerce(o)
        return self._predicate(_rl.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._predicate(_rl.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._predicate(_rl.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._predicate(_rl.Ge([self.dtype, o.dtype]), o)


# ---------------------------------------------------------------------------
# BExpr — boolean (Bool): the operations of `bool`
# ---------------------------------------------------------------------------


class BExpr(MExpr):
    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Bool), f"{type(self).__name__} is of Bool, got {self.dtype}"

    # the operations closed under the sort; the constructor rejects any other
    def _unary(self, op) -> "BExpr":
        """The operation `op` of the expression."""
        return BExpr(op=op, args=(self,))

    def _binary(self, op, o: "Expr") -> "BExpr":
        """The operation `op` of the expression and `o`."""
        return BExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort=None) -> "BExpr":
        """The constant of the boolean sort `sort` of `value`: a tensor, a Python value or
        a nested list of them, of booleans; with no sort, of the shape of `value`."""
        op = _bb.Truth(_matrix(value), sort)
        return BExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "BExpr":
        """The expression where `cond` holds, else `o`; a scalar `cond` chooses whole matrices."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        choice = _bb.Ite if cond.shape == self.shape else _bb.broadcast.Ite
        op = choice([cond.dtype, self.dtype, o.dtype])
        return BExpr(op=op, args=(cond, self, o))

    def __eq__(self, o):
        o = self._coerce(o)
        return self._predicate(_bb.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._predicate(_bb.Ne([self.dtype, o.dtype]), o)

    def _connective(self, op, o):
        """A connective with `o`, deferred to `o`'s own when `o` is no boolean value: a
        formula over booleans combines with one on its left."""
        if not isinstance(o, (Expr, bool, int, float, list, torch.Tensor)):
            return NotImplemented
        o = self._coerce(o)
        return self._binary(op([self.dtype, o.dtype]), o)

    def __and__(self, o):
        return self._connective(_bb.And, o)

    def __or__(self, o):
        return self._connective(_bb.Or, o)

    def __xor__(self, o):
        # an event, shifted by the boolean
        if isinstance(o, EExpr):
            op = _ev.Xor([self.dtype, o.dtype])
            return EExpr(op=op, args=(self, o))
        return self._connective(_bb.Xor, o)

    def __invert__(self):
        return self._unary(_bb.Not(self.dtype))

    def all(self, axis: int | None = None) -> "BExpr":
        """Whether all entries hold along `axis`, keeping both dimensions; along both if None."""
        if axis is None:
            return self.all(0).all(1)
        return self._unary(_bb.reduce.And(axis, self.dtype))

    def any(self, axis: int | None = None) -> "BExpr":
        """Whether any entry holds along `axis`, keeping both dimensions; along both if None."""
        if axis is None:
            return self.any(0).any(1)
        return self._unary(_bb.reduce.Or(axis, self.dtype))


# ---------------------------------------------------------------------------
# SExpr / UExpr — word (Word): the operations of `word`, and of `word.signed` or
# `word.unsigned`
# ---------------------------------------------------------------------------


class WExpr(MExpr):
    """The operations shared by signed and unsigned words: arithmetic modulo 2^width,
    equality and the bitwise operations, which do not depend on the sign."""

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Word), f"{type(self).__name__} is of Word, got {self.dtype}"

    @property
    def width(self) -> int:
        """The width of the words, in bits."""
        return self.dtype.width

    def __eq__(self, o):
        o = self._coerce(o)
        return self._predicate(_ww.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._predicate(_ww.Ne([self.dtype, o.dtype]), o)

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

    # the operations closed under the sort; the constructor rejects any other
    def _unary(self, op) -> "SExpr":
        """The operation `op` of the expression."""
        return SExpr(op=op, args=(self,))

    def _binary(self, op, o: "Expr") -> "SExpr":
        """The operation `op` of the expression and `o`, which must be signed too."""
        if not isinstance(o, SExpr):
            raise TypeError(f"cannot combine SExpr and {type(o).__name__}")
        return SExpr(op=op, args=(self, o))

    @override
    def _predicate(self, op, o: "Expr") -> "BExpr":
        """The predicate `op` of the expression and `o`, which must be signed too."""
        if not isinstance(o, SExpr):
            raise TypeError(f"cannot combine SExpr and {type(o).__name__}")
        return BExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort) -> "SExpr":
        """The constant of the word sort `sort` of `value`, a signed word: a tensor, a
        Python value or a nested list of them, of integers, each in
        ``[-2^(width-1), 2^(width-1) - 1]``."""
        t = _matrix(value)
        low, high = -(2 ** (sort.width - 1)), 2 ** (sort.width - 1) - 1
        if t.numel() and (t.min() < low or t.max() > high):
            raise ValueError(f"a signed {sort} holds the integers in [{low}, {high}], got {t.tolist()}")
        op = _ww.Num(t, sort)
        return SExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "SExpr":
        """The expression where `cond` holds, else `o`; a scalar `cond` chooses whole matrices."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        if not isinstance(o, SExpr):
            raise TypeError(f"cannot combine SExpr and {type(o).__name__}")
        choice = _ww.Ite if cond.shape == self.shape else _ww.broadcast.Ite
        op = choice([cond.dtype, self.dtype, o.dtype])
        return SExpr(op=op, args=(cond, self, o))

    def __floordiv__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Div([self.dtype, o.dtype]), o)

    def __mod__(self, o):
        o = self._coerce(o)
        return self._binary(_ws.Mod([self.dtype, o.dtype]), o)

    # comparisons write booleans
    def __lt__(self, o):
        o = self._coerce(o)
        return self._predicate(_ws.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._predicate(_ws.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._predicate(_ws.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._predicate(_ws.Ge([self.dtype, o.dtype]), o)


class UExpr(WExpr):
    """Unsigned words (Word): the division, remainder and comparisons of
    `word.unsigned`."""

    # the operations closed under the sort; the constructor rejects any other
    def _unary(self, op) -> "UExpr":
        """The operation `op` of the expression."""
        return UExpr(op=op, args=(self,))

    def _binary(self, op, o: "Expr") -> "UExpr":
        """The operation `op` of the expression and `o`, which must be unsigned too."""
        if not isinstance(o, UExpr):
            raise TypeError(f"cannot combine UExpr and {type(o).__name__}")
        return UExpr(op=op, args=(self, o))

    @override
    def _predicate(self, op, o: "Expr") -> "BExpr":
        """The predicate `op` of the expression and `o`, which must be unsigned too."""
        if not isinstance(o, UExpr):
            raise TypeError(f"cannot combine UExpr and {type(o).__name__}")
        return BExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort) -> "UExpr":
        """The constant of the word sort `sort` of `value`, an unsigned word: a tensor, a
        Python value or a nested list of them, of integers, each in ``[0, 2^width - 1]``."""
        t = _matrix(value)
        low, high = 0, 2**sort.width - 1
        if t.numel() and (t.min() < low or t.max() > high):
            raise ValueError(f"an unsigned {sort} holds the integers in [{low}, {high}], got {t.tolist()}")
        op = _ww.Num(t, sort)
        return UExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "UExpr":
        """The expression where `cond` holds, else `o`; a scalar `cond` chooses whole matrices."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        if not isinstance(o, UExpr):
            raise TypeError(f"cannot combine UExpr and {type(o).__name__}")
        choice = _ww.Ite if cond.shape == self.shape else _ww.broadcast.Ite
        op = choice([cond.dtype, self.dtype, o.dtype])
        return UExpr(op=op, args=(cond, self, o))

    def __floordiv__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Div([self.dtype, o.dtype]), o)

    def __mod__(self, o):
        o = self._coerce(o)
        return self._binary(_wu.Rem([self.dtype, o.dtype]), o)

    # comparisons write booleans
    def __lt__(self, o):
        o = self._coerce(o)
        return self._predicate(_wu.Lt([self.dtype, o.dtype]), o)

    def __le__(self, o):
        o = self._coerce(o)
        return self._predicate(_wu.Le([self.dtype, o.dtype]), o)

    def __gt__(self, o):
        o = self._coerce(o)
        return self._predicate(_wu.Gt([self.dtype, o.dtype]), o)

    def __ge__(self, o):
        o = self._coerce(o)
        return self._predicate(_wu.Ge([self.dtype, o.dtype]), o)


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

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Enum), f"{type(self).__name__} is of Enum, got {self.dtype}"

    @override
    def _coerce(self, o) -> "Expr":
        """`o` as is if an Expr, else as a member of the enumeration, or by its name."""
        return o if isinstance(o, Expr) else NExpr._literal(o, self.dtype)

    @staticmethod
    def _literal(value, sort) -> "NExpr":
        """The constant of `value`, a member of an enumeration, or the name of a member of
        the enumeration `sort`; the theory rejects any other."""
        member = value if isinstance(value, _en.Member) else _en.Member(value, sort)
        op = member
        return NExpr(op=op)

    def _ifelse(self, cond: "BExpr", o) -> "NExpr":
        """The expression where `cond` holds, else `o`."""
        if not isinstance(cond, BExpr):
            cond = BExpr._literal(cond)
        o = self._coerce(o)
        op = _en.Ite([cond.dtype, self.dtype, o.dtype])
        return NExpr(op=op, args=(cond, self, o))

    def __eq__(self, o):
        o = self._coerce(o)
        return self._predicate(_en.Eq([self.dtype, o.dtype]), o)

    def __ne__(self, o):
        o = self._coerce(o)
        return self._predicate(_en.Ne([self.dtype, o.dtype]), o)


# ---------------------------------------------------------------------------
# EExpr — event (Event): the operations of `event`
# ---------------------------------------------------------------------------


class EExpr(Expr):
    """Events (Event): a value that flips when the event happens, and is kept when it does
    not; its state alone means nothing. Its values form a torsor over the booleans, both
    by ``^``, the exclusive or of the theory: ``e ^ c``, or ``c ^ e``, is the event shifted
    by the boolean ``c``, flipped when it holds, which, returned for it, sends it on ``c``;
    and ``x ^ y`` is the difference of two values of it, a boolean. ``~e`` is ``e ^ True``,
    the event always sent. Two values of it compare by their difference: ``x != y`` is
    ``x ^ y``, and ``x == y`` its negation, so that the next value of an event differs
    from its latched one exactly when the event happens in this step.
    Each event is its own sort, so that the values of an event meet only its own: an event
    has no constants, and is shifted into no other event."""

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Event), f"{type(self).__name__} is of Event, got {self.dtype}"

    # the exclusive or of the theory, whose domain chooses its typing, and which rejects
    # any other; a raw value is a scalar boolean literal
    def __xor__(self, o) -> "EExpr | BExpr":
        o = o if isinstance(o, Expr) else BExpr._literal(o, Bool([1, 1]))
        op = _ev.Xor([self.dtype, o.dtype])
        # the difference of two events is a boolean, a shift an event
        if isinstance(o, EExpr):
            return self._predicate(op, o)
        return self._binary(op, o)

    def __rxor__(self, o) -> "EExpr":
        o = BExpr._literal(o, Bool([1, 1]))
        op = _ev.Xor([o.dtype, self.dtype])
        return EExpr(op=op, args=(o, self))

    # the shifts of the event; the constructor rejects any other sort
    def _binary(self, op, o: "Expr") -> "EExpr":
        """The operation `op` of the expression and `o`."""
        return EExpr(op=op, args=(self, o))

    @staticmethod
    def _literal(value, sort) -> "EExpr":
        """The constant `Even` of the event `sort`, its initial value; an event has no
        other constants: its state alone means nothing."""
        if value is not Even:
            raise TypeError(f"an event has no constants but Even, got {value!r}")
        return EExpr(op=_ev.Even(sort))

    def _ifelse(self, cond: "BExpr", o) -> "EExpr":
        """An event is not chosen between: it is shifted by the condition."""
        raise TypeError("ite(): an event is not chosen between: shift it by the condition, e ^ c")

    def __invert__(self) -> "EExpr":
        """The event flipped, `e ^ True`: returned for it, it is sent."""
        return self ^ True

    def __ne__(self, o) -> "BExpr":
        if not isinstance(o, EExpr):
            raise TypeError("an event compares only with another event")
        return self ^ o

    def __eq__(self, o) -> "BExpr":
        return ~(self != o)

# ---------------------------------------------------------------------------
# ZExpr — zero (Real0): no operations
# ---------------------------------------------------------------------------


class ZExpr(Expr):
    """The zero (Real0): the singleton sort, of the zero vector space, whose only value, 0,
    written by `Zero`, is the rate of change of a discrete value, as the derivative of a
    variable that is not real. It has no operations."""

    def __init__(self, *, op=None, args=(), dtype=None):
        super().__init__(op=op, args=args, dtype=dtype)
        assert isinstance(self.dtype, Real0), f"{type(self).__name__} is of Real0, got {self.dtype}"

    @staticmethod
    def _literal(value, sort=None) -> "ZExpr":
        """The only value of Real0, 0, written by `Zero`; the sort, if any, is Real0."""
        if value != 0:
            raise ValueError(f"the only value of Real0 is 0, got {value!r}")
        op = _zz.Zero()
        return ZExpr(op=op)


# ---------------------------------------------------------------------------
# _expr() — the constructor of constants
# ---------------------------------------------------------------------------


class _Even:
    """The value `Even`: the initial value of an event, which has happened an even number
    of times, the constant of each event, written by the operation `reactor.event.Even`
    of its sort."""

    def __repr__(self) -> str:
        return "Even"


Even = _Even()


def _expr(value) -> Expr:
    """The constant `value` with no sibling to take its sort from: a member of an
    enumeration, which carries its sort, or booleans, of the shape of `value`. A number
    needs its sort, by `num()` or `word()`."""
    if isinstance(value, _en.Member):
        return NExpr._literal(value, None)
    if _matrix(value).dtype == torch.bool:
        return BExpr._literal(value)
    raise TypeError(f"a number needs its sort: build it by num() or word(); got {value!r}")


@overload
def num(value: torch.Tensor | float | list, *, over: Literal["R"]) -> "RExpr": ...
@overload
def num(value: torch.Tensor | float | list, *, over: Literal["Z"]) -> "IExpr": ...
def num(value: torch.Tensor | float | list, *, over: Literal["R", "Z"]) -> "MExpr":
    """The constant `value` over the reals, if `over` is 'R', or over the integers, if
    `over` is 'Z', of the shape of `value`."""
    t = _matrix(value)
    if over == "R":
        return RExpr._literal(t, Real(list(t.shape)))
    if over == "Z":
        return IExpr._literal(t, Int(list(t.shape)))
    raise ValueError(f"over is 'R' or 'Z'; got {over!r}")


def word(value, width, *, signed) -> "WExpr":
    """The constant `value` of words of `width` bits, of the shape of `value`, signed or
    not: a word sort does not tell."""
    t = _matrix(value)
    sort = Word(width, list(t.shape))
    return SExpr._literal(t, sort) if signed else UExpr._literal(t, sort)


# ---------------------------------------------------------------------------
# Non-operator ops
# ---------------------------------------------------------------------------


def ite(cond: "BExpr", a, b) -> Expr:
    # a raw branch takes the class and sort of the other; with no other, its own: booleans
    # are of their shape, and a member carries its enumeration
    if not isinstance(a, Expr):
        a = b._coerce(a) if isinstance(b, Expr) else _expr(a)
    return a._ifelse(cond, b)


def relu(e: Expr) -> Expr:
    """`e` where positive, else 0, entrywise."""
    return e._relu()


def argmax(e: Expr) -> Expr:
    """The index of a maximal entry, as a [1, 1] matrix of the operand's sort."""
    return e._argmax()


def sqrt(e: Expr) -> Expr:
    """The square root of `e`, pointwise."""
    return e._sqrt()


def atan2(y: Expr, x) -> Expr:
    """The angle of the point `(x, y)`, in `(-π, π]`, pointwise."""
    return y._atan2(x)


def sin(e: Expr) -> Expr:
    """The sine of `e`, pointwise."""
    return e._sin()


def cos(e: Expr) -> Expr:
    """The cosine of `e`, pointwise."""
    return e._cos()


def tan(e: Expr) -> Expr:
    """The tangent of `e`, pointwise."""
    return e._tan()


def asin(e: Expr) -> Expr:
    """The arcsine of `e`, pointwise."""
    return e._asin()


def acos(e: Expr) -> Expr:
    """The arccosine of `e`, pointwise."""
    return e._acos()


def atan(e: Expr) -> Expr:
    """The arctangent of `e`, pointwise."""
    return e._atan()


def exp(e: Expr) -> Expr:
    """The exponential of `e`, pointwise."""
    return e._exp()


def log(e: Expr) -> Expr:
    """The natural logarithm of `e`, pointwise."""
    return e._log()


def bernoulli(p) -> "BExpr":
    """Draw an independent Bernoulli sample for each entry of `p`.

    Returns a boolean matrix with the same shape as `p`. Each entry
    is an independent boolean outcome that is true with the probability
    given by the corresponding entry of `p`."""
    if not isinstance(p, Expr):
        p = RExpr._literal(p)
    if not isinstance(p, RExpr):
        raise TypeError(f"bernoulli() needs a Real operand, got {p!r}")
    op = _rd.Bernoulli(p.dtype)
    return BExpr(op=op, args=(p,))


def exponential(rate) -> "RExpr":
    """Draw an independent exponential sample for each entry of `rate`.

    Returns a real matrix with the same shape as `rate`. Each entry is
    a random waiting time until the next independent event, when events
    happen at a mean waiting time of the corresponding ``1 / rate``."""
    if not isinstance(rate, Expr):
        rate = RExpr._literal(rate)
    if not isinstance(rate, RExpr):
        raise TypeError(f"exponential() needs a Real operand, got {rate!r}")
    op = _rd.Exponential(rate.dtype)
    return RExpr(op=op, args=(rate,))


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
        mean = std._coerce(mean) if isinstance(std, Expr) else RExpr._literal(mean)
    if not isinstance(std, Expr):
        std = mean._coerce(std)
    if mean.shape != std.shape:
        raise TypeError(
            f"normal() needs a mean and a standard deviation of the same shape, "
            f"got {mean.shape} and {std.shape}"
        )
    op = _rd.Normal([mean.dtype, std.dtype])
    return RExpr(op=op, args=(mean, std))


def poisson(rate) -> "IExpr":
    """Draw an independent Poisson sample for each entry of `rate`.

    Returns an integer matrix with the same shape as `rate`. Each entry is a random
    number of independent events in a time interval, when events happen at an average
    rate per interval given by the corresponding entry of `rate`."""
    if not isinstance(rate, Expr):
        rate = RExpr._literal(rate)
    if not isinstance(rate, RExpr):
        raise TypeError(f"poisson() needs a Real operand, got {rate!r}")
    op = _rd.Poisson(rate.dtype)
    return IExpr(op=op, args=(rate,))


def categorical(sort, probs=None) -> "NExpr":
    """Draw a member of the enumeration `sort`, each with its own probability.

    `probs` holds one real scalar per member of `sort`, in the order of their declaration,
    an expression or a raw number; when it is not given, each member has the same
    probability, `1 / len(sort)`. The member it draws is the value of the returned
    expression."""
    if probs is None:
        probs = [1 / len(sort)] * len(sort)
    probs = [p if isinstance(p, Expr) else RExpr._literal(p) for p in probs]
    if len(probs) != len(sort):
        raise TypeError(f"categorical() needs {len(sort)} probabilities, one per member, got {len(probs)}")
    for p in probs:
        if not isinstance(p, RExpr) or p.shape != [1, 1]:
            raise TypeError(f"categorical() needs Real scalar probabilities, got {p!r}")
    op = _rd.Categorical(sort)
    return NExpr(op=op, args=probs)
