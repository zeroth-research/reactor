"""Stateless Term factories, one per numeric sort family.

``TermBuilder`` is the abstract base: it builds the terms shared by every numeric sort, the
structural ones and those on ``Bool`` values (``_rr.bool``), and raises
``TheoryError`` for the operations its numeric sort does not provide. Its subclasses,
``RealTermBuilder``, ``IntTermBuilder`` and ``WordTermBuilder``, provide the operations of
``reactor.real``, ``.int`` and ``.word``, sized by their operands' sort. Constants
are ``Bool`` for booleans, and otherwise of the builder's numeric sort, unless an output wire
gives their sort. ``builder_for`` makes the builder of a numeric sort family.
"""


import torch

from .reactor import Wire, Term, Var, Skip
from .real import Real
from .int import Int
from .bool import Bool
from .word import Word
from .zero import Real0
from . import real as _rl
from . import int as _ii
from . import bool as _bl
from . import word as _ww
from .word import signed as _ws
from .word import unsigned as _wu

__all__ = [
    "TheoryError",
    "TermBuilder",
    "RealTermBuilder",
    "IntTermBuilder",
    "WordTermBuilder",
    "builder_for",
]


def _wire(t) -> Wire:
    if isinstance(t, Term):
        return t.write[0]
    elif isinstance(t, list):
        return t[0]
    elif isinstance(t, Var):
        return t
    elif isinstance(t, Wire):
        return t
    else:
        raise TypeError(f'_wire() unexpected type(t)={type(t)}')


def _dtype(t) -> Real | Int | Bool | Word | Real0:
    return _wire(t).dtype


def _is_bool(t) -> bool:
    return isinstance(_dtype(t), Bool)


class TheoryError(Exception):
    """An operation that no theory provides."""


class TermBuilder:
    """Abstract base. Subclasses give the numeric sort, `number`, and its operations."""

    def number(self, shape: list) -> Real | Int | Word:
        """The numeric sort of the builder, of the given shape."""
        raise NotImplementedError

    # --- low-level helpers ---

    def _apply(self, op, *args, output_wire=None) -> Term:
        """The term of the operation `op` reading `args`, writing `output_wire`, or a wire
        of its codomain."""
        return Term(op, [output_wire] if output_wire else [Wire(s) for s in op.cod], [_wire(a) for a in args])

    def _unary(self, op, a) -> Term:
        """The term of the operation class `op`, built from the sort of `a`, its domain."""
        return self._apply(op(_dtype(a)), a)

    def _binary(self, op, a, b) -> Term:
        """The term of the operation class `op`, built from the sorts of `a` and `b`, its
        domain."""
        return self._apply(op([_dtype(a), _dtype(b)]), a, b)

    def _compare(self, op, a, b) -> Term:
        """The term of the comparison `op` of `a` and `b`, writing booleans of their shape."""
        return self._binary(op, a, b)

    def _ite(self, op, cond, a, b, output_wire) -> Term:
        op = op([_dtype(cond), _dtype(a), _dtype(b)])
        return self._apply(op, cond, a, b, output_wire=output_wire)

    def _unsupported(self, method):
        raise TheoryError(f"{method.__name__} is not supported by {type(self).__name__}")

    # --- structural ops ---

    def id_(self, src, output_wire=None) -> Term:
        w = output_wire or Wire(_dtype(src))
        return Term(Skip(_dtype(src)), [w], [_wire(src)])

    def linear(self, x, weight, bias = None) -> list:
        """Emit [Transpose-in, Linear, Transpose-out]. Last write[0] is the output wire."""
        x_wire = _wire(x)  # [1, in_features] row-major
        out_features = weight.shape[0]

        # the column `[in_features, 1]` that the transpose writes
        t_in = self.transpose(x_wire)
        input_col_wire = t_in.write[0]

        if bias is None or bias.numel() == 0:
            bias = torch.zeros(out_features, 1, dtype=weight.dtype)
        linear = self._linear(weight, bias.reshape(out_features, 1), input_col_wire.dtype)
        # the column `[out_features, 1]` that the affine map writes
        (cod,) = linear.cod
        linear_out_wire = Wire(cod)
        t_lin = Term(linear, [linear_out_wire], [input_col_wire])

        t_out = self.transpose(linear_out_wire)
        return [t_in, t_lin, t_out]

    def _linear(self, weight, bias, dom):
        """The operation `weight @ x + bias`, for constant `weight` and `bias`, reading
        `x` of the sort `dom`."""
        self._unsupported(self.linear)

    def linear_symbolic(self, x, out_features: int):
        # Linear carries its weight/bias as *constant* tensors in the op, so a Linear
        # with symbolic (wire) weights is not expressible.
        raise NotImplementedError(
            "symbolic Linear (wire weights) is not expressible: theory Linear takes constant A, B"
        )

    # --- ops on booleans, shared by every numeric sort ---

    def ite(self, cond, a, b, output_wire=None) -> Term:
        if _is_bool(a):
            return self._ite(_bl.Ite, cond, a, b, output_wire)
        self._unsupported(self.ite)

    def not_(self, a) -> Term:
        return self._unary(_bl.Not, a)

    def and_(self, a, b) -> Term:
        return self._binary(_bl.And, a, b)

    def or_(self, a, b) -> Term:
        return self._binary(_bl.Or, a, b)

    def xor_(self, a, b) -> Term:
        return self._binary(_bl.Xor, a, b)

    def eq(self, a, b) -> Term:
        if _is_bool(a):
            return self._compare(_bl.Eq, a, b)
        self._unsupported(self.eq)

    def ne(self, a, b) -> Term:
        if _is_bool(a):
            return self._compare(_bl.Ne, a, b)
        self._unsupported(self.ne)

    # --- numeric ops (abstract) ---

    def add(self, a, b) -> Term:
        self._unsupported(self.add)

    def sub(self, a, b) -> Term:
        self._unsupported(self.sub)

    def mul(self, a, b) -> Term:
        self._unsupported(self.mul)

    def div(self, a, b) -> Term:
        self._unsupported(self.div)

    def neg(self, a) -> Term:
        self._unsupported(self.neg)

    def abs_(self, a) -> Term:
        self._unsupported(self.abs_)

    def relu(self, a) -> Term:
        self._unsupported(self.relu)

    def argmax(self, a) -> Term:
        self._unsupported(self.argmax)

    def transpose(self, a) -> Term:
        self._unsupported(self.transpose)

    def matmul(self, a, b) -> Term:
        self._unsupported(self.matmul)

    def lt(self, a, b) -> Term:
        self._unsupported(self.lt)

    def le(self, a, b) -> Term:
        self._unsupported(self.le)

    def gt(self, a, b) -> Term:
        self._unsupported(self.gt)

    def ge(self, a, b) -> Term:
        self._unsupported(self.ge)

    def bit_select(self, a, high: int, low: int) -> Term:
        self._unsupported(self.bit_select)

    def extend(self, a, extra: int) -> Term:
        self._unsupported(self.extend)

    # --- constants ---

    def python_type_to_dtype(self, python_type: type, shape: list):
        if python_type is bool:
            return Bool(shape)
        return self.number(shape)

    def const_bool(self, value: bool, output_wire=None) -> Term:
        return self.const(torch.tensor([[bool(value)]], dtype=torch.bool), output_wire=output_wire)

    def const_for_value(self, value, output_wire=None) -> Term:
        return self.const(torch.tensor([value]), output_wire=output_wire)

    def const(self, tensor, output_wire=None) -> Term:
        """The constant `tensor`, writing `output_wire`, whose sort the constant checks, or a
        wire of the sort the constant takes from the tensor."""
        tensor = torch.atleast_2d(tensor)  # theory const ops require a 2-D initializer
        cod = output_wire.dtype if output_wire is not None else None
        if isinstance(cod, Bool) or (cod is None and tensor.dtype == torch.bool):
            op = _bl.Truth(tensor.to(torch.bool), cod)
        else:
            op = self._const(tensor, cod)
        return Term.constant(op, [output_wire] if output_wire else [Wire(s) for s in op.cod])

    def _const(self, tensor, cod):
        """The constant `tensor`, of the numeric sort `cod`, or of the one it takes from the
        tensor when `cod` is None."""
        self._unsupported(self.const)

    # --- ops that no theory provides ---

    def uninterpreted(self, name: str, sort: Real | Int | Bool | Word | Real0) -> Term:
        raise TheoryError(f"uninterpreted functions are not supported (`{name}`)")

    def sin(self, a) -> Term:
        raise TheoryError("sin is not supported by any theory")

    def cos(self, a) -> Term:
        raise TheoryError("cos is not supported by any theory")

    def tanh(self, a) -> Term:
        raise TheoryError("tanh is not supported by any theory")

    def pow(self, base, exponent) -> Term:
        raise TheoryError("** / pow is not supported by any theory")

    def stack(self, elements) -> Term:
        raise TheoryError("no theory provides Stack (list-valued state)")

    def tensor_get(self, base, index) -> Term:
        raise TheoryError("no theory provides TensorGet (indexing)")


class RealTermBuilder(TermBuilder):
    """Real numbers, with the operations of `reactor.real`."""

    def number(self, shape: list) -> Real:
        return Real(shape)

    def ite(self, cond, a, b, output_wire=None) -> Term:
        if _is_bool(a):
            return super().ite(cond, a, b, output_wire)
        return self._ite(_rl.Ite, cond, a, b, output_wire)

    def _degree(self, a, b) -> int:
        """The degree of both `a` and `b`, which their sum, difference, extremum or choice
        keeps, and which their comparison requires: reals of different degrees, rates of
        change of different orders, are not comparable."""
        p, q = _dtype(a).degree, _dtype(b).degree
        if p != q:
            raise TheoryError(f"cannot combine reals of degrees {p} and {q}")
        return p

    def _compare(self, op, a, b) -> Term:
        if isinstance(_dtype(a), Real):
            self._degree(a, b)
        return super()._compare(op, a, b)

    def _ite(self, op, cond, a, b, output_wire) -> Term:
        if isinstance(_dtype(a), Real):
            self._degree(a, b)
        return super()._ite(op, cond, a, b, output_wire)

    def add(self, a, b) -> Term:
        self._degree(a, b)
        return self._binary(_rl.Add, a, b)

    def sub(self, a, b) -> Term:
        self._degree(a, b)
        return self._binary(_rl.Sub, a, b)

    def mul(self, a, b) -> Term:
        # the degrees of the factors add up
        return self._binary(_rl.Mul, a, b)

    def div(self, a, b) -> Term:
        # the degree of the divisor is taken off that of the dividend, which it must not
        # exceed: a negative degree is not defined
        sa, sb = _dtype(a), _dtype(b)
        p, q = sa.degree, sb.degree
        if q > p:
            raise TheoryError(f"cannot divide a real of degree {p} by one of degree {q}")
        return self._binary(_rl.Div, a, b)

    def neg(self, a) -> Term:
        # the negation keeps the degree
        return self._unary(_rl.Neg, a)

    def abs_(self, a) -> Term:
        return self._unary(_rl.Abs, a)

    def relu(self, a) -> Term:
        return self._unary(_rl.ReLU, a)

    def argmax(self, a) -> Term:
        # the index is written as a plain [1, 1] real
        return self._unary(_rl.Argmax, a)

    def transpose(self, a) -> Term:
        return self._unary(_rl.Transpose, a)

    def matmul(self, a, b) -> Term:
        # the degrees of the factors add up, as for the pointwise product
        return self._binary(_rl.MatMul, a, b)

    def _linear(self, weight, bias, dom):
        return _rl.Affine(weight, bias, dom)

    def lt(self, a, b) -> Term:
        return self._compare(_rl.Lt, a, b)

    def le(self, a, b) -> Term:
        return self._compare(_rl.Le, a, b)

    def gt(self, a, b) -> Term:
        return self._compare(_rl.Gt, a, b)

    def ge(self, a, b) -> Term:
        return self._compare(_rl.Ge, a, b)

    def eq(self, a, b) -> Term:
        if _is_bool(a):
            return super().eq(a, b)
        return self._compare(_rl.Eq, a, b)

    def ne(self, a, b) -> Term:
        if _is_bool(a):
            return super().ne(a, b)
        return self._compare(_rl.Ne, a, b)

    def _const(self, tensor, cod):
        return _rl.Num(tensor.to(torch.float64), cod)


class IntTermBuilder(TermBuilder):
    """Integers, with the operations of `_rr.int`."""

    def number(self, shape: list) -> Int:
        return Int(shape)

    def ite(self, cond, a, b, output_wire=None) -> Term:
        if _is_bool(a):
            return super().ite(cond, a, b, output_wire)
        return self._ite(_ii.Ite, cond, a, b, output_wire)

    def add(self, a, b) -> Term:
        return self._binary(_ii.Add, a, b)

    def sub(self, a, b) -> Term:
        return self._binary(_ii.Sub, a, b)

    def mul(self, a, b) -> Term:
        return self._binary(_ii.Mul, a, b)

    def div(self, a, b) -> Term:
        return self._binary(_ii.Div, a, b)

    def neg(self, a) -> Term:
        return self._unary(_ii.Neg, a)

    def abs_(self, a) -> Term:
        return self._unary(_ii.Abs, a)

    def relu(self, a) -> Term:
        return self._unary(_ii.ReLU, a)

    def argmax(self, a) -> Term:
        # the index is written as a [1, 1] matrix of the operand's sort
        return self._unary(_ii.Argmax, a)

    def transpose(self, a) -> Term:
        return self._unary(_ii.Transpose, a)

    def matmul(self, a, b) -> Term:
        return self._binary(_ii.MatMul, a, b)

    def _linear(self, weight, bias, dom):
        return _ii.Affine(weight, bias, dom)

    def lt(self, a, b) -> Term:
        return self._compare(_ii.Lt, a, b)

    def le(self, a, b) -> Term:
        return self._compare(_ii.Le, a, b)

    def gt(self, a, b) -> Term:
        return self._compare(_ii.Gt, a, b)

    def ge(self, a, b) -> Term:
        return self._compare(_ii.Ge, a, b)

    def eq(self, a, b) -> Term:
        if _is_bool(a):
            return super().eq(a, b)
        return self._compare(_ii.Eq, a, b)

    def ne(self, a, b) -> Term:
        if _is_bool(a):
            return super().ne(a, b)
        return self._compare(_ii.Ne, a, b)

    def _const(self, tensor, cod):
        return _ii.Num(tensor.to(torch.int64), cod)


class WordTermBuilder(TermBuilder):
    """Words of `width` bits, with the operations of `reactor.word`, sized by the width of
    their operands too. Division and comparisons are unsigned, absolute values signed. On
    words, the logical operations are bitwise. The width is 64 by default, and at most
    64, the bits of the `int64` that stores the constants."""

    def __init__(self, width: int = 64):
        if width > 64:
            raise ValueError(f"the width of the words of a builder is at most 64, got {width}")
        self.width = width

    def number(self, shape: list) -> Word:
        return Word(self.width, shape)

    def ite(self, cond, a, b, output_wire=None) -> Term:
        if _is_bool(a):
            return super().ite(cond, a, b, output_wire)
        return self._ite(_ww.Ite, cond, a, b, output_wire)

    def not_(self, a) -> Term:
        return super().not_(a) if _is_bool(a) else self._unary(_ww.Not, a)

    def and_(self, a, b) -> Term:
        return super().and_(a, b) if _is_bool(a) else self._binary(_ww.And, a, b)

    def or_(self, a, b) -> Term:
        return super().or_(a, b) if _is_bool(a) else self._binary(_ww.Or, a, b)

    def xor_(self, a, b) -> Term:
        return super().xor_(a, b) if _is_bool(a) else self._binary(_ww.Xor, a, b)

    def add(self, a, b) -> Term:
        return self._binary(_ww.Add, a, b)

    def sub(self, a, b) -> Term:
        return self._binary(_ww.Sub, a, b)

    def mul(self, a, b) -> Term:
        return self._binary(_ww.Mul, a, b)

    def div(self, a, b) -> Term:
        return self._binary(_wu.Div, a, b)

    def neg(self, a) -> Term:
        return self._unary(_ww.Neg, a)

    def abs_(self, a) -> Term:
        return self._unary(_ws.Abs, a)

    def lt(self, a, b) -> Term:
        return self._compare(_wu.Lt, a, b)

    def le(self, a, b) -> Term:
        return self._compare(_wu.Le, a, b)

    def gt(self, a, b) -> Term:
        return self._compare(_wu.Gt, a, b)

    def ge(self, a, b) -> Term:
        return self._compare(_wu.Ge, a, b)

    def eq(self, a, b) -> Term:
        if _is_bool(a):
            return super().eq(a, b)
        return self._compare(_ww.Eq, a, b)

    def ne(self, a, b) -> Term:
        if _is_bool(a):
            return super().ne(a, b)
        return self._compare(_ww.Ne, a, b)

    def bit_select(self, a, high: int, low: int) -> Term:
        return self._apply(_ww.Extract(high, low, _dtype(a)), a)

    def extend(self, a, extra: int) -> Term:
        return self._apply(_wu.Extend(extra, _dtype(a)), a)

    def _const(self, tensor, cod):
        # the tensor does not tell the width of its words: without a codomain, they take
        # the width of the builder
        if cod is None:
            cod = self.number(list(tensor.shape))
        # the constant is stored as `int64`, which holds words of at most 64 bits
        w = cod.width
        if w > 64:
            raise ValueError(f"a word constant has at most 64 bits, got a codomain of {w}")
        # a number must fit in the width of its words, in their unsigned or their two's
        # complement reading, and in the `int64` that stores it: it is never cropped silently
        lo, hi = -(1 << (w - 1)), min(1 << w, 1 << 63)
        if not all(lo <= v < hi for v in tensor.flatten().tolist()):
            raise ValueError(f"a word constant must fit in {w} bits, got {tensor.tolist()}")
        return _ww.Num(tensor.to(torch.int64), cod)


def builder_for(number_sort=Real) -> TermBuilder:
    """The term builder of the numeric sort family `number_sort`: `Real` (the default),
    `Int`, or `Word` (of width 64)."""
    if number_sort is Real:
        return RealTermBuilder()
    if number_sort is Int:
        return IntTermBuilder()
    if number_sort is Word:
        return WordTermBuilder()
    raise ValueError(f"unknown numeric sort: {number_sort!r}; use Real, Int or Word")
