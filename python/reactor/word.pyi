"""Type stubs for `reactor.word`, a namespace of the native extension `reactor.reactor`.

It holds the sort `Word` of the theory of matrices of fixed-width bit-vectors and its
operations, and the namespaces `signed` and `unsigned`, of the operations that read
words as signed or unsigned numbers, and `broadcast`, the choice of whole matrices by
a scalar condition.

The stubs follow the classes `python/src/lib.rs` registers, as the `theory` crate
defines them, and are maintained by hand with them. A nested namespace, which a stub
file cannot declare as a module, is declared as a class holding its classes: its
classes are reached, imported, matched and checked as at runtime.
"""

from collections.abc import Sequence
from typing import ClassVar, Self, final

import torch

from .bool import Bool
from .zero import Real0

@final
class Word:
    """The sort of matrices of `width`-bit words with the given `[rows, cols]`
    shape: entrywise, the SMT-LIB2 sort `(_ BitVec width)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("width", "shape")

    def __new__(cls, width: int, shape: Sequence[int]) -> Self:
        """Matrices of the given shape of `width`-bit words. Fails unless the width and
        the numbers of rows and columns are positive."""
        ...

    @property
    def width(self) -> int: ...
    @property
    def shape(self) -> list[int]: ...
    def tangent(self) -> Real0:
        """The tangent sort `T(self)`: the singleton `Real0`, as words are discrete."""
        ...

@final
class Num:
    """A constant matrix of bit-vectors of a width: a `torch.Tensor` of
    integer elements, each holding a bit-vector in its low bits.
    """

    __match_args__ = ("tensor", "cod")

    def __new__(cls, tensor: torch.Tensor, /, cod: Word) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Word]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class Concat:
    """Pointwise concatenation `x ++ y` of a `u`-bit word `x`, the high bits
    of the result, and a `v`-bit word `y`, its low bits, as
    `Concat([u, v], [m, n])`; the result has `u + v` bits.

    SMT-LIB2: `(concat x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Extract:
    """Pointwise extraction of the bits `i` down to `j`, both included, from
    `width`-bit words, as `Extract(i, j, width, [m, n])`; it requires
    `j ≤ i < width`, and the result has `i - j + 1` bits.

    SMT-LIB2: `((_ extract i j) x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("i", "j", "dom", "cod")

    def __new__(cls, i: int, j: int, /, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...
    @property
    def i(self) -> int: ...
    @property
    def j(self) -> int: ...

@final
class Repeat:
    """Pointwise concatenation of `i ≥ 1` copies of `width`-bit words, as
    `Repeat(i, width, [m, n])`; the result has `i·width` bits.

    SMT-LIB2: `((_ repeat i) x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("i", "dom", "cod")

    def __new__(cls, i: int, /, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...
    @property
    def i(self) -> int: ...

@final
class Not:
    """Pointwise bitwise negation `!x`, as `Not(width, [m, n])`.

    SMT-LIB2: `(bvnot x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class And:
    """Pointwise bitwise conjunction `x & y`, as `And(width, [m, n])`.

    SMT-LIB2: `(bvand x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Or:
    """Pointwise bitwise disjunction `x | y`, as `Or(width, [m, n])`.

    SMT-LIB2: `(bvor x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Xor:
    """Pointwise bitwise exclusive disjunction `x ^ y`, as `Xor(width, [m, n])`.

    SMT-LIB2: `(bvxor x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Nand:
    """Pointwise bitwise negated conjunction `!(x & y)`, as `Nand(width, [m, n])`.

    SMT-LIB2: `(bvnand x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Nor:
    """Pointwise bitwise negated disjunction `!(x | y)`, as `Nor(width, [m, n])`.

    SMT-LIB2: `(bvnor x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Xnor:
    """Pointwise bitwise negated exclusive disjunction `!(x ^ y)`, as
    `Xnor(width, [m, n])`.

    SMT-LIB2: `(bvxnor x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Neg:
    """Pointwise two's-complement negation `-x`, modulo `2^width`, as
    `Neg(width, [m, n])`; the minimum signed word is its own negation.

    SMT-LIB2: `(bvneg x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Ite:
    """Pointwise choice `if c then x else y` between `[m, n]` matrices of `width`-bit
    words `x` and `y`, by the boolean matrix `c`, read first, as `Ite(width, [m, n])`.

    SMT-LIB2: `(ite c x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool | Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Add:
    """Pointwise addition `x + y`, modulo `2^width`, as `Add(width, [m, n])`.

    SMT-LIB2: `(bvadd x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Sub:
    """Pointwise subtraction `x - y`, modulo `2^width`, as `Sub(width, [m, n])`.

    SMT-LIB2: `(bvsub x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Mul:
    """Pointwise multiplication `x * y`, modulo `2^width`, as `Mul(width, [m, n])`.

    SMT-LIB2: `(bvmul x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class Shl:
    """Pointwise left shift `x << y`, filling with zeros, as `Shl(width, [m, n])`.

    SMT-LIB2: `(bvshl x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...

@final
class RotateLeft:
    """Pointwise rotation left by a constant `i` bits, as
    `RotateLeft(i, width, [m, n])`.

    SMT-LIB2: `((_ rotate_left i) x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("i", "dom", "cod")

    def __new__(cls, i: int, /, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...
    @property
    def i(self) -> int: ...

@final
class RotateRight:
    """Pointwise rotation right by a constant `i` bits, as
    `RotateRight(i, width, [m, n])`.

    SMT-LIB2: `((_ rotate_right i) x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("i", "dom", "cod")

    def __new__(cls, i: int, /, dom: Word, cod: Word | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word]: ...
    @property
    def cod(self) -> tuple[Word]: ...
    @property
    def i(self) -> int: ...

@final
class Eq:
    """Pointwise equality `x = y` of `width`-bit words, as `Eq(width, [m, n])`.

    SMT-LIB2: `(= x y)`, of the Core theory.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ne:
    """Pointwise disequality `x ≠ y` of `width`-bit words, as `Ne(width, [m, n])`.

    SMT-LIB2: `(distinct x y)`, of the Core theory.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Word, Word]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class signed:
    """The namespace `reactor.word.signed`: the operations reading words as signed
    numbers, in two's complement.
    """

    @final
    class Div:
        """Pointwise division `x / y`, rounding towards zero, as `Div(width, [m, n])`;
        the minimum word divided by `-1` is itself, and `x / 0` is `1` if `x`
        is negative and `-1` otherwise.

        SMT-LIB2: `(bvsdiv x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Abs:
        """Pointwise absolute value of `width`-bit words read in two's complement, as
        `Abs(width, [m, n])`: `Ite(x < 0, -x, x)`, so the minimum word is its own
        absolute value.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Word, cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Rem:
        """Pointwise remainder `x % y`, with the sign of `x`, as `Rem(width, [m, n])`;
        `x % 0 = x`.

        SMT-LIB2: `(bvsrem x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Mod:
        """Pointwise modulo `x mod y`, with the sign of `y`, as `Mod(width, [m, n])`;
        `x mod 0 = x`.

        SMT-LIB2: `(bvsmod x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Shr:
        """Pointwise arithmetic right shift `x >> y`, filling with the sign bit,
        as `Shr(width, [m, n])`.

        SMT-LIB2: `(bvashr x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Extend:
        """Pointwise extension of `width`-bit words by `i` copies of the sign bit,
        as `Extend(i, width, [m, n])`.

        SMT-LIB2: `((_ sign_extend i) x)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("i", "dom", "cod")

        def __new__(cls, i: int, /, dom: Word, cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...
        @property
        def i(self) -> int: ...

    @final
    class Lt:
        """Pointwise signed comparison `x < y`, as `Lt(width, [m, n])`.

        SMT-LIB2: `(bvslt x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Le:
        """Pointwise signed comparison `x ≤ y`, as `Le(width, [m, n])`.

        SMT-LIB2: `(bvsle x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Gt:
        """Pointwise signed comparison `x > y`, as `Gt(width, [m, n])`.

        SMT-LIB2: `(bvsgt x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Ge:
        """Pointwise signed comparison `x ≥ y`, as `Ge(width, [m, n])`.

        SMT-LIB2: `(bvsge x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

@final
class unsigned:
    """The namespace `reactor.word.unsigned`: the operations reading words as
    unsigned numbers.
    """

    @final
    class Div:
        """Pointwise division `x / y`, rounding down, as `Div(width, [m, n])`; `x / 0`
        is the word of all ones.

        SMT-LIB2: `(bvudiv x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Rem:
        """Pointwise remainder `x % y`, as `Rem(width, [m, n])`; `x % 0 = x`.

        SMT-LIB2: `(bvurem x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Shr:
        """Pointwise logical right shift `x >> y`, filling with zeros, as
        `Shr(width, [m, n])`.

        SMT-LIB2: `(bvlshr x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...

    @final
    class Extend:
        """Pointwise extension of `width`-bit words by `i` zero bits, as
        `Extend(i, width, [m, n])`.

        SMT-LIB2: `((_ zero_extend i) x)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("i", "dom", "cod")

        def __new__(cls, i: int, /, dom: Word, cod: Word | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...
        @property
        def i(self) -> int: ...

    @final
    class Lt:
        """Pointwise unsigned comparison `x < y`, as `Lt(width, [m, n])`.

        SMT-LIB2: `(bvult x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Le:
        """Pointwise unsigned comparison `x ≤ y`, as `Le(width, [m, n])`.

        SMT-LIB2: `(bvule x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Gt:
        """Pointwise unsigned comparison `x > y`, as `Gt(width, [m, n])`.

        SMT-LIB2: `(bvugt x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

    @final
    class Ge:
        """Pointwise unsigned comparison `x ≥ y`, as `Ge(width, [m, n])`.

        SMT-LIB2: `(bvuge x y)`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Word], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Word, Word]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

@final
class broadcast:
    """The namespace `reactor.word.broadcast`: the choice of whole matrices of words by
    a scalar condition.
    """

    @final
    class Ite:
        """Choice `if c then x else y` between whole `[m, n]` matrices of `width`-bit words `x` and
        `y`, by the scalar boolean `c`, of the shape `[1, 1]`, read first: the
        pointwise `word.Ite` by `c` broadcast to `[m, n]`.

        SMT-LIB2: `(ite c x y)`, by the only entry of `c`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(
            cls,
            dom: Sequence[Bool | Word],
            cod: Word | None = None,
        ) -> Self: ...
        @property
        def dom(self) -> tuple[Bool, Word, Word]: ...
        @property
        def cod(self) -> tuple[Word]: ...
