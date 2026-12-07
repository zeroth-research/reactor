"""Type stubs for `reactor.int`, a namespace of the native extension `reactor.reactor`.

It holds the sort `Int` of the theory of integer matrices and its operations, and the
namespace `broadcast`, the choice of whole matrices by a scalar condition.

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
class Int:
    """The sort of integer matrices with the given `[rows, cols]` shape."""

    __hash__: ClassVar[None]
    __match_args__ = ("shape",)

    def __new__(cls, shape: Sequence[int]) -> Self:
        """Integer matrices of the given shape. Fails unless the shape has at least one
        row and one column."""
        ...

    @property
    def shape(self) -> list[int]: ...
    def tangent(self) -> Real0:
        """The tangent sort `T(self)`: the singleton `Real0`, as integers are discrete."""
        ...

@final
class Num:
    """A constant integer matrix: a `torch.Tensor` of integer elements."""

    __match_args__ = ("tensor", "cod")

    def __new__(cls, tensor: torch.Tensor, /, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Int]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class Scale:
    """The pointwise product `x ↦ C ⊙ x` with a constant integer matrix `C`: a
    `torch.Tensor` of integer elements.
    """

    __match_args__ = ("tensor", "dom", "cod")

    def __new__(
        cls,
        tensor: torch.Tensor,
        /,
        dom: Int | None = None,
        cod: Int | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class Linear:
    """The linear map `x ↦ A·x` of integer matrices: `A` a torch tensor of
    integer elements, held with the sort the map reads, as `A` does not
    determine its columns.
    """

    __match_args__ = ("a", "dom", "cod")

    def __new__(
        cls,
        a: torch.Tensor,
        /,
        dom: Int | None = None,
        cod: Int | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...
    @property
    def a(self) -> torch.Tensor: ...

@final
class Affine:
    """The affine map `x ↦ A·x + B` of integer matrices: torch tensors of
    integer elements.
    """

    __match_args__ = ("a", "b", "dom", "cod")

    def __new__(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        /,
        dom: Int | None = None,
        cod: Int | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...
    @property
    def a(self) -> torch.Tensor: ...
    @property
    def b(self) -> torch.Tensor: ...

@final
class Add:
    """Pointwise addition `x + y` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Sub:
    """Pointwise subtraction `x - y` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Mul:
    """Pointwise multiplication `x ⊙ y` of `[m, n]` matrices: the Hadamard
    product, not the matrix product `MatMul`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Div:
    """Pointwise Euclidean division `x div y` of `[m, n]` matrices: the
    quotient `q` such that `x = q·y + r` with `0 ≤ r < |y|`. It rounds down
    for positive `y` and up for negative `y`, unlike Rust's `/`, which
    rounds towards zero. As in SMT-LIB2, `x div 0` is unspecified.

    SMT-LIB2: `(div x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Mod:
    """Pointwise Euclidean remainder `x mod y` of `[m, n]` matrices: the `r`
    such that `x = (x div y)·y + r` with `0 ≤ r < |y|`, so never negative,
    unlike Rust's `%`. As in SMT-LIB2, `x mod 0` is unspecified.

    SMT-LIB2: `(mod x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class ReLU:
    """The rectified-linear map `x ↦ max(x, 0)`, applied pointwise to
    `[m, n]` matrices.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Int, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Neg:
    """Pointwise negation `x ↦ -x` of `[m, n]` matrices.

    SMT-LIB2: `(- x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Int, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Abs:
    """Pointwise absolute value `x ↦ |x|` of `[m, n]` matrices.

    SMT-LIB2: `(abs x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Int, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Argmax:
    """The index of a maximal entry of an `[m, n]` integer matrix, counting its
    entries row by row, written as a `[1, 1]` matrix of the same sort.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Int, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Min:
    """Pointwise minimum `min(x, y)` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Max:
    """Pointwise maximum `max(x, y)` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Transpose:
    """Transposition `xᵀ` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Int, cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class MatMul:
    """The matrix product `x·y` of an `[m, n]` matrix `x` and an `[n, k]`
    matrix `y`, with the shapes given as `MatMul([[m, n], [n, k]])`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Lt:
    """Pointwise comparison `x < y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(< x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ite:
    """Pointwise choice `if c then x else y` between `[m, n]` integer matrices `x` and `y`,
    by the boolean matrix `c`, read first.

    SMT-LIB2: `(ite c x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool | Int], cod: Int | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Int, Int]: ...
    @property
    def cod(self) -> tuple[Int]: ...

@final
class Le:
    """Pointwise comparison `x ≤ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(<= x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Gt:
    """Pointwise comparison `x > y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(> x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ge:
    """Pointwise comparison `x ≥ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(>= x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Eq:
    """Pointwise comparison `x = y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(= x y)`, of the Core theory.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ne:
    """Pointwise comparison `x ≠ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(distinct x y)`, of the Core theory.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Int], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Int, Int]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class broadcast:
    """The namespace `reactor.int.broadcast`: the choice of whole integer matrices by a
    scalar condition.
    """

    @final
    class Ite:
        """Choice `if c then x else y` between whole `[m, n]` integer matrices `x` and
        `y`, by the scalar boolean `c`, of the shape `[1, 1]`, read first: the
        pointwise `int.Ite` by `c` broadcast to `[m, n]`.

        SMT-LIB2: `(ite c x y)`, by the only entry of `c`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Bool | Int], cod: Int | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Bool, Int, Int]: ...
        @property
        def cod(self) -> tuple[Int]: ...
