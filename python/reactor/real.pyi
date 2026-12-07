"""Type stubs for `reactor.real`, a namespace of the native extension `reactor.reactor`.

It holds the sort `Real` of the theory of real matrices and its operations, and the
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

@final
class Real:
    """The sort of real matrices with the given `[rows, cols]` shape, graded by
    their `degree`: values of degree `d` are `d`-th order rates of change,
    and plain reals have degree 0.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("shape",)

    def __new__(cls, shape: Sequence[int]) -> Self:
        """Plain real matrices of the given shape, of degree 0; those of a higher degree
        are their tangents, `T(Real(shape))`. Fails unless the shape has at least one
        row and one column."""
        ...

    @property
    def shape(self) -> list[int]: ...
    @property
    def degree(self) -> int: ...
    def tangent(self) -> Real:
        """The tangent sort `T(self)`: the sort of the rate of change of its values."""
        ...

@final
class Num:
    """A constant real matrix: a `torch.Tensor` of floating-point or integer
    elements, kept as given, since integers are reals too.
    """

    __match_args__ = ("tensor", "cod")

    def __new__(cls, tensor: torch.Tensor, /, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Real]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class Scale:
    """The pointwise product `x ↦ C ⊙ x` with a constant real matrix `C`: a
    `torch.Tensor` of floating-point elements.
    """

    __match_args__ = ("tensor", "dom", "cod")

    def __new__(
        cls,
        tensor: torch.Tensor,
        /,
        dom: Real | None = None,
        cod: Real | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class Linear:
    """The linear map `x ↦ A·x` of real matrices: `A` a torch tensor of
    floating-point elements, held with the sort the map reads, as `A` does not
    determine its columns.
    """

    __match_args__ = ("a", "dom", "cod")

    def __new__(
        cls,
        a: torch.Tensor,
        /,
        dom: Real | None = None,
        cod: Real | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...
    @property
    def a(self) -> torch.Tensor: ...

@final
class Affine:
    """The affine map `x ↦ A·x + B` of real matrices: torch tensors of
    floating-point elements.
    """

    __match_args__ = ("a", "b", "dom", "cod")

    def __new__(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        /,
        dom: Real | None = None,
        cod: Real | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...
    @property
    def a(self) -> torch.Tensor: ...
    @property
    def b(self) -> torch.Tensor: ...

@final
class Add:
    """Pointwise addition `x + y` of `[m, n]` matrices, of the same degree,
    which the sum keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Sub:
    """Pointwise subtraction `x - y` of `[m, n]` matrices, of the same degree,
    which the difference keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Mul:
    """Pointwise multiplication `x ⊙ y` of `[m, n]` matrices: the Hadamard
    product, not the matrix product `MatMul`. The degrees of the factors
    add up: the product of a rate of change by a plain real is a rate of
    change, and that of two rates of change is of degree 2.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Div:
    """Pointwise division `x / y` of `[m, n]` matrices: the Hadamard division
    `x ⊘ y`. As in SMT-LIB2, `x / 0` is unspecified.

    SMT-LIB2: `(/ x y)`.

    The degree of the divisor is taken off that of the dividend: dividing a
    rate of change by a plain real is a rate of change, while dividing by a
    rate of change of a higher degree than the dividend is not defined, as
    degrees are not negative.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class ReLU:
    """The rectified-linear map `x ↦ max(x, 0)`, applied pointwise to
    `[m, n]` matrices.

    Of a degree, which the map keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Real, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Abs:
    """Pointwise absolute value `x ↦ |x|` of `[m, n]` matrices. SMT-LIB2's
    `Reals` has no `abs`, unlike `Ints`; it is `(ite (>= x 0) x (- x))`.

    Of a degree, which the absolute value keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Real, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Neg:
    """Pointwise negation `x ↦ -x` of `[m, n]` matrices, of a degree which
    the negation keeps.

    SMT-LIB2: `(- x)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Real, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Zero:
    """The zero `[m, n]` matrix of a degree, reading nothing: of degree 1, the
    rate of change of a real matrix that does not change.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("cod",)

    def __new__(cls, cod: Real) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Argmax:
    """The index of a maximal entry of an `[m, n]` real matrix, counting its
    entries row by row, written as a `[1, 1]` matrix of the same sort.

    Of an operand of any degree: the index it writes is of degree 0.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Real, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Min:
    """Pointwise minimum `min(x, y)` of `[m, n]` matrices.

    Of operands of the same degree, which the minimum keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Max:
    """Pointwise maximum `max(x, y)` of `[m, n]` matrices.

    Of operands of the same degree, which the maximum keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Transpose:
    """Transposition `xᵀ` of `[m, n]` matrices.

    Of a degree, which the transposition keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Real, cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class MatMul:
    """The matrix product `x·y` of an `[m, n]` matrix `x` and an `[n, k]`
    matrix `y`, with the shapes given as `MatMul([[m, n], [n, k]])`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Lt:
    """Pointwise comparison `x < y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(< x y)`.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ite:
    """Pointwise choice `if c then x else y` between `[m, n]` real matrices `x` and `y`,
    by the boolean matrix `c`, read first.

    SMT-LIB2: `(ite c x y)`.

    Of branches of the same degree, which the choice keeps.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool | Real], cod: Real | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Real, Real]: ...
    @property
    def cod(self) -> tuple[Real]: ...

@final
class Le:
    """Pointwise comparison `x ≤ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(<= x y)`.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Gt:
    """Pointwise comparison `x > y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(> x y)`.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ge:
    """Pointwise comparison `x ≥ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(>= x y)`.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Eq:
    """Pointwise comparison `x = y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(= x y)`, of the Core theory.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ne:
    """Pointwise comparison `x ≠ y` of `[m, n]` matrices, writing an `[m, n]`
    boolean matrix.

    SMT-LIB2: `(distinct x y)`, of the Core theory.

    Of operands of the same degree.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Real], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Real, Real]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class broadcast:
    """The namespace `reactor.real.broadcast`: the choice of whole real matrices by a
    scalar condition.
    """

    @final
    class Ite:
        """Choice `if c then x else y` between whole `[m, n]` real matrices `x` and
        `y`, by the scalar boolean `c`, of the shape `[1, 1]`, read first: the
        pointwise `real.Ite` by `c` broadcast to `[m, n]`.

        SMT-LIB2: `(ite c x y)`, by the only entry of `c`.

        Of branches of the same degree, which the choice keeps.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(
            cls,
            dom: Sequence[Bool | Real],
            cod: Real | None = None,
        ) -> Self: ...
        @property
        def dom(self) -> tuple[Bool, Real, Real]: ...
        @property
        def cod(self) -> tuple[Real]: ...
