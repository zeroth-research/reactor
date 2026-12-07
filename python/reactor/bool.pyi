"""Type stubs for `reactor.bool`, a namespace of the native extension `reactor.reactor`.

It holds the sort `Bool` of the theory of boolean matrices and its operations, and the
namespaces `broadcast`, the choice of whole matrices by a scalar condition, and
`reduce`, the conjunction and disjunction of the entries along an axis.

The stubs follow the classes `python/src/lib.rs` registers, as the `theory` crate
defines them, and are maintained by hand with them. A nested namespace, which a stub
file cannot declare as a module, is declared as a class holding its classes: its
classes are reached, imported, matched and checked as at runtime.
"""

from collections.abc import Sequence
from typing import ClassVar, Self, final

import torch

from .zero import Real0

@final
class Bool:
    """The sort of boolean matrices with the given `[rows, cols]` shape."""

    __hash__: ClassVar[None]
    __match_args__ = ("shape",)

    def __new__(cls, shape: Sequence[int]) -> Self:
        """Boolean matrices of the given shape. Fails unless the shape has at least one
        row and one column."""
        ...

    @property
    def shape(self) -> list[int]: ...
    def tangent(self) -> Real0:
        """The tangent sort `T(self)`: the singleton `Real0`, as booleans are discrete."""
        ...

@final
class Truth:
    """A constant boolean matrix: a `torch.Tensor` of boolean elements."""

    __match_args__ = ("tensor", "cod")

    def __new__(cls, tensor: torch.Tensor, /, cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Bool]: ...
    @property
    def tensor(self) -> torch.Tensor: ...

@final
class And:
    """Pointwise conjunction `x ∧ y` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Or:
    """Pointwise disjunction `x ∨ y` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Xor:
    """Pointwise exclusive disjunction `x ⊕ y` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Not:
    """Pointwise negation `¬x` of `[m, n]` matrices."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Bool, cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Eq:
    """Pointwise equality `x = y` of `[m, n]` matrices: the negation of their
    exclusive disjunction.

    SMT-LIB2: `(= x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ne:
    """Pointwise disequality `x ≠ y` of `[m, n]` matrices: their exclusive
    disjunction.

    SMT-LIB2: `(distinct x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class Ite:
    """Pointwise choice `if c then x else y` between `[m, n]` boolean matrices
    `x` and `y`, by the boolean matrix `c`, read first.

    SMT-LIB2: `(ite c x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
    @property
    def dom(self) -> tuple[Bool, Bool, Bool]: ...
    @property
    def cod(self) -> tuple[Bool]: ...

@final
class broadcast:
    """The namespace `reactor.bool.broadcast`: the choice of whole boolean matrices by a
    scalar condition.
    """

    @final
    class Ite:
        """Choice `if c then x else y` between whole `[m, n]` boolean matrices `x` and
        `y`, by the scalar boolean `c`, of the shape `[1, 1]`, read first: the
        pointwise `bool.Ite` by `c` broadcast to `[m, n]`.

        SMT-LIB2: `(ite c x y)`, by the only entry of `c`.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("dom", "cod")

        def __new__(cls, dom: Sequence[Bool], cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Bool, Bool, Bool]: ...
        @property
        def cod(self) -> tuple[Bool]: ...

@final
class reduce:
    """The namespace `reactor.bool.reduce`: the conjunction and disjunction of the
    entries of a boolean matrix along an axis.
    """

    @final
    class And:
        """Conjunction of the entries of an `[m, n]` boolean matrix along `axis`:
        whether all of them hold, in each column along 0, writing a `[1, n]`
        matrix, and in each row along 1, writing an `[m, 1]` matrix.

        SMT-LIB2: `(and x₁ … xₖ)` of the entries reduced.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("axis", "dom", "cod")

        def __new__(cls, axis: int, dom: Bool, cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Bool]: ...
        @property
        def cod(self) -> tuple[Bool]: ...
        @property
        def axis(self) -> int: ...

    @final
    class Or:
        """Disjunction of the entries of an `[m, n]` boolean matrix along `axis`:
        whether any of them holds, in each column along 0, writing a `[1, n]`
        matrix, and in each row along 1, writing an `[m, 1]` matrix.

        SMT-LIB2: `(or x₁ … xₖ)` of the entries reduced.
        """

        __hash__: ClassVar[None]
        __match_args__ = ("axis", "dom", "cod")

        def __new__(cls, axis: int, dom: Bool, cod: Bool | None = None) -> Self: ...
        @property
        def dom(self) -> tuple[Bool]: ...
        @property
        def cod(self) -> tuple[Bool]: ...
        @property
        def axis(self) -> int: ...
