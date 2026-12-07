"""Type stubs for `reactor.zero`, a namespace of the native extension `reactor.reactor`.

It holds the singleton sort `Real0`, the trivial tangent of the discrete sorts, shared
by all theories, and the operation `Zero`, writing its only value.

The stubs follow the classes `python/src/lib.rs` registers, as the `theory` crate
defines them, and are maintained by hand with them. A nested namespace, which a stub
file cannot declare as a module, is declared as a class holding its classes: its
classes are reached, imported, matched and checked as at runtime.
"""

from typing import ClassVar, Self, final

@final
class Real0:
    """`ℝ⁰`, the zero vector space, with exactly one value: the trivial tangent
    of the discrete sorts. Its own tangent is itself. Not a
    `Real` of degree 0.

    Python finds it in the namespace `zero`, as `zero.Real0`, with
    `Zero`, the operation writing its only value.
    """

    __hash__: ClassVar[None]

    def __new__(cls) -> Self: ...
    def tangent(self) -> Real0:
        """The tangent sort `T(self)`: itself."""
        ...

@final
class Zero:
    """Writes the only value of the sort `Real0`, reading nothing: the
    rate of change of a value that does not change.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("cod",)

    def __new__(cls) -> Self: ...
    @property
    def dom(self) -> tuple[()]: ...
    @property
    def cod(self) -> tuple[Real0]: ...
