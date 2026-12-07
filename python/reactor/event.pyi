"""Type stubs for `reactor.event`, a namespace of the native extension `reactor.reactor`.

It holds the sort `Event`, each a new sort of its own, and the operation `Xor`, the
difference of two values of an event and its shift by a boolean.

The stubs follow the classes `python/src/lib.rs` registers, as the `theory` crate
defines them, and are maintained by hand with them. A nested namespace, which a stub
file cannot declare as a module, is declared as a class holding its classes: its
classes are reached, imported, matched and checked as at runtime.
"""

from collections.abc import Sequence
from typing import ClassVar, Self, final

from .bool import Bool
from .zero import Real0

@final
class Event:
    """The sort of an event: a value that, as a boolean, flips when the event
    happens. Each event is its own sort, of a process-unique identity: two
    events are equal exactly when they are the same event, or its copies.
    """

    __match_args__ = ()

    def __new__(cls) -> Self:
        """A new event, of a fresh identity: a sort no other event has."""
        ...

    def tangent(self) -> Real0:
        """The tangent sort `T(self)`: the singleton `Real0`, as events are discrete."""
        ...

@final
class Xor:
    """The exclusive or `x ⊕ y` of a value of an event with a value of the same
    event, writing their difference, a `Bool` of the shape `[1, 1]`, or with
    such a boolean, in either order, writing the event shifted by it.

    SMT-LIB2: `(xor x y)`.
    """

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(
        cls,
        dom: Sequence[Event | Bool],
        cod: Event | Bool | None = None,
    ) -> Self: ...
    @property
    def dom(self) -> tuple[Event | Bool, Event | Bool]: ...
    @property
    def cod(self) -> tuple[Event | Bool]: ...
