"""``reactor.sugar``: author a reactive Module by subclassing (à la ``torch.nn.Module``).

Subclass ``sugar.Module``, pass the ``ctrl`` (and optional ``extl``)
variables — each a ``reactor.Var``, made by ``Int``, ``Real``, ``Bool``, ``Signed``,
``Unsigned``, ``Variant`` (of an ``Enum``) or ``Event`` — and override any of ``init`` /
``update`` / ``delay``.
**Instantiating the subclass *is* a base Module** — the methods run symbolically and the
module is built in the constructor:

    from reactor.sugar import Module, Int

    class Counter(Module):
        def init(self):         return 0
        def update(self, x):    return x + 1

    x = Int()                   # a [1, 1] integer variable
    m = Counter(ctrl=(x,))      # a closed sequential base Module

The methods receive the variables **unpacked, as positional parameters**: ``init`` takes
the ``extl`` variables, ``update`` and ``delay`` take ``ctrl`` followed by ``extl`` (all
of them — arities are checked). A parameter is an expression of the variable, made for
the module and not the variable itself, which reads as the variable's latched value;
``X(v)`` is its next and ``d(v)`` its derivative expression. Each method returns a tuple
aligned with ``ctrl`` (a single value for a single variable): entry *i* drives
``ctrl[i]``'s next wire (``init`` / ``update``) or its derivative wire (``delay``); a
discrete variable's derivative is ``0``, the only value of its sort Real0. An event has
one constant, ``Even``, its initial value: it has happened an even number of times; only
``init`` returns it.

Every variable is read, and a variable of ``extl`` is **awaited** when a method uses its
``X(v)`` or ``d(v)``: the atom reads it in the same round. ``init`` reads no latched value,
only the awaited ones: it uses ``X(v)``, and a latched value there is an error.

The **combination of overridden methods selects the module kind**, mirroring the base
constructors: ``init``+``update`` is sequential, ``init``+``delay`` differential, all
three hybrid, ``update`` alone jump, ``update``+``delay`` uninitialized, ``delay`` alone
flow, ``init`` alone constant, and none hold. For example, an open hybrid clock:

    class Clock(Module):
        def init(self, t):        return 0.0
        def update(self, x, t):   return ite(X(t) == 1.0, 0.0, x)   # discrete reset, awaiting t
        def delay(self, x, t):    return 1.0 * d(t)                 # continuous drift

    x, t = Real(), Real()
    m = Clock(ctrl=(x,), extl=(t,))

``ctrl`` and ``extl`` must be **ordered tuples**: their order is meaningful — it
determines how the variables bind to the positional parameters of ``init`` / ``update``
/ ``delay`` and how the returned values align with ``ctrl``. ``hide`` is only tested
for membership, so it can be any collection — preferably a ``set``. ``extl`` variables
are external inputs: declared but not driven here, so a module with ``extl`` is open;
``prvt`` hides the given variables in the built module (partially observable).

Config comes from **constructor kwargs** (``ctrl=``, ``extl=``, ``hide=``).
Two base-class constraints force this (both flagged for design review):
  * it cannot flow through ``super().__init__`` — the base Module is a frozen pyo3 class
    whose constructor runs at ``__new__`` (before any ``__init__``), so this builds there;
    and
  * config *class attributes* named ``ctrl``/``extl`` would shadow the base Module's own
    ``ctrl``/``extl`` getters, so those names can't be reused declaratively.
"""

from .expr import ite, num, word, relu, argmax, bernoulli, exponential, normal, poisson, categorical, Havoc, Even
from .var import Int, Real, Bool, Signed, Unsigned, Variant, Event, X, d
from .module import Module
# the enumerations, the sorts of the variables `Variant(e)`, whose members are its attributes
from ..enum import Enum

__all__ = [
    "Module", "Int", "Real", "Bool", "Signed", "Unsigned", "Variant", "Event", "Enum", "X", "d",
    "ite", "num", "word", "relu", "argmax", "bernoulli", "exponential", "normal", "poisson", "categorical", "Havoc", "Even",
]
