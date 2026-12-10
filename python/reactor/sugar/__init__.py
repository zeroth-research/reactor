"""``reactor.sugar``: author a reactive Module by subclassing (à la ``torch.nn.Module``).

Subclass ``sugar.Module``, pass the ``ctrl`` (and optional ``extl``)
variables — ``reactor.Var`` objects — and override any of ``init`` / ``update`` / ``delay``.
**Instantiating the subclass *is* a base Module** — the methods run symbolically and the
module is built in the constructor:

    from reactor import Var
    from reactor.int import Int
    from reactor.sugar import Module

    class Counter(Module):
        def init(self):         return 0
        def update(self, x):    return x + 1

    x = Var(Int([1, 1]))
    m = Counter(ctrl=(x,))      # a closed sequential base Module

The methods receive the variables **unpacked, as positional parameters**: ``init`` takes
the ``extl`` variables, ``update`` and ``delay`` take ``ctrl`` followed by ``extl`` (all
of them — arities are checked). A parameter reads as the variable's latched value;
``X(v)`` is its next and ``d(v)`` its derivative expression. Each method returns a tuple
aligned with ``ctrl`` (a single value for a single variable): entry *i* drives
``ctrl[i]``'s next wire (``init`` / ``update``) or its derivative wire (``delay``).

The **combination of overridden methods selects the module kind**, mirroring the base
constructors: ``init``+``update`` is sequential, ``init``+``delay`` differential, all
three hybrid, ``update`` alone jump, ``update``+``delay`` uninitialized, ``delay`` alone
flow, ``init`` alone constant, and none hold. For example, an open hybrid clock:

    class Clock(Module):
        def init(self, t):        return 0
        def update(self, x, t):   return ite(X(t) == 1, 0, x)   # discrete reset
        def delay(self, x, t):    return 1 * d(t)               # continuous drift

    x, t = Var(Real([1, 1])), Var(Real([1, 1]))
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

# Public authoring surface: `from reactor.sugar import Module, expr, X, d, ite, cast, ...`
from .expr import expr, cast, ite, relu, argmax, recv, bernoulli, exponential, normal, poisson, categorical, Havoc, Expr
from .module import Module, X, d
from ..reactor import Var
from ..zero import Zero

__all__ = ["Module", "expr", "cast", "ite", "relu", "argmax", "recv", "bernoulli", "exponential", "normal", "poisson", "categorical", "Havoc", "Expr", "X", "d", "Var", "Zero"]
