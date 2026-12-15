"""The nondeterministic reading of a term, in Z3.

`reactor.smt.z3` translates the operations that have one meaning and refuses the ones
that choose: an arbitrary value, `Havoc`, and the distributions. Here each of these is a
fresh variable of the sort it writes, so that a formula over the result speaks of every
outcome at once and of no probability. That is the "surely" reading of a module: what
holds on every run, whatever the choices. The sort contains the support, a negative
value for an exponential sample among them: what holds surely holds on the support, and
a counterexample is to be read with the support in mind.

The fresh variables are free in the formula they appear in. The caller quantifies them
by what it asks: refuting `invariant(before) and not invariant(after)` asks whether the
invariant is preserved by every choice, asking for a model of `reached` asks whether some
choice reaches. The reading commits to neither; the question does.

The event sort and its exclusive or are read as Booleans until the encoder has them.
"""

import numpy as _np
import z3 as _z3

from ..reactor import Havoc
from ..event import Event
from .. import event as _ev
from .. import random as _rd
from . import z3 as _smt

__all__ = ["fresh", "eval"]


def fresh(dtype, prefix):
    """A matrix of fresh Z3 variables of the sort `dtype`, named by `prefix`."""
    sort = _z3.BoolSort() if isinstance(dtype, Event) else _smt.sort(dtype)
    n, m = getattr(dtype, "shape", [1, 1])
    return _np.array(
        [[_z3.FreshConst(sort, f"{prefix}[{i},{j}]") for j in range(m)] for i in range(n)], dtype=object
    )


def eval(itype, read):
    """Translate a single op to Z3 expressions, a choice to fresh variables."""
    match itype:
        case Havoc() | _rd.Bernoulli() | _rd.Exponential() | _rd.Normal() | _rd.Poisson() | _rd.Categorical():
            return [fresh(sort, "choice") for sort in itype.cod]
        case _ev.Xor():
            return [_np.frompyfunc(_z3.Xor, 2, 1)(*read)]
        case _:
            return _smt.eval(itype, read)
