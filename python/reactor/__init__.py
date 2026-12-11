from .reactor import *  # noqa: F403 -- re-export the native extension's API
import sys as _sys

from .builder import TermBuilder as TermBuilder, TheoryError as TheoryError, builder_for as builder_for

# TODO: import `gym` (with `Env`), `smv` (with `parse_smv`) and `torch` again once they
# are ported to variables with no wires: they still import `X` from the extension

# Submodule access: from reactor.sugar import Module
from . import sugar as sugar
from .smt import z3 as z3
from .sugar.expr import expr as expr

_sys.modules[__name__ + ".z3"] = z3
