# Load torch's libraries (libtorch_cpu, libc10, ...) before the extension module: the
# extension then binds to them, rather than loading those of the environment it was
# built in through its rpath, which would put two libtorch in one process and abort it.
import torch as _torch  # noqa: F401
from .reactor import *
import sys as _sys

# The namespaces of the operations and sorts, `reactor.tensor` and those within it, and
# of the terms, atoms, modules and operations holding JAX arrays, `reactor.jax`, or
# either tensor, `reactor.mixed`, and those within them, are importable by their names
# in this package too (`import reactor.tensor.real`), not only by those in the extension
# module (`reactor.reactor.tensor.real`).
for _name, _module in list(_sys.modules.items()):
    for _namespace in ("tensor", "jax", "mixed"):
        if _name.startswith(f"{__name__}.reactor.{_namespace}"):
            _sys.modules[__name__ + _name[len(__name__ + ".reactor"):]] = _module

from .builder import TermBuilder, TheoryError, builder_for
from .gym import Env
from .smv import parse_smv

# Submodule access: from reactor.sugar import Module ; from reactor.gym import Env
from . import sugar as sugar
from . import gym as gym
from . import torch as torch
from .smt import z3 as z3
from .sort import *
from .expr import expr

_sys.modules[__name__ + ".z3"] = z3
