# Load libtorch before the native extension, which links it: the extension then uses the
# libraries of the installed `torch` package, wherever that is (see scripts/get_python_flags.py).
import torch as _torch  # noqa: F401
from .reactor import *  # noqa: F403 -- re-export the native extension's API
import sys as _sys

from .builder import TermBuilder as TermBuilder, TheoryError as TheoryError, builder_for as builder_for
from .gym import Env as Env
from .smv import parse_smv as parse_smv

# Submodule access: from reactor.sugar import Module ; from reactor.gym import Env
from . import sugar as sugar
from . import gym as gym
from . import torch as torch
from .smt import z3 as z3
from .expr import expr as expr

_sys.modules[__name__ + ".z3"] = z3
