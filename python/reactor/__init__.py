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
from .sugar.expr import expr as expr

_sys.modules[__name__ + ".z3"] = z3
