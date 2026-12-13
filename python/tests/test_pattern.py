import gymnasium as gym
import torch
from reactor import Module, Wire, Term, Block, Var
from reactor.real import Real
from reactor import real
from gymnasium import spaces


# The wires of the latched values of the variables, minted here on first use.
_LTCS = {}


def ltc(v):
    """The wire of the latched value of the variable `v`."""
    if v not in _LTCS:
        _LTCS[v] = Wire(v.dtype)
    return _LTCS[v]


def convert_method(method, ctrl):
    """The method, opaque: a zero placeholder for the next value of each variable of
    `ctrl`, and the wires the placeholders write, in order."""
    terms = [Term.constant(real.Num(torch.zeros(v.dtype.shape), v.dtype)) for v in ctrl]
    return terms, [t.write[0] for t in terms]


class SimpleEnv(gym.Env, Module):

    def __new__(cls, *args, **kwargs):
        q_values = Var(Real([1, 1]))
        observation = Var(Real([1, 1]))
        reward = Var(Real([1, 1]))
        terminated = Var(Real([1, 1]))
        truncated = Var(Real([1, 1]))
        state = Var(Real([1, 1]))

        # the environment controls its observations and its state, and reads the
        # q-values and its state
        ctrl = [observation, reward, terminated, truncated, state]
        read = [q_values, state]
        reset, reset_write = convert_method(cls.reset, ctrl)
        step, step_write = convert_method(cls.step, ctrl)
        init = Block([], reset_write, reset)
        nxt = Block([ltc(v) for v in read], step_write, step)
        return super().__new__(cls, ctrl=ctrl, read=read, wait=[], init=init, next=nxt, hide=[state])

    def __init__(self):
        """Initialize simple chain environment"""
        gym.Env.__init__(self)

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(2)

    def _get_observation(self):
        # Agent only sees if it's at goal or not (partial observability)
        return 1 if self.state == 2 else 0

    def reset(self):
        super().reset(seed=None)
        self.state = 0  # True state (private)
        observation = self._get_observation()
        reward = 0.0  # No reward at reset
        terminated = False  # Episode just started
        truncated = False
        return observation, reward, terminated, truncated

    def step(self, q_values):
        action = q_values.argmax().item()
        # action 0 = move left, action 1 = move right
        if action == 1:  # right
            self.state = min(self.state + 1, 2)
        else:  # left
            self.state = max(self.state - 1, 0)

        # Reward +1 if we reach state 2, otherwise 0
        reward = 1.0 if self.state == 2 else 0.0

        # Episode terminates when reaching state 2
        terminated = self.state == 2
        truncated = False

        observation = self._get_observation()  # Get partial observation
        return observation, reward, terminated, truncated


def test_instantiate():
    e = SimpleEnv()
    print(type(e))
