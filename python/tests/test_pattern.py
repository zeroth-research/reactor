import gymnasium as gym
import torch
from reactor import Module, Wire, Term, Block, Var
from reactor.real import Real
from reactor import real
from gymnasium import spaces


# The wires of the variables, minted here on first use: the latched and the next wire of
# each.
_LTCS = {}
_NEXTS = {}


def ltc(v):
    """The wire of the latched value of the variable `v`."""
    if v not in _LTCS:
        _LTCS[v] = Wire(v.dtype)
    return _LTCS[v]


def X(v):
    """The wire of the next value of the variable `v`."""
    if v not in _NEXTS:
        _NEXTS[v] = Wire(v.dtype)
    return _NEXTS[v]


def convert_method(method, read: dict[str, Wire], write: dict[str, Wire], result: list[Wire]):
    # The method is opaque: each wire it writes is a zero placeholder; the wires it
    # reads need no term.
    terms = []
    for w in list(write.values()) + list(result):
        terms.append(Term.constant(real.Num(torch.zeros(w.dtype.shape), w.dtype), [w]))
    return terms


class SimpleEnv(gym.Env, Module):

    def __new__(cls, *args, **kwargs):
        q_values = Var(Real([1, 1]))
        observation = Var(Real([1, 1]))
        reward = Var(Real([1, 1]))
        terminated = Var(Real([1, 1]))
        truncated = Var(Real([1, 1]))
        state = Var(Real([1, 1]))

        result = (X(observation), X(reward), X(terminated), X(truncated))
        reset = convert_method(cls.reset, read={}, write={"self.state": X(state)}, result=result)
        step = convert_method(cls.step, read={"q_value": ltc(q_values), "self.state": ltc(state)},
                              write={"self.state": X(state)}, result=result)

        # the environment controls its observations and its state, and reads the
        # q-values and its state
        ctrl = [observation, reward, terminated, truncated, state]
        read = [q_values, state]
        init = Block([], [X(v) for v in ctrl], reset)
        update = Block([ltc(v) for v in read], [X(v) for v in ctrl], step)
        return super().__new__(cls, ctrl=ctrl, read=read, wait=[], init=init, update=update, hide=[state])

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
