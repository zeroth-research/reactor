"""Simulate a hybrid module: exact flows, a round per step, a scheduler.

A run is a sequence of steps. A step flows for a while, then takes a round: every atom's
`next` block runs once on the same latched state. How long the step flows is decided
in two parts:

- the **oracle** asks until when nothing happens: the first instant at which a round
  would change some variable. Clocks, the real variables, are affine in time, so the
  guards on them flip at instants the oracle finds exactly, and it probes the round at
  each of them and in between. A step may last at most until the earliest round that
  changes something, `hi`;
- the **scheduler** picks how long the step lasts, in `(0, hi]`: `last()` flows to `hi`,
  `first(gap)` and `uniform(gap)` take shorter steps, whose rounds mostly stutter.

A guard that holds just past an instant but not at it (`clk < 0` on a clock running
down) has no first instant to take the round at, so it raises `GuardSkipped`: write it so
that it holds where it starts (`clk <= 0`). A rate that cannot be reduced to a number
between rounds, one that reads the time or a real that is running, raises
`FlowNotSolvable` rather than being integrated approximately.

The values are Python scalars: a `float` for a real, an `int` for an integer, a `bool`
for a boolean and for an event, which flips when it happens. A sample of a distribution,
`exponential(rate)` on a clock, is drawn from the generator seeded by `seed`, once, and only
where it is used: the sample in the branch of a conditional not taken is not drawn, so
that the draws of a run are those of the expiries that happen, and two modules with the
same expiries see the same draws however many rounds they take.

    from reactor.simulate import simulate, first
    trace = simulate(module, t=t, horizon=100.0, seed=1)                # a round per expiry
    trace = simulate(module, t=t, horizon=100.0, scheduler=first(0.1))  # a round every 0.1
    trace.series(n)                                                     # one variable, round by round
"""

import math
import random
import sys
from dataclasses import dataclass, field
from functools import partial

import torch

from .reactor import Drop, Skip
from .real import Real
from .int import Int
from .bool import Bool
from .enum import Enum
from .event import Event
from . import real as _rl
from .real import broadcast as _rb
from . import int as _ii
from .int import broadcast as _ib
from . import bool as _bl
from .bool import broadcast as _bb
from . import enum as _en
from . import event as _ev
from . import random as _rd
from . import zero as _zz
from .eval import eval_itype

ROUNDS_PER_INSTANT = 1000
"""How many rounds may happen at one instant before the run is declared stuck."""


class FlowNotSolvable(Exception):
    """A flow, or a guard on a flow, that the simulator cannot solve exactly."""


class GuardSkipped(Exception):
    """A `next` guard that holds just past an instant and not at it: no scheduler can
    land on it. Write the guard so that it holds where it starts."""


class NoFlow(Exception):
    """The run cannot go on: time does not pass, the rounds at one instant change the
    state over and over. `trace` holds the run up to there."""

    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


class _TimeDependent:
    def __repr__(self):
        return "TDEP"


TDEP = _TimeDependent()
"""In the affine pass: a value that turns with time in a way the pass does not follow."""


@dataclass(frozen=True)
class _Aff:
    """A clock value `c + k*delta` over the time `delta` since the latched state; `var` is
    the clock variable when the value is one, so a breakpoint can set it exactly; `size`
    is the largest magnitude the value was computed from, which bounds its rounding."""

    c: float
    k: float
    var: object = None
    size: float = 0.0


@dataclass
class Trace:
    """The snapshots of a run: `states[i]` maps every controlled variable (and the time
    reference) to its value at `times[i]`, after the round taken there; the first is the
    initial state, then one per step, after the round the step ends with, stuttering
    rounds included. `before[i]` is the state that round saw, at the same instant: a
    clock that expired reads exactly 0.0 there and its re-armed value in `states[i]`
    (`before[0]` is None: no round at init). The further rounds an instant may need to
    settle are taken by the next step before it flows and leave no state of their own:
    what they change is first seen in the next `before`. `quiescent` says that the run
    ended because nothing will ever happen.
    A driven input is in a state from the step that first drives it: in the initial state
    only when `init` reads it or `inputs=` gives it."""

    times: list
    states: list
    before: list = field(default_factory=lambda: [None])
    quiescent: bool = False

    def series(self, var) -> list:
        """The value of `var` in every state; `None` where a driven input has none yet."""
        if not any(var in s for s in self.states):
            raise KeyError(f"{var} is not a variable of the run")
        return [s.get(var) for s in self.states]

    def __len__(self) -> int:
        return len(self.times)

    def __iter__(self):
        return iter(zip(self.times, self.states))


# ---------------------------------------------------------------------------
# The numeric interpreter: one op on Python scalars, the torch evaluator otherwise
# ---------------------------------------------------------------------------

_SCALAR_ITE = (_rl.Ite, _ii.Ite, _bl.Ite, _rb.Ite, _ib.Ite, _bb.Ite, _en.Ite)
_DISTRIBUTIONS = (_rd.Bernoulli, _rd.Exponential, _rd.Normal, _rd.Poisson, _rd.Categorical)


def _item(tensor):
    """A Python scalar for a tensor of one entry, the tensor otherwise."""
    return tensor.item() if tensor.numel() == 1 else tensor


def _tensor(value, sort):
    if isinstance(value, torch.Tensor):
        return value
    match sort:
        case Real():
            return torch.tensor([[float(value)]])
        case Int():
            return torch.tensor([[int(value)]], dtype=torch.int64)
        case Enum():
            position = list(sort).index(value) if isinstance(value, _en.Member) else int(value)
            return torch.tensor([[position]], dtype=torch.int64)
        case _:
            return torch.tensor([[bool(value)]])


class _Sample:
    """A sample of a distribution not drawn yet: drawn once, where it is first used, by
    the branch of a conditional that is taken, by any other operation reading it, or when
    latched; every later use reads the same value. A scalar exponential is drawn by the
    run's generator; any other by torch, seeded for that draw by the run's generator and
    leaving torch's global generator as it was."""

    __slots__ = ("term", "r", "value")

    def __init__(self, term, r):
        self.term, self.r, self.value = term, r, None

    def draw(self, rng):
        if self.value is None:
            match self.term.op:
                case _rd.Exponential([Real(shape)]) if shape == [1, 1]:
                    self.value = rng.expovariate(self.r[0])
                case _:
                    with torch.random.fork_rng():
                        torch.manual_seed(rng.getrandbits(63))
                        self.value = _fallback(self.term, self.r)
        return self.value


def _drawn(value, rng):
    return value.draw(rng) if isinstance(value, _Sample) else value


def _eval(term, r, rng):
    """`float` for a real, `int` for an integer or the position of a member of an
    enumeration, `bool` for a boolean or an event; `rng`
    draws the samples, and `None` forbids them."""
    op = term.op
    if any(isinstance(v, _Sample) for v in r):
        if isinstance(op, _SCALAR_ITE) and isinstance(test := _drawn(r[0], rng), bool):
            return _drawn(r[1] if test else r[2], rng)
        r = [_drawn(v, rng) for v in r]
    match op:
        case Skip():
            return r[0]
        case Drop():
            return None
        case _ev.Even():
            return False
        case _ if isinstance(op, _DISTRIBUTIONS):
            if rng is None:
                raise FlowNotSolvable("a fresh sample inside a flow")
            return _Sample(term, r)
        case _zz.Zero() | _rl.Zero():
            return 0.0
        case _rl.Num(t):
            return float(_item(t)) if t.numel() == 1 else t
        case _ii.Num(t) | _bl.Truth(t):
            return _item(t)
    if any(isinstance(v, torch.Tensor) for v in r):
        return _fallback(term, r)
    match op:
        case _rl.Scale(t) | _ii.Scale(t) if t.numel() == 1:
            return _item(t) * r[0]
        case _ if isinstance(op, _SCALAR_ITE):
            return r[1] if r[0] else r[2]
        case _rl.Add() | _ii.Add():
            return r[0] + r[1]
        case _rl.Sub() | _ii.Sub():
            return r[0] - r[1]
        case _rl.Mul() | _ii.Mul():
            return r[0] * r[1]
        case _rl.Neg() | _ii.Neg():
            return -r[0]
        case _rl.Eq() | _ii.Eq() | _bl.Eq():
            return r[0] == r[1]
        case _rl.Ne() | _ii.Ne() | _bl.Ne():
            return r[0] != r[1]
        case _rl.Lt() | _ii.Lt():
            return r[0] < r[1]
        case _rl.Le() | _ii.Le():
            return r[0] <= r[1]
        case _rl.Gt() | _ii.Gt():
            return r[0] > r[1]
        case _rl.Ge() | _ii.Ge():
            return r[0] >= r[1]
        case _bl.And():
            return r[0] and r[1]
        case _bl.Or():
            return r[0] or r[1]
        case _bl.Not():
            return not r[0]
        case _bl.Xor() | _ev.Xor():
            return r[0] != r[1]
    return _fallback(term, r)


def _fallback(term, r):
    read = [_tensor(v, s) for v, s in zip(r, term.sorts)]
    [out] = eval_itype(term.op, read)
    return _item(out)


# ---------------------------------------------------------------------------
# The affine pass: where do the clock predicates flip?
# ---------------------------------------------------------------------------


def _same(a, b) -> bool:
    if isinstance(a, _Aff) and isinstance(b, _Aff):
        return (a.c, a.k) == (b.c, b.k)
    return a is b or (type(a) is type(b) and not _differs(a, b))


def _aff(v):
    """`v` as an affine value: a number is a constant one; `None` for anything else."""
    if isinstance(v, _Aff):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return _Aff(float(v), 0.0, None, abs(float(v)))
    return None


def _number(v):
    """A constant affine value as a number, anything else as is."""
    return v.c if isinstance(v, _Aff) and v.k == 0.0 else v


_ROUNDING = 8 * sys.float_info.epsilon
"""Two sides of a comparison closer than this, relative to what they were computed from,
are at their crossing: the difference is rounding."""

_HOLD_WHEN_EQUAL = (_rl.Eq, _rl.Le, _rl.Ge)


class _Flips:
    """Where the clock predicates flip. For each delay ahead: `pins`, the clocks to set
    exactly there, and `ties`, the comparisons whose two sides are equal there, which a
    round at that instant takes as equal instead of computing them in floating point."""

    def __init__(self):
        self.pins, self.ties = {}, {}

    def add(self, delta, pins, term):
        if delta >= 0.0:
            self.pins.setdefault(delta, []).extend(pins)
            self.ties.setdefault(delta, set()).add(id(term))


def _tied(ties, fn):
    """`fn`, with the comparisons in `ties` evaluated where their two sides are equal."""
    if not ties:
        return fn
    return lambda term, r: isinstance(term.op, _HOLD_WHEN_EQUAL) if id(term) in ties else fn(term, r)


def _compare(term, a, b, flips):
    """Where `a - b` crosses zero, recorded as a flip of `term`; `None` when it never
    does, the comparison then being constant in time."""
    k, c = a.k - b.k, a.c - b.c
    if k == 0.0:
        return None
    pins = []
    if a.var is not None and b.k == 0.0:
        pins.append((a.var, b.c))
    if b.var is not None and a.k == 0.0:
        pins.append((b.var, a.c))
    flips.add(0.0 if abs(c) <= _ROUNDING * max(a.size, b.size) else -c / k, pins, term)
    return TDEP


def _affine(term, r, in_flow, flips):
    """Like `_eval`, over `_Aff` clock values and `TDEP` truth values. Records into
    `flips` where every clock predicate flips. A rate that switches on such a predicate cannot be solved: it raises."""
    op = term.op
    match op:
        case _ if isinstance(op, _SCALAR_ITE):
            g = r[0]
            if g is TDEP:
                if in_flow:
                    raise FlowNotSolvable(
                        "a rate switches on a clock condition inside a flow; "
                        "the flow of a clock cannot depend on where it is"
                    )
                return r[1] if _same(r[1], r[2]) else TDEP
            return r[1] if g else r[2]
        case _ if isinstance(op, _DISTRIBUTIONS):
            return TDEP
        case _rl.Eq() | _rl.Ne() | _rl.Lt() | _rl.Le() | _rl.Gt() | _rl.Ge():
            a, b = _aff(r[0]), _aff(r[1])
            if a is not None and b is not None and (a.k or b.k):
                return _compare(term, a, b, flips) or _eval(term, [a.c, b.c], None)
        case _rl.Add() | _rl.Sub():
            a, b = _aff(r[0]), _aff(r[1])
            if a is not None and b is not None and (a.k or b.k):
                s = 1.0 if isinstance(op, _rl.Add) else -1.0
                return _Aff(a.c + s * b.c, a.k + s * b.k, None, max(a.size, b.size))
        case _rl.Neg():
            a = _aff(r[0])
            if a is not None and a.k:
                return _Aff(-a.c, -a.k, None, a.size)
        case _rl.Scale(t) if t.numel() == 1:
            a = _aff(r[0])
            if a is not None and a.k:
                return _Aff(_item(t) * a.c, _item(t) * a.k, None, abs(_item(t)) * a.size)
        case _rl.Mul():
            a, b = _aff(r[0]), _aff(r[1])
            if a is not None and b is not None and (a.k or b.k):
                if a.k and b.k:
                    return TDEP
                (x, y) = (a, b) if b.k == 0.0 else (b, a)
                return _Aff(y.c * x.c, y.c * x.k, None, abs(y.c) * x.size)
        case _bl.And():
            if r[0] is False or r[1] is False:
                return False
        case _bl.Or():
            if r[0] is True or r[1] is True:
                return True
    r = [_number(v) for v in r]
    if any(v is TDEP or isinstance(v, _Aff) for v in r):
        return TDEP
    return _eval(term, r, None)


# ---------------------------------------------------------------------------
# Blocks, rounds, state
# ---------------------------------------------------------------------------
#
# The state is two maps from variables to values: `latched`, what a round reads, and
# `nexts`, what it writes and what an awaiting atom reads in the same round. The time
# reference and the driven inputs have both, equal. The tangents, a third map, live only
# while the oracle computes the rates.

_exact = partial(_eval, rng=None)


@dataclass(frozen=True)
class _Term:
    write: object
    read: tuple
    op: object
    sorts: tuple


@dataclass(frozen=True)
class _Block:
    """A block over its own wires: the ports it reads, in order, the ports it writes."""

    read: tuple
    write: tuple
    terms: tuple


@dataclass(frozen=True)
class _Atom:
    """An atom's interface and its blocks, read from the extension once."""

    ctrl: tuple
    read: tuple
    wait: tuple
    init: _Block
    next: _Block
    flow: _Block


def _compile(module) -> list:
    def block(b):
        terms = tuple(
            _Term(
                term.write[0].id if term.write else None,
                tuple(w.id for w in term.read),
                term.itype,
                tuple(w.dtype for w in term.read),
            )
            for term in b
        )
        return _Block(tuple(w.id for w in b.read), tuple(w.id for w in b.write), terms)

    return [
        _Atom(tuple(a.ctrl), tuple(a.read), tuple(a.wait), block(a.init), block(a.next), block(a.flow))
        for a in module.atoms
    ]


def _run(block, inputs, fn) -> list:
    """The values `block` writes, in order, from those of the ports it reads."""
    env = dict(zip(block.read, inputs))
    for term in block.terms:
        value = fn(term, [env[r] for r in term.read])
        if term.write is not None:
            env[term.write] = value
    return [env[w] for w in block.write]


def _initialises(atom, nexts, fn) -> bool:
    """Run the atom's `init` when every variable it awaits has a value, else leave it."""
    if any(v not in nexts for v in atom.wait):
        return False
    nexts.update(zip(atom.ctrl, _run(atom.init, [nexts[v] for v in atom.wait], fn)))
    return True


def _round(atoms, latched, nexts, fn):
    """Every atom's `next` once, in await order."""
    for atom in atoms:
        inputs = [latched[v] for v in atom.read] + [nexts[v] for v in atom.wait]
        nexts.update(zip(atom.ctrl, _run(atom.next, inputs, fn)))


def _awaited(nexts, latched, t):
    """`nexts` with the time reference at its latched value: what a round awaiting it reads."""
    n = dict(nexts)
    if t is not None:
        n[t] = latched[t]
    return n


def _rates(tangents, clocks, still) -> dict:
    """The rate of every clock, a number; any other variable must stand still."""
    for v in still:
        k = tangents[v]
        if k.any() if isinstance(k, torch.Tensor) else k:
            raise FlowNotSolvable(f"{v} flows and is not a scalar real: only a Real([1, 1]) is advanced")
    rates = {}
    for v in clocks:
        k = tangents[v]
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            raise FlowNotSolvable(f"the rate of {v} is not a number: {k!r}")
        rates[v] = float(k)
    return rates


def _differs(a, b) -> bool:
    """Whether two values of a variable differ, matrices entry by entry."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return not torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    return a != b


def _probes(flips) -> list:
    """`(delta, at_breakpoint)` for now, each breakpoint ahead, the middle of every interval
    between them and a point past the last: where to probe the round."""
    deltas = [0.0]
    for b in sorted(flips.pins):
        if b > deltas[-1]:
            deltas.append(b)
    points = [(0.0, True)]
    for prev, b in zip(deltas, deltas[1:]):
        points.append(((prev + b) / 2, False))
        points.append((b, True))
    points.append((deltas[-1] + 1.0, False))
    return points


# ---------------------------------------------------------------------------
# Schedulers, the oracle and the run
# ---------------------------------------------------------------------------


def last():
    """Flow as long as nothing happens: a round exactly where something does."""
    return lambda hi, rng: hi


def first(gap):
    """A round every `gap`, and where something happens."""
    if not gap > 0:
        raise ValueError("the gap must be positive")
    return lambda hi, rng: min(gap, hi)


def uniform(gap):
    """A round at a uniformly random instant at least `gap` away, and where something
    happens."""
    if not gap > 0:
        raise ValueError("the gap must be positive")
    return lambda hi, rng: hi if gap >= hi else rng.uniform(gap, hi)


def _driven(sort) -> bool:
    return sort in (Bool([1, 1]), Int([1, 1]), Real([1, 1])) or isinstance(sort, (Enum, Event))


def _externals(module, t):
    """`(t, inputs)`: the time reference, found among the externals when not given, and the
    other externals, which must be driven inputs."""
    extl = list(module.extl)
    if t is None:
        reals = [v for v in extl if v.dtype == Real([1, 1])]
        if len(reals) == 1:
            [t] = reals
        elif reals:
            raise TypeError(f"several external reals, {reals}: say which is the time reference")
    if t is not None and t.dtype != Real([1, 1]):
        raise TypeError(f"the time reference must be a Real([1, 1]), got {t.dtype}")
    if t is not None and t not in extl:
        raise TypeError("the time reference is not an external of the module")
    inputs = [v for v in extl if v != t]
    for v in inputs:
        if not _driven(v.dtype):
            raise TypeError(
                f"an external other than the time reference is a driven input, a scalar "
                f"Bool, Int or Real, an enumeration or an Event, got {v.dtype} ({v})"
            )
    return t, inputs


class Simulation:
    """A run of `module`, one step at a time.

    `t` is the module's time reference, an external that reads the current time and runs
    at rate 1; left out, it is the module's one external real. Any other external must be
    a scalar Bool, Int or Real, an enumeration or an Event: a *driven input*, whose value every `step`
    receives and holds from then through the round the step ends with. `seed` feeds the
    samples and the `uniform` scheduler. `scheduler` is `last()` (the default),
    `first(gap)`, `uniform(gap)`, or a function `(hi, rng) -> delta` choosing how long the
    step flows, `0 < delta <= hi`, where `hi` is how long nothing happens (already
    clipped). `policy(time, state) -> {var: value}` supplies the driven inputs of every
    step that is not given them, from the state the step starts in; when an `init` reads a
    driven input, it supplies it at time 0 too, from the state initialised so far.

        sim = Simulation(net, seed=1)
        while sim.now < 100.0:
            time, seen, after = sim.step({go.enabled: after[queue.count] > 2}, until=100.0)
        sim.trace                                   # or, with a policy, sim.run(100.0).trace

    A step raises `NoFlow` when the run cannot go on, with the trace so far attached: more
    than `ROUNDS_PER_INSTANT` rounds change the state at the same instant. When no clock
    runs and nothing will ever happen the run is quiescent: a step flows straight to
    `until`, and `until` is then required.
    """

    def __init__(self, module, *, t=None, seed=0, scheduler=None, policy=None, inputs=None):
        self.module, self.t, self.inputs = module, *_externals(module, t)
        self.pick = last() if scheduler is None else scheduler
        self.policy = policy
        self.rng = random.Random(seed)
        self._sampled = partial(_eval, rng=self.rng)
        self.ctrl = list(module.ctrl)
        self.atoms = _compile(module)
        self.clocks = [v for v in self.ctrl if v.dtype == Real([1, 1])]
        self.still = [v for v in self.ctrl if v.dtype != Real([1, 1])]
        self._instant = 0
        self.latched, self.nexts = {}, {}
        self._initial(inputs or {})
        self.now = 0.0
        self.trace = Trace([0.0], [self._snapshot()])

    def _initial(self, inputs):
        """The state at time 0: every atom's `init` run once the inputs it awaits are
        driven, by `inputs` or by the policy asked at time 0, then latched."""
        if self.t is not None:
            self.latched[self.t] = self.nexts[self.t] = 0.0
        self._drive(inputs)
        deferred = [atom for atom in self.atoms if not _initialises(atom, self.nexts, self._sampled)]
        if deferred and self.policy is not None:
            seen = {v: _drawn(self.nexts[v], self.rng) for v in self._recorded if v in self.nexts}
            self._drive(self.policy(0.0, seen))
            deferred = [atom for atom in deferred if not _initialises(atom, self.nexts, self._sampled)]
        if deferred:
            missing = sorted(
                {v for atom in deferred for v in atom.wait if v in self.inputs and v not in self.nexts}, key=str
            )
            raise TypeError(f"init reads the driven input {missing[0]}: pass its value as `inputs` or a policy")
        self._latch()

    @property
    def quiescent(self) -> bool:
        """Whether a step found that nothing will ever happen: no clock runs, no input drives."""
        return self.trace.quiescent

    @property
    def _recorded(self):
        return self.ctrl + ([self.t] if self.t is not None else []) + self.inputs

    def _snapshot(self):
        return {v: self.latched[v] for v in self._recorded if v in self.latched}

    def _drive(self, inputs):
        for v, val in inputs.items():
            if v not in self.inputs:
                raise TypeError(f"{v} is not a driven input of the module")
            self.latched[v] = self.nexts[v] = val

    def _latch(self) -> bool:
        """Latch the next values, drawing what is still a sample; whether any changed."""
        changed = False
        for v in self.ctrl:
            nxt = self.nexts[v] = _drawn(self.nexts[v], self.rng)
            if v not in self.latched or _differs(nxt, self.latched[v]):
                changed = True
            self.latched[v] = nxt
        return changed

    def _tangents(self) -> dict:
        """The derivative of every variable: 1 for the time reference, 0 for a driven input,
        which a step holds, and what its atom's `flow` gives for a controlled one."""
        tangents = dict.fromkeys(self.inputs, 0.0)
        if self.t is not None:
            tangents[self.t] = 1.0
        for atom in self.atoms:
            reads = [self.latched[v] for v in atom.read] + [tangents[v] for v in atom.wait]
            tangents.update(zip(atom.ctrl, _run(atom.flow, reads, _exact)))
        return tangents

    def _flips(self, tangents, rates) -> _Flips:
        """Where the clock predicates flip, from the flows and one round run over the
        clocks as lines."""
        s = dict(self.latched)
        for v in self.clocks:
            s[v] = _Aff(self.latched[v], rates[v], v, abs(self.latched[v]))
        if self.t is not None:
            s[self.t] = _Aff(self.latched[self.t], 1.0, self.t, abs(self.latched[self.t]))
        flips = _Flips()
        for atom in self.atoms:
            reads = [s[v] for v in atom.read] + [tangents[v] for v in atom.wait]
            slopes = _run(atom.flow, reads, partial(_affine, in_flow=True, flips=flips))
            for v, k in zip(atom.ctrl, slopes):
                if k is TDEP or isinstance(k, _Aff):
                    raise FlowNotSolvable(
                        f"the rate of {v} changes while it flows: it reads the time reference or a "
                        "real that is running; a rate is a constant between rounds"
                    )
        awaited = _awaited(self.nexts, s, self.t)
        _round(self.atoms, s, awaited, partial(_affine, in_flow=False, flips=flips))
        return flips

    def _advanced(self, rates, delta, flips) -> dict:
        """The latched state `delta` later: clocks moved at their rates, then the ones a
        flip at `delta` pins set exactly (a clock expiring is exactly 0.0, not 1e-17)."""
        s = dict(self.latched)
        for v in self.clocks:
            s[v] = self.latched[v] + rates[v] * delta
        if self.t is not None:
            s[self.t] = self.latched[self.t] + delta
        for v, val in flips.pins.get(delta, ()):
            s[v] = val
        return s

    def _changing(self, rates, delta, flips) -> list:
        """The atoms whose round at `delta` would change their state. The probe draws its
        samples from a scratch generator: the run's draws are those of the rounds taken."""
        s = self._advanced(rates, delta, flips)
        n = _awaited(self.nexts, s, self.t)
        _round(self.atoms, s, n, _tied(flips.ties.get(delta), partial(_eval, rng=random.Random(0))))
        return [i for i, atom in enumerate(self.atoms) if any(_differs(n[v], s[v]) for v in atom.ctrl)]

    def _oracle(self):
        """`(hi, rates, flips)`: how long nothing happens, the rates the clocks run at until
        then, and where the clock predicates flip. The predicates are constant on each open
        interval between flips, so one probe per interval tells everything about it."""
        rates = _rates(tangents := self._tangents(), self.clocks, self.still)
        flips = self._flips(tangents, rates)
        points = _probes(flips)
        for (delta, at_breakpoint), (prev, _) in zip(points, [(None, None)] + points):
            changing = self._changing(rates, delta, flips)
            if not changing:
                continue
            if at_breakpoint:
                return delta, rates, flips
            raise GuardSkipped(
                f"atom {changing[0]} changes just past {prev} but not at it: no instant to take "
                "the round at; write the guard so that it holds where it starts"
            )
        return math.inf, rates, flips

    def step(self, inputs=None, *, until=math.inf):
        """The rounds due at the current instant, then a flow, then one round; returns
        `(time, seen, after)`, the instant of the round and the states it saw and produced,
        which the trace also records. The driven inputs come from `inputs`, else from the
        policy; a round due at the instant they are driven, a module reading them in the
        same instant, is taken before the flow, so a driven input takes effect where it is
        written, as a controlled one does. `until` bounds the flow, and is required when
        nothing would ever end it."""
        if not until > self.now:
            raise ValueError(f"step at {self.now}: `until` is {until}, which is not after it")
        if self.inputs:
            if inputs is None and self.policy is not None:
                inputs = self.policy(self.now, self._snapshot())
            inputs = inputs or {}
            missing = [v for v in self.inputs if v not in inputs]
            if missing:
                raise TypeError(f"step at {self.now}: no value for the driven inputs {missing}")
            self._drive(inputs)
        hi, rates, flips = self._oracle()
        while hi == 0.0:
            self._take_round(flips.ties.get(0.0))
            hi, rates, flips = self._oracle()
        self._instant = 0
        left = until - self.now
        if hi == math.inf and all(k == 0.0 for k in rates.values()) and not self.inputs:
            if left == math.inf:
                raise ValueError("quiescent: nothing will ever happen; pass `until`")
            self.trace.quiescent = True
            delta = left
        else:
            delta = self.pick(min(hi, left), self.rng)
            if not 0.0 < delta <= min(hi, left):
                raise ValueError(f"the scheduler chose {delta}, outside (0, {min(hi, left)}]")
            if delta == math.inf:
                raise ValueError("nothing will ever happen and the step would flow forever; pass `until`")
        self.latched = self._advanced(rates, delta, flips)
        self.nexts = _awaited(self.nexts, self.latched, self.t)
        self.now += delta
        seen = self._snapshot()
        if self.quiescent:
            after = seen
        else:
            self._take_round(flips.ties.get(delta))
            after = self._snapshot()
        self.trace.times.append(self.now)
        self.trace.states.append(after)
        self.trace.before.append(seen)
        return self.now, seen, after

    def _take_round(self, ties):
        """One round at the current instant, every atom's `next` once, latched; `ties` are
        the comparisons that flip at this instant."""
        _round(self.atoms, self.latched, self.nexts, _tied(ties, self._sampled))
        if self._latch():
            self._instant += 1
        if self._instant > ROUNDS_PER_INSTANT:
            stuck = self._snapshot()
            self.trace.times.append(self.now)
            self.trace.states.append(stuck)
            self.trace.before.append(stuck)
            raise NoFlow(f"stuck at {self.now}: the rounds there change the state over and over", self.trace)

    def run(self, horizon, inputs=None):
        """Steps up to `horizon`; a module with driven inputs needs their values."""
        while self.now < horizon and not self.quiescent:
            self.step(inputs, until=horizon)
        return self


def simulate(module, *, t=None, horizon, seed=0, scheduler=None, policy=None) -> Trace:
    """Run `module` from its initial state up to time `horizon` and return the trace; see
    `Simulation` for the arguments. A module with driven inputs needs a `policy`."""
    sim = Simulation(module, t=t, seed=seed, scheduler=scheduler, policy=policy)
    if sim.inputs and policy is None:
        raise TypeError("simulate(): the module has driven inputs; pass a policy")
    return sim.run(horizon).trace
