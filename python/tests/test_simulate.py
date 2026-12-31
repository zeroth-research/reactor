"""The simulator: exact expiries, a round at the first instant something happens, the gap
schedulers, skipped guards, driven inputs, and a birth-death queue over a long run."""

import pytest
import torch

from reactor import Module as compose
from reactor import Var
from reactor.bool import Bool
from reactor.enum import Enum
from reactor.event import Event
from reactor.int import Int
from reactor.real import Real
from reactor.simulate import (
    FlowNotSolvable,
    GuardSkipped,
    NoFlow,
    Simulation,
    first,
    last,
    simulate,
    uniform,
)
from reactor.sugar import bernoulli, d, Even, exponential, ite, Module, normal, num, poisson, X


TIME = Var(Real([1, 1]))


def firing(rate, allowed=()):
    """A hidden clock of exponential delays and the event it toggles at each expiry where
    every Bool in `allowed` holds: the module and the event."""

    class Firing(Module):
        def init(self, t, *allowed):
            return exponential(rate), Even

        def next(self, clock, fired, t, *allowed):
            expired = clock <= 0.0
            fires = expired
            for a in allowed:
                fires = fires & a
            return ite(expired, exponential(rate), clock), fired.tx(fires)

        def flow(self, clock, fired, t, *allowed):
            return -1.0 * d(t), 0

    clock, fired = Var(Real([1, 1])), Var(Event())
    return Firing(ctrl=(clock, fired), extl=(TIME, *allowed), hide={clock}), fired


class Queue(Module):
    """A count that a birth raises and a death lowers, and whether there is one to take."""

    def init(self, born, died):
        return 0, False

    def next(self, n, some, born, died):
        n = ite(born.rx, n + 1, n)
        n = ite(died.rx & (n >= 1), n - 1, n)
        return n, n >= 1


def birth_death():
    """Births at rate 2, deaths at rate 1 while the queue is not empty: the system, its
    count and the two events."""
    count, some = Var(Int([1, 1])), Var(Bool([1, 1]))
    birth, born = firing(2.0)
    death, died = firing(1.0, allowed=(some,))
    queue = Queue(ctrl=(count, some), extl=(born, died))
    return compose(birth, death, queue), count, born, died


class Ticker(Module):
    """One clock counting its own expiries; it re-arms to 5."""

    def init(self, t):
        return 0.375, 0

    def next(self, c, k, t):
        fires = c == 0.0
        return ite(fires, 5.0, c), ite(fires, k + 1, k)

    def flow(self, c, k, t):
        return -1.0 * d(t), 0


def _ticker(cls=Ticker):
    c, k, t = Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 1]))
    return cls(ctrl=(c, k), extl=(t,)), c, k, t


# --- flows and expiries -------------------------------------------------------


def test_a_clock_expires_exactly_where_its_guard_flips():
    m, c, k, t = _ticker()
    trace = simulate(m, t=t, horizon=1.0)
    # init, the round at the expiry, the (stuttering) round at the horizon
    assert trace.times == [0.0, 0.375, 1.0]
    assert trace.series(k) == [0, 1, 1]
    assert trace.series(t) == trace.times
    assert trace.series(c)[-1] == 5.0 - (1.0 - 0.375)
    assert not trace.quiescent
    # what each round saw: the clock exactly at 0.0 and the count not yet incremented
    assert trace.before[0] is None
    assert trace.before[1][c] == 0.0 and trace.before[1][k] == 0 and trace.states[1][c] == 5.0
    assert trace.before[2][k] == 1 and len(trace.before) == len(trace)


def test_a_frozen_clock_does_not_move_at_all():
    class M(Module):
        def init(self, t):
            return 0.375, 0.5

        def next(self, c, f, t):
            return ite(c == 0.0, 5.0, c), f

        def flow(self, c, f, t):
            return -1.0 * d(t), 0.0 * d(t)

    c, f, t = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    trace = simulate(M(ctrl=(c, f), extl=(t,)), t=t, horizon=1.0)
    assert trace.times == [0.0, 0.375, 1.0]
    assert all(v == 0.5 for v in trace.series(f))


def test_nothing_before_the_horizon_just_flows_to_it():
    class M(Ticker):
        def init(self, t):
            return 3.0, 0

    m, c, k, t = _ticker(M)
    trace = simulate(m, t=t, horizon=1.0)
    assert trace.times == [0.0, 1.0] and trace.series(c) == [3.0, 2.0]


def test_a_clock_nobody_resets_runs_on():
    class Free(Module):
        def init(self, t):
            return 1.0

        def next(self, c, t):
            return c

        def flow(self, c, t):
            return -1.0 * d(t)

    c, t = Var(Real([1, 1])), Var(Real([1, 1]))
    trace = simulate(Free(ctrl=(c,), extl=(t,)), t=t, horizon=10.0)
    assert trace.times == [0.0, 10.0] and trace.series(c) == [1.0, -9.0]
    assert not trace.quiescent


def test_a_rate_may_not_switch_on_a_clock_inside_a_flow():
    class M(Ticker):
        def flow(self, c, k, t):
            return ite(c >= 0.0, -1.0 * d(t), 0.0 * d(t)), 0

    m, c, k, t = _ticker(M)
    with pytest.raises(FlowNotSolvable, match="inside a flow"):
        simulate(m, t=t, horizon=1.0)


def test_a_rate_may_not_read_a_real_that_is_running():
    class Accelerating(Module):
        def init(self, t):
            return 0.0, 1.0

        def flow(self, x, v, t):
            return v * d(t), 1.0 * d(t)

    class Braked(Accelerating):
        def flow(self, x, v, t):
            return v * d(t), 0.0 * d(t)

    class Timed(Accelerating):
        def flow(self, x, v, t):
            return t * d(t), 0.0 * d(t)

    x, v, t = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    for cls in (Accelerating, Timed):
        with pytest.raises(FlowNotSolvable, match="changes while it flows"):
            Simulation(cls(ctrl=(x, v), extl=(t,)), t=t).step(until=2.0)
    # a real that stands still is a constant rate
    assert Simulation(Braked(ctrl=(x, v), extl=(t,)), t=t).step(until=2.0)[2][x] == 2.0


def test_only_a_scalar_real_may_flow():
    class Spreading(Module):
        def init(self, t):
            return num(torch.zeros(1, 2), over="R")

        def flow(self, v, t):
            return d(t) @ num(torch.ones(1, 2), over="R")

    v, t = Var(Real([1, 2])), Var(Real([1, 1]))
    with pytest.raises(FlowNotSolvable, match="not a scalar real"):
        Simulation(Spreading(ctrl=(v,), extl=(t,)), t=t).step(until=2.0)


def test_a_guard_that_holds_only_past_its_flip_is_skipped():
    class M(Ticker):
        def next(self, c, k, t):
            return ite(c < 0.0, 5.0, c), ite(c < 0.0, k + 1, k)

    m, c, k, t = _ticker(M)
    with pytest.raises(GuardSkipped, match="holds where it starts"):
        simulate(m, t=t, horizon=1.0)


def test_a_guard_holds_from_its_flip_under_every_scheduler():
    class M(Module):
        def init(self, t):
            return 3.0, 0

        def next(self, c, k, t):
            return ite(c <= 1.0, 5.0, c), ite(c <= 1.0, k + 1, k)

        def flow(self, c, k, t):
            return -1.0 * d(t), 0

    def fired_at(scheduler):
        m, c, k, t = _ticker(M)
        trace = simulate(m, t=t, horizon=4.0, seed=7, scheduler=scheduler)
        return next(time for time, s in trace if s[k] == 1)

    assert fired_at(last()) == fired_at(first(0.5)) == 2.0
    assert fired_at(uniform(0.5)) == pytest.approx(2.0)


def test_a_guard_may_do_arithmetic_on_a_clock():
    class M(Module):
        def init(self, t):
            return 3.0, 0

        def next(self, c, k, t):
            fires = 2.0 * c - 1.0 <= 0.0
            return ite(fires, 5.0, c), ite(fires, k + 1, k)

        def flow(self, c, k, t):
            return -1.0 * d(t), 0

    m, c, k, t = _ticker(M)
    trace = simulate(m, t=t, horizon=4.0)
    assert trace.times == [0.0, 2.5, 4.0] and trace.before[1][c] == 0.5 and trace.series(k) == [0, 1, 1]


def test_a_guard_may_compare_two_clocks():
    class Crossing(Module):
        def init(self, t):
            return 0.0, 4.0, 0

        def next(self, up, down, k, t):
            return up, down, ite((up >= down) & (k == 0), 1, k)

        def flow(self, up, down, k, t):
            return 1.0 * d(t), -1.0 * d(t), 0

    up, down, k, t = Var(Real([1, 1])), Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 1]))
    trace = simulate(Crossing(ctrl=(up, down, k), extl=(t,)), t=t, horizon=3.0)
    assert trace.times == [0.0, 2.0, 3.0] and trace.series(k) == [0, 1, 1]


class Periodic(Module):
    """Fires when three times the time since `start` reaches 2, then starts again."""

    def init(self, t):
        return -0.37, 0

    def next(self, start, k, t):
        fires = 3.0 * (t - start) >= 2.0
        return ite(fires, t, start), ite(fires, k + 1, k)


class Raised(Module):
    """A level: 1 from the instant three times the time since `start` reaches 2."""

    def init(self, t):
        return -0.37, 0

    def next(self, start, k, t):
        return start, ite(3.0 * (t - start) >= 2.0, k * 0 + 1, k * 0)


@pytest.mark.parametrize("scheduler", [last(), first(0.013), uniform(0.01)])
def test_a_guard_on_clock_arithmetic_is_taken_where_its_two_sides_meet(scheduler):
    # computed in floating point the two sides may differ by a rounding at the crossing,
    # and the guard would hold just past it and not at it
    start, k, t = Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 1]))
    trace = simulate(Periodic(ctrl=(start, k), extl=(t,)), t=t, horizon=20.0, seed=3, scheduler=scheduler)
    fired = [time for i, time in enumerate(trace.times) if i and trace.states[i][k] != trace.before[i][k]]
    period = 2.0 / 3.0
    assert len(fired) == 30
    assert fired == pytest.approx([period - 0.37 + i * period for i in range(30)])


@pytest.mark.parametrize("scheduler", [last(), first(0.013), uniform(0.01)])
def test_a_level_on_clock_arithmetic_holds_from_its_crossing_on(scheduler):
    start, k, t = Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 1]))
    trace = simulate(Raised(ctrl=(start, k), extl=(t,)), t=t, horizon=2.0, seed=3, scheduler=scheduler)
    levels = trace.series(k)
    assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == 1
    assert trace.times[levels.index(1)] == pytest.approx(2.0 / 3.0 - 0.37)


def test_the_only_external_is_the_time_reference():
    class M(Module):
        def init(self, t, other):
            return 1.0

        def flow(self, c, t, other):
            return ite(other != 0, -1.0 * d(t), 0.0 * d(t))

    c, t, other = Var(Real([1, 1])), Var(Real([1, 1])), Var(Int([1, 1]))
    with pytest.raises(TypeError, match="driven inputs"):
        simulate(M(ctrl=(c,), extl=(t, other)), t=t, horizon=1.0)


def test_the_time_reference_is_named_when_it_cannot_be_found():
    class M(Module):
        def init(self, t, u):
            return 1.0

        def flow(self, c, t, u):
            return u * (-1.0 * d(t))

    c, t, u = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    m = M(ctrl=(c,), extl=(t, u))
    with pytest.raises(TypeError, match="several external reals"):
        Simulation(m)
    with pytest.raises(TypeError, match="must be a Real"):
        Simulation(m, t=Var(Int([1, 1])))
    with pytest.raises(TypeError, match="not an external of the module"):
        Simulation(m, t=Var(Real([1, 1])))


# --- the end of a step ------------------------------------------------------------


def test_stuck_when_the_rounds_at_one_instant_never_end():
    class Counter(Module):
        def init(self):
            return 0

        def next(self, n):
            return n + 1

    n = Var(Int([1, 1]))
    with pytest.raises(NoFlow, match="over and over") as e:
        simulate(Counter(ctrl=(n,)), horizon=1.0)
    assert e.value.trace.times[-1] == 0.0 and e.value.trace.series(n)[-1] > 100


def test_quiescent_when_nothing_can_ever_change():
    class Frozen(Module):
        def init(self, t):
            return 0.5

        def flow(self, c, t):
            return 0.0 * d(t)

    c, t = Var(Real([1, 1])), Var(Real([1, 1]))
    trace = simulate(Frozen(ctrl=(c,), extl=(t,)), t=t, horizon=10.0)
    assert trace.quiescent and trace.times == [0.0, 10.0] and trace.series(c) == [0.5, 0.5]


def test_a_driven_rate_at_zero_does_not_make_the_run_quiescent():
    class Gated(Module):
        def init(self, t, u):
            return 1.0

        def next(self, c, t, u):
            return ite(c <= 0.0, 1.0, c)

        def flow(self, c, t, u):
            return u * (-1.0 * d(t))

    c, t, u = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    sim = Simulation(Gated(ctrl=(c,), extl=(t, u)), t=t, scheduler=first(0.5))
    # the rate is zero now, but the next step may drive it back up: the scheduler paces the flow
    assert sim.step({u: 0.0}, until=50.0)[0] == 0.5 and not sim.quiescent
    while sim.now < 3.0:
        sim.step({u: 1.0}, until=50.0)
    # the clock ran from 0.5 on and expired at 1.5
    assert any(time == 1.5 and seen[c] == 0.0 for time, seen in zip(sim.trace.times, sim.trace.before) if seen)


def test_an_exponential_sample_is_drawn_at_its_rate_from_the_seeded_generator():
    class Armed(Module):
        def init(self, t):
            return exponential(2.0)

        def flow(self, c, t):
            return 0.0 * d(t)

    c, t = Var(Real([1, 1])), Var(Real([1, 1]))
    m = Armed(ctrl=(c,), extl=(t,))
    def armed(seed):
        return Simulation(m, t=t, seed=seed).trace.states[0][c]

    samples = [armed(seed) for seed in range(400)]
    assert all(v >= 0 for v in samples)
    assert abs(sum(samples) / len(samples) - 0.5) < 0.08
    assert armed(7) == armed(7)


def test_a_sample_is_drawn_only_where_it_is_used():
    class Echo(Module):
        def init(self, n):
            return X(n)

        def next(self, copy, n):
            return X(n)

    system, n, _, _ = birth_death()
    copy = Var(Int([1, 1]))
    echoed = compose(system, Echo(ctrl=(copy,), extl=(n,)))
    alone, together = simulate(system, horizon=30.0, seed=5), simulate(echoed, horizon=30.0, seed=5)
    assert together.times == alone.times and together.series(n) == alone.series(n)
    assert together.series(copy) == alone.series(n)


def test_a_sample_read_twice_is_one_value():
    class Twice(Module):
        def init(self, t):
            sample = exponential(2.0)
            return sample, sample + 1.0

        def flow(self, a, b, t):
            return 0.0 * d(t), 0.0 * d(t)

    a, b, t = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    state = Simulation(Twice(ctrl=(a, b), extl=(t,)), t=t, seed=3).trace.states[0]
    assert state[b] == state[a] + 1.0


def test_the_policy_at_time_zero_sees_the_sample_that_is_latched():
    class Armed(Module):
        def init(self, t):
            return exponential(2.0)

        def flow(self, c, t):
            return 0.0 * d(t)

    class Reader(Module):
        def init(self, u):
            return X(u)

        def next(self, copy, u):
            return copy

    c, t, u, copy = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    module = compose(Armed(ctrl=(c,), extl=(t,)), Reader(ctrl=(copy,), extl=(u,)))
    seen = []

    def policy(time, state):
        seen.append(state[c])
        return {u: 0.0}

    sim = Simulation(module, t=t, seed=3, policy=policy)
    assert seen == [sim.trace.states[0][c]]


class Drawn(Module):
    """A clock expiring every 1.0, where a coin, a normal and a count are redrawn."""

    def init(self, t):
        return 1.0, bernoulli(0.5), normal(0.0, 1.0), poisson(4.0)

    def next(self, c, b, x, k, t):
        fires = c == 0.0
        return (
            ite(fires, 1.0, c),
            ite(fires, bernoulli(0.5), b),
            ite(fires, normal(0.0, 1.0), x),
            ite(fires, poisson(4.0), k),
        )

    def flow(self, c, b, x, k, t):
        return -1.0 * d(t), 0, 0.0 * d(t), 0


class DrawnVector(Module):
    """A vector of exponentials redrawn where the clock expires."""

    def init(self, c):
        return exponential(num(torch.ones(1, 2), over="R"))

    def next(self, v, c):
        return ite(c == 0.0, exponential(num(torch.ones(1, 2), over="R")), v)


def _drawn(seed):
    c, b, x, k, v = Var(Real([1, 1])), Var(Bool([1, 1])), Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 2]))
    t = Var(Real([1, 1]))
    module = compose(Drawn(ctrl=(c, b, x, k), extl=(t,)), DrawnVector(ctrl=(v,), extl=(c,)))
    trace = simulate(module, t=t, horizon=20.0, seed=seed)
    return [(s[b], s[x], s[k], s[v].tolist()) for s in trace.states]


def test_every_distribution_is_drawn_from_the_seeded_generator():
    torch.manual_seed(0)
    one = _drawn(7)
    torch.manual_seed(1)
    assert _drawn(7) == one and _drawn(8) != one
    assert [type(value) for value in one[0][:3]] == [bool, float, int]
    assert len(one) == 21 and len({s[1] for s in one}) == 21 and len({s[0] for s in one}) == 2


def test_a_run_leaves_the_global_generator_of_torch_alone():
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    _drawn(7)
    assert torch.equal(torch.rand(3), expected)


def test_no_distribution_may_be_sampled_inside_a_flow():
    class Jitter(Module):
        def init(self, t):
            return 0.0

        def flow(self, x, t):
            return normal(0.0, 1.0) * d(t)

    x, t = Var(Real([1, 1])), Var(Real([1, 1]))
    with pytest.raises(FlowNotSolvable, match="a fresh sample inside a flow"):
        Simulation(Jitter(ctrl=(x,), extl=(t,)), t=t).step(until=1.0)


# --- schedulers -------------------------------------------------------------------


class Metronome(Module):
    """An event every unit of time, by a clock re-armed to 1."""

    def init(self, t):
        return 1.0, Even

    def next(self, c, e, t):
        fires = c == 0.0
        return ite(fires, 1.0, c), e.tx(fires)

    def flow(self, c, e, t):
        return -1.0 * d(t), 0


def test_first_takes_a_round_every_gap_and_at_the_expiry():
    c, e, t = Var(Real([1, 1])), Var(Event()), Var(Real([1, 1]))
    m = Metronome(ctrl=(c, e), extl=(t,))
    trace = simulate(m, t=t, horizon=2.0, scheduler=first(0.25))
    assert trace.times == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    # the rounds between expiries stutter; the event flips exactly at the expiries
    assert trace.series(e) == [False] * 4 + [True] * 4 + [False]


def test_uniform_lands_on_the_expiry_after_a_few_random_rounds():
    c, e, t = Var(Real([1, 1])), Var(Event()), Var(Real([1, 1]))
    m = Metronome(ctrl=(c, e), extl=(t,))
    trace = simulate(m, t=t, horizon=3.0, seed=5, scheduler=uniform(0.3))
    toggles = [trace.times[i] for i in range(1, len(trace)) if trace.series(e)[i] != trace.series(e)[i - 1]]
    assert toggles == pytest.approx([1.0, 2.0, 3.0])
    gaps = [b - a for a, b in zip(trace.times, trace.times[1:])]
    assert all(g >= 0.3 or b in toggles for g, b in zip(gaps, trace.times[1:]))
    assert len(trace) > 4  # there were stuttering rounds


def test_a_real_input_sets_the_speed_of_a_clock():
    # a control input scales the rate: the clock takes 1/u to expire and stands still at 0
    class M(Module):
        def init(self, t, u):
            return 1.0, 0

        def next(self, c, k, t, u):
            fires = c == 0.0
            return ite(fires, 1.0, c), ite(fires, k + 1, k)

        def flow(self, c, k, t, u):
            return u * (-1.0 * d(t)), 0

    c, k, t, u = Var(Real([1, 1])), Var(Int([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    sim = Simulation(M(ctrl=(c, k), extl=(t, u)), t=t)
    assert sim.inputs == [u]
    assert sim.step({u: 0.5})[0] == 2.0
    assert sim.step({u: 4.0})[0] == 2.25
    time, seen, after = sim.step({u: 0.0}, until=10.0)
    assert time == 10.0 and after[k] == 2 and after[c] == 1.0


def test_a_scheduler_must_stay_inside_the_step():
    m, c, k, t = _ticker()
    with pytest.raises(ValueError, match="outside"):
        simulate(m, t=t, horizon=1.0, scheduler=lambda hi, rng: hi * 2)
    with pytest.raises(ValueError, match="positive"):
        first(0.0)


# --- events -----------------------------------------------------------------------


def test_consecutive_firings_are_consecutive_flips():
    class Counter(Module):
        def init(self, e):
            return 0

        def next(self, n, e):
            return ite(e.rx, n + 1, n)

    c, e, n, t = Var(Real([1, 1])), Var(Event()), Var(Int([1, 1])), Var(Real([1, 1]))
    system = compose(
        Counter(ctrl=(n,), extl=(e,)),
        Metronome(ctrl=(c, e), extl=(t,)),
        hide={c},
    )
    trace = simulate(system, t=t, horizon=3.5)
    assert trace.times == [0.0, 1.0, 2.0, 3.0, 3.5]
    assert trace.series(e) == [False, True, False, True, True]
    assert trace.series(n) == [0, 1, 2, 3, 3]


# --- birth-death ------------------------------------------------------------------


def _toggles(values):
    return [i for i in range(1, len(values)) if values[i] != values[i - 1]]


def test_birth_death_over_a_long_run():
    horizon = 200.0
    system, count, born, died = birth_death()
    trace = simulate(system, horizon=horizon, seed=1)
    n = trace.series(count)
    assert all(v >= 0 for v in n)
    births, deaths = set(_toggles(trace.series(born))), set(_toggles(trace.series(died)))
    # the queue decides: a birth alone adds one, a death alone takes one if there is one,
    # both at once cancel out
    for i in range(1, len(n)):
        birth, death = i in births, i in deaths
        assert n[i] == n[i - 1] + (birth and not death) - (death and not birth and n[i - 1] > 0)
    # births at 2 per unit time, deaths at 1: the count drifts up at about 1 per unit time
    assert 0.85 * 2 * horizon < len(births) < 1.15 * 2 * horizon
    assert 0.8 * horizon < len(deaths) < 1.2 * horizon
    assert 0.6 * horizon < n[-1] < 1.4 * horizon
    assert trace.times[-1] == horizon


def test_the_same_seed_gives_the_same_run():
    system, n, _, _ = birth_death()
    a = simulate(system, horizon=20.0, seed=3)
    b = simulate(system, horizon=20.0, seed=3)
    c = simulate(system, horizon=20.0, seed=4)
    assert a.times == b.times and a.series(n) == b.series(n)
    assert a.times != c.times


def test_stuttering_rounds_do_not_change_what_fires():
    system, count, born, died = birth_death()
    trace = simulate(system, horizon=20.0, seed=3, scheduler=first(0.05))
    births = _toggles(trace.series(born))
    deaths = _toggles(trace.series(died))
    n = trace.series(count)
    assert len(trace) > 400  # a round every 0.05 plus the expiries
    assert all(n[i] == n[i - 1] + 1 for i in births if i not in deaths)
    assert all(n[i] == n[i - 1] for i in range(1, len(n)) if i not in births and i not in deaths)


# --- stepping and driven inputs ---------------------------------------------------


def test_stepping_by_hand_is_the_same_run():
    system, n, _, _ = birth_death()
    sim = Simulation(system, seed=3)
    steps = []
    while sim.now < 20.0:
        steps.append(sim.step(until=20.0))
    whole = simulate(system, horizon=20.0, seed=3)
    assert sim.trace.times == whole.times and sim.trace.series(n) == whole.series(n)
    assert [time for time, _, _ in steps] == whole.times[1:]
    time, seen, after = steps[0]
    assert seen == whole.before[1] and after == whole.states[1]


class Gated(Module):
    def init(self, t, pick):
        return 1.0, Even

    def next(self, clk, ev, t, pick):
        fires = (clk <= 0.0) & pick
        return ite(clk <= 0.0, 1.0, clk), ev.tx(fires)

    def flow(self, clk, ev, t, pick):
        return -1.0 * d(t), 0


def test_a_driven_input_gates_a_transition():
    t, clk, ev, pick = Var(Real([1, 1])), Var(Real([1, 1])), Var(Event()), Var(Bool([1, 1]))
    sim = Simulation(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t)
    assert sim.inputs == [pick]
    fired_at = []
    for k in range(6):
        time, seen, after = sim.step({pick: k % 2 == 0})
        if after[ev] != seen[ev]:
            fired_at.append(time)
        assert seen[pick] == (k % 2 == 0)  # the input is in the trace
    assert fired_at == [1.0, 3.0, 5.0]
    with pytest.raises(TypeError, match="no value for the driven inputs"):
        sim.step()
    with pytest.raises(TypeError, match="pass a policy"):
        simulate(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, horizon=1.0)


def test_a_policy_supplies_the_inputs():
    t, clk, ev, pick = Var(Real([1, 1])), Var(Real([1, 1])), Var(Event()), Var(Bool([1, 1]))
    seen_by_policy = []

    def every_other(time, state):
        seen_by_policy.append((time, state[ev]))
        return {pick: int(time) % 2 == 0}

    trace = simulate(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, horizon=6.0, policy=every_other)
    toggles = [trace.times[i] for i in range(1, len(trace)) if trace.states[i][ev] != trace.before[i][ev]]
    assert toggles == [1.0, 3.0, 5.0] and seen_by_policy[0] == (0.0, False)
    sim = Simulation(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, policy=every_other)
    assert sim.step({pick: False})[1][pick] is False  # an explicit input wins over the policy
    assert sim.step()[1][pick] is False  # time 1.0: the policy's turn
    with pytest.raises(TypeError, match="not a driven input"):
        sim.step({pick: True, t: 0.0})


def test_the_series_of_a_driven_input_starts_where_it_is_first_driven():
    t, clk, ev, pick = Var(Real([1, 1])), Var(Real([1, 1])), Var(Event()), Var(Bool([1, 1]))
    trace = simulate(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, horizon=3.0, policy=lambda time, state: {pick: True})
    assert trace.series(pick) == [None, True, True, True]
    sim = Simulation(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, inputs={pick: False})
    assert sim.trace.series(pick) == [False]
    with pytest.raises(KeyError, match="not a variable of the run"):
        trace.series(Var(Bool([1, 1])))


def test_run_steps_to_the_horizon_with_the_same_inputs():
    t, clk, ev, pick = Var(Real([1, 1])), Var(Real([1, 1])), Var(Event()), Var(Bool([1, 1]))
    sim = Simulation(Gated(ctrl=(clk, ev), extl=(t, pick)), t=t, inputs={pick: True})
    assert sim.run(3.0, {pick: True}) is sim
    assert sim.now == 3.0 and sim.trace.times == [0.0, 1.0, 2.0, 3.0]
    assert sim.trace.series(pick) == [True] * 4
    assert sim.run(3.0, {pick: True}).trace.times == [0.0, 1.0, 2.0, 3.0]


def test_driven_inputs_are_scalars_or_events():
    def reads(one):
        class Reads(Module):
            def init(self, t, other):
                return 1.0

            def next(self, c, t, other):
                return ite(other >= one, c, c)

            def flow(self, c, t, other):
                return -1.0 * d(t)

        return Reads

    c, t, count = Var(Real([1, 1])), Var(Real([1, 1])), Var(Int([1, 1]))
    assert Simulation(reads(1)(ctrl=(c,), extl=(t, count)), t=t).inputs == [count]
    other = Var(Real([1, 1]))
    assert Simulation(reads(1.0)(ctrl=(c,), extl=(t, other)), t=t).inputs == [other]
    with pytest.raises(TypeError, match="which is the time reference"):
        Simulation(reads(1.0)(ctrl=(c,), extl=(t, other)))

    class Sums(Module):
        def init(self, t, v):
            return 1.0

        def next(self, c, t, v):
            return ite((v >= 1).all(), c, c)

        def flow(self, c, t, v):
            return -1.0 * d(t)

    vector = Var(Int([2, 1]))
    with pytest.raises(TypeError, match="driven input"):
        Simulation(Sums(ctrl=(c,), extl=(t, vector)), t=t)


def test_a_quiescent_step_needs_an_until():
    class Frozen(Module):
        def init(self, t):
            return 0.5

        def flow(self, c, t):
            return 0.0 * d(t)

    c, t = Var(Real([1, 1])), Var(Real([1, 1]))
    sim = Simulation(Frozen(ctrl=(c,), extl=(t,)), t=t)
    with pytest.raises(ValueError, match="quiescent"):
        sim.step()
    assert sim.step(until=3.0)[0] == 3.0 and sim.quiescent


def test_a_step_that_would_flow_forever_needs_an_until():
    class Running(Module):
        def init(self, t):
            return 0.0

        def flow(self, c, t):
            return 1.0 * d(t)

    c, t = Var(Real([1, 1])), Var(Real([1, 1]))
    sim = Simulation(Running(ctrl=(c,), extl=(t,)), t=t)
    with pytest.raises(ValueError, match="flow forever"):
        sim.step()
    assert sim.now == 0.0 and sim.step(until=3.0)[2][c] == 3.0
    with pytest.raises(ValueError, match="not after it"):
        sim.step(until=3.0)
    assert Simulation(Running(ctrl=(c,), extl=(t,)), t=t, scheduler=first(0.5)).step()[0] == 0.5


def test_a_matrix_valued_state_is_compared_entry_by_entry():
    # a vector written from a count: latched and watched for change like a scalar, no extra rounds
    class Count(Module):
        def init(self, ticked):
            return 0.0

        def next(self, n, ticked):
            return ite(ticked.rx, n + 1.0, n)

    tick, ticked = firing(1.0)
    n, vec = Var(Real([1, 1])), Var(Real([1, 2]))
    count = Count(ctrl=(n,), extl=(ticked,))

    class Pack(Module):
        def init(self, n):
            return num(torch.tensor([[0.0, 0.0]]), over="R")

        def next(self, v, n):
            return X(n) @ num(torch.tensor([[1.0, 2.0]]), over="R")

    packed = compose(tick, count, Pack(ctrl=(vec,), extl=(n,)))
    one, two = simulate(packed, horizon=10.0, seed=1), simulate(compose(tick, count), horizon=10.0, seed=1)
    assert one.times == two.times and len(one) > 3
    last_n = one.states[-1][n]
    assert torch.equal(one.states[-1][vec], torch.tensor([[last_n, 2 * last_n]]))


def test_a_matrix_may_be_chosen_by_a_guard_on_a_clock():
    class Switched(Module):
        def init(self, t):
            return num(torch.zeros(1, 2), over="R")

        def next(self, v, t):
            return ite(t >= 1.5, num(torch.ones(1, 2), over="R"), v)

    v, t = Var(Real([1, 2])), Var(Real([1, 1]))
    trace = simulate(Switched(ctrl=(v,), extl=(t,)), t=t, horizon=4.0)
    assert trace.times == [0.0, 1.5, 4.0]
    assert [s[v].tolist() for s in trace.states] == [[[0.0, 0.0]], [[1.0, 1.0]], [[1.0, 1.0]]]


def test_an_enumeration_is_simulated_as_the_position_of_its_member():
    queue, count, _, _ = birth_death()
    light = Enum("red", "green")
    colour = Var(light)

    class Light(Module):
        def init(self, n):
            return ite(X(n) >= 1, light.green, light.red)

        def next(self, colour, n):
            return ite(X(n) >= 1, light.green, light.red)

    run = simulate(compose(queue, Light(ctrl=(colour,), extl=(count,))), horizon=10.0, seed=1)
    counts = run.series(count)
    assert 0 in counts and 1 in counts
    assert run.series(colour) == [int(c >= 1.0) for c in counts]


def test_a_driven_enumeration_takes_a_member_and_is_read_as_its_position():
    light = Enum("red", "green")
    colour, go = Var(light), Var(Bool([1, 1]))

    class Gate(Module):
        def init(self, colour):
            return X(colour) == light.green

        def next(self, go, colour):
            return X(colour) == light.green

    sim = Simulation(Gate(ctrl=(go,), extl=(colour,)), seed=0, inputs={colour: light.green})
    for k, member in enumerate([light.red, light.green, light.red]):
        sim.step({colour: member}, until=float(k + 1))
    assert sim.trace.series(colour) == [light.green, light.red, light.green, light.red]
    assert sim.trace.series(go) == [True, False, True, False]


def test_an_init_reading_a_driven_input_asks_the_policy_at_time_zero():
    go, seen = Var(Bool([1, 1])), Var(Bool([1, 1]))

    class Echo(Module):
        def init(self, go):
            return X(go)

        def next(self, seen, go):
            return X(go)

    asked = []

    def policy(time, state):
        asked.append(time)
        return {go: True}

    run = simulate(Echo(ctrl=(seen,), extl=(go,)), horizon=1.0, seed=0, policy=policy)
    assert run.series(seen)[0] is True
    assert asked[0] == 0.0
    with pytest.raises(TypeError, match="init reads the driven input"):
        Simulation(Echo(ctrl=(seen,), extl=(go,)), seed=0)
