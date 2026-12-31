"""LTL formulas as automaton modules through `reactor.omega`: a safety formula's running
verdict follows the trace, init reads the initial marking, liveness carries its acceptance
condition, and the automaton composes with the net it watches."""

import pytest

from reactor import Module as compose
from reactor.enum import Enum
from reactor.omega import Automaton, F, G, U, X
from reactor.petri import Arc, Place, Transition
from reactor.simulate import simulate
from reactor.sugar import Module


def birth_death(initial=0):
    bth, dth = Arc("production"), Arc("consumption")
    birth = Transition(rate=2.0, outputs=[bth])
    death = Transition(rate=1.0, inputs=[dth])
    queue = Place(initial=initial, inputs=[bth], outputs=[dth])
    return compose(birth, death, queue), queue


def bounded(n):
    return G(~(n >= 3))


def reaches(n):
    return F(n >= 3)


def running_verdict(counts, bound=3):
    ok, out = True, []
    for c in counts:
        ok = ok and c < bound
        out.append(ok)
    return out


def test_a_safety_formula_is_the_running_verdict_over_the_trace():
    net, queue = birth_death()
    monitor = Automaton(bounded, extl=(queue.count,))
    assert monitor.text == "G(!(p0))"
    assert monitor.acceptance == "Inf(0)"
    assert len(monitor.accepting) == 1
    run = simulate(compose(net, monitor), horizon=20.0, seed=1)
    counts = run.series(queue.count)
    assert max(counts) >= 3
    assert run.series(monitor.accepting[0]) == running_verdict(counts)


def test_init_reads_the_initial_marking():
    net, queue = birth_death(initial=5)
    monitor = Automaton(bounded, extl=(queue.count,))
    run = simulate(compose(net, monitor), horizon=1.0, seed=1)
    assert run.series(monitor.accepting[0])[0] is False


def test_a_co_safety_formula_turns_true_once_and_stays():
    net, queue = birth_death()
    monitor = Automaton(reaches, extl=(queue.count,))
    run = simulate(compose(net, monitor), horizon=20.0, seed=1)
    verdict = run.series(monitor.accepting[0])
    first = next(i for i, c in enumerate(run.series(queue.count)) if c >= 3)
    assert verdict == [i >= first for i in range(len(verdict))]


def test_liveness_without_a_buchi_automaton_gets_parity_acceptance():
    def settles(n):
        return F(G(n == 0))

    net, queue = birth_death()
    monitor = Automaton(settles, extl=(queue.count,))
    assert monitor.acceptance == "Fin(0)"
    assert monitor.spot.is_deterministic()
    run = simulate(compose(net, monitor), horizon=5.0, seed=2)
    assert run.series(monitor.accepting[0]) == [c != 0 for c in run.series(queue.count)]


def test_atoms_are_shared_by_identity_and_formulas_combine():
    def both(n):
        full = n >= 3
        return G(~full) | (U(~full, X(full)) & F(full))

    net, queue = birth_death()
    monitor = Automaton(both, extl=(queue.count,))
    assert monitor.text == "(G(!(p0))) | (((!(p0)) U (X(p0))) & (F(p0)))"


def test_an_atom_on_the_left_of_a_formula_combines():
    def left(n):
        return ~(n >= 3) | F(n == 0)

    def right(n):
        return F(n == 0) | ~(n >= 3)

    net, queue = birth_death()
    assert Automaton(left, extl=(queue.count,)).text == "(!(p0)) | (F(p1))"
    assert Automaton(right, extl=(queue.count,)).text == "(F(p0)) | (!(p1))"
    assert Automaton(lambda n: (n >= 3) & F(n == 0), extl=(queue.count,)).text


def test_one_formula_watches_two_queues():
    # two automata from the same formula, each with its own atoms over its own queue
    net_a, a = birth_death()
    net_b, b = birth_death()
    over_a = Automaton(bounded, extl=(a.count,))
    over_b = Automaton(bounded, extl=(b.count,))
    assert set(over_a.extl) == {a.count} and set(over_b.extl) == {b.count}
    run = simulate(compose(net_a, net_b, over_a, over_b), horizon=20.0, seed=1)
    counts_a, counts_b = run.series(a.count), run.series(b.count)
    assert counts_a != counts_b
    assert run.series(over_a.accepting[0]) == running_verdict(counts_a)
    assert run.series(over_b.accepting[0]) == running_verdict(counts_b)


def test_the_automaton_composes_with_the_net_it_watches():
    net, queue = birth_death()
    monitor = Automaton(bounded, extl=(queue.count,))
    assert set(monitor.extl) == {queue.count}
    assert set(monitor.ctrl) == {monitor.q, *monitor.accepting}
    whole = compose(net, monitor)
    assert set(whole.extl) == set(net.extl)


def test_an_atom_must_be_a_bool_expression():
    def wrong(n):
        return G(n + 1)

    net, queue = birth_death()
    with pytest.raises(TypeError, match="Bool"):
        Automaton(wrong, extl=(queue.count,))


def test_a_formula_must_read_the_same_every_time_it_is_called():
    calls = []

    def drifting(n):
        calls.append(n)
        return G(n >= 3) if len(calls) == 1 else F(n >= 3)

    _, queue = birth_death()
    with pytest.raises(ValueError, match="not a function of its variables alone"):
        Automaton(drifting, extl=(queue.count,))


def test_a_formula_cannot_read_an_event():
    arc = Arc("production")
    with pytest.raises(TypeError, match="cannot read the event"):
        Automaton(lambda fired: G(fired.rx), extl=(arc.fired,))


def test_a_controller_reads_the_verdict_latched_in_the_loop():
    bth, dth, gate = Arc("production"), Arc("consumption"), Arc("enabling")
    birth = Transition(rate=2.0, inputs=[gate], outputs=[bth])
    death = Transition(rate=1.0, inputs=[dth])
    queue = Place(initial=0, inputs=[bth], outputs=[dth])
    monitor = Automaton(bounded, extl=(queue.count,))
    ok = monitor.accepting[0]

    class Stop(Module):
        def init(self, ok):
            return True

        def next(self, open, ok):
            return ok

    stop = Stop(ctrl=(gate.enabled,), extl=(ok,))
    run = simulate(compose(birth, death, queue, monitor, stop), horizon=30.0, seed=1)
    counts, verdict = run.series(queue.count), run.series(ok)
    first = verdict.index(False)
    assert counts[first] == 3
    assert all(b <= a for a, b in zip(counts[first + 1 :], counts[first + 2 :]))
    assert counts[-1] == 0


def test_the_state_is_a_member_of_the_enumeration_of_the_automatons_states():
    net, queue = birth_death()
    monitor = Automaton(bounded, extl=(queue.count,))
    states = monitor.q.dtype
    assert isinstance(states, Enum)
    assert [str(m) for m in states] == [f"{states}.q{s}" for s in range(monitor.spot.num_states())]
    run = simulate(compose(net, monitor), horizon=20.0, seed=1)
    positions = run.series(monitor.q)
    assert all(p in range(len(states)) for p in positions)
    assert run.series(monitor.accepting[0]) == [p == 0 for p in positions]
