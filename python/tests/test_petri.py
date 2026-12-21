"""Stochastic Petri nets through `reactor.petri`: arcs carry the firing and the enabling,
transitions and places are modules composed like any other, their blocks are the
hand-written ones, the birth-death net equals one written by hand, and places net their
arcs."""

import pytest

from reactor import Module as compose
from reactor import Var
from reactor.bool import Bool
from reactor.event import Event
from reactor.int import Int
from reactor.petri import TIME, Arc, Place, Transition, fused, place_fusion
from reactor.real import Real
from reactor.simulate import Simulation, simulate
from reactor.sugar import Havoc, Module, X, Zero, d, exponential, ite, recv


def birth_death(lam=2.0, mu=1.0, t=TIME):
    bth, dth = Arc("production"), Arc("consumption")
    birth = Transition(rate=lam, t=t, outputs=[bth], name="b")
    death = Transition(rate=mu, t=t, inputs=[dth], name="d")
    queue = Place(initial=0, inputs=[bth], outputs=[dth], name="n")
    return compose(birth, death, queue), queue, birth, death, bth, dth


def hand_written():
    """The birth-death net in sugar alone. Each transition owns a clock and a firing event:
    the clock runs down against the time reference and, at zero, fires and re-arms with a
    fresh exponential delay; the event does not move and fires by changing value, which the
    place reads with `recv`. The place alone decides what a firing does: a death on an
    empty place is ignored."""
    t, bclk, dclk = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
    bth, dth = Var(Event()), Var(Event())
    n = Var(Int([1, 1]))

    class Birth(Module):
        def init(self, t):
            return exponential(2.0), Havoc

        def update(self, clk, bth, t):
            fires = clk <= 0
            return ite(fires, exponential(2.0), clk), bth ^ fires

        def delay(self, clk, bth, t):
            return -1 * d(t), Zero()

    class Death(Module):
        def init(self, n, t):
            return exponential(1.0), Havoc

        def update(self, clk, dth, n, t):
            fires = clk <= 0
            return ite(fires, exponential(1.0), clk), dth ^ fires

        def delay(self, clk, dth, n, t):
            return -1 * d(t), Zero()

    class Counter(Module):
        def init(self, bth, dth):
            return 0

        def update(self, n, bth, dth):
            born, died = recv(bth), recv(dth)
            return ite(born & ~died, n + 1, ite(died & ~born & (n != 0), n - 1, n))

    birth = Birth(ctrl=(bclk, bth), extl=(t,))
    death = Death(ctrl=(dclk, dth), extl=(n, t))
    place = Counter(ctrl=(n,), extl=(bth, dth))
    return compose(birth, death, place, hide={bclk, dclk}), birth, n, t


def _ops(block):
    return sorted(type(t.itype).__name__ for t in block)


def _fired(trace, i, arc):
    return trace.states[i][arc.fired] != trace.before[i][arc.fired]


def test_birth_death_is_the_hand_written_net():
    """The net written by hand, with the enabling of the death as an explicit Bool: the
    birth transition op for op, and the same seeded run."""
    system, hand_birth, hand_n, hand_t = hand_written()
    net, queue, birth, death, bth, dth = birth_death()
    for block in ("init", "update", "delay"):
        assert _ops(getattr(birth.atoms[0], block)) == _ops(getattr(hand_birth.atoms[0], block))
    assert net.open() and set(net.extl) == {TIME}
    assert set(net.prvt) == {birth.clock, death.clock}
    assert set(net.intf) == {bth.fired, dth.fired, dth.enabled, queue.count}

    ours = simulate(net, horizon=50.0, seed=3)
    theirs = simulate(system, t=hand_t, horizon=50.0, seed=3)
    assert ours.times == theirs.times and ours.series(queue.count) == theirs.series(hand_n)


def test_arcs_carry_the_firing_and_the_enabling():
    prod, cons = Arc("production"), Arc("consumption")
    assert prod.to_place and prod.enabled is None and isinstance(prod.fired.dtype, Event)
    assert not cons.to_place and cons.consumes and cons.enabled.dtype == Bool([1, 1])
    assert cons.multiplicity == 1 and Arc("enabling", 3).multiplicity == 3
    assert not Arc("enabling").consumes and not Arc("inhibitor").to_place
    with pytest.raises(TypeError, match="kind"):
        Arc("teleport")
    with pytest.raises(TypeError, match="multiplicity"):
        Arc("consumption", multiplicity=0)


def test_multiplicity_moves_that_many_tokens_atomically():
    # pairs come in, triples go out while there are at least three
    two, three = Arc("production", 2), Arc("consumption", 3)
    maker, taker = Transition(rate=1.0, outputs=[two]), Transition(rate=1.0, inputs=[three])
    p = Place(initial=1, inputs=[two], outputs=[three])
    trace = simulate(compose(maker, taker, p), horizon=100.0, seed=6)
    n = trace.series(p.count)
    assert all(v >= 0 for v in n) and n[0] == 1 and not trace.states[0][three.enabled]
    for i in range(1, len(trace)):
        expected = n[i - 1] + 2 * _fired(trace, i, two)
        if _fired(trace, i, three):
            assert trace.before[i][three.enabled] and n[i - 1] >= 3
            expected -= 3
        assert n[i] == expected and trace.states[i][three.enabled] == (n[i] >= 3)


def test_an_enabling_arc_needs_the_tokens_and_leaves_them():
    key, done = Arc("enabling"), Arc("production")
    work = Transition(rate=2.0, inputs=[key], outputs=[done])
    keys, finished = Place(initial=1, outputs=[key]), Place(inputs=[done])
    trace = simulate(compose(work, keys, finished), horizon=20.0, seed=1)
    assert all(v == 1 for v in trace.series(keys.count))
    assert trace.series(finished.count)[-1] > 10
    assert set(keys.extl) == set()  # nothing moves its tokens: it reads no firing


def test_an_inhibitor_arc_enables_while_there_are_fewer_tokens():
    stop, fill = Arc("inhibitor", 2), Arc("production")
    filler = Transition(rate=5.0, inputs=[stop], outputs=[fill])
    tank = Place(initial=0, inputs=[fill], outputs=[stop])
    trace = simulate(compose(filler, tank), horizon=20.0, seed=1)
    n = trace.series(tank.count)
    assert n[-1] == 2 and max(n) == 2 and n.count(2) > 5  # fills to two and stops there
    assert all(s[stop.enabled] == (s[tank.count] < 2) for s in trace.states)


def test_a_transition_and_a_place_are_modules():
    t = Var(Real([1, 1]))
    a = Arc("production")
    tr = Transition(rate=1.5, t=t, outputs=[a])
    assert isinstance(tr, Transition) and tr.rate == 1.5 and tr.t is t
    assert set(tr.ctrl) == {tr.clock, a.fired} and set(tr.extl) == {t}
    assert list(tr.prvt) == [tr.clock] and list(tr.intf) == [a.fired]
    assert tr.clock.dtype == Real([1, 1])
    pl = Place(initial=3, inputs=[a])
    assert isinstance(pl, Place) and pl.initial == 3 and set(pl.ctrl) == {pl.count}
    assert pl.count.dtype == Int([1, 1])
    assert set(pl.extl) == {a.fired} and pl.inputs == (a,) and pl.outputs == ()
    assert "Transition(" in repr(tr) and "Place(" in repr(pl) and "Arc(" in repr(a)


def test_a_transition_is_the_hand_written_module():
    """A transition written out: an exponential sample at the rate arms the clock, the
    clock runs down against the time, and the events shift by the firing."""
    a = Arc("consumption")
    tr = Transition(rate=1.5, inputs=[a])

    def armed():
        return exponential(1.5)

    class Hand(Module):
        def init(self, t, en):
            return armed(), Havoc

        def update(self, clk, ev, t, en):
            expired = clk <= 0
            fires = expired & en
            return ite(expired, armed(), clk), ev ^ fires

        def delay(self, clk, ev, t, en):
            return -1 * d(t), Zero()

    hand = Hand(ctrl=(Var(Real([1, 1])), a.fired), extl=(TIME, a.enabled))
    for block in ("init", "update", "delay"):
        assert _ops(getattr(hand.atoms[0], block)) == _ops(getattr(tr.atoms[0], block))


def test_a_place_is_the_hand_written_module():
    """A place written out: tokens move on the received firings, and `enabled` follows
    the count of the same round."""
    inp, out = Arc("production"), Arc("consumption")
    pl = Place(initial=2, inputs=[inp], outputs=[out])

    class Hand(Module):
        def init(self, f_in, f_out):
            return 2, True

        def update(self, n, en, f_in, f_out):
            n = ite(recv(f_in), n + 1, n)
            n = ite(recv(f_out) & (n >= 1), n - 1, n)
            return n, n >= 1

    hand = Hand(ctrl=(Var(Int([1, 1])), out.enabled), extl=(inp.fired, out.fired))
    for block in ("init", "update"):
        assert _ops(getattr(hand.atoms[0], block)) == _ops(getattr(pl.atoms[0], block))


def test_a_place_controls_a_given_count():
    n, a = Var(Int([1, 1])), Arc("production")
    pl = Place(initial=2, inputs=[a], count=n)
    assert pl.count is n and set(pl.ctrl) == {n}
    net = compose(Transition(rate=1.0, outputs=[a]), pl)
    trace = simulate(net, horizon=5.0, seed=1)
    assert trace.series(n)[0] == 2 and trace.series(n)[-1] > 2


def test_the_time_reference_defaults_to_TIME():
    net, queue, birth, *_ = birth_death()
    assert birth.t is TIME and list(net.extl) == [TIME]
    other = Var(Real([1, 1]))
    net2, *_ = birth_death(t=other)
    assert list(net2.extl) == [other]
    assert simulate(net2, horizon=5.0, seed=1).times == simulate(net, horizon=5.0, seed=1).times


def test_enabled_follows_the_count_in_the_same_round():
    net, queue, birth, death, bth, dth = birth_death()
    trace = simulate(net, horizon=30.0, seed=4)
    for s in trace.states:
        assert s[dth.enabled] == (s[queue.count] != 0)
    deaths = [i for i in range(1, len(trace)) if _fired(trace, i, dth)]
    assert deaths and all(trace.before[i][dth.enabled] for i in deaths)


def test_a_place_nets_several_arcs():
    ins, out = (Arc("production"), Arc("production")), Arc("consumption")
    a, b = (Transition(rate=1.0, outputs=[arc]) for arc in ins)
    c = Transition(rate=1.0, inputs=[out])
    p = Place(inputs=ins, outputs=[out])
    net = compose(a, b, c, p)
    assert set(net.prvt) == {a.clock, b.clock, c.clock}
    trace = simulate(net, horizon=200.0, seed=5)
    n = trace.series(p.count)
    assert all(v >= 0 for v in n)
    for i in range(1, len(trace)):
        expected = n[i - 1] + _fired(trace, i, ins[0]) + _fired(trace, i, ins[1])
        expected -= 1 if _fired(trace, i, out) and expected > 0 else 0
        assert n[i] == expected


def test_a_join_fires_only_when_every_input_is_enabled():
    part, machine, done = Arc("consumption"), Arc("consumption"), Arc("production")
    work = Transition(rate=1.0, inputs=[part, machine], outputs=[done])
    assert set(work.extl) == {TIME, part.enabled, machine.enabled}
    parts = Place(initial=3, outputs=[part])
    machines = Place(initial=1, outputs=[machine])
    finished = Place(inputs=[done])
    trace = simulate(compose(work, parts, machines, finished), horizon=50.0, seed=2)
    # the machine is consumed by the first firing, then every expiry is a lost attempt
    assert trace.series(finished.count)[-1] == 1
    assert trace.series(parts.count)[-1] == 2 and trace.series(machines.count)[-1] == 0
    assert len(trace) > 3
    assert all(s[work.clock] > 0 for s in trace.states)  # re-armed at every expiry


def test_a_place_composes_with_any_module():
    # a place awaiting a hand-written transition's event through an arc
    class Tick(Module):
        def init(self, t):
            return 1.0, Havoc

        def update(self, clk, ev, t):
            fires = clk <= 0
            return ite(fires, 1.0, clk), ev ^ fires

        def delay(self, clk, ev, t):
            return -1 * d(t), Zero()

    arc = Arc("production")
    clk = Var(Real([1, 1]))
    tick = Tick(ctrl=(clk, arc.fired), extl=(TIME,))
    p = Place(inputs=[arc])
    trace = simulate(compose(tick, p), horizon=3.5)
    assert trace.series(p.count) == [0, 1, 2, 3, 3]


def test_an_enabling_arc_with_no_place_is_a_control():
    # the arc's `enabled` is written by whoever drives it: here the steps, then a module
    go, done = Arc("enabling"), Arc("production")
    serve = Transition(rate=1.0, inputs=[go], outputs=[done])
    served = Place(inputs=[done])
    sim = Simulation(compose(serve, served))
    assert sim.inputs == [go.enabled]
    for k in range(8):
        sim.step({go.enabled: k < 4})
    counts = sim.trace.series(served.count)
    assert counts[4] == 4 and counts[-1] == 4  # fires while allowed, then never again

    class Controller(Module):  # allow a firing only while fewer than two were served
        def init(self, n):
            return True

        def update(self, go, n):
            return X(n) < 2  # awaiting the place: the decision follows the count of the round

    go2, done2 = Arc("enabling"), Arc("production")
    serve2 = Transition(rate=1.0, inputs=[go2], outputs=[done2])
    served2 = Place(inputs=[done2])
    control = Controller(ctrl=(go2.enabled,), extl=(served2.count,))
    trace = simulate(compose(control, serve2, served2), horizon=20.0, seed=1)
    assert trace.series(served2.count)[-1] == 2 and len(trace) > 5


def test_scale_takes_real_counts_only():
    dth = Arc("consumption")
    pop = Place(initial=5, outputs=[dth])
    with pytest.raises(TypeError, match="real count"):
        Transition(rate=1.0, inputs=[dth], scale=[pop])


def test_a_real_count_scales_the_rate():
    # a transition scaled by a place of two tokens is one at twice the rate: same draws, same times
    def net(rate, scale, count=None):
        en, out = Arc("enabling"), Arc("production")
        pop = Place(initial=2, outputs=[en], count=count)
        ticks = Place(inputs=[out])
        tick = Transition(rate=rate, inputs=[en], outputs=[out], scale=[pop] if scale else [])
        return compose(tick, pop, ticks), ticks

    scaled, ticks = net(1.0, True, count=Var(Real([1, 1])))
    plain, ticks2 = net(2.0, False)
    one, two = simulate(scaled, horizon=20.0, seed=3), simulate(plain, horizon=20.0, seed=3)
    assert one.times == two.times and len(one) > 20
    assert one.series(ticks.count) == two.series(ticks2.count)


def _chain(a0=3, b0=1):
    # A -TAB-> B -TBC-> C, as one net with the place B open, and as two closed nets
    a_out, b_in = Arc("consumption"), Arc("production")
    b_out, c_in = Arc("consumption"), Arc("production")
    TAB = Transition(1.0, inputs=[a_out], outputs=[b_in], name="TAB")
    TBC = Transition(1.0, inputs=[b_out], outputs=[c_in], name="TBC")
    A = Place(a0, outputs=[a_out], name="A")
    B = Place(b0, inputs=[b_in], outputs=[b_out], name="B")
    C = Place(inputs=[c_in], name="C")
    planned = compose(TAB, A, B, TBC, C)
    a_out, b_in = Arc("consumption"), Arc("production")
    b_out, c_in = Arc("consumption"), Arc("production")
    TAB2 = Transition(1.0, inputs=[a_out], outputs=[b_in], name="TAB")
    TBC2 = Transition(1.0, inputs=[b_out], outputs=[c_in], name="TBC")
    A2 = Place(a0, outputs=[a_out], name="A")
    B_ab = Place(b0, inputs=[b_in], name="B")
    B_bc = Place(b0, outputs=[b_out], name="B")
    C2 = Place(inputs=[c_in], name="C")
    return (planned, A, B, C), (TAB2, A2, B_ab), (TBC2, B_bc, C2)


def test_fused_places_rebuild_the_planned_net():
    (planned, A, B, C), (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    B2 = fused(B_ab, B_bc)
    assert B2.count is B_ab.count and B2.name == "B" and B2.initial == 1
    assert B2.inputs == B_ab.inputs and B2.outputs == B_bc.outputs
    rebuilt = compose(TAB, A2, B2, TBC, C2)
    one, two = simulate(planned, horizon=15.0, seed=1), simulate(rebuilt, horizon=15.0, seed=1)
    assert one.times == two.times
    for p, q in zip((A, B, C), (A2, B2, C2)):
        assert one.series(p.count) == two.series(q.count)
    assert two.series(B2.count)[-1] == 0 and two.series(C2.count)[-1] == 4


def test_place_fusion_joins_two_closed_nets():
    (planned, A, B, C), (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    netAB, netBC = compose(TAB, A2, B_ab), compose(TBC, B_bc, C2)
    fused_net = place_fusion(netAB, netBC, pairs=[(B_ab, B_bc)])
    assert set(fused_net.prvt) == {TAB.clock, TBC.clock} and list(fused_net.extl) == [TIME]
    assert B_bc.count not in set(fused_net.ctrl) and B_ab.count in set(fused_net.ctrl)
    one, two = simulate(planned, horizon=15.0, seed=1), simulate(fused_net, horizon=15.0, seed=1)
    assert one.times == two.times
    for p, q in zip((A, B, C), (A2, B_ab, C2)):
        assert one.series(p.count) == two.series(q.count)


def test_place_fusion_checks_its_pairs():
    _, (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    netAB, netBC = compose(TAB, A2, B_ab), compose(TBC, B_bc, C2)
    with pytest.raises(TypeError, match="not an output place"):
        place_fusion(netAB, netBC, pairs=[(B_bc, B_ab)])
    with pytest.raises(TypeError, match="not an input place"):
        place_fusion(netAB, netBC, pairs=[(B_ab, C2)])
    with pytest.raises(TypeError, match="of places"):
        place_fusion(netAB, netBC, pairs=[(B_ab, TBC)])
    with pytest.raises(ValueError, match="in 0 of the modules"):
        place_fusion(netAB, pairs=[(B_ab, B_bc)])
    with pytest.raises(ValueError, match="in 2 of the modules"):
        place_fusion(netAB, netBC, netBC, pairs=[(B_ab, B_bc)])
    with pytest.raises(ValueError, match="same module"):
        place_fusion(compose(netAB, netBC), pairs=[(B_ab, B_bc)])
    with pytest.raises(ValueError, match="two pairs"):
        place_fusion(netAB, netBC, pairs=[(B_ab, B_bc), (B_ab, B_bc)])


def test_place_fusion_refuses_a_reader_of_the_dropped_place():
    class Watch(Module):
        def init(self, n):
            return False

        def update(self, seen, n):
            return n >= 1

    _, (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    flag = Var(Bool([1, 1]))
    netAB, netBC = compose(TAB, A2, B_ab), compose(TBC, B_bc, C2, Watch(ctrl=(flag,), extl=(B_bc.count,)))
    with pytest.raises(ValueError, match="still read after the fusion"):
        place_fusion(netAB, netBC, pairs=[(B_ab, B_bc)])
    # the same watch on the place that is kept goes through
    netBC = compose(TBC, B_bc, C2, Watch(ctrl=(flag,), extl=(B_ab.count,)))
    assert flag in set(place_fusion(netAB, netBC, pairs=[(B_ab, B_bc)]).ctrl)


def test_fusing_checks_its_places():
    _, (_, _, B_ab), (_, B_bc, _) = _chain()
    assert fused(B_ab, Place(3, outputs=B_bc.outputs), initial=1).initial == 1
    with pytest.raises(ValueError, match="disagree"):
        fused(B_ab, Place(3, outputs=B_bc.outputs))
    with pytest.raises(TypeError, match="at least two"):
        fused(B_ab)
    with pytest.raises(TypeError, match="places"):
        fused(B_ab, B_bc.count)
    with pytest.raises(ValueError, match="twice"):
        fused(B_ab, Place(1, inputs=B_ab.inputs))


def test_bad_arguments_raise():
    prod, cons = Arc("production"), Arc("consumption")
    with pytest.raises(TypeError, match="rate"):
        Transition(rate=0, outputs=[prod])
    with pytest.raises(TypeError, match="rate"):
        Transition(rate=Var(Real([1, 1])), outputs=[prod])
    with pytest.raises(TypeError, match="time reference"):
        Transition(rate=1.0, t=Var(Int([1, 1])), outputs=[prod])
    with pytest.raises(TypeError, match="at least one arc"):
        Transition(rate=1.0)
    with pytest.raises(TypeError, match="cannot be a production"):
        Transition(rate=1.0, inputs=[prod])
    with pytest.raises(TypeError, match="cannot be a consumption"):
        Place(inputs=[cons])
    with pytest.raises(TypeError, match="are arcs"):
        Place(inputs=[Var(Event())])
    with pytest.raises(TypeError, match="tokens"):
        Place(initial=-1, inputs=[prod])
    with pytest.raises(TypeError, match="at least one"):
        Place()
    with pytest.raises(ValueError, match="twice"):
        Place(inputs=[prod, prod])
    with pytest.raises(TypeError, match="count"):
        Place(inputs=[prod], count=Var(Bool([1, 1])))
