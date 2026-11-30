"""Stochastic Petri nets through `zrth.petri`: arcs carry the firing and the enabling,
transitions and places are modules composed like any other, the birth-death net equals the
hand-written example, and places net their arcs."""

import pytest

from zrth import SPN, Clock, Event, Nat, Real, Var
from zrth import Module as compose
from zrth.petri import TIME, Arc, Place, Transition, fused, place_fusion
from zrth.simulate import Simulation, simulate
from zrth.sugar import Module, X, d, exp, ite


def birth_death(lam=2.0, mu=1.0, t=TIME):
    bth, dth = Arc("production"), Arc("consumption")
    birth = Transition(rate=lam, t=t, outputs=[bth], name="b")
    death = Transition(rate=mu, t=t, inputs=[dth], name="d")
    queue = Place(initial=0, inputs=[bth], outputs=[dth], name="n")
    return compose(birth, death, queue), queue, birth, death, bth, dth


def _ops(block):
    return sorted(type(t.itype).__name__.removeprefix("SPN_") for t in block)


def _fired(trace, i, arc):
    return trace.states[i][arc.fired] != trace.before[i][arc.fired]


def test_birth_death_is_the_example_net():
    """The example's net, with the enabling of the death as an explicit Bool: the birth
    transition op for op, and the same seeded run."""
    from zrth.examples import birth_death as bd

    net, queue, birth, death, bth, dth = birth_death()
    for block in ("init", "update", "delay"):
        assert _ops(getattr(birth.atoms[0], block)) == _ops(getattr(bd.birth.atoms[0], block))
    assert net.open() and set(net.extl) == {TIME}
    assert set(net.prvt) == {birth.clock, death.clock}
    assert set(net.intf) == {bth.fired, dth.fired, dth.enabled, queue.count}

    ours = simulate(net, horizon=50.0, seed=3)
    theirs = simulate(bd.system, t=bd.t, horizon=50.0, seed=3)
    assert ours.times == theirs.times and ours.series(queue.count) == theirs.series(bd.n)


def test_arcs_carry_the_firing_and_the_enabling():
    prod, cons = Arc("production"), Arc("consumption")
    assert prod.to_place and prod.enabled is None and prod.fired.dtype == Event()
    assert not cons.to_place and cons.consumes and cons.enabled is not None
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
    t = Var(Clock())
    a = Arc("production")
    tr = Transition(rate=1.5, t=t, outputs=[a])
    assert isinstance(tr, Transition) and tr.rate == 1.5 and tr.t is t
    assert set(tr.ctrl) == {tr.clock, a.fired} and set(tr.extl) == {t}
    assert list(tr.prvt) == [tr.clock] and list(tr.intf) == [a.fired]
    pl = Place(initial=3, inputs=[a])
    assert isinstance(pl, Place) and pl.initial == 3 and set(pl.ctrl) == {pl.count}
    assert set(pl.extl) == {a.fired} and pl.inputs == (a,) and pl.outputs == ()
    assert "Transition(" in repr(tr) and "Place(" in repr(pl) and "Arc(" in repr(a)


def test_a_place_controls_a_given_count():
    n, a = Var(Nat()), Arc("production")
    pl = Place(initial=2, inputs=[a], count=n)
    assert pl.count is n and set(pl.ctrl) == {n}
    net = compose(Transition(rate=1.0, outputs=[a]), pl)
    trace = simulate(net, horizon=5.0, seed=1)
    assert trace.series(n)[0] == 2 and trace.series(n)[-1] > 2


def test_the_time_reference_defaults_to_TIME():
    net, queue, birth, *_ = birth_death()
    assert birth.t is TIME and list(net.extl) == [TIME]
    other = Var(Clock())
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
    # two producers into one place, one consumer out of it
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
            return 1.0, False

        def next(self, clk, ev, t):
            fires = clk == 0
            return ite(fires, 1.0, clk), ite(fires, ~ev, ev)

        def flow(self, clk, ev, t):
            return ite(clk >= 0, -1 * d(t), None), 0

    arc = Arc("production")
    clk = Var(Clock())
    tick = Tick(theory=SPN, ctrl=(clk, arc.fired), extl=(TIME,))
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

        def next(self, go, n):
            return X(n) < 2  # awaiting the place: the decision follows the count of the round

    go2, done2 = Arc("enabling"), Arc("production")
    serve2 = Transition(rate=1.0, inputs=[go2], outputs=[done2])
    served2 = Place(inputs=[done2])
    control = Controller(theory=SPN, ctrl=(go2.enabled,), extl=(served2.count,))
    trace = simulate(compose(control, serve2, served2), horizon=20.0, seed=1)
    assert trace.series(served2.count)[-1] == 2 and len(trace) > 5


def sir(beta=2.0, gamma=1.0, n=100, i0=1, u=None):
    """S + I -> 2I at rate beta/n per pair, I -> R at rate gamma per infected; `u`, a
    `Var(Real([1, 1]))`, scales the infection rate."""
    s_out, i_in = Arc("consumption"), Arc("production")
    i_out, r_in = Arc("consumption"), Arc("production")
    s = Place(initial=n - i0, outputs=[s_out], name="S")
    i = Place(initial=i0, inputs=[i_in], outputs=[i_out], name="I")
    r = Place(initial=0, inputs=[r_in], name="R")
    scale = [s, i] if u is None else [s, i, u]
    infect = Transition(rate=beta / n, inputs=[s_out], outputs=[i_in], scale=scale, name="infect")
    recover = Transition(rate=gamma, inputs=[i_out], outputs=[r_in], scale=[i], name="recover")
    return compose(s, i, r, infect, recover), s, i, r, infect, recover


def test_scale_reads_the_counts_into_the_flow():
    net, s, i, r, infect, recover = sir()
    assert set(infect.extl) == {TIME, infect.inputs[0].enabled, s.count, i.count}
    assert set(recover.extl) == {TIME, recover.inputs[0].enabled, i.count}
    assert infect.scale == (s, i) and recover.scale == (i,)
    assert _ops(infect.atoms[0].delay).count("ClkScale") == 2
    assert _ops(recover.atoms[0].delay).count("ClkScale") == 1
    assert net.open() and set(net.extl) == {TIME}


def test_scale_is_the_hand_written_transition():
    """The infection as a module written out: the same ops, the same seeded epidemic."""
    net, s, i, r, infect, recover = sir()
    s_out, i_in = infect.inputs[0], infect.outputs[0]

    class Infect(Module):
        def init(self, t, en, ns, ni):
            return exp(0.02), False, False

        def next(self, clk, f_s, f_i, t, en, ns, ni):
            expired = clk == 0
            fires = expired & en
            return ite(expired, exp(0.02), clk), ite(fires, ~f_s, f_s), ite(fires, ~f_i, f_i)

        def flow(self, clk, f_s, f_i, t, en, ns, ni):
            return ite(clk >= 0, ni * (ns * (-1 * d(t))), None), 0, 0

    hand = Infect(
        theory=SPN,
        ctrl=(Var(Clock()), s_out.fired, i_in.fired),
        extl=(TIME, s_out.enabled, s.count, i.count),
    )
    assert _ops(hand.atoms[0].delay) == _ops(infect.atoms[0].delay)
    assert _ops(hand.atoms[0].update) == _ops(infect.atoms[0].update)


def test_an_epidemic_runs_its_course():
    net, s, i, r, infect, recover = sir(n=50)
    s_out = infect.inputs[0]
    trace = simulate(net, horizon=100.0, seed=5)
    assert trace.quiescent and trace.series(i.count)[-1] == 0
    assert all(a + b + c == 50 for a, b, c in zip(*(trace.series(p.count) for p in (s, i, r))))
    assert trace.series(r.count)[-1] >= 1 and trace.series(s.count)[-1] < 49
    # nothing fires once the infected are gone: the scaled clocks stand still
    last = trace.times[-2]
    assert not any(_fired(trace, j, s_out) for j, t in enumerate(trace.times) if t > last)


def test_a_real_input_scales_the_rate():
    """The infection under control: `u` is a driven input of the net, 0 stops the epidemic,
    and the same seed with `u == 1` is the uncontrolled run."""
    u = Var(Real([1, 1]))
    net, s, i, r, infect, recover = sir(n=50, u=u)
    assert infect.scale[-1] is u and u in infect.extl and set(net.extl) == {TIME, u}
    assert _ops(infect.atoms[0].delay).count("ClkScaleReal") == 1

    plain, *_ = sir(n=50)
    free = simulate(plain, horizon=100.0, seed=5)
    controlled = simulate(net, horizon=100.0, seed=5, policy=lambda time, state: {u: 1.0})
    assert controlled.times == free.times and controlled.series(r.count)[-1] >= 1

    trace = Simulation(net, policy=lambda time, state: {u: 0.0}).run(horizon=50.0).trace
    assert set(trace.series(s.count)) == {49} and trace.series(r.count)[-1] == 1
    # an infection follows the moment the control is lifted and the infected still here
    sim = Simulation(net, policy=lambda time, state: {u: 1.0 if time >= 50.0 else 0.0})
    trace = sim.run(horizon=200.0).trace
    infections = [t for j, t in enumerate(trace.times) if j and _fired(trace, j, infect.inputs[0])]
    assert all(t > 50.0 for t in infections)


def test_a_scaled_rate_is_per_token():
    """Pure death at rate mu per token: the time to extinction of `n` tokens has mean
    H_n / mu, the sum of the rates' reciprocals, which a per-transition rate could not give."""
    n, mu, seeds = 50, 1.0, 30
    deaths = []
    for seed in range(seeds):
        dth = Arc("consumption")
        pop = Place(initial=n, outputs=[dth])
        death = Transition(rate=mu, inputs=[dth], scale=[pop])
        trace = simulate(compose(pop, death), horizon=50.0, seed=seed)
        assert trace.quiescent and trace.series(pop.count)[-1] == 0
        deaths.append(trace.times[-2])
    harmonic = sum(1 / k for k in range(1, n + 1)) / mu
    assert abs(sum(deaths) / seeds - harmonic) < 0.8  # ~3.5 standard errors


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


def test_place_fusion_glues_two_closed_nets():
    (planned, A, B, C), (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    netAB, netBC = compose(TAB, A2, B_ab), compose(TBC, B_bc, C2)
    glued = place_fusion(netAB, netBC, pairs=[(B_ab, B_bc)])
    assert set(glued.prvt) == {TAB.clock, TBC.clock} and list(glued.extl) == [TIME]
    assert B_bc.count not in set(glued.ctrl) and B_ab.count in set(glued.ctrl)
    one, two = simulate(planned, horizon=15.0, seed=1), simulate(glued, horizon=15.0, seed=1)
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
        Transition(rate=Var(Clock()), outputs=[prod])
    with pytest.raises(TypeError, match="time reference"):
        Transition(rate=1.0, t=Var(Clock(1)), outputs=[prod])
    with pytest.raises(TypeError, match="at least one arc"):
        Transition(rate=1.0)
    with pytest.raises(TypeError, match="scale lists places and Var"):
        Transition(rate=1.0, outputs=[prod], scale=[Var(Nat())])
    with pytest.raises(TypeError, match="scale lists places and Var"):
        Transition(rate=1.0, outputs=[prod], scale=[Var(Real([2, 1]))])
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
        Place(inputs=[prod], count=Var(Real([1, 1])))
