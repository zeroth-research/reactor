"""Stochastic Petri nets through `reactor.petri`: arcs carry the firing and the enabling,
transitions and places are modules composed like any other, their blocks are the
hand-written ones, and places net their arcs."""

import pytest

from reactor import Module as compose
from reactor import Var
from reactor.bool import Bool
from reactor.event import Event
from reactor.int import Int
from reactor.petri import TIME, Arc, Place, Transition, fused, place_fusion
from reactor.real import Real
from reactor.sugar import Havoc, Module, Zero, d, expr, ite, recv


def birth_death(lam=2.0, mu=1.0, t=TIME):
    bth, dth = Arc("production"), Arc("consumption")
    birth = Transition(rate=lam, t=t, outputs=[bth], name="b")
    death = Transition(rate=mu, t=t, inputs=[dth], name="d")
    queue = Place(initial=0, inputs=[bth], outputs=[dth], name="n")
    return compose(birth, death, queue), queue, birth, death, bth, dth


def _ops(block):
    return sorted(type(t.itype).__name__ for t in block)


def test_birth_death_is_an_open_net_over_time():
    net, queue, birth, death, bth, dth = birth_death()
    assert net.open() and set(net.extl) == {TIME}
    assert set(net.prvt) == {birth.clock, death.clock}
    assert set(net.intf) == {bth.fired, dth.fired, dth.enabled, queue.count}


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
    """A transition written out: an arbitrary value arms the clock, the clock runs down
    against the time, and the events shift by the firing."""
    a = Arc("consumption")
    tr = Transition(rate=1.5, inputs=[a])

    class Hand(Module):
        def init(self, t, en):
            return expr(Havoc, sort=Real([1, 1])), Havoc

        def update(self, clk, ev, t, en):
            expired = clk <= 0
            fires = expired & en
            return ite(expired, expr(Havoc, sort=Real([1, 1])), clk), ev ^ fires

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
    assert n in set(net.intf)


def test_the_time_reference_defaults_to_TIME():
    net, queue, birth, *_ = birth_death()
    assert birth.t is TIME and list(net.extl) == [TIME]
    other = Var(Real([1, 1]))
    net2, *_ = birth_death(t=other)
    assert list(net2.extl) == [other]


def test_an_enabling_arc_reads_no_firing():
    key, done = Arc("enabling"), Arc("production")
    work = Transition(rate=2.0, inputs=[key], outputs=[done])
    keys, finished = Place(initial=1, outputs=[key]), Place(inputs=[done])
    assert set(keys.extl) == set()
    assert set(work.extl) == {TIME, key.enabled} and set(finished.extl) == {done.fired}


def test_a_place_nets_several_arcs():
    ins, out = (Arc("production"), Arc("production")), Arc("consumption")
    a, b = (Transition(rate=1.0, outputs=[arc]) for arc in ins)
    c = Transition(rate=1.0, inputs=[out])
    p = Place(inputs=ins, outputs=[out])
    net = compose(a, b, c, p)
    assert set(net.prvt) == {a.clock, b.clock, c.clock}
    assert set(p.extl) == {ins[0].fired, ins[1].fired, out.fired}
    assert set(net.intf) == {*p.extl, out.enabled, p.count}


def test_a_join_reads_every_input():
    part, machine, done = Arc("consumption"), Arc("consumption"), Arc("production")
    work = Transition(rate=1.0, inputs=[part, machine], outputs=[done])
    assert set(work.extl) == {TIME, part.enabled, machine.enabled}
    assert set(work.ctrl) == {work.clock, part.fired, machine.fired, done.fired}


def test_an_enabling_arc_with_no_place_is_a_control():
    go, done = Arc("enabling"), Arc("production")
    serve = Transition(rate=1.0, inputs=[go], outputs=[done])
    served = Place(inputs=[done])
    net = compose(serve, served)
    assert set(net.extl) == {TIME, go.enabled}


def test_scale_waits_for_the_cast():
    dth = Arc("consumption")
    pop = Place(initial=5, outputs=[dth])
    with pytest.raises(NotImplementedError, match="integer to a real"):
        Transition(rate=1.0, inputs=[dth], scale=[pop])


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
    assert len(rebuilt.atoms) == len(planned.atoms)
    for block in ("init", "update"):
        assert _ops(getattr(B2.atoms[0], block)) == _ops(getattr(B.atoms[0], block))


def test_place_fusion_glues_two_closed_nets():
    (planned, A, B, C), (TAB, A2, B_ab), (TBC, B_bc, C2) = _chain()
    netAB, netBC = compose(TAB, A2, B_ab), compose(TBC, B_bc, C2)
    glued = place_fusion(netAB, netBC, pairs=[(B_ab, B_bc)])
    assert set(glued.prvt) == {TAB.clock, TBC.clock} and list(glued.extl) == [TIME]
    assert B_bc.count not in set(glued.ctrl) and B_ab.count in set(glued.ctrl)
    assert len(glued.atoms) == len(planned.atoms)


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
        Place(inputs=[prod], count=Var(Real([1, 1])))
