"""The scalar theory `reactor.event`: its sort, and its operations, built and matched as
those of the matrix theories, from the parameters their sorts do not determine, then
their domain, and optionally their codomain."""

import pytest
import reactor
from reactor import Havoc, Skip, T, Term, Wire
from reactor.bool import Bool
from reactor.zero import Real0
from reactor.event import Event, Xor
import reactor.event as event_

COND = Bool([1, 1])


def test_each_event_is_its_own_sort():
    e, f = Event(), Event()
    assert e != f and str(e) != str(f)
    # equal to itself, and hashable, as a sort
    assert e == e and len({e, e, f}) == 2
    assert str(e).startswith("Event#")
    match e:
        case Event():
            pass
        case _:
            pytest.fail("an event matches by nothing")


def test_the_scalar_sort_is_discrete():
    assert T(Event()) == Real0() and Event().tangent() == Real0()


def test_the_sort_is_in_the_namespace_of_its_theory():
    assert Event.__module__ == event_.__name__ == "reactor.event"
    assert reactor.event is event_


def test_the_exclusive_or_of_an_event_is_typed_by_its_domain():
    ev, other = Event(), Event()
    # the difference of two values of an event, and its shift by a boolean, in either order
    cases = [
        ([ev, ev], COND, [other, other]),
        ([ev, COND], ev, [other, COND]),
        ([COND, ev], ev, [COND, other]),
    ]
    for dom, cod, dom_of_other in cases:
        op = Xor(dom)
        assert (op.dom, op.cod) == (tuple(dom), (cod,))
        # the codomain, given, must be the one it writes: not another event
        assert Xor(dom, cod) == op
        with pytest.raises(ValueError):
            Xor(dom, other)
        match op:
            case Xor(d, [c]):
                assert (d, c) == (tuple(dom), cod)
        # each is of its event
        assert op != Xor(dom_of_other)
    # each typing is its own operation
    assert Xor([ev, COND]) != Xor([COND, ev]) != Xor([ev, ev])
    # the values of two events never meet, and no event is made of booleans
    for dom in [[ev, other], [COND, COND], [ev, Bool([2, 2])]]:
        with pytest.raises(ValueError):
            Xor(dom)


def test_the_scalar_sort_and_operations_go_through_terms():
    ev = Event()
    for op, read, write in [
        (Xor([ev, COND]), [Wire(ev), Wire(COND)], [Wire(ev)]),
        (Xor([ev, ev]), [Wire(ev), Wire(ev)], [Wire(COND)]),
        (Havoc(ev), [], [Wire(ev)]),
        (Skip(ev), [Wire(ev)], [Wire(ev)]),
    ]:
        term = Term(op, write, read) if read else Term(op, write)
        assert term.itype == op
