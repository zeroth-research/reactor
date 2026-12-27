"""The theory `reactor.enum`: its sort, an enumeration, and its operations, built and
matched as those of the other theories, from the parameters their sorts do not
determine, then their domain, and optionally their codomain."""

import re

import pytest
import reactor
from reactor import Skip, T, Term, Wire
from reactor.bool import Bool
from reactor.zero import Real0
from reactor.enum import Enum, Eq, Member, Ne, Select
import reactor.enum as enum_

COND = Bool([1, 1])


def test_an_enumeration_is_built_from_the_names_of_its_members():
    Enum("idle", "busy", "done")
    Enum(*["on", "off"])
    # of identifiers, but at least one
    Enum("my_state", "state2", "State_2")
    with pytest.raises(ValueError, match="at least one member"):
        Enum()
    # a string is one name, not its characters
    assert [m.name for m in Enum("idle")] == ["idle"]
    # the members are distinct
    with pytest.raises(ValueError):
        Enum("idle", "busy", "idle")
    # the names are identifiers
    for name in ["my-state", "two words", "", "2nd", "état"]:
        with pytest.raises(ValueError, match="not an identifier"):
            Enum("idle", name)
    # the names starting and ending with underscores are reserved, as the dunders
    for name in ["__len__", "__match_args__", "_len_", "_"]:
        with pytest.raises(ValueError, match="reserved"):
            Enum("idle", name)
    # the names are strings, each an argument: not a list of them
    for members in [(1, 2), (["idle", "busy"],)]:
        with pytest.raises(TypeError):
            Enum(*members)


def test_each_enumeration_is_its_own_sort():
    e, f = Enum("on", "off"), Enum("on", "off")
    assert e != f and str(e) != str(f)
    # equal to itself, and hashable, as a sort
    assert e == e and len({e, e, f}) == 2
    # written by its identity, a plain symbol
    assert re.fullmatch(r"Enum\d+", str(e)) and re.fullmatch(r"Enum\d+", str(f))
    # represented in angle brackets, as building it again is another enumeration
    assert repr(e) == f"<reactor.enum {e}>"
    match e:
        case Enum():
            pass
        case _:
            pytest.fail("an enumeration matches by nothing")


def test_the_sort_is_discrete():
    e = Enum("on", "off")
    assert T(e) == Real0()


def test_the_sort_is_in_the_namespace_of_its_theory():
    assert Enum.__module__ == enum_.__name__ == "reactor.enum"
    assert reactor.enum is enum_


def test_an_enumeration_gives_its_members_as_its_attributes():
    e, f = Enum("idle", "busy"), Enum("idle", "busy")
    # each by its name, an operation of the theory
    assert isinstance(e.idle, Member) and isinstance(e.busy, Member)
    assert (e.idle.name, e.busy.name) == ("idle", "busy")
    # the same member each time, and the one built from its name
    assert e.busy == e.busy == getattr(e, "busy") == Member("busy", e)
    # each of its name, and of its enumeration: not the member of another, even of its name
    assert e.idle != e.busy and e.idle != f.idle
    assert e.idle.cod == (e,) and f.idle.cod == (f,)
    # the members it declares only
    with pytest.raises(AttributeError):
        e.done
    assert hasattr(e, "idle") and not hasattr(e, "done")
    # of any name, those of the methods of other classes too
    g = Enum("tangent", "mro", "_x", "x_")
    assert [getattr(g, n).name for n in ["tangent", "mro", "_x", "x_"]] == ["tangent", "mro", "_x", "x_"]
    # the members are not set
    with pytest.raises(AttributeError):
        e.idle = e.busy


def test_an_enumeration_gives_its_members_by_their_names_as_its_items():
    e = Enum("idle", "busy")
    assert e["idle"] == e.idle and e["busy"] == Member("busy", e)
    # the members it declares only, by their names only
    with pytest.raises(KeyError):
        e["done"]
    with pytest.raises(TypeError):
        e[0]
    # of any name
    g = Enum("tangent", "_x")
    assert [g[n].name for n in ["tangent", "_x"]] == ["tangent", "_x"]


def test_a_member_reads_nothing_and_writes_its_enumeration():
    e, f = Enum("idle", "busy"), Enum("idle", "busy")
    for m, name in [(e.busy, "busy"), (e.idle, "idle"), (Member("busy", e), "busy")]:
        assert (m.name, m.dom, m.cod) == (name, (), (e,))
        # written qualified by its enumeration, as Python's enum members are
        assert str(m) == f"{e}.{name}" and repr(m) == f"<reactor.enum {e}.{name}>"
        match m:
            case Member(n, [c]):
                assert (n, c) == (name, e)
    # built from its name and its codomain, as the other operations, it is the attribute
    assert Member("busy", e) == e.busy and Member("busy", e) != f.busy
    with pytest.raises(ValueError):
        Member("done", e)
    # the codomain is an enumeration
    with pytest.raises(TypeError):
        Member("busy", COND)


def test_the_comparisons_read_two_values_of_one_enumeration():
    e, f = Enum("idle", "busy"), Enum("idle", "busy")
    for cls in [Eq, Ne]:
        op = cls([e, e])
        assert (op.dom, op.cod) == ((e, e), (COND,))
        # it reads what the members write
        assert op.dom == e.idle.cod + e.busy.cod
        assert str(op) == cls.__name__
        # the codomain, given, must be the one it writes
        assert cls([e, e], COND) == op
        for cod in [e, Bool([2, 2])]:
            with pytest.raises(ValueError):
                cls([e, e], cod)
        match op:
            case cls(d, [c]):
                assert (d, c) == ((e, e), COND)
        # each is of its enumeration
        assert op != cls([f, f])
        # not of two enumerations, even of the same names
        with pytest.raises(ValueError):
            cls([e, f])
        # nor of other sorts
        with pytest.raises(TypeError):
            cls([e, COND])


def test_the_sort_goes_through_terms():
    e = Enum("idle", "busy")
    for op, read, write in [
        (Skip(e), [Wire(e)], [Wire(e)]),
    ]:
        term = Term(op, write, read) if read else Term(op, write)
        assert term.itype == op


def test_an_enumeration_iterates_over_its_members_in_the_order_of_their_declaration():
    e = Enum("idle", "busy", "done")
    assert list(e) == [e.idle, e.busy, e.done]
    assert [m.name for m in e] == ["idle", "busy", "done"]
    assert len(e) == 3


def test_a_member_is_hashable_consistently_with_its_equality():
    e, f = Enum("idle", "busy"), Enum("idle", "busy")
    # the same member, however got, hashes as itself
    assert hash(e.idle) == hash(e["idle"]) == hash(Member("idle", e))
    assert len({e.idle, e["idle"], e.busy, f.idle}) == 3
    # a key of a dictionary, as a member of its enumeration only
    names = {m: m.name for m in e}
    assert names[e.busy] == "busy" and f.busy not in names



def test_the_select_of_an_enumeration_reads_a_value_and_chooses_its_member():
    e = Enum("idle", "busy", "done")
    op = Select(e)
    assert type(op).__module__ == "reactor.enum"
    assert op.dom == (e,)
    # its codomain is the finite type of the members, one empty tuple for each
    assert op.cod == ((), (), ())
    match op:
        case Select(dom, cod):
            assert (dom, cod) == ((e,), ((), (), ()))
    assert op == Select(e)
    assert op != Select(Enum("idle", "busy", "done"))
    assert str(op) == "Select"
