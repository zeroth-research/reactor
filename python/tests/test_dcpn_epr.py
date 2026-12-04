"""Tests for the EPR encoding of LIA-colored Petri nets (``reactor.dcpn.epr``).

Covers:

- the signature: the ``token`` and ``place`` sorts, place names, and the pre-
  and post-state vocabularies of colour functions and external inputs;
- the translation of ``guard``, ``produce`` and ``update`` to Z3 terms over
  colour functions, in the net's own Z3 context.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import z3

from reactor import Bool, Int, LIA, Var
from reactor.dcpn import DCPN, GuardedTransition, ImmediateTransition, Place, obj
from reactor.dcpn.epr import (
    EPRVocabulary, _signature, _translate, guard_term, produce_terms, update_terms,
)
from reactor.expr import ite
from reactor.reactor import Combinatorial, Wire


INT = Int([1, 1])
BOOL = Bool([1, 1])


def _net(*places, transitions=()):
    return DCPN(theory=LIA, places=places, transitions=transitions)


def _valid(formula):
    solver = z3.Solver(ctx=formula.ctx)
    solver.add(z3.Not(formula))
    return solver.check() == z3.unsat


def _assert_equivalent(actual, expected):
    """Assert that two object arrays of Z3 terms are equal element-wise."""
    assert actual.shape == expected.shape
    for a, e in zip(actual.flat, expected.flat):
        assert _valid(a == e), f"{a} is not equivalent to {e}"


def _column(*terms):
    result = np.empty((len(terms), 1), dtype=object)
    for i, term in enumerate(terms):
        result[i, 0] = term
    return result


def _scalar(term):
    return _column(term)


increment = Var(INT)
amount = Var(Int([2, 1]))


@obj(extl=(increment,))
class Work(Place):
    progress = Var(INT)

    def update(self, progress, increment):
        return (progress + increment,)


@obj
class Flag(Place):
    count = Var(INT)
    ok = Var(BOOL)


@obj(extl=(amount,))
class Moving(Place):
    position = Var(Int([2, 1]))

    def update(self, position, amount):
        return (position + amount,)


@obj
class Finished(Place):
    pass


# ---------------------------------------------------------------------------
# Signature
# ---------------------------------------------------------------------------


def test_signature_sorts_and_places():
    sig = _signature(_net(Work, Flag, Finished))
    assert sig.token_sort.ctx is sig.ctx
    assert sig.token_sort.name() == "token"
    assert sig.place_sort.name() == "place"
    assert [str(sig.place_const[p]) for p in (None, Work, Flag, Finished)] == [
        "absent", "Work", "Flag", "Finished",
    ]
    for vocab in (sig.pre, sig.post):
        assert isinstance(vocab, EPRVocabulary)
        assert vocab.at.domain(0) == sig.token_sort
        assert vocab.at.range() == sig.place_sort
    assert sig.pre.at.name() == "at"
    assert sig.post.at.name() == "at'"


def test_place_names_are_unique():
    class Shared(Place):
        pass

    class absent(Place):  # noqa: N801 - clashes with the absent place on purpose
        pass

    first, second, third = Shared(), Shared(), absent()
    sig = _signature(_net(first, second, third))
    assert [str(sig.place_const[p]) for p in (None, first, second, third)] == [
        "absent", "Shared#1", "Shared#2", "absent#1",
    ]


def test_color_functions():
    sig = _signature(_net(Work, Flag, Moving, Finished))
    pre, post = sig.pre, sig.post

    progress = pre.color[Work].progress
    assert isinstance(progress, z3.FuncDeclRef)
    assert progress.name() == "Work.progress"
    assert progress.domain(0) == sig.token_sort
    assert progress.range() == z3.IntSort(sig.ctx)
    assert post.color[Work].progress.name() == "Work.progress'"

    assert pre.color[Flag].ok.range() == z3.BoolSort(sig.ctx)
    assert pre.color[Flag].count.range() == z3.IntSort(sig.ctx)

    position = pre.color[Moving].position
    assert isinstance(position, np.ndarray)
    assert position.shape == (2, 1)
    assert [f.name() for f in position.flat] == ["Moving.position[0,0]", "Moving.position[1,0]"]

    assert pre.color[Finished] == Finished.Color()
    assert pre.functions[Finished] == ()


def test_color_tuple():
    sig = _signature(_net(Work, Moving, Finished))
    t = z3.Const("t", sig.token_sort)
    progress, = sig.pre.color_tuple(Work, t)
    _assert_equivalent(progress, _scalar(sig.pre.color[Work].progress(t)))
    position, = sig.post.color_tuple(Moving, t)
    _assert_equivalent(position, _column(*(f(t) for f in sig.post.color[Moving].position.flat)))
    assert sig.pre.color_tuple(Finished, t) == ()


def test_signatures_use_separate_contexts():
    first, second = _signature(_net(Work)), _signature(_net(Work, Flag))
    assert first.ctx is not second.ctx
    assert first.place_sort.name() == second.place_sort.name() == "place"


def test_external_inputs():
    other = Var(INT)

    @obj(extl=(increment, other))
    class Shares(Place):
        pass

    sig = _signature(_net(Work, Moving, Shares))
    # one set of constants per Var, shared by the places reading it
    assert set(sig.pre.extl) == {increment, amount, other}
    assert sig.pre.extl[increment].shape == (1, 1)
    assert sig.pre.extl[amount].shape == (2, 1)
    assert sig.pre.extl[increment][0, 0].sort() == z3.IntSort(sig.ctx)
    assert not sig.pre.extl[increment][0, 0].eq(sig.post.extl[increment][0, 0])
    assert sig.pre.extl_tuple(Shares) == (sig.pre.extl[increment], sig.pre.extl[other])


# ---------------------------------------------------------------------------
# Translating user methods
# ---------------------------------------------------------------------------


def test_guard_with_linear_and_ite():
    @obj
    class Pair(GuardedTransition):
        inputs = (Work, Work)

        def guard(self, a, b):
            return ite(a.progress > b.progress, a.progress, 2 * b.progress) - 1 >= 3

    sig = _signature(_net(Work, transitions=(Pair,)))
    a, b = z3.Consts("a b", sig.token_sort)
    p = sig.pre.color[Work].progress
    guard = guard_term(sig.pre, Pair, (a, b))
    assert z3.is_bool(guard)
    assert _valid(guard == (z3.If(p(a) > p(b), p(a), 2 * p(b)) - 1 >= 3))


def test_guard_with_bool_colour():
    @obj
    class Check(GuardedTransition):
        inputs = (Flag,)

        def guard(self, token):
            return token.ok & ~(token.count < 0)

    sig = _signature(_net(Flag, transitions=(Check,)))
    b = z3.Const("b", sig.token_sort)
    color = sig.pre.color[Flag]
    guard = guard_term(sig.pre, Check, (b,))
    assert _valid(guard == z3.And(color.ok(b), color.count(b) >= 0))


def test_guard_returning_literal():
    @obj
    class Always(GuardedTransition):
        def guard(self):
            return True

    sig = _signature(_net(Work, transitions=(Always,)))
    assert _valid(guard_term(sig.pre, Always, ()))


def test_immediate_transition_guard_is_true():
    @obj
    class Source(ImmediateTransition):
        outputs = (Finished,)

        def produce(self):
            return (Finished.Color(),)

    sig = _signature(_net(Finished, transitions=(Source,)))
    guard = guard_term(sig.pre, Source, ())
    assert z3.is_true(guard)
    assert guard.ctx is sig.ctx


def test_produce_multiple_outputs():
    @obj
    class Split(ImmediateTransition):
        inputs = (Work, Flag)
        outputs = (Work, Finished, Flag)

        def produce(self, work, flag):
            return (
                Work.Color(progress=work.progress + flag.count),
                Finished.Color(),
                Flag.Color(count=7, ok=~flag.ok),
            )

    sig = _signature(_net(Work, Flag, Finished, transitions=(Split,)))
    w, f = z3.Consts("w f", sig.token_sort)
    p, color = sig.pre.color[Work].progress, sig.pre.color[Flag]
    work, finished, flag = produce_terms(sig.pre, Split, (w, f))
    progress, = work
    _assert_equivalent(progress, _scalar(p(w) + color.count(f)))
    assert finished == ()
    count, ok = flag
    _assert_equivalent(count, _scalar(z3.IntVal(7, sig.ctx)))
    _assert_equivalent(ok, _scalar(z3.Not(color.ok(f))))


def test_produce_without_outputs():
    @obj
    class Sink(ImmediateTransition):
        inputs = (Work,)

    @obj
    class SinkWithProduce(ImmediateTransition):
        inputs = (Work,)

        def produce(self, token):
            return ()

    sig = _signature(_net(Work, transitions=(Sink, SinkWithProduce)))
    t = z3.Const("t", sig.token_sort)
    assert produce_terms(sig.pre, Sink, (t,)) == ()
    assert produce_terms(sig.pre, SinkWithProduce, (t,)) == ()


def test_update_with_external_input():
    sig = _signature(_net(Work))
    t = z3.Const("t", sig.token_sort)
    progress, = update_terms(sig.pre, Work, t)
    _assert_equivalent(
        progress, _scalar(sig.pre.color[Work].progress(t) + sig.pre.extl[increment][0, 0]),
    )


def test_missing_update_keeps_colours():
    sig = _signature(_net(Flag))
    t = z3.Const("t", sig.token_sort)
    colours = sig.pre.color_tuple(Flag, t)
    updated = update_terms(sig.pre, Flag, t)
    assert len(updated) == 2
    for actual, expected in zip(updated, colours):
        _assert_equivalent(actual, expected)


def test_update_of_tensor_colour():
    sig = _signature(_net(Moving))
    t = z3.Const("t", sig.token_sort)
    position, = update_terms(sig.pre, Moving, t)
    functions = sig.pre.color[Moving].position
    constants = sig.pre.extl[amount]
    _assert_equivalent(position, _column(
        functions[0, 0](t) + constants[0, 0],
        functions[1, 0](t) + constants[1, 0],
    ))


def test_havoc_is_rejected():
    # Python `Term`s cannot carry HAVOC yet, so we use a stand-in term.
    havoc = SimpleNamespace(itype=Combinatorial.HAVOC(INT), write=[Wire(INT)], read=[])
    with pytest.raises(NotImplementedError, match="HAVOC"):
        _translate([havoc], {}, z3.Context())
