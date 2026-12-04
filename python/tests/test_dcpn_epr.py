"""Tests for the EPR encoding of LIA-colored Petri nets."""

from types import SimpleNamespace

import numpy as np
import pytest
import z3

from reactor import Bool, Int, LIA, Var
from reactor.dcpn import DCPN, GuardedTransition, ImmediateTransition, Place, obj
from reactor.dcpn.epr import (
    EPRVocabulary, _translate, _vocabularies, guard_term, produce_terms, update_terms,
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


# ---------------------------------------------------------------------------
# Places shared by the tests; each test builds its own net from some of them
# ---------------------------------------------------------------------------


increment = Var(INT)
amount = Var(Int([2, 1]))


@obj
class Flag(Place):
    count = Var(INT)
    ok = Var(BOOL)


@obj(extl=(increment,))
class Work(Place):
    progress = Var(INT)

    def update(self, progress, increment):
        return (progress + increment,)


@obj(extl=(amount,))
class Moving(Place):
    position = Var(Int([2, 1]))

    def update(self, position, amount):
        return (position + amount,)


@obj
class Finished(Place):
    pass


# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------


def test_vocabulary_sorts_and_places():
    pre, post = _vocabularies(_net(Work, Flag, Finished))
    assert isinstance(pre, EPRVocabulary) and isinstance(post, EPRVocabulary)
    # token sort
    assert pre.token_sort.ctx is pre.ctx
    assert pre.token_sort.name() == "token"
    # place sort
    assert pre.place_sort.name() == "place"
    assert [str(pre.place_const[p]) for p in (None, Work, Flag, Finished)] == [
        "absent", "Work", "Flag", "Finished",
    ]
    # sorts shared by both states
    assert post.ctx is pre.ctx
    assert post.token_sort is pre.token_sort
    assert post.place_sort is pre.place_sort
    # place constants are shared by both states
    assert post.place_const is pre.place_const
    # at()
    for vocab in (pre, post):
        assert vocab.at.domain(0) == pre.token_sort
        assert vocab.at.range() == pre.place_sort
    assert pre.at.name() == "at"
    assert post.at.name() == "at'"


def test_place_names_are_unique():
    class Shared(Place):
        pass

    class absent(Place):  # noqa: N801 - clashes with the absent place on purpose
        pass

    first, second, third = Shared(), Shared(), absent()
    pre, _ = _vocabularies(_net(first, second, third))
    assert [str(pre.place_const[p]) for p in (None, first, second, third)] == [
        "absent", "Shared#1", "Shared#2", "absent#1",
    ]


def test_color_functions():
    pre, post = _vocabularies(_net(Work, Flag, Moving, Finished))

    progress = pre.color_functions[Work].progress
    assert isinstance(progress, z3.FuncDeclRef)
    assert progress.name() == "Work.progress"
    assert progress.domain(0) == pre.token_sort
    assert progress.range() == z3.IntSort(pre.ctx)
    assert post.color_functions[Work].progress.name() == "Work.progress'"

    assert pre.color_functions[Flag].ok.range() == z3.BoolSort(pre.ctx)
    assert pre.color_functions[Flag].count.range() == z3.IntSort(pre.ctx)

    position = pre.color_functions[Moving].position
    assert isinstance(position, np.ndarray)
    assert position.shape == (2, 1)
    assert [f.name() for f in position.flat] == ["Moving.position[0,0]", "Moving.position[1,0]"]

    assert pre.color_functions[Finished] == Finished.Color()


def test_token_colors():
    pre, post = _vocabularies(_net(Work, Moving, Finished))
    t = z3.Const("t", pre.token_sort)

    assert pre.token_colors(Finished, t) == ()

    progress, = pre.token_colors(Work, t)
    _assert_equivalent(progress, _scalar(pre.color_functions[Work].progress(t)))

    position, = post.token_colors(Moving, t)
    functions = post.color_functions[Moving].position
    _assert_equivalent(position, _column(*(f(t) for f in functions.flat)))


def test_different_vocabularies_use_separate_contexts():
    net = _net(Work)
    (first, _), (second, _) = _vocabularies(net), _vocabularies(net)
    # each call declares its vocabularies in a new Z3 context
    assert first.ctx is not second.ctx
    # same sort and const names
    assert first.place_sort.name() == second.place_sort.name() == "place"
    assert str(first.place_const[Work]) == str(second.place_const[Work]) == "Work"


def test_external_inputs():
    other = Var(BOOL)

    @obj(extl=(increment, other))
    class Shares(Place):
        pass

    pre, post = _vocabularies(_net(Work, Moving, Shares))
    int_sort, bool_sort = z3.IntSort(pre.ctx), z3.BoolSort(pre.ctx)

    # one set of constants per Var, shared by the places reading it
    assert set(pre.extl) == set(post.extl) == {increment, amount, other}

    # shapes follow the Vars' sorts
    assert pre.extl[increment].shape == post.extl[increment].shape == (1, 1)
    assert pre.extl[amount].shape == post.extl[amount].shape == (2, 1)
    assert pre.extl[other].shape == post.extl[other].shape == (1, 1)

    # element sorts follow the Vars' sorts
    assert pre.extl[increment][0, 0].sort() == post.extl[increment][0, 0].sort() == int_sort
    assert pre.extl[amount][0, 0].sort() == post.extl[amount][0, 0].sort() == int_sort
    assert pre.extl[amount][1, 0].sort() == post.extl[amount][1, 0].sort() == int_sort
    assert pre.extl[other][0, 0].sort() == post.extl[other][0, 0].sort() == bool_sort

    # names: one constant per element; the post-state's are primed
    assert pre.extl[increment][0, 0].decl().name() == f"extl{increment.id}"
    assert post.extl[increment][0, 0].decl().name() == f"extl{increment.id}'"
    assert pre.extl[amount][0, 0].decl().name() == f"extl{amount.id}[0,0]"
    assert pre.extl[amount][1, 0].decl().name() == f"extl{amount.id}[1,0]"
    assert post.extl[amount][0, 0].decl().name() == f"extl{amount.id}[0,0]'"
    assert post.extl[amount][1, 0].decl().name() == f"extl{amount.id}[1,0]'"
    assert pre.extl[other][0, 0].decl().name() == f"extl{other.id}"
    assert post.extl[other][0, 0].decl().name() == f"extl{other.id}'"


# ---------------------------------------------------------------------------
# Translating user methods
# ---------------------------------------------------------------------------


def test_immediate_transition_guard_is_true():
    @obj
    class Source(ImmediateTransition):
        outputs = (Finished,)

        def produce(self):
            return (Finished.Color(),)

    pre, _ = _vocabularies(_net(Finished, transitions=(Source,)))
    guard = guard_term(pre, Source, ())
    assert z3.is_true(guard)
    assert guard.ctx is pre.ctx


def test_guard_returning_literal():
    @obj
    class Always(GuardedTransition):
        def guard(self):
            return True

    pre, _ = _vocabularies(_net(Work, transitions=(Always,)))
    guard = guard_term(pre, Always, ())
    assert _valid(guard)
    # the literal is created in the net's context, not in Z3's main context
    assert guard.ctx is pre.ctx


def test_guard_with_bool_colour():
    @obj
    class Check(GuardedTransition):
        inputs = (Flag,)

        def guard(self, token):
            return token.ok & ~(token.count < 0)

    pre, _ = _vocabularies(_net(Flag, transitions=(Check,)))
    b = z3.Const("b", pre.token_sort)
    color = pre.color_functions[Flag]
    guard = guard_term(pre, Check, (b,))
    assert _valid(guard == z3.And(color.ok(b), color.count(b) >= 0))


def test_guard_with_linear_and_ite():
    @obj
    class Pair(GuardedTransition):
        inputs = (Work, Work)

        def guard(self, a, b):
            return ite(a.progress > b.progress, a.progress, 2 * b.progress) - 1 >= 3

    pre, _ = _vocabularies(_net(Work, transitions=(Pair,)))
    a, b = z3.Consts("a b", pre.token_sort)
    progress = pre.color_functions[Work].progress
    guard = guard_term(pre, Pair, (a, b))
    assert z3.is_bool(guard)
    assert _valid(guard == (z3.If(progress(a) > progress(b), progress(a), 2 * progress(b)) - 1 >= 3))


def test_produce_without_outputs():
    @obj
    class Sink(ImmediateTransition):
        inputs = (Work,)

    @obj
    class SinkWithProduce(ImmediateTransition):
        inputs = (Work,)

        def produce(self, token):
            return ()

    pre, _ = _vocabularies(_net(Work, transitions=(Sink, SinkWithProduce)))
    t = z3.Const("t", pre.token_sort)
    assert produce_terms(pre, Sink, (t,)) == ()
    assert produce_terms(pre, SinkWithProduce, (t,)) == ()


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

    pre, _ = _vocabularies(_net(Work, Flag, Finished, transitions=(Split,)))
    cf_Work, cf_Flag = pre.color_functions[Work], pre.color_functions[Flag]

    # symbolically execute `produce`
    w, f = z3.Consts("w f", pre.token_sort)
    output_Work, output_Finished, output_Flag = produce_terms(pre, Split, (w, f))

    # output color 0: Work
    output_Work_progress, = output_Work
    _assert_equivalent(output_Work_progress, _scalar(cf_Work.progress(w) + cf_Flag.count(f)))

    # output color 1: Finished
    assert output_Finished == ()

    # output color 2: Flag
    count, ok = output_Flag
    _assert_equivalent(count, _scalar(z3.IntVal(7, pre.ctx)))
    # the literal is created in the net's context, not in Z3's main context
    assert count[0, 0].ctx is pre.ctx
    _assert_equivalent(ok, _scalar(z3.Not(cf_Flag.ok(f))))


def test_missing_update_keeps_colours():
    pre, _ = _vocabularies(_net(Flag))
    t = z3.Const("t", pre.token_sort)

    # symbolically execute `update()` on `t`
    colours = pre.token_colors(Flag, t)
    updated = update_terms(pre, Flag, t)

    # colors stutter (`Flag` defines no `update`)
    assert len(updated) == 2
    for actual, expected in zip(updated, colours):
        _assert_equivalent(actual, expected)


def test_update_of_tensor_colour():
    pre, _ = _vocabularies(_net(Moving))
    t = z3.Const("t", pre.token_sort)

    position, = update_terms(pre, Moving, t)
    pos = pre.color_functions[Moving].position
    constants = pre.extl[amount]
    _assert_equivalent(position, _column(
        pos[0, 0](t) + constants[0, 0],
        pos[1, 0](t) + constants[1, 0],
    ))


def test_update_with_external_input():
    pre, _ = _vocabularies(_net(Work))
    t = z3.Const("t", pre.token_sort)

    progress, = update_terms(pre, Work, t)
    p = pre.color_functions[Work].progress

    # `Work.update` increments `progress` by external `increment`
    _assert_equivalent(progress, _scalar(p(t) + pre.extl[increment][0, 0]))


def test_havoc_is_rejected():
    # Python `Term`s cannot carry HAVOC, so we use a stand-in term
    havoc = SimpleNamespace(itype=Combinatorial.HAVOC(INT), write=[Wire(INT)], read=[])
    with pytest.raises(NotImplementedError, match="HAVOC"):
        _translate([havoc], {}, z3.Context())
