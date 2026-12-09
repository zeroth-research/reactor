"""Tests for the EPR encoding of LIA-colored Petri nets."""

from types import SimpleNamespace

import numpy as np
import pytest
import z3

from reactor import Bool, Int, LIA, Var
from reactor.dcpn import DCPN, GuardedTransition, ImmediateTransition, Place, obj
from reactor.dcpn.epr import (
    EPRSystem, EPRVocabulary, FragmentError, _check_fragment, _translate, _vocabularies,
    guard_term, produce_terms, transition_relation, update_terms,
)
from reactor.expr import ite
from reactor.reactor import Combinatorial, Wire


INT = Int([1, 1])
BOOL = Bool([1, 1])


def _net(*places, transitions=()):
    return DCPN(theory=LIA, places=places, transitions=transitions)


def _column(*terms):
    result = np.empty((len(terms), 1), dtype=object)
    for i, term in enumerate(terms):
        result[i, 0] = term
    return result


def _scalar(term):
    return _column(term)


def _satisfiable(formula):
    solver = z3.Solver(ctx=formula.ctx)
    solver.add(formula)
    return solver.check() == z3.sat


def _valid(formula):
    solver = z3.Solver(ctx=formula.ctx)
    solver.add(z3.Not(formula))
    return solver.check() == z3.unsat


def _assert_equivalent(actual, expected):
    """Assert that two object arrays of Z3 terms are equal element-wise."""
    assert actual.shape == expected.shape
    for a, e in zip(actual.flat, expected.flat):
        assert _valid(a == e), f"{a} is not equivalent to {e}"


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


# ---------------------------------------------------------------------------
# Transition relation
# ---------------------------------------------------------------------------


@obj
class Complete(GuardedTransition):
    """Move a `Work` token with progress at least 3 to `Finished`."""

    inputs = (Work,)
    outputs = (Finished,)

    def guard(self, token):
        return token.progress >= 3

    def produce(self, token):
        return (Finished.Color(),)


@obj
class Fork(ImmediateTransition):
    """Replace a `Work` token by two, with progress `p` and `p + 1`."""

    inputs = (Work,)
    outputs = (Work, Work)

    def produce(self, token):
        return (Work.Color(progress=token.progress), Work.Color(progress=token.progress + 1))


def test_transition_relation_names_and_formula():
    complete0, complete1 = type(Complete)(), type(Complete)()
    net = _net(Work, Finished, transitions=(complete0, complete1, Fork))
    pre, post = _vocabularies(net)
    tr = transition_relation(net, pre, post)

    # one firing per transition, keyed by the transition, in order
    assert list(tr.firings) == [complete0, complete1, Fork]
    assert all(firing.transition is transition for transition, firing in tr.firings.items())

    # the Skolem constants are named after unique transition names
    assert tr.firings[complete0].inputs[0].decl().name() == "Complete#1.in0"
    assert tr.firings[complete1].inputs[0].decl().name() == "Complete#2.in0"

    # the relation is the disjunction of the tick and the firings
    assert tr.formula.eq(z3.Or(
        tr.tick, *(firing.formula for firing in tr.firings.values()),
    ))


def test_firing_consumes_and_produces():
    net = _net(Work, Finished, transitions=(Complete,))
    pre, post = _vocabularies(net)

    tr = transition_relation(net, pre, post)
    firing = tr.firings[Complete]
    assert firing.transition is Complete
    # the firing is possible
    assert _satisfiable(firing.formula)

    i, = firing.inputs
    o, = firing.outputs
    progress_pre = pre.color_functions[Work].progress

    # pre-state: the binding is enabled, and the produced token is fresh
    assert _valid(z3.Implies(firing.formula, z3.And(
        pre.at(i) == pre.place_const[Work],
        progress_pre(i) >= 3,
        pre.at(o) == pre.place_const[None],
    )))
    # post-state: the bound token is consumed, and the produced token resides in `Finished`
    assert _valid(z3.Implies(firing.formula, z3.And(
        post.at(i) == pre.place_const[None],
        post.at(o) == pre.place_const[Finished],
    )))


def test_firing_leaves_other_tokens_unchanged():
    net = _net(Work, Finished, transitions=(Complete,))
    pre, post = _vocabularies(net)

    tr = transition_relation(net, pre, post)
    firing = tr.firings[Complete]
    assert _satisfiable(firing.formula)

    i, = firing.inputs
    o, = firing.outputs
    progress_pre = pre.color_functions[Work].progress
    progress_post = post.color_functions[Work].progress

    # if `Complete` fires and `t` is neither input nor output, then `t` is unchanged
    t = z3.Const("t", pre.token_sort)
    firing_without_t = z3.And(firing.formula, t != i, t != o)
    t_unchanged = z3.And(post.at(t) == pre.at(t), progress_post(t) == progress_pre(t))
    assert _valid(z3.Implies(firing_without_t, t_unchanged))


def test_firing_produces_colours():
    net = _net(Work, transitions=(Fork,))
    pre, post = _vocabularies(net)

    tr = transition_relation(net, pre, post)
    firing = tr.firings[Fork]
    assert _satisfiable(firing.formula)

    i, = firing.inputs
    o0, o1 = firing.outputs
    progress_pre = pre.color_functions[Work].progress
    progress_post = post.color_functions[Work].progress
    absent = pre.place_const[None]
    work = pre.place_const[Work]

    assert _valid(z3.Implies(firing.formula, z3.And(
        # two distinct fresh tokens, both residing in `Work`
        o0 != o1,
        pre.at(o0) == absent, post.at(o0) == work,
        pre.at(o1) == absent, post.at(o1) == work,
        # with the produced colours, computed from the consumed token's
        progress_post(o0) == progress_pre(i),
        progress_post(o1) == progress_pre(i) + 1,
    )))


def test_tick_applies_resident_updates():
    net = _net(Work, Finished, transitions=(Complete,))
    pre, post = _vocabularies(net)
    progress_pre = pre.color_functions[Work].progress
    progress_post = post.color_functions[Work].progress

    tick = transition_relation(net, pre, post).tick

    # below, `t` is free, so validity means the property holds for every token `t`
    t = z3.Const("t", pre.token_sort)
    # if we tick, all tokens stay in their place
    assert _valid(z3.Implies(tick, post.at(t) == pre.at(t)))
    # a `Work` token's progress evolves by `update`, reading the pre-state's input
    assert _valid(z3.Implies(
        z3.And(tick, pre.at(t) == pre.place_const[Work]),
        progress_post(t) == progress_pre(t) + pre.extl[increment][0, 0],
    ))
    # for tokens not residing in `Work`, the `Work` colour functions are unchanged
    assert _valid(z3.Implies(
        z3.And(tick, pre.at(t) != pre.place_const[Work]),
        progress_post(t) == progress_pre(t),
    ))


def test_no_tick_while_a_transition_is_enabled():
    net = _net(Work, Finished, transitions=(Complete,))
    pre, post = _vocabularies(net)
    progress_pre = pre.color_functions[Work].progress

    tick = transition_relation(net, pre, post).tick

    t = z3.Const("t", pre.token_sort)
    in_work = pre.at(t) == pre.place_const[Work]
    # no state ticks while some token enables `Complete`:
    #   ¬∃ t. tick ∧ at(t) == Work ∧ progress(t) >= 3
    assert not _satisfiable(z3.And(tick, in_work, progress_pre(t) >= 3))
    # but some state ticks with a `Work` token of progress 0:
    #   ∃ t. tick ∧ at(t) == Work ∧ progress(t) == 0
    assert _satisfiable(z3.And(tick, in_work, progress_pre(t) == 0))


def test_no_tick_while_some_binding_is_enabled():
    @obj
    class Pair(GuardedTransition):
        inputs = (Work, Flag)

        def guard(self, work, flag):
            return work.progress >= flag.count

    net = _net(Work, Flag, transitions=(Pair,))
    pre, post = _vocabularies(net)
    progress, count = pre.color_functions[Work].progress, pre.color_functions[Flag].count

    tick =  transition_relation(net, pre, post).tick

    t0, t1 = z3.Consts("t0 t1", pre.token_sort)
    # at(t0) == Work ∧ at(t1) == Flag
    resident = z3.And(pre.at(t0) == pre.place_const[Work], pre.at(t1) == pre.place_const[Flag])
    # no state ticks while some binding enables `Pair`:
    #   ¬∃ t0, t1. tick ∧ at(t0) == Work ∧ at(t1) == Flag ∧ progress(t0) >= count(t1)
    assert not _satisfiable(z3.And(tick, resident, progress(t0) >= count(t1)))


def test_tick_is_impossible_with_an_unguarded_source():
    # a transition without inputs and guard is always enabled: the net is Zeno
    @obj
    class Source(ImmediateTransition):
        outputs = (Finished,)

        def produce(self):
            return (Finished.Color(),)

    net = _net(Finished, transitions=(Source,))
    pre, post = _vocabularies(net)
    assert not _satisfiable(transition_relation(net, pre, post).tick)


# ---------------------------------------------------------------------------
# Initial states and inductive invariants
# ---------------------------------------------------------------------------
#
# Example net: an `Idle` token gates `Start`. `Start` turns the `Idle` token into a
# `Job` with progress 0; time increments every `Job`'s progress; `Finish` turns a
# `Job` with progress at least 3 into a `Done` token and returns the `Idle` token.


@obj
class Idle(Place):
    pass


@obj
class Job(Place):
    progress = Var(INT)

    def update(self, progress):
        return (progress + 1,)


@obj
class Done(Place):
    pass


@obj
class Start(ImmediateTransition):
    inputs = (Idle,)
    outputs = (Job,)

    def produce(self, idle):
        return (Job.Color(progress=0),)


@obj
class Finish(GuardedTransition):
    inputs = (Job,)
    outputs = (Done, Idle)

    def guard(self, job):
        return job.progress >= 3

    def produce(self, job):
        return (Done.Color(), Idle.Color())


def _progress_between(low, high):
    """Return the invariant: every `Job` token's progress is in `[low, high]`."""
    def inv(v):
        t = z3.Const("t", v.token_sort)
        progress = v.color_functions[Job].progress
        in_job = v.at(t) == v.place_const[Job]
        return z3.ForAll(t, z3.Implies(in_job, z3.And(low <= progress(t), progress(t) <= high)))
    return inv


def _tokens_in(state, place):
    """Return the colours of the tokens in `place`, in a decoded state."""
    return [colors for token_place, colors in state.values() if token_place is place]


def test_initial_marking():
    initial = ((Job, {"progress": 2}), (Idle, {}), (Job, {}))
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)), initial=initial)
    pre = system.pre
    init0, init1, init2 = z3.Consts("init0 init1 init2", pre.token_sort)
    progress = pre.color_functions[Job].progress

    assert _satisfiable(system.initial)

    # one constant per token, pairwise distinct, with the given colours;
    # omitted colours are zero
    assert _valid(z3.Implies(system.initial, z3.And(
        z3.Distinct(init0, init1, init2),
        pre.at(init0) == pre.place_const[Job], progress(init0) == 2,
        pre.at(init1) == pre.place_const[Idle],
        pre.at(init2) == pre.place_const[Job], progress(init2) == 0,
    )))
    # every other token is absent; `t` is free, so this holds for every `t`
    t = z3.Const("t", pre.token_sort)
    others = z3.And(system.initial, t != init0, t != init1, t != init2)
    assert _valid(z3.Implies(others, pre.at(t) == pre.place_const[None]))


def test_empty_initial_marking():
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    # every token is absent; `t` is free, so this holds for every `t`
    t = z3.Const("t", system.pre.token_sort)
    assert _valid(z3.Implies(system.initial, system.pre.at(t) == system.pre.place_const[None]))


def test_running_example_invariant_is_inductive():
    # initially, one `Idle` token is present
    system = EPRSystem.from_net(
        _net(Idle, Job, Done, transitions=(Start, Finish)), initial=((Idle, {}),),
    )
    # all `Job` tokens have progress ∊ [0,3]
    assert system.check_inductive(_progress_between(0, 3)) is None


def test_parameterized_initial_condition():
    # an arbitrary number of tokens, all `Job` tokens with progress 0
    def initial(v):
        t = z3.Const("t", v.token_sort)
        in_job = v.at(t) == v.place_const[Job]
        return z3.ForAll(t, z3.Implies(in_job, v.color_functions[Job].progress(t) == 0))

    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)), initial=initial)
    assert system.check_inductive(_progress_between(0, 3)) is None


def test_counterexample_in_resident_update():
    # progress at most 2 is not inductive: time advances a `Job` with progress 2
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    cex = system.check_inductive(_progress_between(0, 2))

    # failed in the `tick` consecution disjunct
    assert cex.check == "consecution"
    assert cex.firing is None
    assert cex.inputs == cex.outputs == ()

    # some `Job` token has progress 2 before the tick and 3 after it
    assert any(
        place is Job and colors == {"progress": 2} and cex.post[token] == (Job, {"progress": 3})
        for token, (place, colors) in cex.pre.items()
    )


def test_counterexample_names_the_transition():
    # every `Job` has progress at least 1:
    # holds initially (there is no `Job`), but `Start` produces a `Job` with progress 0
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    cex = system.check_inductive(_progress_between(1, 3))

    # failed in the `Start` transition consecution disjunct
    assert cex.check == "consecution"
    assert cex.firing.transition is Start
    idle, = cex.inputs
    job, = cex.outputs

    # the consumed `Idle` token is absent afterwards, the produced `Job` is new
    assert cex.pre[idle] == (Idle, {})
    assert idle not in cex.post
    assert job not in cex.pre
    assert cex.post[job] == (Job, {"progress": 0})


def test_counterexample_in_initiation():
    initial = ((Job, {"progress": 5}),)
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)), initial=initial)

    cex = system.check_inductive(_progress_between(0, 3))

    assert cex.check == "initiation"
    assert cex.firing is None and cex.post is None
    assert _tokens_in(cex.pre, Job) == [{"progress": 5}]


def test_counterexample_in_safety():
    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    cex = system.check_inductive(_progress_between(0, 3), safe=_progress_between(0, 2))

    assert cex.check == "safety"
    assert cex.firing is None and cex.post is None
    # a state of the invariant with a `Job` token of progress 3
    assert {"progress": 3} in _tokens_in(cex.pre, Job)


def test_counterexample_decodes_matrix_and_bool_colours():
    system = EPRSystem.from_net(
        _net(Moving, Flag),
        initial=((Moving, {"position": [[1], [2]]}), (Flag, {"count": 7, "ok": True})),
    )
    # an invariant that fails initially, to obtain the initial state
    cex = system.check_inductive(lambda v: z3.BoolVal(False, v.ctx))
    assert cex.check == "initiation"
    assert _tokens_in(cex.pre, Moving) == [{"position": [[1], [2]]}]
    assert _tokens_in(cex.pre, Flag) == [{"count": 7, "ok": True}]


# ---------------------------------------------------------------------------
# Decidable fragment
# ---------------------------------------------------------------------------


def _relation():
    """Return a token sort, a relation `R` on tokens and two token variables."""
    ctx = z3.Context()
    token = z3.DeclareSort("token", ctx)
    relation = z3.Function("R", token, token, z3.BoolSort(ctx))
    x, y = z3.Consts("x y", token)
    return ctx, relation, x, y


def test_fragment_accepts_exists_forall():
    ctx, R, x, y = _relation()
    # exists-forall: the existential is not in the scope of a universal
    _check_fragment(z3.Exists([x], z3.ForAll([y], R(x, y))))
    # separate universal and existential conjuncts
    _check_fragment(z3.And(z3.ForAll([x], R(x, x)), z3.Exists([y], R(y, y))))
    # in an antecedent, forall-exists turns into exists-forall
    _check_fragment(z3.Implies(z3.ForAll([x], z3.Exists([y], R(x, y))), z3.BoolVal(False, ctx)))


def test_fragment_rejects_forall_exists():
    ctx, R, x, y = _relation()
    forall_exists = z3.ForAll([x], z3.Exists([y], R(x, y)))
    with pytest.raises(FragmentError, match="token -> token"):
        _check_fragment(forall_exists)
    # a negated exists-forall is a forall-exists
    with pytest.raises(FragmentError, match="token -> token"):
        _check_fragment(z3.Not(z3.Exists([x], z3.ForAll([y], R(x, y)))))
    # under `==` of Booleans, an exists-forall occurs in both polarities
    with pytest.raises(FragmentError, match="token -> token"):
        _check_fragment(z3.Exists([x], z3.ForAll([y], R(x, y))) == z3.BoolVal(True, ctx))


def test_fragment_rejects_functions_from_tokens_to_tokens():
    ctx = z3.Context()
    token = z3.DeclareSort("token", ctx)
    f = z3.Function("f", token, token)
    c = z3.Const("c", token)
    with pytest.raises(FragmentError, match="token -> token"):
        _check_fragment(f(c) == c)


def test_check_inductive_accepts_universal_and_existential_invariant():
    # every `Job` has progress in [0, 3], and some token is present: a
    # conjunction of a universal and an existential is alternation-free
    def inv(v):
        u = z3.Const("u", v.token_sort)
        present = z3.Exists(u, v.at(u) != v.place_const[None])
        return z3.And(_progress_between(0, 3)(v), present)

    # initially, one `Idle` token is present
    system = EPRSystem.from_net(
        _net(Idle, Job, Done, transitions=(Start, Finish)), initial=((Idle, {}),),
    )
    assert system.check_inductive(inv) is None


def test_check_inductive_rejects_forall_exists_invariant():
    # every `Job` has some `Idle` token: a forall-exists over tokens
    def inv(v):
        t, u = z3.Consts("t u", v.token_sort)
        has_idle = z3.Exists(u, v.at(u) == v.place_const[Idle])
        return z3.ForAll(t, z3.Implies(v.at(t) == v.place_const[Job], has_idle))

    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    with pytest.raises(FragmentError, match="token -> token"):
        system.check_inductive(inv)


def test_check_inductive_rejects_quantifiers_over_places_and_integers():
    def over_places(v):
        q = z3.Const("q", v.place_sort)
        return z3.ForAll(q, q == q)

    def over_integers(v):
        n = z3.Int("n", v.ctx)
        return z3.ForAll(n, n == n)

    system = EPRSystem.from_net(_net(Idle, Job, Done, transitions=(Start, Finish)))
    with pytest.raises(FragmentError, match="sort place"):
        system.check_inductive(over_places)
    with pytest.raises(FragmentError, match="sort Int"):
        system.check_inductive(over_integers)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def test_to_epr():
    net = _net(Idle, Job, Done, transitions=(Start, Finish))
    system = net.to_epr(initial=((Idle, {}),))

    # as in `test_running_example_invariant_is_inductive`
    assert system.check_inductive(_progress_between(0, 3)) is None
    cex = system.check_inductive(_progress_between(0, 2))
    assert cex.check == "consecution" and cex.firing is None


def test_to_epr_defaults_to_the_empty_marking():
    system = _net(Idle, Job, Done, transitions=(Start, Finish)).to_epr()
    t = z3.Const("t", system.pre.token_sort)
    assert _valid(z3.Implies(system.initial, system.pre.at(t) == system.pre.place_const[None]))
