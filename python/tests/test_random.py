"""Tests for the distributions of `reactor.random`: their classes, their sampling by the
torch interpreter, their Z3 encoding as the choice of a value in their support, and the
functions `bernoulli`, `exponential` and `poisson` of the DSL, with random walks written
as `sugar` modules that branch on a Bernoulli sample."""

import numpy as np
import pytest
import torch
import z3

from reactor import T
from reactor.bool import Bool
from reactor.int import Int
from reactor.real import Real
from reactor import real
from reactor.enum import Enum
from reactor.random import Bernoulli, Categorical, Exponential, Normal, Poisson
from reactor.eval import eval_itype
from reactor.expr import expr, collecting, bernoulli, exponential, normal, poisson, categorical, BExpr, IExpr, NExpr, RExpr
from reactor.smt import z3 as smt
from reactor import Var, sugar, X
from reactor.eval import execute_init, execute_update


# --- classes ----------------------------------------------------------------


def test_the_distributions_read_reals_and_write_the_sample_of_their_shape():
    r = Real([2, 3])
    assert type(Bernoulli(r)).__module__ == "reactor.random"
    assert type(Exponential(r)).__module__ == "reactor.random"
    assert Bernoulli(r).dom == (r,) and Bernoulli(r).cod == (Bool([2, 3]),)
    assert Exponential(r).dom == (r,) and Exponential(r).cod == (r,)
    assert Bernoulli(r, Bool([2, 3])) == Bernoulli(r)
    assert Exponential(r, r) == Exponential(r)
    assert type(Poisson(r)).__module__ == "reactor.random"
    assert Poisson(r).dom == (r,) and Poisson(r).cod == (Int([2, 3]),)
    assert Poisson(r, Int([2, 3])) == Poisson(r)
    match Bernoulli(r):
        case Bernoulli([dom], [cod]):
            assert (dom, cod) == (r, Bool([2, 3]))
    assert str(Bernoulli(r)) == "Bernoulli" and str(Exponential(r)) == "Exponential"
    assert str(Poisson(r)) == "Poisson"


def test_the_parameters_are_plain_reals():
    with pytest.raises(ValueError, match="degree 0"):
        Bernoulli(T(Real([1, 1])))
    with pytest.raises(ValueError, match="degree 0"):
        Exponential(T(Real([1, 1])))
    with pytest.raises(ValueError, match="degree 0"):
        Poisson(T(Real([1, 1])))
    with pytest.raises(ValueError, match="writes"):
        Bernoulli(Real([1, 1]), Bool([2, 2]))


# --- sampling ---------------------------------------------------------------


@torch.random.fork_rng()
def test_bernoulli_samples_booleans_true_with_their_probability():
    torch.manual_seed(0)
    p = torch.tensor([[0.0, 1.0, 0.5]]).expand(10000, 3).contiguous()
    [x] = eval_itype(Bernoulli(Real([10000, 3])), [p])
    assert x.dtype == torch.bool and list(x.shape) == [10000, 3]
    assert not x[:, 0].any() and x[:, 1].all()
    assert x[:, 2].float().mean().item() == pytest.approx(0.5, abs=0.03)


@torch.random.fork_rng()
def test_exponential_samples_non_negative_reals_of_mean_and_std_dev_the_inverse_rate():
    torch.manual_seed(0)
    rate = torch.tensor([[0.5, 4.0]]).expand(10000, 2).contiguous()
    [x] = eval_itype(Exponential(Real([10000, 2])), [rate])
    assert x.is_floating_point() and list(x.shape) == [10000, 2]
    assert (x >= 0).all()
    assert x.mean(dim=0).tolist() == pytest.approx([2.0, 0.25], rel=0.1)
    assert x.std(dim=0).tolist() == pytest.approx([2.0, 0.25], rel=0.1)


@torch.random.fork_rng()
def test_normal_samples_reals_of_their_mean_and_standard_deviation():
    torch.manual_seed(0)
    mean = torch.tensor([[-3.0, 5.0]]).expand(10000, 2).contiguous()
    std = torch.tensor([[0.5, 2.0]]).expand(10000, 2).contiguous()
    [x] = eval_itype(Normal([Real([10000, 2])] * 2), [mean, std])
    assert x.is_floating_point() and list(x.shape) == [10000, 2]
    assert x.mean(dim=0).tolist() == pytest.approx([-3.0, 5.0], abs=0.1)
    assert x.std(dim=0).tolist() == pytest.approx([0.5, 2.0], rel=0.1)


@torch.random.fork_rng()
def test_poisson_samples_non_negative_integers_of_mean_and_variance_the_rate():
    torch.manual_seed(0)
    rate = torch.tensor([[0.5, 4.0]]).expand(10000, 2).contiguous()
    [x] = eval_itype(Poisson(Real([10000, 2])), [rate])
    assert x.dtype == torch.int64 and list(x.shape) == [10000, 2]
    assert (x >= 0).all()
    assert x.float().mean(dim=0).tolist() == pytest.approx([0.5, 4.0], rel=0.1)
    assert x.float().var(dim=0).tolist() == pytest.approx([0.5, 4.0], rel=0.1)


def test_a_poisson_count_of_rate_0_is_always_0():
    [x] = eval_itype(Poisson(Real([1, 1])), [torch.tensor([[0.0]])])
    assert x.tolist() == [[0]]


def test_a_parameter_out_of_its_range_raises():
    with pytest.raises(ValueError):
        eval_itype(Bernoulli(Real([1, 2])), [torch.tensor([[0.5, 1.5]])])
    with pytest.raises(ValueError):
        eval_itype(Exponential(Real([1, 2])), [torch.tensor([[1.0, 0.0]])])
    with pytest.raises(ValueError):
        eval_itype(Poisson(Real([1, 2])), [torch.tensor([[1.0, -1.0]])])
    with pytest.raises(ValueError):
        eval_itype(Normal([Real([1, 2])] * 2), [torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, -1.0]])])


# --- Z3 ---------------------------------------------------------------------


def _reals(values):
    return np.array([[z3.RealVal(str(v)) for v in row] for row in values], dtype=object)


def test_bernoulli_is_the_choice_of_a_boolean_in_its_support():
    [x] = smt.eval(Bernoulli(Real([1, 3])), [_reals([[0, 1, 0.5]])])
    never, always, either = x.flat
    s = z3.Solver()
    assert s.check(never) == z3.unsat
    assert s.check(z3.Not(always)) == z3.unsat
    assert s.check(either) == z3.sat and s.check(z3.Not(either)) == z3.sat


def test_exponential_is_the_choice_of_a_non_negative_real():
    [x] = smt.eval(Exponential(Real([1, 1])), [_reals([[2]])])
    [v] = x.flat
    s = z3.Solver()
    assert s.check(v < 0) == z3.unsat
    assert s.check(v == 0) == z3.sat and s.check(v == 7) == z3.sat


def test_normal_is_the_choice_of_any_real():
    [x] = smt.eval(Normal([Real([1, 1])] * 2), [_reals([[2]]), _reals([[0.5]])])
    [v] = x.flat
    s = z3.Solver()
    assert s.check(v == -100) == z3.sat and s.check(v == 0) == z3.sat and s.check(v == 7) == z3.sat


def test_poisson_is_the_choice_of_a_non_negative_integer():
    [x] = smt.eval(Poisson(Real([1, 1])), [_reals([[2]])])
    [v] = x.flat
    s = z3.Solver()
    assert s.check(v < 0) == z3.unsat
    assert s.check(v == 0) == z3.sat and s.check(v == 7) == z3.sat


# --- DSL --------------------------------------------------------------------


def test_bernoulli_and_exponential_sample_from_real_expressions():
    with collecting() as terms:
        p = expr(Var(Real([2, 2])))
        b, e, n = bernoulli(p), exponential(p), poisson(p)
        assert isinstance(b, BExpr) and b.shape == [2, 2]
        assert isinstance(e, RExpr) and e.shape == [2, 2]
        assert isinstance(n, IExpr) and n.shape == [2, 2]
        with pytest.raises(TypeError, match="Real"):
            bernoulli(b)
        with pytest.raises(TypeError, match="Real"):
            exponential(b)
        with pytest.raises(TypeError, match="Real"):
            poisson(b)
    assert [t.itype for t in terms[-3:]] == [
        Bernoulli(Real([2, 2])),
        Exponential(Real([2, 2])),
        Poisson(Real([2, 2])),
    ]


def test_the_distributions_coerce_a_raw_parameter_into_a_real_constant():
    with collecting() as terms:
        b = bernoulli(0.5)
        e = exponential([[1.0, 2.0]])
        n = poisson(torch.tensor([[3.0], [4.0]]))
        assert isinstance(b, BExpr) and b.shape == [1, 1]
        assert isinstance(e, RExpr) and e.shape == [1, 2]
        assert isinstance(n, IExpr) and n.shape == [2, 1]
        # an integer is a real constant too, but a boolean is no number
        assert poisson(3).shape == [1, 1]
        with pytest.raises(TypeError, match="boolean"):
            bernoulli(True)
    assert [t.itype for t in terms[1::2][:3]] == [
        Bernoulli(Real([1, 1])),
        Exponential(Real([1, 2])),
        Poisson(Real([2, 1])),
    ]
    # each sample reads the real constant built just before it
    for const, sample in zip(terms[0::2], terms[1::2]):
        assert type(const.itype).__name__ == "Num" and const.itype.cod[0] == sample.itype.dom[0]
        assert sample.read == const.write


def test_sugar_reexports_the_distributions():
    assert sugar.bernoulli is bernoulli and sugar.exponential is exponential
    assert sugar.poisson is poisson and sugar.normal is normal


def test_normal_reads_a_mean_and_a_standard_deviation_of_the_same_shape():
    r = Real([2, 3])
    n = Normal([r, r])
    assert type(n).__module__ == "reactor.random" and str(n) == "Normal"
    assert n.dom == (r, r) and n.cod == (r,)
    assert Normal([r, r], r) == n
    match n:
        case Normal([mean, std], [cod]):
            assert (mean, std, cod) == (r, r, r)
    with pytest.raises(ValueError, match="same shape"):
        Normal([r, Real([3, 2])])
    with pytest.raises(ValueError, match="degree 0"):
        Normal([T(r), T(r)])


def test_normal_samples_from_real_expressions_and_raw_numbers():
    with collecting() as terms:
        mean, std = expr(Var(Real([2, 2]))), expr(Var(Real([2, 2])))
        n = normal(mean, std)
        assert isinstance(n, RExpr) and n.shape == [2, 2]
        # a raw number is a real constant of the shape of the other operand
        assert normal(mean, 1.0).shape == [2, 2] and normal(0.0, std).shape == [2, 2]
        assert normal(0.0, 1.0).shape == [1, 1]
        with pytest.raises(TypeError, match="Real"):
            normal(bernoulli(mean), std)
        with pytest.raises(TypeError, match="same shape"):
            normal(mean, expr(Var(Real([1, 2]))))
    [term] = [t for t in terms if isinstance(t.itype, Normal)][:1]
    assert term.itype == Normal([Real([2, 2])] * 2)
    assert list(term.read) == [mean.wire, std.wire]


# --- random walks -----------------------------------------------------------


class Walk(sugar.Module):
    """The symmetric random walk on the integers: from 0, a step up or down by a fair coin."""

    def init(self):
        return 0

    def update(self, x):
        return sugar.ite(sugar.bernoulli(0.5), x + 1, x - 1)


class OpenWalk(sugar.Module):
    """The open random walk: stepping up with the probability `p`, an external input,
    which may change from one step to the next, and down otherwise."""

    def init(self, p):
        return 0

    def update(self, x, p):
        return sugar.ite(sugar.bernoulli(p), x + 1, x - 1)


def _walk(module, steps, inputs={}):
    """The positions of a walk, from its initial one through `steps` steps, with the
    external inputs fixed to `inputs`."""
    x = module.ctrl[0]
    state = dict(inputs)
    execute_init(state, module.atoms)
    positions = [state[X(x)].item()]
    for _ in range(steps):
        state = {x: state[X(x)], **inputs}
        execute_update(state, module.atoms)
        positions.append(state[X(x)].item())
    return positions


@torch.random.fork_rng()
def test_a_random_walk_branches_on_a_bernoulli_sample():
    x = Var(Int([1, 1]))
    walk = Walk(ctrl=(x,))
    # its update samples a coin, from the constant 0.5, and chooses between the two steps
    [atom] = walk.atoms
    assert Bernoulli(Real([1, 1])) in [t.itype for t in atom.update]
    torch.manual_seed(0)
    positions = _walk(walk, 1000)
    assert positions[0] == 0
    # each step is up or down by one, both taken, and the walk wanders off 0
    steps = [b - a for a, b in zip(positions, positions[1:])]
    assert set(steps) == {-1, 1}
    assert abs(sum(steps)) < 100


@torch.random.fork_rng()
def test_an_open_random_walk_drifts_with_its_input_probability():
    x, p = Var(Int([1, 1])), Var(Real([1, 1]))
    walk = OpenWalk(ctrl=(x,), extl=(p,))
    torch.manual_seed(0)
    # the mean step is 2p - 1: up with p = 0.8, down with p = 0.2, never with p = 1 or 0
    up = _walk(walk, 1000, {p: torch.tensor([[0.8]])})
    down = _walk(walk, 1000, {p: torch.tensor([[0.2]])})
    assert up[-1] == pytest.approx(600, abs=100)
    assert down[-1] == pytest.approx(-600, abs=100)
    assert _walk(walk, 10, {p: torch.tensor([[1.0]])}) == list(range(11))
    assert _walk(walk, 10, {p: torch.tensor([[0.0]])}) == [-i for i in range(11)]


class Gambler(sugar.Module):
    """The gambler's ruin: from a capital of 5, a bet of 1 each round, won with the
    probability 0.51; ruined at 0, a sink, the gambler bets no more."""

    def init(self):
        return 5

    def update(self, x):
        return sugar.ite(x == 0, x, sugar.ite(sugar.bernoulli(0.51), x + 1, x - 1))


@torch.random.fork_rng()
def test_the_gambler_is_ruined_at_0_and_stays_there():
    x = Var(Int([1, 1]))
    gambler = Gambler(ctrl=(x,))
    # its update samples a coin from the constant 0.51
    [atom] = gambler.atoms
    assert Bernoulli(Real([1, 1])) in [t.itype for t in atom.update]
    torch.manual_seed(0)
    # once ruined, kept at 0, whatever the coin
    for _ in range(100):
        state = {x: torch.tensor([[0]])}
        execute_update(state, gambler.atoms)
        assert state[X(x)].item() == 0
    # with a capital, up or down by one; never below 0, and at 0 for good once there,
    # which some of the runs reach, though the game is in the gambler's favour
    ruined = 0
    for _ in range(20):
        capital = _walk(gambler, 200)
        assert capital[0] == 5 and min(capital) >= 0
        steps = [b - a for a, b in zip(capital, capital[1:])]
        assert all(abs(step) == 1 for c, step in zip(capital, steps) if c > 0)
        if 0 in capital:
            ruined += 1
            assert all(c == 0 for c in capital[capital.index(0):])
    assert ruined > 0


# --- categorical ------------------------------------------------------------


def test_categorical_reads_a_real_scalar_per_member_and_writes_its_enumeration():
    e, p = Enum("idle", "busy", "done"), Real([1, 1])
    c = Categorical(e)
    assert type(c).__module__ == "reactor.random"
    assert c.dom == (p, p, p) and c.cod == (e,)
    assert str(c) == "Categorical"
    match c:
        case Categorical(dom, [cod]):
            assert (dom, cod) == ((p, p, p), e)
    assert Categorical(e) == c
    assert Categorical(Enum("idle", "busy", "done")) != c


@torch.random.fork_rng()
def test_categorical_samples_the_position_of_a_member_with_its_probability():
    torch.manual_seed(0)
    e = Enum("idle", "busy", "done")
    op = Categorical(e)
    probs = [torch.tensor([[0.2]]), torch.tensor([[0.0]]), torch.tensor([[0.8]])]
    samples = [eval_itype(op, probs)[0] for _ in range(5000)]
    assert all(x.dtype == torch.int64 and list(x.shape) == [1, 1] for x in samples)
    counts = torch.bincount(torch.cat(samples).flatten(), minlength=3)
    assert counts[1] == 0
    assert (counts.float() / 5000).tolist() == pytest.approx([0.2, 0.0, 0.8], abs=0.03)


def test_categorical_is_the_choice_of_any_member_whatever_its_probability():
    e = Enum("idle", "busy", "done")
    op = Categorical(e)
    _, members = smt._enum_sort(e)
    s = z3.Solver()
    # even a member of probability 0, and even when another is of probability 1
    for probs in ([[0.5]], [[0]], [[0.5]]), ([[0]], [[1]], [[0]]):
        [x] = smt.eval(op, [_reals(p) for p in probs])
        [v] = x.flat
        assert all(s.check(v == m) == z3.sat for m in members.values())


def test_categorical_samples_a_member_from_real_expressions_and_raw_numbers():
    e = Enum("idle", "busy")
    with collecting() as terms:
        q = expr(Var(Real([1, 1])))
        c = categorical(e, [q, 0.5])
        assert isinstance(c, NExpr) and c.dtype == e
        assert categorical(e, probs=[q, 0.5]).dtype == e
        with pytest.raises(TypeError, match="Real scalar"):
            categorical(e, [q, expr(Var(Real([2, 1])))])
        with pytest.raises(TypeError, match="Real scalar"):
            categorical(e, [q, bernoulli(q)])
        with pytest.raises(TypeError, match="2 probabilities"):
            categorical(e, [q])
    [term, _] = [t for t in terms if isinstance(t.itype, Categorical)]
    assert term.itype == Categorical(e)
    assert term.read[0] == q.wire
    assert sugar.categorical is categorical


def test_categorical_is_uniform_when_no_probability_is_given():
    e = Enum("idle", "busy", "done", "off")
    with collecting() as terms:
        c = categorical(e)
        assert isinstance(c, NExpr) and c.dtype == e
    [term] = [t for t in terms if isinstance(t.itype, Categorical)]
    # it reads a real constant 1 / 4 for each member
    consts = {t.write[0]: t for t in terms}
    assert len(term.read) == 4
    for w in term.read:
        match consts[w].itype:
            case real.Num(t, [Real([1, 1])]):
                assert t.tolist() == [[pytest.approx(0.25)]]
            case op:
                pytest.fail(f"expected a real constant 1 / 4, got {op}")
