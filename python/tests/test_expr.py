"""Tests for the Expressions (`reactor.sugar.expr`), over the expressions of the variables of
`reactor.sugar.var`, as a sugar Module makes them.

Covers the `IExpr`/`RExpr`/`BExpr`/`SExpr`/`UExpr` split, the literals `num()` and
`word()`, signed/unsigned word ops, no implicit promotion, lazy emission into the
`collecting()` term collector, and eval.
"""

import torch
import pytest

from reactor import T
import reactor as rr
from reactor.zero import Real0
from reactor import real as _rl, word as _ww
from reactor import event as _ev
from reactor.enum import Enum
from reactor import enum as _en
from reactor.eval import eval_itype
from reactor.sugar.expr import ite, collecting, num, word, IExpr, RExpr, BExpr, SExpr, UExpr
from reactor.sugar.expr import EExpr, NExpr, sqrt, atan2, sin, cos, tan, asin, acos, atan, exp, log
from reactor import sugar
from reactor.sugar import X, d
from reactor.sugar.var import _expr


# --- helpers ----------------------------------------------------------------


# a new variable, as the expression a sugar Module reads it as
def Int(shape=(1, 1)):
    return _expr(sugar.Int(shape))


def Real(shape=(1, 1)):
    return _expr(sugar.Real(shape))


def Bool(shape=(1, 1)):
    return _expr(sugar.Bool(shape))


def Signed(width, shape=(1, 1)):
    return _expr(sugar.Signed(width, shape))


def Unsigned(width, shape=(1, 1)):
    return _expr(sugar.Unsigned(width, shape))


def Event():
    return _expr(sugar.Event())


def Variant(enum):
    return _expr(sugar.Variant(enum))


def _terms(*exprs):
    """The terms emitted for `exprs`, in order, after those they read: building an Expr emits
    nothing, emitting it emits what it reads that is not emitted yet."""
    with collecting() as terms:
        for e in exprs:
            e._emit()
    return terms


def _run(terms, state):
    """The values of the wires, by id, from those of the inputs in `state`, by wire id."""
    env = dict(state)
    for t in terms:
        read = [env[w.id] for w in t.read]
        env.update(zip([w.id for w in t.write], eval_itype(t.itype, read)))
    return env


def _int(n):
    return torch.tensor([[n]], dtype=torch.int64)


# --- inputs & literals ------------------------------------------------------


def test_inputs_and_literals_pick_their_class():
    assert isinstance(Int(), IExpr) and isinstance(Real(), RExpr)
    assert isinstance(Unsigned(32), UExpr) and isinstance(Signed(32), SExpr)
    assert isinstance(num(3.0, over="R"), RExpr) and num(3.0, over="R").dtype == rr.real.Real([1, 1])
    assert isinstance(num(3, over="Z"), IExpr) and num([[1, 2]], over="Z").dtype == rr.int.Int([1, 2])
    assert isinstance(word(3, 32, signed=True), SExpr) and word(3, 32, signed=True).dtype == rr.word.Word(32, [1, 1])
    assert isinstance(word(3, 32, signed=False), UExpr)
    with pytest.raises(TypeError):
        word(3, 32)  # a word needs its signedness


def tensor_of_term(term):
    match term.itype:
        case _rl.Num(t) | rr.int.Num(t) | rr.bool.Truth(t) | _ww.Num(t):
            return t
        case _:
            return None


def test_literals_take_the_element_kind_of_their_sort():
    # the constant operations require it: floating point for reals, int64 for integers;
    # nothing is converted
    _e1 = num(3.0, over="R")
    _e2 = num(3, over="Z")
    terms = _terms(_e1, _e2)
    assert tensor_of_term(terms[0]).dtype == torch.float
    assert tensor_of_term(terms[1]).dtype == torch.int64
    for build in [lambda: num(3, over="R"), lambda: num(torch.tensor([[2]]), over="R"), lambda: num(True, over="R"), lambda: num(True, over="Z")]:
        with pytest.raises(ValueError):
            build()


# --- result sorts -----------------------------------------------------------


def test_arith_and_compare_result_sorts():
    x, y = Int(), Int()
    assert isinstance(x + y, IExpr) and (x + y).dtype == x.dtype
    assert isinstance(x < y, BExpr) and (x < y).dtype == rr.bool.Bool([1, 1])
    assert isinstance(x == y, BExpr)


def test_real_and_word_result_sorts():
    xr = Real()
    assert (xr + 1.0).dtype == xr.dtype
    xb, yb = Unsigned(32), Unsigned(32)
    assert (xb + 1).dtype == xb.dtype
    # word comparisons write booleans
    assert isinstance(xb < yb, BExpr) and (xb < yb).dtype == rr.bool.Bool([1, 1])


def test_ops_are_built_from_the_operands():
    x, y = Real([2, 3]), Real([2, 3])
    _e1 = x + y
    terms = _terms(_e1)
    assert terms[-1].itype == _rl.Add([rr.real.Real([2, 3]), rr.real.Real([2, 3])])
    w, v = Unsigned(8, [1, 2]), Unsigned(8, [1, 2])
    _e1 = w + v
    terms = _terms(_e1)
    assert terms[-1].itype == _ww.Add([rr.word.Word(8, [1, 2]), rr.word.Word(8, [1, 2])])


# --- equality builds predicates; truth-testing is refused -------------------


def test_equality_operators_build_predicates():
    x, y = Int(), Int()
    e = x == y
    terms = _terms(e)
    assert isinstance(e, BExpr) and isinstance(terms[-1].itype, rr.int.Eq)
    e = x != y
    terms = _terms(e)
    assert isinstance(e, BExpr) and isinstance(terms[-1].itype, rr.int.Ne)


def test_boolean_equality():
    p, q = Bool(), Bool()
    e = p == q
    terms = _terms(e)
    assert [type(t.itype) for t in terms] == [rr.bool.Eq]
    t, f = torch.tensor([[True]]), torch.tensor([[False]])
    assert _run(terms, {p._emit().id: t, q._emit().id: t})[e._emit().id].item() is True
    assert _run(terms, {p._emit().id: t, q._emit().id: f})[e._emit().id].item() is False
    e = p != q
    terms = _terms(e)
    assert [type(t.itype) for t in terms] == [rr.bool.Ne]
    assert _run(terms, {p._emit().id: t, q._emit().id: t})[e._emit().id].item() is False
    assert _run(terms, {p._emit().id: t, q._emit().id: f})[e._emit().id].item() is True


def test_all_and_any_reduce_a_boolean_matrix_along_an_axis():
    p = Bool([2, 3])
    x = torch.tensor([[True, False, True], [True, True, True]])
    a0, a1, a = p.all(0), p.all(1), p.all()
    o0, o1, o = p.any(0), p.any(1), p.any()
    terms = _terms(a0, a1, a, o0, o1, o)
    assert all(isinstance(e, BExpr) for e in (a0, a1, a, o0, o1, o))
    assert (a0.shape, a1.shape, a.shape) == ([1, 3], [2, 1], [1, 1])
    assert (o0.shape, o1.shape, o.shape) == ([1, 3], [2, 1], [1, 1])
    assert terms[0].itype == rr.bool.reduce.And(0, rr.bool.Bool([2, 3]))
    assert terms[1].itype == rr.bool.reduce.And(1, rr.bool.Bool([2, 3]))
    values = _run(terms, {p._emit().id: x})
    assert values[a0._emit().id].tolist() == [[True, False, True]]
    assert values[a1._emit().id].tolist() == [[False], [True]]
    assert values[a._emit().id].tolist() == [[False]]
    assert values[o0._emit().id].tolist() == [[True, True, True]]
    assert values[o1._emit().id].tolist() == [[True], [True]]
    assert values[o._emit().id].tolist() == [[True]]
    with pytest.raises(ValueError, match="axis"):
        p.all(2)


def test_equality_coerces_a_raw_operand():
    x = Int()
    e = x == 3
    terms = _terms(e)
    assert isinstance(e, BExpr) and isinstance(terms[-1].itype, rr.int.Eq)


def test_truth_testing_raises():
    x, y = Int(), Int()
    for thunk in (lambda: bool(x),
                  lambda: "t" if (x < y) else "f",
                  lambda: "t" if (x == y) else "f",
                  lambda: x and y,
                  lambda: x or y,
                  lambda: not x):
        with pytest.raises(TypeError, match="no truth value"):
            thunk()


def test_expr_is_not_hashable():
    # a variable is a reactor.Var, compared and hashed by its identity; an Expr, even the
    # expression of a variable, is not hashable
    x = sugar.Int()
    assert {x: 1}[x] == 1 and x in [sugar.Int(), x] and x != sugar.Int()
    with pytest.raises(TypeError, match="unhashable"):
        hash(_expr(x))
    with pytest.raises(TypeError, match="unhashable"):
        hash(_expr(x) + 1)


# --- no implicit promotion -------------------------------------------------


def test_mixed_sorts_raise():
    with pytest.raises(TypeError):
        Int() + Bool()  # Int + Bool
    with pytest.raises(TypeError):
        ite(Bool(), Int(), Real())  # Int vs Real branches


# --- signed / unsigned word ops ---------------------------------------------


def test_word_signedness_picks_op():
    xs, ys = Signed(32), Signed(32)
    _e1 = xs < ys
    terms = _terms(_e1)
    assert isinstance(terms[-1].itype, _ww.signed.Lt)

    xu, yu = Unsigned(32), Unsigned(32)
    _e1 = xu < yu
    terms = _terms(_e1)
    assert isinstance(terms[-1].itype, _ww.unsigned.Lt)


def test_coercion_inherits_signedness_regardless_of_operand_order():
    # a coerced literal takes the variable's signedness, so `5 + xs` and `xs + 5`
    # both produce a *signed* comparison for a signed word `xs`.
    xs = Signed(32)
    _e1 = (xs + 5) < 3
    terms = _terms(_e1)
    assert isinstance(terms[-1].itype, _ww.signed.Lt)
    _e1 = (5 + xs) < 3
    terms = _terms(_e1)
    assert isinstance(terms[-1].itype, _ww.signed.Lt)


def test_mixing_signed_and_unsigned_words_raises():
    xs = Signed(32)
    yu = Unsigned(32)
    with pytest.raises(TypeError, match="cannot combine"):
        xs + yu


# --- collector --------------------------------------------------------------


def test_collecting_records_deps_first():
    x, y = Int(), Int()
    _e1 = ite(x < y, x + 1, y)
    terms = _terms(_e1)
    optypes = [type(t.itype) for t in terms]
    assert optypes == [rr.int.Lt, rr.int.Num, rr.int.Add, rr.int.Ite]


def test_shared_subexpression_recorded_once():
    x, y = Int(), Int()
    g = x < y
    _e1 = ite(g, x + 1, x)
    _e2 = ite(g, y, y)
    terms = _terms(g, _e1, _e2)
    assert sum(isinstance(t.itype, rr.int.Lt) for t in terms) == 1


# --- evaluation end-to-end --------------------------------------------------


def test_eval_arith():
    x = Int()
    e = x + 1
    terms = _terms(e)
    assert _run(terms, {x._emit().id: _int(5)})[e._emit().id].item() == 6


def test_eval_ite_both_branches():
    x, y = Int(), Int()
    e = ite(x < y, x + 1, y)
    terms = _terms(e)
    assert _run(terms, {x._emit().id: _int(1), y._emit().id: _int(5)})[e._emit().id].item() == 2
    assert _run(terms, {x._emit().id: _int(5), y._emit().id: _int(1)})[e._emit().id].item() == 1


@pytest.mark.parametrize("n", [1, 2, 3])
def test_scaling_a_column_vector_by_a_constant(n):
    x = Int([n, 1])
    e = x * 3
    terms = _terms(e)
    assert isinstance(terms[-1].itype, rr.int.Scale)
    vals = torch.arange(1, n + 1, dtype=torch.int64).reshape(n, 1)
    got = _run(terms, {x._emit().id: vals})[e._emit().id]
    assert got.flatten().tolist() == [3 * v for v in range(1, n + 1)]


def test_mul_by_constant_folds_to_scale():
    x = Int()
    e = x * 2
    terms = _terms(e)
    assert isinstance(terms[-1].itype, rr.int.Scale)
    assert _run(terms, {x._emit().id: _int(3)})[e._emit().id].item() == 6


@pytest.mark.parametrize("left", [False, True])
def test_mul_by_a_full_tensor_is_a_pointwise_scale(left):
    # a constant of the shape of the variable, with distinct entries: no `A·x` computes it
    x = Real([2, 3])
    c = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    e = c * x if left else x * c
    terms = _terms(e)
    assert len(terms) == 1
    assert isinstance(terms[0].itype, _rl.Scale)
    assert terms[0].itype.tensor.data_ptr() == c.data_ptr()  # shared, not copied
    assert e.dtype == rr.real.Real([2, 3])
    vals = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    assert torch.equal(_run(terms, {x._emit().id: vals})[e._emit().id], c * vals)


def test_neg_and_abs():
    x = Int()
    n, a = -x, abs(x)
    terms = _terms(n, a)
    assert isinstance(terms[0].itype, rr.int.Neg) and isinstance(terms[1].itype, rr.int.Abs)
    state = _run(terms, {x._emit().id: _int(-3)})
    assert state[n._emit().id].item() == 3 and state[a._emit().id].item() == 3

    r = Real()
    m, b = -r, abs(r)
    terms = _terms(m, b)
    assert isinstance(terms[0].itype, _rl.Neg) and isinstance(terms[1].itype, _rl.Abs)
    state = _run(terms, {r._emit().id: torch.tensor([[-2.5]])})
    assert state[m._emit().id].item() == 2.5 and state[b._emit().id].item() == 2.5


def test_sqrt_and_atan2():
    y, x = Real(), Real()
    r, a = sqrt(y), atan2(y, x)
    terms = _terms(r, a)
    assert isinstance(terms[0].itype, _rl.Sqrt) and isinstance(terms[1].itype, _rl.Atan2)
    state = _run(terms, {y._emit().id: torch.tensor([[4.0]]), x._emit().id: torch.tensor([[-4.0]])})
    assert state[r._emit().id].item() == 2.0
    assert state[a._emit().id].item() == pytest.approx(3 * torch.pi / 4)


@pytest.mark.parametrize(
    "f, op, ref",
    [
        (sin, _rl.Sin, torch.sin),
        (cos, _rl.Cos, torch.cos),
        (tan, _rl.Tan, torch.tan),
        (asin, _rl.Asin, torch.asin),
        (acos, _rl.Acos, torch.acos),
        (atan, _rl.Atan, torch.atan),
        (exp, _rl.Exp, torch.exp),
        (log, _rl.Log, torch.log),
    ],
)
def test_pointwise_functions(f, op, ref):
    x = Real((1, 3))
    e = f(x)
    terms = _terms(e)
    assert isinstance(terms[-1].itype, op) and e.dtype == x.dtype
    vals = torch.tensor([[0.1, 0.5, 0.9]])
    assert torch.allclose(_run(terms, {x._emit().id: vals})[e._emit().id], ref(vals))
    with pytest.raises(ValueError, match="degree 0"):
        f(d(x))


def test_sqrt_and_atan2_need_reals():
    i = Int()
    with pytest.raises(TypeError):
        sqrt(i)
    with pytest.raises(TypeError):
        atan2(i, 1)


def test_sqrt_and_atan2_need_plain_reals():
    x = Real()
    dx = d(x)
    with pytest.raises(ValueError, match="degree 0"):
        sqrt(dx)
    with pytest.raises(ValueError, match="degree 0"):
        atan2(dx, dx)
    with pytest.raises(ValueError, match="degree 0"):
        atan2(x, dx)


def test_real_operations_take_the_degree_of_their_operands():
    x = Real()
    dx = d(x)
    s = dx + 1.0  # the literal takes the degree of `dx`
    terms = _terms(s)
    assert tensor_of_term(terms[-2]) is not None and terms[-2].itype.cod == (T(rr.real.Real([1, 1])),)
    assert terms[-1].itype.dom == (T(rr.real.Real([1, 1])),) * 2 and s.dtype == T(rr.real.Real([1, 1]))
    p = x * dx  # degrees add up
    assert _terms(p)[-1].itype.dom == (rr.real.Real([1, 1]), T(rr.real.Real([1, 1]))) and p.dtype == T(rr.real.Real([1, 1]))
    q = dx / x  # degrees are taken off
    assert _terms(q)[-1].itype.dom == (T(rr.real.Real([1, 1])), rr.real.Real([1, 1])) and q.dtype == T(rr.real.Real([1, 1]))
    c = dx < 1.0  # compared at their degree
    assert _terms(c)[-1].itype.dom == (T(rr.real.Real([1, 1])),) * 2 and c.dtype == rr.bool.Bool([1, 1])
    h = abs(dx)
    assert _terms(h)[-1].itype.dom == (T(rr.real.Real([1, 1])),) and h.dtype == T(rr.real.Real([1, 1]))


def test_division_by_a_real_of_a_higher_degree_is_not_defined():
    x = Real()
    dx = d(x)
    with pytest.raises(ValueError, match="negative degree"):
        x / dx


def test_neg_keeps_the_degree_of_reals():
    x = Real()
    d1 = d(x)
    n, m = -x, -d1
    terms = _terms(n, m)
    assert terms[0].itype.dom == (rr.real.Real([1, 1]),) and n.dtype == rr.real.Real([1, 1])
    assert terms[1].itype.dom == (T(rr.real.Real([1, 1])),) and m.dtype == T(rr.real.Real([1, 1]))


# theory errors are deprecated - the python API has become permissive
# def test_mul_of_two_variables_is_nonlinear():
#     x, y = Int(), Int()
#     with pytest.raises(TheoryError):
#         _ = x * y


def test_mul_of_two_variables():
    x, y = Int(), Int()
    e = x * y
    terms = _terms(e)
    assert isinstance(terms[-1].itype, rr.int.Mul)
    assert _run(terms, {x._emit().id: _int(3), y._emit().id: _int(4)})[e._emit().id].item() == 12


def test_matmul():
    a, b = Real([2, 3]), Real([3, 4])
    e = a @ b
    terms = _terms(e)
    assert terms[-1].itype == _rl.MatMul([rr.real.Real([2, 3]), rr.real.Real([3, 4])])
    assert e.dtype == rr.real.Real([2, 4])
    av, bv = torch.rand(2, 3), torch.rand(3, 4)
    assert torch.allclose(_run(terms, {a._emit().id: av, b._emit().id: bv})[e._emit().id], av @ bv)


# --- raw operands coerce to their sibling ----------------------------------


def test_raw_operands_coerce_to_their_sibling():
    x = Bool()
    assert isinstance(x & True, BExpr)
    b = num(0.3, over="R")
    assert isinstance(b + 1.0, RExpr)
    # a raw operand of matmul is coerced to my sort, shape included, so a factor of
    # another shape is built explicitly
    t = num([0.1, 1.0], over="R")
    with pytest.raises(ValueError):  # the constant rejects the codomain of my shape
        t @ torch.tensor([[0.2], [0.5]])
    u = t @ num(torch.tensor([[0.2], [0.5]]), over="R")
    assert isinstance(u, RExpr) and u.dtype == rr.real.Real([1, 1])


# --- events ----------------------------------------------------------------------

COND = rr.bool.Bool([1, 1])


def test_an_event_is_shifted_by_a_boolean_in_either_order():
    e, c = Event(), Bool()
    ev = e.dtype
    for build, dom in [
        (lambda: e ^ c, [ev, COND]),
        (lambda: c ^ e, [COND, ev]),
        (lambda: e ^ True, [ev, COND]),
        (lambda: False ^ e, [COND, ev]),
        (lambda: ~e, [ev, COND]),
    ]:
        r = build()
        terms = _terms(r)
        assert isinstance(r, EExpr) and r.dtype == ev
        assert terms[-1].itype == _ev.Xor(dom)
    # two values of it differ by a boolean
    diff = X(e) ^ e
    terms = _terms(diff)
    assert isinstance(diff, BExpr) and diff.dtype == COND
    assert [t.itype for t in terms] == [_ev.Xor([ev, ev])]


def test_an_event_meets_no_other_event_and_no_number():
    e, f = Event(), Event()
    # the exclusive or rejects any other domain of events and booleans: another event, a
    # wider boolean
    for build in [
        lambda: e ^ f,
        lambda: e ^ Bool([2, 2]),
        lambda: Bool([2, 2]) ^ e,
        lambda: e ^ 1,  # a number is no boolean
    ]:
        with pytest.raises(ValueError):
            build()
    # a word is no sort of events, and an event is neither a condition, nor chosen
    # between: it is shifted, `e ^ c`
    for build in [
        lambda: e ^ Unsigned(8),
        lambda: e & e,
        lambda: ite(e, "on", "off"),
        lambda: ite(e != e, e, ~e),
        lambda: ite(e != e, e, f),
    ]:
        with pytest.raises(TypeError):
            build()


def test_two_values_of_an_event_compare_by_their_difference():
    # `x != y` is the difference `x ^ y` of two values of an event, and `x == y` its
    # negation, so that `X(e) != e` is whether it happens: not
    # Python's own comparison, by identity, the constant `True`
    e = Event()
    ev, n = e.dtype, X(e)
    assert isinstance(e, EExpr) and isinstance(ev, rr.event.Event) and not hasattr(e, "shape")
    happens = n != e
    terms = _terms(happens)
    assert isinstance(happens, BExpr) and happens.dtype == COND
    assert [t.itype for t in terms] == [_ev.Xor([ev, ev])]
    # an `Event` variable is a subclass of the class of `X(e)`, so Python asks it first: the term
    # reads it first, and the difference is symmetric
    assert {w.id for w in terms[0].read} == {n._emit().id, e._emit().id}
    kept = n == e
    terms = _terms(kept)
    assert isinstance(kept, BExpr) and kept.dtype == COND
    assert [t.itype for t in terms] == [_ev.Xor([ev, ev]), rr.bool.Not(COND)]


def test_an_event_compares_with_no_other_value():
    e, f, c = Event(), Event(), Bool()
    # the values of two events never meet, as for `^`
    for build in [lambda: e == f, lambda: e != f]:
        with pytest.raises(ValueError):
            build()
    # nor is a boolean, which shifts an event (`e ^ c`), or a number a value of it, in
    # either order, rather than Python's own comparison, by identity, a constant
    for build in [
        lambda: e == True,  # noqa: E712
        lambda: e != False,  # noqa: E712
        lambda: True == e,  # noqa: E712
        lambda: e == 1,
        lambda: e != c,
        lambda: c == e,
    ]:
        with pytest.raises(TypeError):
            build()


def test_a_value_of_the_singleton_sort_compares_with_nothing():
    # the rate of change of a discrete value, of the sort `Real0`, has no operations: its
    # comparison raises, rather than being Python's own, by identity, a constant
    r = d(Bool())
    assert r.dtype == Real0()
    for build in [lambda: r == r, lambda: r != r, lambda: r == 0]:
        with pytest.raises(TypeError):
            build()


def test_ite_of_two_booleans_is_a_boolean_choice():
    c = Bool()
    r = ite(c, True, False)
    terms = _terms(r)
    assert isinstance(r, BExpr) and r.dtype == COND
    assert terms[-1].itype == rr.bool.Ite([COND, COND, COND])
    # two numbers have no sort to take
    with pytest.raises(TypeError, match="needs its sort"):
        ite(c, 1, 0)


# --- enumerations ----------------------------------------------------------------


def test_a_member_is_a_constant_of_its_enumeration():
    e = Enum("idle", "busy")
    c = Bool()
    n = ite(c, e.idle, "busy")  # a member carries its enumeration; a name takes it
    terms = _terms(n)
    assert isinstance(n, NExpr) and n.dtype == e and not hasattr(n, "shape")
    assert [t.itype for t in terms[:2]] == [e.idle, e.busy]
    assert isinstance(Variant(e), NExpr)
    # the theory checks the members: no member of that name, and a value that is no
    # member; two names have no enumeration to take
    with pytest.raises(ValueError):
        ite(c, e.idle, "done")
    for build in [lambda: ite(c, e.idle, 0), lambda: ite(c, "idle", "busy")]:
        with pytest.raises(TypeError):
            build()


def test_values_of_an_enumeration_are_compared_to_a_boolean():
    e = Enum("idle", "busy")
    x, y = Variant(e), Variant(e)
    for build, op in [
        (lambda: x == y, _en.Eq),
        (lambda: x != y, _en.Ne),
        (lambda: x == e.busy, _en.Eq),
        (lambda: x != "busy", _en.Ne),
        # the member on the left defers to the expression
        (lambda: e.busy == x, _en.Eq),
        (lambda: "busy" != x, _en.Ne),
    ]:
        r = build()
        terms = _terms(r)
        assert isinstance(r, BExpr) and r.dtype == COND
        assert terms[-1].itype == op([e, e])
        assert terms[-1].read[0].id == x._emit().id


def test_an_enumeration_meets_no_other_enumeration_and_no_other_sort():
    e, f = Enum("on", "off"), Enum("on", "off")
    x, y = Variant(e), Variant(f)
    # the theory rejects the comparison of two enumerations, a member of another and a
    # name of none
    for build in [lambda: x == y, lambda: x == f.on, lambda: x == "dim"]:
        with pytest.raises(ValueError):
            build()
    # and anything that is not an enumeration, which has no other operations
    for build in [
        lambda: x == Bool(),
        lambda: x == 0,
        lambda: x & x,
        lambda: x + x,
    ]:
        with pytest.raises(TypeError):
            build()


def test_a_value_of_an_enumeration_is_chosen_by_a_scalar_boolean():
    e = Enum("red", "green", "yellow")
    x, c = Variant(e), Bool()
    for build in [
        lambda: ite(c, x, x),
        # a member carries its enumeration: no branch needs be an expression
        lambda: ite(c, e.green, e.red),
        lambda: ite(c, x, e.red),
        lambda: ite(c, "green", x),
        lambda: ite(x == e.red, e.green, ite(x == e.green, e.yellow, e.red)),
    ]:
        r = build()
        terms = _terms(r)
        assert isinstance(r, NExpr) and r.dtype == e
        assert terms[-1].itype == _en.Ite([COND, e, e])
    # the theory chooses by a scalar condition only
    with pytest.raises(ValueError):
        ite(Bool([2, 2]), x, x)
    # and between two values of one enumeration only
    f = Enum("red", "green", "yellow")
    for build in [lambda: ite(c, x, f.red), lambda: ite(c, e.red, f.red)]:
        with pytest.raises(ValueError):
            build()
    with pytest.raises(TypeError):
        ite(c, x, 0)
