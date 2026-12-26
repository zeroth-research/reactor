"""Tests for the Z3 translation of terms (`reactor.smt.z3`).

Every operation of the theories is translated on constant operands, the resulting Z3
expressions are simplified to values, and these are checked against the torch
interpreter `reactor.eval`, which follows the same SMT-LIB2 semantics.
"""

import pytest
import torch
import numpy as np
import z3

from reactor.real import Real
from reactor.int import Int
from reactor.bool import Bool
from reactor.word import Word
from reactor.enum import Enum
from reactor.zero import Real0
from reactor import real, word
import reactor as rr
from reactor import All
from reactor.eval import eval_itype
from reactor.smt import z3 as smt

R, I, B, W = Real([2, 2]), Int([2, 2]), Bool([2, 2]), Word(8, [2, 2])  # noqa: E741
E = Enum("idle", "busy", "done")


signed, unsigned = word.signed, word.unsigned

# operands: reals exact in binary, integers of both signs, booleans of all pairs, and
# 8-bit words with high bits set (negative, read signed), zeros and shifts past the width
RX = torch.tensor([[1.5, -2.0], [0.25, 3.0]])
RY = torch.tensor([[0.5, 4.0], [-0.25, 3.0]])
IX = torch.tensor([[7, -7], [3, 0]])
IY = torch.tensor([[2, -2], [3, 5]])
BX = torch.tensor([[True, False], [True, False]])
BY = torch.tensor([[True, True], [False, False]])
WX = torch.tensor([[0xFB, 7], [0x80, 0]])
WY = torch.tensor([[2, 0], [0xFF, 3]])

A = torch.tensor([[1.0, -1.0], [0.5, 2.0], [0.0, 3.0]])
AI = torch.tensor([[1, -1], [2, 0], [0, 3]])

CASES = [
    # structural
    (All(1, R), [RX]),
    # the choice of whole matrices of each theory, by a scalar condition
    (real.broadcast.Ite([Bool([1, 1]), R, R]), [torch.tensor([[False]]), RX, RY]),
    (rr.int.broadcast.Ite([Bool([1, 1]), I, I]), [torch.tensor([[True]]), IX, IY]),
    (rr.bool.broadcast.Ite([Bool([1, 1]), B, B]), [torch.tensor([[True]]), BX, BY]),
    (word.broadcast.Ite([Bool([1, 1]), W, W]), [torch.tensor([[False]]), WX, WY]),
    (real.Zero(R), []),
    (word.Zero(W), []),
    (word.Fill(W), []),
    # constants, linear and affine maps
    (real.Num(RX), []),
    (rr.int.Num(IX), []),
    (rr.bool.Truth(BX), []),
    (word.Num(WX, W), []),
    (real.Linear(A, R), [RX]),
    (rr.int.Linear(AI, I), [IX]),
    (real.Affine(A, A, Real([2, 2])), [RX]),
    (rr.int.Affine(AI, AI, Int([2, 2])), [IX]),
    (real.Scale(RY, R), [RX]),
    (rr.int.Scale(IY, I), [IX]),
    # reals
    (real.Add([R, R]), [RX, RY]),
    (real.Sub([R, R]), [RX, RY]),
    (real.Mul([R, R]), [RX, RY]),
    (real.Div([R, R]), [RX, RY]),
    (real.Neg(R), [RX]),
    (real.Abs(R), [RX]),
    (real.ReLU(R), [RX]),
    (real.Min([R, R]), [RX, RY]),
    (real.Max([R, R]), [RX, RY]),
    (real.Argmax(R), [RX]),
    (real.Transpose(R), [RX]),
    (real.MatMul([R, R]), [RX, RY]),
    (real.Ite([B, R, R]), [BX, RX, RY]),
    (real.Eq([R, R]), [RX, RY]),
    (real.Ne([R, R]), [RX, RY]),
    (real.Lt([R, R]), [RX, RY]),
    (real.Le([R, R]), [RX, RY]),
    (real.Gt([R, R]), [RX, RY]),
    (real.Ge([R, R]), [RX, RY]),
    # integers
    (rr.int.Add([I, I]), [IX, IY]),
    (rr.int.Sub([I, I]), [IX, IY]),
    (rr.int.Mul([I, I]), [IX, IY]),
    (rr.int.Div([I, I]), [IX, IY]),
    (rr.int.Mod([I, I]), [IX, IY]),
    (rr.int.Neg(I), [IX]),
    (rr.int.Abs(I), [IX]),
    (rr.int.ReLU(I), [IX]),
    (rr.int.Min([I, I]), [IX, IY]),
    (rr.int.Max([I, I]), [IX, IY]),
    (rr.int.Argmax(I), [IX]),
    (rr.int.Transpose(I), [IX]),
    (rr.int.MatMul([I, I]), [IX, IY]),
    (rr.int.Ite([B, I, I]), [BX, IX, IY]),
    (rr.int.Eq([I, I]), [IX, IY]),
    (rr.int.Ne([I, I]), [IX, IY]),
    (rr.int.Lt([I, I]), [IX, IY]),
    (rr.int.Le([I, I]), [IX, IY]),
    (rr.int.Gt([I, I]), [IX, IY]),
    (rr.int.Ge([I, I]), [IX, IY]),
    # booleans
    (rr.bool.And([B, B]), [BX, BY]),
    (rr.bool.Or([B, B]), [BX, BY]),
    (rr.bool.Xor([B, B]), [BX, BY]),
    (rr.bool.Implies([B, B]), [BX, BY]),
    (rr.bool.Not(B), [BX]),
    (rr.bool.Eq([B, B]), [BX, BY]),
    (rr.bool.Ne([B, B]), [BX, BY]),
    (rr.bool.Ite([B, B, B]), [BX, BX, BY]),
    (rr.bool.reduce.And(0, B), [BX]),
    (rr.bool.reduce.And(1, B), [BX]),
    (rr.bool.reduce.Or(0, B), [BY]),
    (rr.bool.reduce.Or(1, B), [BY]),
    (
        rr.bool.reduce.And(1, Bool([2, 3])),
        [torch.tensor([[True, True, True], [True, False, True]])],
    ),
    # words: comparisons
    (word.Eq([W, W]), [WX, WY]),
    (word.Ne([W, W]), [WX, WY]),
    (unsigned.Lt([W, W]), [WX, WY]),
    (unsigned.Le([W, W]), [WX, WY]),
    (unsigned.Gt([W, W]), [WX, WY]),
    (unsigned.Ge([W, W]), [WX, WY]),
    (signed.Lt([W, W]), [WX, WY]),
    (signed.Le([W, W]), [WX, WY]),
    (signed.Gt([W, W]), [WX, WY]),
    (signed.Ge([W, W]), [WX, WY]),
    # words: arithmetic, with division by zero
    (word.Add([W, W]), [WX, WY]),
    (word.Sub([W, W]), [WX, WY]),
    (word.Mul([W, W]), [WX, WY]),
    (word.Neg(W), [WX]),
    (signed.Abs(W), [WX]),
    (unsigned.Div([W, W]), [WX, WY]),
    (unsigned.Rem([W, W]), [WX, WY]),
    (signed.Div([W, W]), [WX, WY]),
    (signed.Rem([W, W]), [WX, WY]),
    (signed.Mod([W, W]), [WX, WY]),
    # words: bitwise
    (word.And([W, W]), [WX, WY]),
    (word.Or([W, W]), [WX, WY]),
    (word.Xor([W, W]), [WX, WY]),
    (word.Not(W), [WX]),
    (word.Nand([W, W]), [WX, WY]),
    (word.Nor([W, W]), [WX, WY]),
    (word.Xnor([W, W]), [WX, WY]),
    # words: shifts past the width, rotations and resizing
    (word.Shl([W, W]), [WX, WY]),
    (unsigned.Shr([W, W]), [WX, WY]),
    (signed.Shr([W, W]), [WX, WY]),
    (word.RotateLeft(3, W), [WX]),
    (word.RotateRight(3, W), [WX]),
    (word.Concat([W, W]), [WX, WY]),
    (word.Extract(6, 3, W), [WX]),
    (word.Repeat(2, W), [WX]),
    (unsigned.Extend(8, W), [WX]),
    (signed.Extend(8, W), [WX]),
    (word.Ite([B, W, W]), [BX, WX, WY]),
    # enumerations, of a value each: a member, and the comparisons of two, equal or not
    (rr.enum.Member("busy", E), []),
    (rr.enum.Eq([E, E]), [torch.tensor([[1]]), torch.tensor([[1]])]),
    (rr.enum.Eq([E, E]), [torch.tensor([[0]]), torch.tensor([[2]])]),
    (rr.enum.Ne([E, E]), [torch.tensor([[1]]), torch.tensor([[1]])]),
    (rr.enum.Ne([E, E]), [torch.tensor([[0]]), torch.tensor([[2]])]),
    (rr.enum.Ite([Bool([1, 1]), E, E]), [torch.tensor([[True]]), torch.tensor([[0]]), torch.tensor([[2]])]),
    (rr.enum.Ite([Bool([1, 1]), E, E]), [torch.tensor([[False]]), torch.tensor([[0]]), torch.tensor([[2]])]),
]


def _z3_value(sort, v):
    """The Z3 constant of the entry `v` of a matrix of `sort`."""
    match sort:
        case Real():
            return z3.RealVal(str(float(v)))
        case Int():
            return z3.IntVal(int(v))
        case Bool():
            return z3.BoolVal(bool(v))
        case Word(w):
            return z3.BitVecVal(int(v), w)
        case Enum():
            # the member at the position `v`
            _, members = smt._enum_sort(sort)
            return members[list(sort)[int(v)]]


def _z3_matrix(sort, t):
    return np.array(
        [[_z3_value(sort, v) for v in row] for row in t.tolist()], dtype=object
    )


def _python_value(e):
    """The value of the closed Z3 expression `e`."""
    e = z3.simplify(e)
    if z3.is_true(e) or z3.is_false(e):
        return z3.is_true(e)
    if z3.is_rational_value(e):
        return float(e.as_fraction())
    if z3.is_int_value(e) or z3.is_bv_value(e):
        return e.as_long()
    if e.sort().kind() == z3.Z3_DATATYPE_SORT:
        # a member of an enumeration, as its position
        s = e.sort()
        return [s.constructor(i) for i in range(s.num_constructors())].index(e.decl())
    raise AssertionError(f"not a value: {e}")


def _dom(op, args):
    """The sorts that `op` reads, one per operand in `args`: none, when it reads nothing."""
    if not args:
        return []
    return list(op.dom)


IDS = [
    f"{type(op).__module__.removeprefix('reactor.')}.{type(op).__name__}"
    for op, _ in CASES
]


@pytest.mark.parametrize("op,args", CASES, ids=IDS)
def test_z3_agrees_with_eval(op, args):
    expected = eval_itype(op, args)[0]
    read = [_z3_matrix(s, t) for s, t in zip(_dom(op, args), args)]
    got = smt.eval(op, read)[0]
    got = np.vectorize(_python_value, otypes=[object])(got)
    assert list(got.shape) == list(expected.shape)
    assert list(got.flat) == pytest.approx(expected.flatten().tolist())


def test_the_sort_of_the_entries_of_a_value():
    assert smt.sort(Real([2, 3])) == z3.RealSort()
    assert smt.sort(Int([1, 1])) == z3.IntSort()
    assert smt.sort(Bool([1, 4])) == z3.BoolSort()
    assert smt.sort(Word(8, [2, 2])) == z3.BitVecSort(8)
    # an enumeration, the same sort each time, of its members
    assert smt.sort(E) == smt.sort(E) == smt.eval(E.idle, [])[0][0, 0].sort()
    with pytest.raises(NotImplementedError, match="no Z3 sort"):
        smt.sort(Real0())


def test_the_initial_value_of_an_event_is_false():
    assert z3.is_false(smt.eval(rr.event.Even(rr.event.Event()), [])[0][0, 0])


def test_drop_constrains_nothing():
    assert smt.eval(rr.All(0, Int([1, 1])), [np.array([[z3.Int("x")]], dtype=object)]) == []


def test_an_event_is_a_boolean_and_its_xor_is_xor():
    e = rr.event.Event()
    assert smt.sort(e) == z3.BoolSort()
    x, y = z3.Bools("x y")
    for op in [rr.event.Xor([e, e]), rr.event.Xor([e, Bool([1, 1])]), rr.event.Xor([Bool([1, 1]), e])]:
        out = smt.eval(op, [np.array([[x]], dtype=object), np.array([[y]], dtype=object)])[0]
        assert out.shape == (1, 1)
        solver = z3.Solver()
        solver.add(out[0, 0] != z3.Xor(x, y))
        assert solver.check() == z3.unsat


def test_a_value_of_an_enumeration_is_one_of_its_members():
    # an arbitrary value is some member, and no other value
    x = z3.Const("x", smt.sort(E))
    members = [smt.eval(m, [])[0][0, 0] for m in E]
    solver = z3.Solver()
    solver.add([x != m for m in members])
    assert solver.check() == z3.unsat
    # the members of two enumerations of the same names are of two sorts
    f = Enum("idle", "busy", "done")
    assert not smt.eval(f.idle, [])[0][0, 0].sort().eq(members[0].sort())
    # the sort and the members named as they are written: distinct across enumerations
    assert str(members[0].sort()) == str(E)
    assert [str(m) for m in members] == [f"{E}.{n}" for n in ["idle", "busy", "done"]]
    assert str(smt.eval(f.idle, [])[0][0, 0]) == f"{f}.idle" != f"{E}.idle"


def _havoc(sort):
    """A fresh Z3 value of the enumeration `sort`."""
    z3_sort, _ = smt._enum_sort(sort)
    return z3.FreshConst(z3_sort)


def _const(member):
    """The Z3 constant of `member`."""
    return smt.eval(member, [])[0][0, 0]


def _reparsed(solver):
    """A new solver of the assertions of `solver`, through SMT-LIB2."""
    again = z3.Solver()
    again.from_string(solver.to_smt2())
    return again


def test_a_member_named_true_is_not_the_boolean_true():
    e = Enum("true", "false")
    s = z3.Solver()
    s.add(z3.Bool("p") == z3.BoolVal(True), _havoc(e) == _const(e["false"]))
    assert _reparsed(s).check() == z3.sat
    assert not z3.is_true(_const(e["true"]))


def test_a_model_tells_the_members_of_two_enumerations_apart():
    a, b = Enum("far", "near"), Enum("far", "near")
    xa, xb = _havoc(a), _havoc(b)
    s = z3.Solver()
    s.add(xa == _const(a.far), xb == _const(b.far))
    assert s.check() == z3.sat
    va, vb = str(s.model().eval(xa)), str(s.model().eval(xb))
    # each value names its member, and differs from the other's
    assert "far" in va and "far" in vb and va != vb
