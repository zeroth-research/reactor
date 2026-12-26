"""Tests for the symbolic term evaluation engine.

Tests the operations of the theories (Add, And, Or, Not, Ite, ReLU, etc.) and
multi-step execution of hand-built modules.
"""
import pytest
import torch
from reactor import Wire, Term, Block, Module, T, Var
import reactor as rr
from reactor.zero import Zero
from reactor.bool import Bool
from reactor.real import Real
from reactor.int import Int
from reactor.word import Word
from reactor import real, word, All
from reactor.eval import eval_itype, execute_init, execute_next


# The wires of the variables, minted here on first use: the latched and the next wire of
# each.
_LTCS = {}
_NEXTS = {}


def ltc(v):
    """The wire of the latched value of the variable `v`."""
    if v not in _LTCS:
        _LTCS[v] = Wire(v.dtype)
    return _LTCS[v]


def X(v):
    """The wire of the next value of the variable `v`."""
    if v not in _NEXTS:
        _NEXTS[v] = Wire(v.dtype)
    return _NEXTS[v]


# ── helpers ──────────────────────────────────────────────────────────────────

def _run_module(module, n_steps, env_inputs_fn=None):
    """Run a hand-built module for n_steps, returning the latched values of the variables
    after each step.

    env_inputs_fn(step) returns a dict of {variable: tensor}, the next values of the
    external variables, or None; those of step 0 serve the init too.
    """
    def inputs(step):
        return dict(env_inputs_fn(step) or {}) if env_inputs_fn else {}

    nexts = inputs(0)
    execute_init(nexts, module.atoms)
    latched = dict(nexts)
    history = [dict(latched)]

    for step in range(n_steps):
        nexts = inputs(step)
        execute_next(latched, nexts, module.atoms)
        latched.update(nexts)
        history.append(dict(latched))

    return latched, history


def _get(state, var):
    """The latched value of a variable."""
    return state[var]


# ── counter ──────────────────────────────────────────────────────────────────

def _make_counter():
    """Simple counter: init x=0, update x'=x+1."""
    x = Var(Int([1, 1]))

    init = [Term(rr.int.Num(torch.tensor([[0]], dtype=torch.int64), Int([1, 1])), [X(x)])]
    one = Wire(Int([1, 1]))
    nxt = [
        Term(rr.int.Num(torch.tensor([[1]], dtype=torch.int64), Int([1, 1])), [one]),
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [X(x)], [ltc(x), one]),
    ]
    m = Module.sequential([x], [x], [], Block([], [X(x)], init), Block([ltc(x)], [X(x)], nxt))
    return m, x


def test_counter():
    m, x = _make_counter()
    state, history = _run_module(m, 10)

    assert int(_get(history[0], x).item()) == 0
    assert int(_get(history[1], x).item()) == 1
    assert int(_get(history[2], x).item()) == 2
    assert int(_get(history[10], x).item()) == 10


def test_basic_eval_counter():
    """Raw term evaluation: run init then one update step manually, over the wires of
    each block."""
    m, x = _make_counter()
    assert m.closed()
    [atom] = m.atoms
    init, nxt = atom.init, atom.next

    env = {}
    for t in init:
        env.update(zip([w.id for w in t.write], eval_itype(t.itype, [env[w.id] for w in t.read])))
    x0 = env[init.write[0].id]

    env = {nxt.read[0].id: x0}
    for t in nxt:
        env.update(zip([w.id for w in t.write], eval_itype(t.itype, [env[w.id] for w in t.read])))

    assert env[nxt.write[0].id] == 1


def test_drop_writes_nothing():
    """The default init of an atom drops the variables it awaits: evaluating it ignores
    their values."""
    e = rr.event.Event()
    y, a = Var(e), Var(e)
    na, ny = Wire(e), Wire(e)
    nxt = Block([na], [ny], [Term(All(1, e), [ny], [na])])
    atom = rr.Atom.default_sequential([y], [], [a], nxt)
    assert any(isinstance(t.itype, rr.All) and t.itype.n == 0 for t in atom.init)

    assert eval_itype(rr.All(0, e), [torch.tensor([[True]])]) == []
    nexts = {a: torch.tensor([[True]])}
    execute_init(nexts, [atom])
    assert nexts[y].item() is False


# ── boolean logic ────────────────────────────────────────────────────────────

def test_boolean_logic():
    """AND/OR/NOT: state wires computed from each other."""
    a = Var(Bool([1, 1]))
    b = Var(Bool([1, 1]))
    c = Var(Bool([1, 1]))

    init = [
        Term(rr.bool.Truth(torch.tensor([[True]]), Bool([1, 1])), [X(a)]),
        Term(rr.bool.Truth(torch.tensor([[False]]), Bool([1, 1])), [X(b)]),
        Term(rr.bool.Not(Bool([1, 1])), [X(c)], [X(a)]),
    ]
    nxt = [
        Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [X(a)], [ltc(a), ltc(b)]),
        Term(rr.bool.Or([Bool([1, 1]), Bool([1, 1])]), [X(b)], [ltc(a), ltc(b)]),
        Term(rr.bool.Not(Bool([1, 1])), [X(c)], [ltc(c)]),
    ]
    init = Block([], [X(a), X(b), X(c)], init)
    nxt = Block([ltc(a), ltc(b), ltc(c)], [X(a), X(b), X(c)], nxt)
    m = Module.sequential([a, b, c], [a, b, c], [], init, nxt)
    state, history = _run_module(m, 2)

    # After init: a=True, b=False, c=not(True)=False
    assert bool(_get(history[0], a).item()) is True
    assert bool(_get(history[0], b).item()) is False
    assert bool(_get(history[0], c).item()) is False

    # Step 1: a'=and(T,F)=F, b'=or(T,F)=T, c'=not(F)=T
    assert bool(_get(history[1], a).item()) is False
    assert bool(_get(history[1], b).item()) is True
    assert bool(_get(history[1], c).item()) is True

    # Step 2: a'=and(F,T)=F, b'=or(F,T)=T, c'=not(T)=F
    assert bool(_get(history[2], a).item()) is False
    assert bool(_get(history[2], b).item()) is True
    assert bool(_get(history[2], c).item()) is False


# ── ite branching ────────────────────────────────────────────────────────────

def test_ite():
    """Ite branching: cond toggles, x depends on previous x."""
    cond = Var(Bool([1, 1]))
    x = Var(Int([1, 1]))

    init = [
        Term(rr.bool.Truth(torch.tensor([[True]]), Bool([1, 1])), [X(cond)]),
        Term(rr.int.Num(torch.tensor([[0]], dtype=torch.int64), Int([1, 1])), [X(x)]),
    ]

    one = Wire(Int([1, 1]))
    two = Wire(Int([1, 1]))
    tmp1 = Wire(Int([1, 1]))
    tmp2 = Wire(Int([1, 1]))

    nxt = [
        Term(rr.bool.Not(Bool([1, 1])), [X(cond)], [ltc(cond)]),
        Term(rr.int.Num(torch.tensor([[1]], dtype=torch.int64), Int([1, 1])), [one]),
        Term(rr.int.Num(torch.tensor([[2]], dtype=torch.int64), Int([1, 1])), [two]),
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [tmp1], [ltc(x), one]),
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [tmp2], [ltc(x), two]),
        Term(rr.int.Ite([Bool([1, 1]), Int([1, 1]), Int([1, 1])]), [X(x)], [ltc(cond), tmp1, tmp2]),
    ]
    init = Block([], [X(cond), X(x)], init)
    nxt = Block([ltc(cond), ltc(x)], [X(cond), X(x)], nxt)
    m = Module.sequential([cond, x], [cond, x], [], init, nxt)
    state, history = _run_module(m, 2)

    # After init: cond=True, x=0
    assert bool(_get(history[0], cond).item()) is True
    assert int(_get(history[0], x).item()) == 0

    # Step 1: cond'=F, x'=ite(T, 0+1, 0+2)=1
    assert bool(_get(history[1], cond).item()) is False
    assert int(_get(history[1], x).item()) == 1

    # Step 2: cond'=T, x'=ite(F, 1+1, 1+2)=3
    assert bool(_get(history[2], cond).item()) is True
    assert int(_get(history[2], x).item()) == 3


# ── tensor ops ───────────────────────────────────────────────────────────────

def test_tensor_ops():
    """ReLU on an Int vector state."""
    data = Var(Int([1, 4]))

    init = [
        Term(rr.int.Num(torch.tensor([[-1, 2, 3, -4]], dtype=torch.int64), Int([1, 4])), [X(data)]),
    ]
    nxt = [
        Term(rr.int.ReLU(Int([1, 4])), [X(data)], [ltc(data)]),
    ]
    m = Module.sequential([data], [data], [], Block([], [X(data)], init), Block([ltc(data)], [X(data)], nxt))
    state, history = _run_module(m, 2)

    # Wire data is stored as 2-D `(1, N)`; reshape to match.
    expected = torch.tensor([[-1, 2, 3, -4]], dtype=torch.int64)
    assert torch.equal(_get(history[0], data), expected)

    # Step 1: relu([-1,2,3,-4]) = [0,2,3,0]
    assert torch.equal(_get(history[1], data), expected.relu())

    # Step 2: relu([0,2,3,0]) = [0,2,3,0] (fixed point)
    assert torch.equal(_get(history[2], data), expected.relu())


# ── bit-vectors ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("a,b,width,expected", [
    (3, 4, 8, 7),  # ordinary add
    (200, 100, 8, 44),  # wraps modulo 2^8
])
def test_bv_add_masks_to_width(a, b, width, expected):
    """Word results are reduced modulo 2^width, the width carried by the op."""
    out = Wire(Word(width, [1, 1]))
    term = Term(word.Add([Word(width, [1, 1]), Word(width, [1, 1])]), [out], [Wire(Word(width, [1, 1])), Wire(Word(width, [1, 1]))])
    got = eval_itype(term.itype, [torch.tensor([[a]]), torch.tensor([[b]])])
    assert got[0].flatten().tolist() == [expected]


@pytest.mark.parametrize("width", [64, 100])
def test_words_of_64_bits_or_more_are_rejected(width):
    """Words are stored as `int64`, and computed wrongly from 64 bits on."""
    sort = Word(width, [1, 1])
    x, y = torch.tensor([[1 << 62]]), torch.tensor([[1 << 62]])
    with pytest.raises(AssertionError, match="64 bits or more"):
        eval_itype(word.Add([sort, sort]), [x, y])
    # a comparison writes a boolean, and reads the words
    with pytest.raises(AssertionError, match="64 bits or more"):
        eval_itype(word.unsigned.Lt([sort, sort]), [x, y])
    # a constant reads nothing, and writes the word
    with pytest.raises(AssertionError, match="64 bits or more"):
        eval_itype(word.Num(torch.tensor([[0]]), sort), [])


def test_words_of_63_bits_are_evaluated():
    sort = Word(63, [1, 1])
    x = torch.tensor([[1 << 62]])
    assert eval_itype(word.Add([sort, sort]), [x, x])[0].item() == 0
    assert eval_itype(word.unsigned.Lt([sort, sort]), [x, torch.tensor([[1]])])[0].item() is False


# ── comparisons ──────────────────────────────────────────────────────────────

def test_comparisons():
    """Eq and Lt comparisons over multiple steps, of the latched values in `next`, and
    of the initial ones in `init`."""
    a = Var(Int([1, 1]))
    b = Var(Int([1, 1]))
    eq = Var(Bool([1, 1]))
    lt = Var(Bool([1, 1]))

    init = [
        Term(rr.int.Num(torch.tensor([[3]], dtype=torch.int64), Int([1, 1])), [X(a)]),
        Term(rr.int.Num(torch.tensor([[5]], dtype=torch.int64), Int([1, 1])), [X(b)]),
        Term(rr.int.Eq([Int([1, 1]), Int([1, 1])]), [X(eq)], [X(a), X(b)]),
        Term(rr.int.Lt([Int([1, 1]), Int([1, 1])]), [X(lt)], [X(a), X(b)]),
    ]

    one = Wire(Int([1, 1]))
    nxt = [
        Term(rr.int.Num(torch.tensor([[1]], dtype=torch.int64), Int([1, 1])), [one]),
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [X(a)], [ltc(a), one]),
        Term(All(1, Int([1, 1])), [X(b)], [ltc(b)]),
        Term(rr.int.Eq([Int([1, 1]), Int([1, 1])]), [X(eq)], [ltc(a), ltc(b)]),
        Term(rr.int.Lt([Int([1, 1]), Int([1, 1])]), [X(lt)], [ltc(a), ltc(b)]),
    ]
    init = Block([], [X(a), X(b), X(eq), X(lt)], init)
    nxt = Block([ltc(a), ltc(b)], [X(a), X(b), X(eq), X(lt)], nxt)
    m = Module.sequential([a, b, eq, lt], [a, b], [], init, nxt)
    state, history = _run_module(m, 3)

    # After init: a=3, b=5, eq(3,5)=F, lt(3,5)=T
    assert bool(history[0][eq].item()) is False
    assert bool(history[0][lt].item()) is True

    # Step 1: a'=4; eq(3,5)=F, lt(3,5)=T
    assert int(_get(history[1], a).item()) == 4
    assert bool(history[1][eq].item()) is False
    assert bool(history[1][lt].item()) is True

    # Step 2: a'=5; eq(4,5)=F, lt(4,5)=T
    assert int(_get(history[2], a).item()) == 5
    assert bool(history[2][eq].item()) is False
    assert bool(history[2][lt].item()) is True

    # Step 3: a'=6; eq(5,5)=T, lt(5,5)=F
    assert int(_get(history[3], a).item()) == 6
    assert bool(history[3][eq].item()) is True
    assert bool(history[3][lt].item()) is False


# ── env inputs ───────────────────────────────────────────────────────────────

def test_env_inputs():
    """Module with external inputs: counter that adds env input each step."""
    x = Var(Int([1, 1]))
    env = Var(Int([1, 1]))

    init = [
        Term(rr.int.Num(torch.tensor([[0]], dtype=torch.int64), Int([1, 1])), [X(x)]),
    ]
    nxt = [
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [X(x)], [ltc(x), X(env)]),
    ]
    init = Block([X(env)], [X(x)], init)
    nxt = Block([ltc(x), X(env)], [X(x)], nxt)
    m = Module.sequential([x], [x], [env], init, nxt)

    inputs_seq = [
        {env: torch.tensor([[5]], dtype=torch.int64)},
        {env: torch.tensor([[3]], dtype=torch.int64)},
    ]
    state, history = _run_module(m, 2, env_inputs_fn=lambda step: inputs_seq[step])

    assert int(_get(history[0], x).item()) == 0
    assert int(_get(history[1], x).item()) == 5
    assert int(_get(history[2], x).item()) == 8


# ── 2-bit counter circuit ───────────────────────────────────────────────────

def _make_twobitcounter():
    b0 = Var(Bool([1, 1]))
    b1 = Var(Bool([1, 1]))
    enable = Var(Bool([1, 1]))

    init = [
        Term(rr.bool.Truth(torch.tensor([[False]]), Bool([1, 1])), [X(b0)]),
        Term(rr.bool.Truth(torch.tensor([[False]]), Bool([1, 1])), [X(b1)]),
    ]

    not_b0 = Wire(Bool([1, 1]))
    not_b1 = Wire(Bool([1, 1]))
    b0_and_enable = Wire(Bool([1, 1]))

    nxt = [
        Term(rr.bool.Not(Bool([1, 1])), [not_b0], [ltc(b0)]),
        Term(rr.bool.Ite([Bool([1, 1])] * 3), [X(b0)], [X(enable), not_b0, ltc(b0)]),
        Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [b0_and_enable], [ltc(b0), X(enable)]),
        Term(rr.bool.Not(Bool([1, 1])), [not_b1], [ltc(b1)]),
        Term(rr.bool.Ite([Bool([1, 1])] * 3), [X(b1)], [b0_and_enable, not_b1, ltc(b1)]),
    ]

    init = Block([X(enable)], [X(b0), X(b1)], init)
    nxt = Block([ltc(b0), ltc(b1), X(enable)], [X(b0), X(b1)], nxt)
    m = Module.sequential([b0, b1], [b0, b1], [enable], init, nxt)
    return m, b0, b1, enable


def _bits(state, b0, b1):
    return (bool(state[b1].item()), bool(state[b0].item()))


def test_twobitcounter_initial_state():
    m, b0, b1, enable = _make_twobitcounter()
    state, _ = _run_module(m, 0, env_inputs_fn=lambda _: {enable: torch.tensor([[False]])})
    assert _bits(state, b0, b1) == (False, False)


def test_twobitcounter_count_sequence():
    """Stepping with enable=True cycles 00->01->10->11->00."""
    m, b0, b1, enable = _make_twobitcounter()
    EN = {enable: torch.tensor([[True]])}

    state, history = _run_module(m, 4, env_inputs_fn=lambda _: EN)

    expected = [
        (False, False),  # 0
        (False, True),  # 1
        (True, False),  # 2
        (True, True),  # 3
        (False, False),  # 0 (wrap)
    ]
    for i, exp in enumerate(expected):
        assert _bits(history[i], b0, b1) == exp, f"step {i}: expected {exp}"


def test_twobitcounter_hold():
    """Enable=False leaves state unchanged."""
    m, b0, b1, enable = _make_twobitcounter()
    EN = {enable: torch.tensor([[True]])}
    HLD = {enable: torch.tensor([[False]])}

    # Advance to state 2, then hold 3 steps
    inputs = [EN, EN, HLD, HLD, HLD]
    state, history = _run_module(m, 5, env_inputs_fn=lambda s: inputs[s])

    assert _bits(history[2], b0, b1) == (True, False)  # state 2
    assert _bits(history[3], b0, b1) == (True, False)  # hold
    assert _bits(history[4], b0, b1) == (True, False)  # hold
    assert _bits(history[5], b0, b1) == (True, False)  # hold


def test_twobitcounter_mixed():
    """Interleaved enable/hold steps."""
    m, b0, b1, enable = _make_twobitcounter()
    EN = {enable: torch.tensor([[True]])}
    HLD = {enable: torch.tensor([[False]])}

    inputs = [EN, HLD, EN, HLD, HLD, EN, EN]
    state, history = _run_module(m, 7, env_inputs_fn=lambda s: inputs[s])

    assert _bits(history[1], b0, b1) == (False, True)  # 0->1
    assert _bits(history[2], b0, b1) == (False, True)  # hold
    assert _bits(history[3], b0, b1) == (True, False)  # 1->2
    assert _bits(history[4], b0, b1) == (True, False)  # hold
    assert _bits(history[5], b0, b1) == (True, False)  # hold
    assert _bits(history[6], b0, b1) == (True, True)  # 2->3
    assert _bits(history[7], b0, b1) == (False, False)  # 3->0


# ── single ops ───────────────────────────────────────────────────────────────

def _w(*vals):
    return torch.tensor([list(vals)], dtype=torch.int64)


def test_ite_op_picks_pointwise():
    c = torch.tensor([[True, False, True]])
    got = eval_itype(real.Ite([Bool([1, 3]), Real([1, 3]), Real([1, 3])]), [c, torch.tensor([[1., 2., 3.]]), torch.tensor([[4., 5., 6.]])])
    assert got[0].tolist() == [[1., 5., 3.]]


def test_argmax_writes_flat_index_as_1x1():
    got = eval_itype(rr.int.Argmax(Int([2, 2])), [torch.tensor([[1, 9], [3, 4]], dtype=torch.int64)])[0]
    assert got.shape == (1, 1) and got.dtype == torch.int64 and got.item() == 1


def test_reduce_and_or_are_all_and_any_along_the_axis():
    x = torch.tensor([[True, False, True], [True, True, False]])
    And, Or = rr.bool.reduce.And, rr.bool.reduce.Or
    assert eval_itype(And(0, Bool([2, 3])), [x])[0].tolist() == [[True, False, False]]
    assert eval_itype(And(1, Bool([2, 3])), [x])[0].tolist() == [[False], [False]]
    assert eval_itype(Or(0, Bool([2, 3])), [x])[0].tolist() == [[True, True, True]]
    assert eval_itype(Or(1, Bool([2, 3])), [x])[0].tolist() == [[True], [True]]


def test_signed_abs_is_twos_complement():
    # 8-bit: 0xFB is -5, |-5| = 5; 0x80 is -128, its own absolute value
    got = eval_itype(word.signed.Abs(Word(8, [1, 3])), [_w(0xFB, 7, 0x80)])[0]
    assert got.tolist() == [[5, 7, 0x80]]


def test_sdiv_by_zero_follows_smtlib():
    # x / 0 is -1 (all ones) for x >= 0, and 1 for x < 0
    got = eval_itype(word.signed.Div([Word(8, [1, 2]), Word(8, [1, 2])]), [_w(5, 0xFB), _w(0, 0)])[0]
    assert got.tolist() == [[0xFF, 1]]


def test_udiv_and_urem_by_zero_follow_smtlib():
    assert eval_itype(word.unsigned.Div([Word(8, [1, 1]), Word(8, [1, 1])]), [_w(5), _w(0)])[0].tolist() == [[0xFF]]
    assert eval_itype(word.unsigned.Rem([Word(8, [1, 1]), Word(8, [1, 1])]), [_w(5), _w(0)])[0].tolist() == [[5]]


def test_signed_comparison_reads_twos_complement():
    # 0xFF is -1 signed, 255 unsigned: the two orders disagree
    assert eval_itype(word.signed.Lt([Word(8, [1, 1]), Word(8, [1, 1])]), [_w(0xFF), _w(1)])[0].item() is True
    assert eval_itype(word.unsigned.Lt([Word(8, [1, 1]), Word(8, [1, 1])]), [_w(0xFF), _w(1)])[0].item() is False


def test_extract_and_extend():
    assert eval_itype(word.Extract(7, 4, Word(8, [1, 1])), [_w(0xAB)])[0].tolist() == [[0xA]]
    assert eval_itype(word.signed.Extend(8, Word(8, [1, 1])), [_w(0xFB)])[0].tolist() == [[0xFFFB]]
    assert eval_itype(word.unsigned.Extend(8, Word(8, [1, 1])), [_w(0xFB)])[0].tolist() == [[0xFB]]


def test_real_constants_of_integer_tensors_are_rejected():
    # a real constant is of floating-point elements, as the other operations of real
    # arithmetic carrying tensors
    with pytest.raises(ValueError, match="floating-point"):
        real.Num(torch.tensor([[1], [2]]))


def test_implication_is_false_only_from_true_to_false():
    x = torch.tensor([[True, True, False, False]])
    y = torch.tensor([[True, False, True, False]])
    implies = rr.bool.Implies([Bool([1, 4]), Bool([1, 4])])
    assert eval_itype(implies, [x, y])[0].tolist() == [[True, False, True, True]]


def test_structural_ops():
    s = Real([1, 2])
    x = torch.tensor([[1., 2.]])
    assert torch.equal(eval_itype(All(1, s), [x])[0], x)
    # copies of the value read
    out = eval_itype(All(3, s), [x])
    assert len(out) == 3 and all(torch.equal(o, x) for o in out)
    assert eval_itype(All(0, s), [x]) == []
    # Zero writes the singleton sort, which is never evaluated
    with pytest.raises(RuntimeError, match="singleton"):
        eval_itype(Zero(), [])
    # and the zero rate of change of a real is the zero matrix
    assert eval_itype(real.Zero(T(Real([1, 2]))), [])[0].tolist() == [[0., 0.]]
    # the zero matrix of words needs no tensor, as its sort determines it
    zero = eval_itype(word.Zero(Word(8, [1, 2])), [])[0]
    assert zero.dtype == torch.int64 and zero.tolist() == [[0, 0]]
    # and so does the matrix of words whose bits are all ones
    ones = eval_itype(word.Fill(Word(8, [1, 2])), [])[0]
    assert ones.dtype == torch.int64 and ones.tolist() == [[255, 255]]


def test_the_initial_value_of_an_event_is_false():
    assert eval_itype(rr.event.Even(rr.event.Event()), [])[0].tolist() == [[False]]


def test_a_member_is_its_position_in_its_enumeration():
    e = rr.enum.Enum("idle", "busy", "done")
    # in the order of their declaration, not of their names
    assert [eval_itype(m, [])[0].tolist() for m in e] == [[[0]], [[1]], [[2]]]
    busy, done = torch.tensor([[1]]), torch.tensor([[2]])
    assert eval_itype(rr.enum.Eq([e, e]), [busy, busy])[0].tolist() == [[True]]
    assert eval_itype(rr.enum.Eq([e, e]), [busy, done])[0].tolist() == [[False]]
    assert eval_itype(rr.enum.Ne([e, e]), [busy, done])[0].tolist() == [[True]]
    # the choice between two of them, by a scalar boolean
    choice = rr.enum.Ite([Bool([1, 1]), e, e])
    assert eval_itype(choice, [torch.tensor([[True]]), busy, done])[0].tolist() == [[1]]
    assert eval_itype(choice, [torch.tensor([[False]]), busy, done])[0].tolist() == [[2]]


@pytest.mark.parametrize("x,y,q,r", [
    (7, 2, 3, 1),
    (-7, 2, -4, 1),
    (7, -2, -3, 1),   # floor division would give -4, -1
    (-7, -2, 4, 1),   # floor division would give 3, -1
])
def test_int_div_mod_are_euclidean(x, y, q, r):
    """Integer Div and Mod are Euclidean, as in SMT-LIB2: 0 <= r < |y|, x = q*y + r."""
    args = [torch.tensor([[x]], dtype=torch.int64), torch.tensor([[y]], dtype=torch.int64)]
    assert eval_itype(rr.int.Div([Int([1, 1]), Int([1, 1])]), args)[0].item() == q
    assert eval_itype(rr.int.Mod([Int([1, 1]), Int([1, 1])]), args)[0].item() == r
