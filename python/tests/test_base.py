import pytest
import torch
from reactor import Wire, Term, Block, Atom, Module, T, Var
import reactor as rr
from reactor.bool import Bool
from reactor.int import Int
from reactor.real import Real
from reactor import real, Skip


# The wires of the variables, minted here on first use: the latched, the next and the
# derivative wire of each.
_LTCS = {}
_NEXTS = {}
_DERIVS = {}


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


def d(v):
    """The wire of the derivative of the variable `v`."""
    if v not in _DERIVS:
        _DERIVS[v] = Wire(T(v.dtype))
    return _DERIVS[v]


def _bool_t(v):
    """Helper: build a 2-D bool tensor."""
    return torch.tensor([[bool(v)]], dtype=torch.bool)


def test_wire_new():
    Wire(Bool([1, 1]))
    Wire(Int([1, 1]))
    Wire(Int([2, 3]))


def test_term_new():
    x = Wire(Int([2, 3]))
    y = Wire(Int([2, 3]))
    xn = Wire(Int([2, 3]))
    w4 = Wire(Int([1, 3]))
    w5 = Wire(Int([1, 3]))

    # test `function` ctor
    _ = Term.function(rr.int.Add([Int([2, 3]), Int([2, 3])]), [xn], [x, y])
    _ = Term.function(rr.int.Num(torch.tensor([[3, 4, 5]]), Int([1, 3])), [w4], [])
    _ = Term.function(rr.int.Num(torch.tensor([[3, 4, 6]]), Int([1, 3])), [w5], [])

    # comparisons are pointwise -> Bool of the operand shape
    Term(rr.int.Lt([Int([1, 3]), Int([1, 3])]), [Wire(Bool([1, 3]))], [w4, Wire(Int([1, 3]))])
    Term.constant(rr.int.Num(torch.tensor([[3, 2, 1]]), Int([1, 3])), [Wire(Int([1, 3]))])


def test_var_is_an_identity_and_a_sort():
    v = Var(Real([2, 3]))
    assert v.dtype == Real([2, 3])

    # a variable has no wires: attributes it does not define raise
    with pytest.raises(AttributeError):
        _ = v.no_such_attribute

    # equality and hashing go by identity: a variable is a dictionary key, distinct
    # from every other variable of its sort and from every wire
    u = Var(Real([2, 3]))
    assert v == v and v != u and v.id != u.id
    assert {v: "found"}[v] == "found"
    assert v != Wire(Real([2, 3]))

    # ordering among variables is by creation
    assert v < u and sorted([u, v]) == [v, u]


def test_module_sequential():
    x = Var(Bool([1, 1]))
    init = Block([], [X(x)], [Term.constant(rr.bool.Truth(_bool_t(True), Bool([1, 1])), [X(x)])])
    update = Block([ltc(x)], [X(x)], [Term(Skip(Bool([1, 1])), [X(x)], [ltc(x)])])
    _ = Module.sequential([x], [x], [], init, update)


def test_module_combinatorial():
    x = Var(Bool([1, 1]))

    assign = Block([], [X(x)], [Term.constant(rr.bool.Truth(_bool_t(False), Bool([1, 1])), [X(x)])])
    _ = Module.combinatorial([x], [], assign)


def test_module_parallel():
    x = Var(Bool([1, 1]))
    y = Var(Bool([1, 1]))
    z = Var(Bool([1, 1]))
    w = Var(Bool([1, 1]))
    v = Var(Bool([1, 1]))

    # p controls x, reading x and awaiting y
    init = Block([X(y)], [X(x)], [Term.constant(rr.bool.Truth(_bool_t(False), Bool([1, 1])), [X(x)])])
    update = Block(
        [ltc(x), X(y)], [X(x)],
        [Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [X(x)], [ltc(x), X(y)])],
    )
    p = Module.sequential([x], [x], [y], init, update)

    # q controls v and y, reading v and x, and hides v
    init = Block([], [X(v), X(y)], [
        Term.constant(rr.bool.Truth(_bool_t(False), Bool([1, 1])), [X(v)]),
        Term.constant(rr.bool.Truth(_bool_t(False), Bool([1, 1])), [X(y)]),
    ])
    update = Block([ltc(v), ltc(x)], [X(v), X(y)], [
        Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [X(v)], [ltc(v), ltc(x)]),
        Term(Skip(Bool([1, 1])), [X(y)], [ltc(x)]),
    ])
    q = Module.sequential([v, y], [v, x], [], init, update, hide=[v])

    # r controls z, awaiting y and w
    assign = Block([X(y), X(w)], [X(z)], [Term(rr.bool.Or([Bool([1, 1]), Bool([1, 1])]), [X(z)], [X(y), X(w)])])
    r = Module.combinatorial([z], [y, w], assign)

    m = Module.compose(p, q, r)

    c = m.ctrl
    print(c)

    for var in c:
        print(var)

    for atom in m.atoms:
        print(atom)

    print(m.intf)
    assert m.intf == [x, y, z]
    assert m.extl == [w]
    assert m.prvt == [v]


def test_interface():
    x = Wire(Bool([1, 1]))
    y = Wire(Bool([1, 1]))
    xn = Wire(Bool([1, 1]))
    f = Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [xn], [x, y])
    f2 = Term(rr.bool.And([Bool([1, 1]), Bool([1, 1])]), [xn], [x, y])

    w = f.write
    r = f.read
    r2 = f.read
    assert r is not r2
    assert r is not w
    assert r2 == r
    assert f2.read == r
    assert r == [x, y]
    assert [x, y] == r

    for wire in r:
        print("-->", wire)

    for i in range(len(w)):
        print("-->", w[i])


def _stateful_blocks():
    """Helper: two variables, each controlled and read, with init, update, and delay
    blocks over them."""
    zero = torch.tensor([[0.0]])
    x = Var(Real([1, 1]))
    p = Var(Real([1, 1]))
    x0, x1, p0, p1 = ltc(x), X(x), ltc(p), X(p)
    init = Block([], [x1, p1], [Term(real.Num(zero, Real([1, 1])), [x1]), Term(real.Num(zero, Real([1, 1])), [p1])])
    update = Block([x0, p0], [x1, p1], [Term(Skip(Real([1, 1])), [x1], [x0]), Term(Skip(Real([1, 1])), [p1], [p0])])
    # the zero rate of change of a real: the zero matrix, of degree 1
    rest = real.Zero(T(Real([1, 1])))
    delay = Block([x0, p0], [d(x), d(p)], [Term(rest, [d(x)]), Term(rest, [d(p)])])
    return x, p, init, update, delay


def test_module_new_dispatches_on_blocks():
    x, p, init, update, delay = _stateful_blocks()

    # each block combination selects the corresponding constructor
    sequential = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, update=update)
    differential = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, delay=delay)
    hybrid = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, update=update, delay=delay)
    jump = Module(ctrl=[x, p], read=[x, p], wait=[], update=update)
    constant = Module(ctrl=[x, p], wait=[], init=init)

    for m in (sequential, differential, hybrid, jump, constant):
        assert m.closed()
        assert m.intf == [x, p]

    # the hybrid keeps all three blocks as given, the others synthesise
    atom = hybrid.atoms[0]
    assert len(atom.init) == 2 and len(atom.update) == 2 and len(atom.delay) == 2


def test_module_new_partially_observable():
    x, p, init, update, delay = _stateful_blocks()

    for kwargs in (
            dict(read=[x, p], wait=[], init=init, update=update),
            dict(read=[x, p], wait=[], init=init, delay=delay),
            dict(read=[x, p], wait=[], init=init, update=update, delay=delay),
            dict(read=[x, p], wait=[], update=update),
            dict(read=[x, p], wait=[], update=update, delay=delay),
    ):
        m = Module(ctrl=[x, p], **kwargs, hide=[p])
        assert m.intf == [x]
        assert m.prvt == [p]


def test_module_hide_accepts_predicate_set_and_iterable():
    x, p, init, update, _delay = _stateful_blocks()

    # hide accepts a callable predicate over variables ...
    m = Module.sequential([x, p], [x, p], [], init, update, hide=lambda v: v == p)
    assert m.intf == [x]
    assert m.prvt == [p]

    m = Module.sequential([x, p], [x, p], [], init, update, hide={p})
    assert m.intf == [x]
    assert m.prvt == [p]

    S = {p}
    m = Module.sequential([x, p], [x, p], [], init, update, hide=S.__contains__)
    assert m.intf == [x]
    assert m.prvt == [p]

    m = Module.sequential([x, p], [x, p], [], init, update, hide=[p])
    assert m.intf == [x]
    assert m.prvt == [p]

    m = Module.sequential([x, p], [x, p], [], init, update, hide=iter([p]))
    assert m.intf == [x]
    assert m.prvt == [p]

    # hiding nothing yields a fully observable module
    m = Module.sequential([x, p], [x, p], [], init, update, hide=lambda v: False)
    assert m.intf == [x, p] and m.prvt == []


def test_module_hide_predicate_errors_propagate():
    x, p, init, update, _delay = _stateful_blocks()

    def broken(v):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        Module.sequential([x, p], [x, p], [], init, update, hide=broken)


def test_module_new_positional_is_parallel():
    x, p, init, update, _ = _stateful_blocks()
    y = Var(Real([1, 1]))

    p1 = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, update=update)
    p2 = Module(ctrl=[y], wait=[], init=Block([], [X(y)], [Term(real.Num(torch.tensor([[0.0]]), Real([1, 1])), [X(y)])]))

    m = Module(p1, p2)
    assert m.intf == [x, p, y]

    # positional arguments cannot be combined with keyword blocks
    with pytest.raises(TypeError, match="take atoms or modules"):
        Module(p1, ctrl=[x, p], wait=[], init=init)

    # module composition with hiding
    m1 = Module(p1, p2, hide=[p])
    assert p in m1.prvt
    assert m1.intf == [x, y]


def test_compose_hiding_coupled_variables():
    zero = torch.tensor([[0.0]])
    x = Var(Real([1, 1]))
    y = Var(Real([1, 1]))
    z = Var(Real([1, 1]))
    w = Var(Real([1, 1]))
    y0, w0 = ltc(y), ltc(w)

    # m1 controls x and y, reading the shared input w; m2 reads y and w and
    # controls z: y couples the two, w is external on both sides
    init = Block([], [X(x), X(y)], [Term(real.Num(zero, Real([1, 1])), [X(x)]), Term(real.Num(zero, Real([1, 1])), [X(y)])])
    update = Block([y0, w0], [X(x), X(y)], [Term(Skip(Real([1, 1])), [X(x)], [w0]), Term(Skip(Real([1, 1])), [X(y)], [y0])])
    m1 = Module.sequential([x, y], [y, w], [], init, update)

    init = Block([], [X(z)], [Term(real.Num(zero, Real([1, 1])), [X(z)])])
    update = Block([y0, w0], [X(z)], [Term(real.Add([Real([1, 1]), Real([1, 1])]), [X(z)], [y0, w0])])
    m2 = Module.sequential([z], [y, w], [], init, update)

    assert y in m1.intf and y in m2.extl
    assert w in m1.extl and w in m2.extl

    # hide exactly the coupling variables: interface on one side, external
    # on the other (in either direction) — not the shared external w
    def coupled(v):
        return (v in m1.intf and v in m2.extl) or (v in m1.extl and v in m2.intf)

    m = Module.compose(m1, m2, hide=coupled)

    assert m.prvt == [y]
    assert m.intf == [x, z]
    assert m.extl == [w]

    # the coupling took place regardless: hiding only restricts visibility
    assert y not in m.obs and y not in m.extl


def test_module_new_positional_atoms():
    x, p, init, update, _ = _stateful_blocks()

    # a sequence of atoms builds an observable module...
    atom = Atom.sequential([x, p], [x, p], [], init, update)
    m = Module(atom)
    assert m.closed() and m.intf == [x, p]

    # ...and hides the `prvt` variables when given
    m = Module(atom, hide=[p])
    assert m.intf == [x] and m.prvt == [p]

    # several atoms compose into one module
    y = Var(Real([1, 1]))
    zero = torch.tensor([[0.0]])
    other = Atom.constant([y], [], Block([], [X(y)], [Term(real.Num(zero, Real([1, 1])), [X(y)])]))
    m = Module(atom, other)
    assert m.intf == [x, p, y]
    assert len(m.atoms) == 2


def test_module_new_rejects_bad_declarations():
    x, p, init, update, delay = _stateful_blocks()

    # an atomic module needs its controlled variables
    with pytest.raises(TypeError, match="ctrl"):
        Module(read=[x, p], wait=[], init=init, update=update)

    # constant and hold modules can be partially observable too
    m = Module(ctrl=[x, p], wait=[], init=init, hide=[p])
    assert m.intf == [x] and m.prvt == [p]
    m = Module(ctrl=[x, p], hide=[p])
    assert m.intf == [x] and m.prvt == [p]


def test_atom_constructors():
    x, p, init, update, delay = _stateful_blocks()

    # each staticmethod builds an atom controlling both variables
    for atom in (
            Atom.sequential([x, p], [x, p], [], init, update),
            Atom.differential([x, p], [x, p], [], init, delay),
            Atom.hybrid([x, p], [x, p], [], init, update, delay),
            Atom.jump([x, p], [x, p], [], update),
            Atom.uninitialized([x, p], [x, p], [], update, delay),
            Atom.flow([x, p], [x, p], [], delay),
            Atom.constant([x, p], [], init),
            Atom.hold([x, p]),
    ):
        assert len(atom.ctrl) == 2
        assert atom.ctrl == [x, p]
        assert len(atom.wait) == 0

    # combinatorial reuses the assignments for init and update
    atom = Atom.combinatorial([x, p], [], init)
    assert atom.ctrl == [x, p]
    assert len(atom.init) == len(atom.update) == 2


def test_atom_new_dispatches_on_blocks():
    x, p, init, update, delay = _stateful_blocks()

    # the hybrid keeps the three explicit blocks, the others synthesise
    atom = Atom([x, p], read=[x, p], wait=[], init=init, update=update, delay=delay)
    assert len(atom.init) == 2 and len(atom.update) == 2 and len(atom.delay) == 2

    # a synthesised block per controlled variable where a block is implicit
    atom = Atom([x, p], read=[x, p], wait=[], init=init, update=update)  # sequential: delay is zero
    assert len(atom.delay) == 2
    atom = Atom([x, p], read=[x, p], wait=[], init=init, delay=delay)  # differential: update is skip
    assert len(atom.update) == 2
    atom = Atom([x, p], read=[x, p], wait=[], update=update)  # jump: init is havoc
    assert len(atom.init) == 2
    atom = Atom([x, p], read=[x, p], wait=[], update=update, delay=delay)  # uninitialized: init is havoc
    assert len(atom.init) == 2 and len(atom.delay) == 2
    atom = Atom([x, p], wait=[], init=init)  # constant: update skip, delay zero
    assert len(atom.update) == 2 and len(atom.delay) == 2
    atom = Atom([x, p], read=[x, p], wait=[], delay=delay)  # flow: init havoc, update skip
    assert len(atom.init) == 2 and len(atom.update) == 2
    atom = Atom([x, p])  # hold: everything synthesised
    assert len(atom.init) == 2 and len(atom.update) == 2 and len(atom.delay) == 2

    # the same block as init and as update: combinatorial
    atom = Atom([x, p], wait=[], init=init, update=init)
    assert len(atom.init) == len(atom.update) == 2

    # any other combination is rejected
    with pytest.raises(TypeError, match="No atom constructor"):
        Atom([x, p], read=[x, p], init=init)


def test_module_hold_and_flow():
    x, p, init, update, delay = _stateful_blocks()

    # hold: no blocks, every variable a symbolic constant
    m = Module(ctrl=[x, p])
    assert m.closed() and m.intf == [x, p]
    m = Module.hold([x, p])
    assert m.intf == [x, p] and len(m.prvt) == 0
    m = Module.hold([x, p], hide=[p])
    assert m.intf == [x] and m.prvt == [p]

    # flow: only the continuous dynamics, initial state havoced
    m = Module(ctrl=[x, p], read=[x, p], wait=[], delay=delay)
    assert m.closed()
    atom = m.atoms[0]
    assert len(atom.init) == 2 and len(atom.delay) == 2
    m = Module.flow([x, p], [x, p], [], delay, hide=[p])
    assert m.intf == [x] and m.prvt == [p]


def test_atom_awaits_declared_variables():
    zero = torch.tensor([[0.0]])
    x = Var(Real([1, 1]))
    t = Var(Real([1, 1]))

    # x' = X(t): the atom awaits t rather than controlling it
    init = Block([X(t)], [X(x)], [Term(real.Num(zero, Real([1, 1])), [X(x)])])
    update = Block([X(t)], [X(x)], [Term(Skip(Real([1, 1])), [X(x)], [X(t)])])
    atom = Atom([x], read=[], wait=[t], init=init, update=update)

    assert atom.ctrl == [x]
    assert atom.wait == [t]


def test_atom_rejects_ill_formed_blocks():
    zero = torch.tensor([[0.0]])
    x = Var(Real([1, 1]))
    b = Var(Bool([1, 1]))

    init = Block([], [X(x)], [Term(real.Num(zero, Real([1, 1])), [X(x)])])

    # the update reads nothing, but the atom reads x
    update = Block([], [X(x)], [Term(real.Num(zero, Real([1, 1])), [X(x)])])
    with pytest.raises(Exception):
        Atom.sequential([x], [x], [], init, update)

    # the update reads x, but where the atom reads b, of another sort
    update = Block([ltc(x)], [X(x)], [Term(Skip(Real([1, 1])), [X(x)], [ltc(x)])])
    with pytest.raises(Exception):
        Atom.sequential([x], [b], [], init, update)


def test_atoms_compose_into_modules():
    x, p, init, update, _ = _stateful_blocks()

    # an explicitly built atom yields the same module as the shorthand
    atom = Atom.sequential([x, p], [x, p], [], init, update)
    direct = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, update=update, hide=[p])

    assert len(direct.atoms) == 1
    assert direct.atoms[0].ctrl == atom.ctrl
    assert direct.atoms[0].wait == atom.wait


def test_show_named_rendering():
    x, p, init, update, delay = _stateful_blocks()
    m = Module(ctrl=[x, p], read=[x, p], wait=[], init=init, update=update)

    # named variables render by name in the interfaces; the wires of the blocks are
    # their own, of no variable, and render by number
    out = m.with_varnames({x: "x", p: "p"})
    assert "x : Real" in out and "p : Real" in out

    # unnamed variables fall back to question mark
    # this test is meant to fail when this convention changes, or errors are raised
    # if any other part of the code relies on the fallback, it is bad
    partial = m.with_varnames({x: "x"})
    assert "#" in partial

    # the atom renders with the same naming
    out = m.atoms[0].show({x: "x", p: "p"})
    assert "controls" in out and "x : Real" in out

    print(m.with_varnames({x: "x"}))


def test_heterogeneous_composition():
    x = Var(Real([1, 1]))
    y = Var(Real([1, 1]))
    z = Var(Real([1, 1]))

    zero = torch.tensor([[0.0]])
    init = Block([], [X(x)], [Term(real.Num(zero, Real([1, 1])), [X(x)])])
    update = Block([ltc(x)], [X(x)], [Term(Skip(Real([1, 1])), [X(x)], [ltc(x)])])
    P = Module.sequential([x], [x], [], init, update)

    init = Block([], [X(y)], [Term(real.Num(zero, Real([1, 1])), [X(y)])])
    flow = Block([ltc(y)], [d(y)], [Term(real.Zero(T(Real([1, 1]))), [d(y)])])
    Q = Module.differential([y], [y], [], init, flow)

    comb = Block([X(x), X(y)], [X(z)], [Term(real.Add([Real([1, 1]), Real([1, 1])]), [X(z)], [X(x), X(y)])])
    R = Module.combinatorial([z], [x, y], comb)

    S = Module.compose(P, Q, R)
    assert S.intf == [x, y, z]
    assert S.closed()
    assert len(S.atoms) == 3
