"""Tests for `sugar.Module` — the subclass-a-Module DSL front-end.

A `sugar.Module` subclass *is* a base Module: pass the `ctrl`(/`extl`) variables and
override `init`/`next`, and the sequential module is built in the constructor.
These tests build small modules and step them through `reactor.eval` (mirroring test_eval),
plus check the ctrl/extl partition and the config surface.
"""

from itertools import product

import pytest
import torch

from reactor import Module, Var, sugar, T
from reactor import real as _rl, int as _in, word as _wd
from reactor.sugar import ite, num, d, X, Int, Real, Bool, Variant, Event, Enum, Even
from reactor.zero import Zero
from reactor.eval import eval_itype
from reactor.sugar.var import _expr


def _pair():
    """A fresh integer variable (test helper)."""
    return Int()


# --- stepping helpers (same shape as test_eval) -----------------------------
#
# A state maps the id of each variable to its value. A block is evaluated by its ports,
# not by its wires, which the atom constructors mint for the blocks they synthesise: `init`
# reads the next values of the awaited variables, `next` the latched values of the read
# ones and then the next values of the awaited ones, and both write the next values of the
# controlled variables, in order.


def _eval_block(block, inputs):
    """The values of the outputs of `block`, in order, from those of its inputs."""
    env = {w.id: v for w, v in zip(block.read, inputs)}
    for t in block:
        read = [env[w.id] for w in t.read]
        env.update(zip([w.id for w in t.write], eval_itype(t.itype, read)))
    return [env[w.id] for w in block.write]


def _init(m, ext=None):
    """The initial values of the controlled variables of `m`, from those of `ext`, the
    external variables it awaits."""
    nxt = dict(ext or {})
    for a in m.atoms:
        outs = _eval_block(a.init, [nxt[v.id] for v in a.wait])
        nxt.update(zip([v.id for v in a.ctrl], outs))
    return nxt


def _update(m, lat, ext=None):
    """The next values of the controlled variables of `m`, from the latched values `lat`
    and the next values `ext` of the external variables it awaits."""
    nxt = dict(ext or {})
    for a in m.atoms:
        outs = _eval_block(a.next, [lat[v.id] for v in a.read] + [nxt[v.id] for v in a.wait])
        nxt.update(zip([v.id for v in a.ctrl], outs))
    return nxt


def _trace(m, steps, var):
    """The value of `var` after init and after each of `steps` updates."""
    state = _init(m)
    out = [state[var.id].item()]
    for _ in range(steps):
        state = _update(m, state)
        out.append(state[var.id].item())
    return out


# --- counter (closed, single var, no extl) ----------------------------------


class Counter(sugar.Module):
    def init(self):
        return 0

    def next(self, cnt):
        return cnt + 1


def test_counter_is_a_closed_base_module():
    m = Counter(ctrl=(_pair(),))
    assert isinstance(m, Module)
    assert m.closed()


def test_counter_counts():
    x = _pair()
    m = Counter(ctrl=(x,))
    print(m)
    # (_x_lat, x_nxt) = x
    assert _trace(m, 5, x) == [0, 1, 2, 3, 4, 5]


def test_counter_counts_a_variable_made_without_sugar():
    # a sugar Module reads a variable by its sort, so that variables, the means by which
    # modules share information, need not be made by sugar
    x = Var(_in.Int([1, 1]))
    assert _trace(Counter(ctrl=(x,)), 3, x) == [0, 1, 2, 3]


def test_a_word_variable_made_without_sugar_has_no_signedness():
    with pytest.raises(TypeError, match="no signedness"):
        Counter(ctrl=(Var(_wd.Word(8, [1, 1])),))


# --- multi-var with ite and an unchanged var --------------------------------


class Bounded(sugar.Module):
    def init(self):
        return 0, 3

    def next(self, x, cap):
        return ite(x < cap, x + 1, x), cap  # x climbs to cap, cap unchanged


def test_multivar_ite_and_hold():
    cap, x = _pair(), _pair()
    m = Bounded(ctrl=(x, cap))
    assert m.closed()
    assert _trace(m, 5, x) == [0, 1, 2, 3, 3, 3]
    assert _trace(m, 5, cap) == [3, 3, 3, 3, 3, 3]


# --- extl variables become external inputs (open module) --------------------


class Gate(sugar.Module):
    def init(self, _y):
        return 0

    def next(self, x, y):
        return ite(x < y, x + 1, y)


def test_extl_is_external_and_module_is_open():
    x, y = _pair(), _pair()  # x controlled, y external
    m = Gate(ctrl=(x,), extl=(y,))
    assert m.open()
    assert len(list(m.ctrl)) == 1
    assert len(list(m.extl)) == 1


class All(sugar.Module):
    """Holds when every one of its inputs holds, for any number of inputs."""

    def init(self, *inputs):
        return False

    def next(self, held, *inputs):
        out = inputs[0]
        for i in inputs[1:]:
            out = out & i
        return out


def test_methods_take_the_external_variables_as_varargs():
    y, a, b, c = Bool(), Bool(), Bool(), Bool()
    m = All(ctrl=(y,), extl=(a, b, c))
    t, f = torch.tensor([[True]]), torch.tensor([[False]])
    assert _init(m)[y.id].item() is False
    # update reads the latched values of the inputs
    assert _update(m, {y.id: f, a.id: t, b.id: t, c.id: t})[y.id].item() is True
    assert _update(m, {y.id: f, a.id: t, b.id: f, c.id: t})[y.id].item() is False


def test_a_module_is_built_from_methods_made_at_run_time():
    # a sum of however many inputs there are, its methods closed over the count
    def summing(n):
        def init(self, *xs):
            return 0

        def next(self, acc, *xs):
            assert len(xs) == n
            for x in xs:
                acc = acc + x
            return acc

        return {"init": init, "next": next}

    class Sum(sugar.Module):
        pass

    acc, xs = Int(), [Int() for _ in range(3)]
    m = Sum.from_methods(summing(3), ctrl=(acc,), extl=tuple(xs))
    assert isinstance(m, Sum) and type(m).__name__ == "Sum" and set(m.extl) == set(xs)
    one = torch.tensor([[1]])
    assert _update(m, {acc.id: one, **{x.id: one for x in xs}})[acc.id].item() == 4


def test_a_connective_defers_to_an_operand_that_is_no_boolean_value():
    # a formula over booleans, as `reactor.omega` builds them, combines with one on its left
    class Formula:
        def __rand__(self, left):
            return ("and", left)

        def __ror__(self, left):
            return ("or", left)

    seen = {}

    class Reads(sugar.Module):
        def init(self, x):
            return False

        def next(self, y, x):
            seen["and"], seen["or"] = (x >= 3) & Formula(), (x >= 3) | Formula()
            return (x >= 3) & True

    Reads(ctrl=(Bool(),), extl=(Int(),))
    assert seen["and"][0] == "and" and seen["or"][0] == "or"
    assert all(isinstance(v[1], sugar.expr.BExpr) for v in seen.values())


# --- a scalar condition chooses between matrices ----------------------------


A4 = torch.arange(16.0).reshape(4, 4)
B4 = -A4 - 1


class Choose(sugar.Module):
    def init(self, x, y):
        return B4

    def next(self, m, x, y):
        return ite(x < y, num(A4, over="R"), B4)


def test_ite_by_a_scalar_condition_chooses_between_matrices():
    # x and y are scalars, [1, 1], and the branches [4, 4] matrices: the condition
    # chooses the whole matrix
    m, x, y = Real([4, 4]), Real(), Real()
    module = Choose(ctrl=(m,), extl=(x, y))
    for xv, yv, expected in [(1.0, 2.0, A4), (2.0, 1.0, B4)]:
        state = {m.id: torch.zeros(4, 4), x.id: torch.tensor([[xv]]), y.id: torch.tensor([[yv]])}
        assert torch.equal(_update(module, state)[m.id], expected)


P4 = torch.eye(4, dtype=torch.bool)
Q4 = ~P4


class ChooseBool(sugar.Module):
    def init(self, c):
        return Q4

    def next(self, m, c):
        return ite(c.any(), P4, Q4)


def test_ite_by_a_reduced_condition_chooses_between_boolean_matrices():
    # the same choice of whole matrices, between boolean ones: the [1, 1] condition is
    # whether any entry of the boolean matrix c holds, reduced along both axes
    m, c = Bool([4, 4]), Bool([2, 3])
    module = ChooseBool(ctrl=(m,), extl=(c,))
    some = torch.tensor([[False, False, False], [False, True, False]])
    none = torch.zeros(2, 3, dtype=torch.bool)
    for cv, expected in [(some, P4), (none, Q4)]:
        state = {m.id: torch.zeros(4, 4, dtype=torch.bool), c.id: cv}
        assert torch.equal(_update(module, state)[m.id], expected)


# --- config surface ---------------------------------------------------------


def test_builds_from_wire_pairs_passed_directly():
    class C(sugar.Module):
        def init(self):
            return 0

        def next(self, ctrl):
            return ctrl + 1

    m = C(ctrl=(_pair(),))
    assert m.closed()


def test_missing_config_raises():
    class Bad(sugar.Module):
        def init(self):
            return 0

        def next(self, ctrl):
            return ctrl

    with pytest.raises(ValueError, match="init expects"):
        Bad()  # no ctrl


def test_missing_init_raises():
    class NoInit(sugar.Module):
        def next(self, ctrl):
            return ctrl + 1

    # without init, the init is the default: the initial value of each ctrl variable, which
    # an integer does not have
    with pytest.raises(Exception, match="has no initial value"):
        NoInit(ctrl=(_pair(),))


def test_an_event_needs_no_init():
    # an event has an initial value: the default init gives it, as `Even` would
    class Held(sugar.Module):
        def next(self, e):
            return e

    class Idle(sugar.Module):
        pass

    for cls in (Held, Idle):
        m = cls(ctrl=(Event(),))
        assert m.closed()
        assert len(m.atoms[0].init) == 1


def test_subexpression_shared_across_returns():
    # a guard reused in several returned values must be emitted once, not once per
    # value (else its wire is "written more than once")
    class Shared(sugar.Module):
        def init(self):
            return 0, 0

        def next(self, x, y):
            loop = x < y
            return ite(loop, x + 1, x), ite(loop, y, y - 1)

    m = Shared(ctrl=(_pair(), _pair()))
    assert m.closed()


def test_simple_clock():
    class Simple(sugar.Module):
        def init(self, t):
            return 0.0

        def next(self, x, t):
            return ite(X(t) == 1.0, 0.0, x)

        def flow(self, x, t):
            return 1.0 * d(t)

    x = Real()
    t = Real()
    Simple(ctrl=(x,), extl=(t,))


def test_differential_sugar_module():
    """init + flow (no update) builds a differential module: the update is
    the synthesised skip, and the flow drives the derivative wires."""

    class Drift(sugar.Module):
        def init(self, t):
            return 0.0

        def flow(self, x, t):
            return d(t) + d(t)  # dx = 2 dt: a drifting clock

    x = Real()
    t = Real()
    m = Drift(ctrl=(x,), extl=(t,))

    assert isinstance(m, Module)
    assert m.open()  # t is inferred external
    assert m.intf == [x]
    assert m.extl == [t]

    a = m.atoms[0]
    # the flow drives d(x); the synthesised skip update drives the next value of x, on a
    # wire of its own
    assert [w.dtype for w in a.flow.write] == [T(x.dtype)]
    assert [w.dtype for w in a.next.write] == [x.dtype]
    assert len(a.next) == 2  # x kept, t dropped


def test_hybrid_sugar_module():
    """init + update + flow builds a hybrid module: all three blocks are
    explicit, mixing a discrete reset with continuous drift."""

    class Clock(sugar.Module):
        def init(self, t):
            return 0.0

        def next(self, x, t):
            return ite(X(t) == 1.0, 0.0, x)  # discrete reset when t' hits 1

        def flow(self, x, t):
            return 1.0 * d(t)  # continuous drift with t

    x = Real()
    t = Real()
    m = Clock(ctrl=(x,), extl=(t,))

    assert isinstance(m, Module)
    assert m.open()
    assert m.intf == [x]
    assert m.extl == [t]

    a = m.atoms[0]
    # every block is explicit and drives its wire of x: init and next the same, its
    # next value, and flow its derivative
    assert [w.id for w in a.init.write] == [w.id for w in a.next.write]
    assert [w.dtype for w in a.next.write] == [x.dtype]
    assert [w.dtype for w in a.flow.write] == [T(x.dtype)]
    # the update reads the reset guard from the input's next value, which it awaits: its
    # port follows those of the latched values
    assert a.wait == [t]
    assert a.next.read[-1].id == a.init.read[0].id


class _Mixed(sugar.Module):
    """A real variable drifting with a real input, and a discrete counter."""

    def init(self, t):
        return 0.0, 0

    def next(self, x, n, t):
        return x, n + 1

    def flow(self, x, n, t):
        return 1.0 * d(t), 0  # the counter does not change in time: its rate is zero, of Real0


def test_flow_of_mixed_real_and_discrete_variables():
    x, n, t = Real(), Int(), Real()
    a = _Mixed(ctrl=(x, n), extl=(t,)).atoms[0]
    writer = {w.id: term for term in a.flow for w in term.write}
    dx, dn = a.flow.write
    # the counter's rate of change is the singleton: `Zero`, reading nothing, writing d(n)
    # itself, with no copy
    zero = writer[dn.id]
    assert zero.itype == Zero() and len(zero.read) == 0
    # the real's rate of change is a real of degree 1, the scale of d(t), the awaited port,
    # writing d(x)
    scale = writer[dx.id]
    assert [w.id for w in scale.read] == [a.flow.read[-1].id]
    assert dx.dtype == T(_rl.Real([1, 1]))


@pytest.mark.parametrize("rate", [1, -1, 0.5, True])
def test_flow_of_a_discrete_variable_is_zero_only(rate):
    class Bad(_Mixed):
        def flow(self, x, n, t):
            return 1.0 * d(t), rate

    x, n, t = Real(), Int(), Real()
    with pytest.raises(ValueError, match="only value of Real0 is 0"):
        Bad(ctrl=(x, n), extl=(t,))


def test_a_real_is_not_written_by_an_integer():
    # a real literal is written as one, 1.0: an integer is rejected, returned or scaling
    class Init(sugar.Module):
        def init(self):
            return 0

    class Rate(sugar.Module):
        def init(self, t):
            return 0.0

        def flow(self, x, t):
            return 1 * d(t)

    with pytest.raises(ValueError, match="floating-point"):
        Init(ctrl=(Real(),))
    with pytest.raises(ValueError, match="floating-point"):
        Rate(ctrl=(Real(),), extl=(Real(),))


def test_flow_literal_takes_the_degree_of_the_rate():
    class Steady(sugar.Module):
        def init(self):
            return 0.0

        def flow(self, x):
            return 1.0  # x' = 1.0: a constant rate of change, of degree 1

    x = Real()
    a = Steady(ctrl=(x,)).atoms[0]
    sorts = [w.dtype for term in a.flow for w in term.write]
    assert sorts and all(s == T(_rl.Real([1, 1])) for s in sorts)


def test_useless_module():
    class Useless(sugar.Module):
        def init(self, i):
            return ()

        def next(self, i):
            return ()

    i = Real()
    m = Useless(ctrl=(), extl=(i,))
    assert m.closed()  # unused externals and no control -> closed module
    assert len(m.extl) + len(m.intf) + len(m.prvt) == 0


def test_private():
    class DigitalDelay(sugar.Module):
        def init(self, i):
            return 0.0, 0.0

        def next(self, x, _o, i):
            return (i, x)

    i = Real()
    o = Real()
    x = Real()
    m = DigitalDelay(ctrl=(x, o), extl=(i,), hide=frozenset([x]))

    assert i in m.extl
    assert o in m.intf
    assert x in m.prvt


def test_compose_hiding_coupled_variables():
    class Producer(sugar.Module):
        def init(self, _w):
            return (0, 0)

        def next(self, x, y, w):
            return (w, y + 1)

    class Consumer(sugar.Module):
        def init(self, _y, _w):
            return 0

        def next(self, _z, y, w):
            return y + w

    x, y, z, w = (Int() for _ in range(4))

    # m1 controls x and y, reading the shared input w; m2 reads y and w
    # and controls z: y couples the two, w is external on both sides
    m1 = Producer(ctrl=(x, y), extl=(w,))
    m2 = Consumer(ctrl=(z,), extl=(y, w))

    assert y in m1.intf and y in m2.extl
    assert w in m1.extl and w in m2.extl

    # hide exactly the coupling variables: interface on one side, external
    # on the other (in either direction) — not the shared external w
    def coupled(v):
        return (v in m1.intf and v in m2.extl) or (v in m1.extl and v in m2.intf)

    m = Module.compose(m1, m2).hide(coupled)

    assert m.prvt == [y]
    assert m.intf == [x, z]
    assert m.extl == [w]

    # the coupling took place regardless: hiding only restricts visibility
    assert y not in m.obs and y not in m.extl


# --- events ------------------------------------------------------------------



def _light(state, s):
    """Whether the light `s` is on in `state`, by name."""
    return "on" if state[s.id].item() else "off"


def _happens(m, steps, e):
    """Whether the event `e` happens in each of `steps` updates of `m`: whether its next
    value differs from its latched one."""
    state, out = _init(m), []
    for _ in range(steps):
        nxt = _update(m, state)
        out.append(bool(nxt[e.id] != state[e.id]))
        state = nxt
    return out


class Switch(sugar.Module):
    """A light, switched over whenever the button is pressed."""

    def init(self, _press):
        return False

    def next(self, s, press):
        return ite(press.rx, ~s, s)


class Button(sugar.Module):
    """A button pressed in every other step: whenever its phase is up."""

    def init(self):
        return Even, False

    def next(self, press, up):
        # shifted by its phase, the event is sent whenever the phase is up
        return press.tx(up), ~up


def test_a_light_switches_when_its_button_is_pressed():
    s, press = Bool(), Event()
    m = Switch(ctrl=(s,), extl=(press,))
    value = torch.tensor([[False]])
    state = _init(m, {press.id: value})
    trace = [_light(state, s)]
    # the environment presses the button by flipping its event
    for pressed in [False, True, True, False, True]:
        state[press.id] = value
        value = ~value if pressed else value
        state = _update(m, state, {press.id: value})
        trace.append(_light(state, s))
    assert trace == ["off", "off", "on", "off", "off", "on"]


def test_a_button_sends_its_event_by_true_and_not_by_false():
    press, up = Event(), Bool()
    m = Button(ctrl=(press, up))
    assert _happens(m, 5, press) == [False, True, False, True, False]


def test_a_light_follows_the_button_it_is_composed_with():
    s, press, up = Bool(), Event(), Bool()
    m = Module.compose(Button(ctrl=(press, up)), Switch(ctrl=(s,), extl=(press,)))
    assert m.closed()
    state = _init(m)
    trace = [_light(state, s)]
    for _ in range(6):
        state = _update(m, state)
        trace.append(_light(state, s))
    # pressed in every other step, so on, then off, every two steps
    assert trace == ["off", "off", "on", "on", "off", "off", "on"]


class Pressed(sugar.Module):
    """Whether the button is pressed in a step: whether its event changes, its next value
    compared with its latched one."""

    def init(self, press):
        return False

    def next(self, pressed, press):
        return X(press) != press


def test_an_event_happens_when_its_next_value_differs_from_its_latched_one():
    # `X(press) != press` is the difference of the event's next and latched values: not
    # Python's own comparison, by identity, the constant `True`
    pressed, press, up = Bool(), Event(), Bool()
    m = Module.compose(Button(ctrl=(press, up)), Pressed(ctrl=(pressed,), extl=(press,)))
    state, trace = _init(m), []
    for _ in range(5):
        state = _update(m, state)
        trace.append(bool(state[pressed.id]))
    assert trace == [False, True, False, True, False]


class Received(sugar.Module):
    def init(self, press):
        return False

    def next(self, pressed, press):
        return press.rx


def test_rx_is_whether_an_event_happens():
    pressed, press, up = Bool(), Event(), Bool()
    m = Module.compose(Button(ctrl=(press, up)), Received(ctrl=(pressed,), extl=(press,)))
    state, trace = _init(m), []
    for _ in range(5):
        state = _update(m, state)
        trace.append(bool(state[pressed.id]))
    assert trace == [False, True, False, True, False]


def test_rx_is_only_of_an_event():
    # of the expression of a variable, which a method takes
    assert not hasattr(_expr(Bool()), "rx")


def test_tx_sends_an_event():
    class Always(sugar.Module):
        def init(self):
            return Even

        def next(self, e):
            return e.tx()

    e = Event()
    assert _happens(Always(ctrl=(e,)), 3, e) == [True, True, True]


def test_tx_of_a_condition_sends_an_event_when_it_holds():
    class Every(sugar.Module):
        def init(self):
            return Even, False

        def next(self, e, up):
            return e.tx(up), ~up

    e, up = Event(), Bool()
    assert _happens(Every(ctrl=(e, up)), 4, e) == [False, True, False, True]


def test_tx_of_an_event_is_rejected():
    e, f = _expr(Event()), _expr(Event())
    with pytest.raises(TypeError, match="boolean"):
        e.tx(f)


def test_an_event_is_never_sent_by_a_module_with_no_update():
    class Never(sugar.Module):
        def init(self):
            return Even

    e = Event()
    # the update of a module with none keeps it, so that it never flips
    assert _happens(Never(ctrl=(e,)), 3, e) == [False, False, False]



def test_an_event_is_initialised_by_even_not_by_a_constant():
    class Start(sugar.Module):
        def init(self):
            return True

    with pytest.raises(TypeError):
        Start(ctrl=(Event(),))


def test_even_initialises_only_an_event():
    class Start(sugar.Module):
        def init(self):
            return Even

    # the literal of another sort rejects it
    with pytest.raises(RuntimeError):
        Start(ctrl=(Bool(),))


def test_even_is_not_an_update():
    class Restart(sugar.Module):
        def init(self):
            return Even

        def next(self, e):
            return Even

    with pytest.raises(TypeError, match="only init writes"):
        Restart(ctrl=(Event(),))


# --- enumerations and events: a railroad crossing ----------------------------
#
# The train-gate-controller of model checking: a train approaches, crosses and leaves,
# whenever its environment sends it `go`; a controller turns its approach into lowering the
# gate and its leaving into lifting it; and the gate is down whenever the train crosses.

TRAIN = Enum("far", "near", "crossing")
GATE = Enum("up", "down")


class Train(sugar.Module):
    """A train that moves on whenever it receives `go`: far, then near, sending
    `approach`, then crossing, then far again, sending `leave`."""

    def init(self, go):
        return TRAIN.far, Even, Even

    def next(self, train, approach, leave, go):
        arrives = (train == TRAIN.far) & go.rx
        enters = (train == TRAIN.near) & go.rx
        exits = (train == TRAIN.crossing) & go.rx
        moved = ite(arrives, TRAIN.near, ite(enters, TRAIN.crossing, ite(exits, TRAIN.far, train)))
        return moved, approach.tx(arrives), leave.tx(exits)


class Controller(sugar.Module):
    """Lowers the gate when the train approaches, and lifts it when the train leaves."""

    def init(self, approach, leave):
        return Even, Even

    def next(self, lower, lift, approach, leave):
        return lower.tx(approach.rx), lift.tx(leave.rx)


class FaultyController(sugar.Module):
    """A controller that forgets to lower the gate."""

    def init(self, approach, leave):
        return Even, Even

    def next(self, lower, lift, approach, leave):
        return lower, lift.tx(leave.rx)


class CrossingGate(sugar.Module):
    """A gate, up until lowered, and down until lifted."""

    def init(self, lower, lift):
        return GATE.up

    def next(self, gate, lower, lift):
        return ite(lower.rx, GATE.down, ite(lift.rx, GATE.up, gate))


def _railroad(controller):
    """The train, the controller `controller` and the gate, composed: open in `go` only,
    which its environment sends."""
    train, gate = Variant(TRAIN), Variant(GATE)
    go, approach, leave, lower, lift = (Event() for _ in range(5))
    m = Module.compose(
        Train(ctrl=(train, approach, leave), extl=(go,)),
        controller(ctrl=(lower, lift), extl=(approach, leave)),
        CrossingGate(ctrl=(gate,), extl=(lower, lift)),
    )
    assert m.extl == [go]
    return m, train, gate, go


def _member(enum, state, v):
    """The member of `enum` that `v` takes next in `state`, decoded from the evaluator's
    encoding of it, its position."""
    return list(enum)[state[v.id].item()].name


def _run(m, train, gate, go, moves):
    """The positions of the train and the gate, after init and after each update, the
    environment sending `go` in the steps of `moves` that are true, by flipping it."""
    value = torch.tensor([[False]])
    state = _init(m, {go.id: value})
    trace = [(_member(TRAIN, state, train), _member(GATE, state, gate))]
    for moving in moves:
        state[go.id] = value
        value = ~value if moving else value
        state = _update(m, state, {go.id: value})
        trace.append((_member(TRAIN, state, train), _member(GATE, state, gate)))
    return trace


def test_the_gate_is_lowered_when_a_train_approaches_and_lifted_when_it_leaves():
    m, train, gate, go = _railroad(Controller)
    assert _run(m, train, gate, go, [True, False, True, True, True]) == [
        ("far", "up"),
        ("near", "down"),
        ("near", "down"),
        ("crossing", "down"),
        ("far", "up"),
        ("near", "down"),
    ]


def test_the_gate_is_down_whenever_a_train_crosses():
    # in every run of 6 steps, whenever the environment sends the train `go`
    m, train, gate, go = _railroad(Controller)
    for moves in product([False, True], repeat=6):
        for t, g in _run(m, train, gate, go, moves):
            assert t != "crossing" or g == "down", moves


def test_a_controller_that_forgets_the_gate_lets_a_train_cross_it_up():
    m, train, gate, go = _railroad(FaultyController)
    assert ("crossing", "up") in _run(m, train, gate, go, [True, True])
