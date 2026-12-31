"""An LTL formula over a net's variables as a module: the deterministic automaton that
reads the net's state round by round.

A formula is a function of the variables it is over, written like a module's block, and
`Automaton` makes the module of it:

    from reactor.omega import Automaton, G, F, U

    def bounded(n):
        return G(~(n >= 3))

    monitor = Automaton(bounded, extl=(queue.count,))
    run = simulate(compose(net, monitor), horizon=50.0, seed=1)
    run.series(monitor.accepting[0])      # True while the queue has stayed below 3

The atoms are the Bool expressions over the variables, written as in any block (`n >= 3`,
`q == 1`, `e != 0`), over any variable but an event, which has no value to test; `G`, `F`,
`X` (the LTL next, not the sugar's), `U` and `~`, `&`, `|` combine them and whole
subformulas. The automaton reads one letter per round, the state of that round: each block
calls the formula on the variables' next values, in `init` too, so the initial state is the
first letter and the state after a round judges that round's marking. The formula is
therefore called more than once and must give the same formula each time.
Readers of the automaton's variables take them latched.

Spot, installed by the `omega` extra, translates the formula into a deterministic and
complete automaton with state-based acceptance (parity when no Büchi one exists). Its
state `q` is a value of the enumeration of the automaton's states, `q0` to `qn-1` in
Spot's numbering, and `accepting[i]` is "q is in acceptance set i"; `acceptance` spells
the condition over the sets (`Inf(0)`: set 0 visited infinitely often), which is what a solver needs for a
liveness formula, while for a safety formula `accepting[0]` is the running verdict, false
once the sink is reached.
"""

from . import bool as _bl
from .bool import Bool
from .enum import Enum
from .event import Event
from .reactor import Var
from .sugar import Module, ite
from .sugar import X as next_value
from .sugar.expr import Expr
from .sugar.expr import _expr as _constant
from .sugar.var import _expr as _variable


class LTL:
    def __and__(self, other):
        return _Bin("&", self, _ltl(other))

    def __rand__(self, other):
        return _Bin("&", _ltl(other), self)

    def __or__(self, other):
        return _Bin("|", self, _ltl(other))

    def __ror__(self, other):
        return _Bin("|", _ltl(other), self)

    def __invert__(self):
        return _Un("!", self)

    def __bool__(self):
        raise TypeError("a formula has no truth value: combine with ~ & | and G F X U")


class Atom(LTL):
    def __init__(self, e: Expr):
        self.expr = e


class _Un(LTL):
    def __init__(self, op, sub):
        self.op, self.sub = op, sub


class _Bin(LTL):
    def __init__(self, op, left, right):
        self.op, self.left, self.right = op, left, right


def _ltl(p) -> LTL:
    if isinstance(p, LTL):
        return p
    if isinstance(p, Expr):
        if p.dtype != Bool([1, 1]):
            raise TypeError(f"an atom is a Bool expression, got {p.dtype}")
        return Atom(p)
    raise TypeError(f"a formula is built from Bool expressions and formulas, got {p!r}")


def G(p):
    return _Un("G", _ltl(p))


def F(p):
    return _Un("F", _ltl(p))


def X(p):
    return _Un("X", _ltl(p))


def U(p, q):
    return _Bin("U", _ltl(p), _ltl(q))


def _spot(phi: LTL, atoms: dict) -> str:
    """The formula in Spot's syntax. `~`, `&` and `|` inside the atoms are Spot's own
    operators; what remains (the tests on the variables) are the atoms, named `p0, p1,
    ...` in order of first use, in `atoms` by name. An expression used twice is one atom."""
    match phi:
        case Atom(expr=e):
            return _boolean(e, atoms)
        case _Un(op=op, sub=sub):
            return f"{op}({_spot(sub, atoms)})"
        case _Bin(op=op, left=left, right=right):
            return f"({_spot(left, atoms)}) {op} ({_spot(right, atoms)})"
    raise TypeError(phi)


def _boolean(e: Expr, atoms: dict) -> str:
    match e._op:
        case _bl.Not():
            return f"!({_boolean(e._args[0], atoms)})"
        case _bl.And() | _bl.Or() as op:
            left, right = (_boolean(a, atoms) for a in e._args)
            return f"({left}) {'&' if isinstance(op, _bl.And) else '|'} ({right})"
    for name, atom in atoms.items():
        if atom is e:
            return name
    atoms[f"p{len(atoms)}"] = e
    return f"p{len(atoms) - 1}"


def _reading(formula, variables) -> tuple[str, dict]:
    """The formula over `variables` in Spot's syntax, and its atoms by name."""
    atoms = {}
    return _spot(_ltl(formula(*variables)), atoms), atoms


def _cond(f, label: dict) -> Expr:
    """A Spot Boolean formula over the atoms as a Bool expression."""
    import spot

    kind = f.kind()
    if kind == spot.op_ap:
        return label[f.ap_name()]
    if kind == spot.op_tt:
        return _constant(True)
    if kind == spot.op_ff:
        return _constant(False)
    if kind == spot.op_Not:
        return ~_cond(f[0], label)
    if kind in (spot.op_And, spot.op_Or):
        parts = [_cond(c, label) for c in f]
        out = parts[0]
        for p in parts[1:]:
            out = out & p if kind == spot.op_And else out | p
        return out
    raise ValueError(f"unexpected operator in an edge label: {f}")


class Automaton(Module):
    """The automaton of the formula `formula(*variables)` returns, over the variables in
    `extl`: `q` its state, `accepting[i]` whether `q` is in acceptance set i,
    `acceptance` the condition over the sets, `text` the formula as Spot reads it."""

    def __new__(cls, formula, *, extl=(), name=None):
        try:
            import spot
        except ImportError as e:
            raise ImportError("reactor.omega needs Spot: install the `omega` extra (`just py-sync` builds it)") from e

        if not callable(formula):
            raise TypeError(f"a formula is a function of its variables, got {formula!r}")
        extl = tuple(extl)
        for v in extl:
            if not isinstance(v, Var):
                raise TypeError(f"a formula is over variables, got {v!r}")
            if isinstance(v.dtype, Event):
                raise TypeError(
                    f"a formula cannot read the event {v}: give it a Bool that a module sets when the event happens"
                )
        if len(set(extl)) != len(extl):
            raise ValueError("a variable appears twice in extl")

        text, _ = _reading(formula, [_variable(v) for v in extl])

        aut = spot.translate(spot.formula(text), "det", "generic", "complete", "sbacc")
        if not aut.is_deterministic() or not spot.is_complete(aut):
            raise RuntimeError(f"Spot gave no deterministic complete automaton for {text}")
        n = aut.num_states()
        sets = aut.acc().num_sets()
        edges = {
            s: [(spot.bdd_to_formula(e.cond, aut.get_dict()), e.dst) for e in aut.out(s)]
            for s in range(n)
        }
        members = [
            frozenset(s for s in range(n) if i in aut.state_acc_sets(s).sets())
            for i in range(sets)
        ]
        states = Enum(*(f"q{s}" for s in range(n)))
        q = Var(states)
        accepting = tuple(Var(Bool([1, 1])) for _ in range(sets))

        def literal(s):
            return _constant(states[f"q{s}"])

        def step(s, label):
            out = edges[s]
            r = literal(out[-1][1])
            for f, dst in reversed(out[:-1]):
                r = ite(_cond(f, label), literal(dst), r)
            return r

        def within(new_q, members):
            if len(members) == n:
                return _constant(True)
            r = _constant(False)
            for s in sorted(members):
                r = r | (new_q == literal(s))
            return r

        def read(variables):
            again, atoms = _reading(formula, [next_value(v) for v in variables])
            if again != text:
                raise ValueError(
                    f"the formula is not a function of its variables alone: it read {text}, then {again}"
                )
            return atoms

        def init(self, *variables):
            new_q = step(aut.get_init_state_number(), read(variables))
            return new_q, *[within(new_q, m) for m in members]

        def next(self, q, *rest):
            label = read(rest[sets:])
            new_q = step(n - 1, label)
            for s in reversed(range(n - 1)):
                new_q = ite(q == literal(s), step(s, label), new_q)
            return new_q, *[within(new_q, m) for m in members]

        self = cls.from_methods({"init": init, "next": next}, ctrl=(q, *accepting), extl=extl)
        self.name, self.text, self.q, self.accepting = name, text, q, accepting
        self.acceptance, self.spot = str(aut.get_acceptance()), aut
        return self

    def __repr__(self):
        return f"Automaton({self.name or self.text}, acceptance={self.acceptance})"
