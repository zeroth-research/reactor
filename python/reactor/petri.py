"""Stochastic Petri nets as reactive modules, without writing the blocks.

A transition and a place are modules; you compose them like any other modules. An arc is
the variables between a transition and a place: the event the transition toggles when it
fires, and for an arc from a place to a transition the Bool the place keeps equal to "this
arc lets it fire". A production arc goes from a transition into a place (the place's input,
the transition's output) and adds `multiplicity` tokens per firing. The other kinds go from
a place to a transition (the place's output, the transition's input): a consumption arc
needs `multiplicity` tokens and takes them, an enabling arc needs them and leaves them, an
inhibitor arc needs fewer than `multiplicity` and leaves them.

    from reactor import Module as compose
    from reactor.petri import Arc, Place, Transition
    from reactor.simulate import simulate

    bth, dth = Arc("production"), Arc("consumption")
    birth, death = Transition(rate=2.0, outputs=[bth]), Transition(rate=1.0, inputs=[dth])
    queue = Place(initial=0, inputs=[bth], outputs=[dth])
    net = compose(birth, death, queue)

    trace = simulate(net, horizon=100.0, seed=1)
    trace.series(queue.count)

A transition owns a clock, armed with an exponential delay at its rate and run down against
the time reference `TIME` (`t=` for another); when it reaches zero the transition fires if
every input arc is enabled (an expiry otherwise is a lost attempt; for exponential rates
this is the same process as a clock that waits) and the clock is re-armed with a sample of
`exponential(rate)`, which the simulator draws from its generator. The clock is private,
reachable as `transition.clock` to plot a trace. `scale=` lists the factors of the rate: a
place stands for its token count, the law of mass action (`scale=[s, i]` for an infection at
`rate * s * i`), and a `Var(Real([1, 1]))` for a control input scaling the rate. A place in
`scale` keeps a real count (`count=Var(Real([1, 1]))`) until an integer count converts to a
real. A place owns its token count: the tokens of each firing input come in, those of each
firing consumption go out while there are enough, and it keeps each output arc's `enabled`
current in the same round the count changes. Two transitions firing in one round and
competing for the tokens are served in the order of `outputs`, a firing the count cannot
serve dropped there.

A transition reads `enabled` on its input arcs without caring who writes it, so an enabling
arc with no place behind it is a control: whatever drives its `enabled`, a composed
controller module or the inputs of a `Simulation` step, decides whether the transition may
fire. That is how a controllable transition is written; one without such an arc fires
whenever it can.

Two nets compose through an arc: one gives a place an output arc with no transition behind
it, the other gives that same arc to a transition, and composition fills it. Two nets that
each hold the shared place in full, one as its output place (tokens come in, none leave)
and the other as its input place (tokens leave, none come in), fuse by `place_fusion`
instead: the two places become one, with the arcs of both. `fused` is that one place on
its own, of any places standing for the same one, for a net that is composed by hand.
"""

from .reactor import Var
from .reactor import Module as _compose
from .bool import Bool
from .event import Event
from .int import Int
from .real import Real
from .sugar import Even, Module, d, exponential, ite

TIME = Var(Real([1, 1]))
"""The time reference every clock runs against unless told otherwise: a net's one external."""

KINDS = ("production", "consumption", "enabling", "inhibitor")


class Arc:
    """An arc of the net. `fired` is the event its transition toggles when it fires; on an
    arc from a place to a transition `enabled` is the Bool the place writes."""

    def __init__(self, kind, multiplicity=1):
        if kind not in KINDS:
            raise TypeError(f"an arc's kind is one of {KINDS}, got {kind!r}")
        if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 1:
            raise TypeError(f"an arc's multiplicity is a positive integer, got {multiplicity!r}")
        self.kind, self.multiplicity = kind, multiplicity
        self.fired = Var(Event())
        self.enabled = None if kind == "production" else Var(Bool([1, 1]))

    @property
    def to_place(self) -> bool:
        return self.kind == "production"

    @property
    def consumes(self) -> bool:
        return self.kind == "consumption"

    def __repr__(self):
        return f"Arc({self.kind!r}, {self.multiplicity}, #{self.fired.id})"


def _arcs(arcs, to_place, what):
    arcs = tuple(arcs)
    for a in arcs:
        if not isinstance(a, Arc):
            raise TypeError(f"{what} are arcs, got {a!r}")
        if a.to_place != to_place:
            raise TypeError(f"{what} cannot be a {a.kind} arc")
    if len(set(arcs)) != len(arcs):
        raise ValueError(f"an arc appears twice among the {what}")
    return arcs


class Transition(Module):
    """A stochastic transition: `inputs` are the arcs it takes tokens through, `outputs` the
    arcs it produces through; it fires `arc.fired` on every one of them. `rate` is the
    rate of its exponential delay, `scale` the factors of the rate: places with a real
    count, standing for it, and `Var(Real([1, 1]))`s."""

    def __new__(cls, rate, *, t=TIME, inputs=(), outputs=(), scale=(), name=None):
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
            raise TypeError(f"a transition's rate is a positive number, got {rate!r}")
        if not isinstance(t, Var) or t.dtype != Real([1, 1]):
            raise TypeError(f"the time reference is a Var(Real([1, 1])), got {t!r}")
        inputs = _arcs(inputs, False, "a transition's inputs")
        outputs = _arcs(outputs, True, "a transition's outputs")
        if not inputs and not outputs:
            raise TypeError("a transition needs at least one arc")
        scale = tuple(scale)
        factors = tuple(dict.fromkeys(f.count if isinstance(f, Place) else f for f in scale))
        for f in factors:
            if not isinstance(f, Var) or f.dtype != Real([1, 1]):
                raise TypeError(f"a transition's scale lists places with a real count and Var(Real([1, 1])), got {f!r}")
        rate = float(rate)
        clock = Var(Real([1, 1]))
        events = [a.fired for a in inputs + outputs]
        k, n = len(events), len(inputs)

        def parts(rest):
            """What a method receives after the clock: the events, the time, the enabled
            arcs, the factors."""
            return rest[:k], rest[k], rest[k + 1 : k + 1 + n], rest[k + 1 + n :]

        def init(self, t, *enabled):
            return exponential(rate), *[Even] * k

        def next(self, clk, *rest):
            events, _, enabled, _ = parts(rest)
            expired = clk <= 0.0
            fires = expired
            for e in enabled:
                fires = fires & e
            return ite(expired, exponential(rate), clk), *[ev.tx(fires) for ev in events]

        def flow(self, clk, *rest):
            _, t, _, factors = parts(rest)
            speed = -1.0 * d(t)
            for f in factors:
                speed = f * speed
            return speed, *[0] * k

        self = cls.from_methods(
            {"init": init, "next": next, "flow": flow},
            ctrl=(clock, *events),
            extl=(t, *[a.enabled for a in inputs], *factors),
            hide={clock},
        )
        self.rate, self.t, self.name = rate, t, name
        self.inputs, self.outputs, self.scale, self.clock = inputs, outputs, scale, clock
        return self

    def __repr__(self):
        return f"Transition({self.name or self.clock.id}, rate={self.rate})"


class Place(Module):
    """A place: `count` is its token count, `inputs` the arcs tokens come in through,
    `outputs` the arcs they leave through, whose `enabled` it writes. `count=` makes it
    control an existing variable instead of a new `Var(Int([1, 1]))`: an integer one, or
    a `Var(Real([1, 1]))` for a count that a transition's `scale` reads."""

    def __new__(cls, initial=0, *, inputs=(), outputs=(), count=None, name=None):
        if isinstance(initial, bool) or not isinstance(initial, int) or initial < 0:
            raise TypeError(f"a place holds a non-negative number of tokens, got {initial!r}")
        inputs = _arcs(inputs, True, "a place's inputs")
        outputs = _arcs(outputs, False, "a place's outputs")
        if not inputs and not outputs:
            raise TypeError("a place needs at least one input or output")
        if count is None:
            count = Var(Int([1, 1]))
        elif not isinstance(count, Var) or count.dtype not in (Int([1, 1]), Real([1, 1])):
            raise TypeError(f"a place's count is a Var(Int([1, 1])) or Var(Real([1, 1])), got {count!r}")
        moving = [a for a in inputs + outputs if a.to_place or a.consumes]
        tokens = float if count.dtype == Real([1, 1]) else int

        def lets_fire(n, arc):
            enough = n >= tokens(arc.multiplicity)
            return ~enough if arc.kind == "inhibitor" else enough

        def init(self, *events):
            return tokens(initial), *[(initial < a.multiplicity) == (a.kind == "inhibitor") for a in outputs]

        def next(self, n, *rest):
            events = rest[len(outputs) :]
            for arc, ev in zip(moving, events):
                m = tokens(arc.multiplicity)
                n = ite(ev.rx if arc.to_place else ev.rx & (n >= m), n + m if arc.to_place else n - m, n)
            return n, *[lets_fire(n, a) for a in outputs]

        self = cls.from_methods(
            {"init": init, "next": next},
            ctrl=(count, *[a.enabled for a in outputs]),
            extl=tuple(a.fired for a in moving),
        )
        self.initial, self.name, self.count = initial, name, count
        self.inputs, self.outputs = inputs, outputs
        return self

    def __repr__(self):
        return f"Place({self.name or self.count.id}, initial={self.initial})"


def place_fusion(*modules, pairs):
    """The composition of `modules` with each pair of places in `pairs` fused into one:
    the first of a pair an output place of its module, with no output arcs, the second
    an input place of another, with no input arcs, so that one net feeds the place and
    the other drains it (`fused` itself takes any places). The fused place controls the
    count of the first; nothing may read the count of the second any more. What the
    modules hide stays hidden."""
    pairs = [tuple(pair) for pair in pairs]
    places = [p for pair in pairs for p in pair]
    if len(set(places)) != len(places):
        raise ValueError("a place appears in two pairs")
    for out_place, in_place in pairs:
        for p in (out_place, in_place):
            if not isinstance(p, Place):
                raise TypeError(f"the pairs are of places, got {p!r}")
        if out_place.outputs:
            raise TypeError(f"{out_place!r} is not an output place: it has output arcs")
        if in_place.inputs:
            raise TypeError(f"{in_place!r} is not an input place: it has input arcs")
    where = _module_of(places, modules)
    for out_place, in_place in pairs:
        if where[out_place] == where[in_place]:
            raise ValueError(f"{out_place!r} and {in_place!r} are in the same module")
    counts = {p.count for p in places}
    kept = [a for module in modules for a in module.atoms if not any(v in counts for v in a.ctrl)]
    result = _compose(*(_compose(a) for a in kept), *(fused(*pair) for pair in pairs))
    for out_place, in_place in pairs:
        if in_place.count in result.extl:
            raise ValueError(f"the count of {in_place!r} is still read after the fusion: read {out_place!r} instead")
    hidden = {v for module in modules for v in module.prvt} & set(result.ctrl)
    return _compose(result, hide=hidden) if hidden else result


def _module_of(places, modules):
    """The index in `modules` of the one module controlling each place's count."""
    where = {}
    for i, module in enumerate(modules):
        for atom in module.atoms:
            for p in places:
                if p.count in atom.ctrl:
                    where.setdefault(p, []).append(i)
    for p in places:
        if len(where.get(p, ())) != 1:
            raise ValueError(f"{p!r} is in {len(where.get(p, ()))} of the modules, not one")
    return {p: where[p][0] for p in places}


def fused(*places, initial=None):
    """The place with the arcs of all `places`, controlling the count of the first and
    named after it: the places of two nets that stand for one place, each with its own
    arcs. `initial` is its marking, which the places must agree on when not given."""
    if len(places) < 2:
        raise TypeError("fusing takes at least two places")
    for p in places:
        if not isinstance(p, Place):
            raise TypeError(f"fusing takes places, got {p!r}")
    markings = {p.initial for p in places}
    if initial is None:
        if len(markings) != 1:
            raise ValueError(
                f"the places disagree on the initial marking, {sorted(markings)}: give it"
            )
        initial = places[0].initial
    first = places[0]
    return Place(
        initial,
        inputs=[a for p in places for a in p.inputs],
        outputs=[a for p in places for a in p.outputs],
        count=first.count,
        name=first.name,
    )
