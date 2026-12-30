"""Type stubs for the `reactor.reactor` native extension.

They support type checking (mypy) and editor hints only, with no runtime effect, and
are maintained by hand: PyO3 does not generate stubs (see
https://pyo3.rs/v0.29.0/python-typing-hints).

The extension holds the structural layer `Wire` / `Var` / `Term` / `Block` / `Atom` /
`Module`;
the structural operations `All` and `Any`, which belong to no theory; and the
namespaces of the sorts and the other operations, mirroring the `theory` crate: `zero`
holds the singleton sort `Real0`, shared by all theories, and the operation `Zero`
writing its only value; `real`, `int`, `bool` and `word` (with `word.signed` and
`word.unsigned`, each with `.broadcast`, the choice of whole matrices by a scalar
condition, and `bool` with `.reduce`, the conjunction and disjunction of the entries along
an axis), `event` and `enum`, hold the sort of each theory (`real.Real([rows,
cols])`, `word.Word(width, [rows, cols])`, `event.Event()`, a
new event, each its own sort, and `enum.Enum("idle", "busy")`, a new enumeration of
the members of these names, each its own sort too, which gives its members, the
operations `enum.Member`, as its attributes, `e.idle`, and by their names, `e["idle"]`) and its
operations, and `random` holds the probability distributions, which read their
parameters as reals (`random.Bernoulli(p)`, `random.Exponential(rate)`,
`random.Normal([mean, std])`, `random.Poisson(rate)`, and `random.Categorical(e)`, from the enumeration `e` it writes,
which determines its probabilities, one real scalar per member). Each operation is built from the parameters its sorts do not
determine, then its domain, a single sort bare and several as a list, and optionally its
codomain, which must agree (`real.Add([x, y])`, `word.Extract(i, j, x)`); an operation that reads nothing is
built from its codomain (`real.Zero(x)`, `enum.Member("idle", e)`), except `zero.Zero()`, whose
codomain, the singleton sort, carries no information. Its getters `dom` and `cod` give
the sorts of its domain and codomain as tuples, `(x,)` for one and `()` for none, and
match the same way:
`case real.Neg([x]):`. The sorts and operations of
the namespaces are typed loosely here, as `Sort` and `Op`: a stub file cannot describe
the nested namespaces of a single extension module. A `Var` is an identity and a sort,
with no wires: the blocks of an atom refer to its variables through their ports, matched
to its declared interfaces by position and sort:

    init   : wait           -> ctrl
    next   : read * wait    -> ctrl
    flow   : read * T(wait) -> T(ctrl)
"""

import builtins
from types import ModuleType
import typing
from typing import Callable, Iterable, Mapping, Sequence, override

# A `hide` argument selects the variables to make private: a predicate over
# variables, or any iterable of them (preferably a set); None hides nothing.
type Hide = Callable[[Var], builtins.bool] | Iterable[Var] | None

# A sort, of one of the namespaces, and an operation, `All` or of one of the
# namespaces.
type Sort = typing.Any
type Op = typing.Any

# The namespaces of the sorts and operations; `int` and `bool` shadow the builtins here,
# which this stub names `builtins.int` and `builtins.bool`.
zero: ModuleType
real: ModuleType
int: ModuleType
bool: ModuleType
word: ModuleType
event: ModuleType
enum: ModuleType
random: ModuleType


class All:
    """`n` copies of a value of the sort `sort`: the diagonal `s -> s * ... * s`. With
    `n = 0` it drops the value, and with `n = 1` it is the identity."""

    def __init__(self, n: builtins.int, sort: Sort) -> None: ...

    @property
    def n(self) -> builtins.int: ...

    @property
    def sort(self) -> Sort: ...

    @property
    def dom(self) -> tuple[Sort]: ...

    @property
    def cod(self) -> tuple[Sort, ...]: ...


class Any:
    """`n` branches of the word `cod`, a list of sorts, joined into one: the codiagonal
    `m + ... + m -> m`. Its domain is a sum, so it is no operation of a `Term`."""

    def __init__(self, n: builtins.int, cod: Sequence[Sort]) -> None: ...

    @property
    def n(self) -> builtins.int: ...

    @property
    def dom(self) -> tuple[tuple[Sort, ...], ...]: ...

    @property
    def cod(self) -> tuple[Sort, ...]: ...


class Wire:
    def __init__(self, dtype: Sort) -> None: ...

    @property
    def id(self) -> builtins.int: ...

    @property
    def dtype(self) -> Sort: ...

    @override
    def __eq__(self, other: object) -> builtins.bool: ...

    def __lt__(self, other: Wire) -> builtins.bool: ...

    def __le__(self, other: Wire) -> builtins.bool: ...

    def __gt__(self, other: Wire) -> builtins.bool: ...

    def __ge__(self, other: Wire) -> builtins.bool: ...

    @override
    def __hash__(self) -> builtins.int: ...

    @override
    def __repr__(self) -> str: ...


class Var:
    """A state variable: an identity and a sort, with no wires.

    Equality, hashing and ordering go by its identity, `id`, unique in the process,
    and ordering is by creation; the sort takes no part in them. A variable equals no
    wire.
    """

    def __init__(self, dtype: Sort) -> None: ...

    @property
    def id(self) -> builtins.int: ...

    @property
    def dtype(self) -> Sort: ...

    @override
    def __eq__(self, other: object) -> builtins.bool: ...

    def __lt__(self, other: Var) -> builtins.bool: ...

    def __le__(self, other: Var) -> builtins.bool: ...

    def __gt__(self, other: Var) -> builtins.bool: ...

    def __ge__(self, other: Var) -> builtins.bool: ...

    @override
    def __hash__(self) -> builtins.int: ...

    @override
    def __repr__(self) -> str: ...


def T(sort: Sort) -> Sort:
    """The tangent sort: the sort of the rate of change of the values of `sort`, one
    degree higher for a real, and the singleton `zero.Real0()` for a discrete sort."""
    ...


class Term:
    @staticmethod
    def function(
            itype: Op,
            write: Sequence[Wire],
            read: Sequence[Wire],
    ) -> Term: ...

    @staticmethod
    def constant(itype: Op, write: Sequence[Wire]) -> Term: ...

    def __init__(
            self,
            itype: Op,
            write: Sequence[Wire],
            read: Sequence[Wire] | None = None,
    ) -> None: ...

    @property
    def write(self) -> Sequence[Wire]: ...

    @property
    def read(self) -> Sequence[Wire]: ...

    @property
    def itype(self) -> Op: ...

    @override
    def __str__(self) -> str: ...

    @override
    def __repr__(self) -> str: ...


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

class Block:
    """Terms over declared inputs `read` and outputs `write`, kept as given: its domain
    is the sorts of `read`, its codomain those of `write`, in their order.

    Every wire a term reads is an input or written by an earlier term, no term writes
    an input, no wire is written twice, and every output is written by a term. Inputs
    need not be read; inputs and outputs are unique. Wires the terms write but `write`
    does not list are local to the block.
    """

    def __init__(
            self, read: Iterable[Wire], write: Iterable[Wire], terms: Iterable[Term]
    ) -> None: ...

    @property
    def read(self) -> Sequence[Wire]: ...

    @property
    def write(self) -> Sequence[Wire]: ...

    @property
    def dom(self) -> Sequence[Sort]: ...

    @property
    def cod(self) -> Sequence[Sort]: ...

    def __getitem__(self, index: builtins.int) -> Term: ...

    def __len__(self) -> builtins.int: ...

    @override
    def __repr__(self) -> str: ...


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------

class Atom:
    """An atom controlling `ctrl`, reading the latched values of `read` and awaiting the
    next values of `wait`, with the blocks `init : wait -> ctrl`, `next : read * wait
    -> ctrl` and `flow : read * T(wait) -> T(ctrl)`; the blocks not given are
    synthesised by the constructor."""

    def __init__(
            self,
            ctrl: Iterable[Var],
            read: Iterable[Var] = (),
            wait: Iterable[Var] = (),
            init: Block | None = None,
            next: Block | None = None,
            flow: Block | None = None,
    ) -> None:
        """The atom of the constructor of the blocks given: `hybrid` (`init`, `next`,
        `flow`), `sequential` (`init`, `next`), `differential` (`init`, `flow`), `constant`
        (`init`), or `combinatorial` (`init`, and the same block as `next`); without
        `init`, the constructor of the same name with the default init, `default_hybrid`
        and the others. `read` and `wait` default to empty. A constant atom reads its
        controlled variables only: its `read` is empty or `ctrl`; a default constant one awaits
        nothing, and a combinatorial one reads nothing. Raises TypeError otherwise."""
        ...

    @staticmethod
    def sequential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            next: Block,
    ) -> Atom: ...

    @staticmethod
    def differential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            flow: Block,
    ) -> Atom: ...

    @staticmethod
    def hybrid(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            next: Block,
            flow: Block,
    ) -> Atom: ...

    @staticmethod
    def constant(ctrl: Iterable[Var], wait: Iterable[Var], init: Block) -> Atom: ...

    @staticmethod
    def combinatorial(ctrl: Iterable[Var], wait: Iterable[Var], assign: Block) -> Atom: ...

    # The constructors with the default init: the dropping of each awaited variable and the
    # initial value of each controlled one. They raise for a sort with no initial value.

    @staticmethod
    def default_hybrid(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            next: Block,
            flow: Block,
    ) -> Atom: ...

    @staticmethod
    def default_sequential(
            ctrl: Iterable[Var], read: Iterable[Var], wait: Iterable[Var], next: Block
    ) -> Atom: ...

    @staticmethod
    def default_differential(
            ctrl: Iterable[Var], read: Iterable[Var], wait: Iterable[Var], flow: Block
    ) -> Atom: ...

    @staticmethod
    def default_constant(ctrl: Iterable[Var]) -> Atom: ...

    @property
    def read(self) -> Sequence[Var]: ...

    @property
    def ctrl(self) -> Sequence[Var]: ...

    @property
    def wait(self) -> Sequence[Var]: ...

    @property
    def init(self) -> Block: ...

    @property
    def next(self) -> Block: ...

    @property
    def flow(self) -> Block: ...

    def show(self, names: Mapping[Var, str]) -> str: ...

    @override
    def __repr__(self) -> str: ...


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class Module:
    def __init__(
            self,
            *args: Atom | Module,
            ctrl: Iterable[Var] | None = None,
            read: Iterable[Var] = (),
            wait: Iterable[Var] = (),
            init: Block | None = None,
            next: Block | None = None,
            flow: Block | None = None,
            obs: Iterable[Var] | None = None,
            hide: Hide = None,
            **kwargs: typing.Any,
    ) -> None:
        """Positional atoms build a single module of them, positional modules compose
        in parallel, and with `ctrl` the module is atomic, of the atom `Atom(ctrl, read,
        wait, init, next, flow)`; with nothing, the module is empty. When given, exactly
        the `obs` variables are observable, or the `hide` variables are hidden, but not
        both. Other keyword arguments are accepted and ignored, for the subclasses that
        take their own."""
        ...

    @staticmethod
    def sequential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            next: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def combinatorial(
            ctrl: Iterable[Var], wait: Iterable[Var], assign: Block, *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def differential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            flow: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def hybrid(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            init: Block,
            next: Block,
            flow: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def constant(
            ctrl: Iterable[Var], wait: Iterable[Var], init: Block, *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def default_hybrid(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            next: Block,
            flow: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def default_sequential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            next: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def default_differential(
            ctrl: Iterable[Var],
            read: Iterable[Var],
            wait: Iterable[Var],
            flow: Block,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def default_constant(ctrl: Iterable[Var], *, hide: Hide = None) -> Module: ...

    @staticmethod
    def compose(*modules: Module) -> Module: ...

    def hide(self, hide: Hide) -> Module: ...

    def observe(self, obs: Iterable[Var]) -> Module: ...

    def __mul__(self, other: Module) -> Module: ...

    @property
    def atoms(self) -> Sequence[Atom]: ...

    @property
    def extl(self) -> Sequence[Var]: ...

    @property
    def intf(self) -> Sequence[Var]: ...

    @property
    def prvt(self) -> Sequence[Var]: ...

    @property
    def obs(self) -> Sequence[Var]: ...

    @property
    def ctrl(self) -> Sequence[Var]: ...

    def closed(self) -> builtins.bool: ...

    def open(self) -> builtins.bool: ...

    def with_varnames(self, names: Mapping[Var, str]) -> str: ...

    @override
    def __str__(self) -> str: ...

    @override
    def __repr__(self) -> str: ...
