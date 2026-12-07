"""Type stubs for the `reactor.reactor` native extension.

They support type checking (ty, which CI runs) and editor hints only, with no runtime
effect, and are maintained by hand: PyO3 does not generate stubs (see
https://pyo3.rs/v0.29.0/python-typing-hints).

The extension holds the structural layer `Wire` / `Var` / `Term` / `Atom` / `Module`;
the structural operations `Havoc` and `Skip`, which belong to no theory; and the
namespaces of the sorts and the other operations, mirroring the `theory` crate: `zero`
holds the singleton sort `Real0`, shared by all theories, and the operation `Zero`
writing its only value; `real`, `int`, `bool` and `word` (with `word.signed` and
`word.unsigned`, each with `.broadcast`, the choice of whole matrices by a scalar
condition, and `bool` with `.reduce`, the conjunction and disjunction of the entries along
an axis), and `event`, hold the sort of each theory (`real.Real([rows,
cols])`, `word.Word(width, [rows, cols])`, and `event.Event()`, a
new event, each its own sort) and its
operations, each built from the parameters its sorts do not determine, then its domain,
a single sort bare and several as a list, and optionally its codomain, which must
agree (`real.Add([x, y])`, `word.Extract(i, j, x)`); an operation that reads nothing is
built from its codomain (`real.Zero(x)`, `Havoc(x)`), except `zero.Zero()`, whose
codomain, the singleton sort, carries no information. Its getters `dom` and `cod` give
the sorts of its domain and codomain as tuples, `(x,)` for one and `()` for none, and
match the same way:
`case real.Neg([x]):`. The namespaces are entered in
`sys.modules` as modules of the package, `reactor.real`, ..., so each has its own stub
next to this one (`real.pyi`, ...). A `Var` bundles the latched, next (`X(v)`), and
derivative (`d(v)`) wires of a state variable and stands for its latched wire wherever
a wire is expected.

The classes are built by PyO3 in `__new__`, so the stubs declare their constructors
there; only `Module` can be subclassed.
"""

import builtins
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, ClassVar, Self, final, overload, override

# The namespaces of the sorts and operations; `int` and `bool` shadow the builtins here,
# which this stub names `builtins.int` and `builtins.bool`. They are imported as the
# submodules they are: `from . import real` would look `real` up in the package first,
# which star-imports it from here.
import reactor.bool as bool
import reactor.event as event
import reactor.int as int
import reactor.real as real
import reactor.word as word
import reactor.zero as zero

# A `hide` argument selects the variables to make private: a predicate over
# variables, or any iterable of them (preferably a set); None hides nothing.
type Hide = Callable[[Var], builtins.bool] | Iterable[Var] | None

# A sort, of one of the namespaces, and an operation, `Havoc`, `Skip` or of one of the
# namespaces.
type Sort = real.Real | int.Int | bool.Bool | word.Word | event.Event | zero.Real0
type Op = Any


@final
class Havoc:
    """The nondeterministic choice of a value of the sort `cod`, reading nothing."""

    __hash__: ClassVar[None]
    __match_args__ = ("cod",)

    def __new__(cls, cod: Sort) -> Self: ...

    @property
    def dom(self) -> tuple[()]: ...

    @property
    def cod(self) -> tuple[Sort]: ...


@final
class Skip:
    """The identity of the sort `dom`, whose codomain `cod`, when given, must be it."""

    __hash__: ClassVar[None]
    __match_args__ = ("dom", "cod")

    def __new__(cls, dom: Sort, cod: Sort | None = None) -> Self: ...

    @property
    def dom(self) -> tuple[Sort]: ...

    @property
    def cod(self) -> tuple[Sort]: ...


@final
class Wire:
    def __new__(cls, dtype: Sort) -> Self: ...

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


@final
class Var:
    """A state variable: three wires (latched, next, derivative).

    A variable stands for its latched wire — attribute lookups (`id`, `dtype`),
    equality, hashing, and ordering all go through it, so a `Var`
    and its latched `Wire` are interchangeable e.g. as dictionary keys.
    """

    def __new__(cls, dtype: Sort) -> Self: ...

    @property
    def id(self) -> builtins.int: ...

    @property
    def dtype(self) -> Sort: ...

    @override
    def __eq__(self, other: object) -> builtins.bool: ...

    def __lt__(self, other: Var | Wire) -> builtins.bool: ...

    def __le__(self, other: Var | Wire) -> builtins.bool: ...

    def __gt__(self, other: Var | Wire) -> builtins.bool: ...

    def __ge__(self, other: Var | Wire) -> builtins.bool: ...

    @override
    def __hash__(self) -> builtins.int: ...

    @override
    def __repr__(self) -> str: ...


def X(var: Var) -> Wire:
    """The variable's next wire."""
    ...


def d(var: Var) -> Wire:
    """The variable's derivative wire."""
    ...


@overload
def T(sort: real.Real) -> real.Real:
    """The tangent sort: the sort of the rate of change of the values of `sort`, one
    degree higher for a real, and the singleton `zero.Real0()` for a discrete sort."""
    ...
@overload
def T(sort: int.Int | bool.Bool | word.Word | event.Event | zero.Real0) -> zero.Real0: ...


@final
class Term:
    @staticmethod
    def function(
            itype: Op,
            write: Iterable[Wire | Var],
            read: Iterable[Wire | Var],
    ) -> Term: ...

    @staticmethod
    def constant(itype: Op, write: Iterable[Wire | Var]) -> Term: ...

    def __new__(
            cls,
            itype: Op,
            write: Iterable[Wire | Var],
            read: Iterable[Wire | Var] | None = None,
    ) -> Self: ...

    @property
    def write(self) -> _TermInterface: ...

    @property
    def read(self) -> _TermInterface: ...

    @property
    def itype(self) -> Op: ...

    @override
    def __repr__(self) -> str: ...


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

# The getters of terms, atoms and modules give views of their wires, variables, terms
# and atoms, of classes the extension does not export (named here as there, with a
# leading underscore). A view is read by index and length only: it is iterated, and
# tested for membership, through them, and compares equal to a list of the same items;
# it has no `index` or `count`, so it is no `Sequence`.

class _View[T]:
    def __getitem__(self, index: builtins.int, /) -> T: ...

    def __len__(self) -> builtins.int: ...

    def __iter__(self) -> Iterator[T]: ...

    def __contains__(self, item: object, /) -> builtins.bool: ...


@final
class _TermInterface(_View[Wire]):
    """The wires a term writes or reads."""


@final
class _AtomInterface(_View[Var]):
    """The variables an atom reads, controls or awaits."""


@final
class _AtomBlockInterface(_View[Wire]):
    """The wires the terms of a block of an atom write or read."""


@final
class _AtomBlock(_View[Term]):
    """The terms of a block of an atom: its `init`, `update` or `delay`."""

    def read(self) -> _AtomBlockInterface: ...

    def write(self) -> _AtomBlockInterface: ...


@final
class _ModuleInterface(_View[Var]):
    """The variables of an interface of a module: `extl`, `intf`, `prvt`, `obs` or
    `ctrl`."""


@final
class _ModuleAtoms(_View[Atom]):
    """The atoms of a module."""


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------

@final
class Atom:
    def __new__(
            cls,
            vars: Iterable[Var],
            init: Iterable[Term] | None = None,
            delay: Iterable[Term] | None = None,
            update: Iterable[Term] | None = None,
    ) -> Self: ...

    @staticmethod
    def sequential(
            vars: Iterable[Var], init: Iterable[Term], update: Iterable[Term]
    ) -> Atom: ...

    @staticmethod
    def differential(
            vars: Iterable[Var], init: Iterable[Term], delay: Iterable[Term]
    ) -> Atom: ...

    @staticmethod
    def hybrid(
            vars: Iterable[Var],
            init: Iterable[Term],
            update: Iterable[Term],
            delay: Iterable[Term],
    ) -> Atom: ...

    @staticmethod
    def jump(vars: Iterable[Var], update: Iterable[Term]) -> Atom: ...

    @staticmethod
    def uninitialized(
            vars: Iterable[Var], update: Iterable[Term], delay: Iterable[Term]
    ) -> Atom: ...

    @staticmethod
    def constant(vars: Iterable[Var], init: Iterable[Term]) -> Atom: ...

    @staticmethod
    def hold(vars: Iterable[Var]) -> Atom: ...

    @staticmethod
    def flow(vars: Iterable[Var], delay: Iterable[Term]) -> Atom: ...

    @staticmethod
    def combinatorial(vars: Iterable[Var], assign: Iterable[Term]) -> Atom: ...

    @property
    def read(self) -> _AtomInterface: ...

    @property
    def ctrl(self) -> _AtomInterface: ...

    @property
    def wait(self) -> _AtomInterface: ...

    @property
    def init(self) -> _AtomBlock: ...

    @property
    def update(self) -> _AtomBlock: ...

    @property
    def delay(self) -> _AtomBlock: ...

    def show(self, names: Mapping[Var, str]) -> str: ...

    @override
    def __repr__(self) -> str: ...


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class Module:
    # At runtime it also takes any other keyword argument, and ignores it, for the
    # subclasses that construct it with their own: they all override `__new__`, so the
    # stub leaves them out, to catch a misspelled one.
    def __new__(
            cls,
            *args: Atom | Module,
            init: Iterable[Term] | None = None,
            delay: Iterable[Term] | None = None,
            update: Iterable[Term] | None = None,
            vars: Iterable[Var] | None = None,
            hide: Hide = None,
    ) -> Self: ...

    @staticmethod
    def atomic(
            vars: Iterable[Var],
            init: Iterable[Term] | None = None,
            delay: Iterable[Term] | None = None,
            update: Iterable[Term] | None = None,
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def sequential(
            vars: Iterable[Var],
            init: Iterable[Term],
            update: Iterable[Term],
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def combinatorial(
            vars: Iterable[Var], assign: Iterable[Term], *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def differential(
            vars: Iterable[Var],
            init: Iterable[Term],
            delay: Iterable[Term],
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def hybrid(
            vars: Iterable[Var],
            init: Iterable[Term],
            update: Iterable[Term],
            delay: Iterable[Term],
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def jump(
            vars: Iterable[Var], update: Iterable[Term], *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def uninitialized(
            vars: Iterable[Var],
            update: Iterable[Term],
            delay: Iterable[Term],
            *,
            hide: Hide = None,
    ) -> Module: ...

    @staticmethod
    def hold(vars: Iterable[Var], *, hide: Hide = None) -> Module: ...

    @staticmethod
    def flow(
            vars: Iterable[Var], delay: Iterable[Term], *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def constant(
            vars: Iterable[Var], init: Iterable[Term], *, hide: Hide = None
    ) -> Module: ...

    @staticmethod
    def compose(*modules: Module, hide: Hide = None) -> Module: ...

    def hide(self, hide: Hide) -> Module: ...

    def __mul__(self, other: Module) -> Module: ...

    @property
    def atoms(self) -> _ModuleAtoms: ...

    @property
    def extl(self) -> _ModuleInterface: ...

    @property
    def intf(self) -> _ModuleInterface: ...

    @property
    def prvt(self) -> _ModuleInterface: ...

    @property
    def obs(self) -> _ModuleInterface: ...

    @property
    def ctrl(self) -> _ModuleInterface: ...

    def closed(self) -> builtins.bool: ...

    def open(self) -> builtins.bool: ...

    def with_varnames(self, names: Mapping[Var, str]) -> str: ...

    @override
    def __str__(self) -> str: ...

    @override
    def __repr__(self) -> str: ...
