"""The stubs of the native extension, `reactor/*.pyi`, against what it registers at runtime.

The stubs are maintained by hand, following `python/src/lib.rs`: this catches their
drift from it. Of each namespace, the names must agree; of each class, its members,
whether each is a property, a method or a static method, the parameters of each method
and of the constructor, and whether the class is final, hashable and how it matches.
Types are not compared: the runtime does not tell them.
"""

import ast
import inspect
import sys
import types
from pathlib import Path

import pytest

import reactor  # registers the namespaces of the extension in `sys.modules`

STUBS = Path(reactor.__file__).parent

# The namespaces with a stub of their own: the extension and those it registers.
NAMESPACES = ["reactor", "zero", "real", "int", "bool", "word", "event"]

# The parameters the stubs leave out on purpose, by (class, method): `Module` takes
# its `**_kwargs` only to let a Python subclass take arguments of its own.
OMITTED = {("Module", "__new__"): {"_kwargs"}}

# The classes that answer the attributes they do not define with those of another, by
# name: a `Var` with those of its latched `Wire`.
FORWARDED = {"Var": "Wire"}

# Class members that are no methods: the stub declares them otherwise.
SPECIAL = {"__new__", "__hash__", "__match_args__", "__doc__", "__module__"}

_Py_TPFLAGS_BASETYPE = 1 << 10

type Params = list[tuple[str, str, bool]]


def _decorators(node: ast.FunctionDef | ast.ClassDef) -> set[str]:
    return {ast.unparse(d) for d in node.decorator_list}


def _stub_params(fn: ast.FunctionDef, *, bound: bool) -> Params:
    """The parameters of `fn`, by name, kind and whether they have a default; that of
    `self` or `cls` left out of a `bound` method."""
    a = fn.args
    positional = [(p, "POSITIONAL_ONLY") for p in a.posonlyargs]
    positional += [(p, "POSITIONAL_OR_KEYWORD") for p in a.args]
    first_default = len(positional) - len(a.defaults)
    params = [
        (p.arg, kind, i >= first_default) for i, (p, kind) in enumerate(positional)
    ]
    if bound:
        params = params[1:]
    if a.vararg:
        params.append((a.vararg.arg, "VAR_POSITIONAL", False))
    params += [
        (p.arg, "KEYWORD_ONLY", d is not None)
        for p, d in zip(a.kwonlyargs, a.kw_defaults)
    ]
    if a.kwarg:
        params.append((a.kwarg.arg, "VAR_KEYWORD", False))
    return params


def _runtime_params(obj, *, bound: bool) -> Params | None:
    """The parameters of `obj` as its text signature gives them, or None without one."""
    try:
        sig = inspect.signature(obj)
    except (ValueError, TypeError):
        return None
    params = [
        (p.name, p.kind.name, p.default is not p.empty) for p in sig.parameters.values()
    ]
    return params[1:] if bound else params


def _runtime_kind(member) -> str:
    match member:
        case staticmethod():
            return "staticmethod"
        case classmethod() | types.ClassMethodDescriptorType():
            return "classmethod"
        case types.GetSetDescriptorType() | types.MemberDescriptorType() | property():
            return "property"
        case _:
            return "method"


def _stub_kind(fn: ast.FunctionDef) -> str:
    decorators = _decorators(fn)
    for kind in ("property", "staticmethod", "classmethod"):
        if kind in decorators:
            return kind
    return "method"


class _Checker:
    def __init__(self):
        self.problems: list[str] = []

    def problem(self, where: str, what: str) -> None:
        self.problems.append(f"{where}: {what}")

    def names(self, where: str, stub: set[str], runtime: set[str]) -> None:
        for name in sorted(runtime - stub):
            self.problem(where, f"`{name}` is at runtime, not in the stub")
        for name in sorted(stub - runtime):
            self.problem(where, f"`{name}` is in the stub, not at runtime")

    def params(self, where: str, stub: Params, runtime: Params | None) -> None:
        if runtime is None:
            self.problem(where, "has no text signature at runtime to compare with")
        elif stub != runtime:
            self.problem(where, f"stub parameters {stub} != runtime {runtime}")

    def namespace(
        self, where: str, body: list[ast.stmt], module: types.ModuleType
    ) -> None:
        """The namespace `module` against the stub statements `body`: a module's, or, of
        a nested namespace, those of the class that declares it."""
        stub: dict[str, list[ast.stmt]] = {}
        for node in body:
            match node:
                case ast.ClassDef(name=name) | ast.FunctionDef(name=name):
                    stub.setdefault(name, []).append(node)
                # a namespace registered by the extension, with a stub of its own
                case ast.Import(names=[ast.alias(name=dotted, asname=name)]) if (
                    dotted == f"reactor.{name}"
                ):
                    stub.setdefault(name, []).append(node)
        public = {n for n in stub if not n.startswith("_")}
        runtime = {n for n in vars(module) if not n.startswith("_")}
        self.names(where, public, runtime)

        for name in sorted(public & runtime):
            value, nodes = getattr(module, name), stub[name]
            match value, nodes[0]:
                case types.ModuleType(), ast.ClassDef(body=nested):
                    self.namespace(f"{where}.{name}", nested, value)
                case types.ModuleType(), ast.Import():
                    pass  # checked against its own stub
                case type(), ast.ClassDef() as node:
                    self.cls(f"{where}.{name}", node, value)
                case types.BuiltinFunctionType(), ast.FunctionDef():
                    for fn in nodes:
                        assert isinstance(fn, ast.FunctionDef)
                        self.params(
                            f"{where}.{name}()",
                            _stub_params(fn, bound=False),
                            _runtime_params(value, bound=False),
                        )
                case _:
                    self.problem(
                        f"{where}.{name}",
                        f"is a {type(value).__name__} at runtime, "
                        f"a {type(nodes[0]).__name__} in the stub",
                    )

    def cls(self, where: str, node: ast.ClassDef, cls: type) -> None:
        final = not cls.__flags__ & _Py_TPFLAGS_BASETYPE
        if ("final" in _decorators(node)) != final:
            self.problem(where, f"is {'' if final else 'not '}final at runtime")

        methods: dict[str, list[ast.FunctionDef]] = {}
        unhashable = False
        match_args = None
        for member in node.body:
            match member:
                case ast.FunctionDef(name=name):
                    methods.setdefault(name, []).append(member)
                case ast.AnnAssign(target=ast.Name(id="__hash__")):
                    unhashable = True
                case ast.Assign(targets=[ast.Name(id="__match_args__")], value=value):
                    match_args = ast.literal_eval(value)

        if unhashable != (cls.__hash__ is None):
            self.problem(
                where, f"is {'not ' if cls.__hash__ is None else ''}hashable at runtime"
            )
        if match_args != vars(cls).get("__match_args__"):
            self.problem(
                where,
                f"__match_args__ is {vars(cls).get('__match_args__')} at runtime, "
                f"{match_args} in the stub",
            )

        # the constructor: of the text signature of the class, from its `#[new]`
        new = methods.get("__new__", [])
        if cls.__text_signature__ is None:
            if new:
                self.problem(where, "has no constructor at runtime")
        elif not new:
            self.problem(where, "has a constructor at runtime, not in the stub")
        omitted = OMITTED.get((node.name, "__new__"), set())
        runtime_new = _runtime_params(cls, bound=False)
        if runtime_new is not None:
            runtime_new = [p for p in runtime_new if p[0] not in omitted]
        for fn in new:
            self.params(f"{where}()", _stub_params(fn, bound=True), runtime_new)

        # the dunders the stub declares: the protocols of the class at runtime
        for name in sorted(
            n for n in methods if n.startswith("__") and n not in SPECIAL
        ):
            if name not in vars(cls):
                self.problem(where, f"`{name}` is in the stub, not at runtime")

        public = {n for n in methods if not n.startswith("_")}
        runtime = {n for n in vars(cls) if not n.startswith("_")}
        if node.name in FORWARDED:
            other = vars(sys.modules[cls.__module__])[FORWARDED[node.name]]
            public -= {n for n in public - runtime if n in vars(other)}
        self.names(where, public, runtime)
        for name in sorted(public & runtime):
            member, fns = vars(cls)[name], methods[name]
            kind = _runtime_kind(member)
            if _stub_kind(fns[0]) != kind:
                self.problem(f"{where}.{name}", f"is a {kind} at runtime")
            elif kind != "property":
                for fn in fns:
                    self.params(
                        f"{where}.{name}()",
                        _stub_params(fn, bound=kind != "staticmethod"),
                        _runtime_params(getattr(cls, name), bound=kind == "method"),
                    )


@pytest.mark.parametrize("namespace", NAMESPACES)
def test_stub_matches_runtime(namespace: str):
    stub = ast.parse((STUBS / f"{namespace}.pyi").read_text())
    module = sys.modules[f"reactor.{namespace}"]
    checker = _Checker()
    checker.namespace(module.__name__, stub.body, module)
    assert not checker.problems, "\n".join(checker.problems)
