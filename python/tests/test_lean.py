"""The translation to Lean, from Python: `reactor.lean.code` of the sorts and
the operations, `reactor.lean.theory_file`, and the method `lean()` of the
blocks, atoms and modules, all written by the Rust crate `lean`."""

import subprocess

import pytest
import torch

from reactor import T, Atom, Block, Module, Term, Var, Wire, lean
from reactor import bool as rbool
from reactor import event, random, real, word
from reactor import int as rint

R11 = real.Real([1, 1])
R12 = real.Real([1, 2])


def num(entries, sort=R11, dtype=torch.float32):
    """The real constant of the matrix `entries`."""
    return real.Num(torch.tensor(entries, dtype=dtype), sort)


# ══════════════════════════════════════════════════════════════════════
#  The sorts and the operations
# ══════════════════════════════════════════════════════════════════════

def test_a_sort_is_its_lean_type():
    """A real as a matrix of reals, and a rate of change as one of their
    tangents, `Tan ℝ`: a type apart from the value that changes."""
    assert lean.code(R12) == "Matrix (Fin 1) (Fin 2) ℝ"
    assert lean.code(T(R12)) == "Matrix (Fin 1) (Fin 2) (Tan ℝ)"
    assert lean.code(word.Word(8, [2, 2])) == "Matrix (Fin 2) (Fin 2) (BitVec 8)"
    assert lean.code(event.Event()) == "Event"


def test_an_operation_is_its_definition_applied_to_its_degrees_and_sizes():
    assert lean.code(real.Add([R12, R12])) == "NRA.Add 0 1 2"
    assert lean.code(real.Zero(T(R12))) == "NRA.Zero 1 1 2"
    assert lean.code(event.Even(event.Event())) == "Event.Even"


@pytest.mark.parametrize("op, expected", [
    # a float as the shortest decimal that reads back as it, in its precision
    (num([[0.1, -2.5]], R12), "NRA.Num 0 1 2 !![0.1, -2.5]"),
    (num([[0.1, -2.5]], R12, torch.float64), "NRA.Num 0 1 2 !![0.1, -2.5]"),
    (num([[3.0], [1e-7]], real.Real([2, 1])), "NRA.Num 0 2 1 !![3; 0.0000001]"),
    (rint.Num(torch.tensor([[3, -4]]), rint.Int([1, 2])), "NIA.Num 1 2 !![3, -4]"),
    (rbool.Truth(torch.tensor([[True, False]]), rbool.Bool([1, 2])),
     "Prop.Truth 1 2 !![true, false]"),
    (word.Num(torch.tensor([[5, -1]]), word.Word(8, [1, 2])), "BV.Num 8 1 2 !![5, -1]"),
])
def test_a_constant_holds_the_mathlib_literal_of_its_tensor(op, expected):
    assert lean.code(op) == expected


@pytest.mark.parametrize("op", [
    random.Bernoulli(R11),
    num([[float("inf")]]),
    num([[float("nan")]]),
], ids=["distribution", "infinity", "nan"])
def test_what_lean_does_not_have_is_refused(op):
    with pytest.raises(ValueError, match="no counterpart in Lean"):
        lean.code(op)


def test_only_sorts_and_operations_have_code():
    with pytest.raises(TypeError, match="expected a sort or an operation"):
        lean.code(3)


def test_the_file_of_the_operations_defines_every_namespace():
    file = lean.theory_file()
    assert file.startswith("import Mathlib.")
    for ns in ["NRA", "NIA", "«Prop»", "BV", "Enum", "Event", "Op"]:
        assert f"\nnamespace {ns}\n" in file


# ══════════════════════════════════════════════════════════════════════
#  Blocks, atoms and modules
# ══════════════════════════════════════════════════════════════════════

def counter():
    """The module of a real `x`, which starts at 0.5 and grows by 0.1 at
    each step, and of a boolean, whether `x` is above 1 in its next value;
    and the wires of the update of `x`: its latched and next value."""
    x, big = Var(R11), Var(rbool.Bool([1, 1]))
    x0 = Wire(R11)
    init = Block([], [x0], [Term.constant(num([[0.5]]), [x0])])
    latched, step, grown = Wire(R11), Wire(R11), Wire(R11)
    update = Block([latched], [grown], [
        Term.constant(num([[0.1]]), [step]),
        Term(real.Add([R11, R11]), [grown], [latched, step]),
    ])
    growing = Atom.sequential([x], [x], [], init, update)
    a, one, above = Wire(R11), Wire(R11), Wire(rbool.Bool([1, 1]))
    assign = Block([a], [above], [
        Term.constant(num([[1.0]]), [one]),
        Term(real.Gt([R11, R11]), [above], [a, one]),
    ])
    comparing = Atom.combinatorial([big], [x], assign)
    return Module(growing, comparing), update, (latched, step, grown)


def decay():
    """The module of a real `x`, which starts at 1 and flows as `ẋ = -x`: the
    product of the constant rate of change -1, of degree 1, and `x`, a rate of
    change, of degree 1, too."""
    x, x0 = Var(R11), Wire(R11)
    init = Block([], [x0], [Term.constant(num([[1.0]]), [x0])])
    latched, rate, dx = Wire(R11), Wire(T(R11)), Wire(T(R11))
    flow = Block([latched], [dx], [
        Term.constant(num([[-1.0]], T(R11)), [rate]),
        Term(real.Mul([T(R11), R11]), [dx], [rate, latched]),
    ])
    return Module(Atom.differential([x], [x], [], init, flow))


def layer():
    """The module of a real `y`, a [10, 1] matrix, the image of an external
    real `x`, a [784, 1] matrix, by the linear map of a [10, 784] weight: a
    layer of a network that reads an image of 28 × 28 pixels."""
    x, y = Var(real.Real([784, 1])), Var(real.Real([10, 1]))
    a, b = Wire(real.Real([784, 1])), Wire(real.Real([10, 1]))
    weight = torch.linspace(-1, 1, 7840).reshape(10, 784)
    linear = real.Linear(weight, real.Real([784, 1]))
    image = Block([a], [b], [Term(linear, [b], [a])])
    return Module(Atom.combinatorial([y], [x], image))


def test_a_block_is_the_lean_function_of_its_terms():
    _, update, (latched, step, grown) = counter()
    r = "Matrix (Fin 1) (Fin 1) ℝ"
    assert update.lean() == (
        f"fun (w{latched.id} : {r}) =>\n"
        f"  let w{step.id} := NRA.Num 0 1 1 !![0.1]\n"
        f"  let w{grown.id} := NRA.Add 0 1 1 w{latched.id} w{step.id}\n"
        f"  w{grown.id}"
    )


def test_an_atom_is_the_definitions_of_its_blocks():
    module, _, _ = counter()
    code = module.atoms[0].lean()
    for name in ("init", "next", "flow"):
        assert f"\ndef {name} : " in f"\n{code}"
    assert "NRA.Num 0 1 1 !![0.5]" in code


def test_a_flow_is_from_values_to_their_rates_of_change():
    code = decay().atoms[0].lean()
    r, dr = "Matrix (Fin 1) (Fin 1) ℝ", "Matrix (Fin 1) (Fin 1) (Tan ℝ)"
    assert f"\ndef flow : {r} → {dr} :=\n" in code
    assert "NRA.Num 1 1 1 !![-1]" in code
    assert "NRA.Mul 1 0 1 1 " in code


def test_a_module_is_the_definitions_of_its_atoms_and_rounds():
    module, _, _ = counter()
    code = module.lean()
    assert code.startswith("noncomputable section\n")
    assert "\nnamespace atom0\n" in code and "\nnamespace atom1\n" in code
    for name in ("init", "next", "flow"):
        assert f"\ndef {name} : " in code
    assert code.endswith("\nend\n")


def test_a_module_holding_a_large_constant_raises_the_depth_of_recursion():
    """Each definition holding the weight, of more entries in a row than Lean
    elaborates by default, raises `maxRecDepth` for itself."""
    code = layer().lean()
    for doc in ("/-- The initial action,", "/-- The update,"):
        assert f" in\n{doc}" in code
    assert code.count("set_option maxRecDepth ") == 2


def test_a_module_holding_what_lean_does_not_have_is_refused():
    p, coin = Var(R11), Var(rbool.Bool([1, 1]))
    chance, w = Wire(R11), Wire(rbool.Bool([1, 1]))
    toss = Block([chance], [w], [Term(random.Bernoulli(R11), [w], [chance])])
    module = Module(Atom.combinatorial([coin], [p], toss))
    with pytest.raises(ValueError, match="no counterpart in Lean"):
        module.lean()


@pytest.mark.slow
@pytest.mark.usefixtures("lake")
@pytest.mark.parametrize("make", [lambda: counter()[0], decay, layer],
                         ids=["counter", "decay", "layer"])
def test_a_module_after_the_file_of_the_operations_builds(tmp_path, make):
    """The module's file, importing the file of the operations, in a project
    `create_project` writes with that one, built by `lake` against the cache
    `$REACTOR_LAKE_CACHE`, without a warning: the module `counter()`,
    `decay()`, whose flow is of rates of change, and `layer()`, of a weight of
    more entries than Lean elaborates by default."""
    module = make()
    project = lean.create_project(tmp_path, "P", {
        "System/Module.lean": "import Reactor.Theory\n\n" + module.lean(),
    })
    r = subprocess.run(["lake", "build"], cwd=project, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Built System.Module" in r.stdout
    assert "warning" not in r.stdout + r.stderr, r.stdout + r.stderr
