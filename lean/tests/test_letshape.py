"""`codegen.letshape`: a block of `let`s inlined, split into definitions, or
printed as it is. That the shaped encodings elaborate and their proofs go
through is `tests/lean/test_lean_builds.py`'s (`*_in_a_let_shape`)."""

import re

import torch
from reactor import Int, Module, Term, Var, Wire, X, tensor

from reactor_lean.codegen.context import LeanContext
from reactor_lean.codegen.encodings import ModuleToLean4
from reactor_lean.codegen.letshape import aux_names, binder_names, shape_def
from reactor_lean.core.letshape import PLAIN, LetShape

M = "(Matrix (Fin 1) (Fin 1) Int)"


def body(*lets: str, result: str) -> str:
    return "\n".join([f"  let {l}" for l in lets] + [f"  {result}"])


def lets_of(text: str) -> "list[str]":
    return [l for l in text.splitlines() if l.startswith("  let ")]


def one(shape, text, name="f", binders="(ctrl: T)", cod="T"):
    defs, aux = shape_def(shape, "@[simp] def", name, binders, cod, text)
    return [(h, b) for h, b, _ in defs], aux


# ── as it is ────────────────────────────────────────────────────────────


def test_the_plain_shape_prints_the_body_as_it_is():
    text = body(f"x0 : {M} := ctrl.1", f"x1 : {M} := (x0 + x0)", result="x1")
    defs, aux = one(PLAIN, text)
    assert defs == [("@[simp] def f (ctrl: T) : T :=", text)]
    assert aux == []


def test_a_body_in_another_shape_is_left_as_it_is():
    text = "  match ctrl with\n  | _ => ctrl"
    defs, _ = one(LetShape(inline=True, split=1), text)
    assert defs[0][1] == text


# ── inlining ────────────────────────────────────────────────────────────


def test_a_name_a_projection_and_a_literal_are_substituted_everywhere():
    text = body(
        f"x0 : {M} := ctrl.2.1",
        f"x1 : {M} := c4",
        "x2 : Int := 5",
        f"x3 : {M} := (x0 + x1)",
        f"x4 : {M} := (x3 * x3)",
        result="(x4, x0, x2)",
    )
    (_, out), = one(LetShape(inline=True), text)[0]
    assert lets_of(out) == [f"  let x3 : {M} := (ctrl.2.1 + c4)"]
    assert out.splitlines()[-1] == "  (((x3 * x3) : " + M + "), ctrl.2.1, (5 : Int))"


def test_a_let_used_twice_is_kept_and_one_used_once_is_substituted():
    text = body(
        f"x0 : {M} := (ctrl.1 + ctrl.1)",
        f"x1 : {M} := (x0 * x0)",
        f"x2 : {M} := (x1 - ctrl.1)",
        result="x2",
    )
    (_, out), = one(LetShape(inline=True), text)[0]
    assert lets_of(out) == [f"  let x0 : {M} := (ctrl.1 + ctrl.1)"]
    assert out.splitlines()[-1] == f"  ((((x0 * x0) : {M}) - ctrl.1) : {M})"


def test_a_chain_of_single_uses_is_substituted_to_a_bounded_depth():
    n = 40
    lets = [f"x0 : {M} := (ctrl + ctrl)"]
    lets += [f"x{k} : {M} := (x{k - 1} + ctrl)" for k in range(1, n)]
    text = body(*lets, result=f"x{n - 1}")
    for depth in (1, 4, 8):
        (_, out), = one(LetShape(inline=True, inline_depth=depth), text)[0]
        # one `let` kept for every `depth + 1` of the chain
        assert len(lets_of(out)) == n // (depth + 1)
        # no expression nests more than `depth` substitutions
        for line in out.splitlines():
            assert line.count(f": {M})") <= depth


# ── splitting ───────────────────────────────────────────────────────────


def chain_body(n: int) -> str:
    """x0 .. x{n-1}, each reading the one before and the parameter."""
    lets = [f"x0 : {M} := ctrl"] + [f"x{k} : {M} := (x{k - 1} + ctrl)" for k in range(1, n)]
    return body(*lets, result=f"x{n - 1}")


def test_a_short_body_is_not_split():
    defs, aux = one(LetShape(split=10), chain_body(10))
    assert len(defs) == 1 and aux == []


def test_a_long_body_is_split_into_blocks_no_longer_than_the_bound():
    defs, aux = one(LetShape(split=10), chain_body(35))
    assert aux == ["f_b0", "f_b1", "f_b2", "f_b3"]
    assert [h.split()[2] for h, _ in defs] == aux + ["f"]
    for _, text in defs[:-1]:
        assert 1 <= len(lets_of(text)) <= 10
    assert sum(len(lets_of(t)) for _, t in defs[:-1]) == 35
    # the definition is the chain of the blocks' calls
    main = defs[-1][1].splitlines()
    assert main == [
        "  let blk0 := f_b0 ctrl",
        "  let blk1 := f_b1 ctrl blk0",
        "  let blk2 := f_b2 ctrl blk1",
        "  f_b3 ctrl blk2",
    ]


def test_a_block_takes_what_it_reads_of_earlier_blocks_and_gives_what_later_ones_read():
    # x0, x1 read by the last let alone: they cross every cut
    lets = [f"x0 : {M} := ctrl", f"x1 : {M} := (ctrl * ctrl)"]
    lets += [f"x{k} : {M} := (x{k - 1} + ctrl)" for k in range(2, 12)]
    lets += [f"x12 : {M} := (x11 + x0 + x1)"]
    defs, aux = one(LetShape(split=5, block_cost=0), body(*lets, result="x12"))
    headers = [h for h, _ in defs]
    last_block = headers[len(aux) - 1]
    assert f"(x0 : {M})" in last_block and f"(x1 : {M})" in last_block
    # the first block gives x0 and x1 (read by the last let) and its last
    # value (read by the next block)
    assert defs[0][0].endswith(f": {M} × {M} × {M} :=")
    assert re.search(r"blk0\.1\b", defs[-1][1])


def test_the_cuts_follow_the_dataflow():
    # Two independent halves of 6, then a join: the cheapest cut is between
    # the halves, where one value crosses, not inside a half.
    lets = [f"x0 : {M} := ctrl"]
    lets += [f"x{k} : {M} := (x{k - 1} + x0 + ctrl)" for k in range(1, 6)]
    lets += [f"x6 : {M} := ctrl"]
    lets += [f"x{k} : {M} := (x{k - 1} + x6 + ctrl)" for k in range(7, 12)]
    lets += [f"x12 : {M} := (x5 + x11)"]
    defs, aux = one(LetShape(split=8, block_cost=1), body(*lets, result="x12"))
    assert len(aux) == 2
    assert [len(lets_of(t)) for _, t in defs[:-1]] == [6, 7]


def test_binder_names():
    assert binder_names(" (old new : S) (extl_l : (A × B)) (e: T)") == [
        "old", "new", "extl_l", "e"]


# ── in the encodings ────────────────────────────────────────────────────


def _long_module(n: int) -> Module:
    x = Var(Int([1, 1]))
    one_ = Wire(Int([1, 1]))
    update = [Term(tensor.int.Const(torch.tensor([[1]])), [one_])]
    acc = x
    for k in range(n):
        nxt = X(x) if k == n - 1 else Wire(Int([1, 1]))
        update.append(Term(tensor.int.Add([1, 1]), [nxt], [acc, one_]))
        acc = nxt
    init = [Term(tensor.int.Const(torch.tensor([[0]])), [X(x)])]
    return Module.sequential([x], init, update)


def test_the_proofs_unfold_the_blocks_of_a_split_definition():
    t = ModuleToLean4(LeanContext(_long_module(30), LetShape(split=8)))
    functional = t.to_lean_functional()
    assert "def update_b0 " in functional
    scalar = t.to_lean_scalar()
    assert "def update_b0 " in scalar  # inside `namespace Scalar`
    simp = next(l for l in scalar.splitlines()
                if "simp only [Scalar.pack, Scalar.update" in l)
    for k in range(4):
        assert f"Scalar.update_b{k}," in simp and f" update_b{k}," in simp
    rel = t.to_lean_rel()
    eq = next(l for l in rel.splitlines() if "simp only [Scalar.update," in l)
    assert "Scalar.update_b0" in eq and "effect_0_b0" in eq


def test_aux_names_agree_with_the_printed_blocks():
    shape = LetShape(split=8)
    text = chain_body(30)
    defs, aux = one(shape, text, name="Scalar.update")
    assert aux_names(shape, "Scalar.update", text) == aux


def test_the_default_shape_prints_what_it_always_did():
    module = _long_module(30)
    assert (ModuleToLean4(LeanContext(module)).to_lean_functional()
            == ModuleToLean4(module).to_lean_functional())
    assert "_b0" not in ModuleToLean4(module).to_lean_functional()
