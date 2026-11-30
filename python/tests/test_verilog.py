"""Translated SystemVerilog designs (`reactor.verilog`) run in `reactor.eval`
compared with the `verilog` crate's own simulator, on random input traces, and
encoded round by round in Z3 by `reactor.z3` compared with the crate's own
SMT-LIB encoding of the round.

The designs: the examples of the `verilog` crate, and the small designs its
tests accept, if they were written out by running
`V2RM_SNIPPETS=$PWD/target/v2rm-snippets cargo test -p verilog` in the
repository root. Designs that `reactor.eval` cannot run are skipped, with
the reason: words of 64 bits or more, `Havoc` terms (`eval_itype` gives
them zeros, not the value of a nondeterministic choice; in Z3 each side would
choose its own), and written-out test designs that load a memory file their
test made in a temporary directory.
"""

import random
import warnings
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import z3

import reactor.verilog as verilog
from reactor import Havoc, X
from reactor import z3 as zz3
from reactor.eval import execute_init, execute_update

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "verilog" / "examples"
SNIPPETS = ROOT / "target" / "v2rm-snippets"
ROUNDS = 8
EXTERNAL = {"input", "clock", "init", "blackbox"}


def designs():
    paths = sorted(EXAMPLES.glob("*.sv"))
    if SNIPPETS.is_dir():
        paths += sorted(SNIPPETS.glob("*.sv"))
    return paths


def _havoc(module):
    return any(
        isinstance(t.itype, Havoc)
        for a in module.atoms
        for t in list(a.init) + list(a.update)
    )


def _translate(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", verilog.VerilogWarning)
        try:
            return verilog.translate(path)
        except verilog.UnsupportedError as e:
            pytest.skip(f"not supported: {e}")
        except verilog.UserError as e:
            # a written-out test design loading a file its test made
            if path.parent == SNIPPETS and "cannot read" in str(e):
                pytest.skip(f"its memory file is gone: {e}")
            raise


def _run_eval(module, names, rounds):
    """Each round's next value of every variable, by name, from `reactor.eval`."""
    state, out = {}, []
    for k, inputs in enumerate(rounds):
        for name, value in inputs.items():
            state[X(names[name])] = torch.tensor([[value]], dtype=torch.int64)
        (execute_init if k == 0 else execute_update)(state, module.atoms)
        out.append({n: int(state[X(v)].item()) for n, v in names.items()})
        for v in names.values():
            state[v] = state[X(v)]
    return out


@pytest.mark.parametrize("path", designs(), ids=lambda p: p.stem)
def test_eval_matches_rm_sim(path):
    module, names, roles = _translate(path)
    if _havoc(module):
        pytest.skip("Havoc term: reactor.eval does not choose its value")
    rand = random.Random(zlib.crc32(path.read_bytes()))
    rounds = [
        {
            n: rand.getrandbits(_width(names[n]))
            for n, r in sorted(roles.items())
            if r in EXTERNAL
        }
        for _ in range(ROUNDS)
    ]
    ours = verilog._simulate(path, rounds)
    theirs = _run_eval(module, names, rounds)
    for k, (o, t) in enumerate(zip(ours, theirs)):
        assert t == o, f"round {k}, inputs {rounds[k]}"


def _tagged(text, tag):
    """The `(name, width)` of each `; v2rm-<tag> NAME WIDTH` comment of `text`."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if parts[:2] == [";", f"v2rm-{tag}"]:
            out.append((parts[2], int(parts[3])))
    return out


def _round_z3(module, names, ours, phase):
    """The next value of every variable `ours` (our SMT-LIB text of the round)
    defines, as a Z3 expression, by running the terms of `module`'s `phase`
    block through `reactor.z3`: the latched and input values are the Z3
    constants `*v` and `X(v)` that `ours` declares, so both read the same."""
    state = {}
    for n, w in _tagged(ours, "latched"):
        state[names[n]] = np.array([[z3.BitVec(f"*{n}", w)]], dtype=object)
    for n, w in _tagged(ours, "input"):
        state[X(names[n])] = np.array([[z3.BitVec(f"X({n})", w)]], dtype=object)
    for atom in module.atoms:
        for term in atom.init if phase == "init" else atom.update:
            missing = [w for w in term.read if w not in state]
            assert not missing, f"{term} reads {missing}, which our round does not declare"
            state.update(zip(term.write, zz3.eval(term.itype, [state[w] for w in term.read])))
    return {n: state[X(names[n])].item() for n, _ in _tagged(ours, "next")}


@pytest.mark.parametrize("phase", ["init", "update"])
@pytest.mark.parametrize("path", designs(), ids=lambda p: p.stem)
def test_z3_matches_smt(path, phase):
    module, names, roles = _translate(path)
    if _havoc(module):
        pytest.skip("Havoc term: each encoding would choose its own value")
    ours = verilog._smt(path, phase)
    nexts = _tagged(ours, "next")
    controlled = {n for n, r in roles.items() if r in {"output", "internal"}}
    assert {n for n, _ in nexts} == controlled
    theirs = _round_z3(module, names, ours, phase)
    # our next values as constants `ours!v`, defined by our text
    text = ours + "".join(
        f"(declare-const |ours!{n}| (_ BitVec {w}))\n(assert (= |ours!{n}| |X({n})|))\n"
        for n, w in nexts
    )
    solver = z3.Solver()
    solver.add(z3.parse_smt2_string(text))
    ourv = {n: z3.BitVec(f"ours!{n}", w) for n, w in nexts}
    solver.add(z3.Or([ourv[n] != theirs[n] for n, _ in nexts] + [z3.BoolVal(False)]))
    result = solver.check()
    if result == z3.sat:
        m = solver.model()
        differ = {
            n: (m.eval(ourv[n], True), m.eval(theirs[n], True))
            for n, _ in nexts
            if not z3.is_true(m.eval(ourv[n] == theirs[n], True))
        }
        reads = {d.name(): m[d] for d in m.decls() if not d.name().startswith("ours!")}
        pytest.fail(f"{phase} round differs (ours, theirs): {differ}; reads {reads}")
    assert result == z3.unsat, f"z3: {result}"


def _width(var):
    return var.dtype.width


def _write(tmp_path, text):
    path = tmp_path / "t.sv"
    path.write_text(text)
    return path


def _wide(w):
    return (
        f"module t(input logic [{w - 1}:0] a, b, output logic [{w - 1}:0] y);\n"
        "  assign y = a + b;\n"
        "endmodule\n"
    )


def test_63_bits(tmp_path):
    path = _write(tmp_path, _wide(63))
    module, names, roles = verilog.translate(path)
    a, b = (1 << 63) - 1, 5
    rounds = [{"a": a, "b": b}]
    assert _run_eval(module, names, rounds) == verilog._simulate(path, rounds)
    assert roles == {"a": "input", "b": "input", "y": "output"}


def test_64_bits_refused(tmp_path):
    with pytest.raises(verilog.UnsupportedError, match=r"`a` \(64 bits\)"):
        verilog.translate(_write(tmp_path, _wide(64)))


def test_errors_and_warnings(tmp_path):
    with pytest.raises(verilog.UserError, match=r"t\.sv:2:\d+: "):
        verilog.translate(_write(tmp_path, "module t(output logic y);\n  assign y = z;\nendmodule\n"))
    with pytest.warns(verilog.VerilogWarning, match="never read"):
        verilog.translate(_write(tmp_path, "module t(input logic a, output logic y);\n  assign y = 1;\nendmodule\n"))


def test_params_and_top(tmp_path):
    path = _write(
        tmp_path,
        "module c #(parameter W = 2)(input logic [W-1:0] a, output logic [W-1:0] y);\n"
        "  assign y = a;\nendmodule\n"
        "module d(output logic y);\n  assign y = 0;\nendmodule\n",
    )
    _, names, _ = verilog.translate([path], top="c", params={"W": 5})
    assert _width(names["a"]) == 5
