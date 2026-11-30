"""Translated SystemVerilog designs (`reactor.verilog`) run in `reactor.eval`
compared with the `verilog` crate's own simulator, on random input traces, and
encoded round by round in Z3 by `reactor.z3` compared with the crate's own
SMT-LIB encoding of the round.

The designs: the examples of the `verilog` crate, and the small designs its
tests accept, if they were written out by running
`V2RM_SNIPPETS=$PWD/target/v2rm-snippets cargo test -p verilog` in the
repository root. With `V2RM_BENCHMARKS=1` also the benchmark designs that the
last coverage measurement accepted (`verilog/benchmarks/results/*.tsv`, among
them the Lighthouse modules), if the sets were fetched (`fetch.sh`, and
`lighthouse/generate.sh` for the Lighthouse design). Designs that `reactor.eval` cannot run are skipped, with
the reason: words of 64 bits or more, `Havoc` terms (`eval_itype` gives
them zeros, not the value of a nondeterministic choice; in Z3 each side would
choose its own), and written-out test designs that load a memory file their
test made in a temporary directory.
"""

import csv
import importlib.util
import os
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
BENCHMARKS = ROOT / "verilog" / "benchmarks"
ROUNDS = 32
EXTERNAL = {"input", "clock", "init", "blackbox"}


class Design:
    """The files of a design, its top module (None: the only one), and the
    seed of its random inputs."""

    def __init__(self, name, files, top=None, seed=None):
        self.name, self.files, self.top = name, files, top
        self.seed = zlib.crc32(name.encode()) if seed is None else seed


def _file(path):
    return Design(path.stem, path, seed=zlib.crc32(path.read_bytes()))


def _accepted(tsv, key):
    """The cases (column `key`) that v2rm accepted in a coverage measurement."""
    if not tsv.is_file():
        return set()
    with open(tsv, newline="") as f:
        return {r[key] for r in csv.DictReader(f, delimiter="\t") if r["v2rm"] == "OK"}


def _benchmarks():
    """The accepted designs of the fetched benchmark sets, with the files and top
    module that the coverage measurement (`tools/measure.py`, `lighthouse/measure.sh`)
    gives v2rm."""
    if not (BENCHMARKS / "sets").is_dir():
        return []
    spec = importlib.util.spec_from_file_location("measure", BENCHMARKS / "tools" / "measure.py")
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)
    out = []
    for s, select in measure.SETS.items():
        ok = _accepted(BENCHMARKS / "results" / f"{s}.tsv", "case")
        out += [Design(f"{s}/{c.id}", c.files, c.top) for c in select()[0] if c.id in ok]
    lh = BENCHMARKS / "sets" / "lighthouse"
    if (lh / "LighthouseTopLevel.v").is_file():
        whole = [lh / "LighthouseTopLevel.v", lh / "ts4231Configurator.v", BENCHMARKS / "lighthouse" / "cells.v"]
        for m in sorted(_accepted(BENCHMARKS / "results" / "lighthouse.tsv", "module")):
            files = [lh / "ts4231Configurator.v"] if m == "ts4231Configurator" else whole
            out.append(Design(f"lighthouse/{m}", files, m))
    return out


def designs():
    out = [_file(p) for p in sorted(EXAMPLES.glob("*.sv"))]
    if SNIPPETS.is_dir():
        out += [_file(p) for p in sorted(SNIPPETS.glob("*.sv"))]
    if os.environ.get("V2RM_BENCHMARKS") == "1":
        out += _benchmarks()
    return out


def _havoc(module):
    return any(
        isinstance(t.itype, Havoc)
        for a in module.atoms
        for t in list(a.init) + list(a.update)
    )


def _translate(design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", verilog.VerilogWarning)
        try:
            return verilog.translate(design.files, top=design.top)
        except verilog.UnsupportedError as e:
            pytest.skip(f"not supported: {e}")
        except verilog.UserError as e:
            # a written-out test design loading a file its test made
            if Path(design.files).parent == SNIPPETS and "cannot read" in str(e):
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


@pytest.mark.parametrize("design", designs(), ids=lambda d: d.name)
def test_eval_matches_rm_sim(design):
    module, names, roles = _translate(design)
    if _havoc(module):
        pytest.skip("Havoc term: reactor.eval does not choose its value")
    rand = random.Random(design.seed)
    rounds = [
        {
            n: rand.getrandbits(_width(names[n]))
            for n, r in sorted(roles.items())
            if r in EXTERNAL
        }
        for _ in range(ROUNDS)
    ]
    ours = verilog._simulate(design.files, rounds, design.top)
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
@pytest.mark.parametrize("design", designs(), ids=lambda d: d.name)
def test_z3_matches_smt(design, phase):
    module, names, roles = _translate(design)
    if _havoc(module):
        pytest.skip("Havoc term: each encoding would choose its own value")
    ours = verilog._smt(design.files, phase, design.top)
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
