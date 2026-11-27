"""Several claims about one module, each proved and built in the one
project.

`reactor --claims` generates the project, every obligation `sorry`;
`verith --project --build-cert` proves each claim's certificate in
its own directory and builds it alone; and the whole project then builds
with no `sorry` left, one theorem per claim. The claims are a safety and a
Buchi claim under one precondition, and a safety claim under another.

Slow: requires lake, ReactLib (`$REACTLIB`) and, to not fetch and build
Mathlib per project, the Lake package cache (`$REACTOR_LAKE_CACHE`):
    just vr-run pytest tests/test_claims_proofs.py -m slow -v
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from reactor_lean.project.lakefile import REACTLIB_ENV, reactlib_checkout

TESTS = Path(__file__).resolve().parent
OUTPUT_DIR = TESTS / "LeanTests"
BOUNDED = TESTS / "fixtures" / "svcomp_bounded_input.py"

# `x` starts at the input `n` and counts down to 0, where it stays.
CLAIMS = {
    "pre": "(>= (X @extl.0) 0)",
    "claims": {
        "nonneg": {"safety": "(>= (X @intf.0) 0)",
                   "invariant": "(>= (X @intf.0) 0)"},
        "small": {"safety": "(<= (X @intf.0) 5)",
                  "invariant": "(<= (X @intf.0) 5)",
                  "pre": "(<= (X @extl.0) 5)"},
        "reaches_zero": {"buchi": "(= (X @intf.0) 0)",
                         "invariant": "(>= (X @intf.0) 0)",
                         "ranking": "(X @intf.0)"},
    },
}
THEOREMS = ("nonneg.safety", "small.safety", "reaches_zero.buchi")


@pytest.mark.slow
def test_each_claim_of_a_project_is_proved_and_built(monkeypatch, capsys):
    from reactor_lean.pipeline import main as reactor
    from verith.cli import main as verith

    if reactlib_checkout() is None:
        pytest.skip(f"no ReactLib checkout: set ${REACTLIB_ENV}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    claims = OUTPUT_DIR / "bounded_input_claims.json"
    claims.write_text(json.dumps(CLAIMS, indent=2))
    project = OUTPUT_DIR / "BoundedInputClaims"

    monkeypatch.setattr(sys, "argv", [
        "reactor", str(BOUNDED), "--claims", str(claims),
        "-o", str(OUTPUT_DIR), "-p", project.name])
    reactor()
    capsys.readouterr()

    # One claim, built alone while the others are still `sorry`.
    verith([str(BOUNDED), "--claim", "small", "--project", str(project),
            "--pre-check", "cvc5", "--build-cert"])
    out = capsys.readouterr().out
    assert "lake build Certificate.small.Certificate" in out
    assert "Certificate/nonneg" not in out
    assert "sorry" in (project / "Certificate/nonneg/Proofs.lean").read_text()

    # Every claim in turn.
    verith([str(BOUNDED), "--project", str(project), "--build-cert"])
    capsys.readouterr()

    built = subprocess.run(["lake", "build"], cwd=project, capture_output=True,
                           text=True, timeout=3600)
    assert built.returncode == 0, built.stdout[-3000:] + built.stderr[-3000:]
    assert "sorry" not in built.stdout, built.stdout[-3000:]

    check = project / "Theorems.lean"
    check.write_text("import Certificate\n" + "".join(
        f"#check @{t}\n#print axioms {t}\n" for t in THEOREMS))
    out = subprocess.run(["lake", "env", "lean", check.name], cwd=project,
                         capture_output=True, text=True, timeout=600).stdout
    assert "error" not in out and "sorryAx" not in out, out
    for theorem in THEOREMS:
        assert f"{theorem} : " in out, out
        assert f"'{theorem}' depends on axioms" in out, out
