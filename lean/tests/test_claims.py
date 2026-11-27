"""Several claims about one module, in one project: `reactor --claims`.

The file is read by `cli.claims`; the project carries the module once and
a certificate per claim, each in its own directory and namespace
(`proof.render.claims_files`). What a run of them prints and writes is
pinned in `test_pipeline_golden.py` (`claims`, `claims_pre`); here are the
rules, and the build.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from reactor_lean.cli.claims import ClaimSpec, ClaimsFileError, read_claims
from reactor_lean.codegen.context import LeanContext
from reactor_lean.core.certificate import Certificate, Claim
from reactor_lean.core.errors import Refused
from reactor_lean.pipeline.certificate import render
from reactor_lean.project.lakefile import REACTLIB_ENV, reactlib_checkout
from reactor_lean.project.names import claims_in
from reactor_lean.proof.render import (certificate_files, check_claim_names,
                                       claims_files)
from reactor_cli import reactor
from testdata import FIXTURES, TESTS, fixture

COUNTER = FIXTURES / "counter.py"
COUNTER_CLAIMS = FIXTURES / "counter_claims.toml"
BOUNDED = FIXTURES / "svcomp_bounded_input.py"
BOUNDED_CLAIMS = FIXTURES / "bounded_input_claims.json"

INV = "(and (>= (X @intf.0) 0) (<= (X @intf.0) 9))"


# ══════════════════════════════════════════════════════════════════════════
# The file
# ══════════════════════════════════════════════════════════════════════════


def test_a_claims_file_states_each_claim_as_its_flags_would():
    assert read_claims(COUNTER_CLAIMS) == (
        ClaimSpec("bounded", "safety", "(<= (X @intf.0) 9)", invariant=INV),
        ClaimSpec("resets", "buchi", "(= (X @intf.0) 0)", invariant=INV,
                  ranking="(ite (= (X @intf.0) 0) 0 (- 10 (X @intf.0)))"),
    )
    assert read_claims(COUNTER_CLAIMS)[0].flags == [
        "--safety", "(<= (X @intf.0) 9)", "--invariant", INV]


def test_the_files_precondition_is_for_the_claims_that_give_none():
    pre = {c.name: c.pre for c in read_claims(BOUNDED_CLAIMS)}
    assert pre == {"nonneg": "(>= (X @extl.0) 0)",
                   "small": "(<= (X @extl.0) 5)",
                   "reaches_zero": "(>= (X @extl.0) 0)"}


@pytest.mark.parametrize("data, why", [
    ({}, "no table `claims`"),
    ({"claims": {}}, "states no claim"),
    ({"claims": {"a": {"safety": "true"}}, "invariant": "true"},
     "`invariant`: the file holds `claims`"),
    ({"claims": {"a-b": {"safety": "true"}}}, "claim `a-b`: a claim's name"),
    ({"claims": {"a": "true"}}, "claim `a` is not a table"),
    ({"claims": {"a": {"safety": "true", "inv": "true"}}},
     "claim `a`: `inv`: a claim's keys are"),
    ({"claims": {"a": {"invariant": "true"}}},
     "claim `a` states `safety` (`G FORMULA`) or `buchi`"),
    ({"claims": {"a": {"safety": "true", "buchi": "true"}}},
     "claim `a` states `safety` (`G FORMULA`) or `buchi`"),
    ({"claims": {"a": {"safety": "true", "ranking": "0"}}},
     "`ranking` is meaningless with `safety`"),
    ({"claims": {"a": {"safety": ""}}},
     "claim `a`: `safety` is not a predicate's text"),
    ({"claims": {"a": {"safety": "true", "pre": 1}}},
     "claim `a`: `pre` is not a predicate's text"),
])
def test_a_file_that_states_no_claims_is_refused(tmp_path, data, why):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ClaimsFileError) as e:
        read_claims(path)
    assert str(e.value).startswith(f"{path}: ") and why in str(e.value)


def test_a_file_that_cannot_be_read_is_refused(tmp_path):
    for name, text, why in (("claims.yaml", "", "TOML or JSON"),
                            ("claims.toml", "[claims", "claims.toml: "),
                            ("claims.json", "{", "claims.json: ")):
        (tmp_path / name).write_text(text)
        with pytest.raises(ClaimsFileError, match=why):
            read_claims(tmp_path / name)
    with pytest.raises(ClaimsFileError, match="No such file"):
        read_claims(tmp_path / "none.toml")


# ══════════════════════════════════════════════════════════════════════════
# The command line
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("argv, why", [
    (("--safety", "true"), "--safety is given beside --claims"),
    (("--pre", "true", "--invariant", "true"),
     "--pre, --invariant are given beside --claims"),
    (("--cert-file", "{out}/C.lean"),
     "--claims is incompatible with --cert-file"),
])
def test_the_file_states_each_claim_whole(tmp_path, argv, why):
    r = reactor(str(COUNTER), "--claims", str(COUNTER_CLAIMS),
                *(a.replace("{out}", str(tmp_path)) for a in argv),
                "-o", str(tmp_path))
    assert r.returncode == 2, r.stderr
    assert why in r.stderr
    assert not (tmp_path / "Rea").exists()


def test_a_claims_file_that_is_not_one_is_an_error_line(tmp_path):
    r = reactor(str(COUNTER), "--claims", str(tmp_path / "none.toml"),
                "-o", str(tmp_path))
    assert r.returncode == 2
    assert "--claims: " in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("claims, why", [
    ({"inv": {"safety": "true"}},
     "a claim cannot be named `inv`: the generated Lean already uses"),
    ({"theorem": {"safety": "true"}}, "it is a Lean keyword"),
    ({"Hover": {"safety": "true"}, "hover": {"safety": "true"}},
     "the claims `Hover` and `hover` differ by case alone"),
    ({"a": {"safety": "(>= (X y) 0)"}}, "claim a: --safety: "),
    ({"a": {"safety": "true", "invariant": "(= (X @intf.0)"}}, "claim a: "),
])
def test_a_claim_the_project_cannot_carry_is_refused_before_it_is_written(
        tmp_path, claims, why):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": claims}))
    r = reactor(str(COUNTER), "--claims", str(path), "-o", str(tmp_path))
    assert r.returncode == 1, r.stderr
    assert "error: " in r.stderr and why in r.stderr
    assert "Traceback" not in r.stderr
    assert not (tmp_path / "Rea" / "Certificate").exists()


def test_an_input_that_states_its_own_property_is_not_given_claims(tmp_path):
    from testdata import SMV

    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": {"a": {"safety": "(<= (X x) 9)"}}}))
    r = reactor(str(SMV / "mod10_specs.smv"), "--claims", str(path),
                "-o", str(tmp_path))
    assert r.returncode == 1
    assert "states its own property" in r.stderr
    assert "pass no --claims to prove it" in r.stderr
    r = reactor(str(SMV / "mod10.smv"), "--claims", str(path),
                "-o", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert claims_in(tmp_path / "Rea") == ("a",)


# ══════════════════════════════════════════════════════════════════════════
# The project
# ══════════════════════════════════════════════════════════════════════════


def _run(tmp_path, module=COUNTER, claims=COUNTER_CLAIMS, *argv):
    r = reactor(str(module), "--claims", str(claims), *argv,
                "-o", str(tmp_path), "-p", "P")
    assert r.returncode == 0, r.stderr
    return tmp_path / "P"


def test_the_project_carries_the_module_once_and_a_certificate_per_claim(
        tmp_path):
    project = _run(tmp_path)
    assert claims_in(project) == ("bounded", "resets")
    # The project records the claims, each whole.
    assert read_claims(project / "claims.json") == read_claims(COUNTER_CLAIMS)
    assert sorted(p.relative_to(project).as_posix()
                  for p in (project / "Certificate").rglob("*.lean")) == [
        f"Certificate/{claim}/{stem}.lean"
        for claim in ("bounded", "resets")
        for stem in ("Certificate", "Data", "Module", "Proofs")]
    assert (project / "Certificate.lean").read_text() == (
        "import Certificate.bounded.Certificate\n"
        "import Certificate.resets.Certificate\n")
    # Each claim's files import its own, and the one `System`.
    module = (project / "Certificate/resets/Module.lean").read_text()
    assert "import System.System\nimport Certificate.resets.Data\n" in module
    for claim, theorem in (("bounded", "def safety := rule_globally"),
                           ("resets", "def buchi := rule_buchi")):
        for stem in ("Data", "Module", "Proofs", "Certificate"):
            text = (project / f"Certificate/{claim}/{stem}.lean").read_text()
            assert f"\nnamespace {claim}\n" in text
            assert text.endswith(f"\nend {claim}\n")
        assert theorem in text
        proofs = (project / f"Certificate/{claim}/Proofs.lean").read_text()
        assert proofs.count("sorry") == 3
    # A workspace per claim, and none that is no claim's.
    assert sorted(p.name for p in (project / "artifacts").iterdir()) == [
        "bounded", "resets"]
    assert (project / "artifacts/resets/ranking.smt").is_file()
    assert not (project / "artifacts/bounded/ranking.smt").exists()


def test_a_claims_certificate_is_the_one_of_a_run_of_it_alone(tmp_path):
    """A claim's files are a single claim's, in its namespace: the text
    between `namespace` and `end` is the text a run of the claim alone
    writes, and so are the imports but for the claim's directory."""
    project = _run(tmp_path / "several")
    for spec in read_claims(COUNTER_CLAIMS):
        r = reactor(str(COUNTER), *spec.flags, "-o", str(tmp_path), "-p", spec.name)
        assert r.returncode == 0, r.stderr
        for stem in ("Data", "Module", "Proofs", "Certificate"):
            alone = (tmp_path / spec.name / f"Certificate/{stem}.lean").read_text()
            several = (project / f"Certificate/{spec.name}/{stem}.lean").read_text()
            several = several.replace(f"import Certificate.{spec.name}.",
                                      "import Certificate.")
            head, body = several.split(f"namespace {spec.name}\n\n")
            assert head + body.removesuffix(f"\nend {spec.name}\n") == alone


def test_each_claim_is_about_the_module_under_its_own_preconditions(tmp_path):
    project = _run(tmp_path, BOUNDED, BOUNDED_CLAIMS)
    assert claims_in(project) == ("nonneg", "reaches_zero", "small")
    # The file's `pre` is recorded in each claim that gave none.
    assert {c.name: c.pre for c in read_claims(project / "claims.json")} == {
        c.name: c.pre for c in read_claims(BOUNDED_CLAIMS)}
    assert "(>= (X @extl.0) 0)" in json.loads(
        (project / "claims.json").read_text())["claims"]["nonneg"]["pre"]
    data = {c: (project / f"Certificate/{c}/Data.lean").read_text()
            for c in claims_in(project)}
    assert "fun e => ((e.2 0 0) ≥ (0 : Int))" in data["nonneg"]
    assert "fun e => ((e.2 0 0) ≤ (5 : Int))" in data["small"]
    assert data["reaches_zero"].count("fun e => ((e.2 0 0) ≥ (0 : Int))") == 2
    # ... and the one `RM` text, over the claim's own `init_pre`.
    modules = {(project / f"Certificate/{c}/Module.lean").read_text()
               .replace(c, "CLAIM") for c in claims_in(project)}
    assert len(modules) == 1


def test_the_native_parser_writes_the_same_project(tmp_path):
    a = _run(tmp_path / "cvc5")
    b = _run(tmp_path / "native", COUNTER, COUNTER_CLAIMS, "--parser", "native")
    for path in (a / "Certificate").rglob("*.lean"):
        assert path.read_text() == (b / path.relative_to(a)).read_text()


def test_a_run_leaves_no_certificate_of_another_kind_of_run(tmp_path):
    """`Certificate/` is globbed by the build: the claims' directories go
    when the project is generated again for one claim, and the one
    certificate's files when it is generated for several."""
    project = _run(tmp_path)
    r = reactor(str(COUNTER), "--safety", "(<= (X @intf.0) 9)",
                "-o", str(tmp_path), "-p", "P")
    assert r.returncode == 0, r.stderr
    assert claims_in(project) == ()
    assert not (project / "claims.json").exists()
    assert (project / "Certificate.lean").read_text() == "import Certificate.Certificate\n"
    assert (project / "Certificate/Data.lean").is_file()
    assert not list((project / "Certificate").glob("*/*.lean"))
    _run(tmp_path)
    assert claims_in(project) == ("bounded", "resets")
    assert not list((project / "Certificate").glob("*.lean"))


def test_claims_files_is_certificate_files_per_claim():
    module = fixture("svcomp_countdown")
    ctx = LeanContext(module)
    safe = render(module, Claim(prp="(<= s0 100)", kind="safety"),
                  Certificate("(<= s0 100)"))
    files = claims_files(ctx, {"safe": safe, "bare": None})
    assert files["Certificate.lean"] == (
        "import Certificate.safe.Certificate\n"
        "import Certificate.bare.Certificate\n")
    assert {k: v for k, v in files.items() if "/safe/" in k} == \
        certificate_files(ctx, safe, claim="safe")
    assert "def P (s : " in files["Certificate/bare/Data.lean"]
    assert len(files) == 9


@pytest.mark.parametrize("names", [
    ("RM",), ("Var",), ("init",), ("Certificate",), ("a b",), ("9lives",),
    ("def",), ("a", "A"),
])
def test_a_claim_name_is_a_namespace_of_its_own(names):
    with pytest.raises(Refused):
        check_claim_names(names)
    check_claim_names(("hover", "envelope_box", "_x1"))


# ══════════════════════════════════════════════════════════════════════════
# The build
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
@pytest.mark.parametrize("module, claims, theorems", [
    (COUNTER, COUNTER_CLAIMS, ("bounded.safety", "resets.buchi")),
    (BOUNDED, BOUNDED_CLAIMS,
     ("nonneg.safety", "small.safety", "reaches_zero.buchi")),
], ids=["counter", "bounded_input"])
def test_a_project_of_several_claims_builds(module, claims, theorems):
    """`lake build`: the module, and every claim's certificate, each
    obligation `sorry`; and one file can import them all, a theorem per
    claim about the claim's own `lts`."""
    if reactlib_checkout() is None:
        pytest.skip(f"no ReactLib checkout: set ${REACTLIB_ENV}")
    project = _run(TESTS / "LeanTests" / f"claims_{module.stem}", module, claims)
    built = subprocess.run(["lake", "build"], cwd=project, capture_output=True,
                           text=True, timeout=3600)
    assert built.returncode == 0, built.stdout[-3000:] + built.stderr[-3000:]
    for claim in claims_in(project):
        assert built.stdout.count(
            f"Certificate/{claim}/Proofs.lean") == 3, built.stdout[-3000:]
    check = project / "Theorems.lean"
    check.write_text("import Certificate\n" + "".join(
        f"#check @{t}\n" for t in theorems))
    out = subprocess.run(["lake", "env", "lean", check.name], cwd=project,
                         capture_output=True, text=True, timeout=600).stdout
    assert "error" not in out, out
    for theorem in theorems:
        claim = theorem.split(".")[0]
        assert f"{theorem} : " in out and f"{claim}.lts" in out, out
