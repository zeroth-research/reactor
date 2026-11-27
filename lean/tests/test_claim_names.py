"""Claims in the reactive module's own terms: `reactor_lean.parse.names`."""

import pytest

from reactor_lean.parse import ClaimError, Names, load, to_internal
from reactor_cli import reactor
from testdata import FIXTURES

NAMED = Names(("x", None), ("u",))
POSITIONAL = Names((None, None), (None,))


@pytest.mark.parametrize("surface, internal", [
    ("(>= (X x) 0)", "(>= s0 0)"),
    ("(>= (X @intf.1) (X  |x| ))", "(>= s1 s0)"),
    ("(and u (X u) (not @extl.0))", "(and el0 e0 (not el0))"),
    ("(ite (= (X x) 0) 0 (X x))", "(ite (= s0 0) 0 s0)"),
    ("(- 1)", "(- 1)"),
    ("true", "true"),
    # The Python DSL: `X(v)`, and the text around the names kept as written.
    ("X(x)[0][0] >= 0 and X(@intf.1)[0][0] < 3", "s0[0][0] >= 0 and s1[0][0] < 3"),
    ("And(X(x)[0][0] >= 0, u)", "And(s0[0][0] >= 0, el0)"),
])
def test_a_claim_reads_in_internal_names(surface, internal):
    assert to_internal(surface, NAMED, "--safety") == internal


@pytest.mark.parametrize("surface, why", [
    ("(>= x 0)", "interface variable 0's latched value"),
    ("(>= s0 0)", r"positional names are `\(X @intf.0\)` for `s0`"),
    ("(= el0 1)", "`@extl.0` for `el0`"),
    ("(X (+ x 1))", r"`X` applies to a variable: `\(X v\)`"),
    ("X(x+1)", r"`X` applies to a variable: `X\(v\)`"),
    ("(>= (X @intf.5) 0)", r"the module has 2 interface variable\(s\)"),
    ("(X y)", "`y` is not a variable"),
    # A name like any other, which `NAMED` does not give.
    ("(X s)", "`s` is not a variable"),
    ("X(e)", "`e` is not a variable"),
    ("(>= @foo 1)", "`@foo` is not a positional name"),
    ("(>= (X x) #z1)", r"cannot read .*: no SMT-LIB token starts at `#z1"),
])
def test_a_claim_that_names_nothing_is_refused(surface, why):
    with pytest.raises(ClaimError, match=r"^--safety: .*" + why):
        to_internal(surface, NAMED, "--safety")


def test_s_e_and_el_are_names_like_any_other():
    names = Names(("s", None), ("el",))
    assert to_internal("(and (>= (X s) 0) el (X el))", names, "--safety") == \
        "(and (>= s0 0) el0 e0)"


def test_an_operator_is_never_read_as_a_variable():
    names = Names(("and", None), ())
    assert to_internal("(and (X and) (X @intf.1))", names, "--safety") == \
        "(and s0 s1)"


@pytest.mark.parametrize("internal, named, positional", [
    ("(and (>= s0 0) (<= s1 el0) e0)",
     "(and (>= (X x) 0) (<= (X @intf.1) u) (X u))",
     "(and (>= (X @intf.0) 0) (<= (X @intf.1) @extl.0) (X @extl.0))"),
    ("s0[0][0] >= 0 and el0[0][0] == 1",
     "X(x)[0][0] >= 0 and u[0][0] == 1",
     "X(@intf.0)[0][0] >= 0 and @extl.0[0][0] == 1"),
])
def test_named_and_positional_claims_read_alike(internal, named, positional):
    assert to_internal(named, NAMED, "rt") == internal
    assert to_internal(positional, POSITIONAL, "rt") == internal


@pytest.mark.parametrize("bad, why", [
    (("X",), "cannot name"),
    (("None",), "cannot name"),
    (("@a",), "cannot name"),
    (("a b",), "cannot name"),
    (("2x",), "cannot name"),
    (("xä",), "cannot name"),
    # The Python DSL would read `u-1` alone as `u - 1`, and `a.b` as an
    # attribute.
    (("u-1",), "cannot name"),
    (("sensor.ok",), "cannot name"),
    (("x", "x"), "two variables are named `x`"),
])
def test_a_name_a_claim_could_not_use_is_refused(bad, why):
    with pytest.raises(ClaimError, match=why):
        Names(bad, ())


def test_a_named_python_module_carries_its_names():
    problem = load(FIXTURES / "twobit_named.py")
    assert problem.names == Names(("lo", "hi"), ("enable",))
    assert load(FIXTURES / "twobit_lia.py").names == Names((None, None), (None,))


def test_a_claim_in_names_is_the_claim_by_position(tmp_path):
    """The names are spelling only: the project is byte for byte the one
    the positional claim generates."""
    named = reactor(str(FIXTURES / "twobit_named.py"),
                   "--buchi", "(and (not (X lo)) (not (X hi)))",
                   "--extl-assume", "(or (X enable) enable)",
                   "--invariant", "true",
                   "--cert-file", str(tmp_path / "named.lean"))
    positional = reactor(str(FIXTURES / "twobit_lia.py"),
                        "--buchi", "(and (not (X @intf.0)) (not (X @intf.1)))",
                        "--extl-assume", "(or (X @extl.0) @extl.0)",
                        "--invariant", "true",
                        "--cert-file", str(tmp_path / "positional.lean"))
    assert named.returncode == 0, named.stderr
    assert positional.returncode == 0, positional.stderr
    assert (tmp_path / "named.lean").read_bytes() == \
        (tmp_path / "positional.lean").read_bytes()
    assert ".. --buchi, in internal names: (and (not s0) (not s1))" in named.stdout
    assert ".. --extl-assume, in internal names: (or e0 el0)" in named.stdout


def test_each_block_can_have_its_own_assumption(tmp_path):
    """`--extl-assume-init` is `init_pre` alone, `--extl-assume-update`
    `update_pre` alone; a block given none assumes `True`."""
    cert = tmp_path / "C.lean"
    r = reactor(str(FIXTURES / "twobit_named.py"),
                "--extl-assume-init", "(X enable)",
                "--extl-assume-update", "(not enable)",
                "--cert-file", str(cert))
    assert r.returncode == 0, r.stderr
    text = cert.read_text()
    init = next(ln for ln in text.splitlines() if ln.startswith("def init_pre"))
    update = next(ln for ln in text.splitlines() if ln.startswith("def update_pre"))
    assert init.endswith("fun e => (e.2 0 0)"), init
    assert update.endswith("fun e => ¬ ((e.1 0 0))"), update
    r = reactor(str(FIXTURES / "twobit_named.py"),
                "--extl-assume-update", "(not enable)",
                "--cert-file", str(cert))
    assert r.returncode == 0, r.stderr
    assert "Prop := True" in next(ln for ln in cert.read_text().splitlines()
                                  if ln.startswith("def init_pre"))


def test_a_bad_claim_or_name_is_an_error_line(tmp_path):
    for args in (
        (str(FIXTURES / "twobit_lia.py"), "--buchi", "(not s0)"),
        (str(FIXTURES / "twobit_lia.py"), "--buchi", "(not s)"),
        (str(FIXTURES / "twobit_lia.py"), "--buchi", "Not(s)"),
        (str(FIXTURES / "twobit_named.py"), "--buchi", "(not lo)"),
        (str(FIXTURES / "twobit_named.py"), "-d", "stray", "--buchi", "true"),
    ):
        r = reactor(*args, "-o", str(tmp_path))
        assert r.returncode != 0, args
        assert "Traceback" not in r.stderr, r.stderr
        assert "error:" in r.stderr, r.stderr
