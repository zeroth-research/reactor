"""The Lean project `create_project` writes: its lakefile, which requires
Cslib and ReactLib, the Lake package cache it builds against, its root modules
and the files it is handed."""

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from reactor.lean.project.lake_cache import (
    LAKE_CACHE_ENV,
    cached_manifest,
    lake_cache,
    lakefile_requires,
)
from reactor.lean import theory_file
from reactor.lean.project.scaffold import (
    LIBS,
    REACTLIB_ENV,
    THEORY_FILE,
    create_project,
    generate_lakefile,
    reactlib_checkout,
    write_lakefile,
)
from reactor.lean.project.templates import TEMPLATES_DIR, render

# The requires of the lakefile every project is written with, as its
# template has them, ReactLib from git (`$REACTLIB` unset), and the revisions
# of Cslib and ReactLib among them.
with pytest.MonkeyPatch.context() as env:
    env.delenv(REACTLIB_ENV, raising=False)
    REQUIRES = lakefile_requires(generate_lakefile("P"))
CSLIB_REV = next(r["rev"] for r in REQUIRES if r["name"] == "cslib")
REACTLIB_REV = next(r["rev"] for r in REQUIRES if r["name"] == "ReactLib")
TOOLCHAIN = render("lean-toolchain.j2")

FILES = {
    "System/System.lean": "def answer : Nat := 42\n",
    "System/Enc/Rel.lean": "import System.System\n",
    "Certificate/Certificate.lean": "import System\n",
    "dbg/system.txt": "the module\n",
}


@pytest.fixture(autouse=True)
def no_cache(request, monkeypatch):
    """Only the tests that build with `lake` (`slow`) build against the
    cache and the ReactLib checkout `just` points at; the others set up the
    ones they need."""
    if request.node.get_closest_marker("slow") is None:
        monkeypatch.delenv(LAKE_CACHE_ENV, raising=False)
        monkeypatch.delenv(REACTLIB_ENV, raising=False)


def _checkout(root: Path) -> Path:
    """A ReactLib checkout at `root`: its package `ReactLib`, a lakefile."""
    (root / "ReactLib").mkdir(parents=True)
    (root / "ReactLib" / "lakefile.toml").write_text('name = "ReactLib"\n')
    return root


# ══════════════════════════════════════════════════════════════════════
#  The templates
# ══════════════════════════════════════════════════════════════════════

def test_the_templates_hold_no_lean_sources():
    """No Lean source belongs here: a `.lean` among the templates would be
    read by nothing."""
    stray = sorted(str(p.relative_to(TEMPLATES_DIR))
                   for p in TEMPLATES_DIR.rglob("*.lean"))
    assert not stray, (
        f"these are read by nothing, so editing them has no effect: {stray}"
    )


def test_every_project_template_is_rendered():
    """A `.j2` that no `render()` call names drifts from the code that prints it."""
    project_pkg = TEMPLATES_DIR.parent
    src = "\n".join(p.read_text() for p in project_pkg.rglob("*.py"))
    unused = sorted(
        rel
        for p in TEMPLATES_DIR.rglob("*.j2")
        if f'"{(rel := p.relative_to(TEMPLATES_DIR).as_posix())}"' not in src
    )
    assert not unused, f"these templates are rendered by nothing: {unused}"


# ══════════════════════════════════════════════════════════════════════
#  The lakefile: the libraries, and Cslib and ReactLib required
# ══════════════════════════════════════════════════════════════════════

def test_the_toolchain_is_the_one_cslib_is_built_with():
    """A project and the Cslib it requires, which ReactLib requires too, are
    built by one Lean: the two templates agree."""
    assert TOOLCHAIN.strip().endswith(f":{CSLIB_REV}")


def test_the_lakefile_builds_every_library_by_default():
    """The libraries its template spells are the ones the project's files
    are checked against, and given root modules for."""
    lakefile = tomllib.loads(generate_lakefile("P"))
    assert lakefile["name"] == "P"
    assert [lib["name"] for lib in lakefile["lean_lib"]] == list(LIBS)
    assert lakefile["defaultTargets"] == list(LIBS)


def test_the_lakefile_requires_cslib_and_reactlib_from_git():
    """ReactLib's package `ReactLib`, in its directory of the repository, at
    a commit rather than a branch, so that a project cannot drift from the
    generator that wrote it."""
    assert REQUIRES == (
        {"name": "cslib", "scope": "leanprover", "rev": CSLIB_REV},
        {"name": "ReactLib", "git": "git@github.com:zeroth-research/ReactLib.git",
         "rev": REACTLIB_REV, "subDir": "ReactLib"},
    )
    assert re.fullmatch("[0-9a-f]{40}", REACTLIB_REV)


def test_reactlib_is_required_by_path_from_the_checkout_reactlib(
        monkeypatch, tmp_path):
    checkout = _checkout(tmp_path / "RL").resolve()
    monkeypatch.setenv(REACTLIB_ENV, str(checkout))
    assert reactlib_checkout() == checkout
    assert lakefile_requires(generate_lakefile("P")) == (
        {"name": "cslib", "scope": "leanprover", "rev": CSLIB_REV},
        {"name": "ReactLib", "path": str(checkout / "ReactLib")},
    )


def test_a_reactlib_that_is_no_checkout_is_refused_before_the_project(
        monkeypatch, tmp_path):
    """As when it names the package's directory rather than the
    repository's: the lakefile would point at nothing, and lake would say
    so only when it is asked to build, long after the project was
    written."""
    package = _checkout(tmp_path / "RL") / "ReactLib"
    monkeypatch.setenv(REACTLIB_ENV, str(package))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="is not a ReactLib checkout"):
        create_project(out, "P", FILES)
    assert not out.exists()


# ══════════════════════════════════════════════════════════════════════
#  The project's files, and the root module of each library
# ══════════════════════════════════════════════════════════════════════

def test_the_project_has_its_files_as_given(tmp_path):
    project = create_project(tmp_path, "P", FILES)
    assert project == tmp_path / "P"
    for rel, text in FILES.items():
        assert (project / rel).read_text() == text
    assert (project / "lean-toolchain").read_text() == TOOLCHAIN
    assert (project / "lakefile.toml").read_text() == generate_lakefile("P")


def test_the_project_has_the_file_of_the_operations(tmp_path):
    project = create_project(tmp_path, "P", FILES)
    assert THEORY_FILE == "Reactor/Theory.lean"
    assert (project / THEORY_FILE).read_text() == theory_file()


def test_each_root_imports_the_modules_of_its_library_in_order(tmp_path):
    """`Reactor` imports the file of the operations first."""
    project = create_project(tmp_path, "P", FILES)
    assert (project / "Reactor.lean").read_text() == "import Reactor.Theory\n"
    assert (project / "System.lean").read_text() == (
        "import System.System\nimport System.Enc.Rel\n")
    assert (project / "Certificate.lean").read_text() == (
        "import Certificate.Certificate\n")


def test_a_library_handed_no_file_has_an_empty_root(tmp_path):
    project = create_project(tmp_path, "P", {"System/System.lean": ""})
    assert (project / "Certificate.lean").read_text() == ""


def test_the_project_can_be_written_again(tmp_path):
    create_project(tmp_path, "P", FILES)
    project = create_project(tmp_path, "P", {"System/Other.lean": "x\n"})
    assert (project / "System.lean").read_text() == "import System.Other\n"


@pytest.mark.parametrize("rel", [
    "Main.lean", "Other/X.lean", "../X.lean", "/tmp/X.lean", "System/../../X",
    "lakefile.toml", "lean-toolchain", "lake-manifest.json", "System.lean",
    "./Certificate.lean", "Reactor.lean", "Reactor/Theory.lean",
])
def test_a_file_the_project_cannot_be_written_with_is_refused_before_it(
        tmp_path, rel):
    """One outside the project, one the project writes itself, or a Lean
    file in no library, which `lake build` would not check."""
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=re.escape(rel)):
        create_project(out, "P", {**FILES, rel: ""})
    assert not out.exists()


# ══════════════════════════════════════════════════════════════════════
#  The project builds against a Lake package cache, with $REACTOR_LAKE_CACHE
# ══════════════════════════════════════════════════════════════════════

def _git(name: str, rev: str, input_rev: str = "") -> dict:
    return {"type": "git", "name": name, "rev": rev,
            "inputRev": input_rev or rev, "inherited": False}


CACHED = (
    _git("cslib", "990e65a", CSLIB_REV),
    _git("ReactLib", REACTLIB_REV),
    {**_git("mathlib", "5ed2965", "v4.34.0"), "inherited": True},
    # The path package of the project the cache was made from.
    {"type": "path", "name": "Made", "dir": "../../elsewhere"},
)


def _cache(root: Path, packages=CACHED) -> Path:
    """A cache holding `packages`: by default the fixed packages, Mathlib
    (as Cslib requires it), and a path entry of the project it was made
    from."""
    (root / "packages").mkdir(parents=True)
    (root / "lake-manifest.json").write_text(json.dumps(
        {"version": "1.2.0", "name": "Made", "packagesDir": ".lake/packages",
         "packages": list(packages)}))
    return root


def test_no_cache_is_none_and_a_directory_that_is_no_cache_is_refused(
        monkeypatch, tmp_path):
    assert lake_cache() is None
    monkeypatch.setenv(LAKE_CACHE_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="no packages or lake-manifest.json"):
        lake_cache()
    _cache(tmp_path / "c")
    monkeypatch.setenv(LAKE_CACHE_ENV, str(tmp_path / "c"))
    assert lake_cache() == (tmp_path / "c").resolve()


@pytest.mark.parametrize("text", ["{\"packages\": [", "{}", "[]"],
                         ids=["truncated", "no_packages", "no_object"])
def test_a_manifest_that_is_none_is_refused(tmp_path, text):
    """A cache whose manifest cannot be read, cut short by an interrupted
    copy say, is refused as one that is no cache is."""
    cache = _cache(tmp_path / "c")
    (cache / "lake-manifest.json").write_text(text)
    with pytest.raises(ValueError, match="is not a Lake manifest"):
        cached_manifest(cache, REQUIRES, name="P", project=tmp_path)


def test_the_manifest_holds_the_cached_packages(tmp_path):
    """The cache's git packages, the transitive ones too, and not the path
    package of the project the cache was made from, which is that
    project's own."""
    cache = _cache(tmp_path / "c")
    m = cached_manifest(cache, REQUIRES, name="P", project=tmp_path / "P")
    assert m["name"] == "P" and m["version"] == "1.2.0"
    assert [e["name"] for e in m["packages"]] == ["cslib", "ReactLib", "mathlib"]


def test_reactlib_from_a_checkout_is_the_projects_own(monkeypatch, tmp_path):
    """Required by path, it is no package of the cache, which need not hold
    it: its manifest entry is made from the require."""
    cache = _cache(tmp_path / "c", [p for p in CACHED if p["name"] != "ReactLib"])
    checkout = _checkout(tmp_path / "RL").resolve()
    monkeypatch.setenv(REACTLIB_ENV, str(checkout))
    requires = lakefile_requires(generate_lakefile("P"))
    m = cached_manifest(cache, requires, name="P", project=tmp_path / "P")
    git = [e["name"] for e in m["packages"] if e["type"] == "git"]
    assert git == ["cslib", "mathlib"]
    dirs = {e["name"]: e["dir"] for e in m["packages"] if e["type"] == "path"}
    assert dirs == {"ReactLib": str(checkout / "ReactLib")}


def test_a_git_require_the_cache_does_not_hold_is_refused(tmp_path):
    cache = _cache(tmp_path / "c", CACHED[1:])
    with pytest.raises(ValueError, match="does not hold cslib"):
        cached_manifest(cache, REQUIRES, name="P", project=tmp_path)


def test_a_package_cached_at_another_revision_is_refused(tmp_path):
    """Lake would fetch the asked-for revision over the one every other
    project builds against."""
    cache = _cache(tmp_path / "c")
    newer = ({"name": "cslib", "scope": "leanprover", "rev": "v4.35.0"},)
    with pytest.raises(ValueError, match=f"holds cslib at {CSLIB_REV}"):
        cached_manifest(cache, newer, name="P", project=tmp_path)


def test_the_lakefile_written_with_a_cache_brings_the_manifest_and_packages(
        monkeypatch, tmp_path):
    """`write_lakefile` is where a project's lakefile is written, first or
    again, so whatever writes one builds against the cache."""
    cache = _cache(tmp_path / "c")
    monkeypatch.setenv(LAKE_CACHE_ENV, str(cache))
    project = tmp_path / "P"
    project.mkdir()
    for _ in range(2):              # and again, over the first
        write_lakefile(project, "P", generate_lakefile("P"), lake_cache(REQUIRES))
    link = project / ".lake" / "packages"
    assert link.is_symlink() and link.resolve() == (cache / "packages").resolve()
    manifest = json.loads((project / "lake-manifest.json").read_text())
    assert manifest["name"] == "P"


def test_a_project_with_packages_of_its_own_keeps_them(monkeypatch, tmp_path):
    """One an earlier run built without the cache: its packages are not
    the cache's to delete, and its manifest goes with them."""
    cache = _cache(tmp_path / "c")
    monkeypatch.setenv(LAKE_CACHE_ENV, str(cache))
    own = tmp_path / "P" / ".lake" / "packages" / "mathlib"
    own.mkdir(parents=True)
    (tmp_path / "P" / "lake-manifest.json").write_text("its own")
    write_lakefile(tmp_path / "P", "P", generate_lakefile("P"), lake_cache(REQUIRES))
    assert own.is_dir()
    assert (tmp_path / "P" / "lake-manifest.json").read_text() == "its own"


def test_a_bad_cache_is_refused_before_the_project(monkeypatch, tmp_path):
    monkeypatch.setenv(LAKE_CACHE_ENV, str(tmp_path))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="is not a Lake package cache"):
        create_project(out, "P", FILES)
    assert not out.exists()


def test_a_cache_without_the_required_revision_is_refused_before_the_project(
        monkeypatch, tmp_path):
    newer = _git("cslib", "1234567", "v4.35.0")
    monkeypatch.setenv(LAKE_CACHE_ENV, str(_cache(tmp_path / "c", (newer,))))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="holds cslib at v4.35.0"):
        create_project(out, "P", FILES)
    assert not out.exists()


# ══════════════════════════════════════════════════════════════════════
#  The project builds
# ══════════════════════════════════════════════════════════════════════

@pytest.mark.slow
@pytest.mark.usefixtures("lake")
def test_the_project_builds_against_cslib_and_reactlib(tmp_path):
    """Built against the cache `$REACTOR_LAKE_CACHE`, with ReactLib from the
    checkout `$REACTLIB` or the cache: the module imports both."""
    project = create_project(tmp_path, "P", {
        "System/System.lean": (
            "import Cslib.Init\nimport Relational.ReactiveTS\n\n"
            "def answer : Nat := 42\n"),
        "Certificate/Certificate.lean": (
            "import System\n\ntheorem answer_eq : answer = 42 := rfl\n"),
    })
    r = subprocess.run(["lake", "build"], cwd=project, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Built Certificate.Certificate" in r.stdout
