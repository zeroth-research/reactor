"""The names the generated Lean project is made of, in one place.

Codegen writes the project's files and modules under these names, and the
rest of the pipeline refers to them: the lake build target and its `sorry`
filter, among others. Each is defined here once, so a reference cannot
drift from what was written. A leaf: it imports nothing from the package,
so anything can use it. The templates under `templates/project/` spell the
same names, and `tests/test_lean_names.py` holds the two together.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    """Where one route puts an encoding and what Lean calls it.

    `base` is the name of the row with no suffix -- the functional encoding
    -- and every other row hangs off it. In the project the files live in
    their own `System/` directory and are named by suffix alone; a
    `--cert-file` writes them next to whatever else is in the output
    directory, so there the names carry `base` too (`flat`).
    """

    base: str
    prefix: str = ""            # Lean module prefix, e.g. "System."
    flat: bool = False          # file names carry `base`
    directory: Path = Path()    # only `path` uses it

    def stem(self, suffix: str) -> str:
        return f"{self.base}{suffix}" if self.flat else (suffix or self.base)

    def path(self, suffix: str) -> Path:
        return self.directory / f"{self.stem(suffix)}.lean"

    def lean_module(self, suffix: str) -> str:
        return f"{self.prefix}{self.stem(suffix)}"


# The project's own layout, also the one `generate_root` imports through.
SYSTEM_LAYOUT = Layout(base="System", prefix="System.")


# The certificate's library: the `Certificate/` directory and the lean_lib
# that globs it, so every file in it is built.
CERT_LIB = "Certificate"
DATA = "Data"                   # the predicates (`Data.lean.j2`)
MODULE = "Module"               # `RM` and `lts`, fixed text (`Module.lean.j2`)
PROOFS = "Proofs"               # the obligations' proofs (`Proofs.lean.j2`)
CERTIFICATE = "Certificate"     # the certificate, fixed text (`Certificate.lean.j2`)


# The linters every generated Lean file turns off, after its imports. Each
# proof is one tactic cascade for every goal shape, so on any one goal some
# of its steps do nothing and some of its simp lemmas go unused; and the
# encodings' binders are positional, used or not. Those five linters said
# so 1063 times over the test suite's certificates, which buried the one
# warning a build is read for: `declaration uses 'sorry'`.
LINTERS_OFF = "\n".join(
    f"set_option linter.{name} false"
    for name in (
        "unusedVariables", "unusedSimpArgs", "unusedTactic",
        "unreachableTactic", "unnecessarySeqFocus",
    )
)


def rm_def(extl_type: str, ctrl_type: str, noncomputable: bool = False) -> str:
    """`RM`, the module as a `ReactiveTS` over the functional
    encoding's `init`/`update` and the certificate's preconditions, with
    its types spelled out: for a proof about the module that prints its own
    in its own namespace. The certificate's `Module.lean` defines the same
    one with its types left to Lean, so that its text names none of the
    module's."""
    return "\n".join([
        f"{'noncomputable ' if noncomputable else ''}def RM : ReactiveTS "
        f"({extl_type}) ({ctrl_type}) := {{",
        "    init := fun e => init e.2",
        "    update := fun x e => update x e.1 e.2",
        "    init_pre := init_pre",
        "    update_pre := update_pre",
        "}",
    ])


# The library's root file, which imports the certificate: the one
# certificate, or, of a project of several claims, each claim's.
CERT_ROOT = f"{CERT_LIB}.lean"


def cert_lib(claim: "str | None" = None) -> str:
    """The Lean module the certificate's files are under: the library, or,
    for the claim `claim` of a project of several, the claim's own
    directory in it."""
    return f"{CERT_LIB}.{claim}" if claim else CERT_LIB


def cert_file(stem: str, claim: "str | None" = None) -> str:
    """The certificate library's file `stem`, relative to the project; of
    the claim `claim`, in a project of several."""
    return f"{cert_lib(claim).replace('.', '/')}/{stem}.lean"


# The claims of a project of several (`reactor --claims`), at its root: the
# claims file `reactor` read, each claim stated whole (a top-level `pre`
# put in each claim that gives none), so the project says what each of its
# certificates is a certificate of. A project of one certificate has none.
CLAIMS_FILE = "claims.json"


def claims_in(project_dir: Path) -> tuple[str, ...]:
    """The names of the claims the project at `project_dir` carries, when
    it carries several (`reactor --claims`), sorted: each has its
    certificate in its own directory of the certificate library. None for
    a project of one certificate."""
    path = project_dir / CLAIMS_FILE
    if not path.is_file():
        return ()
    return tuple(sorted(json.loads(path.read_text())["claims"]))
