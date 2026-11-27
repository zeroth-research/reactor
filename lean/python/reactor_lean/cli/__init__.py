"""`uv run reactor`: a reactive module in, a Lean 4 certificate project out.

`main` runs the stages in order: `parse_args` reads the command line
(`args`); `parse.load` reads the module, and `claim_from_flags` what is
to be proved of it; `codegen.context.lean_context` checks that the module
has a Lean form, and `proof.render.lean_certificate` renders the
certificate; `generate` writes the project, or `standalone` the
certificate file asked for and the encodings beside it. Each stage
refuses what it cannot carry out (`Refused`), and `main` prints that as
one `error:` line.

The certificate states its obligations and proves each by `sorry`: the
proofs are a prover's to write, into `Certificate/Proofs.lean`, which
nothing else in the project depends on but the certificate's `exact`s.

How to write a module file and a claim, and what the run writes, is in
the package's README; `reactor --help` lists the flags.
"""

from __future__ import annotations

import re
from pathlib import Path

from .. import parse
from ..codegen.context import LeanContext, lean_context
from ..codegen.encodings import ModuleToLean4
from ..errors import Refused
from ..parse import Certificate, Claim
from ..project.lake_cache import Packages, project_packages
from ..project.main_lean import check_runnable
from ..project.scaffold import ENCODINGS, Layout, create_project, write_encoding
from ..proof.render import (
    LeanCertificate,
    certificate_files,
    generate_standalone_cert_lean,
    lean_certificate,
)
from .args import Settings, parse_args

__all__ = ["Settings", "main", "parse_args"]


def main():
    settings = parse_args()
    # What the module file's own code raises is not a refusal, and keeps
    # its traceback.
    try:
        # `$REACTLIB` is a checkout the project's lakefile will require, and
        # `$REACTOR_LAKE_CACHE` the packages it will build against, holding
        # what the lakefile requires from git at its revision: a bad one is
        # refused here, before any of the project is written.
        packages = None if settings.cert_file else project_packages()
        problem = parse.load(settings.module_file, settings.module_def)
        module = problem.module
        print(module)
        claim, given = claim_from_flags(settings, problem.names)
        ctx = lean_context(module)
        if settings.executable:
            check_runnable(ctx)
        lean_cert = lean_certificate(module, claim, given)
    except Refused as e:
        raise SystemExit(f"error: {e}") from e

    if settings.cert_file:
        standalone(settings.cert_file, ctx, lean_cert)
        return

    project_dir = generate(settings, ctx, lean_cert, problem.source, packages)
    print(f"\nProject ready at: {project_dir}")


# ══════════════════════════════════════════════════════════════════════
# What is to be proved of the module
# ══════════════════════════════════════════════════════════════════════


def claim_from_flags(
    settings: Settings, names: "parse.Names",
) -> "tuple[Claim | None, Certificate]":
    """What the flags ask to be proved, and what of its certificate they
    supply. No claim when no predicate flag was passed.

    The flags are in the module's own terms (`parse.names`); the claim
    is in the internal names every later stage reads, and each flag is
    printed in them once, since that is how the logs and
    any refusal will spell it."""
    if not (settings.prp or settings.extl_assume or settings.extl_assume_init
            or settings.extl_assume_update or settings.invariant
            or settings.ranking):
        return None, Certificate()
    prp_flag = "--safety" if settings.is_safety else "--buchi"

    def internal(text: "str | None", flag: str) -> "str | None":
        if not text:
            return None
        spelled = parse.to_internal(text, names, flag)
        print(f".. {flag}, in internal names: {spelled}")
        return spelled

    prp = internal(settings.prp, prp_flag)
    # `--extl-assume` is both blocks' assumption; it excludes the other two.
    both = internal(settings.extl_assume, "--extl-assume")
    init = internal(settings.extl_assume_init, "--extl-assume-init") or both
    update = (internal(settings.extl_assume_update, "--extl-assume-update")
              or both)
    claim = Claim(prp=prp, kind=settings.kind, init_assume=init,
                  update_assume=update)
    return claim, Certificate(internal(settings.invariant, "--invariant"),
                              internal(settings.ranking, "--ranking"))


# ══════════════════════════════════════════════════════════════════════
# What the run writes: the project, or a standalone certificate; both
# prove the obligations by `sorry`
# ══════════════════════════════════════════════════════════════════════


def standalone(cert_file: str, ctx: LeanContext,
               lean_cert: LeanCertificate) -> None:
    """`--cert-file`: a self-contained certificate and its sibling encodings.

    No project: the predicates are the ones supplied. The encodings import
    the certificate by its Lake module name, which is its path from the
    lakefile, a part to each directory and the file's stem; so a path that
    gives it none (`my-cert.lean`, `My.Cert.lean`, `MyCert` with no
    `.lean`) is refused before anything is written.
    """
    out = Path(cert_file)
    if out.suffix != ".lean":
        raise SystemExit(
            f"error: --cert-file: {out} is no `.lean` file, and Lake reads "
            "the module the encodings beside it import only from one"
        )
    parts = (*lake_module_path(out.parent), out.stem)
    # A part is checked as it stands: a dot in one would be read as a
    # second part, which Lake would look for one directory down.
    bad = next((p for p in parts if not _LEAN_NAME.fullmatch(p)), None)
    if bad is not None:
        raise SystemExit(
            f"error: --cert-file: the encodings beside it would import it by "
            f"its path `{'/'.join(parts)}`, whose part `{bad}` is no Lean "
            "module name: a part is letters, digits and `_`, not beginning "
            "with a digit"
        )
    layout = Layout(base=out.stem, prefix="".join(f"{p}." for p in parts[:-1]),
                    flat=True, directory=out.parent)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(generate_standalone_cert_lean(ctx, lean_cert))
        print(f"Wrote standalone certificate: {out}")
        # The same encoding table the project walks, so these files and
        # the ones in a generated project carry the same headers and the
        # same imports. The functional encoding is already inlined in the
        # standalone certificate above, which is the base they import.
        m2l = ModuleToLean4(ctx)
        for enc in ENCODINGS:
            if enc.cert_file:
                path = write_encoding(enc, m2l, layout, out.stem)
                print(f"Wrote {enc.title.lower()}: {path}")
    # What cannot be written is the flag's; a refusal of the module reads
    # as it does without it.
    except Refused as e:
        raise SystemExit(f"error: {e}") from e
    except OSError as e:
        raise SystemExit(f"error: --cert-file: {e}") from e


# One part of a Lean module name, as a file or directory name gives it.
_LEAN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def lake_module_path(directory: Path) -> tuple[str, ...]:
    """The parts Lake prefixes the module of a file in `directory` with:
    the directories from the nearest one above that has a lakefile, so
    `("Certs",)` in `tests/lean/Certs/` under `tests/lean/lakefile.toml`,
    and `()` when no directory above has one."""
    directory = directory.resolve()
    for root in (directory, *directory.parents):
        if any((root / f).is_file() for f in ("lakefile.lean", "lakefile.toml")):
            return directory.relative_to(root).parts
    return ()


def generate(settings: Settings, ctx: LeanContext,
             lean_cert: LeanCertificate, source: str,
             packages: Packages) -> Path:
    """The Lean project, with the certificate as it stands; `source` is
    the input's text, which the project keeps in `dbg/`, and `packages`
    what its lakefile requires."""
    print(".. Generating lean code")
    certificate = certificate_files(ctx, lean_cert)
    try:
        return create_project(
            output_dir=settings.output_dir,
            ctx=ctx,
            project_name=settings.project_name,
            executable=settings.executable,
            certificate=certificate,
            source=source,
            packages=packages,
        )
    except (Refused, OSError) as e:
        raise SystemExit(f"error: {e}") from e
