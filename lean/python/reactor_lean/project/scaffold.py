"""The project on disk, written by `create_project`: its directories, the
lakefile (which requires the Lean libraries from ReactLib) and
toolchain, the module's encodings (`ENCODINGS`), and the certificate's
files, which it is handed as text (`proof.render.certificate_files`) and
writes as they are.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from reactor import Module

from ..codegen.context import LeanContext
from ..codegen.encodings import ModuleToLean4
from ..codegen.terms import lean_imports
from ..core.encodings import ENCODING_NAMES, FUNCTIONAL, MODULE
from ..core.errors import Refused
from .names import CERT_ROOT, LINTERS_OFF, SYSTEM_LAYOUT, Layout
from .templates import render
from .lake_cache import lake_cache, use_lake_cache
from .lakefile import (LEAN_TOOLCHAIN, LakefileParts, generate_lakefile,
                       project_requires)
from .main_lean import generate_main_lean

if TYPE_CHECKING:
    from ..inputs import SourceText


# ══════════════════════════════════════════════════════════════════════════
# The emitted encodings
#
# One row per Lean file `ModuleToLean4` prints, and one writer for all of
# them. Both routes that emit encodings -- the project (`create_project`)
# and the standalone `--cert-file` -- walk this same table, so the header,
# the imports and the producer agree across the two by construction rather
# than by inspection. They differ only in how a row becomes a path and a
# Lean module name, which is what `Layout` supplies.
#
# Row order is emission order only: each producer prints its definitions
# and the theorems about them in one call, so no row reads state another
# left behind. Rows are coupled by Lean names -- `ScalarRel` rewrites by
# `Scalar`'s `init_scalar_eq`, every row quotes the base's `init`/`update`
# -- and `Encoding.needs`, which becomes each file's imports, records that.
#
# A run writes the rows `--encodings` selects (`selected_encodings`): the
# functional one always, and every row a selected one needs.
# ══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Encoding:
    """One Lean file: what names it, what it says, what it needs, who prints it."""

    name: str                   # what `--encodings` calls it (`core.encodings`)
    suffix: str                 # appended to the layout's base; "" is the base
    title: str                  # header comment, "<title> of reactive module `X`"
    core: tuple[str, ...]       # the `Relational` modules it is written against
    needs: tuple[str, ...]      # suffixes of the sibling encodings it imports
    producer: Callable[[ModuleToLean4], str]    # prints it
    cert_file: bool = True      # also written by the `--cert-file` route
    # Written for a module of several atoms too; the rest are written over
    # the module's one atom (`LeanContext.atom`).
    composes_atoms: bool = False


ENCODINGS: tuple[Encoding, ...] = (
    # The functional encoding is the base every other row imports. The
    # `--cert-file` route gets its own copy inlined into the standalone
    # certificate by `generate_standalone_cert_lean`, so it is not written
    # again there.
    Encoding(FUNCTIONAL, "", "Functional encoding", ("Relational.Mat",), (),
             ModuleToLean4.to_lean_functional, cert_file=False,
             composes_atoms=True),
    # The module as a `Relational.Module` whose rounds are the functional
    # encoding's.
    Encoding(MODULE, "Module", "Module encoding",
             ("Relational.Semantics", "Relational.ReactiveTS"), ("",),
             ModuleToLean4.to_lean_module, composes_atoms=True),
    Encoding("relational", "Rel", "Matrix-domain relational encoding",
             ("Relational.Basic",), ("",), ModuleToLean4.to_lean_mat_rel),
    Encoding("scalar", "Scalar", "Scalar encoding", ("Relational.Basic",), ("",),
             ModuleToLean4.to_lean_scalar),
    Encoding("scalar-relational", "ScalarRel", "Scalar-relational encoding",
             ("Relational.Basic",), ("Scalar",), ModuleToLean4.to_lean_rel),
)


def selected_encodings(
    ctx: LeanContext, names: Iterable[str] = ENCODING_NAMES
) -> tuple[Encoding, ...]:
    """The rows `names` selects, in table order: with the functional one,
    which the certificate and every other row are stated over, and each row
    a selected one imports.

    Refused when the module has no form in one of them, before anything is
    written: a module of several atoms is written only in the encodings
    that compose atoms (`Encoding.composes_atoms`): the functional one and
    the module one.
    """
    names = tuple(names)
    by_name = {e.name: e for e in ENCODINGS}
    by_suffix = {e.suffix: e for e in ENCODINGS}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise Refused(
            f"no encoding {', '.join(map(repr, unknown))}: the encodings are "
            f"{', '.join(ENCODING_NAMES)}", flag="--encodings")
    want: set[str] = set()
    todo = [FUNCTIONAL, *names]
    while todo:
        name = todo.pop()
        if name not in want:
            want.add(name)
            todo += [by_suffix[s].name for s in by_name[name].needs]
    rows = tuple(e for e in ENCODINGS if e.name in want)
    if len(ctx.atoms) != 1:
        cannot = [e.name for e in rows if not e.composes_atoms]
        if cannot:
            can = [e.name for e in ENCODINGS if e.composes_atoms]
            raise Refused(
                f"the module has {len(ctx.atoms)} atoms, and only its "
                f"{' and '.join(can)} encodings compose atoms: it has no "
                f"{', '.join(cannot)} encoding. Select those alone "
                f"(`--encodings {','.join(can)}`)", flag="--encodings")
    return rows


def write_encoding(
    enc: Encoding, m2l: "ModuleToLean4", layout: Layout, module_name: str
) -> Path:
    """Print one encoding and write it where `layout` says it goes."""
    imports = ([*enc.core, *lean_imports(m2l.ctx)]
               + [layout.lean_module(s) for s in enc.needs])
    path = layout.path(enc.suffix)
    path.write_text(
        f"/- {enc.title} of reactive module `{module_name}` -/\n"
        + "".join(f"import {i}\n" for i in imports)
        + f"\n{LINTERS_OFF}\n\n{enc.producer(m2l)}\n"
    )
    return path


def generate_root(encodings: Iterable[Encoding] = ENCODINGS) -> str:
    """Root module file that imports the `System.*` encodings the project
    has, `encodings`.

    The import list is the encoding table, so a row added there reaches the
    root without a second edit.
    """
    return render(
        "project/Root.lean.j2",
        imports=[SYSTEM_LAYOUT.lean_module(e.suffix) for e in encodings],
    )


def write_files(project_dir: Path, files: Mapping[str, str]) -> None:
    """Write whole files by project-relative path, each directory made."""
    for rel, text in files.items():
        path = project_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"Wrote {path}")


def write_lakefile(project_dir: Path, project_name: str, *,
                   executable: bool, parts: LakefileParts) -> Path:
    """The project's `lakefile.toml`, with what a caller adds (`parts`).

    `create_project` writes it; a caller can write it again with other
    `parts` for a project already generated. With `$REACTOR_LAKE_CACHE`
    set, the project's manifest is written with it, for the same requires
    (`lake_cache`).
    """
    cache = lake_cache()
    path = project_dir / "lakefile.toml"
    path.write_text(
        generate_lakefile(project_name, executable=executable, parts=parts))
    print(f"Wrote {path}")
    if cache is not None and use_lake_cache(
            project_dir, project_requires(parts), name=project_name,
            cache=cache):
        print(f"Wrote {project_dir / 'lake-manifest.json'}, "
              f"its packages {cache / 'packages'}")
    return path


def create_project(
    output_dir: Path,
    module: Module,
    project_name: str = "Certificate",
    executable: bool = False,
    *,
    certificate: Mapping[str, str],
    source: "SourceText | None" = None,
    lakefile: LakefileParts | None = None,
    remove: Iterable[str] = (),
    ctx: "LeanContext | None" = None,
    encodings: Iterable[str] = ENCODING_NAMES,
) -> Path:
    """
    Create a full Lean4 project.

    Args:
        `output_dir`:      Where to create the project folder.
        `project_name`:    Optional name of the Lean package / library.
        `executable`:      If True, generate Main.lean and add [[lean_exe]] to lakefile.
        `certificate`:     The certificate's files by project-relative path,
                           as `proof.render.certificate_files` renders them.
        `source`:          The input the module was read from, written to
                           `dbg/system<suffix>` as a debug artifact.
        `lakefile`:        What a caller adds to the lakefile, declared as
                           data: the lakefile is written here and not
                           amended afterwards.
        `remove`:          Project-relative files an earlier run in the same
                           `-o` may have left where a lean_lib globs; they
                           are deleted before anything is written there.
        `ctx`:             A `LeanContext` this run already built, so the
                           discovery pass runs once rather than once here
                           and again for every file rewritten later.
        `encodings`:       The names of the encodings the project carries
                           (`selected_encodings`); refused, before anything
                           is written, when the module has no form in one.
    """
    if ctx is None:
        ctx = LeanContext(module)
    rows = selected_encodings(ctx, encodings)

    project_dir = output_dir / project_name
    src_dir = project_dir / "System"
    dbg_dir = project_dir / "dbg"

    # Create directory structure
    src_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created project directory: `{project_dir}`")

    # Debug artifacts: module representation and the input it was read from
    dbg_dir.mkdir(parents=True, exist_ok=True)
    (dbg_dir / "system.txt").write_text(str(module))
    print("Wrote system.txt")
    if source is not None:
        copy = f"system{source.suffix}"
        (dbg_dir / copy).write_text(source.text)
        print(f"Wrote {copy}")

    # Render and write project-level files from templates
    write_lakefile(project_dir, project_name, executable=executable,
                   parts=lakefile or LakefileParts())

    toolchain = project_dir / "lean-toolchain"
    toolchain.write_text(
        render("project/lean-toolchain.j2", lean_toolchain=LEAN_TOOLCHAIN)
    )
    print(f"Wrote {toolchain}")

    # The certificate library's root imports the certificate. A caller
    # whose `certificate` is several claims' hands over its own root, which
    # imports each (`proof.render.claims_files`).
    if CERT_ROOT not in certificate:
        (project_dir / CERT_ROOT).write_text(render("project/Certificate.lean.j2"))

    # The `Certificate` lean_lib globs its submodules, so every file in
    # `Certificate/` is built -- including one this run did not write. A file
    # a caller writes there is written *after* this, so anything already
    # there is a copy an earlier run left in the same `-o`: it is about a
    # different module, and lake would build it against this run's `System/`.
    # The caller names those files in `remove`.
    for rel in remove:
        (project_dir / rel).unlink(missing_ok=True)

    # ----------------------------------------------------------
    # Generate reactive module (init and update)
    # ----------------------------------------------------------
    m2l = ModuleToLean4(ctx)

    root_lean = project_dir / "System.lean"
    root_lean.write_text(generate_root(rows))
    print(f"Wrote root module {root_lean}")

    # Every encoding the project carries, in table order. One it does not
    # carry is removed: a copy an earlier run in the same `-o` wrote is of
    # another module, or of this one when nothing reads it any more.
    layout = replace(SYSTEM_LAYOUT, directory=src_dir)
    for enc in ENCODINGS:
        if enc in rows:
            print(f"++ Generated {write_encoding(enc, m2l, layout, project_name)} ++")
        else:
            layout.path(enc.suffix).unlink(missing_ok=True)

    # The certificate: its definitions, and the proofs it was handed.
    write_files(project_dir, certificate)

    # ----------------------------------------------------------
    # Generate Main.lean for executable
    # ----------------------------------------------------------
    if executable:
        main_lean = project_dir / "Main.lean"
        main_lean.write_text(generate_main_lean(module))
        print(f"Wrote {main_lean}")

    print()
    print(f"DONE: Project created at: {project_dir}")
    return project_dir
