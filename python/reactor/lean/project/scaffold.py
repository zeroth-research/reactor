"""The project on disk, written by `create_project`: the lakefile (which
requires Cslib and ReactLib) and toolchain, the root module of each of its
libraries, the Lean file of the operations of all theories, and the
project's files, which it is handed as text and writes as they are.

The lakefile and the toolchain are the templates `lakefile.toml.j2` and
`lean-toolchain.j2` of `templates/`, static but for what is known
only when a project is written: the package's name, and the ReactLib
checkout `$REACTLIB`, if it is set.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from ...reactor import _lean
from .lake_cache import MANIFEST, lake_cache, lakefile_requires, use_lake_cache
from .templates import render

LAKEFILE = "lakefile.toml"
TOOLCHAIN = "lean-toolchain"

# The project's Lean libraries, each a `lean_lib` of the lakefile and one of
# its default targets: what every project has (`Reactor/`), the module
# (`System/`) and its certificate (`Certificate/`). A library's root module,
# `System.lean` say, imports every file of its directory. The lakefile's
# template spells them.
REACTOR_LIB = "Reactor"
SYSTEM_LIB = "System"
CERT_LIB = "Certificate"
LIBS = (REACTOR_LIB, SYSTEM_LIB, CERT_LIB)

# The Lean file of the operations of all theories (`reactor.lean.theory_file`),
# the module `Reactor.Theory`, which the Lean code of the sorts and the
# operations, and of the blocks, atoms and modules, uses: a file that holds
# such code imports it.
THEORY_FILE = f"{REACTOR_LIB}/Theory.lean"

# What the project writes itself, and so is not handed.
OWN_FILES = (
    LAKEFILE, TOOLCHAIN, MANIFEST, THEORY_FILE, *(f"{lib}.lean" for lib in LIBS),
)


# A ReactLib checkout to require ReactLib's package from by path, rather than
# from git at the commit the lakefile's template pins: to work on the library
# and the generator together, or to build against a Lake package cache that
# does not hold ReactLib.
REACTLIB_ENV = "REACTLIB"
# The directory of the checkout that holds the package `ReactLib`.
REACTLIB_PACKAGE = "ReactLib"


def reactlib_checkout() -> Path | None:
    """`$REACTLIB` as a ReactLib checkout, or None when it is unset.

    Raises `ValueError` when it is set to something that is not a checkout:
    the lakefile would require a package that is not there, and lake would
    say so only at build time, long after the project was written.
    """
    value = os.environ.get(REACTLIB_ENV)
    if not value:
        return None
    root = Path(value).expanduser().resolve()
    if not (root / REACTLIB_PACKAGE / LAKEFILE).is_file():
        raise ValueError(
            f"${REACTLIB_ENV}: {root} is not a ReactLib checkout: it has no "
            f"{REACTLIB_PACKAGE}/{LAKEFILE}",
        )
    return root


def generate_lakefile(project_name: str) -> str:
    """The lakefile of the project `project_name`: its template, with the
    package's name filled in, and ReactLib's package required by path from
    `reactlib_checkout()`, when `$REACTLIB` is set."""
    checkout = reactlib_checkout()
    return render(
        "lakefile.toml.j2",
        project_name=project_name,
        reactlib_dir=checkout and str(checkout / REACTLIB_PACKAGE),
    )


def check_files(files: Iterable[str]) -> None:
    """Raise `ValueError` for a project-relative path among `files` that
    the project cannot be written with: one outside the project, one of
    `OWN_FILES`, or a Lean file in none of the libraries `LIBS`, which `lake
    build` would not check. Asked before any of the project is written."""
    for rel in files:
        path = PurePosixPath(rel)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"{rel}: not a path inside the project")
        if str(path) in OWN_FILES:
            raise ValueError(f"{rel}: the project writes this file itself")
        if path.suffix == ".lean" and (
            len(path.parts) < 2 or path.parts[0] not in LIBS
        ):
            raise ValueError(
                f"{rel}: a Lean file in none of the project's libraries "
                f"({', '.join(f'{lib}/' for lib in LIBS)}), so `lake build` "
                f"would not check it",
            )


def lib_modules(files: Iterable[str]) -> dict[str, list[str]]:
    """The Lean modules among `files` by the library they belong to, in the
    order given: `System/Rel.lean` is the module `System.Rel` of `System`."""
    modules: dict[str, list[str]] = {lib: [] for lib in LIBS}
    for rel in files:
        path = PurePosixPath(rel)
        if path.suffix == ".lean":
            modules[path.parts[0]].append(".".join(path.with_suffix("").parts))
    return modules


def generate_root(modules: Iterable[str]) -> str:
    """A library's root module, which imports `modules`."""
    return render("Root.lean.j2", imports=list(modules))


def write_files(project_dir: Path, files: Mapping[str, str]) -> None:
    """Write whole files by project-relative path, each directory made."""
    for rel, text in files.items():
        path = project_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"Wrote {path}")


def write_lakefile(
    project_dir: Path, project_name: str, lakefile: str, cache: Path | None
) -> Path:
    """The project's `lakefile.toml`, whose text is `lakefile`
    (`generate_lakefile`).

    `create_project` writes it. With a cache, the project's manifest is
    written with it, for the packages it requires (`use_lake_cache`).
    """
    path = project_dir / LAKEFILE
    path.write_text(lakefile)
    print(f"Wrote {path}")
    requires = lakefile_requires(lakefile)
    if cache is not None and use_lake_cache(
        project_dir, requires, name=project_name, cache=cache
    ):
        print(f"Wrote {project_dir / MANIFEST}, its packages {cache / 'packages'}")
    return path


def create_project(
    output_dir: Path,
    project_name: str,
    files: Mapping[str, str],
) -> Path:
    """
    Create a full Lean4 project.

    Its lakefile requires ReactLib from git, or by path from
    `reactlib_checkout()`, and it builds against the Lake package cache
    `lake_cache()`. A bad one of either raises `ValueError`, as a bad file
    does, before any of the project is written.
    It holds the Lean file of the operations of all theories as the module
    `Reactor.Theory` (`THEORY_FILE`), the first that `Reactor` imports,
    which a file holding the Lean code of a module imports.

    Args:
        `output_dir`:      Where to create the project folder.
        `project_name`:    The name of the Lean package, and of its folder.
        `files`:           The project's files by project-relative path,
                           written as given. A Lean file is a module of the
                           library whose directory it is in (`System/Rel.lean`
                           is `System.Rel`), and the library's root module
                           imports it. Raises as `check_files` does.
    """
    check_files(files)
    files = {THEORY_FILE: _lean.theory_file(), **files}
    lakefile = generate_lakefile(project_name)
    cache = lake_cache(lakefile_requires(lakefile))
    project_dir = output_dir / project_name

    project_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created project directory: `{project_dir}`")

    write_lakefile(project_dir, project_name, lakefile, cache)

    toolchain = project_dir / TOOLCHAIN
    toolchain.write_text(render("lean-toolchain.j2"))
    print(f"Wrote {toolchain}")

    for lib, modules in lib_modules(files).items():
        root = project_dir / f"{lib}.lean"
        root.write_text(generate_root(modules))
        print(f"Wrote root module {root}")

    write_files(project_dir, files)

    print()
    print(f"DONE: Project created at: {project_dir}")
    return project_dir
