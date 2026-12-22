# reactor.lean

Reactive modules into Lean 4: the translation, which the Rust crate `lean`
does, as the native extension gives it, and the Lean project, in Python.

## The translation

- `reactor.lean.theory_file()`: the Lean file of the operations of all
  theories, each a definition in the namespace of its theory (`NRA.Add`).
- `reactor.lean.code(x)`: the Lean code of a sort, its Lean type, or of an
  operation, its Lean term, which uses that file (`NRA.Add 1 2`). A constant
  holds the Mathlib literal of its tensor, `!![0.1, -2.5]`.
- `block.lean()`, `atom.lean()` and `module.lean()`: the Lean code of a
  `Block`, an `Atom` and a `Module`. A module's, after the file of the
  operations, is a Lean file.

Each raises a `ValueError` where an operation has no counterpart in Lean,
as a probability distribution, or a constant that holds an infinity or a
NaN. They come from the extension's private namespace `reactor.reactor._lean`
and the methods of its classes, which the crate `python` gives by the crate
`lean`'s feature `pyo3`.

## The project

`reactor.lean.create_project(output_dir, name, files)`
writes the Lake project `output_dir/name`:

- `lakefile.toml`: the package `name`, with the libraries `Reactor` (what
  every project has), `System` (the module) and `Certificate` (its
  certificate), all default targets, requiring Cslib (and through it
  Mathlib) at `v4.34.0`;
- `lean-toolchain`: the Lean that Cslib is built with;
- `Reactor/Theory.lean`: the Lean file of the operations of all theories,
  `theory_file()`, as the module `Reactor.Theory`, which a file holding the
  Lean code of a module imports;
- `Reactor.lean`, `System.lean` and `Certificate.lean`: the root module of
  each library, importing every Lean file of its directory, `Reactor.Theory`
  first and the others in the order given;
- `files`, a mapping from project-relative paths to text, written as given.

A path outside the project, a file the project writes itself, and a Lean
file in none of the libraries' directories (which `lake build` would not
check) raise a `ValueError` before anything is written.

The lakefile and `lean-toolchain` are written from the templates
`project/templates/lakefile.toml.j2` and `lean-toolchain.j2`, which spell
out everything but the package's name. Moving to another Lean means
changing Cslib's revision in the one and the toolchain in the other; the
tests check that the two agree.

## The Lake package cache

Without a cache, a project's first `lake build` fetches Cslib and Mathlib
into its own `.lake`, and compiles the parts of them that it imports.
`$REACTOR_LAKE_CACHE` names a Lake package cache: a directory with
`packages/`, built, and the `lake-manifest.json` they were resolved by. A
project written while it is set gets `.lake/packages` as a link to the
cache's and a manifest made from the cache's, so it builds without fetching
or compiling what the cache holds. The justfile sets it to `.lake` in the
repository when there is one. See `reactor.lean.project.lake_cache`.

## Tests

`python/tests/test_lean.py` (the translation) and
`python/tests/test_lean_project.py` (the project), run by `just py-test`.
The tests that build a project with `lake` (marked `slow`) need `lake` and
`$REACTOR_LAKE_CACHE`, and skip without them.
