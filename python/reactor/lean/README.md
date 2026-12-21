# reactor.lean

Reactive modules into Lean 4, the pure-Python part lives here.

## The project

`reactor.lean.create_project(output_dir, name, files)`
writes the Lake project `output_dir/name`:

- `lakefile.toml`: the package `name`, with the libraries `System` and
  `Certificate` (both default targets), requiring Cslib (and through it
  Mathlib) at `v4.34.0`;
- `lean-toolchain`: the Lean that Cslib is built with;
- `System.lean` and `Certificate.lean`: the root module of each library,
  importing every Lean file of its directory, in the order given;
- `files`, a mapping from project-relative paths to text, written as given.

A path outside the project, a file the project writes itself, and a Lean
file in neither library's directory (which `lake build` would not check)
raise a `ValueError` before anything is written.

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

`python/tests/test_lean_project.py`, run by `just py-test`. The test that
builds a project with `lake` (marked `slow`) needs `lake` and
`$REACTOR_LAKE_CACHE`, and skips without them.
