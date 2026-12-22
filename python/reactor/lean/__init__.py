"""Reactive modules in Lean 4.

The translation is the Rust crate `lean`'s, through the native extension:
`theory_file()` is the Lean file of the operations of all theories, and
`code(x)` the Lean code of a sort, its Lean type, or of an operation, its
Lean term, which uses that file. A `Block`, an `Atom` and a `Module` give
their own Lean code, as their method `lean()`: a module's, written after the
file of the operations, is a Lean file. Each raises `ValueError` where an
operation has no counterpart in Lean, as a probability distribution.

`create_project` writes the Lean project that such files go into.
"""

from ..reactor import _lean
from .project.scaffold import create_project

theory_file = _lean.theory_file
code = _lean.code

__all__ = ["code", "create_project", "theory_file"]
