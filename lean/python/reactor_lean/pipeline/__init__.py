"""`uv run reactor`: a reactive module in, a Lean 4 certificate project out.

`main` runs the stages in order. `claim` reads the module and what is to
be proved of it; `certificate` checks the module and renders the
certificate; `outputs` writes the project, or the one file asked for.
`several` is the same for the claims of a `--claims` file: one project,
the module once and a certificate per claim.

The certificate states its obligations and proves each by `sorry`: the
proofs are a prover's to write, into `Certificate/Proofs.lean`, which
nothing else in the project depends on but the certificate's `exact`s.

Quick start
-----------
A *module file* is a Python file that defines a ``module()`` function (or
class) returning a :class:`reactor.Module` (or a ``reactor_lean.inputs.Named``
one, for claims in its own names), or another format ``--format`` lists.

Generate a bare Lean project (all certificate fields left as ``sorry``)::

    uv run reactor mymodule.py -o out/ -p MyProject

Pass the property so the certificate knows what to prove.  Which flag it
goes under is the choice of proof rule, and so of what the certificate
contains::

    # `G (F x == 0)` -- holds infinitely often: invariant + ranking function
    uv run reactor mymodule.py --buchi "(= (X x) 0)" -o out/ -p MyProject

    # `G (x <= 100)` -- holds in every reachable state: invariant alone
    uv run reactor mymodule.py --safety "(<= (X x) 100)" -o out/ -p MyProject

A claim is written in the module's own terms: ``(X x)`` is the value of ``x``
after the round.  Names like ``x`` come from a module file that returns
``reactor_lean.inputs.Named(module, {"x": var})``, and ``(X @intf.0)`` names
interface variable 0 by position, which works for any module.

Supply the certificate's predicates::

    uv run reactor mymodule.py --buchi "(= (X x) 0)" \\
        --invariant "(<= (X x) 10)" --ranking "(- 10 (X x))" \\
        -o out/ -p MyProject

Several claims about the module go in one project, each with a certificate
under its own name (``Certificate/<name>/``, the theorem ``<name>.safety``
or ``<name>.buchi``)::

    uv run reactor mymodule.py --claims claims.toml -o out/ -p MyProject

where ``claims.toml`` has a table per claim, its keys the flags above::

    [claims.bounded]
    safety = "(<= (X x) 100)"
    invariant = "(<= (X x) 100)"

Module file format
------------------
The file must expose a callable named ``module`` (override with ``-d``) that
returns a :class:`reactor.Module`::

    # mymodule.py
    from reactor import Module, Int, Var, X
    from reactor.analyzer import convert_method

    def init():
        return 0

    def update(old_x):
        x = old_x + 1
        if x == 10:
            return 0
        return x

    def module() -> Module:
        state = Var(Int([1, 1]))
        init_terms   = convert_method(init,   {},               [X(state)], number=Int)
        update_terms = convert_method(update, {"old_x": state}, [X(state)], number=Int)
        return Module.sequential([state], init_terms, update_terms)
"""

from __future__ import annotations

import functools
import sys

from ..cli import parse_args
from ..core.errors import Refused
from ..project.lake_cache import lake_cache
from ..project.lakefile import reactlib_checkout
from .certificate import lean_context, record_predicates, render, workspace
from ..proof.render import check_claim_names
from ..smt.encoding import ModuleEncoding
from .claim import (claim_from_flags, claims_from_file, load, stated_claim,
                    write_project_claims)
from .outputs import generate, standalone


def main():
    argv = sys.argv[1:]
    settings = parse_args(argv)

    # `$REACTLIB` is a checkout the project's lakefile will require, and
    # `$REACTOR_LAKE_CACHE` the packages it will build against, so a bad
    # one is refused here, before any of the project is written.
    if not settings.cert_file:
        try:
            reactlib_checkout()
            lake_cache()
        except Refused as e:
            raise SystemExit(f"error: {e}") from e

    problem = load(settings)
    settings = stated_claim(settings, problem, argv)
    module = problem.module
    print(module)
    if settings.claims is not None:
        project_dir = several(settings, problem)
        print(f"\nProject ready at: {project_dir}")
        return
    claim, given = claim_from_flags(settings, problem.names)
    try:
        ctx = lean_context(module, settings.encodings, settings.let_shape)
    except Refused as e:
        raise SystemExit(f"error: {e}") from e

    store = (
        None if settings.cert_file
        else workspace(settings.output_dir / settings.project_name, module,
                       claim, kind=settings.kind, mode=settings.artifacts)
    )
    record_predicates(store, claim, given)

    try:
        lean_cert = render(module, claim, given, parser=settings.parser)
    except Refused as e:
        raise SystemExit(f"error: {e}") from e

    if settings.cert_file:
        standalone(settings.cert_file, ctx, lean_cert,
                   encodings=settings.encodings)
        return

    project_dir = generate(settings, module, ctx, lean_cert, problem.source)
    print(f"\nProject ready at: {project_dir}")


def several(settings, problem):
    """`--claims`: the project of several claims about the module. The
    module is written once; each claim is read, recorded in a workspace of
    its own (`artifacts/<name>/`) and rendered as a run of it alone would,
    and written under its name; the claims are recorded in the project
    (`CLAIMS_FILE`), for `verith --claim`. Returns the project's
    directory."""
    module = problem.module
    try:
        check_claim_names(spec.name for spec in settings.claims)
        ctx = lean_context(module, settings.encodings, settings.let_shape)
    except Refused as e:
        raise SystemExit(f"error: {e}") from e
    claims = claims_from_file(settings, problem.names)

    # The module is encoded once, for whichever claims the cvc5 parser
    # reads, and not at all when it reads none.
    smt = functools.cache(lambda: ModuleEncoding(module))
    project_dir = settings.output_dir / settings.project_name
    certs = {}
    for name, (claim, given) in claims.items():
        store = workspace(project_dir, module, claim, kind=claim.kind,
                          mode=settings.artifacts, name=name)
        record_predicates(store, claim, given)
        try:
            certs[name] = render(
                smt if settings.parser == "cvc5" else module, claim, given,
                parser=settings.parser)
        except Refused as e:
            raise SystemExit(f"error: claim {name}: {e}") from e
    project_dir = generate(settings, module, ctx, None, problem.source,
                           claims=certs)
    print(f"Wrote {write_project_claims(project_dir, settings.claims)}")
    return project_dir
