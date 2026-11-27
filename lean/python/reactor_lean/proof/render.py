"""The certificate as Lean: its predicates parsed once and printed
(`render_certificate`), and the files that come of it -- the project's four
(`certificate_files`) and the one `--cert-file` writes
(`generate_standalone_cert_lean`).

The obligations are stated here and proved elsewhere. `Proofs.lean` states
each one again and proves it by `sorry`, unless a prover hands its proofs
over as `ProofScripts`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from reactor_lean.codegen.encodings import ModuleToLean4
from reactor_lean.codegen.terms import extl_native_type, lean_imports, product_type
from reactor_lean.core.certificate import LeanAnswer
from reactor_lean.core.errors import PredicateRefused, Refused
from reactor_lean.codegen.context import LeanContext
from reactor_lean.project.names import (
    CERT_ROOT, CERTIFICATE, DATA, MODULE, PROOFS, cert_file, cert_lib,
)
from reactor_lean.project.templates import render
from .var_names import NAMESPACE, VarNames, reserved

if TYPE_CHECKING:
    from reactor import Module

    from reactor_lean.parse.native import NativePredicates
    from reactor_lean.smt.queries import ModuleQueries

# ══════════════════════════════════════════════════════════════════════════
# The certificate as Lean
# ══════════════════════════════════════════════════════════════════════════


# Every obligation a certificate states, by the name of its `_proof`
# theorem without the suffix: the first three of a safety certificate, or
# the first two and `hrank` of a Buchi one (`LeanCertificate.obligations`).
OBLIGATIONS = ("init_inv", "step_inv", "inv_imp_P", "hrank")


@dataclass(frozen=True)
class LeanCertificate:
    """The certificate's definitions as Lean text, `fun s => ...` over the
    state and `fun e => ...` over the inputs; `None` where the template's
    placeholder stands. Built by `render_certificate` alone."""

    kind: str = "buchi"
    prp: str | None = None
    inv: str | None = None
    ranking: str | None = None
    init_pre: str | None = None
    update_pre: str | None = None
    # The variables' source names the predicates are printed in, which
    # `Data.lean` defines (`var_names`); `None`: by position only.
    names: "VarNames | None" = None

    @property
    def is_safety(self) -> bool:
        return self.kind == "safety"

    @property
    def obligations(self) -> tuple[str, ...]:
        """The obligations this certificate states, by the names
        `ProofScripts.scripts` is keyed by."""
        return ("init_inv", "step_inv",
                "inv_imp_P" if self.is_safety else "hrank")


def render_certificate(
    q: "ModuleQueries | NativePredicates", *, share: bool = True,
    verbatim: LeanAnswer | None = None, names=None,
) -> LeanCertificate:
    """The one place certificate predicates are printed as Lean.

    `q` is what a parser read: cvc5's terms (`smt.queries.ModuleQueries`),
    printed by `from_smt`, or reactor's (`parse.native.NativePredicates`),
    printed by `from_ir` -- which loads no solver. `share=False` prints
    repeated subterms in full instead of `let`-binding them, which Lean
    reads the same once `simp` has zeta-reduced the `let`s; it is for
    reading a definition, not for proving with it. `verbatim` is an answer
    that is Lean already; its `inv` and `ranking` are taken as they are.
    `names` (`inputs.Names`) are the input's names for the variables: the
    predicates read named ones through `Data.lean`'s abbreviations
    (`var_names`) rather than by position.
    """
    from ..parse.native import NativePredicates

    # The printer goes with the terms. Imported here: `from_smt` loads cvc5.
    if isinstance(q, NativePredicates):
        from .from_ir import ir_to_lean as prop
        from .from_ir import ir_to_lean_nat as nat
    else:
        from .from_smt import smt_to_lean as prop
        from .from_smt import smt_to_lean_nat as nat

    wires = q.wires
    var_names = VarNames.of(names)
    rename = var_names.rename() if var_names else None

    def translate(term, mode: str) -> str | None:
        if term is None:
            return None
        if mode in ("property", "invariant"):
            return prop(term, wires.ctrl_next, param_name="s", share=share, rename=rename)
        if mode == "ranking":
            return nat(term, wires.ctrl_next, param_name="s", share=share, rename=rename)
        # preconditions
        return prop(
            term,
            state_wires=[],
            param_name="e",
            extra=[
                ("e", "e.2", wires.extl_next),
                ("el", "e.1", wires.extl_latched),
            ],
            share=share,
            rename=rename,
        )

    def named(term, role: str) -> str | None:
        """`translate`, with the predicate's role on any refusal.

        The printer walks a term and knows nothing of where it came from;
        `--pre (= s0 0)` parses and then fails on a name preconditions do
        not bind, and "Unknown free variable `s0`" alone does not say which
        of five sources asked for it.
        """
        try:
            return translate(term, role)
        except Refused as e:
            raise PredicateRefused(role, str(e), kind=q.kind) from e

    prp = named(q.prp, "property")
    init_pre = named(q.init_pre, "pre")
    update_pre = named(q.update_pre, "pre")
    if verbatim is not None:
        inv, ranking = verbatim.inv, verbatim.ranking
    else:
        inv = named(q.inv, "invariant")
        ranking = named(q.ranking, "ranking")
    return LeanCertificate(
        kind=q.kind, prp=prp, inv=inv, ranking=ranking,
        init_pre=init_pre, update_pre=update_pre, names=var_names,
    )


def _cert_def_context(ctx: LeanContext, lean_cert: LeanCertificate) -> dict:
    """Build a Jinja2 context dict for the Data.lean.j2 template.

    Each predicate is an ``_expr`` (a Lean `fun` from `render_certificate`)
    or `None`, in which case the template uses the placeholder value.
    """
    extl_type, ctrl_type = extl_native_type(ctx), product_type(ctx.ctrl_next)
    names = lean_cert.names
    return dict(
        extl_type=extl_type,
        ctrl_type=ctrl_type,
        var_defs=names.definitions(ctx.ctrl_next, ctx.extl_next, ctrl_type, extl_type) if names else "",
        open_vars=f"open {NAMESPACE} in\n" if names else "",
        noncomp="noncomputable " if ctx.uses_real else "",
        is_safety=lean_cert.is_safety,
        init_pre_expr=lean_cert.init_pre,
        update_pre_expr=lean_cert.update_pre,
        inv_expr=lean_cert.inv,
        p_expr=lean_cert.prp,
        ranking_expr=None if lean_cert.is_safety else lean_cert.ranking,
    )


def _claim_context(claim: str | None) -> dict:
    """What places a certificate's file in the project: at the library's
    root with its names at the top level, or, for the claim `claim` of a
    project of several, in the claim's directory with its names in the
    claim's namespace."""
    return dict(namespace=claim, cert_lib=cert_lib(claim))


def generate_data_lean(
    ctx: LeanContext,
    lean_cert: LeanCertificate | None = None,
    *,
    claim: str | None = None,
) -> str:
    """Generate Certificate/Data.lean: init_pre, update_pre, inv, P, ranking.

    Imports only ``Relational.ReactiveTS`` and ``Relational.ProofRules``.
    ``Module.lean`` imports it, and the proofs and the certificate through
    that.

    It sits under ``Certificate/`` rather than ``System/`` because that is what
    it is about: ``System/`` is the module, which is the same whatever is being
    proved about it, while these five definitions are the certificate's own and
    change with every certificate.  The two files a new certificate rewrites,
    this one and ``Proofs.lean``, are then in one directory with the
    certificate.
    """
    return render(
        "project/Certificate/Data.lean.j2",
        **_cert_def_context(ctx, lean_cert or LeanCertificate()),
        **_claim_context(claim),
    )


# ══════════════════════════════════════════════════════════════════════════
# The proofs
# ══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ProofScripts:
    """The proofs of a certificate's obligations, as a prover hands them
    over: this package states the obligations and proves none of them.

    `scripts` maps an obligation's name -- `init_inv`, `step_inv`, and
    `hrank` or `inv_imp_P` -- to the tactic proof of its `_proof` theorem,
    the lines after `:= by`; an obligation it leaves out is `sorry`.
    `imports` are the modules the scripts need, `options` the `set_option`s
    they run under, set before anything else is elaborated (a `--cert-file`
    certificate sets them before its inlined module), and `preamble` what
    they share, put before the first of them.
    """

    imports: tuple[str, ...] = ()
    options: str = ""
    preamble: str = ""
    scripts: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A misspelt name would otherwise leave its obligation `sorry`,
        # found only when `lake build` warns about it.
        unknown = sorted(set(self.scripts) - set(OBLIGATIONS))
        if unknown:
            raise ValueError(
                f"no obligation is named {', '.join(unknown)}: the "
                f"obligations are {', '.join(OBLIGATIONS)}"
            )

    def script(self, name: str) -> str:
        """The proof of obligation `name`: its script, or `sorry`."""
        return self.scripts.get(name, "sorry")


# Every obligation proved by `sorry`: what this package writes on its own.
SORRY = ProofScripts()


def generate_module_lean(*, claim: str | None = None) -> str:
    """Generate Certificate/Module.lean: `RM` and `lts`, the same text for
    every module and certificate."""
    return render("project/Certificate/Module.lean.j2", **_claim_context(claim))


def generate_proofs_lean(
    lean_cert: LeanCertificate | None = None,
    proofs: ProofScripts = SORRY,
    *,
    claim: str | None = None,
) -> str:
    """Generate Certificate/Proofs.lean: each obligation of `lean_cert`'s
    kind stated again, and proved by `proofs`."""
    return render(
        "project/Certificate/Proofs.lean.j2",
        is_safety=(lean_cert or LeanCertificate()).is_safety,
        proofs=proofs,
        **_claim_context(claim),
    )


def generate_certificate_lean(
    ctx: LeanContext,
    lean_cert: LeanCertificate | None = None,
    *,
    module_inline: str | None = None,
    proofs: ProofScripts = SORRY,
    claim: str | None = None,
) -> str:
    """Generate Certificate.lean: the certificate.

    In a project it is the same text for every certificate of a property of
    one kind (safety or Büchi, `lean_cert`'s): it states the obligations and
    takes their proofs from `Proofs.lean`, which with `Data.lean` is what
    changes with the module and the certificate.

    Args:
        module_inline: When set, inline this Lean source (the ``init`` /
            ``update`` functions) for standalone certs instead of importing
            ``System.System``, and the definitions, ``Module.lean`` and the
            proofs (`proofs`) with it. Should be the output of
            ``ModuleToLean4.to_lean_functional()``.
    """
    lean_cert = lean_cert or LeanCertificate()
    inline = {}
    if module_inline is not None:
        inline = dict(
            inline_defs=render(
                "project/Certificate/_defs.lean.j2",
                **_cert_def_context(ctx, lean_cert)).strip("\n"),
            inline_module=render(
                "project/Certificate/_module.lean.j2").strip("\n"),
            inline_proofs=render(
                "project/Certificate/_proofs.lean.j2",
                is_safety=lean_cert.is_safety, proofs=proofs).strip("\n"),
        )
    return render(
        "project/Certificate/Certificate.lean.j2",
        is_safety=lean_cert.is_safety,
        module_inline=module_inline,
        module_imports=lean_imports(ctx) if module_inline is not None else [],
        proofs=proofs,
        **_claim_context(claim),
        **inline,
    )


def certificate_files(
    ctx: LeanContext, lean_cert: LeanCertificate | None = None,
    proofs: ProofScripts = SORRY, *, claim: str | None = None,
) -> dict[str, str]:
    """The project's four certificate files by project-relative path: the
    definitions (`Data.lean`); `RM` and `lts` over them (`Module.lean`), the
    same text for every certificate; the obligations stated again and
    proved by `proofs` (`Proofs.lean`); and the certificate, which is fixed
    text for the property's kind and takes its proofs from `Proofs.lean`
    (`Certificate.lean`). Placeholders where `lean_cert` has no predicate,
    or is `None`.

    Rendered together because they are rewritten together: a definitions
    file left over from other predicates no longer matches the proofs, and
    the certificate follows the kind of the property they are for.

    `claim` names the claim, in a project of several (`claims_files`): the
    same four files in the claim's directory, `Certificate/<claim>/`, their
    names in the namespace `<claim>`.
    """
    return {
        cert_file(DATA, claim): generate_data_lean(ctx, lean_cert, claim=claim),
        cert_file(MODULE, claim): generate_module_lean(claim=claim),
        cert_file(PROOFS, claim): generate_proofs_lean(
            lean_cert, proofs, claim=claim),
        cert_file(CERTIFICATE, claim): generate_certificate_lean(
            ctx, lean_cert, claim=claim),
    }


# ══════════════════════════════════════════════════════════════════════════
# Several claims about one module
# ══════════════════════════════════════════════════════════════════════════


def check_claim_names(names: "Iterable[str]") -> None:
    """Refuse a claim name the project cannot carry.

    A claim's name is its directory under `Certificate/` and the Lean
    namespace its certificate is in, so it is a plain identifier; not a
    name the certificate or the encodings already use, which inside that
    namespace would mean the claim's own definition (`RM.init_pre` in a
    namespace `RM`); and no two differ by case alone, which one file system
    in two cannot tell apart.
    """
    seen: dict[str, str] = {}
    for name in names:
        why = reserved(name)
        if why:
            raise Refused(f"a claim cannot be named `{name}`: {why}")
        other = seen.setdefault(name.casefold(), name)
        if other != name:
            raise Refused(
                f"the claims `{other}` and `{name}` differ by case alone, "
                "and each is a directory of the project")


def certificate_root(claims: "Iterable[str]") -> str:
    """`Certificate.lean` of a project of several claims: it imports each
    claim's certificate, so `import Certificate` gives every theorem."""
    return "".join(f"import {cert_lib(c)}.{CERTIFICATE}\n" for c in claims)


def claims_files(
    ctx: LeanContext,
    certs: "Mapping[str, LeanCertificate | None]",
    proofs: "Mapping[str, ProofScripts] | None" = None,
) -> dict[str, str]:
    """The certificate library of a project of several claims about one
    module, by project-relative path: for each claim of `certs`, by name,
    the four files `certificate_files` renders, in `Certificate/<name>/`
    and in the namespace `<name>`; and the library's root, which imports
    them all.

    Every claim is about the project's one `System/`: its `RM` is the
    module's `init` and `update` under the claim's own preconditions, so
    two claims that assume different things of the inputs are two
    `ReactiveTS` over the same functions. A claim's proofs are `proofs`'
    for its name, and `sorry` without one.
    """
    check_claim_names(certs)
    proofs = proofs or {}
    files = {CERT_ROOT: certificate_root(certs)}
    for name, lean_cert in certs.items():
        files.update(certificate_files(
            ctx, lean_cert, proofs.get(name, SORRY), claim=name))
    return files


def generate_standalone_cert_lean(
    src: "LeanContext | Module",
    lean_cert: LeanCertificate | None = None,
    proofs: ProofScripts = SORRY,
) -> str:
    """Generate a self-contained certificate Lean file with init/update inlined.

    Unlike the project's ``Certificate.lean``, the functional module code
    (init, update) is inlined directly rather than imported, and so are the
    definitions and the proofs, `proofs`' imports aside.

    Suitable for placing a single .lean file inside an existing lake project
    such as ``tests/lean/Certs/``. `src` is the run's `LeanContext`, or a
    module to build one for.
    """
    ctx = src if isinstance(src, LeanContext) else LeanContext(src)
    module_code = ModuleToLean4(ctx).to_lean_functional()
    return generate_certificate_lean(ctx, lean_cert, module_inline=module_code,
                                     proofs=proofs)
