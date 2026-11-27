"""What the run is about: the module, read from its input (`load`), and
the claim -- the one the flags ask (`claim_from_flags`), the one the
input states (`stated_claim`), or the several a claims file states
(`claims_from_file`) and the project records (`project_claims`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ..cli import Settings, parse_args
from ..cli.claims import ClaimSpec, claims_document, read_claims
from ..project.names import CLAIMS_FILE
from ..core.certificate import Certificate, Claim
from .. import inputs


def load(settings: Settings) -> "inputs.Problem":
    """The module the run is about, and the input it was read from.

    The loader refuses a path that is not there or cannot be read, a file
    that is not a module and a `-d` the file does not define, all as
    `InputError`. All of them are the user's input, so they are reported
    rather than raised. What the module file's own code raises is not a
    refusal, and keeps its traceback: an `AttributeError` from a typo in
    `module()` reads, as one `error:` line, exactly like "must define
    `module`", and an `OSError` from a file it opens like a missing input.
    """
    try:
        return inputs.load(settings.module_file, settings.input_opts,
                           format=settings.input_format)
    except (inputs.ClaimError, inputs.InputError) as e:
        raise SystemExit(f"error: {e}") from e


def claim_from_flags(
    settings: Settings, names: "inputs.Names",
) -> "tuple[Claim | None, Certificate]":
    """What the flags ask to be proved, and what of its certificate they
    supply. No claim when no predicate flag was passed.

    The flags are in the module's own terms (`inputs.names`); the claim
    is in the internal names every later stage reads, and each flag is
    printed in them once, since that is how the logs, the artifacts and
    any refusal will spell it."""
    if not (settings.prp or settings.pre or settings.invariant
            or settings.ranking):
        return None, Certificate()
    return _internal_claim(settings, names)


def _internal_claim(spec, names: "inputs.Names", *,
                    of: str = "") -> "tuple[Claim, Certificate]":
    """The claim `spec` gives in the input's names (`Settings`, or a
    `cli.claims.ClaimSpec`), and its certificate, in the internal ones;
    `of` says whose flags they are, for a claim that has a name."""
    prp_flag = "--safety" if spec.kind == "safety" else "--buchi"

    def internal(text: "str | None", flag: str) -> "str | None":
        if not text:
            return None
        try:
            spelled = inputs.to_internal(text, names, flag)
        except inputs.ClaimError as e:
            raise SystemExit(f"error: {of}{e}") from e
        print(f".. {of}{flag}, in internal names: {spelled}")
        return spelled

    prp = internal(spec.prp, prp_flag)
    pre = internal(spec.pre, "--pre")
    claim = Claim(prp=prp, kind=spec.kind, init_pre=pre, update_pre=pre, names=names)
    return claim, Certificate(internal(spec.invariant, "--invariant"),
                              internal(spec.ranking, "--ranking"))


def claims_from_file(
    settings: Settings, names: "inputs.Names",
) -> "dict[str, tuple[Claim, Certificate]]":
    """The claims `--claims`' file states, by name and in its order: each
    as `claim_from_flags` reads the one claim of a run, and printed in the
    internal names under its own."""
    return {
        spec.name: _internal_claim(spec, names, of=f"claim {spec.name}: ")
        for spec in settings.claims
    }


def write_project_claims(project_dir: Path,
                         claims: "tuple[ClaimSpec, ...]") -> Path:
    """Record `claims` in the project they were generated into, as its
    `CLAIMS_FILE`: so the project says what each of its certificates is a
    certificate of, and `verith --claim NAME` reads the claim from it."""
    path = project_dir / CLAIMS_FILE
    path.write_text(json.dumps(claims_document(claims), indent=2) + "\n")
    return path


def project_claims(project_dir: Path) -> "tuple[ClaimSpec, ...]":
    """The claims the project at `project_dir` records, in their order:
    none for a project of one certificate. A record that is not a claims
    file is `cli.claims.ClaimsFileError`."""
    path = project_dir / CLAIMS_FILE
    return read_claims(path) if path.is_file() else ()


def stated_claim(settings: Settings, problem: "inputs.Problem",
                 argv: list[str], *,
                 reparse: "Callable[..., Settings]" = parse_args) -> Settings:
    """The command line, with the property the input states when it gives
    none (an SMV INVARSPEC or LTLSPEC).

    The stated property is the claim exactly as if it had been passed as
    `--safety`/`--buchi`: the command line is parsed again with it added,
    so every rule about the flags applies to it unchanged. Given both, the
    run would prove one and ignore the other, so that is refused.

    `reparse` is the command's own `parse_args`, for a command that reads
    the claim with this one and flags of its own.
    """
    stated = problem.claims
    chosen = settings.input_opts.get("spec")
    listing = "; ".join(f"{i}: {c.where}" for i, c in enumerate(stated, 1))
    several = getattr(settings, "claims", None) is not None
    if settings.prp or several:
        given = "--claims" if several else "--safety/--buchi"
        if chosen is not None:
            raise SystemExit(
                "error: --spec chooses one of the input's properties, and "
                f"{given} already gives the claim"
            )
        if stated:
            raise SystemExit(
                f"error: {problem.source.path} states its own property "
                f"({listing}); pass no {given} to prove it, or "
                "remove it to prove another"
            )
        return settings
    if not settings.claim_deferred:
        return settings
    if not stated:
        if chosen is not None:
            raise SystemExit("error: --spec: the input states no property")
        return reparse(argv, defer_claim=False)
    if chosen is None:
        if len(stated) > 1:
            raise SystemExit(
                f"error: the input states {len(stated)} properties "
                f"({listing}); choose one with --spec N"
            )
        chosen = 1
    if not 1 <= chosen <= len(stated):
        raise SystemExit(
            f"error: --spec {chosen}: the input states {len(stated)} "
            f"propert{'y' if len(stated) == 1 else 'ies'} ({listing})"
        )
    claim = stated[chosen - 1]
    print(f".. the claim is the input's {claim.where} (--{claim.kind})")
    return reparse(
        [*argv, f"--{claim.kind}", inputs.to_surface(claim.text, problem.names)],
        defer_claim=False,
    )
