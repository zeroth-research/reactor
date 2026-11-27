"""What a run writes: the project (`generate`), or a standalone
certificate (`standalone`, `--cert-file`). Both prove the obligations by
`sorry` unless a caller hands over the proofs (`ProofScripts`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from ..cli import Settings
from ..codegen.context import LeanContext
from ..codegen.encodings import ModuleToLean4
from ..core.encodings import ENCODING_NAMES
from ..core.errors import Refused
from .. import inputs
from ..project.lakefile import LakefileParts
from ..project.names import CERT_LIB, CLAIMS_FILE
from ..project.scaffold import (Layout, create_project, selected_encodings,
                                write_encoding)
from ..proof.render import (
    SORRY,
    LeanCertificate,
    ProofScripts,
    certificate_files,
    claims_files,
    generate_standalone_cert_lean,
)


def standalone(cert_file: str, ctx: LeanContext, lean_cert,
               proofs: ProofScripts = SORRY, *,
               encodings: "Iterable[str]" = ENCODING_NAMES) -> None:
    """`--cert-file`: a self-contained certificate, and beside it those of
    `encodings` this route writes (`Encoding.cert_file`).

    No project: the predicates are the ones supplied.
    """
    out = Path(cert_file)
    try:
        rows = selected_encodings(ctx, encodings)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(generate_standalone_cert_lean(ctx, lean_cert, proofs))
    except (Refused, OSError) as e:
        raise SystemExit(f"error: --cert-file: {e}") from e
    print(f"Wrote standalone certificate: {out}")
    # The same encoding table the project walks, so these files and
    # the ones in a generated project carry the same headers and the same
    # imports. The functional encoding is already inlined in the standalone
    # certificate above, which is the base they import.
    m2l = ModuleToLean4(ctx)
    layout = Layout(base=out.stem, flat=True, directory=out.parent)
    for enc in rows:
        if not enc.cert_file:
            continue
        print(f"Wrote {enc.title.lower()}: {write_encoding(enc, m2l, layout, out.stem)}")


def generate(settings: Settings, module, ctx: LeanContext,
             lean_cert: "LeanCertificate | None",
             source: "inputs.SourceText", *,
             lakefile: "LakefileParts | None" = None,
             proofs: ProofScripts = SORRY,
             claims: "Mapping[str, LeanCertificate | None] | None" = None,
             ) -> Path:
    """The Lean project, with the certificate as it stands, proved by
    `proofs`.

    `lakefile` is what a caller adds to the lakefile; the lakefile is
    written here, with the rest of the project. With `claims`, several
    claims by name, the project carries a certificate for each
    (`proof.render.claims_files`) instead of `lean_cert`'s, every
    obligation proved by `sorry`.
    """
    print(".. Generating lean code")
    try:
        certificate = (
            certificate_files(ctx, lean_cert, proofs) if claims is None
            else claims_files(ctx, claims))
    except Refused as e:
        raise SystemExit(f"error: {e}") from e
    project_dir = settings.output_dir / settings.project_name
    # A run of one claim leaves no record of several an earlier run in
    # this `-o` wrote; a run of several writes its own afterwards.
    if claims is None:
        (project_dir / CLAIMS_FILE).unlink(missing_ok=True)
    try:
        return create_project(
            output_dir=settings.output_dir,
            module=module,
            project_name=settings.project_name,
            executable=settings.executable,
            certificate=certificate,
            source=source,
            lakefile=lakefile,
            remove=stale_certificate_files(project_dir, certificate),
            ctx=ctx,
            encodings=settings.encodings,
        )
    except (Refused, OSError) as e:
        raise SystemExit(f"error: {e}") from e


def stale_certificate_files(project_dir: Path,
                            certificate: "dict[str, str]") -> tuple[str, ...]:
    """The files under `Certificate/` this run will not write.

    `Certificate/` is globbed by the build, so a file an earlier run in this
    `-o` left there would be built against this run's module. What wrote it
    is not the point: anything there that is not this run's certificate is a
    leftover. Directories beside `Certificate/` are left alone: nothing
    globs them until the lakefile declares a lean_lib for them.
    """
    root = project_dir / CERT_LIB
    if not root.is_dir():
        return ()
    return tuple(sorted(
        rel for rel in (p.relative_to(project_dir).as_posix()
                        for p in root.rglob("*.lean"))
        if rel not in certificate
    ))
