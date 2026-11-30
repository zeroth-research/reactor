"""A validated command line (`Settings`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..core.letshape import PLAIN, LetShape
from ..core.encodings import ENCODING_NAMES


@dataclass
class Settings:
    """A validated command line.

    The decisions the grammar makes are made here, once: which proof rule
    (`kind`) and which input format.  The pipeline reads; it does not
    re-derive.
    """

    module_file: str | None
    output_dir: Path
    project_name: str
    input_format: str | None            # an `inputs` row; None without input
    executable: bool

    prp: str | None                     # the property, whichever flag carried it
    kind: str                           # "safety" | "buchi"

    pre: str | None
    invariant: str | None
    ranking: str | None

    input_opts: dict = field(default_factory=dict)

    cert_file: str | None = None
    artifacts: str = "use"              # "use" | "ignore" | "reset"
    parser: str = "cvc5"                # a `parse.PARSERS` name
    # The encodings written, `core.encodings` names; the functional one, and
    # what a selected one imports, are written whether named or not.
    encodings: tuple[str, ...] = ENCODING_NAMES

    # `--claims`: several claims about the module, each with its own
    # certificate (`cli.claims.ClaimSpec`); `None` for a run of one claim,
    # which the fields above state.
    claims: "tuple | None" = None

    # How the encodings print their blocks of `let`s: `--lean-inline`,
    # `--lean-split` (`codegen.letshape`).
    let_shape: LetShape = PLAIN

    # No --safety/--buchi, and the input's format can state its own
    # property: the checks that need the claim wait until it is read
    # (`pipeline.claim.stated_claim` parses the command line again with it).
    claim_deferred: bool = False

    @property
    def is_safety(self) -> bool:
        return self.kind == "safety"
