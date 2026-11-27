"""Several claims about one module, read from the file `--claims` names.

One run then generates one project: the module once, and for each claim a
certificate of its own, under the claim's name. The file is TOML or JSON
(by its suffix), a table `claims` of one table per claim, by name:

    pre = "(>= (X u) 0)"            # optional: for each claim that gives none

    [claims.bounded]
    safety = "(<= (X x) 10)"
    invariant = "(and (>= (X x) 0) (<= (X x) 10))"

    [claims.resets]
    buchi = "(= (X x) 0)"
    invariant = "(and (>= (X x) 0) (<= (X x) 10))"
    ranking = "(- 10 (X x))"
    pre = "true"

A claim's keys are the flags a run of one claim takes, with the same
meaning and under the same rules: `safety` or `buchi` (one of them, the
property and its proof rule), `invariant`, `ranking` (`buchi` only) and
`pre`. Every value is the text the flag would be given.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

KEYS = ("safety", "buchi", "pre", "invariant", "ranking")
# A claim's name is a directory of the project and a Lean namespace.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_READERS = {".toml": tomllib.loads, ".json": json.loads}


class ClaimsFileError(ValueError):
    """The file `--claims` names does not state claims; the message says
    why."""


@dataclass(frozen=True)
class ClaimSpec:
    """One claim of a claims file, as its flags would give it: the text
    is in the input's names."""

    name: str
    kind: str                           # "safety" | "buchi"
    prp: str
    pre: str | None = None
    invariant: str | None = None
    ranking: str | None = None

    @property
    def flags(self) -> list[str]:
        """The claim as the command line of a run of it alone."""
        argv = [f"--{self.kind}", self.prp]
        for flag, text in (("--pre", self.pre), ("--invariant", self.invariant),
                           ("--ranking", self.ranking)):
            if text:
                argv += [flag, text]
        return argv


def read_claims(path: "str | Path") -> tuple[ClaimSpec, ...]:
    """The claims the file at `path` states, in its order."""
    path = Path(path)
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise ClaimsFileError(
            f"{path}: a claims file is TOML or JSON, by its suffix "
            f"({', '.join(_READERS)})")
    try:
        data = reader(path.read_text())
    except OSError as e:
        raise ClaimsFileError(f"{path}: {e.strerror or e}") from e
    except ValueError as e:             # TOMLDecodeError, JSONDecodeError
        raise ClaimsFileError(f"{path}: {e}") from e
    try:
        return _claims(data)
    except ClaimsFileError as e:
        raise ClaimsFileError(f"{path}: {e}") from e


def _text(value, where: str) -> "str | None":
    """A predicate's text; an empty one is an error, as an empty flag is."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ClaimsFileError(f"{where} is not a predicate's text")
    return value


def _claims(data) -> tuple[ClaimSpec, ...]:
    if not isinstance(data, dict) or not isinstance(data.get("claims"), dict):
        raise ClaimsFileError(
            "no table `claims`, of one table per claim by name")
    stray = sorted(set(data) - {"claims", "pre"})
    if stray:
        raise ClaimsFileError(
            f"{', '.join(f'`{k}`' for k in stray)}: the file holds `claims` "
            "and, for the claims that give none, `pre`")
    default_pre = _text(data.get("pre"), "`pre`")
    if not data["claims"]:
        raise ClaimsFileError("`claims` states no claim")
    specs = []
    for name, claim in data["claims"].items():
        where = f"claim `{name}`"
        if not _NAME.fullmatch(name):
            raise ClaimsFileError(
                f"{where}: a claim's name is a directory of the project and "
                "a Lean namespace: letters, digits and `_`, starting with "
                "no digit")
        if not isinstance(claim, dict):
            raise ClaimsFileError(f"{where} is not a table")
        stray = sorted(set(claim) - set(KEYS))
        if stray:
            raise ClaimsFileError(
                f"{where}: {', '.join(f'`{k}`' for k in stray)}: a claim's "
                f"keys are {', '.join(KEYS)}")
        given = {k: _text(claim.get(k), f"{where}: `{k}`") for k in KEYS}
        if bool(given["safety"]) == bool(given["buchi"]):
            raise ClaimsFileError(
                f"{where} states `safety` (`G FORMULA`) or `buchi` "
                "(`G (F FORMULA)`): one of them, its property under one "
                "proof rule")
        if given["safety"] and given["ranking"]:
            raise ClaimsFileError(
                f"{where}: `ranking` is meaningless with `safety`: "
                "`G FORMULA` is proved by an invariant that implies FORMULA")
        specs.append(ClaimSpec(
            name=name,
            kind="safety" if given["safety"] else "buchi",
            prp=given["safety"] or given["buchi"],
            pre=given["pre"] or default_pre,
            invariant=given["invariant"],
            ranking=given["ranking"],
        ))
    return tuple(specs)


def claims_document(claims: "tuple[ClaimSpec, ...]") -> dict:
    """`claims` as a claims file states them, `read_claims` reading them
    back: each claim whole (its `pre` the file's, if it gave none), in
    their order."""
    return {"claims": {
        spec.name: {k: v for k, v in ((spec.kind, spec.prp), ("pre", spec.pre),
                                      ("invariant", spec.invariant),
                                      ("ranking", spec.ranking)) if v}
        for spec in claims
    }}


def check_claims(parser: argparse.ArgumentParser,
                 args) -> "tuple[ClaimSpec, ...] | None":
    """The claims of `--claims`' file, or `None` without the flag. The file
    states each claim whole, so a flag that states part of one beside it is
    refused."""
    if not args.claims:
        return None
    beside = [f"--{k}" for k in KEYS if getattr(args, k, None)]
    if beside:
        verb = "is" if len(beside) == 1 else "are"
        parser.error(
            f"{', '.join(beside)} {verb} given beside --claims: the file "
            f"states each claim whole, its `{'`, `'.join(KEYS)}`")
    try:
        return read_claims(args.claims)
    except ClaimsFileError as e:
        parser.error(f"--claims: {e}")
