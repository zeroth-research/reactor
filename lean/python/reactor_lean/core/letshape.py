"""`LetShape`: how the encodings print a block of terms, one `let` each
(`codegen.letshape` does the printing). A leaf module, so the command line
can name it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LetShape:
    """The two passes and their parameters. The default prints as is."""

    inline: bool = False
    # how many single-use substitutions an expression may be nested
    inline_depth: int = 8
    # the most `let`s one block of a split definition holds; None: no split
    split: "int | None" = None
    # what a cut costs beyond the values that cross it: the price of a block
    block_cost: int = 8

    @property
    def is_plain(self) -> bool:
        return not self.inline and self.split is None


PLAIN = LetShape()
