"""How a block of `let`s is printed: inlined, split into definitions, or as is.

Every encoding's body producer (`translate_terms_lean`,
`translate_terms_scalar`, with the scalar encodings' matrix
reconstructions prepended) prints one `let` per term::

      let x0 : T0 := e0
      ...
      let xN : TN := eN
      (xa, xb, ...)

Lean elaborates such a block recursively, about one level of `maxRecDepth`
per `let`, and the native stack is what really runs out. Two independent
passes shorten the chain, each behind its own flag (`LetShape`):

- **inlining** (`inline`): a `let` whose value is trivial (a name, a
  projection such as `extl_n.2.1`, a constant `c4`, a literal) is
  substituted at every use; one used once is substituted at its use, as
  `(e : T)`, while the expression it lands in stays at most `inline_depth`
  substitutions deep -- substituting a chain `x2 := x0 + x1; x4 := x2 + x3;
  ...` without a bound would move the depth from the `let`s into the
  expression. A `let` used twice or more is kept: it is what shares the
  value.
- **splitting** (`split`): the `let`s, in their (topological) order, are cut
  into blocks of at most `split` each, each block its own definition
  `<name>_b<k>`, and the definition itself the chain of the blocks' calls.
  The cuts are placed by the dataflow: a cut costs the number of values
  that cross it, plus a fixed price for one more block, and the cuts that
  cost least in total are chosen (a shortest path over the cut positions).
  A block takes the definition's own parameters and, one parameter each,
  the values of earlier blocks it reads; it gives the tuple of its values
  that later blocks read, and the last block gives the definition's value.

Both are rewritings of text this package printed, in the shape above; a
body in another shape is left as it is. `let x := e; b` and `b[e/x]` are
the same term up to zeta, and the blocks are `@[simp]` definitions whose
names the proofs that unfold the definition add to their `simp only` sets
(`aux_names`), so the proofs are the same proofs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from reactor_lean.core.letshape import PLAIN, LetShape
from reactor_lean.lowering.elements import product_accessor

__all__ = ["PLAIN", "LetShape", "aux_names", "binder_names", "shape_def"]



# The names the body producers bind: `x<k>` a term's value, `_m<k>` a
# matrix rebuilt from the scalar encoding's flat parameters.
_VAR = re.compile(r"(?<![\w.'])(x\d+|_m\d+)(?![\w'])")
_LET = re.compile(r"^  let (\S+) : (.+?) := (.*)$")
# A value with nothing to evaluate: a name or a projection of one.
_NAME = re.compile(r"^[A-Za-z_][\w']*(\.\w+)*$")
# A literal: `(2 : Real)`, `((3 : Real) / 2)`, `true`, `5`.
_LITERAL = re.compile(r"^(\(*-?\d+ : \w+\)( / \d+\))?|-?\d+|true|false|True|False)$")


@dataclass
class _Let:
    name: str
    ty: str
    expr: str
    # the terms it computes: 1, and those of the lets inlined into it
    weight: int = 1


@dataclass
class _Body:
    lets: "list[_Let]"
    result: str
    result_weight: int = 0  # the terms inlined into the result
    prefix: "list[str]" = field(default_factory=list)  # lines kept verbatim


def _parse(body: str) -> "_Body | None":
    lines = body.splitlines()
    if not lines:
        return None
    lets: list[_Let] = []
    for line in lines[:-1]:
        m = _LET.match(line)
        if m is None:
            return None
        lets.append(_Let(*m.groups()))
    last = lines[-1]
    if not last.startswith("  ") or last.lstrip().startswith("let "):
        return None
    return _Body(lets, last[2:])


def _render(b: _Body) -> str:
    return "\n".join(
        [f"  let {l.name} : {l.ty} := {l.expr}" for l in b.lets] + [f"  {b.result}"]
    )


def _vars(text: str) -> "list[str]":
    return _VAR.findall(text)


def _subst(text: str, repl: "dict[str, str]") -> str:
    if not repl:
        return text
    return _VAR.sub(lambda m: repl.get(m.group(1), m.group(1)), text)


# ── inlining ────────────────────────────────────────────────────────────


def _is_trivial(expr: str) -> bool:
    return bool(_NAME.match(expr) or _LITERAL.match(expr))


def _inline(b: _Body, max_depth: int) -> _Body:
    uses: dict[str, int] = {}
    for text in [l.expr for l in b.lets] + [b.result]:
        for v in _vars(text):
            uses[v] = uses.get(v, 0) + 1
    repl: dict[str, str] = {}
    depth: dict[str, int] = {}
    weight: dict[str, int] = {}  # of an inlined single use: its terms
    kept: list[_Let] = []
    for l in b.lets:
        refs = _vars(l.expr)
        expr = _subst(l.expr, repl)
        d = 1 + max((depth.get(v, 0) for v in refs), default=0)
        w = 1 + sum(weight.get(v, 0) for v in refs)
        if _NAME.match(expr):
            repl[l.name] = expr
            depth[l.name] = depth.get(expr, 0)
        elif _LITERAL.match(expr):
            repl[l.name] = f"({expr} : {l.ty})"
        elif uses.get(l.name, 0) == 1 and d <= max_depth:
            repl[l.name] = f"({expr} : {l.ty})"
            depth[l.name] = d
            weight[l.name] = w
        else:
            kept.append(_Let(l.name, l.ty, expr, w))
    rw = sum(weight.get(v, 0) for v in _vars(b.result))
    return _Body(kept, _subst(b.result, repl), rw)


def _weight(b: _Body) -> int:
    """The terms `b` computes, inlined ones included: how long a block of
    `let`s Lean's compiler makes of it, which names every subterm again."""
    return sum(l.weight for l in b.lets) + b.result_weight


# ── splitting ───────────────────────────────────────────────────────────


def _cuts(b: _Body, size: int, block_cost: int) -> "list[int]":
    """Where to cut `b.lets`: the positions `c` (a block ends before let
    `c`), in order, that minimise the values crossing the cuts plus
    `block_cost` a cut, no block computing more than `size` terms (a
    single let heavier than that is a block of its own)."""
    n = len(b.lets)
    index = {l.name: i for i, l in enumerate(b.lets)}
    last_use = {}
    for i, l in enumerate(b.lets):
        for v in _vars(l.expr):
            if v in index:
                last_use[v] = i
    for v in _vars(b.result):
        if v in index:
            last_use[v] = n
    # width[c]: the values defined before c and read at or after it
    delta = [0] * (n + 2)
    for v, i in index.items():
        if v in last_use and last_use[v] > i:
            delta[i + 1] += 1
            delta[last_use[v] + 1] -= 1
    width, run = [0] * (n + 1), 0
    for c in range(n + 1):
        run += delta[c]
        width[c] = run
    inf = float("inf")
    best = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    best[0] = 0
    acc = [0]
    for l in b.lets:
        acc.append(acc[-1] + l.weight)
    for j in range(1, n + 1):
        cost = 0 if j == n else width[j] + block_cost
        i = j - 1
        while i >= 0 and (i == j - 1 or acc[j] - acc[i] <= size):
            if best[i] + cost < best[j]:
                best[j] = best[i] + cost
                prev[j] = i
            i -= 1
    cuts, j = [], n
    while j > 0:
        j = prev[j]
        if j > 0:
            cuts.append(j)
    return list(reversed(cuts))


def binder_names(binders: str) -> "list[str]":
    """The names `binders` binds, in order: `(a b : T) (c: U)` -> a, b, c."""
    names, depth, start = [], 0, None
    for k, ch in enumerate(binders):
        if ch == "(":
            if depth == 0:
                start = k + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                group = binders[start:k]
                names += group.split(":", 1)[0].split()
    return names


def _paren(ty: str) -> str:
    return ty if ty.startswith("(") or " " not in ty else f"({ty})"


def _header(decl: str, name: str, binders: str, cod: str) -> str:
    return " ".join(p for p in [decl, name, binders.strip()] if p) + f" : {cod} :="


def _split(b: _Body, shape: LetShape, decl: str, name: str, binders: str,
           cod: str) -> "tuple[list[tuple[str, str, int]], str, list[str]]":
    """`b` as blocks: the blocks' definitions (header, body, weight), the
    body that calls them, and their names."""
    cuts = _cuts(b, shape.split, shape.block_cost)
    bounds = [0] + cuts + [len(b.lets)]
    blocks = [b.lets[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]
    owner = {l.name: k for k, bl in enumerate(blocks) for l in bl}
    ty_of = {l.name: l.ty for l in b.lets}
    position = {l.name: i for i, l in enumerate(b.lets)}

    def reads(texts: "list[str]", k: int) -> "list[str]":
        seen: dict[str, None] = {}
        for t in texts:
            for v in _vars(t):
                if v in owner and owner[v] < k:
                    seen[v] = None
        return sorted(seen, key=position.__getitem__)

    ins = [reads([l.expr for l in bl] + ([b.result] if k == len(blocks) - 1 else []), k)
           for k, bl in enumerate(blocks)]
    # what block k gives: its values a later block reads, in let order
    outs = []
    for k, bl in enumerate(blocks):
        needed = {v for later in ins[k + 1:] for v in later}
        outs.append([l.name for l in bl if l.name in needed])

    args = " ".join(binder_names(binders))
    defs: list[tuple[str, str, int]] = []
    names: list[str] = []
    calls: list[str] = []
    for k, bl in enumerate(blocks):
        bname = f"{name}_b{k}"
        names.append(bname)
        extra = "".join(f" ({v} : {ty_of[v]})" for v in ins[k])
        last = k == len(blocks) - 1
        if last:
            bcod, result = cod, b.result
        else:
            out = outs[k]
            bcod = " × ".join(_paren(ty_of[v]) for v in out) if out else "Unit"
            result = "(" + ", ".join(out) + ")" if len(out) > 1 else (out[0] if out else "()")
        header = _header(decl, bname, binders.strip() + extra, bcod)
        bw = sum(l.weight for l in bl) + (b.result_weight if last else 0)
        defs.append((header, _render(_Body(bl, result)), bw))
        call_args = []
        for v in ins[k]:
            j = owner[v]
            call_args.append(f"blk{j}{product_accessor(outs[j].index(v), len(outs[j]))}")
        call = " ".join(p for p in [bname, args, *call_args] if p)
        calls.append(f"  {call}" if last else f"  let blk{k} := {call}")
    return defs, "\n".join(calls), names


# ── the entry point ─────────────────────────────────────────────────────


def shape_def(shape: LetShape, decl: str, name: str, binders: str, cod: str,
              body: str) -> "tuple[list[tuple[str, str, int]], list[str]]":
    """The definitions that print `decl name binders : cod := body` in
    `shape`: `(header, body, weight)` triples in the order they must be
    emitted, the definition itself last, `weight` the terms the body
    computes, inlined ones included (`_weight`); and the names of the
    blocks it was split into (none unsplit), which a proof unfolding it
    unfolds too."""
    header = _header(decl, name, binders.strip(), cod)
    parsed = None if shape.is_plain else _parse(body)
    if parsed is None:
        return [(header, body, _count_lets(body))], []
    if shape.inline:
        parsed = _inline(parsed, shape.inline_depth)
    if shape.split is None or _weight(parsed) <= shape.split:
        return [(header, _render(parsed), _weight(parsed))], []
    defs, main, names = _split(parsed, shape, decl, name, binders, cod)
    return defs + [(header, main, len(defs))], names


def _count_lets(body: str) -> int:
    return sum(1 for line in body.splitlines() if line.lstrip().startswith("let "))


def aux_names(shape: LetShape, name: str, body: str) -> "list[str]":
    """The names of the blocks `shape_def` splits a definition `name` of
    `body` into: what a `simp only` that unfolds `name` lists beside it."""
    _, names = shape_def(shape, "def", name, "", "T", body)
    return names
