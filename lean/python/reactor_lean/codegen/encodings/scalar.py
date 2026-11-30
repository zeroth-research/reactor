"""Scalar encoding translation."""

from reactor_lean.codegen.terms import (
    elem_ty_slug,
    product_type,
    product_type_scalar,
    translate_terms_scalar,
    build_tuple,
    argmax_scalar_name,
)
from reactor_lean.lowering.sorts import (
    dtype_to_lean_type,
    flat_element_type,
    itype_name,
    wire_shape,
)
from reactor_lean.lowering.elements import flat_size, mat_from_scalars, flat_layout
from reactor_lean.codegen.context import LeanContext
from reactor_lean.codegen.letshape import aux_names
from reactor_lean.codegen.encodings.functional import functional_aux
from reactor_lean.codegen.encodings.common import (
    emit_def,
    prepend_recon,
    scalar_bindings_with_recon,
    has_block,
    scalar_eq_name,
)
from reactor import Wire


def _scalar_dom(param: str, wires: "list[Wire]") -> str:
    ty = product_type_scalar(wires) if wires else "Unit"
    return f"({param}: {ty})"


def _unpack_body(param: str, wires: "list[Wire]") -> str:
    """Body of ``unpack_<param>``: extract all flat elements from the wire."""
    layout = flat_layout(wires)
    return build_tuple([layout.wire_accessor(param, s) for s in layout.slots])


def _pack_body(var: str, wires: "list[Wire]") -> str:
    """Body of ``pack``: reconstruct each wire's matrix from flat scalar slots.

    The exact inverse of `_unpack_body`, and it has to be: `update_scalar_eq`
    and the `ScalarRel` bridges all rest on `pack (unpack x) = x`. Both walk
    the one layout, so the round trip is by construction rather than by two
    functions agreeing.
    """
    layout = flat_layout(wires)
    flat_accrs = layout.flat_accessors(var)
    parts = []
    for w in wires:
        offset, size = layout.span(w)
        parts.append(
            mat_from_scalars(flat_accrs[offset : offset + size], wire_shape(w))
        )
    return build_tuple(parts)


def _collect_argmax_variants(terms) -> "list[tuple[str, int]]":
    """Return (elem_ty, n) pairs for each distinct Argmax input shape in terms."""
    seen: set[tuple[str, int]] = set()
    result: list[tuple[str, int]] = []
    for term in terms:
        if itype_name(term.itype) != "Argmax":
            continue
        in_wire = term.read[0]
        n = flat_size(in_wire)
        ety = flat_element_type(in_wire)
        key = (ety, n)
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def _recon_lemma_lines(w) -> "list[str]":
    """Lemma: rebuilding a wire from its own elements gives the wire back.

    `Scalar.update` reconstructs a `Matrix` from the unpacked scalars whenever a
    term needs the whole matrix (`matVecAffine`, say). In `update_scalar_eq`
    that reconstruction sits inside the argument, so the two sides differ by
    exactly `pack (unpack ctrl)` vs `ctrl` and `simp` cannot close the gap
    without this. Built by the same `mat_from_scalars` as the reconstruction
    itself, so the shapes match syntactically.
    """
    shape = wire_shape(w)
    elem = flat_element_type(w)
    m, n = shape.m, shape.n
    slots = [f"c {i} {j}" for i in range(m) for j in range(n)]
    lhs = mat_from_scalars(slots, shape)
    name = f"recon_{elem_ty_slug(elem)}_{m}_{n}"
    return [
        "set_option maxHeartbeats 2000000 in",
        "set_option maxRecDepth 100000 in",
        f"@[simp] theorem {name} (c : {dtype_to_lean_type(w)}) :",
        f"    {lhs} = c := by",
        "  funext i j",
        "  fin_cases i <;> fin_cases j <;> simp",
        "",
    ]


def _argmax_scalar_def_lines(elem_ty: str, n: int) -> "list[str]":
    """Emit a scalar def and simp theorem for argmax over n elements.

    Mirrors ``Relational.Mat.argmax_1d`` step for step -- seeded with
    element 0 and updating on a strict ``<`` so the first maximal index
    wins -- because ``{name}_eq`` below proves the two equal by unfolding
    both. A neutral seed or a non-strict comparison here would either break
    that proof or, worse, keep it provable against an equally wrong matrix
    definition.
    """
    name = argmax_scalar_name(elem_ty, n)
    noncomp = "noncomputable " if elem_ty == "Real" else ""
    params = " ".join(f"(s{i} : {elem_ty})" for i in range(n))
    body = [f"  let b0 : Nat × {elem_ty} := (0, s0)"]
    for i in range(1, n):
        body.append(
            f"  let b{i} : Nat × {elem_ty} := if b{i-1}.2 < s{i} then ({i}, s{i}) else b{i-1}"
        )
    body.append(f"  (b{n-1}.1 : Int)")
    eq_params = " ".join(f"(v 0 {i})" for i in range(n))
    return [
        f"{noncomp}def {name} {params} : Int :=",
        *body,
        "",
        f"@[simp] theorem {name}_eq (v : Matrix (Fin 1) (Fin {n}) {elem_ty}) :",
        f"    {name} {eq_params} = (↑(argmax_1d v 0 0) : Int) := by",
        f"  simp only [{name}, argmax_1d, ↓Matrix.mk_apply, List.ofFn_succ, List.ofFn_zero]",
        "  rfl",
        "",
    ]


def _input_groups(ctx: LeanContext, block: str) -> "list[tuple[str, list]]":
    if block == "init":
        return [("extl_n", ctx.extl_next)]
    return [
        ("ctrl", ctx.ctrl_latched),
        ("extl_l", ctx.extl_latched),
        ("extl_n", ctx.extl_next),
    ]


def scalar_body(ctx: LeanContext, block: str) -> str:
    """The body of `Scalar.<block>`, its matrix reconstructions included, as
    printed before `ctx.shape` reshapes it."""
    recon, bindings, flat = scalar_bindings_with_recon(_input_groups(ctx, block))
    body = translate_terms_scalar(
        getattr(ctx.atom, block),
        bindings,
        ctx.ctrl_next,
        ctx.constants,
        flat_slots=flat,
    )
    return prepend_recon(recon, body)


def scalar_aux(ctx: LeanContext, block: str) -> "list[str]":
    """The blocks `Scalar.<block>` is split into, qualified."""
    return aux_names(ctx.shape, f"Scalar.{block}", scalar_body(ctx, block))


def atom_to_lean_scalar(ctx: LeanContext) -> "tuple[str, list[tuple[str, int]]]":
    """Generate the scalar encoding inside ``namespace Scalar``.

    Returns (source_string, argmax_variants).
    """
    atom = ctx.atom
    noncomp = "noncomputable " if ctx.uses_real else ""
    cod = product_type_scalar(ctx.ctrl_next)

    all_terms = list(atom.init) + list(atom.update)
    argmax_variants = _collect_argmax_variants(all_terms)

    input_groups = [
        ("ctrl", ctx.ctrl_latched),
        ("extl_l", ctx.extl_latched),
        ("extl_n", ctx.extl_next),
    ]

    lines: list[str] = []
    seen_recon: set[tuple] = set()
    for _, wires in input_groups:
        for w in wires:
            if flat_size(w) == 1:
                continue
            key = (wire_shape(w), flat_element_type(w))
            if key in seen_recon:
                continue
            seen_recon.add(key)
            lines.extend(_recon_lemma_lines(w))
    for ety, n in argmax_variants:
        lines.extend(_argmax_scalar_def_lines(ety, n))

    lines += ["namespace Scalar", ""]

    # 1. Unpack functions. `reducible` for the reason the constants are
    #    (`literals.tensor_to_lean_def`): a `decide` over an unpacked input
    #    keeps `unpack_*` in its instance after `simp` has unfolded it in the
    #    proposition, and from Lean v4.34 that stops `simp` there.
    for param, wires in input_groups:
        if not wires:
            continue
        mat_ty = product_type(wires)
        scalar_ty = product_type_scalar(wires)
        body = _unpack_body(param, wires)
        lines.append(
            f"@[simp, reducible] {noncomp}def unpack_{param} ({param} : {mat_ty}) : {scalar_ty} :="
        )
        lines.append(f"  {body}")
        lines.append("")

    # 2. Pack function
    pack_body = _pack_body("r", ctx.ctrl_next)
    out_mat_ty = product_type(ctx.ctrl_next)
    lines.append(f"@[simp] {noncomp}def pack (r : {cod}) : {out_mat_ty} :=")
    lines.append(f"  {pack_body}")
    lines.append("")

    # 3. Scalar init / update
    decl = f"@[simp] {noncomp}def"
    lines += emit_def(ctx, decl, "init", _scalar_dom("extl_n", ctx.extl_next),
                      cod, scalar_body(ctx, "init"))
    upd_dom = " ".join(_scalar_dom(p, w) for p, w in input_groups)
    lines += emit_def(ctx, decl, "update", upd_dom, cod,
                      scalar_body(ctx, "update"))

    lines.append("end Scalar")
    return "\n".join(lines), argmax_variants


def _split_cascade(cascade: "list[str]") -> "list[str]":
    """The closing tactics of a `*_scalar_eq` whose definitions are split
    into blocks (`letshape`), as two whole alternatives.

    Unfolded, a split definition is the same term as an unsplit one but for
    the auxiliary proofs its `Fin` literals carry (`update_b0._proof_1`
    where it was `update._proof_1`), and that is enough for `simp` to stop
    reading `Matrix.mk f 0 0` and `(if c then A else B) 0 0` in some of them:
    the cascade then leaves an `if` it used to close. Splitting the `if`s
    closes those, before the cascade in some modules and after it in others,
    and doing it in the wrong one leaves goals neither closes; so each order
    is tried whole, and the first that closes everything is kept.
    """
    body = [line[2:] for line in cascade]
    split = "split_ifs <;> first | rfl | simp_all | omega | (dsimp only; simp_all)"
    first = body + [f"all_goals try ({split})", "done"]
    # `split_ifs` can leave a branch whose two conditions contradict, the
    # functional and the scalar side's tests of one comparison
    second = (["try (split_ifs <;> simp_all)"] + body
              + ["all_goals try omega", "done"])

    def alt(lines: "list[str]") -> "list[str]":
        return ["  | (" + lines[0]] + ["     " + l for l in lines[1:-1]] + [
            "     " + lines[-1] + ")"]

    return ["  first"] + alt(first) + alt(second)


def to_lean_scalar_equiv(
    ctx: LeanContext,
    argmax_variants: "list[tuple[str, int]]",
) -> str:
    """Generate theorems proving init/update = pack ∘ Scalar.init/update ∘ unpack."""
    lines: list[str] = []

    def _var(binder: str) -> str:
        return binder.split(" : ")[0].strip("( )")

    def _call_arg(param: str, wires) -> str:
        return f"(Scalar.unpack_{param} {param})" if wires else param

    argmax_eq_lemmas = [
        f"{argmax_scalar_name(ety, n)}_eq"
        for ety, n in argmax_variants
    ]

    def _proof(
        binders: "list[str]",
        func_name: str,
        scalar_args: "list[str]",
        simp_extras: "list[str]",
    ) -> "list[str]":
        vars_ = [_var(b) for b in binders]
        scalar_call = f"Scalar.{func_name} {' '.join(scalar_args)}"
        rhs = f"Scalar.pack ({scalar_call})"
        aux = scalar_aux(ctx, func_name) + functional_aux(ctx, func_name)
        simp_names = (
            ["Scalar.pack", f"Scalar.{func_name}", func_name]
            + aux
            + simp_extras
            + argmax_eq_lemmas
            + ["Fin.cons_zero", "Fin.cons_succ"]
        )
        cascade = [
            "  try rfl",
            # Enumerate the matrix indices first. `Fin.fin_one_eq_zero` alone
            # only collapses a `Fin 1`, so a wire with several elements is
            # left with a `match i, j with ...` on a symbolic `i`; and once an
            # earlier step has introduced `i`/`j`, a later `funext` can no
            # longer fire, so the general form has to come before the narrow
            # ones rather than after.
            "  try (apply Prod.ext <;> funext i j <;> fin_cases i <;> fin_cases j <;> simp)",
            "  try (funext i j <;> fin_cases i <;> fin_cases j <;> simp)",
            "  try (apply Prod.ext <;> funext i j <;> simp [Fin.fin_one_eq_zero])",
            "  try (funext i j; simp [Fin.fin_one_eq_zero])",
            "  try simp [Fin.fin_one_eq_zero]",
            # The scalar side repacks a 1×1 wire as `Matrix.mk fun _ _ => w 0 0`,
            # and the matrix side hands `w` itself to an operator that
            # consumes the whole matrix (`matVecAffine ... w`). Neither
            # `fin_cases` nor `Fin.fin_one_eq_zero` touches the argument, so
            # what is left is `op w 0 0 = op (Matrix.mk fun _ _ => w 0 0) 0 0` --
            # true, and closed only by rewriting the repacked wire back into
            # the wire. Over every goal: with two or more wires `Prod.ext`
            # leaves one per component, each with its own copy of the residue.
            "  all_goals try simp [← Matrix_1_1_eq]",
        ]
        if aux:
            cascade = _split_cascade(cascade)
        return [
            # `fin_cases` enumerates every index of every wire, so the cost
            # grows with the state width: a 32-wide module exceeds the default
            # budget. Raised per theorem rather than file-wide.
            "set_option maxHeartbeats 2000000 in",
            "set_option maxRecDepth 100000 in",
            f"theorem {scalar_eq_name(func_name)} : ∀ {' '.join(binders)},",
            f"    {func_name} {' '.join(vars_)} = {rhs} := by",
            f"  intro {' '.join(vars_)}",
            f"  simp only [{', '.join(simp_names)}]",
            *cascade,
        ]

    input_groups = [
        ("ctrl", ctx.ctrl_latched),
        ("extl_l", ctx.extl_latched),
        ("extl_n", ctx.extl_next),
    ]

    if has_block(ctx, "init"):
        init_binder = f"(extl_n : {product_type(ctx.extl_next)})"
        extl_n_arg = _call_arg("extl_n", ctx.extl_next)
        extras = ["Scalar.unpack_extl_n"] if ctx.extl_next else []
        lines.extend(_proof([init_binder], "init", [extl_n_arg], extras))
        lines.append("")

    if has_block(ctx, "update"):
        binders = [
            f"({p} : {product_type(w) if w else 'Unit'})" for p, w in input_groups
        ]
        scalar_args = [_call_arg(p, w) for p, w in input_groups]
        extras = [f"Scalar.unpack_{p}" for p, w in input_groups if w]
        lines.extend(_proof(binders, "update", scalar_args, extras))
        lines.append("")

    return "\n".join(lines)
