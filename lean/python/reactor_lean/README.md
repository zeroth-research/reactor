# `reactor_lean` — Lean 4 Certificate Generation

`uv run reactor` takes a reactive module and a property of it, and ends with a
Lean project in which `lake build` checks a proof of the property. The proof
rests on a certificate: an inductive invariant, and for a Büchi property
also a ranking function. `reactor` takes the certificate as given
(`--invariant`, `--ranking`). The pipeline does not trust a certificate,
whoever wrote it. It is written into the project, and Lean checks it.

## The pipeline, stage by stage

`cli.main` runs the stages in this order. Each one names the code that
does it and the section of this file that covers it in full.

### 1. Input (`parse/module.py`)

The input is a Python file: the module is the `reactor.Module` that its
`module()` (or `-d NAME`) returns. Returning
`parse.Named(module, {"x": var})` instead adds names to write claims in.
A Gymnasium environment comes in this way, through `reactor.gym`.

`parse.load` returns a `parse.Problem`: the module, the source text and
the names.

### 2. The claim (`cli/`, `parse/names.py`)

The property goes under the flag of its proof rule:

- `--safety P` claims `G P`, that `P` holds in every reachable state. The
  certificate is an invariant that implies `P`.
- `--buchi P` claims `G F P`, that `P` holds infinitely often. The
  certificate is an invariant and a ranking function.

`P` is SMT-LIB written in the input's names, and so are the assumptions
on the inputs (`--extl-assume`, or `--extl-assume-init` and
`--extl-assume-update` for each block's own), `--invariant` and
`--ranking`. For example, `(X x)` is `x` after the round
and `(X @intf.N)` is interface variable N by position. See [Writing a claim
on the command line](#writing-a-claim-on-the-command-line) for the full
spelling. This stage translates the names to the internal `s{i}`, `e{i}`
and `el{i}`, and everything after it uses those.

### 3. Reactive module (`reactor.Module`)

The module is the IR: `init` and `update` in SSA form over typed matrix
wires ([Reactive Module IR](#reactive-module-ir)). Before any Lean is
written, `lean_gaps` refuses an operator with no Lean form.

### 4. Lean certificate (`proof/render.py`, `parse/`, `proof/from_ir.py`)

These steps turn the given predicates into the certificate:

- The predicates are parsed once: `parse.predicates.read_predicates` reads them
  into reactor's own terms, the IR the module is written in, over the
  module's wires -- the Python predicate syntax first and SMT-LIB for the
  rest.
- That parse is printed as Lean by `render_certificate` (`from_ir`), into a
  `LeanCertificate`: the definitions in `Data.lean`. An Int numeral compared
  with a Real is `(2 : Real)`, and a nested `and`, `or`, `+` or `*` is
  printed flat.
  `Certificate.lean` is the same text for every certificate of a safety
  property, and for every certificate of a Büchi one.

### 5. Lean project (`project/`, `codegen/encodings/`, `templates/`)

`create_project` writes the project to `-o DIR -p NAME`:

```
NAME/
  System.lean, System/          the module in four encodings: functional,
                                relational, scalar and scalar-relational,
                                each tied to the functional one by
                                equivalence theorems
  Certificate/Data.lean         the certificate: init_pre, update_pre, P,
                                inv, ranking
  Certificate/Module.lean       RM and lts, the module as a ReactiveTS and
                                its transition system: fixed text
  Certificate/Proofs.lean       the obligations, each stated again and proved
                                by `sorry`, for a prover to replace
  Certificate/Certificate.lean  the proof rule's obligations, each taken from
                                Proofs.lean: fixed text, one per kind of
                                property
  dbg/                          the module as printed, and a copy of the input
  lakefile.toml, lean-toolchain
```

The Lean library the project is stated in is not part of it: the lakefile
requires the `ReactLib` package of [ReactLib][ReactLib], in its own
directory of that repository.

| Package | Library | Modules | Contents |
|---------|---------|---------|----------|
| `ReactLib` | `Spec` | `Spec.LTL` | LTL formulas and their semantics |
| | `Relational` | `Relational.Mat`, `.Basic`, `.ReactiveTS`, `.ProofRules` | matrices, transition systems, ReactiveTS, the proof rules (`rule_globally`, `rule_buchi`) |

By default they are git requires at `project/lakefile.py`'s
`REACTLIB_REV`. With `REACTLIB` set to a ReactLib checkout they
are path requires on it instead, which is how to change the library and the
generator together; `reactor` refuses a `REACTLIB` that is not a
checkout before it writes anything. `just` sets it to the checkout beside
this repository when there is one, and the tests' Lake project
(`tests/lean`) requires `ReactLib` from it.

With `REACTOR_LAKE_CACHE` set to a Lake package cache -- Mathlib and Cslib,
fetched and built once -- the project is written to build against
it: `.lake/packages` is a link to the cache's packages, and
`lake-manifest.json` is made from the cache's, so the first `lake build`
compiles only the project rather than Mathlib too
(`project/lake_cache.py`). `reactor` refuses a `REACTOR_LAKE_CACHE` that is
not a cache, or that does not hold what the lakefile requires from git at
its revision, before it writes any of the project; `just` sets it to
`.lake` at the top of this repository.

[ReactLib]: https://github.com/zeroth-research/ReactLib

The certificate in `Data.lean` is the one given by `--invariant` and
`--ranking`. What is not given is left open: `P` and `ranking` as
`sorry`, the invariant and the assumptions on the inputs as `True`.

`--cert-file PATH.lean` writes a self-contained certificate instead, with
the relational and scalar encodings beside it, and the run ends there.
[What gets generated](#what-gets-generated) has the details.

### 6. The proofs

`reactor` states the obligations and proves none of them: each is `sorry`
in `Proofs.lean`, and lake reports a `sorry` as a warning and builds. The
run stops at the project. Proving the obligations -- and `lake build
Certificate`, which is what the result rests on, Lean checking them against
the module's encoding -- is a prover's: it writes `Proofs.lean`. See [What a certificate
rewrites](#certificate-generation-proofrenderpy).

## Checking a change to the pipeline

Record each of these at the commit before the change and after it, and
compare; every difference must be one the change means.

- **Goldens**: `tests/test_pipeline_golden.py`; `REACTOR_UPDATE_GOLDEN=1`
  rewrites them.
- **Suites**: `just lean-test` (`uv run pytest -m 'not slow' -q` from
  `lean/`), and `just test-lean` for the lake builds after any change to
  the generated Lean.
- **Encodings against the module**: after a change to an encoder or to the
  op table, `tests/lean/test_lean_agree.py` (`-m slow`, a minute) runs every
  module of the suite's corpus on random inputs and holds the Lean encoding
  to `reactor.eval`, the interpreter. The equivalence theorems cannot catch
  an encoder that is wrong on every side at once; this can.

The rest of this file is the reference, starting from the IR.

---

## Reactive Module IR

A **`Module`** is the top-level object.  It has:

- **`ctrl`** — the module's mutable state, as a sequence of `Var`s.  A `Var`
  stands for its *latched* wire (the value from the previous step), and
  `X(v)` is its *next* wire, which `update` writes.
- **`extl`** — external/environment inputs, also a sequence of `Var`s.
- **atoms** — currently always a single atom (the combinational logic block).
  Each atom has an **`init`** term list and an **`update`** term list.

A **`Wire`** carries a `Sort` (`Bool`, `Int`, `Real`, `BitVec`) and a shape,
always 2-D here: `[1, 1]` = scalar, `[1, n]` = row vector, `[m, n]` = matrix.

A **`Term`** is one SSA node: a single operation drawn from a theory
namespace of `reactor.tensor` (`bool`, `int`, `real`, `word`, ...),
reading from some wires (`term.read`) and writing one output wire
(`term.write[0]`).  The term lists form a topologically-sorted dataflow
graph.

---

## Module Files

The rows run from the bottom layer up: a package imports only the packages
above it in the table. `tests/test_layering.py` holds every module to its
layer.

| Package | What it holds |
|------|------|
| `errors` | `Refused`, the error a run is refused with, which every layer raises; it imports nothing of `reactor_lean` |
| `lowering/` | What every backend reads of a module besides its terms: `sorts` (sorts and shapes of wires, the Lean types they print as, and a constant as the exact number every backend states), `elements` (tuple accessors, `flat_layout`, the row-major element order every scalar encoding shares, and `ModuleWires`, the module's wires in the order everything numbers them), `ops` (the op table: one row per theory variant, one column per backend) |
| `codegen/` | The module as Lean text: `context` (`LeanContext`, what every encoding of one module shares, and `lean_context`, which refuses a module with no Lean form, as `lean_gaps` finds it), `literals` (constants as Lean text, `ConstantRegistry`), `terms` (term lists → the functional and scalar encodings' `let`-binding bodies), `encodings/` (`ModuleToLean4` and one module per encoding: `functional`, `scalar`, `relational`, which holds the shape both relational ones have; and `common`, what the scalar ones share) |
| `parse/` | Reading the input: `Claim` and `Certificate` (what is claimed of the module and what certifies it, as text), `module` (`load`, the module file as a `Problem`; `Named`, a module with names for its variables), `names` (a claim's names, translated to the internal ones), and a predicate's text: `dsl` (the Python predicate syntax), `sexpr` and `smtlib` (SMT-LIB into reactor's terms), `formula` (`Formula`, a predicate in reactor's terms), `predicates` (the parser: `parse_predicate`, and `read_predicates`, a claim's and its certificate's) |
| `project/` | The generated project on disk: `names` (the files and modules it is made of), `templates` (the Jinja environment), `lakefile` (its dependencies), `lake_cache` (the built packages it can share), `main_lean` (the `--executable` program), and `scaffold`, which writes it (`create_project`, the `ENCODINGS` table), the certificate's files as the text it is handed |
| `proof/` | The certificate as Lean: `render` (`lean_certificate`, a claim's predicates parsed and printed; `render_certificate`, `LeanCertificate`, the project's `certificate_files` and the `--cert-file` one), `from_ir` (a `parse.Formula` printed as Lean) |
| `cli/` | `uv run reactor`: `main` runs the stages in order -- `parse.load` and `claim_from_flags` (the module and what is to be proved of it), the certificate rendered, `generate` (the project) or `standalone` (`--cert-file`); `args` is the command line (`build_parser`, the flags, one `add_*` per group; the rules about which go together; `Settings`, what `parse_args` reads them into) |

---

## Type Mapping (`lowering/sorts.py`)

`dtype_to_lean_type(wire, simple_types=False)` maps a wire's sort to Lean.
A sort has a shape `[m, n]` and an element type, which `lean_elem_type`
prints: `Bool`, `Int`, `Real` (the module's floats, read as reals) or
`(BitVec w)` for a word of `w` bits.

| Sort | Lean type (default) | Lean type (`simple_types=True`) |
|---|---|---|
| `Bool([1, 1])` | `(Matrix (Fin 1) (Fin 1) Bool)` | `Bool` |
| `Int([1, 1])` | `(Matrix (Fin 1) (Fin 1) Int)` | `Int` |
| `Real([1, 1])` | `(Matrix (Fin 1) (Fin 1) Real)` | `Real` |
| `Word(w, [1, 1])` | `(Matrix (Fin 1) (Fin 1) (BitVec w))` | `(BitVec w)` |
| any, `[m, n]` | `(Matrix (Fin m) (Fin n) T)` | the same |

All intermediate values are Mathlib's `Matrix (Fin m) (Fin n) T`, even when
scalar.  This keeps the algebra uniform.  A module that computes with `Real`
has every definition of its blocks `noncomputable`: Mathlib's `Real` divides
and decides its comparisons classically, which Lean cannot compile (a
constant `1.5` is `((3 : Real) / 2)`).

**`product_accessor(pos, total)`** builds right-nested product accessors:
- `total=1` → `""` (value itself)
- `total=2` → `.1`, `.2`
- `total=3` → `.1`, `.2.1`, `.2.2`

---

## `LeanContext` (`codegen/context.py`)

Created once per module; shared across all code generators.  It extracts:

- `extl_latched`, `extl_next`, `ctrl_latched`, `ctrl_next` — the four wire
  groups.
- `constants` — a `ConstantRegistry` that gives each matrix constant, and
  each 1×1 `Real` one, a top-level `@[simp, reducible] def c0`; a 1×1
  `Bool`, `Int` or word constant is inlined where it is read.
- `init_groups`, `update_groups` — what each block reads, as
  `(name, wires)` groups in the order every encoding binds them:
  `extl_n` for `init`; `ctrl`, `extl_l`, `extl_n` for `update`.
- `init_wire_names`, `update_wire_names` — `dict[wire_id, lean_accessor]`
  mapping each input wire to its Lean expression (e.g. `"ctrl.1"`).
- `uses_real` — True if any wire is `Real`; then `noncomputable`, what each
  definition of the blocks starts with, is `"noncomputable "`.

`bind_wires(params)` builds the wire-id → accessor dict from a list of
`(param_name, [wire, ...])` pairs.

---

## Encoding 1 — Functional (`codegen/terms.py`, `codegen/encodings/functional.py`)

`translate_terms_lean(terms, input_bindings, block_outputs, constants)` produces a
Lean function body as a string of `let` bindings followed by the output tuple:

```lean
  let x0 : (Matrix (Fin 1) (Fin 1) Bool) := (Matrix.mk fun _ _ => decide (ctrl.1 0 0 < ctrl.2 0 0))
  let x1 : (Matrix (Fin 1) (Fin 1) Int) := (Matrix.mk fun _ _ => (1 : Int))
  ...
  (x6, x5)
```

Each term is looked up in the op table's `mat` column
(`lowering.ops.mat_emitter`, keyed by theory and variant name).  Operations
produce 1×1 `Matrix` values even for scalar results — conditions extract
`0 0`, boolean ops wrap in `Matrix.mk fun _ _ => ...`.  Non-scalar ops
(`MatMul`, as Mathlib's `*`, `Linear`, `ReLU`) use their native matrix
forms.  Every matrix built from its entries is a `Matrix.mk`
(`lowering.sorts.mat_mk`), never a bare lambda: to `simp` and instance
search a bare `fun i j => …` is a function, not a matrix.  `Matrix.mk` is
ReactLib's, not Mathlib's (`Relational.Mat` says why).

`functional.atom_to_lean_functional(ctx)` wraps the body into:

```lean
@[simp] def init (extl_n: Unit) : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int) := ...
@[simp] def update (ctrl: ...) (extl_l: ...) (extl_n: ...) : ... := ...
```

---

## Encoding 2 — Scalar (`codegen/terms.py`, `codegen/encodings/scalar.py`)

`translate_terms_scalar` is like `translate_terms_lean`, but over the
entries of the wires rather than the wires: each parameter and the result
are flat tuples with one component per entry (`product_type_scalar`, in
the order `lowering.elements.flat_layout` gives), and a 1×1 wire is its
bare element (`Bool`, `Int`, `Real`, `BitVec w`) rather than a 1×1 matrix:

```lean
namespace Scalar
@[simp] def update (ctrl: Int × Int) (extl_l: Unit) (extl_n: Unit) : Int × Int :=
  let x0 : Bool := (decide (ctrl.1 < ctrl.2))
  let x1 : Int := (1 : Int)
  let x2 : Int := (ctrl.1 + x1)
  ...
  (x7, x8)
end Scalar
```

A wire with more than one entry is still a `Matrix` inside the body
(`MatMul`, `Linear` and the like read and write matrices).
`codegen.encodings.common.scalar_bindings_with_recon` builds the input
bindings: a one-entry wire is bound to its component of the tuple
(`ctrl.1`), and a wider one to a `let` that rebuilds its matrix from its
components (`Matrix.mk fun i j => match i, j with | 0, 0 => ctrl.1 | …`).

**Equivalence theorems** (`to_lean_scalar_equiv`) connect the scalar and
functional encodings:

```lean
@[simp, reducible] def unpack_ctrl (ctrl : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int)) : Int × Int :=
  (ctrl.1 0 0, ctrl.2 0 0)

@[simp] def pack (r : Int × Int) : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int) :=
  ((Matrix.mk fun _ _ => r.1), (Matrix.mk fun _ _ => r.2))

theorem update_scalar_eq : ∀ (ctrl : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int)) (extl_l : Unit) (extl_n : Unit),
    update ctrl extl_l extl_n = Scalar.pack (Scalar.update (Scalar.unpack_ctrl ctrl) extl_l extl_n) := by
  intro ctrl extl_l extl_n
  simp only [Scalar.pack, Scalar.update, update, Scalar.unpack_ctrl]
  try rfl
  try (apply Prod.ext <;> funext i j <;> fin_cases i <;> fin_cases j <;> simp)
  ...
  all_goals try simp [← Matrix_1_1_eq]
```

`Scalar.unpack_*` reads a group's entries out into its flat tuple, and
`Scalar.pack` builds the state's matrices back from the result's. For a
wire with more than one entry, a `recon_<elem>_<m>_<n>` lemma, also in the
`simp only` list, states that the matrix rebuilt from its entries is the
matrix itself. The proof enumerates every index of every wire
(`fin_cases`), or, for a 1×1 wire, rewrites by `Fin.fin_one_eq_zero`
(every `i : Fin 1` equals `0`).

**The scalar encoding is a file of its own**: `System/Scalar.lean` in a
project, `<Name>Scalar.lean` beside a `--cert-file` certificate. It
imports the functional encoding, and holds `namespace Scalar` and the
equivalence theorems.

---

## `ModuleToLean4` (`codegen/encodings/__init__.py`)

The main entry point.  Takes the module's `LeanContext`: `lean_context(module)`,
which refuses a module with no Lean form, or `LeanContext(module)` unchecked.

| Method | Returns |
|--------|---------|
| `to_lean_functional()` | Constants block + `init`/`update` defs (`System/System.lean`) |
| `to_lean_mat_rel()` | `namespace Rel`, the matrix-domain relational encoding (`System/Rel.lean`) |
| `to_lean_scalar()` | `namespace Scalar` block + equivalence theorems (`System/Scalar.lean`) |
| `to_lean_rel()` | `namespace ScalarRel`, the scalar-relational encoding (`System/ScalarRel.lean`) |
| `to_lean_scalar_equiv()` | `init_scalar_eq` / `update_scalar_eq` theorems |

Each wraps the function of its encoding's module that prints the bare
block -- `atom_to_lean_functional`, `atom_to_lean_scalar`,
`atom_to_lean_mat_rel`, `atom_to_lean_rel` -- each taking the
`LeanContext`.

The project writes one file per row of `project.scaffold.ENCODINGS`, each
printed by the row's `producer`, a `ModuleToLean4.to_lean_*` method.

---

## Certificate Generation (`proof/render.py`)

A **certificate** adds five predicates and a proof skeleton on top of the
module encoding.  The predicates are SMT-LIB over `s0..`, `e0..`, `el0..`
(internally; on the command line the same variables are spelled
`(X @intf.0)`, `(X @extl.0)`, `@extl.0`, see "Writing a claim on the command
line" below)
(`parse.Claim` and `parse.Certificate`). `read_predicates`
parses them against the module, and `render_certificate` prints them as
Lean `fun` expressions into a `LeanCertificate`; it is the only place they
are printed. A predicate that is `None` becomes a `True` / `sorry`
placeholder.

`certificate_files(ctx, lean_cert)` renders the project's four
files:

1. `Data.lean`: `init_pre`, `update_pre`, `inv`, `P`, `DecidablePred P`,
   `ranking`.
2. `Module.lean`: `def RM`, wiring `init`/`update` and the preconditions into
   a `ReactiveTS`, and `def lts`, its transition system.
3. `Proofs.lean`: `init_inv_proof`, `step_inv_proof` and `hrank_proof` (or
   `inv_imp_P_proof`), each obligation stated again and proved by `sorry`.
4. `Certificate.lean`: `init_inv`, `step_inv` and `hrank` (or `inv_imp_P`),
   each `exact` its `_proof`; `hinv`; and `buchi` (or `safety`).

`generate_certificate_lean(ctx, lean_cert, module_inline=...)` is the
`--cert-file` certificate: all four in one file, the module inlined.

**Wire bindings in certificates:**  State is accessed as `s`, externals as
`e.1` (latched) and `e.2` (next).

**Where Lean text comes from.** Jinja templates (`templates/project/`) render
the files and their fixed structure: the project skeleton, `Data.lean`,
`Module.lean`, `Proofs.lean`, the certificate. Python renders expressions and
the parts whose shape follows the module: the encodings (`codegen/encodings/`)
and the predicates (`render_certificate`). A piece both a project and a
`--cert-file` certificate need is one template partial, rendered by both
(`Certificate/_defs.lean.j2`, the five definitions;
`Certificate/_module.lean.j2`, `RM` and `lts`; `Certificate/_proofs.lean.j2`,
the obligations stated again and proved), and a name or a text more than one
file uses is one constant in `project/names.py`.

**What a certificate rewrites.** Everything that changes with the module or
its certificate is in `Certificate/Data.lean` and `Certificate/Proofs.lean`;
`Certificate/Module.lean` is fixed text, and `Certificate/Certificate.lean` is
fixed text, one per kind of property, so the two can be rewritten -- by
`reactor`, by a prover or by hand -- without them. `RM` leaves its types to Lean
(`({ ... } : ReactiveTS _ _)`), which reads them off `init_pre` and
`update`, so `Module.lean` names none of the module's. `Proofs.lean` states
each obligation again, so a proof of it is complete in one file, and
`Certificate.lean` takes it with `exact`, which checks the two statements
agree: a `Proofs.lean` that proves something else does not build, and the
certificate trusts nothing in it.

### `read_predicates` / `render_certificate`

`read_predicates` parses and refuses a predicate by the flag it came from;
`render_certificate(q)` translates the terms, with repeated subterms
`let`-bound, which Lean reads the same once `simp` has zeta-reduced the
`let`s. Every certificate is printed through it, by
`proof.render.lean_certificate(module, claim, cert)`; `certificate_files` renders
the project's `Data.lean`, `Module.lean`, `Proofs.lean` and
`Certificate.lean` from it, and `create_project` writes that text as it is.

---

## Key Lemmas (in `Relational.Mat`)

| Lemma | Effect |
|-------|--------|
| `Matrix.mk_apply` | Read an entry of a matrix built from its entries |
| `add_Matrix_apply`, `sub_Matrix_apply`, `neg_Matrix_apply`, `mul_Matrix_apply`, `zero_Matrix_apply`, `transpose_Matrix_apply` | Reduce Mathlib's `+`, `-`, `*`, `0`, `Matrix.transpose` to pointwise scalar ops |
| `Matrix_1_1_lt_iff`, `_eq_iff`, `_le_iff`, `_ne_iff` | Collapse `(m : Matrix (Fin 1) (Fin 1) T) 0 0 op n` to bare scalar comparison |
| `Matrix_ite_apply` | Read an `if` between matrices at an entry |
| `Fin.sum_univ_one/two/three` | Reduce finite sums |

The lemmas that read an entry are pre-lemmas (`simp↓`), proved by `id rfl`;
`Relational.Mat` says why. Mathlib's own `Matrix.add_apply` and the like are
`rfl` lemmas, which a `dsimp` over generated matrices has to leave out.

---

## `uv run reactor` CLI (`cli/`, `project/`)

`reactor` is the command-line tool that drives the pipeline: Python module
→ Lean project or standalone certificate files, with the certificate as
given.

### Module file format

```python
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
```

To write claims in the module's own names (`--safety "(<= (X x) 9)"`), return
`reactor_lean.parse.Named(module, {"x": state})` instead of the bare module.

### Common invocations

```bash
# Bare Lean project: `P` and `ranking` left as sorry, the invariant and the
# assumptions on the inputs `True`
uv run reactor mymodule.py -o out/ -p MyProject

# Specify the property to prove (SMT-LIB 2 Bool over the state after a round: `(X @intf.N)`). Which flag it
# goes under is the choice of proof rule -- see "Safety or Büchi" below.
uv run reactor mymodule.py --buchi "(= (X @intf.0) 0)" -o out/ -p MyProject
uv run reactor mymodule.py --safety "(<= (X @intf.0) 10)" -o out/ -p MyProject

# Also supply invariant and ranking manually
uv run reactor mymodule.py --buchi "(= (X @intf.0) 0)" \
    --invariant "(and (>= (X @intf.0) 0) (<= (X @intf.0) 10))" \
    --ranking   "(ite (= (X @intf.0) 0) 0 (X @intf.0))" \
    -o out/ -p MyProject

# A safety certificate is an invariant alone -- no ranking function exists
uv run reactor mymodule.py --safety "(<= (X @intf.0) 10)" \
    --invariant "(and (>= (X @intf.0) 0) (<= (X @intf.0) 10))" \
    -o out/ -p MyProject

# Standalone self-contained certificate (no project scaffold)
uv run reactor mymodule.py --buchi "(= (X @intf.0) 0)" --cert-file out/MyCert.lean
# → writes out/MyCert.lean  (certificate)
# → and out/MyCertRel.lean, out/MyCertScalar.lean, out/MyCertScalarRel.lean
#   (the other encodings + equivalence theorems)
```

### What gets generated

**Full project** (`-o`, `-p`):

```
<output_dir>/<ProjectName>/
  lakefile.toml
  lean-toolchain
  System.lean                 # root: imports the encodings
  System/
    System.lean               # functional encoding of init/update
    Rel.lean                  # relational encoding + equivalence theorems
    Scalar.lean               # scalar encoding + equivalence theorems
    ScalarRel.lean            # scalar-relational encoding + equivalence theorems
  Certificate.lean            # re-export shim
  Certificate/
    Data.lean                 # certificate predicates
    Module.lean               # RM and lts (fixed text)
    Proofs.lean               # the obligations, stated again, proved by `sorry`
    Certificate.lean          # obligations, each from Proofs.lean (fixed text)
  dbg/                        # system.txt (the module) and a copy of the input
  Main.lean                   # only with --executable
```

**Standalone certificate** (`--cert-file path/Name.lean`):

```
path/Name.lean               # self-contained: init/update + certificate
path/NameRel.lean            # relational encoding + equivalence theorems
path/NameScalar.lean         # scalar encoding + equivalence theorems
path/NameScalarRel.lean      # scalar-relational encoding + equivalence theorems
```

The three beside it import `Name` by the module name Lake gives it: its
path from the nearest directory above with a lakefile, so `Certs.Name` for
`tests/lean/Certs/Name.lean`, or plain `Name` with no lakefile above.

### Safety or Büchi

The property comes in under one of two flags, and the choice is not a label:
it decides which proof rule the certificate is built on, and so what the
certificate consists of.

| | `--safety P` | `--buchi P` |
|---|---|---|
| proves | `G P` — `P` in every reachable state | `G (F P)` — `P` infinitely often |
| proof rule | `rule_globally` | `rule_buchi` |
| certificate | an invariant that **implies** `P` | an invariant **and** a ranking function that decreases wherever `P` is false |
| obligations | `init_inv`, `step_inv`, `inv_imp_P` | `init_inv`, `step_inv`, `hrank` |
| `--ranking` | rejected — there is nowhere to put one | the other half of the certificate |

`reactor` generates the project from whatever predicates were supplied, and
the two flags say which certificate to emit. `--safety` and `--buchi` are
mutually exclusive.

The distinction is not academic. Countdown starts at 100 and counts down, so
`(= (X @intf.0) 0)` is reached over and over — true under `--buchi`, and false under
`--safety` at step 0.

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `-o` / `--output-dir` | `.` | Where to create the project |
| `-p` / `--project-name` | `Rea` | Lean package name |
| `-d` / `--module-def` | `module` | Name of the factory function in the Python file |
| `--safety` | — | SMT-LIB 2 Bool over `(X @intf.0)..(X @intf.N-1)` (or names, see below), to hold in every reachable state (`G P`) |
| `--buchi` | — | SMT-LIB 2 Bool over `(X @intf.0)..(X @intf.N-1)` (or names, see below), to hold infinitely often (`G (F P)`) |
| `--extl-assume` | — | SMT-LIB 2 Bool assumption on the inputs of every round: the certificate's `init_pre` and `update_pre` |
| `--extl-assume-init` | — | The assumption on the inputs `init` reads alone (`init_pre`); not with `--extl-assume` |
| `--extl-assume-update` | — | The assumption on the inputs `update` reads alone (`update_pre`); not with `--extl-assume` |
| `--invariant` | — | SMT-LIB 2 Bool invariant |
| `--ranking` | — | SMT-LIB 2 Int ranking (`--buchi` only) |
| `-x` / `--executable` | — | Add `Main.lean`, the module as a program; not with `--cert-file` |
| `--cert-file` | — | Write standalone `.lean` file instead of full project |

### Writing a claim on the command line

`--safety`, `--buchi`, the `--extl-assume` flags, `--invariant` and
`--ranking` are written in the reactive module's own terms. The internal
names `s0`, `e0`, `el0`, … are refused there; `s`, `e` or `el` alone is a
name like any other, which the module may give.

| surface (SMT-LIB) | surface (Python DSL) | means |
|---|---|---|
| `(X v)` | `X(v)` | the value of `v` after the round, for a name `v` the input gives |
| `(X @intf.N)` | `X(@intf.N)` | the same, for interface variable N by position |
| `(X @extl.N)` | `X(@extl.N)` | the input N read in the round |
| `v` | `v` | a bare input name: the input of the round before |
| `@extl.N` | `@extl.N` | the same, by position |

An interface variable's latched value cannot be named yet. A name like `x`
comes from an input that provides one (a module file returning
`reactor_lean.parse.Named(module, {"x": var})`); `@intf.N` works for any
module. A name is ASCII letters, digits and `_`, not beginning with a
digit, so that both dialects read it alike: the Python DSL would read
`u-1` as a difference. A run prints one `.. --FLAG, in internal names: ...` line
per claim flag it was given. Everything past the command line (`Claim`,
`Certificate`, Lean) still uses the internal names below.

### State variable naming in SMT-LIB predicates (internal)

`ctrl` wires are named `s0`, `s1`, … in left-to-right order (matching the
`vars` list passed to `Module.sequential`).  For tuple/matrix wires, use
SMT-LIB tuple selectors: `((_ tuple.select 0) s0)`.  External inputs are
`e0..eM-1` (next) and `el0..elM-1` (latched).

## Adding a New Op (`lowering/ops.py`)

Every backend dispatches through one table, so an op is added in one place:
a row in `lowering.ops.OPS` giving its name, the theories that expose it,
and a cell for each of `mat` and `scalar`.  A cell is an
emitter, or `ViaMat`/`Inline`/`Unsupported` saying why it is not one —
`Unsupported`'s reason is what the caller is told when it hits the gap.

`scripts/op_table.py` (run from `lean/`) prints the whole matrix and every gap in it.
`tests/test_lean_ops.py` checks the table against `reactor.tensor`'s theories
in both directions: a variant a theory gained but the table has not fails there, and
so does a row no theory backs.

---

## Adding a New Encoding

1. Add a translation function in `codegen/terms.py` (or a new file) analogous to
   `translate_terms_lean`.  It receives `input_bindings: dict[wire_id, str]` and
   returns a Lean body string.
2. Add a module under `codegen/encodings/` that wraps the result in the
   appropriate namespace / function signature, and a method on
   `ModuleToLean4` (`codegen/encodings/__init__.py`) that calls it.
3. Optionally add an equivalence theorem connecting the new encoding to the
   existing functional one.
4. Give it a row in `ENCODINGS` (`project/scaffold.py`) to be written into
   the project.

If the new encoding is *relational* — a per-slot body def, a per-slot
relation, and a conjunction over them — do not spell that shape a third
time: build a `RelSyntax` and a `RelBlock` and call `emit_rel_block`, as
`Rel` and `ScalarRel` do (`codegen/encodings/relational.py`). It takes
what a slot is (its type and its projection out of a state) and the
functional counterpart each body is proved equal to; the body producer
stays yours.
