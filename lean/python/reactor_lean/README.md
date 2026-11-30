# `reactor_lean` — Lean 4 Certificate Generation

`uv run reactor` takes a reactive module and a property of it, and ends with a
Lean project in which `lake build` checks a proof of the property. The proof
rests on a certificate: an inductive invariant, and for a Büchi property
also a ranking function. `reactor` takes the certificate as given
(`--invariant`, `--ranking`). The pipeline does not trust a certificate,
whoever wrote it. It is written into the project, and Lean checks it.

## The pipeline, stage by stage

`pipeline.main` runs the stages in this order. Each one names the code that
does it and the section of this file that covers it in full.

### 1. Input (`inputs/`)

The input is a file, read by the adapter that `--format` names or that the
file's suffix picks:

| format | suffix | what it gives |
|---|---|---|
| `python` | `.py` | the `reactor.Module` that `module()` (or `-d NAME`) returns. Returning `inputs.Named(module, {"x": var})` instead adds names to write claims in. A Gymnasium environment comes in this way, through `reactor.gym` |
| `smv` | `.smv` | a NuSMV model with one `MODULE main`, read as NuSMV reads it; a model that NuSMV would read differently is refused. Its variable names are the claim's names, and its `INVARSPEC` / `LTLSPEC G F` is the claim when neither `--safety` nor `--buchi` is given (`--spec N` picks one of several) |

The adapter returns an `inputs.Problem`: the module, the source text, the
names, and the claims the input states. A new input format is a new
`InputAdapter` in `inputs/`.

### 2. The claim (`cli/`, `inputs/names.py`)

The property goes under the flag of its proof rule:

- `--safety P` claims `G P`, that `P` holds in every reachable state. The
  certificate is an invariant that implies `P`.
- `--buchi P` claims `G F P`, that `P` holds infinitely often. The
  certificate is an invariant and a ranking function.

Several claims about the one module go in a file instead, `--claims FILE`,
and one project carries them all: see [Several claims about one
module](#several-claims-about-one-module---claims).

`P` is SMT-LIB written in the input's names, and so are `--pre`,
`--invariant` and `--ranking`. For example, `(X x)` is `x` after the round
and `(X @intf.N)` is interface variable N by position. See [Writing a claim
on the command line](#writing-a-claim-on-the-command-line) for the full
spelling. This stage translates the names to the internal `s{i}`, `e{i}`
and `el{i}`, and everything after it uses those. They are translated back
when a certificate is shown.

### 3. Reactive module (`reactor.Module`)

The module is the IR: `init` and `update` in SSA form over typed matrix
wires ([Reactive Module IR](#reactive-module-ir)). Before any Lean is
written, `lean_gaps` refuses an operator with no Lean form.

### 4. Lean project (`project/`, `codegen/encodings/`, `templates/`)

`create_project` writes the project to `-o DIR -p NAME`:

```
NAME/
  System.lean, System/          the module in five encodings: functional,
                                module (a `Relational.Module`), relational,
                                scalar and scalar-relational, each tied to
                                the functional one by equivalence theorems
                                (`--encodings` selects which; a module of
                                several atoms has the functional and module
                                ones alone)
  Certificate/Data.lean         the certificate: init_pre, update_pre, P,
                                inv, ranking
  Certificate/Module.lean       RM and lts, the module as a ReactiveTS and
                                its transition system: fixed text
  Certificate/Proofs.lean       the obligations, each stated again and proved
                                by `sorry`, for a prover to replace
  Certificate/Certificate.lean  the proof rule's obligations, each taken from
                                Proofs.lean: fixed text, one per kind of
                                property
  artifacts/                    what earlier runs found, for the next run
  dbg/                          the module as printed, and a copy of the input
  lakefile.toml, lean-toolchain
```

The Lean library the project is stated in is not part of it: the lakefile
requires two packages of [ReactLib][ReactLib], each in its own
directory of that repository.

| Package | Library | Modules | Contents |
|---------|---------|---------|----------|
| `ReactLib` | `Spec` | `Spec.LTL` | LTL formulas and their semantics |
| | `Relational` | `Relational.Mat`, `.Basic`, `.ReactiveTS`, `.Module`, `.Semantics`, `.ProofRules` | matrices, transition systems, `ReactiveTS`, reactive modules of atoms (`Relational.Module`) and their rounds and runs, the proof rules (`rule_globally`, `rule_buchi`) |
| `LeanAI` | `LeanAI` | `LeanAI.*` | the `ai_solve` tactic |

By default they are git requires at `project/lakefile.py`'s
`REACTLIB_REV`. With `REACTLIB` set to a ReactLib checkout they
are path requires on it instead, which is how to change the library and the
generator together; `reactor` refuses a `REACTLIB` that is not a
checkout before it writes anything. `just` sets it to the checkout beside
this repository when there is one, and the tests' Lake project
(`tests/lean`) requires `ReactLib` from it.

With `REACTOR_LAKE_CACHE` set to a Lake package cache -- Mathlib, Cslib and
lean-smt, fetched and built once -- the project is written to build against
it: `.lake/packages` is a link to the cache's packages, and
`lake-manifest.json` is made from the cache's, so the first `lake build`
compiles only the project rather than Mathlib too
(`project/lake_cache.py`). `reactor` refuses a `REACTOR_LAKE_CACHE` that is
not a cache, and `just` sets it to `.lake` at the top of this repository.

[ReactLib]: https://github.com/zeroth-research/ReactLib

The certificate in `Data.lean` is the one given by `--invariant` and
`--ranking`; with none given, its predicates are `sorry`.

With `--claims` the project has `System/` once and, in place of the four
files of `Certificate/`, a directory `Certificate/<name>/` of the same four
per claim, and the claims in `claims.json`.

`--cert-file PATH.lean` writes a self-contained certificate instead, with
the relational and scalar encodings beside it, and the run ends there.
[What gets generated](#what-gets-generated) has the details.

### 5. Lean certificate (`proof/render.py`, `parse/`, `smt/queries.py`, `proof/from_smt.py`, `proof/from_ir.py`)

These steps turn the given predicates into the certificate, before stage 4:

- The predicates are parsed once, by the parser `--parser` names:
  - `cvc5`, the default: `predicate_terms` reads them into cvc5 terms over
    the module's encoding.
  - `native`: `parse.native.read_predicates` reads them into reactor's own
    terms, the IR the module is written in, over the module's wires. It
    loads no solver.

  Both read the Python predicate syntax first and SMT-LIB for the rest.
- That parse is printed as Lean by `render_certificate`, into a
  `LeanCertificate`: the definitions in `Data.lean`. `from_smt` prints
  cvc5's terms and `from_ir` reactor's, in the same words. Two spellings
  differ, each the same Lean term: an Int numeral compared with a Real is
  `(2 : Real)` from reactor's terms and `(2 : Int)` from cvc5's, and a
  nested `and`, `or`, `+` or `*` is printed flat from reactor's terms.
  `Certificate.lean` is the same text for every certificate of a safety
  property, and for every certificate of a Büchi one.

### 6. The proofs

`reactor` states the obligations and proves none of them: each is `sorry`
in `Proofs.lean`, and lake reports a `sorry` as a warning and builds. The
run stops at the project. Proving the obligations -- and `lake build
Certificate`, which is what the result rests on, Lean checking them against
the module's encoding -- is a prover's: it writes `Proofs.lean`, either as a
whole file or as `ProofScripts` handed to `certificate_files`, which puts
each script under its statement. See [What a certificate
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
  op table, `tests/test_encodings_agree.py` (the SMT encoding, two seconds)
  and `tests/lean/test_lean_agree.py` (the Lean one, `-m slow`, a minute)
  run every module of the suite's corpus on random inputs and hold both
  encodings to `reactor.eval`, the interpreter. The equivalence theorems
  cannot catch an encoder that is wrong on every side at once; these can.

The rest of this file is the reference, starting from the IR.

---

## Reactive Module IR

A **`Module`** is the top-level object.  It has:

- **`ctrl`** — the module's mutable state, as a sequence of `Var`s.  A `Var`
  stands for its *latched* wire (the value from the previous step), and
  `X(v)` is its *next* wire, which `update` writes.
- **`extl`** — external/environment inputs, also a sequence of `Var`s.
- **atoms** — one or more, each controlling some of `ctrl`. Each atom has an
  **`init`** term list and an **`update`** term list, which read the latched
  variables and the next values of the variables it *awaits*. The module
  keeps its atoms in an order consistent with the await relation: an atom
  comes after every atom whose variables it awaits. Only the functional
  and module encodings compose several atoms; every other encoding takes a
  module of one (`LeanContext.atom` refuses any other).

A **`Wire`** carries a `Sort` (`Bool`, `Int`, `Real`, `BitVec`) and a shape,
always 2-D here: `[1, 1]` = scalar, `[1, n]` = row vector, `[m, n]` = matrix.

A **`Term`** is one SSA node: a single operation drawn from a theory
namespace (`LIA`, `LRA`, `BV`), reading from some wires (`term.read`) and
writing one output wire (`term.write[0]`).  The term lists form a
topologically-sorted dataflow graph.

---

## Module Files

The rows run from the bottom layer up: a package imports only the packages
above it in the table. `tests/test_layering.py` holds every module to its
layer.

| Package | What it holds |
|------|------|
| `core/` | The vocabulary every layer is written in, importing nothing of `reactor_lean`: `certificate` (`Claim`, `Certificate` as SMT-LIB, `LeanAnswer` for an answer that is Lean only), `errors` (`Refused`, the error a run is refused with), `options` (`Opt`, an option an input format declares), `encodings` (the encodings' names, as `--encodings` takes them), `letshape` (`LetShape`, what `--lean-inline` and `--lean-split` ask for) |
| `lowering/` | What every backend reads of a module besides its terms: `sorts` (sorts and shapes of wires, and the Lean types they print as), `elements` (tuple accessors and `flat_layout`, the row-major element order every scalar encoding shares), `values` (a constant as the exact number every backend states), `ops` (the op table: one row per theory variant, one column per backend) |
| `artifacts/` | The project's `artifacts/`, what a run leaves for the next: `store` (`ArtifactStore`, `Artifact`) |
| `codegen/` | The module as Lean text, never importing cvc5: `context` (`LeanContext`, what every encoding of one module shares), `literals` (constants as Lean text, `ConstantRegistry`), `terms` (term lists → functional `let`-binding bodies, and `lean_gaps`), `letshape` (a body's `let`s inlined or split into blocks, `--lean-inline`/`--lean-split`), `encodings/` (`ModuleToLean4` and one module per encoding: `functional`, `module`, `scalar`, `relational`; `skeleton`, the shape every relational encoding has, and `common`, what the scalar ones share) |
| `parse/` | Reading a predicate's text, never importing cvc5: `dsl` (the Python predicate syntax, walked over whichever terms a parser hands it), `sexpr` and `smtlib` (SMT-LIB into reactor's terms), `formula` (`Formula`, a predicate in reactor's terms), `native` (the native parser: `NativeParser`, `read_predicates`); `PARSERS` names the two a run picks from |
| `smt/` | The module in cvc5, which the certificate's predicates are read against: `encode` (the encoder), `encoding` (`ModuleEncoding`, the run's one encoding, over `module.ModuleSMT`), `predicates` (`PredicateParser`), `queries` (`ModuleQueries`, the claim and certificate parsed, and `predicate_terms`), `terms` (walks over terms) |
| `project/` | The generated project on disk: `names` (the files and modules it is made of), `templates` (the Jinja environment), `lakefile` (its dependencies), `lake_cache` (the built packages it can share), `main_lean` (the `--executable` program), and `scaffold`, which writes it (`create_project`, the `ENCODINGS` table), the certificate's files as the text it is handed |
| `proof/` | The certificate as Lean: `render` (`render_certificate`, `LeanCertificate`, `ProofScripts`, the project's `certificate_files` and the `--cert-file` one), `from_smt` (a cvc5 term printed as Lean), `from_ir` (a `parse.Formula` printed as Lean, in the same words) |
| `inputs/` | The input formats, one `InputAdapter` each (`python`, `smv`), and `names`, which translates a claim's names to the internal ones and back |
| `cli/` | The command line: `parser` (the flags, one `add_*` per group), `checks` (the rules about which go together, read off the rows), `claims` (the file `--claims` names, read into `ClaimSpec`s), `settings` (`Settings`, what they are read into); `parse_args` runs them |
| `pipeline/` | `uv run reactor`: `main` runs the stages in order -- `claim` (the module and what is to be proved of it), `certificate` (the module's Lean form, `artifacts/`, the certificate rendered), `outputs` (the project, `--cert-file`) |

---

## Type Mapping (`lowering/sorts.py`)

`dtype_to_lean_type(wire, simple_types=False)` maps wire types to Lean:

| Python DType | Lean type (default) | Lean type (`simple_types=True`) |
|---|---|---|
| `Bool` (scalar) | `(Matrix (Fin 1) (Fin 1) Bool)` | `Bool` |
| `Int` (scalar) | `(Matrix (Fin 1) (Fin 1) Int)` | `Int` |
| `Float` (scalar) | `(Matrix (Fin 1) (Fin 1) Real)` | `Real` |
| `Int` shape `[n]` | `(Matrix (Fin 1) (Fin n) Int)` | — |
| `Int` shape `[m,n]` | `(Matrix (Fin m) (Fin n) Int)` | — |

All intermediate values are Mathlib's `Matrix (Fin m) (Fin n) T`, even when
scalar.  This keeps the algebra uniform.  Float-typed modules require
`noncomputable` on all definitions because `Real` lacks decidable equality.

**`product_accessor(pos, total)`** builds right-nested product accessors:
- `total=1` → `""` (value itself)
- `total=2` → `.1`, `.2`
- `total=3` → `.1`, `.2.1`, `.2.2`

---

## `LeanContext` (`codegen/context.py`)

Created once per module; shared across all code generators.  It extracts:

- `extl_latched`, `extl_next`, `ctrl_latched`, `ctrl_next` — the four wire
  groups.
- `constants` — a `ConstantRegistry` that assigns top-level `@[simp] def c0`
  names to non-scalar `Tensor` constants (scalar tensors are inlined at use).
- `init_wire_names`, `update_wire_names` — `dict[wire_id, lean_accessor]`
  mapping each input wire to its Lean expression (e.g. `"ctrl.1"`).
- `uses_real` — True if any wire is Float-typed (triggers `noncomputable`).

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

A module of several atoms is each atom's own `init` and `update`, in a
namespace `Atom<i>` (`i` the atom's place in the module's order), and the
module's `init` and `update` composed of them. An atom's functions take
the module's parameters and, when it awaits variables of other atoms, their
next values in `wait`; they return the next values of the variables it
controls. The composition applies each atom's function in turn and reads
the next state off them in `ctrl` order (`tests/fixtures/composed.py`):

```lean
namespace Atom1
@[simp] def init (extl_n: ...) (wait: ...) : ... := ...
@[simp] def update (ctrl: ...) (extl_l: ...) (extl_n: ...) (wait: ...) : ... := ...
end Atom1
...
@[simp] def update (ctrl: ...) (extl_l: ...) (extl_n: ...) : ... :=
  let a0 := Atom0.update ctrl extl_l extl_n
  let a1 := Atom1.update ctrl extl_l extl_n a0.1
  let a2 := Atom2.update ctrl extl_l extl_n a1
  (a2, a0.1, a0.2, a1)
```

`init` and `update` have the same types either way, so the certificate and
`Main.lean`, which are stated over them, do not depend on the number of
atoms. An awaited input is read from `extl_n`, as in a module of one atom.

### Long blocks of `let`s (`codegen/letshape.py`, `--lean-inline`, `--lean-split`)

Every body above is one `let` per term, and Lean elaborates a block of
`let`s nested, about one level of `maxRecDepth` (512 by default) per `let`:
one RK4 step of a nonlinear plant is more than a thousand. By default a body
of more than 256 `let`s raises `maxRecDepth` (`common.def_header`). Two
passes, each behind its own flag and independent of the other, shorten the
chain instead. They rewrite every encoding's bodies, and the proofs that
unfold a body follow them:

- `--lean-inline` substitutes a `let` whose value is a name, a projection
  (`extl_n.2.1`), a constant or a literal at every use, and one used once at
  its use as `(e : T)`, to a nesting of 8. A `let` used twice or more is
  kept, because it shares the value.
- `--lean-split N` cuts the `let`s, in order, into blocks of at most `N`
  terms each, an inlined term counting as one. Each block is its own
  `@[simp]` definition `<name>_b<k>`, which takes the definition's
  parameters and the earlier blocks' values it reads, one parameter each,
  and gives the values later blocks read. The definition becomes the chain
  of the blocks' calls. The cuts are where the fewest values cross: a
  shortest path over the cut positions, a cut costing the values that cross
  it plus a fixed price per block. The proofs that unfold a definition
  (`*_scalar_eq`, the relational `*_eq`) unfold its blocks too.

```lean
@[simp] noncomputable def update_b0 (ctrl: ...) (extl_l: ...) (extl_n: ...) : M × M := ...
@[simp] noncomputable def update_b1 (ctrl: ...) (extl_l: ...) (extl_n: ...) (x5 : M) (x17 : M) : ... := ...
@[simp] noncomputable def update (ctrl: ...) (extl_l: ...) (extl_n: ...) : ... :=
  let blk0 := update_b0 ctrl extl_l extl_n
  update_b1 ctrl extl_l extl_n blk0.1 blk0.2
```

Either pass alone takes the nonlinear scenarios' longest block from
758 to 1620 `let`s down to 128 to 236, and they build without the raised
`maxRecDepth`. A computable definition (an `Int` module) still keeps the
raise when inlined alone: Lean's compiler names every subterm again, so
only splitting shortens what it sees. A proof that unfolds a definition with
`simp [update]` works unchanged, since the blocks are `@[simp]`. One that
names its `let`s does not: `extract_lets x0 x1 …`, and then a fact per
`x<k>`, has fewer names to give after inlining and block parameters after
splitting.

---

## The module encoding (`codegen/encodings/module.py`)

`System/Module.lean` is the module as ReactLib's reactive module,
`Relational.Module`, whose semantics is the functional encoding's: the
module and its atoms as Lean data, to take apart, compose and reason about,
with the theorems that tie it to `init`, `update` and so to `RM`. All of it
in the namespace `Reactive`:

| Name | What it is |
|---|---|
| `Name`, `Dom` | one constructor per variable, `s<i>` the state variable `i` and `e<i>` the input `i` (`ctrl` and `extl` order, the SMT names), and the type of each |
| `ctrlOf s`, `extlOf s` | the state `s : State Dom` as the tuples `init` and `update` take |
| `atom<i>` | atom `i` of the module's order, an `Atom.ofFun` over the sets `atom<i>_await`, `_read`, `_write` (the atom's own), whose functions are the functional encoding's (`Atom<i>.init`/`update`, or `init`/`update` for a module of one atom) applied to what it reads and awaits, `default` for the rest |
| `atom<i>_init`, `atom<i>_update` | its rounds, said in those functions: ReactLib's `Atom.ofFun_init`/`_update`, then by definition, which is what says the atom reads and awaits nothing outside its sets |
| `module`, `wf` | the `Relational.Module` (`intf`, `extl`, `priv`, the atoms in order), and its well-formedness: the set conditions by `decide`, acyclicity by ReactLib's `Atom.acyclic_of_rank` from `rank`, which every await decreases |
| `initRound_iff`, `updateRound_iff` | `module.InitRound s ↔ ctrlOf s = init (extlOf s)` and `module.UpdateRound s s' ↔ ctrlOf s' = update (ctrlOf s) (extlOf s) (extlOf s')`: the latched inputs are those of the state before |
| `rts`, `run_traces` | `rts init_pre update_pre`, the `ReactiveTS` the certificate's `RM` is, and: a run of `module` whose inputs meet the preconditions is, on its state variables, a trace of it (ReactLib's `Module.Run.reactiveTS_traces`) |

Each atom's sets are named definitions rather than `Finset` literals
written where they are used: Lean holds two copies of one literal equal by
evaluating them, which for a few elements is past its limits. The proofs are
printed for the module at hand; `tests/lean/test_lean_module.py` elaborates
them for every module of the corpus.

---

## Encoding 2 — Scalar (`codegen/terms.py`, `codegen/encodings/scalar.py`)

`translate_terms_scalar` is like `translate_terms_lean` but uses bare scalar types
(`Bool`, `Int`, `Real`) instead of 1×1 matrices for all 1×1 wires:

```lean
namespace Scalar
@[simp] def update (ctrl: (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int)) ... : Int × Int :=
  let x0 : Bool := (decide (ctrl.1 0 0 < ctrl.2 0 0))
  let x1 : Int  := (1 : Int)
  let x2 : Int  := (ctrl.1 0 0 + x1)
  ...
  (x7, x8)
end Scalar
```

Key differences from functional:
- Input parameter types are **unchanged** — they still accept `Matrix (Fin m) (Fin n) T`.
- Input scalars are pre-extracted at the call site via `ctrl.1 0 0`.
- All intermediate `let` bindings use `Bool`/`Int`/`Real` directly.
- Output type is a product of bare scalars (e.g. `Int × Int`).
- Non-scalar wires (actual matrices, `MatMul` results with shape `[m,n]`) fall
  back to matrix types transparently.

`codegen.encodings.common.scalar_bindings_with_recon` builds the input bindings: a
one-element wire is bound to its bare accessor, so downstream ops receive bare
values, and a wider one to a `let` that rebuilds its matrix from the elements.

**Equivalence theorems** (`to_lean_scalar_equiv`) connect the scalar and
functional encodings:

```lean
@[simp] def pack (r : Int × Int) : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int) :=
  ((Matrix.mk fun _ _ => r.1), (Matrix.mk fun _ _ => r.2))

theorem update_scalar_eq : ∀ (ctrl : (Matrix (Fin 1) (Fin 1) Int) × (Matrix (Fin 1) (Fin 1) Int)) (extl_l : Unit) (extl_n : Unit),
    update ctrl extl_l extl_n = Scalar.pack (Scalar.update (Scalar.unpack_ctrl ctrl) extl_l extl_n) := by
  intro ctrl extl_l extl_n
  simp only [Scalar.pack, Scalar.update, update, Scalar.unpack_ctrl, Fin.cons_zero, Fin.cons_succ]
  try rfl
  try (apply Prod.ext <;> funext i j <;> fin_cases i <;> fin_cases j <;> simp)
  ...
  all_goals try simp [← Matrix_1_1_eq]
```

`Scalar.pack` wraps each scalar output back into a 1×1 matrix, as
`Matrix.mk fun _ _ => r.i`, and `Scalar.unpack_*` reads a wire's elements out.
The proof enumerates every index of every wire (`fin_cases`), or, for a 1×1
wire, rewrites by `Fin.fin_one_eq_zero` (every `i : Fin 1` equals `0`).

**Scalar encoding lives in its own file** (`<Name>Scalar.lean`), separate from
the certificate.  It contains: functional `init`/`update`, `namespace Scalar`,
and the equivalence theorems.

---

## `ModuleToLean4` (`codegen/encodings/__init__.py`)

The main entry point.  Accepts a `Module` or a pre-built `LeanContext`.

| Method | Returns |
|--------|---------|
| `to_lean_functional()` | Constants block + `init`/`update` defs (`System/System.lean`) |
| `to_lean_module()` | `namespace Reactive`, the module as a `Relational.Module` and its rounds proved to be `init`'s and `update`'s (`System/Module.lean`) |
| `to_lean_mat_rel()` | `namespace Rel`, the matrix-domain relational encoding (`System/Rel.lean`) |
| `to_lean_scalar()` | `namespace Scalar` block + equivalence theorems (`System/Scalar.lean`) |
| `to_lean_rel()` | `namespace ScalarRel`, the scalar-relational encoding (`System/ScalarRel.lean`) |
| `to_lean(scalar=True, rel=True)` | Functional, then each enabled one of scalar and scalar-relational, joined (never `Rel`); used by tests |
| `to_lean_scalar_equiv()` | `init_scalar_eq` / `update_scalar_eq` theorems |

Each wraps the function of its encoding's module that prints the bare
block -- `atom_to_lean_functional`, `atom_to_lean_scalar`,
`atom_to_lean_mat_rel`, `atom_to_lean_rel` -- each taking the
`LeanContext`.

The project writes one file per row of `project.scaffold.ENCODINGS` that
`--encodings` selects (`selected_encodings`: the functional row always, and
every row a selected one imports), each printed by the row's `producer`, a
`ModuleToLean4.to_lean_*` method. A row's `name` is what `--encodings` calls
it (`core.encodings`). A module of several atoms is refused, before anything
is written, unless the rows selected all compose atoms (`composes_atoms`:
the functional and module ones).

---

## Certificate Generation (`proof/render.py`)

A **certificate** adds five predicates and a proof skeleton on top of the
module encoding.  The predicates are SMT-LIB over `s0..`, `e0..`, `el0..`
(internally; on the command line the same variables are spelled
`(X @intf.0)`, `(X @extl.0)`, `@extl.0`, see "Writing a claim on the command
line" below)
(`core.certificate.Claim` and `core.certificate.Certificate`). `predicate_terms`
parses them against the module, and `render_certificate` prints them as
Lean `fun` expressions into a `LeanCertificate`; it is the only place they
are printed. A predicate that is `None` becomes a `True` / `sorry`
placeholder.

`certificate_files(ctx, lean_cert, proofs)` renders the project's four
files:

1. `Data.lean`: `init_pre`, `update_pre`, `inv`, `P`, `DecidablePred P`,
   `ranking`. When the input names its variables (`inputs.Named`), the
   file opens with one `@[simp] abbrev` per named variable, in the
   namespace `Var` (`proof.var_names`): `px s` for state variable `px`,
   `w e` and `w.latched e` for input `w` read in the round and in the
   round before. The predicates are printed through them (`open Var in`)
   instead of `s.2.2.1 0 0`, and `verith`'s `simp` sets unfold them with
   the definitions. A name that is not a Lean identifier is quoted
   (`«a-b»`); one that a keyword or a root name already uses is printed
   qualified (`Var.init s`).
2. `Module.lean`: `def RM`, wiring `init`/`update` and the preconditions into
   a `ReactiveTS`, and `def lts`, its transition system.
3. `Proofs.lean`: `init_inv_proof`, `step_inv_proof` and `hrank_proof` (or
   `inv_imp_P_proof`), each obligation stated again and proved by
   `proofs.script(name)` -- `sorry`, unless a prover handed its scripts
   over as `ProofScripts`, with the modules they import, the options they
   run under and what they share.
4. `Certificate.lean`: `init_inv`, `step_inv` and `hrank` (or `inv_imp_P`),
   each `exact` its `_proof`; `hinv`; and `buchi` (or `safety`).

`generate_certificate_lean(ctx, lean_cert, module_inline=..., proofs=...)`
is the `--cert-file` certificate: all four in one file, the module inlined,
under the proofs' options.

`certificate_files(..., claim=NAME)` renders the same four for one claim of
a project of several: under `Certificate/NAME/`, importing each other
there, and with everything after the options inside `namespace NAME`.
`claims_files(ctx, {name: lean_cert})` is all of them, with the library's
root `Certificate.lean`, which imports each claim's certificate. The text
between `namespace` and `end` is byte for byte what a run of the claim
alone writes (`tests/test_claims.py`).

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

### `predicate_terms` / `render_certificate`

`predicate_terms` parses with cvc5 and refuses a predicate by the flag it
came from; `render_certificate(q, share=..., verbatim=...)` translates the
terms. `share=False` prints repeated subterms in full, for reading; a
certificate is printed shared, which Lean reads the same once `simp` has
zeta-reduced the `let`s. `verbatim` takes the invariant and ranking of a
`LeanAnswer` as they are. Every certificate is printed through it, by
`pipeline.certificate.render(smt, claim, cert)`; `certificate_files` renders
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

## `uv run reactor` CLI (`cli/`, `pipeline/`, `project/`)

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
    init_terms   = convert_method(init,   {},               [X(state)])
    update_terms = convert_method(update, {"old_x": state}, [X(state)])
    return Module.sequential([state], init_terms, update_terms)
```

To write claims in the module's own names (`--safety "(<= (X x) 9)"`), return
`reactor_lean.inputs.Named(module, {"x": state})` instead of the bare module.

### SMV input (`--format smv`, `.smv`)

A NuSMV model with one `MODULE main` is read by `reactor.smv.parse_smv(strict=True)`:
it means what NuSMV means by it, or it is refused with every reason listed. A
model without words lowers to LIA (`integer`, ranges and enum codes are `Int`,
`boolean` is `Bool`), one with words to BV. Refused: a variable with no `init`
or no `next` (NuSMV leaves it free), an `INIT`/`TRANS`/`INVAR` that is not an
assignment to a variable, fairness constraints, an integer type in a model
with words, `*` of two non-constants and `/`/`mod` in LIA, and a `case` whose
last condition is not `TRUE`. An input (`IVAR`) is read in the round it labels,
and `INVAR x = e` / `x := e` hold in every state. Claims use the model's
variable names: `uv run reactor tests/smv_fixtures/mod10.smv --safety "(<= (X x) 9)"`.

A model's own specification is the claim when no `--safety`/`--buchi` is
given: `INVARSPEC p` and `LTLSPEC G p` are `--safety p`, `LTLSPEC G F p` is
`--buchi p` (any other spec is refused). The command line is parsed again with
it added, so every flag rule applies as if it had been typed. A model that
states several needs `--spec N` (counted from 1); one that states any, given
`--safety`/`--buchi` as well, is refused rather than proving one and ignoring
the other.

### Common invocations

```bash
# Bare Lean project (all certificate fields left as sorry)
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
  artifacts/                  # what runs found, for the next run (see below)
  dbg/                        # system.txt (the module) and a copy of the input
  Main.lean                   # only with --executable
```

A file in `Certificate/` the run does not write -- one an earlier run left
there, say -- is deleted when the project is generated again: the
`Certificate` library globs the directory, and the file would be built
against this run's module.

**Standalone certificate** (`--cert-file path/Name.lean`):

```
path/Name.lean               # self-contained: init/update + certificate
path/NameRel.lean            # relational encoding + equivalence theorems
path/NameScalar.lean         # scalar encoding + equivalence theorems
path/NameScalarRel.lean      # scalar-relational encoding + equivalence theorems
```

(the last three only those `--encodings` selects)

### Several claims about one module (`--claims`)

A module usually has more than one property worth proving: a state that
stays in a box, a set returned to infinitely often, the same under another
assumption on the inputs. `--claims FILE` states them all, and the run
writes one project: the module once, and a certificate per claim.

```toml
# claims.toml (or .json: {"pre": ..., "claims": {"<name>": {...}}})
pre = "(>= (X n) 0)"            # optional: for every claim that gives none

[claims.nonneg]
safety = "(>= (X x) 0)"
invariant = "(>= (X x) 0)"

[claims.reaches_zero]
buchi = "(= (X x) 0)"
invariant = "(>= (X x) 0)"
ranking = "(X x)"

[claims.small]
safety = "(<= (X x) 5)"
invariant = "(<= (X x) 5)"
pre = "(<= (X n) 5)"            # this claim's own assumption on the inputs
```

```bash
uv run reactor mymodule.py --claims claims.toml -o out/ -p MyProject
```

A claim's keys are the flags of a run of that claim alone, with their
meaning and their rules: `safety` or `buchi` (exactly one), `invariant`,
`ranking` (`buchi` only), `pre`. So `--safety`, `--buchi`, `--pre`,
`--invariant` and `--ranking` are refused beside `--claims`, and so is
`--cert-file`, which writes one claim as one file. A predicate left out is
the placeholder it is in a run of one claim.

```
MyProject/
  System.lean, System/            the module, once
  Certificate.lean                imports every claim's certificate
  Certificate/
    nonneg/                       one directory per claim, the four files
      Data.lean                   nonneg.init_pre, .update_pre, .inv, .P
      Module.lean                 nonneg.RM, nonneg.lts
      Proofs.lean                 nonneg.init_inv_proof, .step_inv_proof,
                                  .inv_imp_P_proof -- each `sorry`
      Certificate.lean            nonneg.safety
    reaches_zero/                 ... reaches_zero.hrank_proof,
                                  reaches_zero.buchi
    small/                        ... small.safety
  artifacts/nonneg/, artifacts/reaches_zero/, artifacts/small/
  claims.json                     the claims, each whole
```

A claim's name is its directory and the Lean namespace everything of its
certificate is in, so the names inside are the ones a certificate always
has: the theorem is `<name>.safety` or `<name>.buchi`, its obligations
`<name>.init_inv_proof`, `<name>.step_inv_proof` and
`<name>.inv_imp_P_proof` or `<name>.hrank_proof`, in
`Certificate/<name>/Proofs.lean`. A prover fills one claim's `Proofs.lean`
without touching another's, and `lake build Certificate.<name>.Certificate`
builds that claim alone; `lake build` builds them all, and `import
Certificate` gives every theorem. Each claim has its own workspace,
`artifacts/<name>/`.

The project records its claims in `claims.json`, a claims file as
`--claims` reads it with each claim whole (the file's top-level `pre` put
in each claim that gives none), so the project says what each certificate
is a certificate of, and `verith --project MyProject --claim NAME` reads
the claim from there. A run of one claim in the same `-o` removes it with
the claims' directories.

A name is letters, digits and `_`; not a Lean keyword, nor a name the
generated Lean uses (`inv`, `RM`, `init`, `Var`, `Certificate`, ...), which
inside the namespace would mean the claim's own definition; and no two
differ by case alone. A name that is a namespace of Mathlib's (`Set`) can
collide with a declaration there, which the build reports.

**Preconditions are per claim.** `--pre` does not change the module: `init`
and `update` in `System/` are total functions of the state and the inputs.
It enters in `RM`, the `ReactiveTS` the certificate is stated over, as
`init_pre` and `update_pre`, which restrict the inputs a trace may read;
and `RM` is the certificate's (`Certificate/Module.lean`), not the
system's. So each claim has its own `RM` and `lts` over the one `init` and
`update`, and two claims with different preconditions are two theorems
about the same functions under different assumptions on the environment:
`small.safety` quantifies over the traces of `small.lts`, and says so in
its statement. Nothing is shared between claims that a precondition could
leak through, and no claim's theorem assumes another's. What the project
does not state is a theorem that combines them; a conjunction of two
claims under one precondition is a third claim, with the conjunction as
its property.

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
| `--format` | by suffix | The input's format (`python`: `.py`, `smv`: `.smv`) |
| `-d` / `--module-def` | `module` | Name of the factory function in the Python file (python input only) |
| `--safety` | — | SMT-LIB 2 Bool over `(X @intf.0)..(X @intf.N-1)` (or names, see below), to hold in every reachable state (`G P`) |
| `--buchi` | — | SMT-LIB 2 Bool over `(X @intf.0)..(X @intf.N-1)` (or names, see below), to hold infinitely often (`G (F P)`) |
| `--claims` | — | A TOML or JSON file of several claims by name, each with its own `safety`/`buchi`, `invariant`, `ranking`, `pre`; one project, a certificate per claim ([above](#several-claims-about-one-module---claims)). Instead of the five flags around this row |
| `--invariant` | — | SMT-LIB 2 Bool invariant |
| `--ranking` | — | SMT-LIB 2 Int ranking (`--buchi` only) |
| `--cert-file` | — | Write standalone `.lean` file instead of full project |
| `--encodings` | all | The encodings written, comma-separated, of `functional`, `module`, `relational`, `scalar`, `scalar-relational`; the functional one is always written. A module of several atoms needs `--encodings functional,module` (or `functional`) |
| `--lean-inline` | off | Substitute trivial and single-use `let`s at their uses ([Long blocks of `let`s](#long-blocks-of-lets-codegenletshapepy---lean-inline---lean-split)) |
| `--lean-split N` | off | Split a definition of more than `N` terms into blocks of at most `N`, each its own definition, cut where the fewest values cross |
| `--artifacts` | `use` | What to do with the project's `artifacts/`: `use` lets the run read what an earlier run left, `ignore` reads nothing back but still records, `reset` empties it first |

### Writing a claim on the command line

`--safety`, `--buchi`, `--pre`, `--invariant` and `--ranking` are written in
the reactive module's own terms. The bare names `s0`, `e0`, `el0` (and the
Python-DSL aliases `s`, `e`, `el`) are refused there.

| surface (SMT-LIB) | surface (Python DSL) | means |
|---|---|---|
| `(X v)` | `X(v)` | the value of `v` after the round, for a name `v` the input gives |
| `(X @intf.N)` | `X(@intf.N)` | the same, for interface variable N by position |
| `(X @extl.N)` | `X(@extl.N)` | the input N read in the round |
| `v` | `v` | a bare input name: the input of the round before |
| `@extl.N` | `@extl.N` | the same, by position |

An interface variable's latched value cannot be named yet. A name like `x`
comes from an input that provides one (a module file returning
`reactor_lean.inputs.Named(module, {"x": var})`); `@intf.N` works for any
module. `reactor_lean.inputs.to_surface(text)` turns internal text into this
spelling. A run prints one `.. --FLAG, in internal names: ...` line
per claim flag it was given. Everything past the command line (`Claim`,
`Certificate`, SMT, Lean, `artifacts/`) still uses the internal names below.

### State variable naming in SMT-LIB predicates (internal)

`ctrl` wires are named `s0`, `s1`, … in left-to-right order (matching the
`vars` list passed to `Module.sequential`).  For tuple/matrix wires, use
SMT-LIB tuple selectors: `((_ tuple.select 0) s0)`.  External inputs are
`e0..eM-1` (next) and `el0..elM-1` (latched).

## Adding a New Op (`lowering/ops.py`)

Every backend dispatches through one table, so an op is added in one place:
a row in `lowering.ops.OPS` giving its name, the theories that expose it,
and a cell for each of `mat`, `scalar` and `smt`.  A cell is an
emitter, or `ViaMat`/`Inline`/`Unsupported` saying why it is not one —
`Unsupported`'s reason is what the caller is told when it hits the gap.

`python -m reactor_lean.lowering.ops` prints the whole matrix and every gap in it.
`tests/test_lean_ops.py` checks the table against `LIA`/`LRA`/`BV` in both
directions: a variant a theory gained but the table has not fails there, and
so does a row no theory backs.

---

## `artifacts/` — the project as a workspace

What a run leaves in `<project>/artifacts/` outlives it: the predicates it
was given, the questions it asked of cvc5, and whatever else a writer of
the store found worth keeping -- an invariant that was inductive but too
weak, a note.  A later run into the same `-o` can read it back and continue
rather than restart.

Artifacts are arbitrary files (`.smt2` and `.md`, mostly, plus whatever a
subprocess drops there); `artifacts/index.json` types the ones it knows, and
a file with no entry is still listed, as `role="other"`.  Each entry carries
`status` — what a consumer filters on — and `why`, the prose it shows a
reader.  Three more fields exist only so a stale artifact is not trusted:
`module_digest`, `prp` and `kind`.  An invariant found for another property,
another proof rule or a since-edited module is not about this run, and
`usable()` drops it and says so, because two identical command lines that
resume differently is the one thing a workspace must not do quietly.

`--artifacts ignore` searches afresh; `--artifacts reset` empties the
directory first, which is what to pass when a bad artifact is being
inherited by every run.  `artifacts/` belongs to no one run, so a
regenerating run must never treat it as its own output to clean up.

### The questions, not only the answers

The same directory holds what the run *asked*, which is the other half of
being able to check it.  A run encodes a good deal on its way to a
certificate — the module's transition, the property, the invariant, one query
per obligation — and until it was written down, all of it lived and died
inside the process.  What reached the user was a project and a line saying
`holds` or `REFUTED`: the conclusion without the question.

| file | what it is |
|---|---|
| `system.smt2` | the whole problem as cvc5 encoded it: `init<i>` / `next<i>` per state component, and `P`, `inv`, `ranking` over the same state |
| `obligation-<name>.smt2` | one obligation, **negated**, exactly as it was asked |
| `property.smt`, `inv.smt`, `ranking.smt` | the predicate source, as a flag gave it or a run found it |

`.smt2` is a script — declarations, definitions, `(check-sat)` — so
`cvc5 artifacts/obligation-step_inv.smt2` answers without `reactor` in the
loop, and `unsat` there is the `holds` a pre-check printed.  That is what
makes it worth having when the answer surprises: a refuted obligation becomes
a file to bisect rather than a message to trust.  `.smt` is one predicate and
not a script; the encoded form of the same thing is in `system.smt2`.

`reactor` itself writes the predicates' source; the encoded files are written
by whatever asks cvc5 about the obligations, as it builds each query, so
they appear when something was encoded. `--artifacts ignore` still records
them: it is about where a run *starts*, not about what it leaves.

### `README.md` — the index components write

`artifacts/README.md` is the human-readable half of `index.json`, and nothing
assembles it centrally: no one place knows what a run will produce, or what
a component added later will want to leave behind.
So each component passes `what=` to `store.put` / `store.encoded` — one
sentence saying what its file *is* — and the README is rendered from the index
after every write.  It is therefore always exactly what was written, in the
order it was written, and a file a later run rewrites replaces its own section
rather than gaining a second one.

`what` is the counterpart of `why`: `why` says what was wrong with a candidate,
`what` says what the file is.  A question the run asked has a `what` and no
`why`, which is why its status (`encoded`) is not flagged in the README.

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
4. Wire it into `to_lean()`, and give it a row in `ENCODINGS`
   (`project/scaffold.py`) to be written into the project.

If the new encoding is *relational* — a per-slot body def, a per-slot
relation, and a conjunction over them — do not spell that shape a fourth
time: build a `RelSyntax` and a `RelBlock` and call `emit_rel_block` from
`codegen/encodings/skeleton.py`, as `Rel` and `ScalarRel` (both in
`codegen/encodings/relational.py`) do.  It is parameterised on the type
builder, the projection, and the spelling
(`def`/`abbrev`, `Prop`/`Bool`, `=`/`==`, `∧`/`&&`); the body producer stays
yours, and the per-slot `*_eq` theorems are emitted only if you name a
functional counterpart to prove them against.
