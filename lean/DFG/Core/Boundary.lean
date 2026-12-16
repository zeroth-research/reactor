import DFG.Core.Types
import DFG.Core.Theory

/-!

  # Contexts, boundaries, and interfaces

  We use two representations for DFGs: a high-level representation
  which we call "programs" and a low-level one which we call "graphs".

  Programs are sequences of instructions which refer to variables in
  their context. Moreover, they are annotated with a boundary:
  a pair of polynomial types for their domain and codomain. These
  represent the sum of monomial values that they can input and
  output. The different summands correspond to different branches
  of control-flow.

  To connect the input/output context of a program to its boundary
  (domain/codomain), we use `boundaryRows`: lists of context
  variables which represent tags for the corresponding boundary
  components; each boundary row is further tagged with the control
  variable that encodes the corresponding branch of control flow.
  We call the list of boundary rows an `Interface`.

  Each instruction takes in an input interface and returns an updated
  interface. As a result, programs are intrinsically well-typed.

  In this file, we implement the machinery necessary to manage contexts,
  boundaries, and interfaces.

  Graphs will make use of the same machinery, but they are simply arrays
  of nodes and edges that encode the same information as programs, and
  whose boundary information is extrinsic (though each edge is typed
  intrinsically).

-/

namespace DFG

/-!
  ## Variable contexts and typed references

  Programs keep a context, which is a finite sequence of
  variable types, represented as a function

     Fin n → VarTy Atom.
-/

/-- Extend a context with a fresh variable. Adds a fresh
variable at index 0 and shifts all the old variables by one.
This is the usual de Bruijn convention for a newly introduced
binding.-/
def extendCtx
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom)
    (τ : VarTy Atom) :
    Fin (n+1) → SlotTy Atom :=
      Fin.cases (.live τ) Γ

/--
Helper used to keep track of the size of the context
as we add a list of new variables to it.
`addToContextOfSize n types` is equivalent to `n + types.length`,
but we get into issues with associativity if we use the latter.
-/
def addToContextOfSize {τ : Type u} (n : Nat) : List τ → Nat
  | []        => n
  | _ :: rest => addToContextOfSize (n + 1) rest

/-- Extend a context by a monomial of fresh variables
(necessary for effectful operations, like multivariate
distributions). -/
def extendCtxByMono
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    (types : Mono (VarTy Atom)) →
    Fin (addToContextOfSize n types) → SlotTy Atom
  | [], i =>
      Γ i
  | τ :: rest, i =>
      extendCtxByMono (Fin.cases (.live τ) Γ) rest i

/-- A typed reference to a variable in a context. -/
structure VarRef
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom)
    (τ : VarTy Atom) where
  index   : Fin n
  type_eq : Γ index = .live τ

/-- An existing reference remains valid after extending the context. -/
def VarRef.weaken
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ)
    (newType : VarTy Atom) :
    VarRef (extendCtx Γ newType) τ where
  index := Fin.succ x.index
  type_eq := by
    change Γ x.index = .live τ
    exact x.type_eq

def atomizeMono {Atom : Type u}
    (m : Mono Atom) : Mono (VarTy Atom) :=
  m.map VarTy.atomic

/-- A reference to the fresh variable introduced by `extendCtx`. -/
def newestVarRef
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom)
    (τ : VarTy Atom) :
    VarRef (extendCtx Γ τ) τ where
  index := 0
  type_eq := rfl

/-- A discard changes exactly one slot from live to dead. -/
def discardCtx
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ) :
    Fin n → SlotTy Atom :=
  fun i =>
    if i = x.index then
      .dead τ
    else
      Γ i
/-- Discard two variables from the context. -/
def discardCtx2
    {Atom : Type u}
    {τ : VarTy Atom}
    (Γ : Fin n → SlotTy Atom)
    (a b : VarRef Γ τ)
    (_h : a.index ≠ b.index) :
    Fin n → SlotTy Atom :=
  fun i =>
    if i = a.index then
      .dead τ
    else if i = b.index then
      .dead τ
    else
      Γ i

/-- Merging two variables removes its two inputs from the context,
and introduces a fresh one for its output. -/
def mergeCtx
    {Atom : Type u}
    {τ : VarTy Atom}
    (Γ : Fin n → SlotTy Atom)
    (a b : VarRef Γ τ)
    (h : a.index ≠ b.index) :
    Fin (n + 1) → SlotTy Atom :=
  extendCtx (discardCtx2 Γ a b h) τ

/-- Reference to the output variable of a merge. -/
def mergedVar
    {Atom : Type u}
    {τ : VarTy Atom}
    (Γ : Fin n → SlotTy Atom)
    (a b : VarRef Γ τ)
    (h : a.index ≠ b.index) :
    VarRef (mergeCtx Γ a b h) τ :=
  newestVarRef (discardCtx2 Γ a b h) τ


/-!
  ## Polynomial boundaries and interfaces

  These are lists of lists (of the same shape as the
  boundary polynomial types) of variables that tag
  each component of each monomial.

  Each summand receives a tuple of variable references;
  note that repeated references are permitted---that's the
  whole point!

  The DFG does not need to represent the same wire
  appearing in different branches as different wires
  if it is unaffected by the operations of either branch
  (an optimisation called bypassing in the DFG literature).
  This is the advantage of DFGs over tapes. However, if
  we want to type DFGs with polynomial types, this means
  that we need to keep track of which wire corresponds to
  which summand of the type.
-/

/- Tuples of general variable types (data and control). -/
inductive VarTuple
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    Mono (VarTy Atom) → Type u where
  | nil :
      VarTuple Γ []
  | cons {τ : VarTy Atom} {rest : Mono (VarTy Atom)} :
      VarRef Γ τ →
      VarTuple Γ rest →
      VarTuple Γ (τ :: rest)

/- Tuples of data variables as a special case. -/
abbrev DataTuple
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom)
    (xs : Mono Atom) :
    Type u :=
  VarTuple Γ (xs.map VarTy.atomic)

/-- Map references to a tuple of variables to another context. -/
def VarTuple.mapRefs
    {n m : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {types : Mono (VarTy Atom)}
    (f : {τ : VarTy Atom} →
      VarRef Γ τ → VarRef Δ τ) :
    VarTuple Γ types → VarTuple Δ types
  | .nil => .nil
  | .cons v rest =>
      .cons (f v) (VarTuple.mapRefs f rest)


/-- Polynomial-shaped (list of list) of variable types. -/
inductive VarPoly
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    Poly (VarTy Atom) → Type u where
  | nil :
      VarPoly Γ []
  | cons {m : Mono (VarTy Atom)}
         {rest : Poly (VarTy Atom)} :
      VarTuple Γ m →
      VarPoly Γ rest →
      VarPoly Γ (m :: rest)

/-- Weaken every variable reference in a tuple when the context grows. -/
def VarTuple.weaken
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {m : Mono (VarTy Atom)}
    (xs : VarTuple Γ m)
    (newType : VarTy Atom) :
    VarTuple (extendCtx Γ newType) m :=
  match xs with
  | .nil =>
      .nil
  | .cons x rest =>
      .cons (VarRef.weaken x newType)
        (VarTuple.weaken rest newType)

def VarTuple.append
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {xs ys : Mono (VarTy Atom)} :
    VarTuple Γ xs →
    VarTuple Γ ys →
    VarTuple Γ (xs ++ ys)
  | .nil, ys => ys
  | .cons v rest, ys =>
      .cons v (VarTuple.append rest ys)

/-- Weaken a variable reference across a sequence of context extensions. -/
def VarRef.weakenAcross
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {σ : VarTy Atom}
    (v : VarRef Γ σ) :
    (extra : Mono (VarTy Atom)) →
    VarRef (extendCtxByMono Γ extra) σ
  | [] => v
  | τ :: rest =>
      VarRef.weakenAcross (VarRef.weaken v τ) rest


/-- Weaken a tuple of existing references across context extensions. -/
def VarTuple.weakenAcross
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {types : Mono (VarTy Atom)}
    (xs : VarTuple Γ types)
    (extra : Mono (VarTy Atom)) :
    VarTuple (extendCtxByMono Γ extra) types :=
  xs.mapRefs (fun v => VarRef.weakenAcross v extra)

/--
Construct the tuple of references to all the variables introduced
by extending Γ with `types`.

The resulting references are in the same order as `types`.
-/
def VarTuple.newlyIntroduced
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    (types : Mono (VarTy Atom)) →
    VarTuple (extendCtxByMono Γ types) types
  | [] => .nil
  | τ :: rest =>
      .cons
        (VarRef.weakenAcross (newestVarRef Γ τ) rest)
        (VarTuple.newlyIntroduced (extendCtx Γ τ) rest)

/-- Weaken all monomials when the context grows. -/
def VarPoly.weaken
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {A : Poly (VarTy Atom)}
    (rows : VarPoly Γ A)
    (newType : VarTy Atom) :
    VarPoly (extendCtx Γ newType) A :=
  match rows with
  | .nil =>
      .nil
  | .cons row rest =>
      .cons (VarTuple.weaken row newType)
        (VarPoly.weaken rest newType)


/-- Prefix every monomial with one variable reference. -/
def VarPoly.prefix
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {A : Poly (VarTy Atom)}
    (rows : VarPoly Γ A)
    (control : VarRef Γ .ctrl) :
    VarPoly Γ (A.map (fun row => VarTy.ctrl :: row)) :=
  match rows with
  | .nil =>
      .nil
  | .cons row rest =>
      .cons (.cons control row)
        (VarPoly.prefix rest control)


/-- Concatenate two polynomials of variable types. -/
def VarPoly.append
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {A B : Poly (VarTy Atom)} :
    VarPoly Γ A →
    VarPoly Γ B →
    VarPoly Γ (A ++ B)
  | .nil, right =>
      right
  | .cons row rest, right =>
      .cons row (VarPoly.append rest right)

/-- A boundary row is a tuple of variables of type corresponding
to a summand of the polynomial boundary with a control variable tag.
-/
structure BoundaryRow
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) where
  -- a dependent pair consisting of a monomial
  -- and references of exactly those types
  payload : Σ m : Mono Atom, VarTuple Γ (atomizeMono m)
  -- a control wire tags each branch
  control : VarRef Γ .ctrl

def BoundaryRow.mapRefs
    {n m : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    (r : BoundaryRow Γ)
    (f : {τ : VarTy Atom} →
      VarRef Γ τ → VarRef Δ τ) :
    BoundaryRow Δ :=
  {
    payload := ⟨r.payload.1, VarTuple.mapRefs f r.payload.2⟩
    control := f r.control
  }

/-- An interface is the list of all boundary rows.-/
structure Interface
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) where
  rows : List (BoundaryRow Γ)

def Interface.mapRefs
    {n m : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    (I : Interface Γ)
    (f : {τ : VarTy Atom} →
      VarRef Γ τ → VarRef Δ τ) :
    Interface Δ :=
  {
    rows := I.rows.map (fun r => r.mapRefs f)
  }

def Interface.shape
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ) : Poly Atom :=
  I.rows.map fun row => row.payload.1

def Interface.weaken
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (τ : VarTy Atom)
    (I : Interface Γ) :
    Interface (extendCtx Γ τ) :=
  I.mapRefs (fun v => VarRef.weaken v τ)

/-!
  ## Action of instructions on interfaces

  Each instruction changes the boundary and interface in some way.
-/

/-!
  ### Branch

  A branch instruction extends the context with two control variables.
  The old rows are weakened into the extended context, and each
  copy is prefixed with the appropriate control variable reference.
-/
def branchCtx
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :=
  extendCtx (extendCtx Γ .ctrl) .ctrl

def branchThenRef
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    VarRef (branchCtx Γ) .ctrl :=
  VarRef.weaken (newestVarRef Γ .ctrl) .ctrl

def branchElseRef
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    VarRef (branchCtx Γ) .ctrl :=
  newestVarRef (extendCtx Γ .ctrl) .ctrl

def Interface.branchAt
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (i : Fin I.rows.length) :
    Interface (branchCtx Γ) := by
  let weaken :
      {τ : VarTy Atom} →
      VarRef Γ τ → VarRef (branchCtx Γ) τ :=
    fun v => VarRef.weaken (VarRef.weaken v .ctrl) .ctrl
  let oldRow := I.rows[i]
  let weakenedRow := oldRow.mapRefs weaken
  let thenRow : BoundaryRow (branchCtx Γ) :=
    { weakenedRow with control := branchThenRef }
  let elseRow : BoundaryRow (branchCtx Γ) :=
    { weakenedRow with control := branchElseRef }
  exact {
    rows :=
      (I.rows.take i.val).map (fun r => r.mapRefs weaken)
      ++ [thenRow, elseRow]
      ++ (I.rows.drop (i.val + 1)).map
           (fun r => r.mapRefs weaken)
  }

/-!
  ### Merge

  Merging two data variables x₁ and x₂ discards them
  (labels them as dead) and introduces a new variable x.
  The interface is relabelled accordingly.
  Merging two control variables does the same, but also
  merges the two boundary rows that correspond to each;
  this can only be done if they already were equal (similar
  to how tapes can only merge branches of the same type).
-/

/-- Merge references. -/
def mergeRef
    {Atom : Type u}
    {τ : VarTy Atom}
    (Γ : Fin n → SlotTy Atom)
    (a b : VarRef Γ τ)
    (h : a.index ≠ b.index)
    {σ : VarTy Atom}
    (v : VarRef Γ σ) :
    VarRef (mergeCtx Γ a b h) σ := by
  by_cases ha : v.index = a.index
  · have hty : τ = σ := by
      have hslot : SlotTy.live τ = SlotTy.live σ := by
        calc
          SlotTy.live τ = Γ a.index := a.type_eq.symm
          _ = Γ v.index := congrArg Γ ha.symm
          _ = SlotTy.live σ := v.type_eq
      cases hslot
      rfl
    cases hty
    exact newestVarRef (discardCtx2 Γ a b h) τ
  · by_cases hb : v.index = b.index
    · have hty : τ = σ := by
        have hslot : SlotTy.live τ = SlotTy.live σ := by
          calc
            SlotTy.live τ = Γ b.index := b.type_eq.symm
            _ = Γ v.index := congrArg Γ hb.symm
            _ = SlotTy.live σ := v.type_eq
        cases hslot
        rfl
      cases hty
      exact newestVarRef (discardCtx2 Γ a b h) τ
    · have hv :
          (discardCtx2 Γ a b h) v.index = SlotTy.live σ := by
        simp [discardCtx2, ha, hb, v.type_eq]
      let v' : VarRef (discardCtx2 Γ a b h) σ :=
        ⟨v.index, hv⟩
      exact VarRef.weaken v' τ


/-- Merge data variables (does not change the boundary shape). -/
def Interface.mergeData
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    (I : Interface Γ)
    (a b : VarRef Γ (.atomic τ))
    (h : a.index ≠ b.index) :
    Interface (mergeCtx Γ a b h) :=
   I.mapRefs (mergeRef Γ a b h)

/-- A control merge is different. It must:
    - find the two rows tagged by the merged control variables;
    - check that their payloads are identical;
    - replace both control refs by the newly introduced control variable;
    - remove one of the now-identical rows.

First, a list helper:
-/
def removeAt (xs : List α) (i : Fin xs.length) : List α :=
  xs.take i.val ++ xs.drop (i.val + 1)

def Interface.mergeControl
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (a b : VarRef Γ .ctrl)
    (h : a.index ≠ b.index)
    (i j : Fin I.rows.length)
    (_hij : i ≠ j)
    (_hi : I.rows[i].control = a)
    (_hj : I.rows[j].control = b)
    (_samePayload : I.rows[i].payload = I.rows[j].payload) :
    Interface (mergeCtx Γ a b h) := by
  let I' := I.mapRefs (fun {σ} v => mergeRef Γ a b h v)
  have hlen : I'.rows.length = I.rows.length := by
    simp only [I', Interface.mapRefs, List.length_map]
  let j' : Fin I'.rows.length :=
    ⟨j.val, by rw [hlen]; exact j.isLt⟩
  exact {
    rows := removeAt I'.rows j'
  }


/-!
  ### Operations

  The operation helper:
    - weakens every existing row into the extended context;
    - construct references to the newly introduced outputs;
    - append those references and their types to the selected row;
    - leave the other rows unchanged, except for weakening their
      references.
-/
def Interface.operationAt
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (i : Fin I.rows.length)
    (_guard : VarRef Γ .ctrl)
    (_guardIsRowTag : I.rows[i].control = _guard)
    (outputs : Mono Atom) :
    Interface (extendCtxByMono Γ (atomizeMono outputs)) := by

  let extra := atomizeMono outputs

  let newΓ := extendCtxByMono Γ extra

  /- Weaken an entire boundary row into the extended context. -/
  let weakenRow :
      BoundaryRow Γ → BoundaryRow newΓ :=
    fun row =>
      { payload :=
          ⟨ row.payload.1,
            VarTuple.weakenAcross row.payload.2 extra ⟩
        control := VarRef.weakenAcross row.control extra }

  /- Retrieve the selected row. -/
  let oldRow := I.rows[i]

  /- Weaken its old references. -/
  let oldVars :=
    VarTuple.weakenAcross oldRow.payload.2 extra

  /- Construct references to the newly introduced outputs. -/
  let outputVars :=
    VarTuple.newlyIntroduced Γ extra

  /- The atomization of list append distributes over append. -/
  have htypes :
      atomizeMono (oldRow.payload.1 ++ outputs) =
        atomizeMono oldRow.payload.1 ++ extra := by
    simp [atomizeMono, extra, List.map_append]

  /- Append old and new references to form the extended payload. -/
  let combinedVars :
      VarTuple newΓ
        (atomizeMono (oldRow.payload.1 ++ outputs)) :=
    htypes ▸ VarTuple.append oldVars outputVars

  /- Construct the updated selected row. -/
  let updatedRow : BoundaryRow newΓ :=
    { payload :=
        ⟨ oldRow.payload.1 ++ outputs,
          combinedVars ⟩
      control := VarRef.weakenAcross oldRow.control extra }

  /- Replace only the selected row. -/
  exact
    { rows :=
        (I.rows.take i.val).map weakenRow
          ++ [updatedRow]
          ++ (I.rows.drop (i.val + 1)).map weakenRow }

/-!
  ### Forward

  Forward is the identity operation.
-/
def Interface.forwardAt
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (i : Fin I.rows.length)
    (guard : VarRef Γ .ctrl)
    (guardIsRowTag : I.rows[i].control = guard)
    (τ : Atom) :
    Interface (extendCtxByMono Γ (atomizeMono [τ])) :=
  I.operationAt i guard guardIsRowTag [τ]

/-!
  ### Discard

  A discard instruction marks its variable as dead;
  it can only be applied to data variables and not
  to control variables.
-/

/--
Rebuild a reference in the context where a data variable has
been discarded, provided the reference is not to that variable.
-/
def VarRef.afterDataDiscard
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    {σ : VarTy Atom}
    (source : VarRef Γ (.atomic τ))
    (v : VarRef Γ σ)
    (different : v.index ≠ source.index) :
    VarRef (discardCtx source) σ :=
  ⟨v.index, by
    simp [discardCtx, different, v.type_eq]⟩


/--
A control reference cannot refer to the data variable being
discarded, because their VarTy constructors are different.
-/
def VarRef.controlAfterDataDiscard
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    (source : VarRef Γ (.atomic τ))
    (v : VarRef Γ .ctrl) :
    VarRef (discardCtx source) .ctrl := by

  have hne : v.index ≠ source.index := by
    intro h

    have hslot :
        SlotTy.live .ctrl =
          SlotTy.live (.atomic τ) := by
      calc
        SlotTy.live .ctrl = Γ v.index :=
          v.type_eq.symm
        _ = Γ source.index :=
          congrArg Γ h
        _ = SlotTy.live (.atomic τ) :=
          source.type_eq

    have hvar : VarTy.ctrl = VarTy.atomic τ := by
      injection hslot with hvar
    cases hvar

  exact VarRef.afterDataDiscard source v hne


/--
Remove all occurrences of a data reference from a VarTuple.

The result contains:
* the remaining atom types;
* references to the remaining variables in the discarded context.
-/
def VarTuple.removeAllDataRef
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    (source : VarRef Γ (.atomic τ)) :
    (xs : Mono Atom) →
    VarTuple Γ (atomizeMono xs) →
    Σ ys : Mono Atom,
      VarTuple (discardCtx source) (atomizeMono ys)
  | [], .nil =>
      ⟨[], .nil⟩
  | a :: xs, .cons v rest => by
      by_cases h : v.index = source.index
      · /- This tuple entry refers to the discarded variable. -/
        have hslot :
            SlotTy.live (.atomic a) =
              SlotTy.live (.atomic τ) := by
          calc
            SlotTy.live (.atomic a) = Γ v.index :=
              v.type_eq.symm
            _ = Γ source.index :=
              congrArg Γ h
            _ = SlotTy.live (.atomic τ) :=
              source.type_eq
        have hvar :
            VarTy.atomic a = VarTy.atomic τ := by
          injection hslot with hvar
        have ha : a = τ := by
          injection hvar with ha
        subst a
        exact VarTuple.removeAllDataRef source xs rest
      · /- This tuple entry survives the discard. -/
        let tail :=
          VarTuple.removeAllDataRef source xs rest
        have hv :
            discardCtx source v.index =
              SlotTy.live (.atomic a) := by
          simp [discardCtx, h, v.type_eq]
        exact
          ⟨ a :: tail.1,
            .cons ⟨v.index, hv⟩ tail.2 ⟩

/-- Interface change after discard. -/
def Interface.discardData
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    (I : Interface Γ)
    (source : VarRef Γ (.atomic τ)) :
    Interface (discardCtx source) := by
  let discardRow :
      BoundaryRow Γ → BoundaryRow (discardCtx source) :=
    fun row =>
      let reduced :=
        VarTuple.removeAllDataRef source row.payload.1 row.payload.2
      { payload :=
          ⟨ reduced.1, reduced.2 ⟩
        control :=
          VarRef.controlAfterDataDiscard source row.control }
  exact
    { rows := I.rows.map discardRow }

end DFG
