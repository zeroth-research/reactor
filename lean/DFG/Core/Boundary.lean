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
  output. The different summands come from the fact that certain
  input/output variables are control-flow variables, whose values
  split the dataflow in two.

  To connect the input/output context of a program to its boundary
  (domain/codomain), we use `boundaryRows`: polynomials of context
  variables which represent tags for the corresponding boundary
  components. We call the pair of a boundary and these tags an interface.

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

  Programs keep an input and output context, where a context is
  a finite sequence of variable types, represented as a function

     Fin n → VarTy Atom.

  `extendCtx Γ τ` adds a fresh variable at index 0 and shifts
  all the old variables by one. This is the usual de Bruijn
  convention for a newly introduced binding.

  `extendCtxByMono Γ types` adds several variables to the
  context (necessary for effectful operations, like multivariate
  distributions.)
-/

/-- Extend a context with a fresh variable. -/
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

/-- Extend a context by a monomial of fresh variables. -/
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
  which component of the type.

  See `branchPoly` below for a concrete explanation of
  how control flow affects the boundary polynomials
  and `branchVarPoly` for how we tag each component.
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


/--
A branch introduces two control variables. If the current
boundary is `A = A₁ + ... + Aₚ`, the new boundary is

`(ctrl × A₁ + ... + ctrl × Aₚ) + (ctrl × A₁ + ... + ctrl × Aₚ)`.

The syntactic `.ctrl` is interpreted as the distinguished
control token by `VarTy.denote`; it is not the empty monomial.
-/
def branchPoly
    {Atom : Type u}
    (A : Poly (VarTy Atom)) :
    Poly (VarTy Atom) :=
  A.map (fun row => VarTy.ctrl :: row) ++
  A.map (fun row => VarTy.ctrl :: row)


/--
  A branch extends the context with two control variables.
  The old rows are weakened into the extended context, and each
  copy is prefixed with the appropriate control reference.
-/
def branchThenRef
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    VarRef
      (extendCtx (extendCtx Γ .ctrl) .ctrl)
      .ctrl :=
  (newestVarRef Γ .ctrl).weaken .ctrl

def branchElseRef
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    VarRef
      (extendCtx (extendCtx Γ .ctrl) .ctrl)
      .ctrl :=
  newestVarRef (extendCtx Γ .ctrl) .ctrl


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


/--
  Branch the interface: duplicate each old row, prefixing one copy
  with the then control and the other with the else control.

  The order agrees with `branchPoly`: then rows first, else rows second.

  In practice, this implements distributivity, i.e., instead of
  having nested sum and product types, we ensure that all products are
  distributed over sums to retain polynomial types (sums of products).
-/
def branchVarPoly
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {A : Poly (VarTy Atom)}
    (rows : VarPoly Γ A) :
    VarPoly
      (extendCtx (extendCtx Γ .ctrl) .ctrl)
      (branchPoly A) :=
  let weakened :=
    VarPoly.weaken (VarPoly.weaken rows .ctrl) .ctrl
  VarPoly.append
    (VarPoly.prefix weakened (branchThenRef Γ))
    (VarPoly.prefix weakened (branchElseRef Γ))

/--
Collect interface of DFG to be
 - the boundary, and
 - the associated variable arrays (rows).
 -/
structure Interface
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) where
  shape : Poly (VarTy Atom)
  rows : VarPoly Γ shape

def Interface.withRows
    {n m : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    (interface : Interface Γ)
    (rows : VarPoly Δ interface.shape) :
    Interface Δ :=
  ⟨interface.shape, rows⟩

def Interface.branch
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (b : Interface Γ) :
    Interface (extendCtx (extendCtx Γ .ctrl) .ctrl) :=
  ⟨branchPoly b.shape, branchVarPoly b.rows⟩

end DFG
