import Mathlib.Logic.Equiv.Defs
import DFG.Syntax.Programs


/-!

  # Runtime and semantics

  DFGs have an operational semantics: they run as dataflow machines
  where each type τ is interpreted as Option τ = I(τ)+`none`,
  where I is the interpretation of polynomial types and `none`
  represents an undefined value.

-/

namespace DFG

/--
The interpretation of syntactic wire types is defined over
`AddCtrl Atom`. In particular, `.ctrl` denotes a
singleton containing the distinguished control token, not the
empty monomial (which remains the multiplicative unit).
-/
inductive AddCtrl (Atom : Type) : Type where
  | data : Atom → AddCtrl Atom
  | ctrl
  deriving DecidableEq

/-- Helper to collect data value monomials. -/
def dataMono {Atom : Type}
    (xs : Mono Atom) : Mono (AddCtrl Atom) :=
  xs.map AddCtrl.data

/-- Translate Booleans to the polynomial type given
as the sum of two unit types, but note that the control
type is not interpreted as the unit polynomial type; instead
it will be represented using the option monad over a unit type.
-/
def VarTy.denote {Atom} : VarTy Atom → Poly (AddCtrl Atom)
  | .atomic a => [[.data a]]
  | .ctrl     => [[.ctrl]]

def SlotTy.denote {Atom} : SlotTy Atom → Poly (AddCtrl Atom)
  | .live x => VarTy.denote x
  | .dead _ => [[]]

/-- Runtime values are obtained by interpreting base types
with the supplied interpretation I and lifting the polynomial
types with the Option monad.

First, each wire of type τ carries a runtime value of type
Option (I τ). -/
abbrev WireValue
       {Atom : Type}
       (I : Poly (AddCtrl Atom) → Type)
       (τ : SlotTy Atom) :
       Type :=
  Option (I (SlotTy.denote τ))

/-- The runtime environment assigns one runtime value to
every wire/variable in the context Γ. -/
abbrev RuntimeEnv
       {Atom : Type}
       {I : Poly (AddCtrl Atom) → Type}
       {n : Nat}
       (Γ : Fin n → SlotTy Atom) : Type :=
  (i : Fin n) → WireValue I (Γ i)

/-- List of runtime values. -/
inductive RuntimeValues
    {Atom : Type}
    (I : Poly (AddCtrl Atom) → Type) :
    List (VarTy Atom) → Type where
  | nil : RuntimeValues I []
  | cons {τ : VarTy Atom} {rest : List (VarTy Atom)} :
      WireValue I (.live τ) →
      RuntimeValues I rest →
      RuntimeValues I (τ :: rest)

/-- Read the value of a variable for the given
interpretation. -/
def VarRef.read
    {Atom : Type}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (I : Poly (AddCtrl Atom) → Type)
    (x : VarRef Γ τ)
    (ρ : RuntimeEnv (I := I) Γ) :
    WireValue I (.live τ) :=
  Eq.mp
    (congrArg
      (fun s : SlotTy Atom => WireValue I s)
      x.type_eq)
    (ρ x.index)

/-- Extend the runtime environment with the newest variable
value; mirrors `extendCtx` above. -/
def extendEnv
    {Atom : Type}
    {I : Poly (AddCtrl Atom) → Type}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (ρ : RuntimeEnv (I := I) Γ)
    (value : WireValue I (.live τ)) :
    RuntimeEnv (I:=I) (extendCtx Γ τ) :=
  Fin.cases value ρ

/-- Extend the runtime environment with several values
(needed for operations that return more than one value). -/
def extendEnvMany
    {Atom : Type}
    {I : Poly (AddCtrl Atom) → Type}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (ρ : RuntimeEnv (I := I) Γ) :
    (types : List (VarTy Atom)) →
    RuntimeValues I types →
    RuntimeEnv (I := I) (extendCtxByMono Γ types)
  | [], .nil =>
      ρ
  | _ :: rest, .cons value restValues =>
      extendEnvMany (extendEnv (I := I) ρ value) rest restValues


/-- Collect all runtime errors to use in an exception monad. -/
inductive RuntimeError where
  | mergeConflict -- when merged variables are both defined
  | invalidWireId -- when referencing a variable out-of-bounds
  | invalidEdgeRange -- when referencing an edge out-of-bounds
  | wireTypeMismatch
  | invalidInputSize
  | invalidOutputSize
  | invalidGraphShape
  deriving Repr, DecidableEq

/-- Interpret effects as the computations of a monad;
    use monad transformer to compose them with error monad. -/
abbrev DFGComp (M : Type → Type)
               [Monad M]
               (α : Type) : Type :=
  ExceptT RuntimeError M α

/-- Collect together the necessary structure to interpret DFGs.

Requires an interpretation of atomic types
and of operations in the theory and effect signature.

The encoded unit type and booleans are interpreted as the
built-in unit type and built-in booleans.
-/
structure DFGSemantics
    {Atom : Type}
    [BoolSignature Atom]
    (T : Theory Atom)
    (E : EffectSignature Atom)
    (I : Poly (AddCtrl Atom) → Type)
    (M : Type → Type)
    [Monad M] where

  /-- The interpretation of the unit polynomial is equivalent
    to the singleton type.
  -/
  unitEquiv : I [[]] ≃ PUnit

  /-- The interpretation of the control token is also equivalent
    to the singleton type.
  -/
  ctrlEquiv : I [[.ctrl]] ≃ PUnit

  /-- The interpretation of the Boolean polynomial is
    equivalent to Bool.
  -/
  boolEquiv : I [[.data BoolSignature.bool]] ≃ Bool

  /-- The interpretation of a product can be decomposed into
    the interpretation of its first component and its tail.

    I [a :: rest] corresponds to I [[a]] × I [rest].
  -/
  productEquiv :
    (a : AddCtrl Atom) →
    (rest : Mono (AddCtrl Atom)) →
    I [a :: rest] ≃ (I [[a]] × I [rest])

  /-- Evaluate an operation on defined inputs. -/
  evalOperation :
    (op : OpRef T E) →
    I [dataMono (OpRef.domain op)] →
    DFGComp M (I [dataMono (OpRef.codomain op)])

/-- We can recover the interpretation of the singleton from the above. -/
def DFGSemantics.unitValue
    {Atom : Type}
    [BoolSignature Atom]
    (T : Theory Atom)
    (E : EffectSignature Atom)
    (I : Poly (AddCtrl Atom) → Type)
    (M : Type → Type)
    [Monad M]
    (S : DFGSemantics T E I M) :
    I [[]] :=
  S.unitEquiv.symm PUnit.unit

/-- We can recover the interpretation of the control type from the above. -/
def DFGSemantics.ctrlToken
    {Atom : Type}
    [BoolSignature Atom]
    (T : Theory Atom)
    (E : EffectSignature Atom)
    (I : Poly (AddCtrl Atom) → Type)
    (M : Type → Type)
    [Monad M]
    (S : DFGSemantics T E I M) :
    I [[.ctrl]] :=
  S.ctrlEquiv.symm PUnit.unit

/-- Collect the runtime values of a tuple of atomic variables
  into the interpretation of the corresponding monomial.

  Returns none if at least one of the variables is undefined.
-/
def collectArgs
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    [Monad M]
    (S : DFGSemantics T E I M)
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (ρ : RuntimeEnv (I := I) Γ) :
    (inputs : Mono Atom) →
    DataTuple Γ inputs →
    Option (I [dataMono inputs])
  /- The empty tuple denotes the unit value. -/
  | [], .nil =>
      some S.unitValue
  /-
    For a nonempty tuple:
      1. Read the first variable.
      2. Recursively collect the remaining variables.
      3. Combine the two values using productEquiv.
  -/
  | a :: rest, .cons x xs =>
      match VarRef.read I x ρ,
            collectArgs S ρ rest xs with
      | some xValue, some restValue =>
          some ((S.productEquiv (.data a) (dataMono rest)).symm
            (xValue, restValue))
      | _, _ =>
          none

def DFGSemantics.definedOutputs
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    [Monad M]
    (S : DFGSemantics T E I M) :
    (outputs : Mono Atom) →
    I [dataMono outputs] →
    RuntimeValues I (outputs.map VarTy.atomic)
  | [], _ =>
      .nil
  | a :: rest, value =>
      let pair :=
        (S.productEquiv (.data a) (dataMono rest)).toFun value
      .cons (some pair.1) (S.definedOutputs rest pair.2)

def DFGSemantics.undefinedOutputs
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    [Monad M]
    (S : DFGSemantics T E I M) :
    (outputs : Mono Atom) →
    RuntimeValues I (outputs.map VarTy.atomic)
  | [] =>
      .nil
  | _ :: rest =>
      .cons none (S.undefinedOutputs rest)

/-- Consume two distinct wires, replacing both with defined
    unit values in the dead context slots. This is used by
    both data and control merges. -/
def consumeEnv2
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    {M : Type → Type}
    [Monad M]
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (S : DFGSemantics T E I M)
    (ρ : RuntimeEnv (I := I) Γ)
    (a b : VarRef Γ τ)
    (distinct : a.index ≠ b.index) :
    RuntimeEnv (I := I) (discardCtx2 Γ a b distinct) := by
  classical
  intro i
  by_cases ha : i = a.index
  · have hctx :
        discardCtx2 Γ a b distinct i = SlotTy.dead τ := by
      simp [discardCtx2, ha]
    rw [hctx]
    exact some S.unitValue
  · by_cases hb : i = b.index
    · have hctx :
          discardCtx2 Γ a b distinct i = SlotTy.dead τ := by
        simp [discardCtx2, hb, Ne.symm distinct]
      rw [hctx]
      exact some S.unitValue
    · have hctx :
          discardCtx2 Γ a b distinct i = Γ i := by
        simp [discardCtx2, ha, hb]
      rw [hctx]
      exact ρ i

/-- Runtime semantics of consuming two wires and introducing
    a replacement wire of the same type. -/
def mergeEnv
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    {M : Type → Type}
    [Monad M]
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (S : DFGSemantics T E I M)
    (ρ : RuntimeEnv (I := I) Γ)
    (a b : VarRef Γ τ)
    (distinct : a.index ≠ b.index) :
    DFGComp M
      (RuntimeEnv (I := I) (mergeCtx Γ a b distinct)) := do
  let leftValue := VarRef.read I a ρ
  let rightValue := VarRef.read I b ρ
  let mergedValue : WireValue I (.live τ) ←
    match leftValue, rightValue with
    | none, none =>
        pure none
    | some x, none =>
        pure (some x)
    | none, some y =>
        pure (some y)
    | some _, some _ =>
        throw RuntimeError.mergeConflict
  let consumed :=
    consumeEnv2 S ρ a b distinct
  pure (extendEnv consumed mergedValue)

/-- Discard runtime value. -/
def discardEnv
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : Atom}
    [Monad M]
    (S : DFGSemantics T E I M)
    (ρ : RuntimeEnv (I := I) Γ)
    (x : VarRef Γ (.atomic τ)) :
    RuntimeEnv (I := I) (discardCtx x) :=
  fun i =>
    if h : i = x.index then
      by
        subst i
        simp only [discardCtx, WireValue, SlotTy.denote]
        exact some S.unitValue
    else
      by
        simp only [discardCtx, h]
        exact ρ i

end DFG
