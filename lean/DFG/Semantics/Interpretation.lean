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
inductive AddCtrl (Atom : Type u) : Type u where
  | data : Atom → AddCtrl Atom
  | ctrl
  deriving DecidableEq

/-- We need a helper to collect data value monomials. -/
def dataMono {Atom : Type u}
    (xs : Mono Atom) : Mono (AddCtrl Atom) :=
  xs.map AddCtrl.data

/-- We translate Booleans to the polynomial type given
as the sum of two unit types, but note that the control
type is not interpreted as the unit polynomial type; instead
it will be represented using the option monad over a unit type.
-/
def VarTy.denote {Atom} : VarTy Atom → Poly (AddCtrl Atom)
  | .atomic a => [[.data a]]
  | .ctrl     => [[.ctrl]]
  | .bool     => [[], []]

def SlotTy.denote {Atom} : SlotTy Atom → Poly (AddCtrl Atom)
  | .live x => VarTy.denote x
  | .dead _ => [[]]

/-- Runtime values are obtained by interpreting base types
with the supplied interpretation I and lifting the polynomial
types with the Option monad. -/
abbrev WireValue
       {Atom : Type u}
       (I : Poly (AddCtrl Atom) → Type v)
       (τ : SlotTy Atom) :
       Type v :=
  Option (I (SlotTy.denote τ))

/-- The runtime environment assigns one such value to
every variable. -/
abbrev RuntimeEnv
       {Atom : Type u}
       {I : Poly (AddCtrl Atom) → Type v}
       {n : Nat}
       (Γ : Fin n → SlotTy Atom) : Type v :=
  (i : Fin n) → WireValue I (Γ i)

inductive RuntimeValues
    {Atom : Type u}
    (I : Poly (AddCtrl Atom) → Type v) :
    List (VarTy Atom) → Type (max (u + 1) v) where
  | nil : RuntimeValues I []
  | cons {τ : VarTy Atom} {rest : List (VarTy Atom)} :
      WireValue I (.live τ) →
      RuntimeValues I rest →
      RuntimeValues I (τ :: rest)

/-- Read the value of a variable for the given
interpretation. -/
def VarRef.read
    {Atom : Type u}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (I : Poly (AddCtrl Atom) → Type v)
    (x : VarRef Γ τ)
    (ρ : RuntimeEnv (I := I) Γ) :
    WireValue I (.live τ) :=
  Eq.mp
    (congrArg
      (fun s : SlotTy Atom => WireValue I s)
      x.type_eq)
    (ρ x.index)

/-- Extend the environment with the newest variable value;
mirrors `extendCtx` above. -/
def extendEnv
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (ρ : RuntimeEnv (I := I) Γ)
    (value : WireValue I (.live τ)) :
    RuntimeEnv (I:=I) (extendCtx Γ τ) :=
  Fin.cases value ρ

def extendEnvMany
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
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

/-- Collect together the necessary structure to interpret DFGs.

Requires an interpretation of atomic types
and of operations in the theory and effect signature.
TODO: at the moment effects are treated as operations of the
theory, but we should provide a different handler and a monad?


The encoded unit type and booleans are interpreted as the
usual unit type (at universel level 0) and the usual booleans.
-/
structure DFGSemantics
    {Atom : Type u}
    (T : Theory Atom)
    (E : EffectSignature Atom)
    (I : Poly (AddCtrl Atom) → Type v) where

  /-- The interpretation of the unit polynomial is equivalent
    to the singleton type.
  -/
  unitEquiv : I [[]] ≃ PUnit.{0} -- PUnit at Type 0

  /-- The interpretation of the control token is also equivalent
    to the singleton type.
  -/
  ctrlEquiv : I [[.ctrl]] ≃ PUnit.{0}

  /-- The interpretation of the Boolean polynomial is
    equivalent to Bool.
  -/
  boolEquiv : I [[], []] ≃ Bool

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
    I [dataMono (OpRef.codomain op)]

/-- We can recover the interpretation of the singleton from the above. -/
def DFGSemantics.unitValue
    (S : DFGSemantics T E I) :
    I [[]] :=
  S.unitEquiv.symm PUnit.unit

/-- We can recover the interpretation of the control type from the above. -/
def DFGSemantics.ctrlToken
    (S : DFGSemantics T E I) :
    I [[.ctrl]] :=
  S.ctrlEquiv.symm PUnit.unit

/-- Collect the runtime values of a tuple of atomic variables
  into the interpretation of the corresponding monomial.

  Returns none if at least one of the variables is undefined.
-/
def collectArgs
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I)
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
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I) :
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
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I) :
    (outputs : Mono Atom) →
    RuntimeValues I (outputs.map VarTy.atomic)
  | [] =>
      .nil
  | _ :: rest =>
      .cons none (S.undefinedOutputs rest)

/-- Discard runtime value. -/
def discardEnv
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (S : DFGSemantics T E I)
    (ρ : RuntimeEnv (I := I) Γ)
    (x : VarRef Γ τ) :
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

inductive RuntimeError where
  | mergeConflict
  | invalidWireId
  | invalidEdgeRange
  | wireTypeMismatch
  | invalidInputSize
  | invalidOutputSize
  | invalidGraphShape
  deriving Repr, DecidableEq

end DFG
