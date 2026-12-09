/-!

  # Types

  Atomic types come from a given signature. On top of these
  we build three different kinds of types:
    - Polynomial types for boundaries (domain/codomain) of DFGs
    - Variable types that type the wires of DFGs and distinguish
      control-flow from dataflow;
    - Slot types that allow us to discard variables by marking
      them as dead.

-/

namespace DFG

universe u

/-!
  ## Polynomial types

  Coproducts/sums of products of basic types from
  a chosen signature.

  Represented as lists of lists of atomic types.
-/

/-- A monomial is a finite product of atomic types. -/
abbrev Mono (A : Type u) := List A

/-- A polynomial is a finite sum of monomials. -/
abbrev Poly (A : Type u) := List (Mono A)

/-!
  ## Variable types

  In a DFG, wires represent individual variables and
  thus do not arbitrary polynomial types;
  they can carry only three different types of values:
  - atomic types (for data and control flow);
  - unit types (for control flow only);
  - booleans (they are distinguished as they may not be
    supplied explicitly a part of the theory, but
    we need them explicitly to branch on some guard;
    though if the theory does not supply them, it could
    not have used if-then-else in the first place).
-/

inductive VarTy (Atom : Type u) : Type u where
  | atomic : Atom → VarTy Atom
  | ctrl
  | bool
  deriving DecidableEq

/-!
  ## Slot variable types

  We need a mechanism to discard variables: for this
  we simply mark them as dead in the context (fresh variables
  are marked as alive when created).
-/

inductive SlotTy (Atom : Type u) : Type u where
  | live : VarTy Atom → SlotTy Atom
  | dead : VarTy Atom → SlotTy Atom
  deriving DecidableEq

def SlotTy.wireType {Atom} : SlotTy Atom → VarTy Atom
  | .live τ => τ
  | .dead τ => τ

end DFG
