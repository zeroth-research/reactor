import DFG.Core.Types

namespace DFG

universe u

/-!
  # Pure theory and effect signature

  In the pure theory, operations take a monomial of
  values and produces one value of an atomic type.

  In the effect signature, operations take a monomial
  of values and output a monomial of values
  (e.g. multivariate distributions may return correlated
  value).

  Note: at the moment, we assume effects are
  COMMUTATIVE (e.g., probabilities)

  TODO: we could generalise to arbitrary effects
  by introducing a signature of processes (in the style
  of Alan Jeffey) and distinguishing a signature of
  central operations (which commute with all processes).
  General processes would then always require passing
  around a control token (see below the representation
  of control flow).

-/

class BoolSignature (Atom : Type u) where
  bool : Atom

structure Theory (Atom : Type u) where
  Op     : Type u
  domain : Op → Mono Atom
  codomain : Op → Atom

structure EffectSignature (Atom : Type u) where
  Op     : Type u
  domain : Op → Mono Atom
  codomain : Op → Mono Atom

/-- Collect pure and effectful operations in one generic
type for uniform use. -/
inductive OpRef
    {Atom : Type u}
    (T : Theory Atom)
    (E : EffectSignature Atom) : Type u where
  | pure   : T.Op → OpRef T E
  | effect : E.Op → OpRef T E

/-- Input types prescribed by an operation. -/
def OpRef.domain
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom} :
    OpRef T E → Mono Atom
  | .pure op   => T.domain op
  | .effect op => E.domain op

/-- Output type prescribed by an operation. -/
def OpRef.codomain
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom} :
    OpRef T E → Mono Atom
  | .pure op   => [T.codomain op]
  | .effect op => E.codomain op

/-- Cast the codomain of operations as a list
of variable types. -/
def OpRef.outputTypes
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    (op : OpRef T E) : Mono (VarTy Atom) :=
  (OpRef.codomain op).map VarTy.atomic

end DFG
