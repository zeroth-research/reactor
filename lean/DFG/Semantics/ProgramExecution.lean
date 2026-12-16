import DFG.Semantics.Interpretation

/-!
  # Execution of programs

  Operation and branch instructions are enabled when their values
  are all defined; merge is enabled when one of its values is defined.

  The output of an enabled instructions can then be computed
  (by applying an operation, computing the value of the two outputs
  of a branch based on the value of the guard, or propagating the
  single defined input of a merge to the output), making them
  available for the instructions that depend on it, and so on...

  This defines a deterministic interpreter for DFGs that fires
  enabled instructions in order in which they appear; in theory,
  the enabled instructions can be fired in any order though.

  TODO: define different schedulers?
-/

namespace DFG


def Program.exec
    {Atom : Type}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type}
    {M : Type → Type}
    {m n : Nat}
    {Γ : Fin m → SlotTy Atom}
    {Δ : Fin n → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    [Monad M]
    (S : DFGSemantics T E I M)
    (g : Program T E Γ entry Δ exit)
    (ρ : RuntimeEnv (I := I) Γ) :
    DFGComp M (RuntimeEnv (I := I) Δ) :=
  match g with
  /- Terminal instruction: leave the environment unchanged. -/
  | .done _ =>
      pure ρ
  /- Operation:
       y₁, ..., yₖ := if c then Op(x₁, ..., xₙ)

     The operation fires only when its guard and all arguments
     are defined. Otherwise, its outputs are undefined.
  -/
  | .operation op guard arguments _i _guardIsRowTag rest =>
      let outputMono := OpRef.codomain op
      match VarRef.read I guard ρ with
      | none =>
          Program.exec S rest
            (extendEnvMany (I := I) ρ
              (atomizeMono outputMono)
              (S.undefinedOutputs outputMono))
      | some _ =>
          match collectArgs S ρ (OpRef.domain op) arguments with
          | none =>
              Program.exec S rest
                (extendEnvMany (I := I) ρ
                  (atomizeMono outputMono)
                  (S.undefinedOutputs outputMono))
          | some args => do
              let values ← S.evalOperation op args
              let outputValues :=
                S.definedOutputs outputMono values
              Program.exec S rest
                (extendEnvMany (I := I) ρ
                  (atomizeMono outputMono)
                  outputValues)
  /- Forward:
      y := if c then x

      if the guard condition and x are defined, assigns the value
      of x to y.
  -/
  | .forward (τ := a) guard source _i _guardIsRowTag rest =>
      let value : WireValue I (.live (.atomic a)) :=
        match VarRef.read I guard ρ with
        | none => none
        | some _ => VarRef.read I source ρ
      Program.exec S rest
        (extendEnvMany (I := I) ρ
          [.atomic a]
          (.cons value .nil))
  /- Branch:
       c₁, c₂ := if c then branch(b)

     If the guard or condition is undefined, both new controls
     are undefined.

     Otherwise exactly one of the two controls is defined,
     depending on the Boolean condition.
  -/
  | .branch guard condition _i _guardIsRowTag rest =>
      let (thenValue, elseValue) :
          WireValue I (.live .ctrl) ×
          WireValue I (.live .ctrl) :=
        match VarRef.read I guard ρ with
        | none =>
            (none, none)
        | some _ =>
            match VarRef.read I condition ρ with
            | none =>
                (none, none)
            | some b =>
                if S.boolEquiv b then
                  (some S.ctrlToken, none)
                else
                  (none, some S.ctrlToken)
      Program.exec S rest
        (extendEnv (extendEnv ρ thenValue) elseValue)
  /- Data merge:
       y := mergeData(y₁, y₂)

     Consume the two source variables and introduce one
     replacement variable of the same atomic type.
  -/
  | .mergeData a b distinct rest => do
      let ρ' ← mergeEnv S ρ a b distinct
      Program.exec S rest ρ'
  /- Control merge:
       c := mergeControl(c₁, c₂)

     Runtime behavior is the same as data merge. The difference
     is in the statically enforced boundary transformation.
  -/
  | .mergeControl a b distinct _i _j
      _rowsDistinct _tagLeft _tagRight _samePayload rest => do
      let ρ' ← mergeEnv S ρ a b distinct
      Program.exec S rest ρ'
  /- Discard:
       discard(x)

     The source is necessarily an atomic data variable.
     Its slot becomes a defined unit value.
  -/
  | .discard source rest =>
      Program.exec S rest
        (discardEnv S ρ source)
termination_by sizeOf g

end DFG
