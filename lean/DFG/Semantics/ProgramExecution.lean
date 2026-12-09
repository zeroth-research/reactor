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
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    {m n : Nat}
    {Γ : Fin m → SlotTy Atom}
    {Δ : Fin n → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (S : DFGSemantics T E I)
    (g : Program T E Γ entry Δ exit)
    (ρ : RuntimeEnv (I := I) Γ) :
    Except RuntimeError (RuntimeEnv  (I := I) Δ) :=
  match g with
  /- An empty graph leaves the environment unchanged. -/
  | .done =>
      .ok ρ
  /- An operation introduces one fresh atomic output. -/
  | .operation op guard arguments _nextRows rest =>
      let guardValue := guard.read (I := I) ρ
      let outputMono := OpRef.codomain op
      let result : Option (I ([dataMono outputMono])) :=
        match guardValue with
        | none => none
        | some _ =>
            (collectArgs S ρ (OpRef.domain op) arguments).map
              (S.evalOperation op)
      let outputValues : RuntimeValues I (OpRef.outputTypes op) :=
        match result with
        | none => S.undefinedOutputs outputMono
        | some values => S.definedOutputs outputMono values
      Program.exec S rest (extendEnvMany (I := I) ρ _ outputValues)
  /- A branch introduces two fresh unit-valued control wires. -/
  | .branch condition rest =>
      let (thenValue, elseValue) :
          WireValue I (.live .ctrl) × WireValue I (.live .ctrl) :=
        match VarRef.read I condition ρ with
        | none =>
            (none, none)
        | some b =>
            if S.boolEquiv b then
              (some S.ctrlToken, none)
            else
              (none, some S.ctrlToken)
      /-
        The first extension introduces the then wire.
        The second introduces the else wire.

        Thus index 0 is the else wire and index 1 is
        the then wire in the continuation.
      -/
      Program.exec S rest
        (extendEnv (extendEnv ρ thenValue) elseValue)
  /- A merge introduces one fresh variable. -/
  | .merge left right sourcesDistinct _nextRows rest =>
      match VarRef.read I left ρ, VarRef.read I right ρ with
      | none, none =>
          Program.exec S rest (extendEnv ρ none)
      | some x, none =>
          Program.exec S rest (extendEnv ρ (some x))
      | none, some y =>
          Program.exec S rest (extendEnv ρ (some y))
      | some _, some _ =>
          .error RuntimeError.mergeConflict
      -- should be triggered only if the values differ
  | .discard source _nextRows rest =>
    Program.exec S rest (discardEnv S ρ source)
termination_by sizeOf g

end DFG
