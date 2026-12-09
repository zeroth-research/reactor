import DFG.Core.Types
import DFG.Core.Theory
import DFG.Core.Boundary

/-!

  # DFG as programs

  A program is a sequence of instructions of the following form:

    - `operation` denotes

            y := if c then Op(x₁, ..., xₙ)

      where c is a control variable;

    - `branch` denotes

            c₁, c₂ := branch(b)

      where b is a boolean variable and c₁, c₂ are
      control variables;

    - `merge` denotes

            y := merge(y₁, y₂)

      where y₁ and y₂ have to be of the same type;

    - `discard` denotes

            discard(x)

      which makes x unavailable for further use.

  A program also ends with a terminal operation `done`.

  Operations, branch and merge introduce their output variables
  by extending the context:

    - operation introduces as many variables as they output,
      using `extendCtxByMono`;
    - branch introduces two control variables of unit type,
      using `extendCtx` twice;
    - merge introduces one variable of the merged type, using
      `extendCtx`.

  Discarding simply marks a variable as dead using `discardCtx`
  (all newly introduced variables are initially markes as live).

  Consequently, an instruction cannot assign to an old variable,
  and two instructions cannot introduce the same variable: this
  implements static-single assignment (in functional-style).

  A program keeps track of its initial and final contexts, and
  also carries a polynomial boundary together with its boundary rows.
  This lets the type system enforce the boundary transformation
  performed by each branch.
-/

namespace DFG

inductive Program
    {Atom : Type u}
    (T : Theory Atom)
    (E : EffectSignature Atom) :
    {n m : Nat} →
    (Γ : Fin n → SlotTy Atom) →
    Interface Γ →
    (Δ : Fin m → SlotTy Atom) →
    Interface Δ →
    Type (u + 1) where

  /--
    Terminating leaves both the context and its boundary
    representation unchanged.
  -/
  | done
      {n : Nat}
      {Γ : Fin n → SlotTy Atom}
      {entry : Interface Γ} :
      Program T E Γ entry Γ entry

  /--
    An operation consumes the variables in its input context that
    correspond to arguments of the chosen operation and adds
    to the output context as many variables as the chosen
    operations outputs.
  -/
  | operation
      {n m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {entry : Interface Γ}
      {exit : Interface Δ}
      (op : OpRef T E)
      (guard : VarRef Γ .ctrl)
      (arguments : DataTuple Γ (OpRef.domain op))
      (nextRows :
        VarPoly
          (extendCtxByMono Γ (OpRef.outputTypes op))
          entry.shape)
      (rest :
        Program T E
          (extendCtxByMono Γ (OpRef.outputTypes op))
          (Interface.withRows entry nextRows)
          Δ exit) :
      Program T E Γ entry Δ exit

  /--
    A branch changes the boundary polynomial from `A` to
    `branchPoly A`. Its boundary rows are forced to be
    `branchVarPoly rows`, i.e. a then copy followed
    by an else copy, each prefixed by its own control.
  -/
  | branch
      {n m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {entry : Interface Γ}
      {exit : Interface Δ}
      (condition : VarRef Γ .bool)
      (rest :
        Program T E
          (extendCtx (extendCtx Γ .ctrl) .ctrl)
          (Interface.branch entry)
          Δ exit) :
      Program T E Γ entry Δ exit

  /--
    A merge adds one fresh wire. Like an operation, it preserves
    the boundary polynomial.
  -/
  | merge
      {n m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {entry : Interface Γ}
      {exit : Interface Δ}
      {τ : VarTy Atom}
      (left : VarRef Γ τ)
      (right : VarRef Γ τ)
      (sourcesDistinct : left.index ≠ right.index)
      (nextRows : VarPoly (extendCtx Γ τ) entry.shape)
      (rest :
        Program T E
          (extendCtx Γ τ)
          (Interface.withRows entry nextRows)
          Δ exit) :
      Program T E Γ entry Δ exit

  | discard
      {n m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {entry : Interface Γ}
      {exit : Interface Δ}
      {τ : VarTy Atom}
      (source : VarRef Γ τ)
      (nextRows :
        VarPoly
          (discardCtx source)
          entry.shape)
      (rest :
        Program T E
          (discardCtx source)
          (Interface.withRows entry nextRows)
          Δ exit) :
      Program T E Γ entry Δ exit

def Program.domain
    {Atom : Type u}
    (_T : Theory Atom)
    (_E : EffectSignature Atom)
    {n m : Nat}
    (Γ : Fin n → SlotTy Atom)
    (entry : Interface Γ)
    (Δ : Fin m → SlotTy Atom)
    (_exit : Interface Δ) :
    Poly (VarTy Atom) :=
  entry.shape

def Program.codomain
    {Atom : Type u}
    (_T : Theory Atom)
    (_E : EffectSignature Atom)
    {n m : Nat}
    (Γ : Fin n → SlotTy Atom)
    (_entry : Interface Γ)
    (Δ : Fin m → SlotTy Atom)
    (exit : Interface Δ) :
    Poly (VarTy Atom) :=
  exit.shape

def Program.boundary
    {Atom : Type u}
    (_T : Theory Atom)
    (_E : EffectSignature Atom)
    {n m : Nat}
    (Γ : Fin n → SlotTy Atom)
    (entry : Interface Γ)
    (Δ : Fin m → SlotTy Atom)
    (exit : Interface Δ) :
    Poly (VarTy Atom) × Poly (VarTy Atom) :=
  (entry.shape, exit.shape)


end DFG
