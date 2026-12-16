import DFG.Core.Types
import DFG.Core.Theory
import DFG.Core.Boundary

/-!

  # DFG as programs

  A program is a sequence of instructions of the following form:

    - `operation` denotes

            y₁, ..., yₖ := if c then Op(x₁, ..., xₙ)

      where c is a control variable,
      the xs are the arguments to Op (of types given by the domain of Op),
      and the ys are fresh variables (of types given by the codomain of Op);

    - `forward` is a special case of the previous instruction, to
      implement the identity operation:

          y := if c then x

    - `branch` denotes

            c₁, c₂ := if c then branch(b)

      where c is a control variable, b is a boolean variable,
      and c₁, c₂ are fresh control variables;

    - `merge` denotes

            y := merge(y₁, y₂)

      where y₁ and y₂ have to be of the same type
      and y is a fresh variable (note: then can be control variables);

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

universe u

inductive Program
    {Atom : Type u}
    [BoolSignature Atom]
    (T : Theory Atom)
    (E : EffectSignature Atom) :
    {n : Nat} →
    (Γ : Fin n → SlotTy Atom) →
    Interface Γ →
    {m : Nat} →
    (Δ : Fin m → SlotTy Atom) →
    Interface Δ →
    Type u
where
  /- Terminal instruction -/
  | done
      {n : Nat}
      {Γ : Fin n → SlotTy Atom}
      (I : Interface Γ) :
      Program T E Γ I Γ I
  /- Operation:
       y₁, ..., yₖ := if c then Op(x₁, ..., xₙ)

     Adds the output variables and appends their types and
     references to the boundary row controlled by c.
  -/
  | operation
      {n : Nat}
      {m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      (op : OpRef T E)
      (guard : VarRef Γ .ctrl)
      (arguments : DataTuple Γ (OpRef.domain op))
      (i : Fin I.rows.length)
      (guardIsRowTag : I.rows[i].control = guard)
      (rest : Program T E
        (extendCtxByMono Γ
          (atomizeMono (OpRef.codomain op)))
        (I.operationAt i guard guardIsRowTag
          (OpRef.codomain op))
        Δ O) :
      Program T E Γ I Δ O
  /--Forward:
      y := if c then x
  -/
  | forward
      {n m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      {τ : Atom}
      (guard : VarRef Γ .ctrl)
      (source : VarRef Γ (.atomic τ))
      (i : Fin I.rows.length)
      (guardIsRowTag : I.rows[i].control = guard)
      (rest : Program T E
        (extendCtxByMono Γ (atomizeMono [τ]))
        (I.forwardAt i guard guardIsRowTag τ)
        Δ O) :
      Program T E Γ I Δ O
  /- Branch:
       c₁, c₂ := if c then branch(b)

     Adds two control variables and duplicates the selected
     boundary row, tagging the copies with the new controls.
  -/

  | branch
      {n : Nat}
      {m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      (guard : VarRef Γ .ctrl)
      (condition : VarRef Γ
        (.atomic BoolSignature.bool))
      (i : Fin I.rows.length)
      (guardIsRowTag : I.rows[i].control = guard)
      (rest : Program T E
        (branchCtx Γ)
        (I.branchAt i)
        Δ O) :
      Program T E Γ I Δ O

  /- Data merge:
       y := mergeData(y₁, y₂)

     Consumes the two source variables, introduces their
     replacement, and rewrites all boundary references.
     The boundary polynomial's types and row tags are preserved.
  -/

  | mergeData
      {n : Nat}
      {m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      {τ : Atom}
      (a b : VarRef Γ (.atomic τ))
      (distinct : a.index ≠ b.index)
      (rest : Program T E
        (mergeCtx Γ a b distinct)
        (I.mergeData a b distinct)
        Δ O) :
      Program T E Γ I Δ O

  /- Control merge:
       c := mergeControl(c₁, c₂)

     Consumes the two control variables, introduces their
     replacement, retags the selected rows, and coalesces
     the rows whose payloads are equal.
  -/

  | mergeControl
      {n : Nat}
      {m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      (a b : VarRef Γ .ctrl)
      (distinct : a.index ≠ b.index)
      (i j : Fin I.rows.length)
      (rowsDistinct : i ≠ j)
      (tagLeft : I.rows[i].control = a)
      (tagRight : I.rows[j].control = b)
      (samePayload : I.rows[i].payload = I.rows[j].payload)
      (rest : Program T E
        (mergeCtx Γ a b distinct)
        (I.mergeControl a b distinct i j
          rowsDistinct tagLeft tagRight samePayload)
        Δ O) :
      Program T E Γ I Δ O

  /- Data discard:
       discard(x)

     Marks a data variable dead and removes its occurrences
     from the boundary payloads.

     There is deliberately no constructor for discarding
     a control variable.
  -/

  | discard
      {n : Nat}
      {m : Nat}
      {Γ : Fin n → SlotTy Atom}
      {Δ : Fin m → SlotTy Atom}
      {I : Interface Γ}
      {O : Interface Δ}
      {τ : Atom}
      (source : VarRef Γ (.atomic τ))
      (rest : Program T E
        (discardCtx source)
        (I.discardData source)
        Δ O) :
      Program T E Γ I Δ O


/-! Boundary polynomial of a program -/

def Program.domain
    {Atom : Type u}
    (_T : Theory Atom)
    (_E : EffectSignature Atom)
    {n m : Nat}
    (Γ : Fin n → SlotTy Atom)
    (entry : Interface Γ)
    (Δ : Fin m → SlotTy Atom)
    (_exit : Interface Δ) :
    Poly Atom :=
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
    Poly Atom :=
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
    Poly Atom × Poly Atom :=
  (entry.shape, exit.shape)

end DFG
