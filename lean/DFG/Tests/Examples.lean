import Mathlib.Data.Real.Basic
import Mathlib.Logic.Equiv.Defs
import Init.Data.Random
import DFG.Core.Theory
import DFG.Syntax.Programs
import DFG.Semantics.Interpretation
import DFG.Semantics.ProgramExecution
import DFG.Semantics.Compile

/-!

  # Examples

  Some basic examples DFGs for simple programs
  with numeric operations over floats, some
  relations, and some primitive distributions.

-/

namespace DFG.Examples

inductive Atom
  | real
  | bool
  deriving DecidableEq, Repr

instance : BoolSignature Atom where
  bool := .bool

inductive PureOp
  | zero
  | one
  | add
  | lt
  deriving DecidableEq, Repr

inductive EffectOp
  | gaussian
  | bernoulli
  deriving DecidableEq, Repr

def exampleTheory : Theory Atom where
  Op := PureOp
  domain := fun
    | .zero => []
    | .one  => []
    | .add  => [.real, .real]
    | .lt   => [.real, .real]
  codomain := fun
    | .zero => .real
    | .one  => .real
    | .add  => .real
    | .lt   => .bool

def exampleEffects : EffectSignature Atom where
  Op := EffectOp
  domain := fun
    | .gaussian  => [.real, .real]
    | .bernoulli => [.real]
  codomain := fun
    | .gaussian  => [.real]
    | .bernoulli => [.bool]


/-- Attention!
    For the purpose of this example, we use the StdGen PRNG provided
    by mathlib and pass the PRNG state around using a state monad.
    This is not a commutative monad, so certain optimisations are not
    sound for DFGs, however, we assume that the state is not accessible. -/
structure PRNG where
  state : UInt64
  deriving Repr, DecidableEq

/-- Uniform distribution.
    The denominator ensures that neither endpoint is produced,
    which is useful for Gaussian sampling because the logarithm
    requires a strictly positive input. -/
def uniformOpen01 (g : StdGen) : Float × StdGen :=
  let (n, g') := stdNext g
  (n.toFloat / 2147483563.0, g')

/-- Box–Muller transform for Gaussian sampling. -/
def uniformOpen01M : StateM StdGen Float := do
  let g ← get
  let (u, g') := uniformOpen01 g
  set g'
  pure u

def sampleStandardNormal : StateM StdGen Float := do
  let u₁ ← uniformOpen01M
  let u₂ ← uniformOpen01M
  let r := Float.sqrt (-2.0 * Float.log u₁)
  let θ := 6.283185307179586 * u₂
  pure (r * Float.cos θ)

def sampleGaussian (μ σ : Float) : StateM StdGen Float := do
  let z ← sampleStandardNormal
  pure (μ + σ * z)

/-- Bernoulli distribution. -/
def sampleBernoulli (p : Float) : StateM StdGen Bool := do
  let u ← uniformOpen01M
  pure (u < p)


/-- Interpretation of the atoms and the control token. -/
def atomInterpretation : AddCtrl Atom → Type
  | .data .real => Float
  | .data .bool => Bool
  | .ctrl       => PUnit

/--
Interpret a monomial as a nested product.

The empty monomial is the multiplicative unit.
A singleton monomial is interpreted directly as its atom type.
Longer monomials are right-associated products.
-/
def monoInterpretation : Mono (AddCtrl Atom) → Type
  | [] => PUnit
  | [a] => atomInterpretation a
  | a :: b :: rest =>
      atomInterpretation a × monoInterpretation (b :: rest)

/--
Interpret a polynomial as a sum of monomial interpretations.

The empty polynomial denotes Empty.
A singleton polynomial denotes its monomial directly.
A polynomial with multiple terms denotes a nested sum.
-/
def polyInterpretation : Poly (AddCtrl Atom) → Type
  | [] => Empty
  | [m] => monoInterpretation m
  | m :: n :: rest =>
      monoInterpretation m ⊕ polyInterpretation (n :: rest)

def pUnitSumEquivBool : (PUnit ⊕ PUnit) ≃ Bool where
  toFun
    | .inl _ => false
    | .inr _ => true

  invFun
    | false => .inl PUnit.unit
    | true  => .inr PUnit.unit

  left_inv := by
    intro x
    cases x with
    | inl p =>
        cases p
        rfl
    | inr p =>
        cases p
        rfl

  right_inv := by
    intro b
    cases b <;> rfl

def exampleProductEquiv
    (a : AddCtrl Atom)
    (rest : Mono (AddCtrl Atom)) :
    polyInterpretation [a :: rest] ≃
      (polyInterpretation [[a]] × polyInterpretation [rest]) := by
  cases rest with
  | nil =>
      exact
        { toFun := fun x => (x, PUnit.unit)
          invFun := fun p => p.1

          left_inv := by
            intro x
            rfl

          right_inv := by
            intro p
            cases p.2
            rfl }
  | cons b rest =>
      exact Equiv.refl _


inductive ExampleError
  | invalidGaussianParameters
  | invalidBernoulliProbability
  deriving Repr, DecidableEq

abbrev M :=
  ExceptT ExampleError (StateM StdGen)

/-- Lift a sampling computation into the DFG computation monad. -/
def liftSampler {α : Type}
    (sample : StateM StdGen α) :
    DFGComp M α :=
  ExceptT.mk <|
    ExceptT.mk do
      let value ← sample
      pure (.ok (.ok value))

/-- Raise an example-specific error. -/
def throwExampleError {α : Type}
    (err : ExampleError) :
    DFGComp M α :=
  ExceptT.mk <|
    ExceptT.mk <|
      pure (.error err)

/-- Evaluate Gaussian distribution using the provided monad. -/
def evalGaussian (μ σ : Float) :
    DFGComp M Float :=
  if !(μ.isFinite && σ.isFinite && Float.lt 0.0 σ) then
    throwExampleError ExampleError.invalidGaussianParameters
  else
    liftSampler (sampleGaussian μ σ)

/-- Evaluate Bernoulli distribution using the provided monad. -/
def evalBernoulli (p : Float) :
    DFGComp M Bool :=
  if !(p.isFinite && Float.le 0.0 p && Float.le p 1.0) then
    throwExampleError ExampleError.invalidBernoulliProbability
  else
    liftSampler (sampleBernoulli p)

/-- Evaluator for all operations (pure and effectful). -/
def exampleEvalOperation :
    (op : OpRef exampleTheory exampleEffects) →
    polyInterpretation [dataMono (OpRef.domain op)] →
    DFGComp M
      (polyInterpretation [dataMono (OpRef.codomain op)]) := by
  intro op input
  cases op with
  | pure op =>
      cases op with
      | zero =>
          exact pure (0.0 : Float)
      | one  =>
          exact pure (1.0 : Float)
      | add =>
          let x : Float := input.1
          let y : Float := input.2
          exact pure (x + y)
      | lt =>
          exact pure (Float.lt input.1 input.2)
  | effect op =>
      cases op with
      | gaussian =>
          exact evalGaussian input.1 input.2
      | bernoulli =>
          exact evalBernoulli input

/-- Put semantics together. -/
def exampleSemantics :
    DFGSemantics
      exampleTheory
      exampleEffects
      polyInterpretation
      M where

  unitEquiv := Equiv.refl _
  ctrlEquiv := Equiv.refl _
  boolEquiv := Equiv.refl Bool
  productEquiv := exampleProductEquiv
  evalOperation := exampleEvalOperation

/-- Run computation with given seed.
    Three levels of monads to run! -/
def runWithSeed {α : Type}
    (computation : DFGComp M α)
    (seed : Nat) :
    Except ExampleError (Except RuntimeError α) × StdGen :=
  computation.run.run (mkStdGen seed)


/-!

  ## Example program

  With input x, sample a value y from a standard Gaussian
  and return the largest value.

  initial context : x : real, init : ctrl

  y := if init then Gaussian(0,1)
  b := if init then x < y
  discard(b)
  c₁, c₂ := if init then branch(b)
  discard(init)
  z₁ := if c₁ then y
  z₂ := if c₂ then x
  z := merge(z₁,z₂)
  c := merge(c₁,c₂)
  dicard(x)
  discard(y)

-/

abbrev addAtom
    {n : Nat}
    (Γ : Fin n → SlotTy Atom)
    (a : Atom) :=
  extendCtxByMono Γ (atomizeMono [a])

-- Start from the empty context
def emptyCtx : Fin 0 → SlotTy Atom :=
  Fin.elim0

-- Add a real variable x
abbrev XCtx :=
  extendCtx emptyCtx (.atomic .real)

-- and a control variable that is the entry point of the program
abbrev InitialCtx :=
  extendCtx XCtx .ctrl

def xRef0 : VarRef InitialCtx (.atomic .real) :=
  VarRef.weaken (newestVarRef emptyCtx (.atomic .real)) .ctrl

def initRef0 : VarRef InitialCtx .ctrl :=
  newestVarRef XCtx .ctrl

def initialInterface : Interface InitialCtx where
  rows := [
    {
      payload := ⟨[.real], .cons xRef0 .nil⟩
      control := initRef0
    }
  ]

--Context after each instruction
abbrev C0 := InitialCtx
abbrev C1 := addAtom C0 .real       -- zero
abbrev C2 := addAtom C1 .real       -- one
abbrev C3 := addAtom C2 .real       -- y
abbrev C4 := addAtom C3 .bool       -- b
abbrev C5 := branchCtx C4           -- c₁, c₂
abbrev C6 := addAtom C5 .real       -- z₁
abbrev C7 := addAtom C6 .real       -- z₂

def zeroRef : VarRef C1 (.atomic .real) :=
  newestVarRef C0 (.atomic .real)

def oneRef : VarRef C2 (.atomic .real) :=
  newestVarRef C1 (.atomic .real)

def zeroInC2 : VarRef C2 (.atomic .real) :=
  VarRef.weakenAcross zeroRef [.atomic .real]

def yRef : VarRef C3 (.atomic .real) :=
  newestVarRef C2 (.atomic .real)

def bRef : VarRef C4 (.atomic .bool) :=
  newestVarRef C3 (.atomic .bool)

def xInC3 : VarRef C3 (.atomic .real) :=
  VarRef.weakenAcross xRef0
    [.atomic .real, .atomic .real, .atomic .real]

def xInBranch : VarRef C5 (.atomic .real) :=
  VarRef.weakenAcross xRef0
    [.atomic .real, .atomic .real, .atomic .real,
     .atomic .bool, .ctrl, .ctrl]

def yInBranch : VarRef C5 (.atomic .real) :=
  VarRef.weakenAcross yRef
    [.atomic .bool, .ctrl, .ctrl]

/-- These two helpers select the first or second row. -/
private def row0 {n : Nat} (h : 0 < n) : Fin n :=
  ⟨0, by omega⟩

private def row1 {n : Nat} (h : 1 < n) : Fin n :=
  ⟨1, by omega⟩

@[simp] theorem Interface.operationAt_rows_length
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (i : Fin I.rows.length)
    (guard : VarRef Γ .ctrl)
    (h : I.rows[i].control = guard)
    (outputs : Mono Atom) :
    (I.operationAt i guard h outputs).rows.length =
      I.rows.length := by
  simp [Interface.operationAt, List.length_take, List.length_drop]
  omega

@[simp] theorem Interface.branchAt_rows_length
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (I : Interface Γ)
    (i : Fin I.rows.length) :
    (I.branchAt i).rows.length =
      I.rows.length + 1 := by
  simp [Interface.branchAt, List.length_take, List.length_drop]
  omega

/-- Interfaces at each step. -/
def I0 : Interface C0 :=
  initialInterface

def hI0 : I0.rows.length = 1 :=
  rfl

def i0 : Fin I0.rows.length :=
  row0 (by rw [hI0]; omega)

def I1 : Interface C1 :=
  I0.operationAt i0 I0.rows[i0].control rfl [.real]

def hI1 : I1.rows.length = 1 := by
  simp [I1]
  rfl

def i1 : Fin I1.rows.length :=
  row0 (by rw [hI1]; omega)

def I2 : Interface C2 :=
  I1.operationAt i1 I1.rows[i1].control rfl [.real]

def hI2 : I2.rows.length = 1 := by
  simp [I2]
  rfl

def i2 : Fin I2.rows.length :=
  row0 (by rw [hI2]; omega)

def I3 : Interface C3 :=
  I2.operationAt i2 I2.rows[i2].control rfl [.real]

def hI3 : I3.rows.length = 1 := by
  simp [I3]
  rfl

def i3 : Fin I3.rows.length :=
  row0 (by rw [hI3]; omega)

def I4 : Interface C4 :=
  I3.operationAt i3 I3.rows[i3].control rfl [.bool]

def hI4 : I4.rows.length = 1 := by
  simp [I4]
  rfl

def i4 : Fin I4.rows.length :=
  row0 (by rw [hI4]; omega)

def I5 : Interface C5 :=
  I4.branchAt i4

def hI5 : I5.rows.length = 2 := by
  simp [I5, hI4]

def iThen : Fin I5.rows.length :=
  row0 (by rw [hI5]; omega)

def iElse : Fin I5.rows.length :=
  row1 (by rw [hI5]; omega)

def I6 : Interface C6 :=
  I5.operationAt iThen I5.rows[iThen].control rfl [.real]

def hI6 : I6.rows.length = 2 := by
  simp [I6, hI5]

def iElse6 : Fin I6.rows.length :=
  row1 (by rw [hI6]; omega)

def I7 : Interface C7 :=
  I6.operationAt iElse6 I6.rows[iElse6].control rfl [.real]

def hI7 : I7.rows.length = 2 := by
  simp [I7, hI6]

def iThen7 : Fin I7.rows.length :=
  row0 (by rw [hI7]; omega)

def iElse7 : Fin I7.rows.length :=
  row1 (by rw [hI7]; omega)

/-- The two forward instructions introduce z₁ and z₂. -/
def z1InC6 : VarRef C6 (.atomic .real) :=
  newestVarRef C5 (.atomic .real)

def xInC6 : VarRef C6 (.atomic .real) :=
  VarRef.weakenAcross xInBranch [.atomic .real]

def z1InC7 : VarRef C7 (.atomic .real) :=
  VarRef.weakenAcross z1InC6 [.atomic .real]

def z2InC7 : VarRef C7 (.atomic .real) :=
  newestVarRef C6 (.atomic .real)

/-- Their indices are distinct. -/
def hZ : z1InC7.index ≠ z2InC7.index := by
  decide

/-- Define the data merge. -/
abbrev C8 :=
  mergeCtx C7 z1InC7 z2InC7 hZ

def I8 : Interface C8 :=
  I7.mergeData z1InC7 z2InC7 hZ

def hI8 : I8.rows.length = 2 := by
  simp [I8, Interface.mergeData, Interface.mapRefs]
  rfl

def iThen8 : Fin I8.rows.length :=
  row0 (by rw [hI8]; omega)

def iElse8 : Fin I8.rows.length :=
  row1 (by rw [hI8]; omega)

/-- After data merging, both rows have the same payload.
Their last references (z₁ and z₂) now refer to the same variable. -/
def payloadsEqual :
    I8.rows[iThen8].payload =
      I8.rows[iElse8].payload := by
  simp [
    I8, I7, I6, I5, I4, I3, I2, I1,
    Interface.mergeData, Interface.mapRefs,
    VarTuple.mapRefs, mergeRef
  ]
  rfl

/-- The two controls are now the tags on the two rows of I8. -/
def thenControl8 : VarRef C8 .ctrl :=
  I8.rows[iThen8].control

def elseControl8 : VarRef C8 .ctrl :=
  I8.rows[iElse8].control

def hControl :
    thenControl8.index ≠ elseControl8.index := by
  decide

/-- The control merge produces the context and interface below. -/
abbrev C9 :=
  mergeCtx C8 thenControl8 elseControl8 hControl

def I9 : Interface C9 :=
  I8.mergeControl
    thenControl8 elseControl8 hControl
    iThen8 iElse8
    (by decide)
    rfl rfl
    payloadsEqual

/-- Map references across the data merge and control merge. -/
def xInC7 : VarRef C7 (.atomic .real) :=
  VarRef.weakenAcross xRef0
    [.atomic .real, .atomic .real, .atomic .real,
     .atomic .bool, .ctrl, .ctrl,
     .atomic .real, .atomic .real]

def zeroInC7 : VarRef C7 (.atomic .real) :=
  VarRef.weakenAcross zeroRef
    [.atomic .real, .atomic .real,
     .atomic .bool, .ctrl, .ctrl,
     .atomic .real, .atomic .real]

def oneInC7 : VarRef C7 (.atomic .real) :=
  VarRef.weakenAcross oneRef
    [.atomic .real, .atomic .bool,
     .ctrl, .ctrl,
     .atomic .real, .atomic .real]

def yInC7 : VarRef C7 (.atomic .real) :=
  VarRef.weakenAcross yRef
    [.atomic .bool, .ctrl, .ctrl,
     .atomic .real, .atomic .real]

def bInC7 : VarRef C7 (.atomic .bool) :=
  VarRef.weakenAcross bRef
    [.ctrl, .ctrl,
     .atomic .real, .atomic .real]

/-- The fresh merged data variable is at index zero in C8. -/
def zInC8 : VarRef C8 (.atomic .real) :=
  newestVarRef
    (discardCtx2 C7 z1InC7 z2InC7 hZ)
    (.atomic .real)

/-- Map the references through the two merges. -/
def xInC8 :=
  mergeRef C7 z1InC7 z2InC7 hZ xInC7

def zeroInC8 :=
  mergeRef C7 z1InC7 z2InC7 hZ zeroInC7

def oneInC8 :=
  mergeRef C7 z1InC7 z2InC7 hZ oneInC7

def yInC8 :=
  mergeRef C7 z1InC7 z2InC7 hZ yInC7

def bInC8 :=
  mergeRef C7 z1InC7 z2InC7 hZ bInC7

def zInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl zInC8

def xInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl xInC8

def zeroInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl zeroInC8

def oneInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl oneInC8

def yInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl yInC8

def bInC9 :=
  mergeRef C8 thenControl8 elseControl8 hControl bInC8

/-- Now discard the data variables in sequence. -/
abbrev C10 := discardCtx xInC9

def I10 : Interface C10 :=
  I9.discardData xInC9

def zeroInC10 :=
  VarRef.afterDataDiscard xInC9 zeroInC9 (by decide)

def oneInC10 :=
  VarRef.afterDataDiscard xInC9 oneInC9 (by decide)

def yInC10 :=
  VarRef.afterDataDiscard xInC9 yInC9 (by decide)

def bInC10 :=
  VarRef.afterDataDiscard xInC9 bInC9 (by decide)

def zInC10 :=
  VarRef.afterDataDiscard xInC9 zInC9 (by decide)


abbrev C11 := discardCtx zeroInC10

def I11 : Interface C11 :=
  I10.discardData zeroInC10

def oneInC11 :=
  VarRef.afterDataDiscard zeroInC10 oneInC10 (by decide)

def yInC11 :=
  VarRef.afterDataDiscard zeroInC10 yInC10 (by decide)

def bInC11 :=
  VarRef.afterDataDiscard zeroInC10 bInC10 (by decide)

def zInC11 :=
  VarRef.afterDataDiscard zeroInC10 zInC10 (by decide)


abbrev C12 := discardCtx oneInC11

def I12 : Interface C12 :=
  I11.discardData oneInC11

def yInC12 :=
  VarRef.afterDataDiscard oneInC11 yInC11 (by decide)

def bInC12 :=
  VarRef.afterDataDiscard oneInC11 bInC11 (by decide)

def zInC12 :=
  VarRef.afterDataDiscard oneInC11 zInC11 (by decide)


abbrev C13 := discardCtx yInC12

def I13 : Interface C13 :=
  I12.discardData yInC12

def bInC13 :=
  VarRef.afterDataDiscard yInC12 bInC12 (by decide)

def zInC13 :=
  VarRef.afterDataDiscard yInC12 zInC12 (by decide)

-- Final context
abbrev FinalCtx := discardCtx bInC13

def finalInterface : Interface FinalCtx :=
  I13.discardData bInC13

def zFinal : VarRef FinalCtx (.atomic .real) :=
  VarRef.afterDataDiscard bInC13 zInC13 (by decide)

/-- Helper required for merge instruction below. -/
def hRowsDistinct : iThen8 ≠ iElse8 := by
  intro h
  have hv := congrArg Fin.val h
  norm_num [iThen8, iElse8, row0, row1] at hv

/-- Putting it all together. -/
def exampleProgram :
    Program exampleTheory exampleEffects
      C0 I0 FinalCtx finalInterface := by
  -- zero := if init then 0
  refine .operation
    (.pure .zero)
    I0.rows[i0].control
    .nil
    i0
    rfl
    ?_
  -- one := if init then 1
  refine .operation
    (.pure .one)
    I1.rows[i1].control
    .nil
    i1
    rfl
    ?_
  -- y := if init then Gaussian(zero, one)
  refine .operation
    (.effect .gaussian)
    I2.rows[i2].control
    (.cons zeroInC2 (.cons oneRef .nil))
    i2
    rfl
    ?_
  -- b := if init then x < y
  refine .operation
    (.pure .lt)
    I3.rows[i3].control
    (.cons xInC3 (.cons yRef .nil))
    i3
    rfl
    ?_
  -- c₁, c₂ := if init then branch(b)
  refine .branch
    I4.rows[i4].control
    bRef
    i4
    rfl
    ?_
  -- z₁ := if c₁ then y
  refine .forward
    I5.rows[iThen].control
    yInBranch
    iThen
    rfl
    ?_
  -- z₂ := if c₂ then x
  refine .forward
    I6.rows[iElse6].control
    xInC6
    iElse6
    rfl
    ?_
  -- z := mergeData(z₁, z₂)
  refine .mergeData
    z1InC7 z2InC7 hZ
    ?_
  -- c := mergeControl(c₁, c₂)
  refine .mergeControl
    thenControl8 elseControl8 hControl
    iThen8 iElse8
    hRowsDistinct
    rfl rfl
    payloadsEqual
    ?_
  -- Remove the temporary data variables.
  refine .discard xInC9 ?_
  refine .discard zeroInC10 ?_
  refine .discard oneInC11 ?_
  refine .discard yInC12 ?_
  refine .discard bInC13 ?_
  exact .done finalInterface

/-- Initialize runtime with given semantics. -/
def emptyRuntimeEnv :
    RuntimeEnv (I := polyInterpretation) emptyCtx :=
  fun i => Fin.elim0 i

def initialRuntimeEnv (x : Float) :
    RuntimeEnv (I := polyInterpretation) InitialCtx :=
  extendEnv
    (extendEnv emptyRuntimeEnv (some x))
    (some exampleSemantics.ctrlToken)

/-- Wrap program in runtime environment. -/
def exampleComputation (x : Float) :
    DFGComp M (Option Float) := do
  let ρ ← Program.exec
    exampleSemantics
    exampleProgram
    (initialRuntimeEnv x)
  pure (VarRef.read polyInterpretation zFinal ρ)

/-- Run the program from the seed. -/
def runExample (x : Float) (seed : Nat) :=
  runWithSeed (exampleComputation x) seed

/-- Compile program to flat DFG. -/
def exampleGraph : FlatDFG exampleTheory exampleEffects :=
  DFG.flatten exampleProgram

#check exampleProgram
#check exampleGraph
#eval (runExample 0.5 42).1

end DFG.Examples
