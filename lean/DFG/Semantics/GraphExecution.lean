import DFG.Semantics.Interpretation
import DFG.Syntax.Graphs

/-!

  # Execution of graphs

  Just as for programs, we can execute graph directly as dataflow
  machines that assign values to each edge and propagate them
  through nodes according to the instruction type of each node.

  The flat runtime is heterogeneous: each wire stores its declared
  `VarTy` together with a value of the corresponding interpretation.
  The explicit matches below are intentional.  The intermediate
  `Except` computations have result types in different universes
  (`Nat`, `VarTy Atom`, interpretation values, and whole runtimes),
  so binding them all in one `do` block can force an invalid universe
  equality.
-/

universe u v

namespace DFG

/-- GraphValue uses VarTy, not SlotTy.
    The static distinction between live and dead variables belongs
    to programs; the flattened graph stores the original type of
    each wire. -/
abbrev GraphValue
    (Atom : Type u)
    (I : Poly (AddCtrl Atom) → Type v) :=
  Option (Σ τ : VarTy Atom, I (VarTy.denote τ))

abbrev GraphRuntime
    (Atom : Type u)
    (I : Poly (AddCtrl Atom) → Type v) :=
  Array (GraphValue Atom I)

/-- Read a heterogeneous graph value at a statically expected type. -/
def GraphValue.readAs
    {Atom : Type u}
    [DecidableEq Atom]
    {I : Poly (AddCtrl Atom) → Type v}
    (τ : VarTy Atom)
    (value : GraphValue Atom I) :
    Except RuntimeError (WireValue I (.live τ)) :=
  match value with
  | none =>
      .ok none
  | some ⟨actualType, x⟩ =>
      if h : actualType = τ then
        .ok (some (h ▸ x))
      else
        .error .wireTypeMismatch

/-- Pack a typed value into the heterogeneous graph representation. -/
def GraphValue.pack
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    (τ : VarTy Atom)
    (value : Option (I (VarTy.denote τ))) :
    GraphValue Atom I :=
  value.map fun x =>
    (⟨τ, x⟩ : Σ σ : VarTy Atom, I (VarTy.denote σ))

/-- Convert one context slot into a flat graph value.
    Dead slots do not have an available runtime value. -/
def packSlotValue
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {τ : SlotTy Atom}
    (value : WireValue I τ) :
    GraphValue Atom I :=
  match τ with
  | .live t =>
      value.map fun x =>
        (⟨t, x⟩ : Σ σ : VarTy Atom, I (VarTy.denote σ))
  | .dead _ =>
      none

/-- Convert an environment to wire-ID order (i.e., the reverse). -/
def RuntimeEnv.toGraphRuntime
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (ρ : RuntimeEnv (I := I) Γ) :
    GraphRuntime Atom I :=
  (Array.ofFn (fun i : Fin n => packSlotValue (ρ i))).reverse

namespace FlatDFG

/-- Read an edge from the edge array. -/
def readEdge
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    (g : FlatDFG T E)
    (edgeIndex : Nat) :
    Except RuntimeError Nat :=
  match g.edges[edgeIndex]? with
  | some wireId => .ok wireId
  | none => .error .invalidEdgeRange

/-- Recover the declared type of a wire. -/
def getWireType
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    (g : FlatDFG T E)
    (wireId : Nat) :
    Except RuntimeError (VarTy Atom) :=
  match g.wireTypes[wireId]? with
  | some τ => .ok τ
  | none => .error .invalidWireId

/-- Read a wire, checking that its declared and stored types agree
    with the expected type. -/
def readWire
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I)
    (wireId : Nat)
    (expected : VarTy Atom) :
    Except RuntimeError (Option (I (VarTy.denote expected))) :=
  match g.getWireType wireId with
  | .error e =>
      .error e
  | .ok actual =>
      if actual = expected then
        match values[wireId]? with
        | none =>
            .error .invalidWireId
        | some value =>
            value.readAs expected
      else
        .error .wireTypeMismatch

/-- Collect operation arguments from consecutive edge entries.
    The result has type `I [dataMono inputs]`, just like `collectArgs`
    in the high-level interpreter.

    `DFGSemantics.productEquiv` lets us reconstruct the monomial
    of an argument tuple from the individual atomic wires. -/
def collectArgsAt
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I) :
    (inputs : Mono Atom) →
    Nat →
    Except RuntimeError (Option (I [dataMono inputs]))
  | [], _ =>
      .ok (some S.unitValue)
  | a :: rest, edgeIndex =>
      match g.readEdge edgeIndex with
      | .error e =>
          .error e
      | .ok wireId =>
          match g.readWire values wireId (.atomic a) with
          | .error e =>
              .error e
          | .ok xValue =>
              match g.collectArgsAt S values rest (edgeIndex + 1) with
              | .error e =>
                  .error e
              | .ok restValue =>
                  match xValue, restValue with
                  | some x, some xs =>
                      .ok (some (
                        (S.productEquiv (.data a) (dataMono rest)).symm
                          (x, xs)))
                  | _, _ =>
                      .ok none

/-- Convert a defined product result into individual graph values.
    An operation returns one product value, whereas the flat graph
    needs one entry for each output wire. We therefore split the
    product recursively. -/
def packDefinedOutputs
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I) :
    (outputs : Mono Atom) →
    I [dataMono outputs] →
    Array (GraphValue Atom I)
  | [], _ =>
      #[]
  | a :: rest, value =>
      let pair :=
        (S.productEquiv (.data a) (dataMono rest)).toFun value
      #[GraphValue.pack (.atomic a) (some pair.1)] ++
        packDefinedOutputs S rest pair.2

/-- Produce one undefined graph value for each output. -/
def packUndefinedOutputs
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v} :
    Mono Atom → Array (GraphValue Atom I)
  | [] =>
      #[]
  | _ :: rest =>
      #[none] ++ packUndefinedOutputs rest

/-- Split either a defined or undefined operation result. -/
def packOperationOutputs
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I)
    (outputs : Mono Atom)
    (result : Option (I [dataMono outputs])) :
    Array (GraphValue Atom I) :=
  match result with
  | none =>
      packUndefinedOutputs outputs
  | some value =>
      packDefinedOutputs S outputs value

/-- Execute one graph node. This implements the same behavior
    as for program nodes:
        - an operation produces none if its guard is undefined,
          or if any required argument is undefined;
        - a branch with an undefined condition produces two
          undefined unit wires;
        - a merge returns the sole defined input, or none if
          both inputs are undefined; a merge where both inputs
          are defined raises mergeConflict, even if their values
          happen to be equal. -/
def execNode
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I)
    (node : Node T E) :
    Except RuntimeError (GraphRuntime Atom I) :=
  match node with
  /- Operation edges are `[guard, argument₁, ..., argumentₙ]`.
     Output values are appended in signature order. -/
  | .operation op edgeStart =>
      match g.readEdge edgeStart with
      | .error e =>
          .error e
      | .ok guardId =>
          match g.readWire values guardId .ctrl with
          | .error e =>
              .error e
          | .ok none =>
              .ok (values ++
                packOperationOutputs S (OpRef.codomain op) none)
          | .ok (some _) =>
              match g.collectArgsAt S values
                  (OpRef.domain op) (edgeStart + 1) with
              | .error e =>
                  .error e
              | .ok args =>
                  let result := args.map (S.evalOperation op)
                  .ok (values ++
                    packOperationOutputs S (OpRef.codomain op) result)
  /- Branch edges are `[condition]`.
     Outputs are appended in then/else order. -/
  | .branch edgeStart =>
      match g.readEdge edgeStart with
      | .error e =>
          .error e
      | .ok conditionId =>
          match g.readWire values conditionId .bool with
          | .error e =>
              .error e
          | .ok conditionValue =>
              let (thenValue, elseValue) :
                  Option (I [[.ctrl]]) × Option (I [[.ctrl]]) :=
                match conditionValue with
                | none =>
                    (none, none)
                | some b =>
                    if S.boolEquiv b then
                      (some S.ctrlToken, none)
                    else
                      (none, some S.ctrlToken)
              .ok (values ++
                #[ GraphValue.pack .ctrl thenValue
                 , GraphValue.pack .ctrl elseValue ])
  /- Merge edges are `[left, right]`.
     Both source wires must have the same declared type. -/
  | .merge edgeStart =>
      match g.readEdge edgeStart with
      | .error e =>
          .error e
      | .ok leftId =>
          match g.readEdge (edgeStart + 1) with
          | .error e =>
              .error e
          | .ok rightId =>
              match g.getWireType leftId with
              | .error e =>
                  .error e
              | .ok leftType =>
                  match g.getWireType rightId with
                  | .error e =>
                      .error e
                  | .ok rightType =>
                      if h : leftType = rightType then
                        match g.readWire values leftId leftType with
                        | .error e =>
                            .error e
                        | .ok leftValue =>
                            match g.readWire values rightId rightType with
                            | .error e =>
                                .error e
                            | .ok rightValueRaw =>
                                let rightValue :
                                    Option (I (VarTy.denote leftType)) :=
                                  h.symm ▸ rightValueRaw
                                match leftValue, rightValue with
                                | none, none =>
                                    .ok (values.push
                                      (GraphValue.pack leftType none))
                                | some x, none =>
                                    .ok (values.push
                                      (GraphValue.pack leftType (some x)))
                                | none, some y =>
                                    .ok (values.push
                                      (GraphValue.pack leftType (some y)))
                                | some _, some _ =>
                                    .error .mergeConflict
                      else
                        .error .wireTypeMismatch
  /- Discard edges are `[source]`.
     The array position is retained, but the value is cleared. -/
  | .discard edgeStart =>
      match g.readEdge edgeStart with
      | .error e =>
          .error e
      | .ok sourceId =>
          match g.getWireType sourceId with
          | .error e =>
              .error e
          | .ok _sourceType =>
              if _h : sourceId < values.size then
                .ok (values.set! sourceId none)
              else
                .error .invalidWireId

/-- Execute a list of graph nodes in order.
The graph is executed with a loop over the node array. -/
def execNodes
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (g : FlatDFG T E) :
    List (Node T E) →
    GraphRuntime Atom I →
    Except RuntimeError (GraphRuntime Atom I)
  | [], values =>
      .ok values
  | node :: rest, values => do
      let nextValues ← g.execNode S values node
      g.execNodes S rest nextValues

/-!
  Before and after execution, check that the runtime array is
  consistent with the graph's declared wire types.
-/

/-- Check the stored value at one wire against its declared type.
    An absent array index is invalid; a present `none` graph value is
    a valid undefined wire. -/
def checkStoredWire
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I)
    (wireId : Nat) :
    Except RuntimeError Unit :=
  match g.getWireType wireId with
  | .error e =>
      .error e
  | .ok τ =>
      match values[wireId]? with
      | none =>
          .error .invalidWireId
      | some value =>
          match value.readAs τ with
          | .error e =>
              .error e
          | .ok _ =>
              .ok ()

/-- Check all wires in the first `count` positions. -/
def validatePrefix
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I) :
    Nat → Except RuntimeError Unit
  | 0 =>
      .ok ()
  | Nat.succ n => do
      g.checkStoredWire values n
      g.validatePrefix values n

/-- Check that the supplied runtime represents the graph inputs. -/
def validateInitial
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (g : FlatDFG T E)
    (initial : GraphRuntime Atom I) :
    Except RuntimeError Unit := do
  if initial.size != g.inputCount then
    throw .invalidInputSize
  if g.inputCount > g.wireTypes.size then
    throw .invalidGraphShape
  g.validatePrefix initial g.inputCount

/-- Check the final runtime against all declared graph wires. -/
def validateFinal
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (g : FlatDFG T E)
    (values : GraphRuntime Atom I) :
    Except RuntimeError Unit := do
  if values.size != g.wireTypes.size then
    throw .invalidOutputSize
  g.validatePrefix values g.wireTypes.size

/-- Main execution function. -/
def exec
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (g : FlatDFG T E)
    (initial : GraphRuntime Atom I) :
    Except RuntimeError (GraphRuntime Atom I) :=
  match g.validateInitial initial with
  | .error e =>
      .error e
  | .ok _ =>
      match g.execNodes S g.nodes.toList initial with
      | .error e =>
          .error e
      | .ok finalValues =>
          match g.validateFinal finalValues with
          | .error e =>
              .error e
          | .ok _ =>
              .ok finalValues

end FlatDFG

end DFG
