import DFG.Syntax.Programs
import DFG.Syntax.Graphs

/-!

  # Compile programs to graphs

  Ultimately, we want to regard programs as a high-level notation
  for DFGs, while their representation as graphs is the one we will
  keep in memory and execute.

  This file provides the infrastructure to translate between from
  one to the other.

  Programs use de Bruijn-style contexts: index 0 is the newest wire.
  For graphs, we number wires in the opposite direction: initial wires
  first, then newly introduced wires in creation order.

  A reference in a context of length n then translates to:
    x.toWireId = n-1-x.index

  The context does not change old wire IDs:
    - an operation or merge introduces wire n;
    - a branch introduces its then wire as n,
      followed by its else wire as n + 1;
    - a discard does not change

  All edges point to previously introduced wires.
  Every node introduces its outputs after its inputs,
  so the node array is a topological ordering of the graph.

  The main compiler function `DFG.flattenAux` traverses the
  program recursively.
-/

namespace DFG

/-- Mapping from a context index to a graph wire ID.

    Context indices count backwards: index 0 is the newest
    variable, whereas graph wire IDs count forwards.
-/
def VarRef.toWireId
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ) : Nat :=
  n - 1 - x.index.val

/-- The type carried by a variable reference. -/
def VarRef.varType
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (_x : VarRef Γ τ) : VarTy Atom :=
  τ

/-- Convert a tuple of variable references into wire IDs. -/
def VarTuple.toWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    (types : Mono (VarTy Atom)) →
    VarTuple Γ types →
    Array Nat
  | [], .nil =>
      #[]
  | _ :: restTypes, .cons x rest =>
      #[x.toWireId] ++ VarTuple.toWireIds restTypes rest

/-- Convert the data payload of a boundary row into wire IDs. -/
def BoundaryRow.payloadToWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (row : BoundaryRow Γ) :
    Array Nat :=
  VarTuple.toWireIds
    (atomizeMono row.payload.1)
    row.payload.2

/-- Convert all boundary payloads into arrays of wire IDs.

    The result preserves boundary row order.
-/
def Interface.toWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (interface : Interface Γ) :
    Array (Array Nat) :=
  interface.rows.toArray.map
    BoundaryRow.payloadToWireIds

/-- Convert the control tags of all boundary rows into wire IDs.

    Entry i corresponds to boundary row i.
-/
def Interface.controlWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (interface : Interface Γ) :
    Array Nat :=
  interface.rows.toArray.map
    (fun row => row.control.toWireId)

/-- Append the wire IDs of an operation's data arguments. -/
def DataTuple.appendWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    {xs : Mono Atom} →
    DataTuple Γ xs →
    Array Nat →
    Array Nat
  | [], .nil, acc =>
      acc
  | _ :: restTypes, .cons x rest, acc =>
      DataTuple.appendWireIds rest (acc.push x.toWireId)

/-- Builder used during compilation. -/
structure FlatBuild
    (Atom : Type u)
    (T : Theory Atom)
    (E : EffectSignature Atom) where

  wireTypes : Array (VarTy Atom)
  nodes : Array (Node T E)
  edges : Array Nat

/-- Compile a program into its graph nodes, edges, and wire types. -/
def DFG.flattenAux
    {Atom : Type u}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E) :
    FlatBuild Atom T E :=
  match g with
  /- Terminal instruction. -/
  | .done _ =>
      s
  /- Operation:

       y₁, ..., yₖ := if c then Op(x₁, ..., xₙ)

     The edge order is:
       x₁, ..., xₙ, c

     The output wires are appended in codomain order.
  -/
  | .operation op guard arguments _i _guardIsRowTag rest =>
      let edgeStart := s.edges.size
      let edges :=
        arguments.appendWireIds
          (s.edges.push guard.toWireId)
      let s := {
        s with
        edges := edges
        nodes := s.nodes.push (.operation op edgeStart)
        wireTypes :=
          s.wireTypes ++
            (atomizeMono (OpRef.codomain op)).toArray
      }
      DFG.flattenAux rest s
  | .forward guard source _i _guardIsRowTag rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          (s.edges.push source.toWireId).push guard.toWireId
        nodes :=
          s.nodes.push (.forward edgeStart)
        wireTypes :=
          s.wireTypes.push source.varType
      }

      DFG.flattenAux rest s
  /- Branch:

       c₁, c₂ := if c then branch(b)

     The edge order is:
       b, c

     The branch outputs are two control wires:
       c₁, c₂

     The first output is introduced before the second.
  -/
  | .branch guard condition _i _guardIsRowTag rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          (s.edges.push condition.toWireId).push guard.toWireId
        nodes :=
          s.nodes.push (.branch edgeStart)
        wireTypes :=
          (s.wireTypes.push VarTy.ctrl).push VarTy.ctrl
      }
      DFG.flattenAux rest s
  /- Data merge:

       y := mergeData(y₁, y₂)

     Both source variables are consumed and one new data
     variable of the same type is introduced.
  -/
  | .mergeData a b _distinct rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          (s.edges.push a.toWireId).push b.toWireId
        nodes :=
          s.nodes.push (.merge edgeStart)
        wireTypes :=
          s.wireTypes.push a.varType
      }
      DFG.flattenAux rest s
  /- Control merge:

       c := mergeControl(c₁, c₂)

     Its graph representation is also a merge node.
     The output type is control.
  -/
  | .mergeControl a b _distinct _i _j
      _rowsDistinct _tagLeft _tagRight _samePayload rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          (s.edges.push a.toWireId).push b.toWireId
        nodes :=
          s.nodes.push (.merge edgeStart)
        wireTypes :=
          s.wireTypes.push VarTy.ctrl
      }
      DFG.flattenAux rest s
  /- Data discard:

       discard(x)

     Discard introduces no new wire.
  -/
  | .discard source rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges := s.edges.push source.toWireId
        nodes := s.nodes.push (.discard edgeStart)
      }
      DFG.flattenAux rest s
termination_by sizeOf g


/-- Initialize the wire types from the input context and
    compile the program. -/
def DFG.flatten
    {Atom : Type u}
    [BoolSignature Atom]
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit) :
    FlatDFG T E :=
  let initial : FlatBuild Atom T E := {
    wireTypes :=
      (Array.ofFn
        (fun i : Fin n => (Γ i).wireType)).reverse
    nodes := #[]
    edges := #[]
  }
  let result := DFG.flattenAux g initial
  {
    inputCount := n

    wireTypes := result.wireTypes
    nodes := result.nodes
    edges := result.edges

    domain := entry.shape
    domainRows := entry.toWireIds
    domainControls := entry.controlWireIds

    codomain := exit.shape
    codomainRows := exit.toWireIds
    codomainControls := exit.controlWireIds
  }

end DFG
