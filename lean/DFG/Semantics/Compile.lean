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

/-- Mapping from a context index to a wire ID. -/
def VarRef.toWireId
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ) : Nat :=
  n - 1 - x.index.val

/-- We need the type carried by ref. -/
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

/-- Convert polynomial tags into lists of wire IDs. -/
def VarPoly.toWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    (shape : Poly (VarTy Atom)) →
    VarPoly Γ shape →
    Array (Array Nat)
  | [], .nil =>
      #[]
  | row :: restShape, .cons rowRefs restRows =>
      #[VarTuple.toWireIds row rowRefs] ++
        VarPoly.toWireIds restShape restRows

/-- Convert the rows of an interface into wire IDs. -/
def Interface.toWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    (interface : Interface Γ) :
    Array (Array Nat) :=
  VarPoly.toWireIds interface.shape interface.rows

/-- Helper to append an operation's argument references to
the edge array. -/
def DataTuple.appendWireIds
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom} :
    {xs : Mono Atom} →
    DataTuple Γ xs →
    Array Nat →
    Array Nat

  | [], VarTuple.nil, acc =>
      acc

  | _::_, VarTuple.cons x rest, acc =>
      DataTuple.appendWireIds rest (acc.push x.toWireId)


/-- Builder used during compilation. -/
structure FlatBuild
    (Atom : Type u)
    (T : Theory Atom)
    (E : EffectSignature Atom) where

  wireTypes : Array (VarTy Atom)
  nodes : Array (Node T E)
  edges : Array Nat


/-- Main compiler function: walks the recursive DFG
and appends its instructions and edges to the arrays. -/
def DFG.flattenAux
    {Atom : Type u}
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
  | .done =>
      s
  | .operation op guard arguments _nextRows rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          arguments.appendWireIds
            (s.edges.push guard.toWireId)
      }
      let s := {
        s with
        nodes :=
          s.nodes.push (.operation op edgeStart)
        wireTypes :=
          s.wireTypes ++ (OpRef.outputTypes op).toArray
      }
      DFG.flattenAux rest s
  | .branch condition rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          s.edges.push condition.toWireId
        nodes :=
          s.nodes.push (.branch edgeStart)
        wireTypes :=
          (s.wireTypes.push VarTy.ctrl).push VarTy.ctrl
      }
      DFG.flattenAux rest s
  | .merge left right _ _nextRows rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          (s.edges.push left.toWireId).push right.toWireId
        nodes :=
          s.nodes.push (.merge edgeStart)
        wireTypes :=
          s.wireTypes.push left.varType
      }
      DFG.flattenAux rest s
  | .discard source _nextRows rest =>
      let edgeStart := s.edges.size
      let s := {
        s with
        edges :=
          s.edges.push source.toWireId
        nodes :=
          s.nodes.push (.discard edgeStart)
      }
      DFG.flattenAux rest s

termination_by sizeOf g


/-- Initialize the wire-type array from the input context
and run the compiler-/
def DFG.flatten
    {Atom : Type u}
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
      (Array.ofFn (fun i : Fin n => (Γ i).wireType)).reverse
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
    codomain := exit.shape
    codomainRows := exit.toWireIds
  }

end DFG
