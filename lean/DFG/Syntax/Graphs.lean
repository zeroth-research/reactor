import DFG.Core.Theory

/-!

  # DFGs as graphs

  As flat as possible in memory, topologically ordered graph
  given by three arrays:

    - `wireTypes`: the type of every wire, indexed by an
      integer wire ID;

    - `nodes`: one entry per operation, branch, or merge;

    - `edges`: a flat array of source wire IDs;
      each node stores an offset into this array.

  A DFG also carries its boundary (domain and codomain given as
  polynomial types) and the two corresponding interfaces, given as
  arrays of arrays of edges, which tag each of the boundary components
  (see comments in DFG.Syntax.Programs for further explanation).
-/

namespace DFG

/-- Node types for the four instruction types. -/
inductive Node
    {Atom : Type u}
    (T : Theory Atom)
    (E : EffectSignature Atom) : Type u where
  | operation
      (op : OpRef T E)
      (edgeStart : Nat)
  | forward
      (edgeStart : Nat)
  | branch
      (edgeStart : Nat)
  | merge
      (edgeStart : Nat)
  | discard
      (edgeStart : Nat)


/-- The complete flattened representation of a DFG. -/
structure FlatDFG
    {Atom : Type u}
    (T : Theory Atom)
    (E : EffectSignature Atom) where

  inputCount : Nat

  -- Domain and corresponding interface
  domain : Poly Atom
  domainRows : Array (Array Nat)
  domainControls : Array Nat

  -- Codomain and corresponding interface
  codomain : Poly Atom
  codomainRows : Array (Array Nat)
  codomainControls : Array Nat

  -- Internal graph
  wireTypes : Array (VarTy Atom)
  nodes : Array (Node T E)
  edges : Array Nat

end DFG
