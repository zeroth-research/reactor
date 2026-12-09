import DFG.Syntax.Programs
import DFG.Syntax.Graphs
import DFG.Semantics.Compile
import DFG.Semantics.GraphExecution
import DFG.Semantics.ProgramExecution


/-!
  # Compiler correctness: program vs graph runtimes

  This module proves that compiling an intrinsically typed program to a
  graph preserves execution.  Its central result is
  `Program.exec_flatten_correct` at the end of the file.

  It was produced with heavy AI assistance and is only here to provide
  peace of mind regarding the execution of DFGs as graphs, since they
  are not intrinsically typed nor easy to interpret as sequences of
  instructions, unlike the program representation, which is much more
  transparent and we regard as the correct specification.

  ## The two runtime representations

  Program execution uses `RuntimeEnv Γ`: an environment indexed by the
  de Bruijn context `Γ`.  A context is indexed with its newest slot at index
  zero.  A flat graph uses `GraphRuntime`: an array indexed by wire ID, where
  IDs are allocated monotonically.  `VarRef.toWireId` reverses the de Bruijn
  index (`n - 1 - index`), so the newest program variable is the next wire at
  the end of the graph array.  `RuntimeEnv.toGraphRuntime` performs the same
  reversal when it converts an environment.

  This file establishes the facts needed to show those representations
  correspond: reads agree, extensions append matching graph values, and a
  discard clears the corresponding graph slot.

  ## Reading guide

  1. **Wire IDs and runtime representation** (`VarRef.toWireId_*`,
     `RuntimeEnv.toGraphRuntime_*`, and the output-packing lemmas) explain how
     typed program values are represented in graph arrays.
  2. **Wire-type layout** (`wireTypes_*` and `flattenAux_wireTypes`) proves
     that the compiler emits the declared types in precisely the same order
     as the context's wire IDs.
  3. **Array and edge layout** (`flattenAux_preservesWireTypes`,
     `flattenAux_preservesEdges`, `flattenAux_nodes_append`, and
     `nodeSuffix_of_flattenAux`) proves that adding later instructions does
     not change an earlier prefix and identifies the next emitted node.
  4. **Validation and typed reads** proves that a program environment passes
     graph input validation and that a `VarRef` reads the same value through
     the graph interpreter.
  5. **Transition simulation** (`Program.simulate_flattenAux`) proves one
     program constructor at a time.  Each case establishes the matching
     graph-node step, then applies the induction hypothesis to the rest of
     the program.
  6. **Whole-program result** (`Program.exec_flatten_correct`) starts from
     the compiler's empty build state, invokes that simulation, and accounts
     for the graph's initial and final validation.

  ## Important interpretation details

  * A graph runtime stores an existentially packaged `GraphValue`; reads
    recover a value only after checking its declared `VarTy`.
  * An undefined program value is represented by `none`.  It is distinct
    from a defined value that happens to denote unit.
  * A branch appends the then-control first and the else-control second.
    Since the newest variable has de Bruijn index zero, the else-control is
    at index zero and the then-control at index one; wire IDs still append
    in then/else order.
  * A merge propagates the sole defined input, produces undefined when both
    inputs are undefined, and reports `mergeConflict` when both are defined.
  * Discard does not remove a wire from the graph array.  It changes the
    program slot to a dead/unit slot and clears the corresponding graph slot.

  The final theorem equates the `Except` results, after mapping a successful
  program environment into graph-runtime form.  Thus the equality includes
  runtime errors as well as successful results.  The theorem concerns graphs
  produced by `DFG.flatten`; it does not assert that every arbitrary
  `FlatDFG` is well formed or that flattening is injective.
-/

namespace DFG

/--
  Weakening adds a newer context slot but does not change the identity of an older
  variable. Because its de Bruijn index and the context size both increase by one, its
  computed wire ID is unchanged.
-/
@[simp]
theorem VarRef.toWireId_weaken
    {n : Nat}
    {Atom : Type u}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ)
    (newType : VarTy Atom) :
    (x.weaken newType).toWireId = x.toWireId := by
  simp [VarRef.toWireId, VarRef.weaken]
  omega

/--
  The newest variable in a context of size `n` receives wire ID `n`. This is the key
  fact that makes graph wire IDs append-only when the program context is extended.
-/
@[simp]
theorem newestVarRef_toWireId
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom)
    (τ : VarTy Atom) :
    (newestVarRef Γ τ).toWireId = n := by
  simp [VarRef.toWireId, newestVarRef]


/--
  The then-control introduced by a branch receives the first newly allocated wire ID,
  namely the old context size `n`.
-/
@[simp]
theorem branchThenRef_toWireId
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    (branchThenRef Γ).toWireId = n := by
  simp [branchThenRef, VarRef.toWireId,
    VarRef.weaken, newestVarRef]


/--
  The else-control is the second newly allocated wire and therefore receives ID `n +
  1`. This is consistent with the context convention: else is newest (de Bruijn index
  zero), although the graph array appends then before else.
-/
@[simp]
theorem branchElseRef_toWireId
    {n : Nat}
    {Atom : Type u}
    (Γ : Fin n → SlotTy Atom) :
    (branchElseRef Γ).toWireId = n + 1 := by
  simp [branchElseRef, VarRef.toWireId, newestVarRef]


/--
  Convert a typed list of optional operation results into the flat graph
  representation. The recursion preserves signature order: the first program output
  becomes the first appended graph value.
-/
def RuntimeValues.toGraphValues
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v} :
    {types : List (VarTy Atom)} →
    RuntimeValues I types →
    Array (GraphValue Atom I)
  | [], .nil =>
      #[]
  | τ :: _rest, .cons value values =>
      #[GraphValue.pack τ value] ++
        RuntimeValues.toGraphValues values

/--
  Show that extending a program context by one live value corresponds to appending its
  packed value to the graph runtime. This is the representation bridge used after
  merge and branch transitions.
-/
theorem RuntimeEnv.toGraphRuntime_extendEnv
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (ρ : RuntimeEnv (I := I) Γ)
    (τ : VarTy Atom)
    (value : WireValue I (.live τ)) :
    (extendEnv ρ value).toGraphRuntime =
      ρ.toGraphRuntime.push (GraphValue.pack τ value) := by
  -- Expand both sides into arrays indexed by the context.  `extendCtx`
  -- puts the new variable at index zero, while `toGraphRuntime` reverses
  -- the array, so that new value becomes a push at the end.
  change
    (Array.ofFn
      (fun i : Fin (n + 1) =>
        packSlotValue ((extendEnv ρ value) i))).reverse =
    (Array.ofFn
      (fun i : Fin n => packSlotValue (ρ i))).reverse.push
        (GraphValue.pack τ value)
  -- Split the `Fin (n + 1)` array into its new head and the old context.
  have h :
      Array.ofFn
        (fun i : Fin (n + 1) =>
          packSlotValue ((extendEnv ρ value) i)) =
      #[GraphValue.pack τ value] ++
        Array.ofFn (fun i : Fin n => packSlotValue (ρ i)) := by
    rw [Array.ofFn_succ']
    simp [extendCtx, extendEnv, packSlotValue, GraphValue.pack]
    rfl
  rw [h]
  rw [Array.reverse_eq_push_iff]
  simp


/--
  Generalise the one-slot correspondence to a list of outputs. The graph runtime is
  extended by the packed values in exactly the order of the output signature.
-/
theorem RuntimeEnv.toGraphRuntime_extendEnvMany
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (ρ : RuntimeEnv (I := I) Γ)
    (types : List (VarTy Atom))
    (values : RuntimeValues I types) :
    (extendEnvMany ρ types values).toGraphRuntime =
      ρ.toGraphRuntime ++ RuntimeValues.toGraphValues values := by
  -- Peel off one output at a time.  The induction hypothesis handles the
  -- remaining output list in the context that already contains this output.
  induction types generalizing n Γ ρ with
  | nil =>
      cases values
      rfl
  | cons τ rest ih =>
      cases values with
      | cons value values =>
          simp only [extendEnvMany, RuntimeValues.toGraphValues]
          have hIH :
              (extendEnvMany (extendEnv ρ value) rest values).toGraphRuntime =
                (extendEnv ρ value).toGraphRuntime ++
                  RuntimeValues.toGraphValues values := by
            simpa only [extendCtx, extendCtxByMono] using
              (ih (n := n + 1) (Γ := extendCtx Γ τ)
                (ρ := extendEnv ρ value) (values := values))
          calc
            (extendEnvMany (extendEnv ρ value) rest values).toGraphRuntime
                = (extendEnv ρ value).toGraphRuntime ++
                    RuntimeValues.toGraphValues values := hIH
            -- Convert the first extension into one array push, then reassociate
            -- that push as the head of the output array.
            _ = ρ.toGraphRuntime.push (GraphValue.pack τ value) ++
                  RuntimeValues.toGraphValues values := by
              rw [RuntimeEnv.toGraphRuntime_extendEnv]
            _ = ρ.toGraphRuntime ++
                  (#[GraphValue.pack τ value] ++
                    RuntimeValues.toGraphValues values) := by
              rw [Array.push_eq_append]
              exact Array.append_assoc

/--
  Relate the program semantics’ typed tuple of defined operation outputs to the graph
  interpreter’s array of packed outputs.
-/
theorem DFGSemantics.definedOutputs_toGraphValues
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I)
    (outputs : Mono Atom)
    (value : I [dataMono outputs]) :
    (S.definedOutputs outputs value).toGraphValues =
      FlatDFG.packDefinedOutputs S outputs value := by
  induction outputs with
  | nil =>
      rfl
  | cons a rest ih =>
      simp only [
        DFGSemantics.definedOutputs,
        RuntimeValues.toGraphValues,
        FlatDFG.packDefinedOutputs
      ]
      rw [ih]
      rfl

/--
  Relate an all-undefined output tuple to the graph representation. Each declared
  output contributes one `none` entry, preserving output arity.
-/
theorem DFGSemantics.undefinedOutputs_toGraphValues
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    (S : DFGSemantics T E I)
    (outputs : Mono Atom) :
    (S.undefinedOutputs outputs).toGraphValues =
      FlatDFG.packUndefinedOutputs outputs := by
  induction outputs with
  | nil =>
      rfl
  | cons a rest ih =>
      change
        #[none] ++ (S.undefinedOutputs rest).toGraphValues =
          #[none] ++ FlatDFG.packUndefinedOutputs rest
      exact congrArg
        (fun xs : Array (GraphValue Atom I) => #[none] ++ xs)
        ih


/--
  Show that extending a context by one variable appends its `VarTy` to the reversed
  wire-type array. The reversal is essential: context index zero is newest, but its
  wire ID is at the end.
-/
theorem wireTypes_extendCtx
    {Atom : Type u}
    {n : Nat}
    (Γ : Fin n → SlotTy Atom)
    (τ : VarTy Atom) :
    (Array.ofFn
      (fun i : Fin (n + 1) =>
        (extendCtx Γ τ i).wireType)).reverse =
    (Array.ofFn
      (fun i : Fin n => (Γ i).wireType)).reverse.push τ := by
  -- Before reversing, the new context slot is the head of `Array.ofFn`.
  -- Reversing turns that head into the final element, hence `push τ`.
  have h :
      Array.ofFn
        (fun i : Fin (n + 1) =>
          (extendCtx Γ τ i).wireType) =
      #[τ] ++ Array.ofFn
        (fun i : Fin n => (Γ i).wireType) := by
    rw [Array.ofFn_succ']
    rfl
  rw [h]
  rw [Array.reverse_eq_push_iff]
  simp

/--
  The multi-variable form of `wireTypes_extendCtx`: extending by a list of types
  appends that list, in its original order, to the graph wire-type array.
-/
theorem wireTypes_extendCtxByMono
    {Atom : Type u}
    {n : Nat}
    (Γ : Fin n → SlotTy Atom)
    (types : Mono (VarTy Atom)) :
    (Array.ofFn
      (fun i : Fin (addToContextOfSize n types) =>
        (extendCtxByMono Γ types i).wireType)).reverse =
    (Array.ofFn
      (fun i : Fin n => (Γ i).wireType)).reverse ++
      types.toArray := by
  -- Induct on the list of new types.  At each step, extend by one slot,
  -- apply the one-slot result, and append the rest of the type list.
  induction types generalizing n Γ with
  | nil =>
      simp [extendCtxByMono, addToContextOfSize]
  | cons τ rest ih =>
      change
        (Array.ofFn
          (fun i : Fin (addToContextOfSize (n + 1) rest) =>
            (extendCtxByMono (extendCtx Γ τ) rest i).wireType)).reverse =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse ++
          (τ :: rest).toArray
      calc
        _ =
            (Array.ofFn
              (fun i : Fin (n + 1) =>
                (extendCtx Γ τ i).wireType)).reverse ++
              rest.toArray := by
          exact ih (n := n + 1) (Γ := extendCtx Γ τ)
        _ =
            (Array.ofFn
              (fun i : Fin n => (Γ i).wireType)).reverse ++
              (τ :: rest).toArray := by
          rw [wireTypes_extendCtx]
          rw [Array.push_eq_append]
          have hToArray :
              (τ :: rest).toArray = #[τ] ++ rest.toArray :=
            List.toArray_cons τ rest
          rw [hToArray]
          exact Array.append_assoc

/--
  Specialise the single-extension result to the two control slots introduced by a
  branch. The resulting graph type array appends two control types.
-/
theorem wireTypes_extendCtx_twice
    {Atom : Type u}
    {n : Nat}
    (Γ : Fin n → SlotTy Atom) :
    (Array.ofFn
      (fun i : Fin ((n + 1) + 1) =>
        (extendCtx (extendCtx Γ .ctrl) .ctrl i).wireType)).reverse =
    ((Array.ofFn
      (fun i : Fin n => (Γ i).wireType)).reverse.push .ctrl).push .ctrl := by
  calc
    _ =
        (Array.ofFn
          (fun i : Fin (n + 1) =>
            (extendCtx Γ .ctrl i).wireType)).reverse.push .ctrl :=
      wireTypes_extendCtx (extendCtx Γ .ctrl) .ctrl
    _ =
        ((Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse.push .ctrl).push .ctrl := by
      rw [wireTypes_extendCtx]


/--
  Discard changes a slot from live to dead but does not change its underlying wire
  type. Consequently, it does not change the graph’s declared wire-type array.
-/
theorem wireTypes_discardCtx
    {Atom : Type u}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {τ : VarTy Atom}
    (x : VarRef Γ τ) :
    (Array.ofFn
      (fun i : Fin n => (discardCtx x i).wireType)).reverse =
    (Array.ofFn
      (fun i : Fin n => (Γ i).wireType)).reverse := by
  have h :
      (fun i : Fin n => (discardCtx x i).wireType) =
      (fun i : Fin n => (Γ i).wireType) := by
    funext i
    by_cases hi : i = x.index
    · rw [hi]
      simp [discardCtx, x.type_eq, SlotTy.wireType]
    · simp [discardCtx, hi, SlotTy.wireType]
  rw [h]

/--
  Prove by induction over the program that `flattenAux` ends with exactly the reversed
  wire types of its output context. Each constructor is matched with the corresponding
  context-extension or discard lemma.
-/
theorem flattenAux_wireTypes
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (hΓ :
      s.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse) :
    (DFG.flattenAux g s).wireTypes =
      (Array.ofFn
        (fun i : Fin m => (Δ i).wireType)).reverse := by
  -- The induction follows the syntax of the program.  The invariant says
  -- that the build state's wire-type array already represents the current
  -- context; each constructor must update it to represent its continuation.
  induction g generalizing s with
  | done =>
      -- `done` adds no variables, so the incoming invariant is the result.
      simpa [DFG.flattenAux] using hΓ
  | operation op guard arguments nextRows rest ih =>
      -- Operation outputs extend the context by the operation codomain.
      -- The multi-slot wire-type lemma shows that the same types are appended.
      simp only [DFG.flattenAux]
      apply ih
      simpa only [hΓ] using
        (wireTypes_extendCtxByMono _ _).symm
  | branch condition rest ih =>
      -- A branch contributes two control wires: then first, else second.
      simp only [DFG.flattenAux]
      apply ih
      simpa only [hΓ] using
        (wireTypes_extendCtx_twice _).symm
  | merge left right sourcesDistinct nextRows rest ih =>
      -- A merge contributes one output wire of the common source type.
      simp only [DFG.flattenAux]
      apply ih
      simpa [VarRef.varType, hΓ] using
        (wireTypes_extendCtx _ left.varType).symm
  | discard source nextRows rest ih =>
      -- Discard changes liveness, not the underlying wire type or its ID.
      simp only [DFG.flattenAux]
      apply ih
      simpa only [hΓ] using
        (wireTypes_discardCtx source).symm

/--
  Specialise `flattenAux_wireTypes` to the public compiler, showing that the graph
  emitted by `DFG.flatten` declares exactly the output-context wire types.
-/
theorem flatten_wireTypes
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit) :
    (DFG.flatten g).wireTypes =
      (Array.ofFn
        (fun i : Fin m => (Δ i).wireType)).reverse := by
  simp [DFG.flatten, flattenAux_wireTypes]

/--
  Establish that executing a concatenation of node lists is equivalent to executing
  the first list and then, if it succeeds, executing the second. This is the
  compositional law used to isolate the next compiled node from the remaining suffix.
-/
theorem FlatDFG.execNodes_append
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (G : FlatDFG T E)
    (xs ys : List (Node T E))
    (values : GraphRuntime Atom I) :
    G.execNodes S (xs ++ ys) values =
      (G.execNodes S xs values).bind
        (fun values' => G.execNodes S ys values') := by
  -- Induct on the first list.  A node error short-circuits both executions;
  -- a successful node gives the state from which to run the remaining lists.
  induction xs generalizing values with
  | nil =>
      simp [FlatDFG.execNodes]
      rfl
  | cons node xs ih =>
      simp only [List.cons_append, FlatDFG.execNodes]
      cases h : G.execNode S values node with
      | error e => rfl
      | ok nextValues => exact ih nextValues



/--
  A recursive predicate saying that the graph edge array, starting at a given offset,
  contains exactly the wire IDs named by a typed argument tuple. It connects typed
  program arguments with the flat edge layout.
-/
def DataTuple.edgesMatch
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (G : FlatDFG T E) :
    (edgeStart : Nat) →
    {inputs : Mono Atom} →
    DataTuple Γ inputs →
    Prop
  | _, [], .nil =>
      True
  | edgeStart, _ :: _, .cons x xs =>
      G.readEdge edgeStart = .ok x.toWireId ∧
      DataTuple.edgesMatch G (edgeStart + 1) xs

/--
  Show that a value packed with a particular `VarTy` can immediately be read back at
  that same type. The proof handles both undefined and defined values.
-/
theorem GraphValue.readAs_pack
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (τ : VarTy Atom)
    (value : Option (I (VarTy.denote τ))) :
    GraphValue.readAs τ (GraphValue.pack τ value) = .ok value := by
  cases value with
  | none =>
      rfl
  | some x =>
      simp [GraphValue.readAs, GraphValue.pack]
      rfl

/--
Establish that if the declared graph type and stored graph
value are correct, readWire returns the corresponding typed
value.
-/
theorem FlatDFG.readWire_of_type_and_value
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (G : FlatDFG T E)
    (values : GraphRuntime Atom I)
    (wireId : Nat)
    (τ : VarTy Atom)
    (value : WireValue I (.live τ))
    (hType :
      G.getWireType wireId = .ok τ)
    (hValue :
      values[wireId]? =
        some (GraphValue.pack τ value)) :
    G.readWire values wireId τ = .ok value := by
  change Option (I (VarTy.denote τ)) at value
  unfold FlatDFG.readWire
  rw [hType]
  simp only [hValue]
  exact GraphValue.readAs_pack τ value


/--
  Show that graph-side argument collection agrees with program-side `collectArgs`,
  provided each typed argument wire reads correctly and the edge segment matches the
  argument tuple.
-/
theorem FlatDFG.collectArgsAt_eq_collectArgs
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (S : DFGSemantics T E I)
    (G : FlatDFG T E)
    (ρ : RuntimeEnv (I := I) Γ)
    (values : GraphRuntime Atom I)
    (hRead :
      ∀ {a : Atom} (x : VarRef Γ (.atomic a)),
        G.readWire values x.toWireId (.atomic a) =
          .ok (VarRef.read I x ρ))
    (inputs : Mono Atom)
    (arguments : DataTuple Γ inputs)
    (edgeStart : Nat)
    (hEdges :
      DataTuple.edgesMatch G edgeStart arguments) :
    G.collectArgsAt S values inputs edgeStart =
      .ok (collectArgs S ρ inputs arguments) := by
  -- Work recursively over the operation's input signature.  For each
  -- argument, the edge-match hypothesis identifies the next edge ID and
  -- `hRead` identifies the value read at that ID.  The nil case agrees because
  -- both collectors return the empty-argument unit value.
  have aux :
      ∀ (inputs : Mono Atom)
        (arguments : DataTuple Γ inputs)
        (edgeStart : Nat),
        DataTuple.edgesMatch G edgeStart arguments →
        G.collectArgsAt S values inputs edgeStart =
          .ok (collectArgs S ρ inputs arguments) := by
    intro inputs
    induction inputs with
    | nil =>
        intro arguments edgeStart hEdges
        cases arguments
        rfl
    | cons a rest ih =>
        intro arguments edgeStart hEdges
        cases arguments with
        | cons x xs =>
            rcases hEdges with ⟨hHead, hTail⟩
            simp only [FlatDFG.collectArgsAt, hHead]
            simp only [hRead x]
            simp only [ih xs (edgeStart + 1) hTail]
            cases hX : VarRef.read I x ρ <;>
              cases hRest : collectArgs S ρ rest xs <;>
              simp only [collectArgs, hX, hRest]
  exact aux inputs arguments edgeStart hEdges

/--
  Unwrap a proof that a context slot is live at type `τ` and show that packing its
  runtime value is the same as packing it as a graph value of type `τ`.
-/
theorem packSlotValue_eq_pack_of_eq
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    (σ : SlotTy Atom)
    (τ : VarTy Atom)
    (h : σ = .live τ)
    (value : WireValue I σ) :
    packSlotValue value =
      GraphValue.pack τ
        (Eq.mp
          (congrArg
            (fun s : SlotTy Atom => WireValue I s) h)
          value) := by
  cases h
  rfl

/--
  A dead context slot has no live graph value. This lemma makes explicit that its
  graph-runtime representation is `none`.
-/
theorem packSlotValue_eq_none_of_eq
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {σ : SlotTy Atom}
    (τ : VarTy Atom)
    (h : σ = .dead τ)
    (value : WireValue I σ) :
    packSlotValue value = none := by
  cases h
  rfl


/--
  Show that every in-range slot of a program environment passes the graph
  interpreter’s stored-wire check when the graph wire types are the reversed context
  wire types. Live slots are checked by unpacking their value; dead slots are
  correctly represented by `none`.
-/
theorem FlatDFG.checkStoredWire_toGraphRuntime
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n : Nat}
    (G : FlatDFG T E)
    (Γ : Fin n → SlotTy Atom)
    (ρ : RuntimeEnv (I := I) Γ)
    (hTypes :
      G.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse)
    (wireId : Nat)
    (hWire : wireId < n) :
    G.checkStoredWire ρ.toGraphRuntime wireId = .ok () := by
  -- Convert the graph wire ID back to the corresponding de Bruijn index.
  -- This is the inverse of `VarRef.toWireId` on an in-range wire.
  let j : Fin n :=
    ⟨n - 1 - wireId, by omega⟩
  -- First prove that the graph declares this wire with the context slot's
  -- underlying type.  The `wireTypes` array is stored in reverse context order.
  have hType :
      G.getWireType wireId = .ok (Γ j).wireType := by
    unfold FlatDFG.getWireType
    rw [hTypes]
    have hIndex :
        wireId < (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).size := by
      simpa using hWire
    rw [Array.getElem?_reverse hIndex]
    have hj : n - 1 - wireId < n := by omega
    simp [Array.size_ofFn, j, hj]
  -- The runtime array uses that same reverse indexing, so the same `j`
  -- identifies the value stored at this wire ID.
  have hValue :
      ρ.toGraphRuntime[wireId]? =
        some (packSlotValue (ρ j)) := by
    change
      ((Array.ofFn
        (fun i : Fin n => packSlotValue (ρ i))).reverse)[wireId]? =
        some (packSlotValue (ρ j))
    have hIndex :
        wireId < (Array.ofFn
          (fun i : Fin n => packSlotValue (ρ i))).size := by
      simpa using hWire
    rw [Array.getElem?_reverse hIndex]
    have hj : n - 1 - wireId < n := by omega
    simp [Array.size_ofFn, j, hj]
  -- A live slot stores a typed graph value.  A dead slot stores `none`,
  -- while retaining its underlying wire type for type checking.
  cases hslot : Γ j with
  | live τ =>
      have hPack :
          packSlotValue (ρ j) =
            GraphValue.pack τ
              (Eq.mp
                (congrArg
                  (fun s : SlotTy Atom => WireValue I s)
                  hslot)
                (ρ j)) :=
        packSlotValue_eq_pack_of_eq
          (Γ j) τ hslot (ρ j)
      rw [hPack] at hValue
      simp [FlatDFG.checkStoredWire, hType, hValue,
        hslot, SlotTy.wireType, GraphValue.readAs_pack]
  | dead τ =>
      have hPack :
          packSlotValue (ρ j) = none :=
        packSlotValue_eq_none_of_eq τ hslot (ρ j)
      rw [hPack] at hValue
      have hWireType : (Γ j).wireType = τ := by
        rw [hslot]
        rfl
      have hType' : G.getWireType wireId = .ok τ := by
        rw [hWireType] at hType
        exact hType
      unfold FlatDFG.checkStoredWire
      rw [hType']
      rw [hValue]
      rfl


/--
  Lift the single-wire validation result to any prefix of the context’s wires. The
  induction validates wires from ID zero up to `count - 1`.
-/
theorem FlatDFG.validatePrefix_toGraphRuntime
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n : Nat}
    (G : FlatDFG T E)
    (Γ : Fin n → SlotTy Atom)
    (ρ : RuntimeEnv (I := I) Γ)
    (hTypes :
      G.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse)
    (count : Nat)
    (hCount : count ≤ n) :
    G.validatePrefix ρ.toGraphRuntime count = .ok () := by
  -- Validate a prefix by induction on its length.  The successor case
  -- validates the next wire and then invokes the induction hypothesis.
  induction count with
  | zero =>
      rfl
  | succ k ih =>
      have hk : k < n := by omega
      simp only [FlatDFG.validatePrefix]
      rw [G.checkStoredWire_toGraphRuntime Γ ρ hTypes k hk]
      exact ih (by omega)

/--
  Show that a graph runtime obtained from a program environment passes final
  validation when the graph’s wire-type array is exactly the reversed output context.
-/
theorem FlatDFG.validateFinal_toGraphRuntime
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n : Nat}
    (G : FlatDFG T E)
    (Γ : Fin n → SlotTy Atom)
    (ρ : RuntimeEnv (I := I) Γ)
    (hTypes :
      G.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse) :
    G.validateFinal ρ.toGraphRuntime = .ok () := by
  have hSize :
      ρ.toGraphRuntime.size = G.wireTypes.size := by
    simp [RuntimeEnv.toGraphRuntime, hTypes]
  have hWireSize :
      G.wireTypes.size = n := by
    simp [hTypes]
  simpa [FlatDFG.validateFinal, hSize, hWireSize] using
    G.validatePrefix_toGraphRuntime
      Γ ρ hTypes n (by omega)

/--
  Array-indexing helper: pushing one element leaves every previously in-range index
  unchanged. It is used repeatedly to show compiler appends preserve old prefixes.
-/
private theorem array_getElem?_push_preserve
    {α : Type u}
    (xs : Array α)
    (x : α)
    (i : Nat)
    (hi : i < xs.size) :
    (xs.push x)[i]? = xs[i]? := by
  rw [Array.getElem?_push]
  simp [Nat.ne_of_lt hi]

/--
  Prove that compilation never changes an already-existing wire type at an in-range
  index. New operation, branch, or merge outputs are appended; discard appends no
  type.
-/
theorem flattenAux_preservesWireTypes
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (i : Nat)
    (hi : i < s.wireTypes.size) :
    (DFG.flattenAux g s).wireTypes[i]? =
      s.wireTypes[i]? := by
  -- The compiler only appends wire types.  Induction over the program
  -- reduces preservation to the elementary fact that array push/append
  -- leaves every earlier index untouched.
  -- Edges have the same append-only property as wire types.  For each
  -- constructor, first prove the old index remains in range after the append,
  -- then use the array-prefix lemmas to identify its value.
  induction g generalizing s i with
  | done =>
      simp [DFG.flattenAux]
  | operation op guard arguments nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          arguments.appendWireIds
            (s.edges.push guard.toWireId)
        nodes :=
          s.nodes.push (.operation op s.edges.size)
        wireTypes :=
          s.wireTypes ++ (OpRef.outputTypes op).toArray
      }
      change
        (DFG.flattenAux rest s').wireTypes[i]? =
          s.wireTypes[i]?
      have hi' : i < s'.wireTypes.size := by
        dsimp [s']
        simp only [Array.size_append]
        omega
      calc
        (DFG.flattenAux rest s').wireTypes[i]? =
            s'.wireTypes[i]? :=
          ih s' i hi'
        _ = s.wireTypes[i]? := by
          dsimp [s']
          exact Array.getElem?_append_left hi
  | branch condition rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          s.edges.push condition.toWireId
        nodes :=
          s.nodes.push (.branch s.edges.size)
        wireTypes :=
          (s.wireTypes.push .ctrl).push .ctrl
      }
      change
        (DFG.flattenAux rest s').wireTypes[i]? =
          s.wireTypes[i]?
      have hi' : i < s'.wireTypes.size := by
        dsimp [s']
        simp only [Array.size_push]
        omega
      have hi₁ :
          i < (s.wireTypes.push VarTy.ctrl).size := by
        simp only [Array.size_push]
        omega
      calc
        (DFG.flattenAux rest s').wireTypes[i]? =
            s'.wireTypes[i]? :=
          ih s' i hi'
        _ = s.wireTypes[i]? := by
          dsimp [s']
          calc
            ((s.wireTypes.push VarTy.ctrl).push VarTy.ctrl)[i]? =
                (s.wireTypes.push VarTy.ctrl)[i]? :=
              array_getElem?_push_preserve
                (s.wireTypes.push VarTy.ctrl)
                VarTy.ctrl i hi₁
            _ = s.wireTypes[i]? :=
              array_getElem?_push_preserve
                s.wireTypes VarTy.ctrl i hi
  | merge left right sourcesDistinct nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          (s.edges.push left.toWireId).push right.toWireId
        nodes :=
          s.nodes.push (.merge s.edges.size)
        wireTypes :=
          s.wireTypes.push left.varType
      }
      change
        (DFG.flattenAux rest s').wireTypes[i]? =
          s.wireTypes[i]?
      have hi' : i < s'.wireTypes.size := by
        dsimp [s']
        simp only [Array.size_push]
        omega
      calc
        (DFG.flattenAux rest s').wireTypes[i]? =
            s'.wireTypes[i]? :=
          ih s' i hi'
        _ = s.wireTypes[i]? := by
          dsimp [s']
          exact array_getElem?_push_preserve
            s.wireTypes left.varType i hi
  | discard source nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          s.edges.push source.toWireId
        nodes :=
          s.nodes.push (.discard s.edges.size)
      }
      change
        (DFG.flattenAux rest s').wireTypes[i]? =
          s.wireTypes[i]?
      have h := ih s' i hi
      simpa [s'] using h

/--
  Adding a list of context entries never decreases the context size.
-/
theorem addToContextOfSize_ge
    {α : Type u}
    (n : Nat)
    (types : List α) :
    n ≤ addToContextOfSize n types := by
  induction types generalizing n with
  | nil =>
      simp [addToContextOfSize]
  | cons _ rest ih =>
      exact Nat.le_trans
        (Nat.le_succ n)
        (ih (n + 1))

/--
  Every program constructor preserves or increases the number of context slots. In
  particular, discard marks a slot dead instead of physically removing it.
-/
theorem Program.contextSize_le
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit) :
    n ≤ m := by
  induction g with
  | done =>
      omega
  | operation op guard arguments nextRows rest ih =>
      exact Nat.le_trans
        (addToContextOfSize_ge _ (OpRef.outputTypes op))
        ih
  | branch condition rest ih =>
      omega
  | merge left right sourcesDistinct nextRows rest ih =>
      omega
  | discard source nextRows rest ih =>
      exact ih

/--
  The stored-wire check depends on the graph’s declared type only through
  `getWireType`. If two graphs report the same type at this ID, their checks agree.
-/
theorem FlatDFG.checkStoredWire_congr_getWireType
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (G H : FlatDFG T E)
    (values : GraphRuntime Atom I)
    (wireId : Nat)
    (hType :
      G.getWireType wireId = H.getWireType wireId) :
    G.checkStoredWire values wireId =
      H.checkStoredWire values wireId := by
  unfold FlatDFG.checkStoredWire
  rw [hType]

/--
  Prove that the graph produced by flattening accepts the runtime encoding of the
  program’s input environment. The proof combines prefix preservation, input-count
  agreement, and the fact that the program context never shrinks.
-/
theorem Program.flatten_validateInitial
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit)
    (ρ : RuntimeEnv (I := I) Γ) :
    (DFG.flatten g).validateInitial
        (RuntimeEnv.toGraphRuntime ρ) = .ok () := by
  let initial : FlatBuild Atom T E := {
    wireTypes :=
      (Array.ofFn
        (fun i : Fin n => (Γ i).wireType)).reverse
    nodes := #[]
    edges := #[]
  }
  let G : FlatDFG T E := DFG.flatten g
  -- Begin with a build state containing just the input wires and no nodes.
  -- The following facts show that flattening retains this original prefix.
  -- The original input wire-type array.
  -- The original input wire-type array.
  have hInitialTypes :
      initial.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse := by
    rfl
  -- Compilation never changes an existing wire type.
  have hPreserve :
      ∀ (i : Nat), i < n →
        G.wireTypes[i]? = initial.wireTypes[i]? := by
    intro i hi
    change
      (DFG.flattenAux g initial).wireTypes[i]? =
        initial.wireTypes[i]?
    exact flattenAux_preservesWireTypes
      g initial i (by
        simpa [initial] using hi)
  -- Construct a graph containing only the original wire types.
  let G0 : FlatDFG T E :=
    { G with wireTypes := initial.wireTypes }
  have hG0Types :
      G0.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse := by
    rfl
  -- The declared wire types of G and G0 agree on all input wires.
  have hGet :
      ∀ (i : Nat), (hi : i < n) →
        G.getWireType i = G0.getWireType i := by
    intro i hi
    simp only [FlatDFG.getWireType, G0,
      hPreserve i hi]
  -- Hence every original input wire passes validation in G.
  have hCheck :
      ∀ (i : Nat), i < n →
        G.checkStoredWire
          (RuntimeEnv.toGraphRuntime ρ) i = .ok () := by
    intro i hi
    calc
      G.checkStoredWire
          (RuntimeEnv.toGraphRuntime ρ) i =
        G0.checkStoredWire
          (RuntimeEnv.toGraphRuntime ρ) i := by
          exact FlatDFG.checkStoredWire_congr_getWireType
            G G0 (RuntimeEnv.toGraphRuntime ρ) i
            (hGet i hi)
      _ = .ok () :=
        G0.checkStoredWire_toGraphRuntime
          Γ ρ hG0Types i hi
  -- Therefore every prefix of the original input wires validates.
  -- `validateInitial` checks the first `inputCount` wires.  Prove that
  -- entire prefix succeeds, using hCheck for the newly added last wire.
  have hPrefixAux :
      ∀ (k : Nat), k ≤ n →
        G.validatePrefix
          (RuntimeEnv.toGraphRuntime ρ) k = .ok () := by
    intro k
    induction k with
    | zero =>
        intro _
        rfl
    | succ k ih =>
        intro hk
        simp only [FlatDFG.validatePrefix]
        rw [hCheck k (by omega)]
        exact ih (by omega)
  have hPrefix :
      G.validatePrefix
        (RuntimeEnv.toGraphRuntime ρ) n = .ok () :=
    hPrefixAux n (Nat.le_refl n)
  -- The initial runtime contains exactly n wires.
  -- Finally discharge the shape side-conditions in `validateInitial`:
  -- the runtime has `n` entries, the graph advertises `n` inputs, and its
  -- total wire count is at least `n` because program contexts never shrink.
  have hRuntimeSize :
      (RuntimeEnv.toGraphRuntime ρ).size = n := by
    simp [RuntimeEnv.toGraphRuntime]
  -- The graph's input count is exactly n.
  have hInputCount : G.inputCount = n := by
    rfl
  -- The final graph has at least n wires.
  have hFinalTypes :
      G.wireTypes =
        (Array.ofFn
          (fun i : Fin m => (Δ i).wireType)).reverse := by
    simpa [G] using flatten_wireTypes g
  have hFinalSize :
      G.wireTypes.size = m := by
    rw [hFinalTypes]
    simp
  have hGraphSize :
      G.inputCount ≤ G.wireTypes.size := by
    rw [hInputCount, hFinalSize]
    exact Program.contextSize_le g
  have hNoShapeError :
      ¬ G.inputCount > G.wireTypes.size := by
    omega
  change
    G.validateInitial (RuntimeEnv.toGraphRuntime ρ) = .ok ()
  simp [FlatDFG.validateInitial,
    hRuntimeSize,
    hInputCount,
    hPrefix]
  omega

/--
  Show that compiling a program onto an existing build preserves the existing node
  list as a prefix and appends some suffix. The proof follows the program
  constructors, accounting for the one node each nonterminal constructor emits.
-/
theorem flattenAux_nodes_append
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
    ∃ suffix : List (Node T E),
      (DFG.flattenAux g s).nodes.toList =
        s.nodes.toList ++ suffix := by
  -- Each non-`done` constructor pushes exactly one node before compiling
  -- its continuation.  The induction hypothesis supplies the remaining
  -- suffix after that newly pushed node.
  induction g generalizing s with
  | done =>
      refine ⟨[], ?_⟩
      simp [DFG.flattenAux]
  | operation op guard arguments nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          arguments.appendWireIds
            (s.edges.push guard.toWireId)
        nodes :=
          s.nodes.push (.operation op s.edges.size)
        wireTypes :=
          s.wireTypes ++ (OpRef.outputTypes op).toArray
      }
      obtain ⟨suffix, hSuffix⟩ := ih s'
      refine ⟨Node.operation op s.edges.size :: suffix, ?_⟩
      change
        (DFG.flattenAux rest s').nodes.toList =
          s.nodes.toList ++
            (Node.operation op s.edges.size :: suffix)
      rw [hSuffix]
      have hPush :
          s'.nodes.toList =
            s.nodes.toList ++ [Node.operation op s.edges.size] := by
        simp [s']
      rw [hPush]
      calc
        (s.nodes.toList ++ [Node.operation op s.edges.size]) ++ suffix
            = s.nodes.toList ++
                ([Node.operation op s.edges.size] ++ suffix) := by
                  rw [List.append_assoc]
        _ = s.nodes.toList ++
              (Node.operation op s.edges.size :: suffix) := by
                rfl
  | branch condition rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push condition.toWireId
        nodes := s.nodes.push (.branch s.edges.size)
        wireTypes := (s.wireTypes.push .ctrl).push .ctrl
      }
      obtain ⟨suffix, hSuffix⟩ := ih s'
      refine ⟨Node.branch s.edges.size :: suffix, ?_⟩
      change
        (DFG.flattenAux rest s').nodes.toList =
          s.nodes.toList ++ (Node.branch s.edges.size :: suffix)
      rw [hSuffix]
      have hPush :
          s'.nodes.toList =
            s.nodes.toList ++ [Node.branch s.edges.size] := by
        simp [s']
      rw [hPush]
      calc
        (s.nodes.toList ++ [Node.branch s.edges.size]) ++ suffix
            = s.nodes.toList ++
                ([Node.branch s.edges.size] ++ suffix) := by
                  rw [List.append_assoc]
        _ = s.nodes.toList ++
              (Node.branch s.edges.size :: suffix) := by
                rfl
  | merge left right sourcesDistinct nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          (s.edges.push left.toWireId).push right.toWireId
        nodes := s.nodes.push (.merge s.edges.size)
        wireTypes := s.wireTypes.push left.varType
      }
      obtain ⟨suffix, hSuffix⟩ := ih s'
      refine ⟨Node.merge s.edges.size :: suffix, ?_⟩
      change
        (DFG.flattenAux rest s').nodes.toList =
          s.nodes.toList ++ (Node.merge s.edges.size :: suffix)
      rw [hSuffix]
      have hPush :
          s'.nodes.toList =
            s.nodes.toList ++ [Node.merge s.edges.size] := by
        simp [s']
      rw [hPush]
      calc
        (s.nodes.toList ++ [Node.merge s.edges.size]) ++ suffix
            = s.nodes.toList ++
                ([Node.merge s.edges.size] ++ suffix) := by
                  rw [List.append_assoc]
        _ = s.nodes.toList ++
              (Node.merge s.edges.size :: suffix) := by
                rfl
  | discard source nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push source.toWireId
        nodes := s.nodes.push (.discard s.edges.size)
      }
      obtain ⟨suffix, hSuffix⟩ := ih s'
      refine ⟨Node.discard s.edges.size :: suffix, ?_⟩
      change
        (DFG.flattenAux rest s').nodes.toList =
          s.nodes.toList ++ (Node.discard s.edges.size :: suffix)
      rw [hSuffix]
      have hPush :
          s'.nodes.toList =
            s.nodes.toList ++ [Node.discard s.edges.size] := by
        simp [s']
      rw [hPush]
      calc
        (s.nodes.toList ++ [Node.discard s.edges.size]) ++ suffix
            = s.nodes.toList ++
                ([Node.discard s.edges.size] ++ suffix) := by
                  rw [List.append_assoc]
        _ = s.nodes.toList ++
              (Node.discard s.edges.size :: suffix) := by
                rfl

/--
  List helper: dropping exactly the length of a prefix from `prefix ++ suffix` returns
  the suffix.
-/
private theorem list_drop_append_length
    {α : Type u}
    (xs ys : List α) :
    (xs ++ ys).drop xs.length = ys := by
  induction xs with
  | nil =>
      rfl
  | cons a xs ih =>
      simp [ih]


/--
  List helper: after a prefix and one distinguished node, dropping their combined
  length returns the remainder.
-/
private theorem list_drop_append_cons_length
    {α : Type u}
    (xs : List α)
    (a : α)
    (ys : List α) :
    (xs ++ a :: ys).drop (xs.length + 1) = ys := by
  have hAppend :
      xs ++ a :: ys = (xs ++ [a]) ++ ys := by
    simp [List.append_assoc]
  have hLength :
      (xs ++ [a]).length = xs.length + 1 := by
    simp
  rw [hAppend, ← hLength]
  exact list_drop_append_length (xs ++ [a]) ys

/--
  Identify the next graph node after the already-compiled prefix. If the build state
  gained exactly `node`, the unexecuted graph node list begins with that node,
  followed by the nodes compiled for the continuation.
-/
theorem FlatDFG.nodeSuffix_of_flattenAux
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (G : FlatDFG T E)
    (rest : Program T E Γ entry Δ exit)
    (s s' : FlatBuild Atom T E)
    (node : Node T E)
    (hPush : s'.nodes = s.nodes.push node)
    (hNodes :
      G.nodes = (DFG.flattenAux rest s').nodes) :
    G.nodes.toList.drop s.nodes.size =
      node :: G.nodes.toList.drop s'.nodes.size := by
  obtain ⟨suffix, hSuffix⟩ :=
    DFG.flattenAux_nodes_append rest s'
  have hAll :
      G.nodes.toList =
        s.nodes.toList ++ node :: suffix := by
    calc
      G.nodes.toList =
          (DFG.flattenAux rest s').nodes.toList := by
            rw [hNodes]
      _ = s'.nodes.toList ++ suffix :=
        hSuffix
      _ = s.nodes.toList ++ node :: suffix := by
        rw [hPush]
        calc
          (s.nodes.push node).toList ++ suffix =
              (s.nodes.toList ++ [node]) ++ suffix := by
                simp
          _ = s.nodes.toList ++ ([node] ++ suffix) := by
                rw [List.append_assoc]
          _ = s.nodes.toList ++ node :: suffix := by
                rfl
  have hSize :
      s'.nodes.size = s.nodes.size + 1 := by
    rw [hPush]
    simp
  have hLength :
      s.nodes.toList.length = s.nodes.size := by
    simp
  have hLeft :
      G.nodes.toList.drop s.nodes.size =
        node :: suffix := by
    rw [hAll, ← hLength]
    exact list_drop_append_length s.nodes.toList (node :: suffix)
  have hRight :
      G.nodes.toList.drop s'.nodes.size = suffix := by
    -- Dropping one more entry (the newly emitted node) removes that node too.
    rw [hAll, hSize, ← hLength]
    exact list_drop_append_cons_length s.nodes.toList node suffix
  rw [hLeft, hRight]

/--
  Appending all IDs in a typed argument tuple cannot shrink an edge array. This
  supplies the bounds needed to inspect the appended segment.
-/
theorem DataTuple.appendWireIds_size_ge
    {Atom : Type u}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {xs : Mono Atom}
    (arguments : DataTuple Γ xs)
    (acc : Array Nat) :
    acc.size ≤ (DataTuple.appendWireIds arguments acc).size := by
  induction xs generalizing acc with
  | nil =>
      cases arguments
      simp [DataTuple.appendWireIds]
  | cons a rest ih =>
      cases arguments with
      | cons x restArgs =>
          simp only [DataTuple.appendWireIds]
          calc
            acc.size ≤ (acc.push x.toWireId).size := by
              simp
            _ ≤ (DataTuple.appendWireIds restArgs
                  (acc.push x.toWireId)).size :=
              ih restArgs (acc.push x.toWireId)

/--
  Appending argument wire IDs preserves all entries that were already in the
  edge-array prefix.
-/
theorem DataTuple.appendWireIds_preservesPrefix
    {Atom : Type u}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {xs : Mono Atom}
    (arguments : DataTuple Γ xs)
    (acc : Array Nat)
    (i : Nat)
    (hi : i < acc.size) :
    (DataTuple.appendWireIds arguments acc)[i]? =
      acc[i]? := by
  -- The recursive append starts from an accumulator that already contains
  -- the new argument ID.  Since `i` was in the old prefix, both pushes leave
  -- the element at `i` unchanged.
  induction xs generalizing acc i with
  | nil =>
      cases arguments
      rfl
  | cons a rest ih =>
      cases arguments with
      | cons x restArgs =>
          simp only [DataTuple.appendWireIds]
          have hi' : i < (acc.push x.toWireId).size := by
            simp
            omega
          calc
            (DataTuple.appendWireIds restArgs
                (acc.push x.toWireId))[i]? =
              (acc.push x.toWireId)[i]? := by
                exact ih restArgs
                  (acc.push x.toWireId) i hi'
            _ = acc[i]? :=
              array_getElem?_push_preserve
                acc x.toWireId i hi

/--
  Prove that compiling a continuation never changes an earlier edge entry. Each
  instruction appends its edge IDs to the current edge array.
-/
theorem flattenAux_preservesEdges
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (i : Nat)
    (hi : i < s.edges.size) :
    (DFG.flattenAux g s).edges[i]? =
      s.edges[i]? := by
  induction g generalizing s i with
  | done =>
      simp [DFG.flattenAux]
  | operation op guard arguments nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          arguments.appendWireIds
            (s.edges.push guard.toWireId)
        nodes :=
          s.nodes.push (.operation op s.edges.size)
        wireTypes :=
          s.wireTypes ++ (OpRef.outputTypes op).toArray
      }
      change (DFG.flattenAux rest s').edges[i]? =
        s.edges[i]?
      have hAcc :
          (s.edges.push guard.toWireId).size ≤
            s'.edges.size := by
        dsimp [s']
        exact DataTuple.appendWireIds_size_ge
          arguments (s.edges.push guard.toWireId)
      have hi' : i < s'.edges.size := by
        exact Nat.lt_of_lt_of_le
          (by simp at hi ⊢; omega)
          hAcc
      calc
        (DFG.flattenAux rest s').edges[i]? =
            s'.edges[i]? :=
          ih s' i hi'
        _ = s.edges[i]? := by
          dsimp [s']
          rw [DataTuple.appendWireIds_preservesPrefix
            arguments (s.edges.push guard.toWireId)
            i (by simp at hi ⊢; omega)]
          exact array_getElem?_push_preserve
            s.edges guard.toWireId i hi
  | branch condition rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push condition.toWireId
        nodes := s.nodes.push (.branch s.edges.size)
        wireTypes := (s.wireTypes.push .ctrl).push .ctrl
      }
      change (DFG.flattenAux rest s').edges[i]? =
        s.edges[i]?
      have hi' : i < s'.edges.size := by
        simp [s']
        omega
      calc
        (DFG.flattenAux rest s').edges[i]? =
            s'.edges[i]? :=
          ih s' i hi'
        _ = s.edges[i]? := by
          simp only [s']
          exact array_getElem?_push_preserve
            s.edges condition.toWireId i hi
  | merge left right sourcesDistinct nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          (s.edges.push left.toWireId).push right.toWireId
        nodes := s.nodes.push (.merge s.edges.size)
        wireTypes := s.wireTypes.push left.varType
      }
      change (DFG.flattenAux rest s').edges[i]? =
        s.edges[i]?
      have hi' : i < s'.edges.size := by
        simp [s']
        omega
      calc
        (DFG.flattenAux rest s').edges[i]? =
            s'.edges[i]? :=
          ih s' i hi'
        _ = s.edges[i]? := by
          simp only [s']
          rw [array_getElem?_push_preserve
            (s.edges.push left.toWireId)
            right.toWireId i (by simp; omega)]
          exact array_getElem?_push_preserve
            s.edges left.toWireId i hi
  | discard source nextRows rest ih =>
      simp only [DFG.flattenAux]
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push source.toWireId
        nodes := s.nodes.push (.discard s.edges.size)
      }
      change (DFG.flattenAux rest s').edges[i]? =
        s.edges[i]?
      have hi' : i < s'.edges.size := by
        simp [s']
        omega
      calc
        (DFG.flattenAux rest s').edges[i]? =
            s'.edges[i]? :=
          ih s' i hi'
        _ = s.edges[i]? := by
          simp only [s']
          exact array_getElem?_push_preserve
            s.edges source.toWireId i hi

/--
  The main typed-reference lookup result: if the graph’s wire-type prefix agrees with
  the context, reading a `VarRef` through the graph runtime returns exactly the value
  read from the program environment.
-/
theorem VarRef.readWire_correct
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (G : FlatDFG T E)
    (ρ : RuntimeEnv (I := I) Γ)
    (hTypes :
      ∀ i, i < n →
        G.wireTypes[i]? =
          ((Array.ofFn
            (fun j : Fin n => (Γ j).wireType)).reverse)[i]?)
    {τ : VarTy Atom}
    (x : VarRef Γ τ) :
    G.readWire ρ.toGraphRuntime x.toWireId τ =
      .ok (VarRef.read I x ρ) := by
  -- First relate the reference's de Bruijn index to its monotonically
  -- allocated graph wire ID.  The two representations use opposite order.
  -- The wire ID is always within the current context.
  have hWire : x.toWireId < n := by
    simp [VarRef.toWireId]
    omega
  -- The corresponding index in the unreversed context.
  let j : Fin n :=
    ⟨n - 1 - x.toWireId, by
      simp [VarRef.toWireId]
      omega⟩
  have hj : j = x.index := by
    apply Fin.ext
    dsimp [j]
    simp [VarRef.toWireId]
    omega
  have hArrayIndex :
      x.toWireId <
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).size := by
    simpa using hWire
  -- Recover the expected declared type from the reversed context.
  -- Use the reverse-array indexing theorem to show that the wire type at
  -- this ID is exactly the type carried by the typed reference.
  have hContextType :
      ((Array.ofFn
        (fun i : Fin n => (Γ i).wireType)).reverse)[x.toWireId]? =
        some τ := by
    rw [Array.getElem?_reverse hArrayIndex]
    simp [Array.size_ofFn, Array.getElem?_ofFn,
      j, hj, x.type_eq, SlotTy.wireType]
    omega
  -- The graph's declared wire type agrees with the context.
  have hGraphType :
      G.wireTypes[x.toWireId]? = some τ := by
    rw [hTypes x.toWireId hWire]
    exact hContextType
  have hType :
      G.getWireType x.toWireId = .ok τ := by
    unfold FlatDFG.getWireType
    rw [hGraphType]
  -- Packing the value of the original context slot gives
  -- the same graph value as reading the typed reference.
  have hPack :
      packSlotValue (ρ x.index) =
        GraphValue.pack τ (VarRef.read I x ρ) := by
    change
      packSlotValue (ρ x.index) =
        GraphValue.pack τ
          (Eq.mp
            (congrArg
              (fun s : SlotTy Atom => WireValue I s)
              x.type_eq)
            (ρ x.index))
    exact packSlotValue_eq_pack_of_eq
      (Γ x.index) τ x.type_eq (ρ x.index)
  have hValueArrayIndex :
      x.toWireId <
        (Array.ofFn
          (fun i : Fin n => packSlotValue (ρ i))).size := by
    simp only [Array.size_ofFn]
    exact hWire
  -- The runtime array is reversed using the same indexing
  -- convention as the wire-type array.
  -- Repeat the same index calculation for the runtime array, then use
  -- `packSlotValue_eq_pack_of_eq` to identify the existential graph value.
  have hValue :
      ρ.toGraphRuntime[x.toWireId]? =
        some (GraphValue.pack τ (VarRef.read I x ρ)) := by
    change
      ((Array.ofFn
        (fun i : Fin n => packSlotValue (ρ i))).reverse)[x.toWireId]? =
        some (GraphValue.pack τ (VarRef.read I x ρ))
    rw [Array.getElem?_reverse hValueArrayIndex]
    simp only [Array.size_ofFn, Array.getElem?_ofFn]
    have hIdx : n - 1 - x.toWireId < n := by
      omega
    rw [dite_eq_left hIdx]
    have hk :
        (⟨n - 1 - x.toWireId, hIdx⟩ : Fin n) =
          x.index := by
      apply Fin.ext
      simp [VarRef.toWireId]
      omega
    rw [hk]
    exact congrArg some hPack
  -- The graph interpreter now reads exactly the program value.
  exact FlatDFG.readWire_of_type_and_value
    G ρ.toGraphRuntime x.toWireId τ
    (VarRef.read I x ρ) hType hValue

/--
  Under the same wire-type-prefix invariant, the graph reports the type carried by a
  `VarRef` at its computed wire ID.
-/
theorem VarRef.getWireType_correct
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (G : FlatDFG T E)
    (ρ : RuntimeEnv (I := I) Γ)
    (hTypes :
      ∀ i, i < n →
        G.wireTypes[i]? =
          ((Array.ofFn
            (fun j : Fin n => (Γ j).wireType)).reverse)[i]?)
    {τ : VarTy Atom}
    (x : VarRef Γ τ) :
    G.getWireType x.toWireId = .ok τ := by classical
  -- A successful typed read forces the type check inside `readWire` to have
  -- succeeded with exactly `τ`; any other result contradicts hRead.
  have hRead :=
    VarRef.readWire_correct G ρ hTypes x
  unfold FlatDFG.readWire at hRead
  cases hType : G.getWireType x.toWireId with
  | error e =>
      simp [hType] at hRead
  | ok actual =>
      by_cases h : actual = τ
      · subst actual
        rfl
      · simp [hType, h] at hRead

/--
  If the graph edge array agrees with the result of appending a typed argument tuple,
  then the newly appended segment satisfies `DataTuple.edgesMatch`.
-/
theorem DataTuple.edgesMatch_of_appendWireIds
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    {xs : Mono Atom}
    (G : FlatDFG T E)
    (arguments : DataTuple Γ xs)
    (acc : Array Nat)
    (hPrefix :
      ∀ i, i < (DataTuple.appendWireIds arguments acc).size →
        G.edges[i]? =
          (DataTuple.appendWireIds arguments acc)[i]?) :
    DataTuple.edgesMatch G acc.size arguments := by
  -- The first appended tuple ID must occur at `acc.size`; the induction
  -- hypothesis then handles the remaining IDs starting at the next offset.
  induction xs generalizing acc with
  | nil =>
      cases arguments
      trivial
  | cons a rest ih =>
      cases arguments with
      | cons x xs =>
          constructor
          · have hSize :
                acc.size < (DataTuple.appendWireIds
                (xs := a :: rest) (.cons x xs) acc).size := by
              simp only [DataTuple.appendWireIds]
              have h :=
                DataTuple.appendWireIds_size_ge
                  xs (acc.push x.toWireId)
              simp only [Array.size_push] at h ⊢
              omega
            have hAt := hPrefix acc.size hSize
            have hPreserve :
                (DataTuple.appendWireIds
                  (xs := rest) xs
                  (acc.push x.toWireId))[acc.size]? =
                (acc.push x.toWireId)[acc.size]? :=
              DataTuple.appendWireIds_preservesPrefix
                (xs := rest) xs
                (acc.push x.toWireId) acc.size
                (by simp)
            have hHead :
                G.edges[acc.size]? =
                  some x.toWireId := by
              calc
                G.edges[acc.size]? =
                    (DataTuple.appendWireIds
                      (xs := a :: rest) (.cons x xs) acc)[acc.size]? :=
                  hAt
                _ = (acc.push x.toWireId)[acc.size]? := by
                  change
                    (DataTuple.appendWireIds
                      (xs := rest) xs
                      (acc.push x.toWireId))[acc.size]? =
                    (acc.push x.toWireId)[acc.size]?
                  exact hPreserve
                _ = some x.toWireId := by
                  simp
            simp [FlatDFG.readEdge, hHead]
          · have hTail :
                DataTuple.edgesMatch G
                  (acc.push x.toWireId).size xs := by
              apply ih xs (acc.push x.toWireId)
              intro i hi
              simpa only [DataTuple.appendWireIds] using hPrefix i hi
            simpa [Array.size_push] using hTail


/--
  Convenience form of wire-type prefix preservation when the graph’s complete
  wire-type array is identified with a particular `flattenAux` result.
-/
theorem FlatDFG.wireTypes_prefix_of_flattenAux
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (G : FlatDFG T E)
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (hWireTypes :
      G.wireTypes = (DFG.flattenAux g s).wireTypes)
    (i : Nat)
    (hi : i < s.wireTypes.size) :
    G.wireTypes[i]? = s.wireTypes[i]? := by
  rw [hWireTypes]
  exact flattenAux_preservesWireTypes g s i hi


/--
  Convenience form of edge prefix preservation when the graph’s complete edge array is
  identified with a particular `flattenAux` result.
-/
theorem FlatDFG.edges_prefix_of_flattenAux
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (G : FlatDFG T E)
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (hEdges :
      G.edges = (DFG.flattenAux g s).edges)
    (i : Nat)
    (hi : i < s.edges.size) :
    G.edges[i]? = s.edges[i]? := by
  rw [hEdges]
  exact flattenAux_preservesEdges g s i hi


/--
  One-step execution principle: if the unexecuted node suffix begins with `node` and
  that node transforms `values` into `values'`, then executing the whole suffix is the
  same as executing the remaining suffix from `values'`.
-/
theorem FlatDFG.execNodes_drop_step
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    (S : DFGSemantics T E I)
    (G : FlatDFG T E)
    (s s' : FlatBuild Atom T E)
    (node : Node T E)
    (values values' : GraphRuntime Atom I)
    (hSuffix :
      G.nodes.toList.drop s.nodes.size =
        node :: G.nodes.toList.drop s'.nodes.size)
    (hOne :
      G.execNode S values node = .ok values') :
    G.execNodes S
        (G.nodes.toList.drop s.nodes.size) values =
      G.execNodes S
        (G.nodes.toList.drop s'.nodes.size) values' := by
  rw [hSuffix]
  simp [FlatDFG.execNodes, hOne]
  rfl

/--
  Heterogeneous equality helper: transporting a runtime value across an equality of
  slot types does not change its graph packing.
-/
private theorem packSlotValue_eq_mpr
    {Atom : Type u}
    {I : Poly (AddCtrl Atom) → Type v}
    {σ σ' : SlotTy Atom}
    (h : σ = σ')
    (value : WireValue I σ') :
    packSlotValue
        (Eq.mpr
          (congrArg (fun s : SlotTy Atom => WireValue I s) h)
          value) =
      packSlotValue value := by
  cases h
  rfl

/--
  Show pointwise that `discardEnv` changes the graph packing only at the discarded
  context index, where the result becomes `none`.
-/
theorem packSlotValue_discardEnv_at
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (S : DFGSemantics T E I)
    (ρ : RuntimeEnv (I := I) Γ)
    {τ : VarTy Atom}
    (x : VarRef Γ τ)
    (i : Fin n) :
    packSlotValue (discardEnv S ρ x i) =
      if i = x.index then none else packSlotValue (ρ i) := by
  by_cases h : i = x.index
  · subst i
    have hdead :
        discardCtx x x.index = SlotTy.dead τ := by
      simp [discardCtx]
    have hpack :
        packSlotValue (discardEnv S ρ x x.index) = none :=
      packSlotValue_eq_none_of_eq τ hdead _
    simpa using hpack
  · have hctx : discardCtx x i = Γ i := by
      simp [discardCtx, h]
    have hEnv :
        discardEnv S ρ x i =
          Eq.mpr
            (congrArg
              (fun s : SlotTy Atom => WireValue I s)
              hctx)
            (ρ i) := by
      simp only [discardEnv, h]
      rfl
    rw [hEnv]
    simpa [h] using
      (packSlotValue_eq_mpr hctx (ρ i))


/--
  The whole-array discard correspondence: discarding a program variable is exactly
  `set!`-ing `none` at its graph wire ID.
-/
theorem RuntimeEnv.toGraphRuntime_discardEnv
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    {n : Nat}
    {Γ : Fin n → SlotTy Atom}
    (S : DFGSemantics T E I)
    (ρ : RuntimeEnv (I := I) Γ)
    {τ : VarTy Atom}
    (x : VarRef Γ τ) :
    (discardEnv S ρ x).toGraphRuntime =
      ρ.toGraphRuntime.set! x.toWireId none := by
  -- Compare the arrays pointwise after unfolding `toGraphRuntime`.  Both
  -- arrays are reversals of context-order arrays, so the proof converts the
  -- graph wire ID back to a context index before using the pointwise discard
  -- lemma.
  simp only [RuntimeEnv.toGraphRuntime, Array.set!_eq_setIfInBounds]
  let base : Array (GraphValue Atom I) :=
    Array.ofFn (fun i : Fin n => packSlotValue (ρ i))
  let baseD : Array (GraphValue Atom I) :=
    Array.ofFn (fun i : Fin n =>
      packSlotValue (discardEnv S ρ x i))
  change
    baseD.reverse =
      base.reverse.setIfInBounds x.toWireId none
  apply Array.ext
  · simp [base, baseD]
  · intro i hiD hiSet
    have hi : i < n := by
      simpa [baseD] using hiD
    have hiBase : i < base.reverse.size := by
      simpa [base] using hiSet
    let j : Fin n :=
      ⟨n - 1 - i, by omega⟩
    have hj : j = x.index ↔ x.toWireId = i := by
      constructor
      · intro h
        have hv := congrArg Fin.val h
        dsimp [j] at hv
        simp [VarRef.toWireId]
        omega
      · intro h
        apply Fin.ext
        dsimp [j]
        simp [VarRef.toWireId] at h ⊢
        omega
    rw [Array.getElem_reverse hiD]
    rw [Array.getElem_setIfInBounds hiBase]
    rw [Array.getElem_reverse hiBase]
    have hSizeD : baseD.size = n := by
      simp [baseD]
    have hSize : base.size = n := by
      simp [base]
    have hIndexD :
        baseD.size - 1 - i < baseD.size := by
      rw [hSizeD]
      omega
    have hIndex :
        base.size - 1 - i < base.size := by
      rw [hSize]
      omega
    have hPoint :
        baseD[baseD.size - 1 - i]'hIndexD =
          (if j = x.index then none else
            base[base.size - 1 - i]'hIndex) := by
      simpa [baseD, base, j, hSizeD, hSize,
        Array.getElem_ofFn] using
        (packSlotValue_discardEnv_at S ρ x j)
    rw [hPoint]
    simp [hj]

/--
  The central inductive simulation theorem. Starting from a build state whose wire
  types describe the current context, execution of the graph nodes emitted by
  `flattenAux` agrees with execution of the program, after translating the resulting
  program environment to a graph runtime. The hypotheses identify the graph’s wire
  types, edges, and nodes with the compiler output.
-/
theorem Program.simulate_flattenAux
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (S : DFGSemantics T E I)
    (g : Program T E Γ entry Δ exit)
    (s : FlatBuild Atom T E)
    (ρ : RuntimeEnv (I := I) Γ)
    (hΓ :
      s.wireTypes =
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse)
    (G : FlatDFG T E)
    (hWireTypes :
      G.wireTypes = (DFG.flattenAux g s).wireTypes)
    (hEdges :
      G.edges = (DFG.flattenAux g s).edges)
    (hNodes :
      G.nodes = (DFG.flattenAux g s).nodes) :
    G.execNodes S
      (G.nodes.toList.drop s.nodes.size)
      ρ.toGraphRuntime =
    (g.exec S ρ).map
      RuntimeEnv.toGraphRuntime := by
  -- Induct on the typed program.  In every constructor case the proof has
  -- the same shape:
  --   (1) describe the build state after compiling this constructor;
  --   (2) show its node reads the same inputs and produces the same runtime;
  --   (3) identify the remaining graph suffix; and
  --   (4) apply the induction hypothesis to the continuation.
  induction g generalizing s with
  | done =>
      have hNodes' : G.nodes = s.nodes := by
        simpa [DFG.flattenAux] using hNodes
      have hdrop :
          G.nodes.toList.drop s.nodes.size = [] := by
        rw [hNodes']
        simp
      rw [hdrop]
      change
        Except.ok ρ.toGraphRuntime =
          (Program.exec S Program.done ρ).map
            RuntimeEnv.toGraphRuntime
      simp [Program.exec]
      rfl
  | operation op guard arguments nextRows rest ih =>
      -- OPERATION: the node reads one guard edge and a contiguous segment
      -- of argument edges.  It then appends one output slot per codomain type.
      rename_i n₀ m₀ Γ₀ Δ₀ entry₀ exit₀
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          arguments.appendWireIds
            (s.edges.push guard.toWireId)
        nodes :=
          s.nodes.push (.operation op s.edges.size)
        wireTypes :=
          s.wireTypes ++ (OpRef.outputTypes op).toArray
      }
      have hPush :
          s'.nodes = s.nodes.push (.operation op s.edges.size) := by
        simp [s']
      have hΓ' :
          s'.wireTypes =
            (Array.ofFn
              (fun i : Fin
                (addToContextOfSize n₀ (OpRef.outputTypes op)) =>
                  (extendCtxByMono Γ₀
                    (OpRef.outputTypes op) i).wireType)).reverse := by
        change
          s.wireTypes ++ (OpRef.outputTypes op).toArray = _
        rw [hΓ]
        exact
          (wireTypes_extendCtxByMono
            Γ₀ (OpRef.outputTypes op)).symm
      have hWireTypes' :
          G.wireTypes = (DFG.flattenAux rest s').wireTypes := by
        simpa [DFG.flattenAux, s'] using hWireTypes
      have hEdges' :
          G.edges = (DFG.flattenAux rest s').edges := by
        simpa [DFG.flattenAux, s'] using hEdges
      have hNodes' :
          G.nodes = (DFG.flattenAux rest s').nodes := by
        simpa [DFG.flattenAux, s'] using hNodes
      -- The operation's guard and arguments refer only to the old context.
      -- Establish that the graph's old wire-type prefix still describes it;
      -- this lets the typed-reference read lemmas apply below.
      have hOldTypes :
          ∀ i, i < n₀ →
            G.wireTypes[i]? =
              ((Array.ofFn
                (fun j : Fin n₀ => (Γ₀ j).wireType)).reverse)[i]? := by
        intro i hi
        have hiS : i < s.wireTypes.size := by
          simpa [hΓ] using hi
        calc
          G.wireTypes[i]? =
              (DFG.flattenAux
                (Program.operation op guard arguments nextRows rest)
                s).wireTypes[i]? := by
                  rw [hWireTypes]
          _ = s.wireTypes[i]? :=
            flattenAux_preservesWireTypes
              (Program.operation op guard arguments nextRows rest)
              s i hiS
          _ =
              ((Array.ofFn
                (fun j : Fin n₀ => (Γ₀ j).wireType)).reverse)[i]? := by
                  rw [hΓ]
      -- The continuation's edge array contains the entire edge array for
      -- this operation.  Read the guard at the old edge-array length and
      -- prove the following argument segment matches the typed tuple.
      have hEdgePrefix :
          ∀ i,
            i <
              (DataTuple.appendWireIds arguments
                (s.edges.push guard.toWireId)).size →
            G.edges[i]? =
              (DataTuple.appendWireIds arguments
                (s.edges.push guard.toWireId))[i]? := by
        intro i hi
        have hi' : i < s'.edges.size := by
          simpa [s'] using hi
        have h :=
          FlatDFG.edges_prefix_of_flattenAux
            G rest s' hEdges' i hi'
        simpa [s'] using h
      have hHeadBound :
          s.edges.size <
            (DataTuple.appendWireIds arguments
              (s.edges.push guard.toWireId)).size := by
        have h :=
          DataTuple.appendWireIds_size_ge
            arguments (s.edges.push guard.toWireId)
        simp only [Array.size_push] at h
        omega
      have hHead :
          G.edges[s.edges.size]? = some guard.toWireId := by
        calc
          G.edges[s.edges.size]? =
              (DataTuple.appendWireIds arguments
                (s.edges.push guard.toWireId))[s.edges.size]? :=
            hEdgePrefix s.edges.size hHeadBound
          _ = (s.edges.push guard.toWireId)[s.edges.size]? :=
            DataTuple.appendWireIds_preservesPrefix
              arguments (s.edges.push guard.toWireId)
              s.edges.size (by simp)
          _ = some guard.toWireId := by
            simp
      have hHeadEdge :
          G.readEdge s.edges.size = .ok guard.toWireId := by
        simp [FlatDFG.readEdge, hHead]
      have hArgsEdges' :
          DataTuple.edgesMatch G
            (s.edges.push guard.toWireId).size arguments :=
        DataTuple.edgesMatch_of_appendWireIds
          G arguments (s.edges.push guard.toWireId)
          hEdgePrefix
      have hArgsEdges :
          DataTuple.edgesMatch G
            (s.edges.size + 1) arguments := by
        simpa [Array.size_push] using hArgsEdges'
      have hGuardRead :
          G.readWire ρ.toGraphRuntime guard.toWireId .ctrl =
            .ok (guard.read (I := I) ρ) := by
        simpa [VarRef.read] using
          (VarRef.readWire_correct G ρ hOldTypes guard)
      have hCollect :
          G.collectArgsAt S ρ.toGraphRuntime
              (OpRef.domain op) (s.edges.size + 1) =
            .ok (collectArgs S ρ (OpRef.domain op) arguments) :=
        FlatDFG.collectArgsAt_eq_collectArgs
          S G ρ ρ.toGraphRuntime
          (by
            intro a x
            exact VarRef.readWire_correct G ρ hOldTypes x)
          (OpRef.domain op) arguments
          (s.edges.size + 1) hArgsEdges
      -- Spell out the operation result using the program interpreter's
      -- definedness convention: an undefined guard or missing argument
      -- makes every output undefined; otherwise evaluate the operation.
      let guardValue := guard.read (I := I) ρ
      let outputMono := OpRef.codomain op
      let result : Option (I [dataMono outputMono]) :=
        match guardValue with
        | none => none
        | some _ =>
            (collectArgs S ρ (OpRef.domain op) arguments).map
              (S.evalOperation op)
      let outputValues : RuntimeValues I (OpRef.outputTypes op) :=
        match result with
        | none => S.undefinedOutputs outputMono
        | some values => S.definedOutputs outputMono values
      -- The program interpreter's tuple of outputs and the graph node's
      -- packed output array agree in both the defined and undefined cases.
      have hPacked :
          outputValues.toGraphValues =
            FlatDFG.packOperationOutputs S outputMono result := by
        cases hGuard : guardValue with
        | none =>
            simp only [result, outputValues, hGuard,
              FlatDFG.packOperationOutputs]
            exact
              DFGSemantics.undefinedOutputs_toGraphValues
                S outputMono
        | some b =>
            cases hArgs :
                collectArgs S ρ (OpRef.domain op) arguments with
            | none =>
                simp only [result, outputValues, hGuard, hArgs,
                  FlatDFG.packOperationOutputs]
                exact
                  DFGSemantics.undefinedOutputs_toGraphValues
                    S outputMono
            | some values =>
                simp only [result, outputValues, hGuard, hArgs,
                  FlatDFG.packOperationOutputs]
                exact
                  DFGSemantics.definedOutputs_toGraphValues
                    S outputMono (S.evalOperation op values)
      let ρ' :=
        extendEnvMany ρ (OpRef.outputTypes op) outputValues
      have hRuntime :
          ρ'.toGraphRuntime =
            ρ.toGraphRuntime ++
              FlatDFG.packOperationOutputs S outputMono result := by
        dsimp [ρ']
        rw [RuntimeEnv.toGraphRuntime_extendEnvMany]
        rw [hPacked]
      -- This is the local simulation step for the operation node.  Its
      -- input reads and edge offsets have already been established; hRuntime
      -- identifies the graph's appended outputs with the extended program env.
      have hOne :
          G.execNode S ρ.toGraphRuntime
              (.operation op s.edges.size) =
            .ok ρ'.toGraphRuntime := by
        rw [hRuntime]
        simp only [FlatDFG.execNode, hHeadEdge, hGuardRead]
        cases hGuard : guardValue with
        | none =>
            simp [guardValue, result, outputMono, hGuard,
              FlatDFG.packOperationOutputs]
        | some b =>
            simp [guardValue, result, outputMono, hGuard,
              hCollect, FlatDFG.packOperationOutputs]
          -- The graph's unexecuted suffix now starts with precisely the node
      -- just simulated.  Execute that one node, then continue with `rest`.
      have hSuffix :=
        G.nodeSuffix_of_flattenAux
          rest s s' (.operation op s.edges.size)
          hPush hNodes'
      rw [G.execNodes_drop_step
        S s s' (.operation op s.edges.size)
        ρ.toGraphRuntime ρ'.toGraphRuntime
        hSuffix hOne]
      have hProgram :
          Program.exec S
              (Program.operation op guard arguments nextRows rest) ρ =
            Program.exec S rest ρ' := by
        simp [Program.exec, guardValue, outputMono,
          result, outputValues, ρ']
        rfl
      rw [hProgram]
      exact ih s' ρ' hΓ' hWireTypes' hEdges' hNodes'
  | branch condition rest ih =>
      -- BRANCH: append the condition edge, then append the two control wires
      -- in then/else order.  The program context is extended in two steps,
      -- making else the newest de Bruijn variable (index zero).
      rename_i n₀ m₀ Γ₀ Δ₀ entry₀ exit₀
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push condition.toWireId
        nodes := s.nodes.push (.branch s.edges.size)
        wireTypes := (s.wireTypes.push .ctrl).push .ctrl
      }
      have hPush :
          s'.nodes = s.nodes.push (.branch s.edges.size) := by
        simp [s']
      have hΓ' :
          s'.wireTypes =
            (Array.ofFn
              (fun i : Fin ((n₀ + 1) + 1) =>
                (extendCtx (extendCtx Γ₀ .ctrl) .ctrl i).wireType)).reverse := by
        change
          (s.wireTypes.push .ctrl).push .ctrl = _
        rw [hΓ]
        exact (wireTypes_extendCtx_twice Γ₀).symm
      have hWireTypes' :
          G.wireTypes = (DFG.flattenAux rest s').wireTypes := by
        simpa [DFG.flattenAux, s'] using hWireTypes
      have hEdges' :
          G.edges = (DFG.flattenAux rest s').edges := by
        simpa [DFG.flattenAux, s'] using hEdges
      have hNodes' :
          G.nodes = (DFG.flattenAux rest s').nodes := by
        simpa [DFG.flattenAux, s'] using hNodes
      have hOldTypes :
          ∀ i, i < n₀ →
            G.wireTypes[i]? =
              ((Array.ofFn
                (fun j : Fin n₀ => (Γ₀ j).wireType)).reverse)[i]? := by
        intro i hi
        have hiS : i < s.wireTypes.size := by
          simpa [hΓ] using hi
        calc
          G.wireTypes[i]? =
              (DFG.flattenAux
                (Program.branch condition rest) s).wireTypes[i]? := by
                  rw [hWireTypes]
          _ = s.wireTypes[i]? :=
            flattenAux_preservesWireTypes
              (Program.branch condition rest) s i hiS
          _ =
              ((Array.ofFn
                (fun j : Fin n₀ => (Γ₀ j).wireType)).reverse)[i]? := by
                  rw [hΓ]
      have hEdgePrefix :
          ∀ i, i < s'.edges.size →
            G.edges[i]? = s'.edges[i]? := by
        intro i hi
        exact
          FlatDFG.edges_prefix_of_flattenAux
            G rest s' hEdges' i hi
      have hEdgeData :
          G.edges[s.edges.size]? =
            some condition.toWireId := by
        calc
          G.edges[s.edges.size]? =
              s'.edges[s.edges.size]? :=
            hEdgePrefix s.edges.size (by simp [s'])
          _ = some condition.toWireId := by
            simp [s']
      have hEdge :
          G.readEdge s.edges.size = .ok condition.toWireId := by
        simp [FlatDFG.readEdge, hEdgeData]
      have hConditionRead :
          G.readWire ρ.toGraphRuntime condition.toWireId .bool =
            .ok (VarRef.read I condition ρ) :=
        VarRef.readWire_correct G ρ hOldTypes condition
      let conditionValue := VarRef.read I condition ρ
      -- Mirror the program branch rule exactly.  An undefined condition
      -- makes both controls undefined; otherwise exactly one control token
      -- is present, selected by the boolean interpretation.
      let branchValues :
          WireValue I (.live .ctrl) ×
            WireValue I (.live .ctrl) :=
        match conditionValue with
        | none => (none, none)
        | some b =>
            if S.boolEquiv b then
              (some S.ctrlToken, none)
            else
              (none, some S.ctrlToken)
      let thenValue := branchValues.1
      let elseValue := branchValues.2
      let ρ' := extendEnv (extendEnv ρ thenValue) elseValue
      have hRuntime :
          ρ'.toGraphRuntime =
            ρ.toGraphRuntime ++
              #[GraphValue.pack .ctrl thenValue,
                GraphValue.pack .ctrl elseValue] := by
        calc
          ρ'.toGraphRuntime =
              (extendEnv ρ thenValue).toGraphRuntime.push
                (GraphValue.pack .ctrl elseValue) :=
            RuntimeEnv.toGraphRuntime_extendEnv
              (extendEnv ρ thenValue) .ctrl elseValue
          _ =
              (ρ.toGraphRuntime.push
                (GraphValue.pack .ctrl thenValue)).push
                  (GraphValue.pack .ctrl elseValue) := by
            rw [RuntimeEnv.toGraphRuntime_extendEnv]
          _ =
              ρ.toGraphRuntime ++
                #[GraphValue.pack .ctrl thenValue,
                  GraphValue.pack .ctrl elseValue] := by
            rw [Array.push_eq_append, Array.push_eq_append]
            rw [Array.append_assoc]
            rfl
      -- The two successive one-slot extension lemmas show that the graph
      -- runtime appends the then value followed by the else value.
      have hOne :
          G.execNode S ρ.toGraphRuntime
              (.branch s.edges.size) =
            .ok ρ'.toGraphRuntime := by
        rw [hRuntime]
        simp only [FlatDFG.execNode, hEdge, hConditionRead]
        simp [conditionValue, branchValues, thenValue, elseValue]
        rfl
      -- Isolate the branch node at the head of the remaining graph suffix,
      -- then continue the simulation under the extended context.
      have hSuffix :=
        G.nodeSuffix_of_flattenAux
          rest s s' (.branch s.edges.size) hPush hNodes'
      rw [G.execNodes_drop_step
        S s s' (.branch s.edges.size)
        ρ.toGraphRuntime ρ'.toGraphRuntime
        hSuffix hOne]
      have hProgram :
          Program.exec S (Program.branch condition rest) ρ =
            Program.exec S rest ρ' := by
        simp [Program.exec, conditionValue, branchValues,
          thenValue, elseValue, ρ']
        rfl
      rw [hProgram]
      exact ih s' ρ' hΓ' hWireTypes' hEdges' hNodes'
  | merge left right sourcesDistinct nextRows rest ih =>
      -- MERGE: the node consumes two input IDs and appends one result ID.
      -- The typing rule guarantees that both inputs and the result have the
      -- same `VarTy`; `sourcesDistinct` is a program-level structural premise.
      rename_i n₀ m₀ Γ₀ Δ₀ entry₀ exit₀
      let s' : FlatBuild Atom T E := {
        s with
        edges :=
          (s.edges.push left.toWireId).push right.toWireId
        nodes := s.nodes.push (.merge s.edges.size)
        wireTypes := s.wireTypes.push left.varType
      }
      have hPush :
          s'.nodes = s.nodes.push (.merge s.edges.size) := by
        simp [s']
      have hΓ' :
          s'.wireTypes =
            (Array.ofFn
              (fun i => (extendCtx m₀ left.varType i).wireType)).reverse := by
        change s.wireTypes.push left.varType = _
        rw [hΓ]
        exact (wireTypes_extendCtx m₀ left.varType).symm
      have hWireTypes' :
          G.wireTypes = (DFG.flattenAux rest s').wireTypes := by
        simpa [DFG.flattenAux, s'] using hWireTypes
      have hEdges' :
          G.edges = (DFG.flattenAux rest s').edges := by
        simpa [DFG.flattenAux, s'] using hEdges
      have hNodes' :
          G.nodes = (DFG.flattenAux rest s').nodes := by
        simpa [DFG.flattenAux, s'] using hNodes
      have hOldTypes :
          ∀ i, i < s.wireTypes.size →
            G.wireTypes[i]? =
              ((Array.ofFn
                (fun j => (m₀ j).wireType)).reverse)[i]? := by
        intro i hi
        calc
          G.wireTypes[i]? =
              (DFG.flattenAux
                (Program.merge left right sourcesDistinct nextRows rest)
                s).wireTypes[i]? := by
                  rw [hWireTypes]
          _ = s.wireTypes[i]? :=
            flattenAux_preservesWireTypes
              (Program.merge left right sourcesDistinct nextRows rest)
              s i hi
          _ = ((Array.ofFn
                (fun j => (m₀ j).wireType)).reverse)[i]? := by
                  rw [hΓ]
      have hEdgePrefix :
          ∀ i, i < s'.edges.size →
            G.edges[i]? = s'.edges[i]? := by
        intro i hi
        exact
          FlatDFG.edges_prefix_of_flattenAux
            G rest s' hEdges' i hi
      have hEdgeSize : s'.edges.size = s.edges.size + 2 := by
        simp [s']
      have hLeftAt :
          s'.edges[s.edges.size]? = some left.toWireId := by
        dsimp [s']
        calc
          ((s.edges.push left.toWireId).push right.toWireId)[s.edges.size]? =
              (s.edges.push left.toWireId)[s.edges.size]? :=
            array_getElem?_push_preserve
              (s.edges.push left.toWireId)
              right.toWireId
              s.edges.size
              (by simp)
          _ = some left.toWireId := by
            simp
      have hRightAt :
          s'.edges[s.edges.size + 1]? = some right.toWireId := by
        dsimp [s']
        rw [Array.getElem?_push]
        simp
      have hLeftData :
          G.edges[s.edges.size]? = some left.toWireId := by
        calc
          G.edges[s.edges.size]? =
              s'.edges[s.edges.size]? :=
            hEdgePrefix s.edges.size (by
              rw [hEdgeSize]
              omega)
          _ = some left.toWireId := hLeftAt
      have hRightData :
          G.edges[s.edges.size + 1]? =
              some right.toWireId := by
        calc
          G.edges[s.edges.size + 1]? =
              s'.edges[s.edges.size + 1]? :=
            hEdgePrefix (s.edges.size + 1) (by
              rw [hEdgeSize]
              omega)
          _ = some right.toWireId := hRightAt
      have hLeftEdge :
          G.readEdge s.edges.size = .ok left.toWireId := by
        simp [FlatDFG.readEdge, hLeftData]
      have hRightEdge :
          G.readEdge (s.edges.size + 1) = .ok right.toWireId := by
        simp [FlatDFG.readEdge, hRightData]
      have hLeftType :
          G.getWireType left.toWireId = .ok left.varType :=
        VarRef.getWireType_correct G ρ
          (fun i hi => hOldTypes i (by simpa [hΓ] using hi))
          left
      have hRightType :
          G.getWireType right.toWireId = .ok right.varType :=
        VarRef.getWireType_correct G ρ
          (fun i hi => hOldTypes i (by simpa [hΓ] using hi))
          right
      have hLeftRead :
          G.readWire ρ.toGraphRuntime
              left.toWireId left.varType =
            .ok (VarRef.read I left ρ) := by
        simpa [VarRef.varType] using
          (VarRef.readWire_correct G ρ
            (fun i hi => hOldTypes i (by simpa [hΓ] using hi))
            left)
      have hRightRead :
          G.readWire ρ.toGraphRuntime
              right.toWireId right.varType =
            .ok (VarRef.read I right ρ) := by
        simpa [VarRef.varType] using
          (VarRef.readWire_correct G ρ
            (fun i hi => hOldTypes i (by simpa [hΓ] using hi))
            right)
      have hLeftVarType : left.varType = exit₀ := by
        simp [VarRef.varType]
      have hRightVarType : right.varType = exit₀ := by
        simp [VarRef.varType]
      have hVarType : left.varType = right.varType := by
        rw [hLeftVarType, hRightVarType]
      -- The merge rule has four definedness combinations.  Both undefined
      -- means an undefined result; exactly one defined propagates that value;
      -- both defined is the `mergeConflict` error in both interpreters.
      generalize hL : VarRef.read I left ρ = leftResult
      cases leftResult with
      | none =>
          -- Left is undefined.  Inspect the right input to distinguish
          -- undefined/undefined from undefined/defined.
          generalize hR : VarRef.read I right ρ = rightResult
          cases rightResult with
          | none =>
              -- Neither input is defined, so the merged result is undefined.
              let mergeValue : WireValue I (.live left.varType) := none
              let ρ' := extendEnv ρ mergeValue
              have hLeftReadNone :
                  G.readWire ρ.toGraphRuntime left.toWireId left.varType =
                    Except.ok (none : Option (I (VarTy.denote left.varType))) := by
                exact hLeftRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote left.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote left.varType))))
                    ) hL)
              have hRightReadNone :
                  G.readWire ρ.toGraphRuntime right.toWireId right.varType =
                    Except.ok (none : Option (I (VarTy.denote right.varType))) := by
                exact hRightRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote right.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote right.varType))))
                    ) hR)
              have hOne :
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok ρ'.toGraphRuntime := by
                change
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok (extendEnv ρ mergeValue).toGraphRuntime
                rw [RuntimeEnv.toGraphRuntime_extendEnv]
                simp only [FlatDFG.execNode,
                  hLeftEdge, hRightEdge,
                  hLeftType, hRightType]
                rw [dite_eq_left hVarType]
                simp only [hLeftReadNone, hRightReadNone, mergeValue]
                rfl
              -- In each non-conflicting definedness case, this node succeeds;
              -- the tail is simulated from the single appended merge result.
              have hSuffix :=
                G.nodeSuffix_of_flattenAux
                  rest s s' (.merge s.edges.size) hPush hNodes'
              rw [G.execNodes_drop_step
                S s s' (.merge s.edges.size)
                ρ.toGraphRuntime ρ'.toGraphRuntime
                hSuffix hOne]
              have hProgram :
                  Program.exec S
                      (Program.merge left right sourcesDistinct nextRows rest) ρ =
                    Program.exec S rest ρ' := by
                simp [Program.exec, hL, hR, mergeValue, ρ']
                rfl
              rw [hProgram]
              exact ih s' ρ' hΓ' hWireTypes' hEdges' hNodes'
                    | some y =>
              -- Only the right input is defined, so propagate its value.
              let mergeValue : WireValue I (.live left.varType) :=
                some y
              let ρ' := extendEnv ρ mergeValue
              have hLeftReadNone :
                  G.readWire ρ.toGraphRuntime left.toWireId left.varType =
                    Except.ok (none : Option (I (VarTy.denote left.varType))) := by
                exact hLeftRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote left.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote left.varType))))
                    ) hL)
              have hRightReadSome :
                  G.readWire ρ.toGraphRuntime right.toWireId right.varType =
                    Except.ok (some y : Option (I (VarTy.denote right.varType))) := by
                exact hRightRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote right.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote right.varType))))
                    ) hR)
              have hOne :
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok ρ'.toGraphRuntime := by
                change
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok (extendEnv ρ mergeValue).toGraphRuntime
                rw [RuntimeEnv.toGraphRuntime_extendEnv]
                simp only [FlatDFG.execNode,
                  hLeftEdge, hRightEdge,
                  hLeftType, hRightType]
                rw [dite_eq_left hVarType]
                simp only [hLeftReadNone, hRightReadSome, mergeValue]
                rfl
              have hSuffix :=
                G.nodeSuffix_of_flattenAux
                  rest s s' (.merge s.edges.size) hPush hNodes'
              rw [G.execNodes_drop_step
                S s s' (.merge s.edges.size)
                ρ.toGraphRuntime ρ'.toGraphRuntime
                hSuffix hOne]
              have hProgram :
                  Program.exec S
                      (Program.merge left right sourcesDistinct nextRows rest) ρ =
                    Program.exec S rest ρ' := by
                simp [Program.exec, hL, hR, mergeValue, ρ']
                rfl
              rw [hProgram]
              exact ih s' ρ' hΓ' hWireTypes' hEdges' hNodes'
      | some x =>
          -- Left is defined.  Again split on the right input.
          generalize hR : VarRef.read I right ρ = rightResult
          cases rightResult with
          | none =>
              -- Only the left input is defined, so propagate its value.
              let mergeValue : WireValue I (.live left.varType) :=
                some x
              let ρ' := extendEnv ρ mergeValue
              have hLeftReadSome :
                  G.readWire ρ.toGraphRuntime left.toWireId left.varType =
                    Except.ok (some x : Option (I (VarTy.denote left.varType))) := by
                exact hLeftRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote left.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote left.varType))))
                    ) hL)
              have hRightReadNone :
                  G.readWire ρ.toGraphRuntime right.toWireId right.varType =
                    Except.ok (none : Option (I (VarTy.denote right.varType))) := by
                exact hRightRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote right.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote right.varType))))
                    ) hR)
              have hOne :
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok ρ'.toGraphRuntime := by
                change
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .ok (extendEnv ρ mergeValue).toGraphRuntime
                rw [RuntimeEnv.toGraphRuntime_extendEnv]
                simp only [FlatDFG.execNode,
                  hLeftEdge, hRightEdge,
                  hLeftType, hRightType]
                rw [dite_eq_left hVarType]
                simp only [hLeftReadSome, hRightReadNone, mergeValue]
                rfl
              have hSuffix :=
                G.nodeSuffix_of_flattenAux
                  rest s s' (.merge s.edges.size) hPush hNodes'
              rw [G.execNodes_drop_step
                S s s' (.merge s.edges.size)
                ρ.toGraphRuntime ρ'.toGraphRuntime
                hSuffix hOne]
              have hProgram :
                  Program.exec S
                      (Program.merge left right sourcesDistinct nextRows rest) ρ =
                    Program.exec S rest ρ' := by
                simp [Program.exec, hL, hR, mergeValue, ρ']
                rfl
              rw [hProgram]
              exact ih s' ρ' hΓ' hWireTypes' hEdges' hNodes'
          | some y =>
              -- Both inputs are defined.  This is the one failing case:
              -- the graph node and program merge both report mergeConflict.
              have hLeftReadSome :
                  G.readWire ρ.toGraphRuntime left.toWireId left.varType =
                    Except.ok (some x : Option (I (VarTy.denote left.varType))) := by
                exact hLeftRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote left.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote left.varType))))
                    ) hL)
              have hRightReadSome :
                  G.readWire ρ.toGraphRuntime right.toWireId right.varType =
                    Except.ok (some y : Option (I (VarTy.denote right.varType))) := by
                exact hRightRead.trans
                  (congrArg
                    (fun x : Option (I (VarTy.denote right.varType)) =>
                      (Except.ok x : Except RuntimeError
                        (Option (I (VarTy.denote right.varType))))
                    ) hR)
              have hOne :
                  G.execNode S ρ.toGraphRuntime
                      (.merge s.edges.size) =
                    .error RuntimeError.mergeConflict := by
                simp only [FlatDFG.execNode,
                  hLeftEdge, hRightEdge,
                  hLeftType, hRightType]
                rw [dite_eq_left hVarType]
                simp only [hLeftReadSome, hRightReadSome]
              have hSuffix :=
                G.nodeSuffix_of_flattenAux
                  rest s s' (.merge s.edges.size) hPush hNodes'
              rw [hSuffix]
              simp [FlatDFG.execNodes, hOne, Program.exec, hL, hR]
              rfl
  | discard source nextRows rest ih =>
      -- DISCARD: no new wire is allocated.  The node clears the source's
      -- graph-runtime entry, matching `discardEnv` on the program side.
      rename_i n₀ m₀ Γ₀ Δ₀ entry₀ exit₀
      let s' : FlatBuild Atom T E := {
        s with
        edges := s.edges.push source.toWireId
        nodes := s.nodes.push (.discard s.edges.size)
      }
      have hPush :
          s'.nodes = s.nodes.push (.discard s.edges.size) := by
        simp [s']
      have hΓ' :
          s'.wireTypes =
            (Array.ofFn
              (fun i => (discardCtx source i).wireType)).reverse := by
        change s.wireTypes = _
        rw [hΓ]
        exact (wireTypes_discardCtx source).symm
      have hWireTypes' :
          G.wireTypes = (DFG.flattenAux rest s').wireTypes := by
        simpa [DFG.flattenAux, s'] using hWireTypes
      have hEdges' :
          G.edges = (DFG.flattenAux rest s').edges := by
        simpa [DFG.flattenAux, s'] using hEdges
      have hNodes' :
          G.nodes = (DFG.flattenAux rest s').nodes := by
        simpa [DFG.flattenAux, s'] using hNodes
      have hOldTypes :
          ∀ i, i < s.wireTypes.size →
            G.wireTypes[i]? =
              ((Array.ofFn
                (fun j => (m₀ j).wireType)).reverse)[i]? := by
        intro i hi
        calc
          G.wireTypes[i]? =
              (DFG.flattenAux
                (Program.discard source nextRows rest)
                s).wireTypes[i]? := by
                  rw [hWireTypes]
          _ = s.wireTypes[i]? :=
            flattenAux_preservesWireTypes
              (Program.discard source nextRows rest)
              s i hi
          _ = ((Array.ofFn
                (fun j => (m₀ j).wireType)).reverse)[i]? := by
                  rw [hΓ]
      have hEdgePrefix :
          ∀ i, i < s'.edges.size →
            G.edges[i]? = s'.edges[i]? := by
        intro i hi
        exact
          FlatDFG.edges_prefix_of_flattenAux
            G rest s' hEdges' i hi
      have hEdgeData :
          G.edges[s.edges.size]? =
            some source.toWireId := by
        calc
          G.edges[s.edges.size]? =
              s'.edges[s.edges.size]? :=
            hEdgePrefix s.edges.size (by simp [s'])
          _ = some source.toWireId := by
            simp [s']
      have hEdge :
          G.readEdge s.edges.size = .ok source.toWireId := by
        simp [FlatDFG.readEdge, hEdgeData]
      have hSourceType :
          G.getWireType source.toWireId = .ok source.varType :=
        VarRef.getWireType_correct G ρ
          (fun i hi => hOldTypes i (by simpa [hΓ] using hi))
          source
      have hSourceBound :
          source.toWireId < ρ.toGraphRuntime.size := by
        simp [RuntimeEnv.toGraphRuntime, VarRef.toWireId]
        omega
      -- `RuntimeEnv.toGraphRuntime_discardEnv` is the key bridge here: it
      -- identifies the environment transition with setting this wire to none.
      let ρ' := discardEnv S ρ source
      have hOne :
          G.execNode S ρ.toGraphRuntime
              (.discard s.edges.size) =
            .ok ρ'.toGraphRuntime := by
        change
          G.execNode S ρ.toGraphRuntime
              (.discard s.edges.size) =
            .ok (discardEnv S ρ source).toGraphRuntime
        rw [RuntimeEnv.toGraphRuntime_discardEnv]
        simp [FlatDFG.execNode, hEdge,
          hSourceType, hSourceBound]
      have hSuffix :=
        G.nodeSuffix_of_flattenAux
          rest s s' (.discard s.edges.size) hPush hNodes'
      rw [G.execNodes_drop_step
        S s s' (.discard s.edges.size)
        ρ.toGraphRuntime ρ'.toGraphRuntime
        hSuffix hOne]
      simpa [Program.exec, ρ'] using
        (ih s' ρ' hΓ' hWireTypes' hEdges' hNodes')

/--
  The public compiler-correctness theorem. For every semantics, well-typed program,
  and initial program environment, executing the program and then translating its
  result gives the same `Except` result as executing the flattened graph from the
  translated initial environment. This includes matching errors and successful final
  runtimes.
-/
theorem Program.exec_flatten_correct
    {Atom : Type u}
    {T : Theory Atom}
    {E : EffectSignature Atom}
    {I : Poly (AddCtrl Atom) → Type v}
    [DecidableEq Atom]
    {n m : Nat}
    {Γ : Fin n → SlotTy Atom}
    {Δ : Fin m → SlotTy Atom}
    {entry : Interface Γ}
    {exit : Interface Δ}
    (S : DFGSemantics T E I)
    (g : Program T E Γ entry Δ exit)
    (ρ : RuntimeEnv (I := I) Γ) :
    (Program.exec S g ρ).map
        RuntimeEnv.toGraphRuntime =
      FlatDFG.exec S (DFG.flatten g)
        (RuntimeEnv.toGraphRuntime ρ) := by
  -- Fix the flattened graph once, then establish the facts required by
  -- its execution pipeline: final wire typing, valid initial input, and
  -- simulation of the complete emitted node list.
  let G := DFG.flatten g
  have hGTypes :
      G.wireTypes =
        (Array.ofFn
          (fun i : Fin m => (Δ i).wireType)).reverse := by
    simpa [G] using flatten_wireTypes g
  have hInitial :
      G.validateInitial ρ.toGraphRuntime = .ok () := by
    simpa [G] using
      Program.flatten_validateInitial g ρ
  -- Start the compiler simulation from the canonical initial build state:
  -- the input wire types are present, but no edges or nodes have been emitted.
  have hSimulation :
      G.execNodes S G.nodes.toList ρ.toGraphRuntime =
        (Program.exec S g ρ).map
          RuntimeEnv.toGraphRuntime := by
    let s0 : FlatBuild Atom T E := {
      wireTypes :=
        (Array.ofFn
          (fun i : Fin n => (Γ i).wireType)).reverse
      nodes := #[]
      edges := #[]
    }
    have hΓ :
        s0.wireTypes =
          (Array.ofFn
            (fun i : Fin n => (Γ i).wireType)).reverse := by
      rfl
    have hWireTypes :
        G.wireTypes = (DFG.flattenAux g s0).wireTypes := by
      rfl
    have hEdges :
        G.edges = (DFG.flattenAux g s0).edges := by
      rfl
    have hNodes :
        G.nodes = (DFG.flattenAux g s0).nodes := by
      rfl
    have h :=
      Program.simulate_flattenAux
        S g s0 ρ hΓ G hWireTypes hEdges hNodes
    simpa [G, s0, DFG.flatten] using h
  change
    (Program.exec S g ρ).map RuntimeEnv.toGraphRuntime =
      FlatDFG.exec S G (RuntimeEnv.toGraphRuntime ρ)
  -- `FlatDFG.exec` validates inputs before node execution and validates
  -- outputs only on success.  Replace the first phase with hInitial and the
  -- node phase with hSimulation; then final validation is discharged using
  -- the fact that a successful program environment has the declared output
  -- context shape/types.
  unfold FlatDFG.exec
  rw [hInitial]
  rw [hSimulation]
  -- The simulation has already equated node execution with the mapped
  -- program result.  Split on that result because graph final validation is
  -- performed only for successful runtimes.
  cases hProgram : Program.exec S g ρ with
  | error e =>
      simp [Except.map]
  | ok finalEnv =>
      have hValid :
          G.validateFinal (RuntimeEnv.toGraphRuntime finalEnv) = .ok () :=
        FlatDFG.validateFinal_toGraphRuntime
          G Δ finalEnv hGTypes
      simp [hValid, Except.map]


end DFG
