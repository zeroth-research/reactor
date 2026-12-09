# (S)DCPN Interface Design for Parameterized Verification

We describe an interface for constructing various flavors of (stochastic)
(dynamically-)coloured Petri nets. Its **goals** are to

1. translate Petri nets with **bounded token pools** into reactive modules for verification, as a prerequisite for
2. **parameterized verification** of inductive invariants via **small model theorems** (ideally, one theorem per flavor), which establish the token bounds sufficient for verification.

#### Non-goals

1. Immediately produce a frontend for every (future) (S)DCPN use case inside `reactor` (e.g., simulation, plots, ...).
1. Exact (S)DCPN semantics where they cannot be modeled in reactive modules; in particular the (S)DCPN transition firing rules R0-R4.
1. A final, fixed user-facing frontend for SDCPNs -- iterations on this are fine.


## Authoring

Places and transitions are Python specifications that compile down to reactive modules.  
Reuse (e.g., of shared color schemas) is possible via subclassing (inherts declarations and methods).  
The optional `@obj` helper instantiates the declaration and binds its name to the resulting object:

```python
from reactor import Int, LIA, Module, Var
from reactor.dcpn import (
    Place, ImmediateTransition, GuardedTransition, DCPN, obj,
)


@obj    # <- instantiate `Work` as singleton object `Work`
class Work(Place):
    progress = Var(Int([1, 1])) # <- controlled variable

    def update(self, progress): # <- updates, as for reactive modules
        return progress + 1


@obj
class Finished(Place):  # <- uncolored place
    pass


@obj
class Source(ImmediateTransition):
    inputs = ()
    outputs = (Work,)

    def produce(self):      # <- transition output
        # initialize one `Work`-colored token
        return (Work.Color(progress=0),)
                    # ^- `dataclass`-like interface synthesized by `Place`


@obj
class Complete(GuardedTransition):
    inputs = (Work,)
    outputs = (Finished,)

    def guard(self, token):
        return token.progress >= 3

    def produce(self, token):
        return (Finished.Color(),)


net = DCPN(
    theory=LIA,
    places=(Work, Finished),
    transitions=(Source, Complete),
)

# parameterized verification mock
for size in net.small_model_sizes():
    tokens, controller = net.to_modules(token_capacity=size)
    system = Module(*tokens, controller)
    verify(system)
```

`small_model_sizes()` returns the sizes sufficient for parameterized
verification under the applicable small-model theorem.

### Places and colours

#### Colour declarations

Controlled variables are declared as direct class-level `Var`s.

A small `__init_subclass__` hook collects declarations in definition order, and derives:

- An internal ordered `ctrl` tuple for positional method arguments/results.
- A frozen `Color` dataclass with the declared field names and no implicit
  defaults.

These are templates: compilation allocates fresh state for each token instance.
LIA accepts integer/Boolean colours; LRA accepts real/Boolean colours.

#### Discrete updates and flows

Conventions follow reactive modules:
- `update(*colours, *extl)` describes local discrete evolution while resident. Omission stutters the state.
- `flow(*colours, *extl)` describes dynamics; omission means zero flow.
-  Return values follow `ctrl` order.

Note that there is no `Place.init`: transitions supply produced tokens/colours.

#### External variables

External variables are constructor inputs. For example, a place moving at two
units per unit of external time:

```python
from reactor import LRA, Real
from reactor.sugar import d


t = Var(Real([1, 1]))


@obj(extl=(t,))
class Moving(Place):
    position = Var(Real([1, 1]))

    def flow(self, position, t):
        return 2 * d(t)
```

Use this place in a `DCPN(theory=LRA, ...)`; a source transition can supply `Moving.Color(position=...)`.

### Transitions

Connections are ordered lists of place objects. Our priority is to implement input/output arcs:

| Attribute    | Meaning                                     |
| ------------ | ------------------------------------------- |
| `inputs`     | Select and consume one token per occurrence |
| `outputs`    | Produce exactly one token per occurrence    |

and support the three flavors of SDCPN transitions:

| Transition class       | Required methods    |
| ---------------------- | ------------------- |
| `ImmediateTransition`  | `produce` if outputs are declared |
| `GuardedTransition`    | `guard`; `produce` if outputs are declared |
| `StochasticTransition` | `rate`; `produce` if outputs are declared |

`guard`, `produce`, and `rate` receive one generated `Color` record per selected
input token after `self`. Consumed-token records come first, in `inputs` order,
followed by enabling-token records in `enabling` order. Inhibiting places
contribute no arguments.

For example, `inputs = (Work, Work)` selects two distinct tokens, passed as
`token_a` and `token_b` to `guard(self, token_a, token_b)` (and likewise to
`produce` or `rate`).

#### Token production

`produce` is required only when `outputs` is nonempty. Without output places,
it may be omitted; if defined, it must return an empty tuple.

`produce` returns a tuple aligned with `outputs`. Each entry must be the
destination place's `Color` record and produces exactly one token. `None` entries
are not allowed. The empty record `Place.Color()` produces an uncoloured token.
Transitions with `outputs = ()` produce no tokens.

#### Enabling and inhibiting arcs

Enabling/inhibiting arcs are second priority:

| Attribute    | Meaning                               |
| ------------ | ------------------------------------- |
| `enabling`   | Select/read without consuming         |
| `inhibiting` | Require the listed places to be empty |

### Theories

We parameterize each net by the colour theory, and pursue implementation in this order:
1. LIA with discrete updates first, then
2. LRA with continuous flows.

### The `@obj` helper

We only write classes for grouping methods in their bodies (and occasional reuse), but
in principle we want all classes to be instantiated as singletons. The `@obj` helper:
- calls the class constructor, and binds the object to the class name
- does not enforce singleton identity
- does not compile anything
-  `@obj(extl=(...))` forwards constructor keywords
- explicit instantiation remains supported

## Translation to Reactive Modules

`DCPN` describes the net for an arbitrary number of tokens.
`to_modules(token_capacity=N)` lowers the net to a `DCPNReactiveModules` named
tuple of **N token modules** (`tokens`) and one **transition controller**
(`controller`); their composition is closed. `to_token_modules(token_capacity=N)`
returns only the (open) token modules.

### Tokens and colours

Each token module owns its place as a discrete mode and a separate colour vector
for every place:

```text
(place ∈ {⊥, P₁, …, Pₙ}, P₁.colours, …, Pₙ.colours)
```

where `⊥` is a special place indicating that the token is absent.

The initial marking is passed per slot as `initial_marking=(...)` to `to_modules` /
`to_token_modules`: `None` for an absent token, or `(place, {field: value})`
for a token residing in `place`, e.g.

```python
net.to_modules(token_capacity=3, initial_marking=[(Work, {"progress": 0}), None])
```

Thus,

- Initialize each slot from the initial marking; slots beyond it start at `⊥`.
  Omitted colour fields, and the colour vectors of all other places, start zeroed.
- `update`/`flow` dispatch by the token's resident place; inactive places have stuttering / zero flow behavior.
- Transition events remove or produce tokens. Transitions take precedence over resident updates *globally*:
  in a round where any transition is enabled, no token runs `update` (participants jump, all others stutter).

### Transitions

A single `TransitionControllerModule` reads the latched token state and
controls the firing via the following variables: a shared `transition_round`
bit, and per-token an `in_transition` bit with `new_place`/`new_colors`
payloads. Both bits are level flags rather than reactive-module events
(toggles), so the controller assigns them in every round. Only the token
modules write token state.

We follow the simplified semantics of Petrinaut's event-driven simulator: each
round performs either a single transition firing or a single `update` step,
never both. Firings are processed (in superdense time) one at a time, guards
are re-evaluated after each firing, and time (`update`) advances only when no
transition is enabled. Per round:

1. **Transitions first (urgency).** Guards and `produce` read the latched colours.
   If some transition is enabled, no token runs `update`; if moreover some
   candidate can fire, exactly one fires.
2. **At most one firing.** Candidates are (transition, binding) pairs, where a binding
   is an ordered tuple of distinct slots `(s_1, …, s_k)` residing in `inputs`, in order.
   They are ordered by transition definition order, then lexicographically by slot; the
   first enabled candidate that can fire, fires. (Nondeterministic choice is future work.)
3. **Slot allocation.** With outputs `o_1, …, o_m`, output `o_j` with `j ≤ k` reuses
   slot `s_j`; extra outputs `o_j` with `k < j ≤ m` take the lowest absent slots, in order;
   consumed slots `s_j` with `m < j ≤ k` become absent.
4. **Overflow.** An enabled candidate without enough absent slots for its extra outputs
   cannot fire (later candidates are considered) and sets the sticky `overflow` flag.
   If no enabled candidate can fire, the round stutters: time does not advance,
   since the blocked transitions are still enabled.
   Verification should check `¬overflow` alongside the property of interest.

Each firing is atomic: tokens await the controller's next-state outputs, while
the controller reads only latched token state. Transitions may stay enabled
forever (Zeno behaviour); this is a property of the net and is not detected.

## Inductive invariants in EPR

The bounded translation to reactive modules fixes a token capacity. To verify a
net for **any number of tokens**, `to_epr` encodes it in a decidable fragment of
first-order logic (many-sorted, stratified EPR with linear integer arithmetic on
the leaves), and checks candidate inductive invariants with Z3:

- tokens are the elements of an uninterpreted sort `token`
- places form an enumerated sort `place`, with an extra `absent` place,
- a token's place is a function `at : token -> place`, and each colour field of a
  place is a function from tokens to `Int` or `Bool`.

For example, `Start` turns an `Idle` token into a `Job` with progress 0, time
advances every `Job`'s progress, and `Finish` turns a `Job` with progress at
least 3 into a `Done` token and returns the `Idle` token:

```python
import z3
from reactor import Int, LIA, Var
from reactor.dcpn import DCPN, GuardedTransition, ImmediateTransition, Place, obj


@obj
class Idle(Place):
    pass


@obj
class Job(Place):
    progress = Var(Int([1, 1]))

    def update(self, progress):
        return (progress + 1,)


@obj
class Done(Place):
    pass


@obj
class Start(ImmediateTransition):
    inputs = (Idle,)
    outputs = (Job,)

    def produce(self, idle):
        return (Job.Color(progress=0),)


@obj
class Finish(GuardedTransition):
    inputs = (Job,)
    outputs = (Done, Idle)

    def guard(self, job):
        return job.progress >= 3

    def produce(self, job):
        return (Done.Color(), Idle.Color())


net = DCPN(theory=LIA, places=(Idle, Job, Done), transitions=(Start, Finish))
system = net.to_epr(initial=((Idle, {}),))   # <- one `Idle` token


def inv(v):                                    # <- every `Job` has progress in [0, 3]
    t = z3.Const("t", v.token_sort)
    progress = v.color_functions[Job].progress
    return z3.ForAll(t, z3.Implies(v.at(t) == v.place_const[Job],
                                   z3.And(0 <= progress(t), progress(t) <= 3)))


assert system.check_inductive(inv) is None     # <- inductive: no counterexample
```

### Invariants and initial states

Invariants (and safety properties) are Python callables that take a **state
vocabulary** `v` and return a Z3 Boolean. `check_inductive` applies them to the
pre- and the post-state vocabulary, so priming needs no substitution. A
vocabulary provides:

| Symbol                         | Meaning                                              |
| ------------------------------ | ---------------------------------------------------- |
| `v.token_sort`                 | the sort of tokens, to quantify over                 |
| `v.place_const[P]`             | the place `P`; `v.place_const[None]` is `absent`     |
| `v.at(t)`                      | the place of token `t`                               |
| `v.color_functions[P].x(t)`    | colour `x` of token `t` in `P` (meaningful *only* if `v.at(t) == v.place_const[P]`) |
| `v.extl[var]`                  | the external input `var`                             |

Matrix-valued colours or inputs are numpy arrays with one function or constant
per element. Invariants should only constrain present tokens.

The `initial` state is either a concrete marking, with one entry `(place,
{field: value})` per token, or a callable over the pre-state vocabulary for
parameterized initial states, e.g. "any number of `Job` tokens, all with
progress 0".

### Counterexamples

`check_inductive(inv, safe=None)` checks initiation (`Init -> Inv`), consecution
(`Inv and TR -> Inv'`) and, if given, safety (`Inv -> Safe`). It returns `None`
if all checks pass, and otherwise a `Counterexample` for the first failing
check with fields:

- `check`: `"initiation"`, `"consecution"` or `"safety"`,
- `firing`: for consecution, the transition's firing that leaves the invariant,
  or `None` for the time step,
- `pre`, `post`: the states before and after the step, mapping each present
  token to its place and colours, and
- `inputs`, `outputs`: the tokens the firing consumes and produces.

### Semantics and restrictions

The encoding follows the bounded translation, except that

- the choice among enabled transitions and bindings is **nondeterministic**,
  rather than by definition and slot order,
- produced tokens are always **fresh** tokens, rather than reused input slots,
- it supports an aribtrary number of tokens, thus  there is no `overflow`.

To stay decidable, invariants must not quantify over places or integers, and must
not nest an existential token quantifier under a universal one (e.g. "every `Job`
has some `Idle` token"). `check_inductive` rejects such invariants with a
`FragmentError` before calling Z3.

## Implementation

We pursue implementation in stages:

1. **LIA:** discrete `update`, immediate/guarded transitions, bounded translation. Reject unsupported concepts.
2. **LRA:** add real colours and continuous `flow` alongside `update`.
3. **Stochastic transitions:** add stochastic transitions in addition to immediate and guarded transitions.
4. **Enabling/inhibiting arcs:** read-only bindings and empty-place tests -- largely additions to the transition translation.
