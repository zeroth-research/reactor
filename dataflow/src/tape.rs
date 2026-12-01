//! A [`Tape`] is a program `dom → cod` between sums of products of sorts. It
//! computes with opaque operations, and branches both on data
//! (`if x < y`) and on chance (a sampled boolean).
//!
//! A tape is a handful of `Vec`s of plain data, indexed by `u32`s, with no
//! `Box` and no recursive type. It is immutable once built. Tapes are put
//! together from combinators with a [`Builder`] (see
//! [Building tapes](#building-tapes)), written part by part with a
//! [`TapeWriter`] (see [Writing tapes](#writing-tapes)), or written by hand
//! as [`TapeParts`].
//!
//! # Blocks, entries and outputs
//!
//! A tape is made of [`Block`]s. Each block has **parameters**, the values
//! it starts from, and two parts:
//!
//! - a **string diagram**: the [`Node`]s that compute, from the block's
//!   parameters, every value any path of the block needs;
//! - a **routing DAG**: the [`Route`]s that choose a path through the block.
//!   A split ([`RouteKind::Split`]) divides the path in two on a boolean
//!   computed by the diagram, as the `case` primitive does. An end
//!   ([`RouteKind::End`]) leaves the block with some values: either out of
//!   the tape, at an output summand ([`Target::Output`]), or into another
//!   block, whose parameters they become ([`Target::Block`]): a **jump**.
//!
//! The entry block of summand `j` of the domain has parameters `Uⱼ`: the
//! domain is not stored, it is the parameters of the entries. A run on `Uⱼ`
//! starts there, may jump through other blocks, and ends by choosing an
//! **output** `i`, that is, an output summand `Vᵢ`, and the values to put
//! there. Several paths, from one entry or from several, may end in the same
//! output, or jump to the same block, carrying different values: this is
//! how tapes *join*. A jump only goes to a block stored before its own, so a
//! run passes through each block at most once. Several entries may share a
//! block, and a block may be reached from no entry.
//!
//! # String diagrams
//!
//! The nodes of a block form a **string diagram** from the block's
//! parameters to the values its routes read. Its **strings** are the
//! values ([`Value`]), and its **boxes** are the nodes: a node applies one
//! operation to some strings and produces `n_outs` new strings. Values are
//! numbered *per block*, by position:
//!
//! - `v0 … v(k-1)` are the block's parameters;
//! - then come the outputs of the block's nodes, in node order.
//!
//! A node's arguments are always values defined *before* it, so the
//! diagram is acyclic by construction. Strings may be copied and
//! discarded, and there are no boxes for the structure of strings: copying
//! a value is using it more than once, discarding it is never using it,
//! and swapping or passing it through is referring to it at a different
//! position in an argument list or in an end node.
//!
//! The operations are opaque: the tape knows only their boundary, whether
//! they are deterministic, and *which* sort is the boolean one, since splits
//! read it (the [`Operation`] trait). The operations on booleans are as
//! opaque as any other.
//!
//! Operations are **total**, sampling included, so every node of a block
//! can be computed whatever path the run takes, and a node nobody uses can
//! be dropped. This is what lets the values of all branches live in one
//! shared diagram.
//!
//! # Routing DAGs
//!
//! The routes of a block form a DAG, with the root last and children
//! stored before their parents:
//!
//! - [`RouteKind::Split`] reads a boolean value, its *condition*, and
//!   continues with its `hi` child if the condition is true, with its `lo`
//!   child if it is false. The condition can be any value of the boolean
//!   sort: a parameter, or the output of any operation, including the
//!   theory's own `and` or `or`.
//! - [`RouteKind::End`] ends a path through the block: it names a target and
//!   lists the values that go there, one per sort of the output summand
//!   `Vᵢ`, or one per parameter of the block it jumps to.
//!
//! A route may have several parents, so a sub-DAG reached in several ways
//! is stored once. Routes are not shared *across* blocks, because values
//! are numbered per block: `v0` in one block and `v0` in another are
//! different values. Blocks share code through jumps instead.
//!
//! # Draws and binders
//!
//! Some operations are not deterministic, for instance sampling a
//! distribution (`sample : D → B`, where the distribution is itself a value
//! of some opaque sort `D`). A node of such an operation is a *draw*
//! ([`Node::is_draw`]): two draws of the same operation on the same
//! arguments are two independent samples.
//!
//! A draw is made where a route of its block **binds** it: every route
//! lists, in its binders, the draws made when a run reaches it, before
//! testing or leaving. A draw must be made on every path before its value
//! is used, and at most once on each path. Routes on exclusive paths may
//! bind the same node: it is one draw, made on whichever path is taken. A
//! draw belongs to its block, and a run passes through a block at most
//! once, so it is made at most once per run.
//!
//! # Memory layout
//!
//! Every variable-length list (a block's parameters, nodes and routes, a
//! node's arguments, a route's binders and values) lives in one shared array
//! per kind of list, the lists of consecutive owners one after the other.
//! Each owner only stores where its list ends: its list starts where the
//! list of the owner before it ends, or at `0` for the first owner. This is
//! the compressed-sparse-row pattern, and it makes the lists contiguous by
//! construction. [`TapeParts`] gives each list as a range of its array
//! ([`TapeParts::args_of`] and the like). The indices ([`Value`],
//! [`InputId`], [`OutputId`], [`NodeId`], [`RouteId`], [`BlockId`]) are
//! `u32` newtypes:
//!
//! | array     | element      | indexed by   | lists ending at          |
//! |-----------|--------------|--------------|--------------------------|
//! | `entries` | [`BlockId`]  | [`InputId`]  | —                        |
//! | `blocks`  | [`Block`]    | [`BlockId`]  | —                        |
//! | `params`  | `O::Gen`     | —            | [`Block::params_end`]    |
//! | `nodes`   | [`Node`]     | [`NodeId`]   | [`Block::nodes_end`]     |
//! | `args`    | [`Value`]    | —            | [`Node::args_end`]       |
//! | `routes`  | [`Route`]    | [`RouteId`]  | [`Block::routes_end`]    |
//! | `bound`   | [`NodeId`]   | —            | [`Route::binds_end`]     |
//! | `outs`    | [`Value`]    | —            | [`Route::outs_end`]      |
//!
//! The codomain is stored as it is, a [`Poly`](base::poly::Poly), indexed by
//! [`OutputId`].
//!
//! Node, route and block ids are global (indices into `nodes`, `routes`
//! and `blocks`), while values are local to a block. Indices always point
//! *backwards*: a node's arguments are defined before it, a route's
//! children come before it, and a jump goes to an earlier block.
//!
//! This is the order in which a tape is written. The arrays are only
//! appended to, and each element refers only to elements already stored,
//! so a tape is built without placeholders to patch later, and a cycle
//! cannot be written down at all. A block is written bottom-up: its nodes
//! in dependency order, then its routes from the end nodes up, so its root
//! comes last. A block that jumps to another is written after it.
//!
//! A run, on the other hand, follows routes and jumps from the back of the
//! arrays to the front. It starts at an entry block's root, its last
//! route, moves to earlier routes, and jumps to earlier blocks. Only the
//! nodes are read in storage order: every value is defined before it is
//! used, so the values of a block can be computed in one forward pass over
//! its nodes. Likewise, checking a block is one forward pass over its nodes
//! and one backward pass over its routes, from the root down.
//!
//! # Reading a tape
//!
//! The arrays can be read directly, through [`Tape::as_parts`]. The views
//! ([`BlockRef`], [`NodeRef`], [`RouteRef`]), from [`Tape::entry`],
//! [`Tape::block`] and the like, give each part in its context instead: a
//! node with the values it defines, a route with its children, and each
//! with its boundary. A node acts on strings, so its boundary is a product
//! on each side. A block or a route reads the block's parameters and may
//! end in any output summand, unless it is an end node that leaves the tape.
//!
//! # Well-formedness
//!
//! [`Tape::new`] checks that the arrays describe a tape at all, that is,
//! one that can be run: indices in bounds and pointing backwards, sorts
//! matching the boundaries, conditions being booleans, and every draw made
//! exactly once before it is used, on every path. The conditions are listed
//! on [`Tape::new`].
//!
//! # Building tapes
//!
//! A [`Builder`] owns *drafts*, tapes under construction, referred to by
//! [`Draft`] handles. Its combinators each record a new draft:
//!
//! | combinator | type | |
//! |---|---|---|
//! | [`lift(op)`](Builder::lift) | `M → N` | one operation |
//! | [`case(m)`](Builder::case) | `m ⊗ B → m ⊕ m` | split on a boolean |
//! | [`copy(m)`](Builder::copy) | `m → m ⊗ m` | |
//! | [`discard(m)`](Builder::discard) | `m → I` | |
//! | [`cross(a, b)`](Builder::cross) | `a ⊗ b → b ⊗ a` | |
//! | [`wiring(m, outputs)`](Builder::wiring) | `m → N` | any mix of the three above: output `k` carries input `outputs[k]` |
//! | [`id(p)`](Builder::id) | `p → p` | |
//! | [`swap(p, q)`](Builder::swap) | `p ⊕ q → q ⊕ p` | |
//! | [`merge(p)`](Builder::merge) | `p ⊕ p → p` | join tapes |
//! | [`initial(p)`](Builder::initial) | `0 → p` | with `sum`, the injections |
//! | [`sum(t, s)`](Builder::sum) | `t ⊕ s` | |
//! | [`tensor(t, s)`](Builder::tensor) | `t ⊗ s` | side by side, distributed with the left factor major |
//! | [`whisker(l, t, r)`](Builder::whisker) | `l ⊗ t ⊗ r` | strings alongside a tape |
//! | [`compose(t, s)`](Builder::compose) | `t ; s` | |
//! | [`seq(drafts)`](Builder::seq) | `d₀ ; d₁ ; …` | compositions in a row |
//! | [`import(tape)`](Builder::import) | the tape's | an existing [`Tape`] |
//!
//! A draft only records its combinator and the drafts it was applied to,
//! so building takes linear time. [`Builder::build`] turns a draft into a
//! [`Tape`], and leaves it usable to build on.
//!
//! # Writing tapes
//!
//! A [`TapeWriter`] writes a tape front to back, in storage order: block
//! after block, and in each block its nodes, then its routes, children
//! before parents. Since every reference points backwards, each part only
//! refers to parts already written, whose ids the writer returned. The
//! writer keeps the list ends and the numbering of values, and checks each
//! part as it is written; [`TapeWriter::finish`] checks the paths.
//!
//! This is also how a tape is rewritten: copied block by block into a
//! writer, with a map from its values and blocks to the new ones.
//! [`Tape::map_ops`] is the simplest such copy.
//!
//! # Translation
//!
//! [`Builder::build`] translates a draft directly, combinator by
//! combinator:
//!
//! - every primitive (`lift`, `case`, a wiring, and the routings `id`,
//!   `swap` and `merge`) is one block per summand of its domain, whose root
//!   ends in the summands of its codomain. A `lift` binds its node at the
//!   root if it is a draw;
//! - `t ⊕ s` puts the blocks of `t` and of `s` side by side: the entries of
//!   `t`, then those of `s`;
//! - `t ; s` makes every end of `t` to output `i` jump to the entry block
//!   `i` of `s`. So every path through `t` joins in `s`, which is
//!   translated once;
//! - `t ⊗ s` runs `t`, then `s`. The strings of the other factor run
//!   alongside each: every block of `t` has the inputs of `s` as extra
//!   parameters, and passes them on at every end, and so does every block
//!   of `s` with the outputs of `t`. Since the strings alongside differ
//!   from one summand to the next, `t` is translated once for each summand
//!   of the domain of `s`, and `s` once for each summand of the codomain of
//!   `t`;
//! - an imported tape is copied block by block, with the strings alongside
//!   around the parameters of every block. Its jumps go to the copies, and
//!   its ends to output `i` go wherever output `i` of the draft goes.
//!
//! The tape is not simplified in any way: every primitive is a block of its
//! own, and every composition a jump. Routings give blocks that only pass
//! their values on, and an entry block of `s` that no end of `t` reaches is
//! kept, unreachable. Each draft is translated once for each place it is
//! used in, so the size of the tape is linear in the size of the draft,
//! counted as a tree (a draft used twice counts twice), times the number
//! of summands that tensor products distribute over.
//!
//! The translation keeps the drafts still to translate in a work list, not
//! on the call stack, so that long chains of combinators do not overflow
//! it. It lives only while the translation runs, and holds, for each level
//! of nesting of the draft, the parts at that level still to translate: at
//! most one for a sum or a composition, and for a tensor product `t ⊗ s`
//! at most one copy of `t` per summand of the domain of `s`, and one copy
//! of `s` per summand of the codomain of `t`.
//!
//! The translated tape is well formed by construction: the drafts are well
//! typed, imported tapes were checked when they were made, and every jump
//! goes to a block already emitted. So the translation does not run the
//! check of [`Tape::new`] again, except in debug builds.
//!
//! # Compaction
//!
//! [`Tape::compact`] rewrites a tape into one with the same meaning and no
//! more nodes, routes or blocks, by applying [`Rule`]s until they change
//! nothing. [`Tape::compact_with`] does the same with a selection of rules,
//! a [`Rules`] set, and [`Tape::compact_step`] makes a single pass, so that
//! selections can be applied in turn. The rules are:
//!
//! | rule | rewrite |
//! |---|---|
//! | [`PruneBlocks`](Rule::PruneBlocks) | drop the blocks that no entry reaches |
//! | [`PruneNodes`](Rule::PruneNodes) | drop the nodes no route reads, directly or through other nodes, and the binders of the draws among them |
//! | [`ShareNodes`](Rule::ShareNodes) | keep one deterministic node per operation and arguments in a block |
//! | [`ShareRoutes`](Rule::ShareRoutes) | keep one route per kind, binders and values in a block |
//! | [`ShareBlocks`](Rule::ShareBlocks) | keep one block per parameters, nodes and routes |
//! | [`CollapseSplits`](Rule::CollapseSplits) | replace a split whose children are one route by that route, unless it binds a draw (with `PruneNodes`, a draw its child reads) |
//! | [`DropParams`](Rule::DropParams) | drop the parameters a block reads nowhere, and the values jumps carry for them, except on entry blocks |
//! | [`Forward`](Rule::Forward) | send a jump to a block with no node and a single end where that end goes, and drop the block, except entry blocks |
//! | [`Inline`](Rule::Inline) | splice a block that a single route jumps to into the block of that route, except entry blocks |
//!
//! Dropping a draw that nothing reads keeps the meaning because operations
//! are total, and so does inlining, which computes the nodes of the
//! spliced block on every path of its new block. Draws are never shared:
//! two draws of one distribution are two independent samples. A split
//! that binds a draw is kept even when both its children are one route,
//! if that route may read the draw. With pruning, a route keeps only the
//! binders of draws that it or a route below it reads, so a split whose
//! condition is the only reader of a draw goes with the draw.
//!
//! The parameters of an entry block are a summand of the domain, so they
//! stay even when nothing reads them, and an entry block stays even when it
//! only passes its values on. Forwarding removes the blocks that routings
//! such as `id`, `swap` and `merge` translate to. A block it forwards
//! through may copy values, so the jumps to it may carry more values than
//! before: forwarding never adds nodes, routes or blocks, but may lengthen
//! the lists of values of ends.
//!
//! The rules reach further together than apart: a split has one child only
//! once its two children are shared, two blocks are equal only once the
//! blocks they jump to are shared, and a block reads fewer parameters once
//! the blocks it jumps to drop theirs and the nodes that computed them are
//! pruned. A pass applies them bottom-up, so that a single pass finds every
//! rewrite that they lead to, including chains of blocks to forward. For
//! instance, `case ; (f ⊕ f) ; merge` becomes, with every rule, a block that
//! jumps to a single copy of `f`, ignoring the boolean.
//!
//! Inlining is the exception: it counts the routes that jump to each block
//! before the other rules run, so they may leave a block that a single
//! route jumps to, for a later pass. It also competes with sharing: in
//! `((f ; s) ⊕ (g ; s)) ; merge`, each copy of `s` has a single route that
//! jumps to it, and could be spliced, or the two could be shared. So
//! [`Tape::compact`] shares first: it runs passes without inlining until
//! they change nothing, then a pass with every rule, and so on, so that
//! inlining only takes blocks equal to no other. That tape then compacts
//! to the same tape as `(f ⊕ g) ; merge ; s`. A chain of blocks, each
//! jumped to by the one before only, as in `f ; g ; h`, becomes a single
//! block.
//!
//! Every pass writes its output in the **canonical numbering**, whatever its
//! rules:
//!
//! - blocks in depth-first post-order from the entries, in order: a block
//!   comes right after the blocks it jumps to, which are visited in the
//!   order of the routes that jump to them;
//! - in each block, routes in depth-first post-order from the root, with
//!   `hi` before `lo`, so that the root is last;
//! - nodes in the order they are first read: by the values of an end, in
//!   order, or by the condition of a split, after its children, and by a
//!   node, after the nodes it reads. A draw that is only bound is numbered
//!   at the route that binds it;
//! - the binders of each route, sorted by node.
//!
//! What no traversal reaches, when it is kept, comes after the rest, in
//! storage order: blocks after the blocks the entries reach, and nodes after
//! the nodes the routes read. With both pruning rules, the numbering
//! depends only on the structure of the tape, not on its storage order:
//! two tapes that differ only in storage order compact to the same arrays.
//! Every pass leaves a canonically numbered tape unchanged unless one of
//! its rules rewrites something, so a pass with no rule ([`Rules::NONE`])
//! changes a tape only to renumber it.
//!
//! So compaction terminates. Each rule that rewrites something removes a
//! block, a route, a node or a parameter, and adds none: pruning removes
//! what it prunes, sharing the copies, collapsing the split, and dropping
//! parameters the parameters. Forwarding removes the block it takes, with
//! its parameters and its single route, and retargets the jumps to it.
//! Inlining removes the block it takes, with its parameters, and the route
//! that jumped to it, whose place the root of the block takes. Only the
//! values that ends carry may grow. So the **size** of a
//! tape, its number of blocks, routes, nodes and parameters, decreases with
//! every pass that changes a canonically numbered tape.
//! [`Tape::compact_with`] makes at most two passes more than the size of
//! its input, and [`Tape::compact`] at most one pass with every rule more
//! than that size. Debug builds check that the size decreases.
//!
//! A tape is **compact** when [`Tape::compact`] leaves it unchanged, that
//! is, when:
//!
//! - an entry reaches every block, and a route reads every node, directly
//!   or through other nodes;
//! - every route binds only draws that it or a route below it reads;
//! - no two deterministic nodes of a block have the same operation and
//!   arguments, no two routes of a block the same kind, binders and values,
//!   and no two blocks the same parameters, nodes and routes;
//! - no split that binds no draw has the same two children;
//! - every block but the entries reads all its parameters;
//! - no route jumps to a block but an entry with no node and a single
//!   route;
//! - no block but the entries has a single route jumping to it;
//! - the tape is numbered canonically.
//!
//! Drafts related by these laws build tapes that compact to equal tapes,
//! through the rules listed:
//!
//! | law | rules |
//! |---|---|
//! | associativity of `;`, units and associativity of `⊕`, units of `⊗` | none: the canonical numbering |
//! | associativity of `⊗` | `PruneBlocks` |
//! | `id ; t = t = t ; id` | `Forward` |
//! | `swap ; swap = id` | `Forward` or `Inline` |
//! | `f ; copy = copy ; (f ⊗ f)`, for `f` with deterministic operations and no split | `ShareNodes`, `Inline` |
//! | `f ; discard = discard`, for the same `f` | `PruneNodes` |
//! | `(t ⊗ id) ; (id ⊗ s) = t ⊗ s = (id ⊗ s) ; (t ⊗ id)`, for `t` and `s` with no split | `PruneNodes`, `Inline` |
//! | `case ; (f ⊕ f) ; merge = (id ⊗ discard) ; f` | every rule but `Inline` |
//! | `(a ⊕ b) ; merge ; s = ((a ; s) ⊕ (b ; s)) ; merge` | `PruneNodes`, `ShareBlocks` |
//!
//! Compaction does not order splits, so the interchange law does not hold
//! when both factors split: `(case ⊗ id) ; (id ⊗ case)` tests the first
//! boolean first, `(id ⊗ case) ; (case ⊗ id)` the second, and the two
//! compact to distinct tapes of the same meaning.

mod bits;
mod build;
mod check;
mod compact;
mod display;
mod ids;
mod layout;
mod node;
mod route;
mod translate;
mod view;
mod write;

pub use build::{Builder, Draft};
pub use compact::{Rule, Rules};
pub use ids::{BlockId, InputId, NodeId, OutputId, RouteId, Value};
pub use layout::{Block, Tape, TapeParts};
pub use node::{Node, Operation};
pub use route::{Route, RouteKind, Target};
pub use view::{BlockRef, NodeRef, RouteRef};
pub use write::{BlockWriter, NodeOuts, TapeWriter};
