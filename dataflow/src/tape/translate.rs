//! The translation of a draft into a tape.
//!
//! Every primitive draft emits whole blocks, one for each summand of its
//! domain, and composite drafts emit no block of their own: they only say
//! where the ends of their parts go. Where a part continues in another one,
//! its ends jump to the entry blocks of the other.
//!
//! The translation runs *tasks* from a stack, with no recursion. A task
//! translates one draft, given its **exits**, where each of its output
//! summands goes, and the **slots** of its entries, which it fills with the
//! blocks it emits for them. An exit is an output summand of the tape, or a
//! slot. In `t ; s`, the entries of `s` get new slots, which are the exits
//! of `t`. The task of `s` is pushed after that of `t`, so it runs first,
//! with every task it pushes in turn: the slots are filled before any end
//! of `t` is emitted. So a jump always goes to a block emitted, and stored,
//! before its own.

use super::build::{Builder, Expr};
use super::write::{BlockWriter, NodeOuts, TapeWriter};
use super::{BlockId, NodeId, Operation, OutputId, RouteId, RouteKind, Tape, Target, Value};

/// Where an output summand of a draft goes.
#[derive(Clone, Copy)]
enum Exit {
    /// Out of the tape, in this output summand.
    Output(u32),
    /// Into the block that fills this slot.
    Slot(u32),
}

/// Where `exit` goes, given the blocks of the slots, as the target of an
/// end node.
fn target(slots: &[Option<BlockId>], exit: Exit) -> Target {
    match exit {
        Exit::Output(i) => Target::Output(OutputId(i)),
        Exit::Slot(s) => {
            Target::Block(slots[s as usize].expect("a slot is filled before an end jumps to it"))
        }
    }
}

/// Translate draft `draft` with the strings `left` and `right` alongside
/// it, ending output summand `k` at `exits[k]`, and fill `entries[j]` with
/// the block of summand `j` of its domain.
///
/// A block emitted for a summand `U` of the domain has the parameters
/// `left ⊗ U ⊗ right`, and each of its ends carries the parameters of
/// `left`, its own values, then the parameters of `right`. The values
/// alongside are positional, so a task only needs their sorts.
struct Task<G> {
    draft: u32,
    left: Vec<G>,
    right: Vec<G>,
    exits: Vec<Exit>,
    entries: Vec<u32>,
}

/// The translation of one draft into a tape.
struct Translation<'a, O: Operation> {
    builder: &'a Builder<O>,
    writer: TapeWriter<O>,
    /// The block of each slot, once it is emitted.
    slots: Vec<Option<BlockId>>,
    tasks: Vec<Task<O::Gen>>,
}

/// The tape of draft `draft` of `builder`.
pub(super) fn translate<O: Operation + Clone>(builder: &Builder<O>, draft: u32) -> Tape<O> {
    let data = builder.draft(draft);
    let mut t = Translation {
        builder,
        // The translation is well formed by construction, so its parts are
        // not checked as they are written.
        writer: TapeWriter::trusted(data.cod.clone()),
        slots: Vec::new(),
        tasks: Vec::new(),
    };
    // The whole draft is the first task. Its entries fill fresh slots, which
    // become the entries of the tape, and its outputs leave the tape.
    let entries = t.new_slots(data.dom.len());
    let exits = (0..data.cod.len() as u32).map(Exit::Output).collect();
    t.tasks.push(Task {
        draft,
        left: Vec::new(),
        right: Vec::new(),
        exits,
        entries: entries.clone(),
    });
    // Tasks run last in, first out. A task of a primitive emits its blocks; a
    // task of a composite draft emits nothing and pushes a task for each of its
    // parts. So the loop ends once every primitive of the draft, counted as a
    // tree, has emitted its blocks.
    while let Some(task) = t.tasks.pop() {
        t.run(task);
    }
    // Every task fills all of its entry slots, with its own blocks or through
    // the tasks of its parts, so the entries of the tape are all known now.
    for &s in &entries {
        let b = t.slots[s as usize].expect("every entry of a draft is emitted");
        t.writer.entry(b).expect("an entry is emitted");
    }
    t.writer.finish().expect("a translation is well formed")
}

impl<'a, O: Operation + Clone> Translation<'a, O> {
    /// `n` new empty slots.
    fn new_slots(&mut self, n: usize) -> Vec<u32> {
        let first = self.slots.len();
        let end = u32::try_from(first + n).expect("at most u32::MAX slots");
        self.slots.resize(end as usize, None);
        (first as u32..end).collect()
    }

    fn run(&mut self, task: Task<O::Gen>) {
        let builder = self.builder;
        let data = builder.draft(task.draft);
        let summand = |j: usize| data.dom.as_slice()[j].as_slice();
        match &data.expr {
            // One block: a node of `op` on the values of the summand, and an
            // end that carries its outputs on. A draw is bound at that end, the
            // block's only route, so it is made exactly once, and before its
            // outputs are used.
            Expr::Lift(op) => {
                let mut b = self.block(&task, summand(0));
                let args = b.inner(0..summand(0).len());
                let node = b.node(op.clone(), args);
                let outs: Vec<Value> = node.values().collect();
                let binds = if op.is_deterministic() {
                    vec![]
                } else {
                    vec![node.node()]
                };
                b.end(&binds, task.exits[0], &outs);
                b.finish(Some(task.entries[0]));
            }
            // One block with no nodes: its end picks, copies and drops the
            // values of the summand.
            Expr::Wiring(picks) => {
                let mut b = self.block(&task, summand(0));
                let outs: Vec<Value> = picks.iter().map(|&k| b.inner_value(k)).collect();
                b.end(&[], task.exits[0], &outs);
                b.finish(Some(task.entries[0]));
            }
            // One block that splits on the last value of the summand, a
            // boolean, and carries the values before it to output 0 if it is
            // true, to output 1 if it is false. The two ends are emitted before
            // the split, which is the root.
            &Expr::Case(n) => {
                let mut b = self.block(&task, summand(0));
                let values = b.inner(0..n as usize);
                let hi = b.end(&[], task.exits[0], &values);
                let lo = b.end(&[], task.exits[1], &values);
                let cond = b.inner_value(n);
                b.split(&[], cond, hi, lo);
                b.finish(Some(task.entries[0]));
            }
            // One block per summand `j` of the domain, which only carries its
            // values on to output `targets[j]`: `id`, `swap` and `merge` all
            // have this form.
            Expr::Route(targets) => {
                for (j, &target) in targets.iter().enumerate() {
                    let mut b = self.block(&task, summand(j));
                    let values = b.inner(0..summand(j).len());
                    b.end(&[], task.exits[target as usize], &values);
                    b.finish(Some(task.entries[j]));
                }
            }
            // The empty sum has no summands: no entry to fill, and no block.
            Expr::Initial => {}
            // `t ⊕ s` emits no block of its own: `t` takes the first entries
            // and exits, `s` the others. Neither jumps to the other, so the
            // order of the two tasks does not matter.
            &Expr::Sum(t, s) => {
                let nt_dom = builder.draft(t).dom.len();
                let nt_cod = builder.draft(t).cod.len();
                self.tasks.push(Task {
                    draft: t,
                    left: task.left.clone(),
                    right: task.right.clone(),
                    exits: task.exits[..nt_cod].to_vec(),
                    entries: task.entries[..nt_dom].to_vec(),
                });
                self.tasks.push(Task {
                    draft: s,
                    left: task.left,
                    right: task.right,
                    exits: task.exits[nt_cod..].to_vec(),
                    entries: task.entries[nt_dom..].to_vec(),
                });
            }
            // `t ; s` emits no block of its own. The entries of `s` get fresh
            // slots, which are the exits of `t`: an end of `t` to its output
            // `i` jumps to the entry block `i` of `s`. The task of `s` is
            // pushed last, so it runs first, and the entry blocks of `s` are
            // stored before any end of `t` that jumps to them.
            &Expr::Compose(t, s) => {
                let between = self.new_slots(builder.draft(s).dom.len());
                self.tasks.push(Task {
                    draft: t,
                    left: task.left.clone(),
                    right: task.right.clone(),
                    exits: between.iter().map(|&k| Exit::Slot(k)).collect(),
                    entries: task.entries,
                });
                self.tasks.push(Task {
                    draft: s,
                    left: task.left,
                    right: task.right,
                    exits: task.exits,
                    entries: between,
                });
            }
            &Expr::Tensor(t, s) => self.tensor(task, t, s),
            Expr::Import(tape) => self.import(task, tape),
        }
    }

    /// Translates an imported tape: a copy of each of its blocks, in order,
    /// with the strings alongside around its parameters. Its jumps go to
    /// the copies, and its ends to output `i` go to exit `i`.
    fn import(&mut self, task: Task<O::Gen>, tape: &Tape<O>) {
        let parts = self.writer.parts();
        // The copies are appended in the order of the imported tape, so its
        // node, route and block ids only move by the length of the arrays
        // before the copy.
        let node_base = parts.nodes.len() as u32;
        let route_base = parts.routes.len() as u32;
        let block_base = parts.blocks.len() as u32;
        for block in tape.blocks() {
            let mut b = self.block(&task, block.params());
            for node in block.nodes() {
                // `value` moves the imported block's values past the strings
                // alongside.
                let args = node.args().iter().map(|&v| b.value(v)).collect();
                b.node(node.op().clone(), args);
            }
            for route in block.routes() {
                let binds: Vec<NodeId> = route
                    .binds()
                    .iter()
                    .map(|n| NodeId(node_base + n.0))
                    .collect();
                match route.route().kind {
                    RouteKind::Split { cond, hi, lo } => {
                        let cond = b.value(cond);
                        let (hi, lo) = (RouteId(route_base + hi.0), RouteId(route_base + lo.0));
                        b.split(&binds, cond, hi, lo);
                    }
                    RouteKind::End { target } => {
                        let outs: Vec<Value> = route.uses().iter().map(|&v| b.value(v)).collect();
                        // An end to output `i` follows exit `i` of the draft. A
                        // jump goes to the copy of its block, already emitted
                        // since jumps point backwards.
                        match target {
                            Target::Output(i) => b.end(&binds, task.exits[i.index()], &outs),
                            Target::Block(c) => {
                                b.end_to(&binds, Target::Block(BlockId(block_base + c.0)), &outs)
                            }
                        };
                    }
                }
            }
            // The slots are filled below: a block may be the entry of several
            // summands of the import, or of none.
            b.finish(None);
        }
        for (&slot, &e) in task.entries.iter().zip(&tape.as_parts().entries) {
            self.slots[slot as usize] = Some(BlockId(block_base + e.0));
        }
    }

    /// Translates `t ⊗ s`, with `t : A₁ ⊕ … ⊕ Aₙ → B₁ ⊕ … ⊕ Bₗ` and
    /// `s : C₁ ⊕ … ⊕ Cₘ → D₁ ⊕ … ⊕ Dₖ`, as `t` followed by `s`.
    ///
    /// For each output `Bₚ` of `t`, a copy of `s` runs with `Bₚ` on its
    /// left, ending in the outputs `p · k ..` of the product. For each
    /// summand `Cⱼ`, a copy of `t` runs with `Cⱼ` on its right: it fills
    /// the entries `i · m + j` of the product, and its output `p` jumps to
    /// entry `j` of the copy of `s` for `Bₚ`. The copies of `s` are pushed
    /// last, so they are emitted first.
    fn tensor(&mut self, task: Task<O::Gen>, t: u32, s: u32) {
        let (dt, ds) = (self.builder.draft(t), self.builder.draft(s));
        let (n, m) = (dt.dom.len(), ds.dom.len());
        let k = ds.cod.len();
        // `slots[p][j]` is the entry block, at `Cⱼ`, of the copy of `s` for
        // `Bₚ`.
        let slots: Vec<Vec<u32>> = (0..dt.cod.len()).map(|_| self.new_slots(m)).collect();
        // One copy of `t` per summand `Cⱼ`, with `Cⱼ` on its right. Its entry
        // `i` is the product's entry `i · m + j`, for `Aᵢ ⊗ Cⱼ`, and its output
        // `p` jumps on to the copy of `s` for `Bₚ`, at `Cⱼ`.
        for (j, c) in ds.dom.iter().enumerate() {
            let right = c.iter().chain(&task.right).cloned().collect();
            self.tasks.push(Task {
                draft: t,
                left: task.left.clone(),
                right,
                exits: slots.iter().map(|ss| Exit::Slot(ss[j])).collect(),
                entries: (0..n).map(|i| task.entries[i * m + j]).collect(),
            });
        }
        // One copy of `s` per output `Bₚ` of `t`, with `Bₚ` on its left. Its
        // output `q` is the product's output `p · k + q`, for `Bₚ ⊗ D_q`. These
        // tasks are pushed last, so they run first, and the copies of `t` find
        // their entry blocks emitted.
        for (p, (b, ss)) in dt.cod.iter().zip(slots).enumerate() {
            let left = task.left.iter().chain(b).cloned().collect();
            self.tasks.push(Task {
                draft: s,
                left,
                right: task.right.clone(),
                exits: task.exits[p * k..(p + 1) * k].to_vec(),
                entries: ss,
            });
        }
    }

    /// Starts a block for `summand`, with the strings of `task` alongside.
    fn block<'t>(&'t mut self, task: &Task<O::Gen>, summand: &[O::Gen]) -> Emit<'t, O> {
        let n_left = task.left.len() as u32;
        let n_inner = summand.len() as u32;
        let n_params = n_left + n_inner + task.right.len() as u32;
        // The block's parameters: the strings on the left, the summand, then
        // the strings on the right.
        let params = task.left.iter().chain(summand).chain(&task.right).cloned();
        Emit {
            b: self.writer.block(params),
            slots: &mut self.slots,
            n_left,
            n_inner,
            n_params,
        }
    }
}

/// A block being emitted, at the end of the tape. Its routes must be
/// emitted children first, so the last one is the root.
///
/// Its parameters are the strings on the left, the *inner* ones (the
/// summand of the draft), then the strings on the right.
struct Emit<'t, O: Operation> {
    b: BlockWriter<'t, O>,
    /// The block of each slot, once it is emitted.
    slots: &'t mut [Option<BlockId>],
    n_left: u32,
    n_inner: u32,
    n_params: u32,
}

impl<O: Operation + Clone> Emit<'_, O> {
    /// Inner parameter `k`.
    fn inner_value(&self, k: u32) -> Value {
        Value(self.n_left + k)
    }

    /// The value of the block for value `v` of a block whose parameters are
    /// the inner ones: inner parameters move past the strings on the left,
    /// and the outputs of nodes past those on the right too.
    fn value(&self, v: Value) -> Value {
        if v.0 < self.n_inner {
            self.inner_value(v.0)
        } else {
            Value(v.0 + self.n_params - self.n_inner)
        }
    }

    /// The inner parameters `range`.
    fn inner(&self, range: std::ops::Range<usize>) -> Vec<Value> {
        range.map(|k| self.inner_value(k as u32)).collect()
    }

    /// Adds a node of `op` on `args`, and returns it with its outputs.
    fn node(&mut self, op: O, args: Vec<Value>) -> NodeOuts {
        let n_outs = op.cod().len() as u32;
        self.b.push_node(op, &args, n_outs)
    }

    /// Adds an end node that binds `binds` and carries `outs` to `exit`,
    /// with the strings alongside around them.
    fn end(&mut self, binds: &[NodeId], exit: Exit, outs: &[Value]) -> RouteId {
        let target = target(self.slots, exit);
        self.end_to(binds, target, outs)
    }

    /// Adds an end node that binds `binds` and carries `outs` to `target`,
    /// with the strings alongside around them.
    fn end_to(&mut self, binds: &[NodeId], target: Target, outs: &[Value]) -> RouteId {
        // The strings alongside pass through the block unchanged: an end
        // carries the block's own parameters on the left and on the right, in
        // place.
        let right = self.n_left + self.n_inner..self.n_params;
        let values: Vec<Value> = (0..self.n_left)
            .map(Value)
            .chain(outs.iter().copied())
            .chain(right.map(Value))
            .collect();
        self.b
            .end(binds, target, &values)
            .expect("a translation is well formed")
    }

    /// Adds a split on `cond` that binds `binds`.
    fn split(&mut self, binds: &[NodeId], cond: Value, hi: RouteId, lo: RouteId) -> RouteId {
        self.b
            .split(binds, cond, hi, lo)
            .expect("a translation is well formed")
    }

    /// Ends the block, and fills `slot` with it, if any. Its last route,
    /// emitted last, is its root.
    fn finish(self, slot: Option<u32>) {
        let id = self.b.finish().expect("every block has a route");
        if let Some(slot) = slot {
            self.slots[slot as usize] = Some(id);
        }
    }
}
