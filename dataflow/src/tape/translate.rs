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
use super::{BlockId, NodeId, Operation, OutputId, RouteId, Tape, Target, Value};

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

/// Translate draft `draft`, ending output summand `k` at `exits[k]`, and
/// fill `entries[j]` with the block of summand `j` of its domain.
struct Task {
    draft: u32,
    exits: Vec<Exit>,
    entries: Vec<u32>,
}

/// The translation of one draft into a tape.
struct Translation<'a, O: Operation> {
    builder: &'a Builder<O>,
    writer: TapeWriter<O>,
    /// The block of each slot, once it is emitted.
    slots: Vec<Option<BlockId>>,
    tasks: Vec<Task>,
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

    fn run(&mut self, task: Task) {
        let builder = self.builder;
        let data = builder.draft(task.draft);
        let summand = |j: usize| data.dom.as_slice()[j].as_slice();
        match &data.expr {
            // One block: a node of `op` on the values of the summand, and an
            // end that carries its outputs on. A draw is bound at that end, the
            // block's only route, so it is made exactly once, and before its
            // outputs are used.
            Expr::Lift(op) => {
                let mut b = self.block(summand(0));
                let node = b.node(op.clone(), b.params());
                let outs: Vec<Value> = node.values().collect();
                let binds = if op.is_deterministic() {
                    vec![]
                } else {
                    vec![node.node()]
                };
                b.end(&binds, task.exits[0], outs);
                b.finish(task.entries[0]);
            }
            // One block with no nodes: its end picks, copies and drops the
            // values of the summand.
            Expr::Wiring(picks) => {
                let mut b = self.block(summand(0));
                let outs = picks.iter().map(|&k| Value(k)).collect();
                b.end(&[], task.exits[0], outs);
                b.finish(task.entries[0]);
            }
            // One block that splits on the last value of the summand, a
            // boolean, and carries the values before it to output 0 if it is
            // true, to output 1 if it is false. The two ends are emitted before
            // the split, which is the root.
            &Expr::Case(n) => {
                let mut b = self.block(summand(0));
                let values: Vec<Value> = (0..n).map(Value).collect();
                let hi = b.end(&[], task.exits[0], values.clone());
                let lo = b.end(&[], task.exits[1], values);
                b.split(Value(n), hi, lo);
                b.finish(task.entries[0]);
            }
            // One block per summand `j` of the domain, which only carries its
            // values on to output `targets[j]`: `id`, `swap` and `merge` all
            // have this form.
            Expr::Route(targets) => {
                for (j, &target) in targets.iter().enumerate() {
                    let mut b = self.block(summand(j));
                    let values = b.params();
                    b.end(&[], task.exits[target as usize], values);
                    b.finish(task.entries[j]);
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
                    exits: task.exits[..nt_cod].to_vec(),
                    entries: task.entries[..nt_dom].to_vec(),
                });
                self.tasks.push(Task {
                    draft: s,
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
                    exits: between.iter().map(|&k| Exit::Slot(k)).collect(),
                    entries: task.entries,
                });
                self.tasks.push(Task {
                    draft: s,
                    exits: task.exits,
                    entries: between,
                });
            }
        }
    }

    /// Starts a block whose parameters are `params`.
    fn block<'t>(&'t mut self, params: &[O::Gen]) -> Emit<'t, O> {
        Emit {
            b: self.writer.block(params.iter().cloned()),
            slots: &mut self.slots,
            n_params: params.len() as u32,
        }
    }
}

/// A block being emitted, at the end of the tape. Its routes must be
/// emitted children first, so the last one is the root.
struct Emit<'t, O: Operation> {
    b: BlockWriter<'t, O>,
    /// The block of each slot, once it is emitted.
    slots: &'t mut [Option<BlockId>],
    n_params: u32,
}

impl<O: Operation + Clone> Emit<'_, O> {
    /// The parameters of the block.
    fn params(&self) -> Vec<Value> {
        (0..self.n_params).map(Value).collect()
    }

    /// Adds a node of `op` on `args`, and returns it with its outputs.
    fn node(&mut self, op: O, args: Vec<Value>) -> NodeOuts {
        let n_outs = op.cod().len() as u32;
        self.b.push_node(op, &args, n_outs)
    }

    /// Adds an end node that binds `binds` and carries `outs` to `exit`.
    fn end(&mut self, binds: &[NodeId], exit: Exit, outs: Vec<Value>) -> RouteId {
        let target = target(self.slots, exit);
        self.b
            .end(binds, target, &outs)
            .expect("a translation is well formed")
    }

    /// Adds a split on `cond`.
    fn split(&mut self, cond: Value, hi: RouteId, lo: RouteId) -> RouteId {
        self.b
            .split(&[], cond, hi, lo)
            .expect("a translation is well formed")
    }

    /// Ends the block, and fills `slot` with it. Its last route, emitted
    /// last, is its root.
    fn finish(self, slot: u32) {
        let id = self.b.finish().expect("every block has a route");
        self.slots[slot as usize] = Some(id);
    }
}
