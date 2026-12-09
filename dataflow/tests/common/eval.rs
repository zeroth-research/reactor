//! An exact interpreter for tapes of the test theory: it follows every
//! outcome of every draw, and gives the distribution over outputs.

use super::{Op, Sort};
use dataflow::tape::{BlockId, InputId, NodeId, RouteId, RouteKind, Tape, Target, Value};
use std::collections::{BTreeMap, HashMap};

/// A value of a sort: a number, a boolean, or a coin that shows `true` with
/// probability `k / 4`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Val {
    R(i64),
    B(bool),
    D(u8),
}

impl Op {
    /// The outcomes of applying the operation to `a`, with their
    /// probabilities.
    pub fn outcomes(&self, a: &[Val]) -> Vec<(f64, Vec<Val>)> {
        use Val as V;
        let p = |k: u8| k as f64 / 4.0;
        let bit = |k: u8, x: bool| if x { p(k) } else { 1.0 - p(k) };
        match (self, a) {
            (Op::Lit(n), []) => vec![(1.0, vec![V::R(*n)])],
            (Op::Add, [V::R(x), V::R(y)]) => vec![(1.0, vec![V::R(x + y)])],
            (Op::Gt0, [V::R(x)]) => vec![(1.0, vec![V::B(*x > 0)])],
            (Op::Lt, [V::R(x), V::R(y)]) => vec![(1.0, vec![V::B(x < y)])],
            (Op::Eq, [V::R(x), V::R(y)]) => vec![(1.0, vec![V::B(x == y)])],
            (Op::Not, [V::B(x)]) => vec![(1.0, vec![V::B(!x)])],
            (Op::And, [V::B(x), V::B(y)]) => vec![(1.0, vec![V::B(*x && *y)])],
            (Op::Or, [V::B(x), V::B(y)]) => vec![(1.0, vec![V::B(*x || *y)])],
            (Op::False, []) => vec![(1.0, vec![V::B(false)])],
            (Op::Coin(k), []) => vec![(1.0, vec![V::D(*k)])],
            (Op::Sample, [V::D(k)]) => [true, false].map(|x| (bit(*k, x), vec![V::B(x)])).to_vec(),
            (Op::Flip, []) => vec![(0.5, vec![V::B(true)]), (0.5, vec![V::B(false)])],
            (Op::Pair, [V::D(k)]) => [(true, true), (true, false), (false, true), (false, false)]
                .map(|(x, y)| (bit(*k, x) * bit(*k, y), vec![V::B(x), V::B(y)]))
                .to_vec(),
            (Op::Noise, [V::R(x)]) => vec![(0.5, vec![V::R(*x)]), (0.5, vec![V::R(x + 1)])],
            (Op::Fork, [V::R(x)]) => vec![(1.0, vec![V::R(*x), V::R(x + 1)])],
            (Op::Tick, [V::D(_)]) => vec![(0.5, vec![]), (0.5, vec![])],
            _ => panic!("ill-typed application of {self:?} to {a:?}"),
        }
    }
}

/// A distribution over outputs: each outcome is a probability, an output
/// summand, and the values there. Outcomes may repeat.
pub type Dist = Vec<(f64, usize, Vec<Val>)>;

/// Evaluation steps left: the interpreters enumerate every outcome, which
/// takes exponential time, so they give up when the budget runs out.
pub struct Budget(pub usize);

impl Budget {
    pub fn spend(&mut self) -> Option<()> {
        self.0 = self.0.checked_sub(1)?;
        Some(())
    }
}

/// The probability of each output summand and its values, with repeated
/// outcomes added up and impossible ones dropped.
pub fn normalize(d: &Dist) -> BTreeMap<(usize, Vec<Val>), f64> {
    let mut out: BTreeMap<(usize, Vec<Val>), f64> = BTreeMap::new();
    for (pr, i, v) in d {
        *out.entry((*i, v.clone())).or_default() += pr;
    }
    out.retain(|_, pr| *pr > 1e-12);
    out
}

pub fn same_dist(a: &Dist, b: &Dist) -> bool {
    let (a, b) = (normalize(a), normalize(b));
    a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|((ka, pa), (kb, pb))| ka == kb && (pa - pb).abs() < 1e-9)
}

/// Runs `t` on `inputs`, in summand `j` of its domain, making every draw
/// where a route binds it, and following every outcome.
pub fn eval_tape(t: &Tape<Op>, j: usize, inputs: &[Val], budget: &mut Budget) -> Option<Dist> {
    eval_block(t, t.as_parts().entries[j], inputs, budget)
}

/// Runs block `b` of `t` on `inputs`, its parameters, and the blocks it
/// jumps to.
fn eval_block(t: &Tape<Op>, b: BlockId, inputs: &[Val], budget: &mut Budget) -> Option<Dist> {
    struct Eval<'a> {
        t: &'a Tape<Op>,
        inputs: &'a [Val],
        /// The node and output of each value that is not an input.
        producer: Vec<(NodeId, usize)>,
        out: Dist,
    }

    /// What a path has found so far: the outputs of the draws made on it,
    /// and the values computed from them, each computed once however often
    /// it is used. A value computed on a path stays the same further down
    /// it, since only draws are added.
    #[derive(Clone, Default)]
    struct Path {
        drawn: HashMap<NodeId, Vec<Val>>,
        known: HashMap<Value, Val>,
    }

    impl Eval<'_> {
        fn value(&self, v: Value, path: &mut Path) -> Val {
            let Some(k) = v.index().checked_sub(self.inputs.len()) else {
                return self.inputs[v.index()].clone();
            };
            if let Some(known) = path.known.get(&v) {
                return known.clone();
            }
            let p = self.t.as_parts();
            let (id, k) = self.producer[k];
            let node = &p.nodes[id.index()];
            if node.is_draw() {
                return path
                    .drawn
                    .get(&id)
                    .unwrap_or_else(|| panic!("{id} is used but not drawn on this path"))[k]
                    .clone();
            }
            let mut args = Vec::new();
            for &a in &p.args[p.args_of(id)] {
                args.push(self.value(a, path));
            }
            let [(_, outs)] = node.op.outcomes(&args).try_into().expect("deterministic");
            let first = v.0 - k as u32;
            for (i, out) in outs.iter().enumerate() {
                path.known.insert(Value(first + i as u32), out.clone());
            }
            outs[k].clone()
        }

        /// Follows route `r` from its `next`-th binder.
        fn route(
            &mut self,
            r: RouteId,
            next: usize,
            mut path: Path,
            pr: f64,
            budget: &mut Budget,
        ) -> Option<()> {
            budget.spend()?;
            let p = self.t.as_parts();
            let route = p.routes[r.index()];
            if let Some(&n) = p.bound[p.binds_of(r)].get(next) {
                assert!(
                    !path.drawn.contains_key(&n),
                    "{n} is drawn twice on one path"
                );
                let mut args = Vec::new();
                for &a in &p.args[p.args_of(n)] {
                    args.push(self.value(a, &mut path));
                }
                for (q, vals) in p.nodes[n.index()].op.outcomes(&args) {
                    let mut path = path.clone();
                    path.drawn.insert(n, vals);
                    self.route(r, next + 1, path, pr * q, budget)?;
                }
                return Some(());
            }
            match route.kind {
                RouteKind::Split { cond, hi, lo } => match self.value(cond, &mut path) {
                    Val::B(true) => self.route(hi, 0, path, pr, budget),
                    Val::B(false) => self.route(lo, 0, path, pr, budget),
                    v => panic!("a condition is {v:?}"),
                },
                RouteKind::End { target } => {
                    let mut vals = Vec::new();
                    for &v in &p.outs[p.outs_of(r)] {
                        vals.push(self.value(v, &mut path));
                    }
                    match target {
                        Target::Output(output) => self.out.push((pr, output.index(), vals)),
                        Target::Block(c) => {
                            for (q, o, v) in eval_block(self.t, c, &vals, budget)? {
                                self.out.push((pr * q, o, v));
                            }
                        }
                    }
                    Some(())
                }
            }
        }
    }

    let block = t.block(b);
    let producer = block
        .nodes()
        .flat_map(|n| (0..n.node().n_outs as usize).map(move |k| (n.id(), k)))
        .collect();
    let mut eval = Eval {
        t,
        inputs,
        producer,
        out: Vec::new(),
    };
    eval.route(block.root().id(), 0, Path::default(), 1.0, budget)?;
    Some(eval.out)
}

/// A few values of `sort`, among them every boolean.
pub fn samples(sort: Sort) -> Vec<Val> {
    match sort {
        Sort::R => (-1..=2).map(Val::R).collect(),
        Sort::B => vec![Val::B(false), Val::B(true)],
        Sort::D => vec![Val::D(0), Val::D(1), Val::D(4)],
    }
}

/// Every list of [`samples`] of `sorts`, in order.
pub fn inputs(sorts: &[Sort]) -> Vec<Vec<Val>> {
    sorts.iter().fold(vec![vec![]], |acc, &sort| {
        acc.iter()
            .flat_map(|vals| {
                samples(sort).into_iter().map(move |v| {
                    let mut vals = vals.clone();
                    vals.push(v);
                    vals
                })
            })
            .collect()
    })
}

/// The meaning of `t` on `vals`, in summand `j` of its domain: the
/// probability of each output summand and its values.
pub fn meaning(t: &Tape<Op>, j: usize, vals: &[Val]) -> BTreeMap<(usize, Vec<Val>), f64> {
    let d = eval_tape(t, j, vals, &mut Budget(usize::MAX)).expect("an unbounded budget");
    normalize(&d)
}

/// Checks that `tx` and `ty` mean the same on every list of [`inputs`] of
/// every summand of their domain.
pub fn assert_same_meaning(tx: &Tape<Op>, ty: &Tape<Op>) {
    assert_eq!(tx.entries().len(), ty.entries().len(), "\n{tx}\n---\n{ty}");
    for j in 0..tx.entries().len() {
        let sorts: Vec<Sort> = tx.input(InputId(j as u32)).to_vec();
        for vals in inputs(&sorts) {
            let mut budget = Budget(usize::MAX);
            let a = eval_tape(tx, j, &vals, &mut budget).unwrap();
            let e = eval_tape(ty, j, &vals, &mut budget).unwrap();
            assert!(
                same_dist(&a, &e),
                "summand {j} on {vals:?}: {:?} and {:?}\n{tx}\n---\n{ty}",
                normalize(&a),
                normalize(&e)
            );
        }
    }
}
