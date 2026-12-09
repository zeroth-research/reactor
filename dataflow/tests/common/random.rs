//! Random drafts and programs, with a reference semantics for the
//! programs, and the seeds the random tests run on. Only the random tests
//! use this module: removing them and it leaves every other test whole.
//!
//! The random tests run `TAPE_PROPS_N` seeds (default 500), from seed
//! `TAPE_PROPS_FROM` (default 0).

use super::Sort::{self, B, D, R};
use super::{Budget, Dist, Op, Val, eval_tape, mono, normalize, poly, props, same_dist};
use base::mono::Mono;
use base::poly::{Boundary, Poly};
use dataflow::tape::{Builder, Draft, InputId, Tape};

/// The products of `p`, as lists of sorts.
pub fn monos(p: &Poly<Sort>) -> Vec<Vec<Sort>> {
    p.iter().map(|m| m.iter().copied().collect()).collect()
}

/// The sum of the products `monos`.
pub fn poly_of(monos: &[Vec<Sort>]) -> Poly<Sort> {
    monos.iter().map(|s| mono(s)).collect()
}

/// A combinator program: what a random draft was built from, to be
/// interpreted directly.
#[derive(Clone, Debug)]
pub enum P {
    Lift(Op),
    Case(usize),
    Wiring(Vec<usize>),
    Id,
    Swap(usize, usize),
    Merge(usize),
    Initial,
    /// `t ⊕ s`, with the numbers of domain and codomain summands of `t`.
    Sum(Box<P>, Box<P>, usize, usize),
    /// `t ⊗ s`, with the length of each domain summand of `t`, and the
    /// numbers of domain and codomain summands of `s`.
    Tensor(Box<P>, Box<P>, Vec<usize>, usize, usize),
    /// `l ⊗ t ⊗ r`, with the lengths of `l` and `r`.
    Whisker(usize, Box<P>, usize),
    Compose(Box<P>, Box<P>),
}

/// Runs `prog` on `vals`, from summand `j` of its domain.
pub fn eval_p(prog: &P, j: usize, vals: &[Val], budget: &mut Budget) -> Option<Dist> {
    let one = |output: usize, vals: Vec<Val>| Some(vec![(1.0, output, vals)]);
    match prog {
        P::Lift(op) => Some(
            op.outcomes(vals)
                .into_iter()
                .map(|(q, v)| (q, 0, v))
                .collect(),
        ),
        P::Case(n) => {
            let Val::B(c) = vals[*n] else {
                panic!("a case on {:?}", vals[*n])
            };
            one(if c { 0 } else { 1 }, vals[..*n].to_vec())
        }
        P::Wiring(outs) => one(0, outs.iter().map(|&k| vals[k].clone()).collect()),
        P::Id => one(j, vals.to_vec()),
        P::Swap(np, nq) => one(if j < *np { nq + j } else { j - np }, vals.to_vec()),
        P::Merge(np) => one(j % np, vals.to_vec()),
        P::Initial => unreachable!("initial has no entries"),
        P::Sum(t, s, ndt, nct) => {
            if j < *ndt {
                eval_p(t, j, vals, budget)
            } else {
                let d = eval_p(s, j - ndt, vals, budget)?;
                Some(d.into_iter().map(|(q, i, v)| (q, i + nct, v)).collect())
            }
        }
        P::Tensor(t, s, t_lens, nds, ncs) => {
            let (i, k) = (j / nds, j % nds);
            let (left, right) = vals.split_at(t_lens[i]);
            let mut out = Vec::new();
            for (q, a, v) in eval_p(t, i, left, budget)? {
                for (q2, b, w) in eval_p(s, k, right, budget)? {
                    budget.spend()?;
                    out.push((q * q2, a * ncs + b, [v.clone(), w].concat()));
                }
            }
            Some(out)
        }
        P::Whisker(nl, t, nr) => {
            let n = vals.len();
            let (l, mid, r) = (&vals[..*nl], &vals[*nl..n - nr], &vals[n - nr..]);
            let d = eval_p(t, j, mid, budget)?;
            Some(
                d.into_iter()
                    .map(|(q, i, v)| (q, i, [l, &v, r].concat()))
                    .collect(),
            )
        }
        P::Compose(t, s) => {
            let mut out = Vec::new();
            for (q, i, v) in eval_p(t, j, vals, budget)? {
                for (q2, k, w) in eval_p(s, i, &v, budget)? {
                    budget.spend()?;
                    out.push((q * q2, k, w));
                }
            }
            Some(out)
        }
    }
}

/// xorshift64*: small, deterministic and good enough to pick programs.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn chance(&mut self, num: usize, den: usize) -> bool {
        self.below(den) < num
    }

    pub fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }

    pub fn vals(&mut self, sorts: &[Sort]) -> Vec<Val> {
        sorts
            .iter()
            .map(|s| match s {
                R => Val::R(self.below(5) as i64 - 2),
                B => Val::B(self.chance(1, 2)),
                D => Val::D(self.below(5) as u8),
            })
            .collect()
    }
}

/// A draft, the program it was built from, and its codomain.
pub type Gen = (Draft, P, Poly<Sort>);

pub const OPS: &[Op] = &[
    Op::Lit(1),
    Op::Lit(-1),
    Op::Add,
    Op::Gt0,
    Op::Not,
    Op::And,
    Op::Coin(1),
    Op::Coin(2),
    Op::Sample,
    Op::Sample,
    Op::Flip,
    Op::Flip,
    Op::Pair,
    Op::Noise,
    Op::Fork,
    Op::Tick,
];

/// The deterministic operations among [`OPS`].
pub const DETERMINISTIC: &[Op] = &[
    Op::Lit(1),
    Op::Lit(-1),
    Op::Add,
    Op::Gt0,
    Op::Not,
    Op::And,
    Op::Coin(1),
    Op::Fork,
];

/// Builds random drafts, and their programs, in a builder.
pub struct G<'a> {
    pub b: &'a mut Builder<Op>,
    pub rng: Rng,
    /// Whether to build and import again in the middle.
    pub roundtrip: bool,
    /// The operations to pick from.
    pub ops: &'static [Op],
}

impl G<'_> {
    pub fn compose(&mut self, t: Gen, s: Gen) -> Gen {
        let d = self.b.compose(t.0, s.0).expect("generated drafts fit");
        (d, P::Compose(Box::new(t.1), Box::new(s.1)), s.2)
    }

    pub fn sum(&mut self, t: Gen, s: Gen) -> Gen {
        let (ndt, nct) = (self.b.dom(t.0).len(), t.2.len());
        let d = self.b.sum(t.0, s.0);
        (d, P::Sum(Box::new(t.1), Box::new(s.1), ndt, nct), t.2 + s.2)
    }

    pub fn tensor(&mut self, t: Gen, s: Gen) -> Gen {
        let t_lens = self.b.dom(t.0).iter().map(|m| m.len()).collect();
        let (nds, ncs) = (self.b.dom(s.0).len(), s.2.len());
        let d = self.b.tensor(t.0, s.0);
        // Distributed with the left factor major, as the builder does.
        let cod =
            t.2.iter()
                .flat_map(|x| s.2.iter().map(move |y| x.clone() * y.clone()))
                .collect();
        (
            d,
            P::Tensor(Box::new(t.1), Box::new(s.1), t_lens, nds, ncs),
            cod,
        )
    }

    pub fn whisker(&mut self, l: &[Sort], t: Gen, r: &[Sort]) -> Gen {
        let d = self.b.whisker(mono(l), t.0, mono(r));
        let cod = t.2.iter().map(|x| mono(l) * x.clone() * mono(r)).collect();
        (d, P::Whisker(l.len(), Box::new(t.1), r.len()), cod)
    }

    pub fn id(&mut self, dom: &Poly<Sort>) -> Gen {
        (self.b.id(dom.clone()), P::Id, dom.clone())
    }

    pub fn wiring(&mut self, dom: &[Sort], outs: Vec<usize>) -> Gen {
        let d = self
            .b
            .wiring(mono(dom), &outs)
            .expect("positions of inputs");
        let cod = Poly::from(Mono::from_iter(outs.iter().map(|&k| dom[k])));
        (d, P::Wiring(outs), cod)
    }

    pub fn lift(&mut self, op: Op) -> Gen {
        let cod = Poly::from(mono(&op.sig().1));
        (self.b.lift(op.clone()), P::Lift(op), cod)
    }

    pub fn merge(&mut self, half: &[Vec<Sort>]) -> Gen {
        let x = poly_of(half);
        (self.b.merge(x.clone()), P::Merge(half.len()), x)
    }

    /// Several drafts side by side, one per summand.
    pub fn sums(&mut self, parts: Vec<Gen>) -> Gen {
        parts
            .into_iter()
            .reduce(|a, b| self.sum(a, b))
            .unwrap_or_else(|| self.id(&Poly::zero()))
    }

    /// Applies one random operation to some of the strings of `s`, keeping
    /// them all (or, if not `keep_all`, some of them).
    pub fn apply(&mut self, s: &[Sort], keep_all: bool) -> Gen {
        for _ in 0..8 {
            let op = self.rng.pick(self.ops);
            let (args, _) = op.sig();
            let picks: Option<Vec<usize>> = args
                .iter()
                .map(|a| {
                    let cands: Vec<usize> = (0..s.len()).filter(|&k| s[k] == *a).collect();
                    (!cands.is_empty()).then(|| self.rng.pick(&cands))
                })
                .collect();
            let Some(picks) = picks else { continue };
            let kept: Vec<usize> = (0..s.len())
                .filter(|_| keep_all || self.rng.chance(1, 2))
                .collect();
            let kept_sorts: Vec<Sort> = kept.iter().map(|&k| s[k]).collect();
            let w = self.wiring(s, [kept, picks].concat());
            let lift = self.lift(op);
            let g = self.whisker(&kept_sorts, lift, &[]);
            return self.compose(w, g);
        }
        self.id(&Poly::from(mono(s)))
    }

    /// `steps` random operations in a row on the strings `s`, keeping them
    /// all: a draft from `s` to `s` and the outputs of the operations, with
    /// no split.
    pub fn straight(&mut self, s: &[Sort], steps: usize) -> Gen {
        let mut acc = self.id(&Poly::from(mono(s)));
        for _ in 0..steps {
            let cod = monos(&acc.2)[0].clone();
            let step = self.apply(&cod, true);
            acc = self.compose(acc, step);
        }
        acc
    }

    /// A split on one of the booleans of `s`, carrying the others (and
    /// sometimes the boolean too).
    pub fn case(&mut self, s: &[Sort]) -> Option<Gen> {
        let bs: Vec<usize> = (0..s.len()).filter(|&k| s[k] == B).collect();
        if bs.is_empty() {
            return None;
        }
        let i = self.rng.pick(&bs);
        let mut carried: Vec<usize> = (0..s.len())
            .filter(|&k| k != i || self.rng.chance(1, 3))
            .collect();
        if self.rng.chance(1, 4) {
            carried.reverse();
        }
        let rest: Vec<Sort> = carried.iter().map(|&k| s[k]).collect();
        let w = self.wiring(s, [carried, vec![i]].concat());
        let c = self.b.case(mono(&rest));
        let cod = mono(&rest) + mono(&rest);
        Some(self.compose(w, (c, P::Case(rest.len()), cod)))
    }

    /// A random draft from `dom`, of size about `fuel`.
    pub fn generate(&mut self, dom: &Poly<Sort>, fuel: usize) -> Gen {
        let g = self.generate_inner(dom, fuel);
        assert_eq!(self.b.dom(g.0), dom);
        assert_eq!(self.b.cod(g.0), &g.2, "the codomain of {:?}", g.1);
        self.small(g)
    }

    pub fn generate_inner(&mut self, dom: &Poly<Sort>, fuel: usize) -> Gen {
        if fuel == 0 {
            return self.leaf(dom);
        }
        let ms = monos(dom);
        match self.rng.below(12) {
            0..=3 => {
                let f = self.rng.below(fuel);
                let t = self.generate(dom, f);
                let cod = t.2.clone();
                let s = self.generate(&cod, fuel - 1 - f);
                self.compose(t, s)
            }
            4 | 5 => {
                let k = self.rng.below(ms.len() + 1);
                let f = self.rng.below(fuel);
                let t = self.generate(&poly_of(&ms[..k]), f);
                let s = self.generate(&poly_of(&ms[k..]), fuel - 1 - f);
                self.sum(t, s)
            }
            6 | 7 if !ms.is_empty() => {
                // whisker the longest common prefix and suffix of the summands
                let min = ms.iter().map(|s| s.len()).min().unwrap_or(0);
                let first = &ms[0];
                let prefix = (0..min)
                    .take_while(|&i| ms.iter().all(|s| s[i] == first[i]))
                    .count();
                let suffix = (0..min)
                    .take_while(|&i| {
                        ms.iter()
                            .all(|s| s[s.len() - 1 - i] == first[first.len() - 1 - i])
                    })
                    .count();
                let nl = self.rng.below(prefix + 1);
                let nr = self.rng.below(suffix.min(min - nl) + 1);
                let (l, r) = (first[..nl].to_vec(), first[first.len() - nr..].to_vec());
                let inner: Vec<Vec<Sort>> =
                    ms.iter().map(|s| s[nl..s.len() - nr].to_vec()).collect();
                let t = self.generate(&poly_of(&inner), fuel - 1);
                self.whisker(&l, t, &r)
            }
            8 | 9 if ms.len() == 1 => {
                // a tensor product of drafts on a prefix and the rest
                let s = &ms[0];
                let k = self.rng.below(s.len() + 1);
                let f = self.rng.below(fuel);
                let t = self.generate(&poly(&[&s[..k]]), f);
                let u = self.generate(&poly(&[&s[k..]]), fuel - 1 - f);
                self.tensor(t, u)
            }
            10 if self.roundtrip => {
                let t = self.generate(dom, fuel - 1);
                let built = self.b.build(t.0);
                let d = self.b.import(built);
                (d, t.1, t.2)
            }
            _ => self.leaf(dom),
        }
    }

    pub fn leaf(&mut self, dom: &Poly<Sort>) -> Gen {
        let ms = monos(dom);
        match ms.as_slice() {
            [] => {
                let cod: Vec<Vec<Sort>> = (0..self.rng.below(3))
                    .map(|_| {
                        (0..self.rng.below(3))
                            .map(|_| self.rng.pick(&[R, B, D]))
                            .collect()
                    })
                    .collect();
                let cod = poly_of(&cod);
                (self.b.initial(cod.clone()), P::Initial, cod)
            }
            [s] => match self.rng.below(6) {
                0 => {
                    let outs = if s.is_empty() {
                        vec![]
                    } else {
                        (0..self.rng.below(4))
                            .map(|_| self.rng.below(s.len()))
                            .collect()
                    };
                    self.wiring(s, outs)
                }
                1..=3 => {
                    let keep_all = self.rng.chance(2, 3);
                    self.apply(s, keep_all)
                }
                _ => self.case(s).unwrap_or_else(|| self.id(dom)),
            },
            _ => match self.rng.below(3) {
                0 => {
                    let k = self.rng.below(ms.len() + 1);
                    let (a, b) = (poly_of(&ms[..k]), poly_of(&ms[k..]));
                    let d = self.b.swap(a.clone(), b.clone());
                    (d, P::Swap(k, ms.len() - k), b + a)
                }
                1 if ms.len().is_multiple_of(2) && ms[..ms.len() / 2] == ms[ms.len() / 2..] => {
                    self.merge(&ms[..ms.len() / 2])
                }
                1 if ms[0] == ms[1] => {
                    let mg = self.merge(&ms[..1]);
                    let rest = self.id(&poly_of(&ms[2..]));
                    self.sum(mg, rest)
                }
                _ => self.id(dom),
            },
        }
    }

    /// Keeps codomains small: at most 4 summands of at most 4 sorts.
    pub fn small(&mut self, g: Gen) -> Gen {
        let cod = monos(&g.2);
        if cod.len() > 4 {
            // discard everything, and join the units
            let parts = cod.iter().map(|s| self.wiring(s, vec![])).collect();
            let units = self.sums(parts);
            let g = self.compose(g, units);
            let join = self.join_units(cod.len());
            return self.compose(g, join);
        }
        if cod.iter().any(|s| s.len() > 4) {
            let parts = cod
                .iter()
                .map(|s| {
                    if s.len() > 4 {
                        let keep: Vec<usize> = (0..s.len())
                            .filter(|_| self.rng.chance(1, 2))
                            .take(3)
                            .collect();
                        self.wiring(s, keep)
                    } else {
                        self.id(&Poly::from(mono(s)))
                    }
                })
                .collect();
            let shrink = self.sums(parts);
            return self.compose(g, shrink);
        }
        g
    }

    /// `I ⊕ … ⊕ I → I`, from `n` summands.
    pub fn join_units(&mut self, n: usize) -> Gen {
        let unit = Poly::from(mono(&[]));
        let mut acc = self.id(&unit);
        for _ in 1..n {
            let one = self.id(&unit);
            let both = self.sum(one, acc);
            let merge = self.merge(&[vec![]]);
            acc = self.compose(both, merge);
        }
        acc
    }

    // ---- programs: blocks of statements, for bigger tapes ----

    /// `steps` statements on the strings `s`, nested `depth` deep.
    pub fn block(&mut self, s: &[Sort], steps: usize, depth: usize) -> Gen {
        let mut acc = self.id(&Poly::from(mono(s)));
        for _ in 0..steps {
            let cod = monos(&acc.2);
            let parts = cod.iter().map(|s| self.statement(s, depth)).collect();
            let step = self.sums(parts);
            acc = self.compose(acc, step);
            let cod = monos(&acc.2);
            if cod.len() >= 2 && self.rng.chance(2, 3) {
                let join = self.join_equal(&cod);
                acc = self.compose(acc, join);
            }
            if self.roundtrip && self.rng.chance(1, 6) {
                let built = self.b.build(acc.0);
                acc.0 = self.b.import(built);
            }
        }
        acc
    }

    /// Merges the first two adjacent equal summands; if there are none,
    /// swaps two adjacent summands, so that merges become possible later.
    pub fn join_equal(&mut self, cod: &[Vec<Sort>]) -> Gen {
        let k = (0..cod.len() - 1).find(|&k| cod[k] == cod[k + 1]);
        let (k, middle) = match k {
            Some(k) => (k, self.merge(&cod[k..k + 1])),
            None => {
                let k = self.rng.below(cod.len() - 1);
                let (a, b) = (poly_of(&cod[k..k + 1]), poly_of(&cod[k + 1..k + 2]));
                let d = self.b.swap(a.clone(), b.clone());
                (k, (d, P::Swap(1, 1), b + a))
            }
        };
        let before = self.id(&poly_of(&cod[..k]));
        let after = self.id(&poly_of(&cod[k + 2..]));
        let s = self.sum(before, middle);
        self.sum(s, after)
    }

    pub fn statement(&mut self, s: &[Sort], depth: usize) -> Gen {
        if s.len() > 5 {
            let keep = (0..s.len()).filter(|_| self.rng.chance(2, 3)).collect();
            return self.wiring(s, keep);
        }
        match self.rng.below(11) {
            0..=4 => self.apply(s, true),
            5 => {
                // drop, or swap two strings
                let mut outs: Vec<usize> = (0..s.len()).collect();
                let k = self.rng.below(s.len() + 1);
                if k < s.len() && self.rng.chance(1, 2) {
                    outs.remove(k);
                } else if !outs.is_empty() {
                    let (a, b) = (self.rng.below(outs.len()), self.rng.below(outs.len()));
                    outs.swap(a, b);
                }
                self.wiring(s, outs)
            }
            6 if s.len() >= 2 => {
                // a block on the middle strings
                let nl = self.rng.below(s.len());
                let nr = self.rng.below(s.len() - nl);
                let steps = 1 + self.rng.below(2);
                let t = self.block(&s[nl..s.len() - nr], steps, depth.saturating_sub(1));
                self.whisker(&s[..nl], t, &s[s.len() - nr..])
            }
            7 if s.len() >= 2 => {
                // two blocks side by side
                let k = 1 + self.rng.below(s.len() - 1);
                let t = self.block(&s[..k], 1, depth.saturating_sub(1));
                let u = self.block(&s[k..], 1, depth.saturating_sub(1));
                self.tensor(t, u)
            }
            _ if depth > 0 => {
                let Some(c) = self.case(s) else {
                    return self.apply(s, true);
                };
                let rest = monos(&c.2)[0].clone();
                let steps = 1 + self.rng.below(3);
                let hi = self.block(&rest, steps, depth - 1);
                let lo = if self.rng.chance(1, 4) {
                    hi.clone() // the same block on both sides
                } else {
                    let steps = 1 + self.rng.below(3);
                    self.block(&rest, steps, depth - 1)
                };
                let branches = self.sum(hi, lo);
                let mut g = self.compose(c, branches);
                let cod = monos(&g.2);
                if cod.len() >= 2 && self.rng.chance(3, 4) {
                    let join = self.join_equal(&cod);
                    g = self.compose(g, join);
                }
                g
            }
            _ => self.apply(s, true),
        }
    }
}

/// A random draft, built: a combinator tree if not `program`, a block of
/// statements if `program`.
pub struct Random {
    pub b: Builder<Op>,
    pub t: Tape<Op>,
    pub prog: P,
    pub dom: Poly<Sort>,
    pub cod: Poly<Sort>,
    /// The generator, to pick inputs and rules next.
    pub rng: Rng,
}

pub fn random(seed: u64, program: bool) -> Random {
    let mut b: Builder<Op> = Builder::new();
    let mut rng = Rng::new(seed);
    let roundtrip = seed.is_multiple_of(2);
    let fuel = 2 + rng.below(10);
    let (dom, (d, prog, cod)) = {
        let mut g = G {
            b: &mut b,
            rng: Rng::new(rng.next()),
            roundtrip,
            ops: OPS,
        };
        if program {
            let dom = poly(&[&[R, D, B]]);
            (dom, g.block(&[R, D, B], 1 + fuel / 2, 1 + fuel % 3))
        } else {
            let mut dom: Vec<Vec<Sort>> = (0..g.rng.below(4))
                .map(|_| {
                    (0..g.rng.below(4))
                        .map(|_| g.rng.pick(&[R, B, D]))
                        .collect()
                })
                .collect();
            if dom.is_empty() || g.rng.chance(1, 2) {
                dom = vec![vec![R, D, B]];
            }
            let dom = poly_of(&dom);
            let draft = g.generate(&dom, fuel);
            (dom, draft)
        }
    };
    let t = b.build(d);
    Random {
        b,
        t,
        prog,
        dom,
        cod,
        rng,
    }
}

/// Checks that `t` means what `prog` computes, on three random inputs of
/// each entry.
pub fn means_what_it_computes(t: &Tape<Op>, prog: &P, rng: &mut Rng) -> Result<(), String> {
    for j in 0..t.entries().len() {
        let sorts: Vec<Sort> = t.input(InputId(j as u32)).to_vec();
        for _ in 0..3 {
            let vals = rng.vals(&sorts);
            let mut budget = Budget(200_000);
            let (Some(a), Some(e)) = (
                eval_tape(t, j, &vals, &mut budget),
                eval_p(prog, j, &vals, &mut budget),
            ) else {
                continue; // too many outcomes to enumerate
            };
            if !same_dist(&a, &e) {
                return Err(format!(
                    "input {j} on {vals:?} gives {:?}, but the program gives {:?}",
                    normalize(&a),
                    normalize(&e),
                ));
            }
        }
    }
    Ok(())
}

/// Runs `check` on `TAPE_PROPS_N` seeds from `TAPE_PROPS_FROM`, and
/// reports the seeds that fail.
pub fn check_random_seeds(check: impl Fn(u64) -> Result<(), String>) {
    let var = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let (n, first) = (var("TAPE_PROPS_N", 500), var("TAPE_PROPS_FROM", 0));
    let failures: Vec<(u64, String)> = (first..first + n)
        .filter_map(|seed| check(seed).err().map(|e| (seed, e)))
        .collect();
    if let Some((seed, e)) = failures.first() {
        let seeds: Vec<u64> = failures.iter().map(|f| f.0).collect();
        panic!(
            "{} of {n} random seeds failed, seeds {seeds:?}; the first, seed {seed}: {e}",
            failures.len()
        );
    }
}

/// A random product of at most three sorts.
pub fn random_mono(rng: &mut Rng) -> Vec<Sort> {
    (0..rng.below(4)).map(|_| rng.pick(&[R, B, D])).collect()
}

/// A random sum of at most three products.
pub fn random_poly(rng: &mut Rng) -> Poly<Sort> {
    let monos: Vec<Vec<Sort>> = (0..1 + rng.below(3)).map(|_| random_mono(rng)).collect();
    poly_of(&monos)
}
