//! Random tests: random drafts and programs, checked against the reference
//! semantics of the programs and against the properties in `common::props`.
//! Every property here is also checked by a fixed test, on the tapes of the
//! corpus.

mod common;

use base::poly::Boundary;
use base::poly::Poly;
use common::random::*;
use common::*;
use dataflow::tape::{Builder, Draft, Rule, Rules};
use dataflow::tape::{Tape, TapeParts};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The tape of a random draft or program, for `seed`.
fn random_tape(seed: u64) -> Tape<Op> {
    random(seed, seed % 4 == 1).t
}

/// Building.
mod build {
    use super::*;

    /// Builds a random draft, and checks that its tape has the draft's
    /// boundary, no room to spare, imports back to itself, and means what the
    /// program computes.
    fn check_random(seed: u64, program: bool) -> Result<(), String> {
        let Random {
            mut b,
            t,
            prog,
            dom,
            cod,
            mut rng,
        } = random(seed, program);
        let context = || format!("\n{t}\n{prog:?}");
        if t.dom() != dom || t.cod() != cod {
            return Err(format!("the boundary changed{}", context()));
        }
        props::has_no_room_to_spare(&t).map_err(|e| format!("{e}{}", context()))?;
        let again = b.import(t.clone());
        if b.build(again) != t {
            return Err(format!("importing changed the tape{}", context()));
        }
        means_what_it_computes(&t, &prog, &mut rng).map_err(|e| format!("{e}{}", context()))
    }

    #[test]
    fn random_drafts_build_tapes_that_mean_what_they_compute() {
        check_random_seeds(|seed| check_random(seed, false));
    }

    #[test]
    fn random_programs_build_tapes_that_mean_what_they_compute() {
        check_random_seeds(|seed| check_random(seed, true));
    }
}

/// Reading and writing.
mod read_and_write {
    use super::*;

    #[test]
    fn random_tapes_have_consistent_views() {
        check_random_seeds(|seed| props::views_are_consistent(&random_tape(seed)));
    }

    #[test]
    fn random_tapes_copy_through_a_checked_writer() {
        check_random_seeds(|seed| {
            let t = random_tape(seed);
            match t.map_ops(|op| op.clone()) {
                Ok(copy) if copy == t => Ok(()),
                Ok(copy) => Err(format!("the copy differs\n{t}\n---\n{copy}")),
                Err(e) => Err(format!("{e}\n{t}")),
            }
        });
    }
}

/// The well-formedness check.
mod check {
    use super::*;

    /// `parts` with one field changed at random: an index, a list end, or a
    /// target, to a small number.
    fn mutate(parts: &TapeParts<Op>, rng: &mut Rng) -> TapeParts<Op> {
        let mut p = parts.clone();
        let small = |rng: &mut Rng, n: usize| rng.below(n + 2) as u32;
        match rng.below(6) {
            0 if !p.args.is_empty() => {
                let k = rng.below(p.args.len());
                p.args[k] = dataflow::tape::Value(small(rng, 4));
            }
            1 if !p.outs.is_empty() => {
                let k = rng.below(p.outs.len());
                p.outs[k] = dataflow::tape::Value(small(rng, 4));
            }
            2 if !p.bound.is_empty() => {
                let k = rng.below(p.bound.len());
                p.bound[k] = dataflow::tape::NodeId(small(rng, p.nodes.len()));
            }
            3 if !p.nodes.is_empty() => {
                let k = rng.below(p.nodes.len());
                p.nodes[k].args_end = small(rng, p.args.len());
            }
            4 if !p.routes.is_empty() => {
                let k = rng.below(p.routes.len());
                p.routes[k].binds_end = small(rng, p.bound.len());
            }
            _ if !p.blocks.is_empty() => {
                let k = rng.below(p.blocks.len());
                p.blocks[k].routes_end = small(rng, p.routes.len());
            }
            _ => {}
        }
        p
    }

    #[test]
    fn random_mutations_never_panic_the_check() {
        check_random_seeds(|seed| {
            let t = random_tape(seed);
            let mut rng = Rng::new(seed);
            let mutated = mutate(t.as_parts(), &mut rng);
            let checked = catch_unwind(AssertUnwindSafe(|| Tape::new(mutated.clone())));
            match checked {
                Err(_) => Err(format!("Tape::new panics on\n{mutated:?}")),
                Ok(Err(_)) => Ok(()),
                Ok(Ok(accepted)) => {
                    let runs = catch_unwind(AssertUnwindSafe(|| {
                        for j in 0..accepted.entries().len() {
                            let sorts = accepted.input(dataflow::tape::InputId(j as u32)).to_vec();
                            let vals = rng.vals(&sorts);
                            eval_tape(&accepted, j, &vals, &mut Budget(200_000));
                        }
                    }));
                    runs.map_err(|_| format!("an accepted mutation does not run\n{accepted}"))
                }
            }
        });
    }
}

/// Compaction.
mod compaction {
    use super::*;

    /// The tape of `seed`, a random selection of rules, and the generator.
    fn random_rules(seed: u64) -> (Random, Rules) {
        let mut r = random(seed, seed % 4 == 1);
        let rules = rules_of_mask(r.rng.below(1 << Rule::ALL.len()));
        (r, rules)
    }

    #[test]
    fn random_passes_keep_well_formedness_meaning_and_size() {
        check_random_seeds(|seed| {
            let (mut r, rules) = random_rules(seed);
            let once = r.t.compact_step(rules).unwrap_or_else(|| r.t.clone());
            let fixpoint = r.t.compact_with(rules);
            for (what, out) in [("one pass", &once), ("fixpoint", &fixpoint)] {
                let context = |e: String| format!("{what} of {rules:?}: {e}\n{}\n---\n{out}", r.t);
                Tape::new(out.as_parts().clone()).map_err(context)?;
                means_what_it_computes(out, &r.prog, &mut r.rng).map_err(context)?;
                if let Some(k) = sizes(out)
                    .into_iter()
                    .zip(sizes(&r.t))
                    .position(|(a, b)| a > b)
                {
                    return Err(context(format!("array {k} grows")));
                }
            }
            Ok(())
        });
    }

    #[test]
    fn random_fixpoints_are_fixpoints() {
        check_random_seeds(|seed| {
            let (r, rules) = random_rules(seed);
            let fixpoint = r.t.compact_with(rules);
            match fixpoint.compact_step(rules) {
                None => Ok(()),
                Some(next) => Err(format!("{rules:?}\n{fixpoint}\n---\n{next}")),
            }
        });
    }

    #[test]
    fn random_rule_fixpoints_satisfy_their_postcondition() {
        check_random_seeds(|seed| {
            let t = random_tape(seed);
            for &rule in &Rule::ALL {
                let fixpoint = t.compact_with(Rules::NONE.with(rule));
                props::postcondition(rule)(&fixpoint)
                    .map_err(|e| format!("{rule:?}: {e}\n{fixpoint}"))?;
            }
            Ok(())
        });
    }

    #[test]
    fn random_renumbering_is_idempotent() {
        check_random_seeds(|seed| {
            let renumbered = random_tape(seed).compact_with(Rules::NONE);
            props::numbered_canonically(&renumbered)
        });
    }

    #[test]
    fn random_tapes_compact_to_compact_tapes() {
        check_random_seeds(|seed| {
            let compacted = random_tape(seed).compact();
            props::is_compact(&compacted).map_err(|e| format!("{e}\n{compacted}"))?;
            match compacted.compact() == compacted {
                true => Ok(()),
                false => Err(format!("compact is not idempotent on\n{compacted}")),
            }
        });
    }

    #[test]
    fn random_compactions_make_a_bounded_number_of_passes() {
        check_random_seeds(|seed| {
            let t = random_tape(seed);
            let p = t.as_parts();
            let size = p.blocks.len() + p.routes.len() + p.nodes.len() + p.params.len();
            let mut passes = 0;
            let mut tape = t.clone();
            while let Some(next) = tape.compact_step(Rules::ALL) {
                tape = next;
                passes += 1;
            }
            match passes <= size + 2 {
                true => Ok(()),
                false => Err(format!("{passes} passes for a size of {size}\n{t}")),
            }
        });
    }

    #[test]
    fn random_storage_orders_compact_alike() {
        check_random_seeds(|seed| {
            let t = random_tape(seed);
            let mut rng = Rng::new(seed);
            let reordered = Tape::new(reorder(t.as_parts(), |n| rng.below(n)))?;
            match reordered.compact() == t.compact() {
                true => Ok(()),
                false => Err(format!("{t}\n---\n{reordered}")),
            }
        });
    }
}

/// The laws that compaction turns into equalities, on random parts.
mod laws {
    use super::*;

    /// For seed `seed`, sides of the laws below with random parts, by name,
    /// which should compact to equal tapes:
    ///
    /// - the units and associativity of `;`, `⊕` and `⊗`;
    /// - `swap ; swap = id`;
    /// - `f ; copy = copy ; (f ⊗ f)` and `f ; discard = discard`, for `f` with
    ///   only deterministic operations and no split;
    /// - `case ; (f ⊕ f) ; merge = (id ⊗ discard) ; f`;
    /// - `(t ⊗ id) ; (id ⊗ s) = t ⊗ s = (id ⊗ s) ; (t ⊗ id)`, for `t` and `s`
    ///   with no split;
    /// - `(a ⊕ b) ; merge ; s = ((a ; s) ⊕ (b ; s)) ; merge`.
    fn laws(seed: u64) -> (Builder<Op>, Vec<(&'static str, Vec<Draft>)>) {
        let mut builder: Builder<Op> = Builder::new();
        let mut rng = Rng::new(seed);
        let fuel = 1 + rng.below(6);
        let mut g = G {
            b: &mut builder,
            rng: Rng::new(rng.next()),
            roundtrip: false,
            ops: OPS,
        };
        let mut laws = Vec::new();

        let dom = random_poly(&mut rng);
        let t = g.generate(&dom, fuel);
        let id = g.id(&dom);
        let before = g.compose(id, t.clone());
        let id = g.id(&t.2);
        let after = g.compose(t.clone(), id);
        laws.push(("units of ;", vec![t.0, before.0, after.0]));

        let a = g.generate(&dom, fuel);
        let b = g.generate(&a.2.clone(), fuel);
        let c = g.generate(&b.2.clone(), fuel);
        let ab = g.compose(a.clone(), b.clone());
        let left = g.compose(ab, c.clone());
        let bc = g.compose(b, c);
        let right = g.compose(a, bc);
        laws.push(("associativity of ;", vec![left.0, right.0]));

        let [a, b, c] = [0; 3].map(|_| {
            let dom = random_poly(&mut rng);
            g.generate(&dom, fuel)
        });
        let ab = g.sum(a.clone(), b.clone());
        let left = g.sum(ab, c.clone());
        let bc = g.sum(b, c);
        let right = g.sum(a.clone(), bc);
        laws.push(("associativity of ⊕", vec![left.0, right.0]));
        let zero = g.id(&Poly::zero());
        let before = g.sum(zero.clone(), a.clone());
        let after = g.sum(a.clone(), zero);
        laws.push(("units of ⊕", vec![a.0, before.0, after.0]));

        let [a, b, c] = [0; 3].map(|_| {
            let dom = Poly::from(mono(&random_mono(&mut rng)));
            g.generate(&dom, fuel / 2)
        });
        let ab = g.tensor(a.clone(), b.clone());
        let left = g.tensor(ab, c.clone());
        let bc = g.tensor(b, c);
        let right = g.tensor(a.clone(), bc);
        laws.push(("associativity of ⊗", vec![left.0, right.0]));
        let one = g.id(&poly(&[&[]]));
        let before = g.tensor(one.clone(), a.clone());
        let after = g.tensor(a.clone(), one);
        laws.push(("units of ⊗", vec![a.0, before.0, after.0]));

        let (p, q) = (random_poly(&mut rng), random_poly(&mut rng));
        let there = g.b.swap(p.clone(), q.clone());
        let back = g.b.swap(q.clone(), p.clone());
        let twice = g.b.compose(there, back).unwrap();
        let id = g.b.id(p + q);
        laws.push(("swap ; swap = id", vec![twice, id]));

        g.ops = DETERMINISTIC;
        let s = random_mono(&mut rng);
        let f = g.straight(&s, 1 + rng.below(3));
        g.ops = OPS;
        let c = monos(&f.2)[0].clone();
        let (m, n) = (s.len(), c.len());
        let copy = g.wiring(&c, (0..n).chain(0..n).collect());
        let left = g.compose(f.clone(), copy);
        let copy = g.wiring(&s, (0..m).chain(0..m).collect());
        let ff = g.tensor(f.clone(), f.clone());
        let right = g.compose(copy, ff);
        laws.push(("f ; copy = copy ; (f ⊗ f)", vec![left.0, right.0]));
        let discard = g.wiring(&c, vec![]);
        let left = g.compose(f, discard);
        let right = g.wiring(&s, vec![]);
        laws.push(("f ; discard = discard", vec![left.0, right.0]));

        let rest = random_mono(&mut rng);
        let f = g.generate(&Poly::from(mono(&rest)), fuel);
        let case = g.b.case(mono(&rest));
        let case = (case, P::Case(rest.len()), mono(&rest) + mono(&rest));
        let ff = g.sum(f.clone(), f.clone());
        let left = g.compose(case, ff);
        let merge = g.merge(&monos(&f.2));
        let left = g.compose(left, merge);
        let with_b = [rest.clone(), vec![B]].concat();
        let discard = g.wiring(&with_b, (0..rest.len()).collect());
        let right = g.compose(discard, f);
        laws.push((
            "case ; (f ⊕ f) ; merge = (id ⊗ discard) ; f",
            vec![left.0, right.0],
        ));

        let (x, y) = (random_mono(&mut rng), random_mono(&mut rng));
        let t = g.straight(&x, 1 + rng.below(3));
        let s = g.straight(&y, 1 + rng.below(3));
        let (tx, sy) = (monos(&t.2)[0].clone(), monos(&s.2)[0].clone());
        let t_first = g.whisker(&[], t.clone(), &y);
        let then_s = g.whisker(&tx, s.clone(), &[]);
        let left = g.compose(t_first, then_s);
        let middle = g.tensor(t.clone(), s.clone());
        let s_first = g.whisker(&x, s, &[]);
        let then_t = g.whisker(&[], t, &sy);
        let right = g.compose(s_first, then_t);
        laws.push(("interchange", vec![left.0, middle.0, right.0]));

        let s = random_mono(&mut rng);
        let [a, b] = [0; 2].map(|_| {
            let f = g.straight(&s, 1 + rng.below(3));
            let back = g.wiring(&monos(&f.2)[0], (0..s.len()).collect());
            g.compose(f, back)
        });
        let u = g.generate(&Poly::from(mono(&s)), fuel);
        let ab = g.sum(a.clone(), b.clone());
        let merge = g.merge(std::slice::from_ref(&s));
        let left = g.compose(ab, merge);
        let left = g.compose(left, u.clone());
        let merge = g.merge(&monos(&u.2));
        let au = g.compose(a, u.clone());
        let bu = g.compose(b, u);
        let both = g.sum(au, bu);
        let right = g.compose(both, merge);
        laws.push((
            "(a ⊕ b) ; merge ; s = ((a ; s) ⊕ (b ; s)) ; merge",
            vec![left.0, right.0],
        ));
        (builder, laws)
    }

    #[test]
    fn laws_compact_to_equal_tapes() {
        check_random_seeds(|seed| {
            let (b, laws) = laws(seed);
            for (law, sides) in laws {
                let tapes: Vec<Tape<Op>> = sides.into_iter().map(|d| b.build(d)).collect();
                let compacted: Vec<Tape<Op>> = tapes.iter().map(Tape::compact).collect();
                for (k, c) in compacted.iter().enumerate().skip(1) {
                    if *c != compacted[0] {
                        return Err(format!(
                            "{law}: side {k} compacts differently\n{}\n{}\n---\n{}\n{}",
                            tapes[0], compacted[0], tapes[k], c
                        ));
                    }
                }
            }
            Ok(())
        });
    }
}
