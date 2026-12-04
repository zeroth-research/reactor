//! Random tests: random drafts and programs, checked against the reference
//! semantics of the programs and against the properties in `common::props`.
//! Every property here is also checked by a fixed test, on the tapes of the
//! corpus.

mod common;

use base::poly::Boundary;
use common::random::*;
use common::*;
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
