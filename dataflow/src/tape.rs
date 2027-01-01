//! Tapes, stored as hypergraphs.
//!
//! A [`Tape`] is a hypergraph with a list of input vertices and a list of
//! output vertices. Each vertex is a point that a run may reach, labelled by
//! the summand of the values it holds there, a word of sorts. Each hyperedge
//! is a step, which takes a run from one of its sources to one of its targets.
//!
//! # Invariants
//!
//! - **Typed**: the sources and targets of a hyperedge with the step `d` at
//!   the offset `k` have the summands `l ⊗ m ⊗ r`, for each summand `m` of
//!   `d.dom()` and of `d.cod()`, in order (see [`poly::Boundary`]), for the
//!   same words `l` and `r`, where `l` has `k` sorts.
//! - **Written once**: every vertex is either an input or a target of one
//!   hyperedge, exactly once.
//! - **Read once**: every vertex is either an output or a source of one
//!   hyperedge, exactly once.
//! - **In order**: a hyperedge reads only inputs and targets of earlier
//!   hyperedges, so a run visits hyperedges in their order.
//!
//! The vertices may be numbered in any order. An input may be an output.
//!
//! A tape is built only from the basic tapes and the combinators, which keep
//! the invariants.

use std::convert::Infallible;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;

use base::mono::Mono;
use base::poly::{self, Fold, Poly, Skip};

use crate::hypergraph::{Hypergraph, Vertex};

/// A step of type `D` in its place among the values of a summand: it reads the
/// values at the positions `offset .. offset + n` of each summand it is taken
/// from, where `n` is the length of that summand of its domain, writes its own
/// in their place, and passes the others as they are, the identity on all but
/// its own.
///
/// Its sources and targets have the summands `l ⊗ m ⊗ r`, one for each summand
/// `m` of the domain and of the codomain of the step, for the same words `l`
/// and `r`, with `offset` the length of `l`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Frame<D> {
    /// The step.
    step: D,
    /// The number of values before those it reads and writes.
    offset: usize,
}

/// A tape, which is a program that takes steps of type `D` on values whose
/// sorts are of type `S`.
///
/// A run enters the tape at one summand of its domain, with a value of each
/// sort of that summand. Each step it takes reads the values it holds, at one
/// summand of the domain of the step, and leaves it with others, at one
/// summand of its codomain. It leaves the tape at one summand of the codomain
/// of the tape, with the values it holds then.
///
/// Every point is reached in one way and left in one way. A program branches
/// only through a step with several summands in its codomain, and paths join
/// only through a step with several in its domain.
///
/// # Meaning
///
/// Tapes are the morphisms of the free symmetric monoidal category over the
/// steps, with the sum `⊕` as its product. Nothing is assumed of the steps.
///
/// # Equality
///
/// Two tapes are equal when they take the same steps, in the same order,
/// between the same points, entered and left at the same summands. Steps are
/// compared in order, so tapes that differ only in the order of independent
/// steps are not equal. Comparing and hashing take linear time.
///
/// # Building
///
/// [`skip`](Self::skip), [`permutation`](Self::permutation) and
/// [`lift`](Self::lift) build the basic tapes. [`then`](Self::then) and
/// [`sum`](Self::sum) combine tapes in sequence and side by side, and
/// [`Sum`](std::iter::Sum) takes the sum of any number of them.
///
/// For steps that have it, [`Fold`] builds the tape of one step that joins two
/// equal summands. A branch is a test, then the sum of the tapes to run in
/// each case, then a fold. [`Skip`] is the identity of one summand, for any
/// steps.
///
/// [`whisker`](Self::whisker) carries values along every summand, and
/// [`tensor`](Self::tensor) runs two tapes on separate values, for any steps.
#[derive(Clone, Debug)]
pub struct Tape<S, D> {
    /// The points, labelled by their summands, and the steps between them, each in its
    /// place among the values.
    hypergraph: Hypergraph<Mono<S>, Frame<D>>,
    /// The input vertices, in order.
    inputs: Vec<Vertex>,
    /// The output vertices, in order.
    outputs: Vec<Vertex>,
}

impl<S, D> Tape<S, D> {
    /// The identity on `summands`.
    pub fn skip(summands: impl IntoIterator<Item = Mono<S>>) -> Self {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(summands);
        let outputs = inputs.clone();
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }

    /// The permutation from `summands` that leaves at summand `k` when
    /// entered at summand `order[k]`, and takes no step.
    ///
    /// # Errors
    ///
    /// If `order` is not a permutation of the positions of `summands`, a
    /// message giving the first reason it is not.
    pub fn permutation(
        summands: impl IntoIterator<Item = Mono<S>>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, String> {
        let identity = Self::skip(summands);
        let n = identity.inputs.len();
        let mut given = vec![false; n];
        let mut outputs = Vec::with_capacity(n);
        for k in order {
            if k >= n {
                return Err(format!(
                    "position {k} is out of range: there are {n} summands"
                ));
            }
            if mem::replace(&mut given[k], true) {
                return Err(format!("position {k} is given twice"));
            }
            outputs.push(identity.inputs[k]);
        }
        if outputs.len() != n {
            return Err(format!(
                "the order gives {} positions, but there are {n} summands",
                outputs.len()
            ));
        }
        Ok(Self {
            outputs,
            ..identity
        })
    }

    /// The tape of the step `d` alone, from `d.dom()` to `d.cod()`, once converted into a
    /// step.
    pub fn lift(d: impl Into<D>) -> Self
    where
        D: poly::Boundary<Gen = S>,
    {
        let d = d.into();
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(d.dom());
        let outputs = hypergraph.add_vertices(d.cod());
        let frame = Frame { step: d, offset: 0 };
        hypergraph.add_edge(frame, inputs.iter().copied(), outputs.iter().copied());
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }

    /// The sum `self ⊕ other`.
    ///
    /// Takes time linear in the size of `other`.
    #[must_use = "the sum is returned, and both tapes consumed"]
    pub fn sum(mut self, other: Self) -> Self {
        // The vertices of `other` are numbered after those of `self`.
        let n = self.hypergraph.vertex_count();
        let shift = |v: Vertex| Vertex(n + v.0);
        self.inputs.extend(other.inputs.into_iter().map(shift));
        self.outputs.extend(other.outputs.into_iter().map(shift));
        self.hypergraph = self.hypergraph.disjoint_union(other.hypergraph);
        self
    }

    /// The sequential composition `self ; other`.
    ///
    /// Takes time linear in the size of `other`.
    ///
    /// # Errors
    ///
    /// If the outputs of `self` and the inputs of `other` differ in number,
    /// or in summands, a message saying so, with the first position whose
    /// summands differ.
    pub fn then(self, other: Self) -> Result<Self, String>
    where
        S: PartialEq,
    {
        if self.outputs.len() != other.inputs.len() {
            return Err(format!(
                "the first tape has {} outputs, but the second has {} inputs",
                self.outputs.len(),
                other.inputs.len()
            ));
        }
        // Output `k` of `self` and input `k` of `other` become one vertex, and
        // `glue` maps each input of `other` to its output of `self`. Each such
        // vertex is written once, in `self`, and read once, in `other`.
        let mut glue = vec![None; other.hypergraph.vertex_count()];
        for (k, (&a, &b)) in self.outputs.iter().zip(&other.inputs).enumerate() {
            if self.hypergraph.vertex_label(a) != other.hypergraph.vertex_label(b) {
                return Err(format!(
                    "output {k} of the first tape and input {k} of the second have different summands"
                ));
            }
            glue[b.0] = Some(a);
        }
        let (hypergraph, map) = self.hypergraph.attach(other.hypergraph, glue);
        Ok(Self {
            hypergraph,
            inputs: self.inputs,
            outputs: other.outputs.into_iter().map(|v| map[v.0]).collect(),
        })
    }

    /// The tape `left ⊗ self ⊗ right`, which carries values of the sorts `left`
    /// and `right` along every summand, before and after its own.
    ///
    /// Each summand gets the sorts `left` before its own and `right` after, and
    /// each step moves right by the length of `left`: the steps themselves do not
    /// change, as a step is the identity on all but its own values.
    ///
    /// Takes time linear in the size of the tape times the number of sorts
    /// carried.
    #[must_use = "the whiskered tape is returned, and the tape consumed"]
    pub fn whisker(
        self,
        left: impl IntoIterator<Item = S>,
        right: impl IntoIterator<Item = S>,
    ) -> Self
    where
        S: Clone,
    {
        let (left, right): (Vec<S>, Vec<S>) =
            (left.into_iter().collect(), right.into_iter().collect());
        let n = left.len();
        let hypergraph = self.hypergraph.map(
            |summand| {
                (left.iter().cloned())
                    .chain(summand)
                    .chain(right.iter().cloned())
                    .collect()
            },
            |Frame { step, offset }| Frame {
                step,
                offset: offset + n,
            },
        );
        Self { hypergraph, ..self }
    }

    /// The product `self ⊗ other`, which runs `self` on the values before and
    /// then `other` on those after.
    ///
    /// For `self` from `A` to `B` and `other` from `C` to `D`, it goes from
    /// `A ⊗ C` to `B ⊗ D`. The summands of `A ⊗ C` are the products of one of
    /// `A` and one of `C`, in lexicographic order, so that
    /// `(a ⊕ b) ⊗ (c ⊕ d) = a ⊗ c ⊕ a ⊗ d ⊕ b ⊗ c ⊕ b ⊗ d`.
    ///
    /// The product is `(self ▷ C) ; (B ◁ other)`. Here `self ▷ C` is a copy of
    /// `self` for each summand of `C`, [carried](Self::whisker) after its
    /// values, and `B ◁ other` is a copy of `other` for each summand of `B`,
    /// carried before them. Steps are only moved, never changed.
    ///
    /// # Laws
    ///
    /// The identity on the summand `I` is the unit. The product is associative,
    /// and distributes over a sum on its left, up to the order of independent
    /// steps, which equality compares.
    ///
    /// The product does not preserve composition, even up to that order, since
    /// it copies steps. A step of `other` is there once for each summand of
    /// `B`, so running `other` first gives another tape.
    ///
    /// Takes time linear in the size of the result.
    ///
    /// # Errors
    ///
    /// None: the permutations and compositions it builds always fit.
    pub fn tensor(self, other: Self) -> Result<Self, String>
    where
        D: Clone,
        S: Clone + PartialEq,
    {
        let (a, b) = (poly::Boundary::dom(&self), poly::Boundary::cod(&self));
        let c = poly::Boundary::dom(&other);
        // The summands of `A ⊗ C` form a table, with a row for each summand of
        // `A` and a column for each of `C`. The product lists it by rows, as
        // `a₁c₁ ⊕ a₁c₂ ⊕ a₂c₁ ⊕ a₂c₂`. The copies of `self`, one for each
        // summand of `C`, list it by columns, as `a₁c₁ ⊕ a₂c₁ ⊕ a₁c₂ ⊕ a₂c₂`.
        //
        // This gives the positions in the list by rows, in the order of the
        // list by columns.
        let by_columns = |rows: usize, columns: usize| {
            (0..columns).flat_map(move |j| (0..rows).map(move |i| i * columns + j))
        };
        let group_by_c = Self::permutation(
            (a.iter()).flat_map(|a| c.iter().map(move |c| a.clone() * c.clone())),
            by_columns(a.len(), c.len()),
        )?;
        let first = (c.iter())
            .map(|c| self.clone().whisker(Mono::unit(), c.clone()))
            .sum::<Self>();
        // The copies of `self` leave at the summands of `B ⊗ C` still grouped
        // by those of `C`, and each copy of `other` starts from those of one
        // summand of `B`.
        let group_by_b =
            Self::permutation(poly::Boundary::cod(&first), by_columns(c.len(), b.len()))?;
        let second = (b.iter())
            .map(|b| other.clone().whisker(b.clone(), Mono::unit()))
            .sum::<Self>();
        group_by_c.then(first)?.then(group_by_b)?.then(second)
    }
}

impl<S, D> Tape<S, D> {
    /// What equality compares, whatever the numbering of the vertices.
    ///
    /// The first list holds the summands of the vertices in the order they are
    /// written, by the inputs and then the targets of each hyperedge. The
    /// second holds the steps in order. The third holds the numbers of
    /// sources and of targets of each hyperedge, and then the vertices in the
    /// order they are read, by the sources of each hyperedge and then the
    /// outputs, each given by its position in the first.
    fn canonical(&self) -> (Vec<&[S]>, Vec<&Frame<D>>, Vec<usize>) {
        let h = &self.hypergraph;
        let written = (self.inputs.iter()).chain(h.edges().flat_map(|e| h.targets(e)));
        let read = (h.edges().flat_map(|e| h.sources(e))).chain(&self.outputs);

        let mut summands = Vec::with_capacity(h.vertex_count());
        let mut position = vec![0; h.vertex_count()];
        for (k, &v) in written.enumerate() {
            summands.push(h.vertex_label(v).as_slice());
            position[v.0] = k;
        }
        let steps = h.edges().map(|e| h.edge_label(e)).collect();
        let arities = h
            .edges()
            .flat_map(|e| [h.sources(e).len(), h.targets(e).len()]);
        let read = read.map(|v| position[v.0]);
        (summands, steps, arities.chain(read).collect())
    }

    /// The hypergraph, with each step and its offset, the inputs and the outputs.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(super) fn parts(&self) -> (Hypergraph<Mono<S>, (D, usize)>, &[Vertex], &[Vertex])
    where
        S: Clone,
        D: Clone,
    {
        let hypergraph =
            (self.hypergraph.clone()).map(|summand| summand, |frame| (frame.step, frame.offset));
        (hypergraph, &self.inputs, &self.outputs)
    }
}

/// Equal up to the numbering of the vertices.
impl<S: PartialEq, D: PartialEq> PartialEq for Tape<S, D> {
    fn eq(&self, other: &Self) -> bool {
        self.canonical() == other.canonical()
    }
}

impl<S: Eq, D: Eq> Eq for Tape<S, D> {}

/// Agrees with equality.
impl<S: Hash, D: Hash> Hash for Tape<S, D> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical().hash(state);
    }
}

/// The summands of the inputs and of the outputs, so that a tape can label a
/// hyperedge of another.
impl<S: Clone, D> poly::Boundary for Tape<S, D> {
    type Gen = S;

    fn dom(&self) -> Poly<S> {
        (self.inputs.iter())
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }

    fn cod(&self) -> Poly<S> {
        (self.outputs.iter())
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }
}

/// The sum `self ⊕ other`, as [`Tape::sum`].
impl<S, D> std::ops::Add for Tape<S, D> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.sum(other)
    }
}

/// The sum of tapes, in order. The empty sum is the identity on no summands.
impl<S, D> std::iter::Sum for Tape<S, D> {
    fn sum<I: Iterator<Item = Self>>(tapes: I) -> Self {
        tapes.fold(Self::skip([]), |sum, tape| sum.sum(tape))
    }
}

/// The identity of `x`, which is no step, and never fails.
impl<S: Clone, D> Skip for Tape<S, D> {
    type Error = Infallible;

    fn skip(x: Mono<S>) -> Result<Self, Self::Error> {
        Ok(Self::skip([x]))
    }
}

/// The tape `x ⊕ x -> x` of the fold of `x`, which is the step of that fold
/// alone. It fails where the fold of the steps does, with its error, written
/// by `Debug`.
impl<S, D> Fold for Tape<S, D>
where
    D: Fold<Gen = S>,
    D::Error: Debug,
    S: Clone,
{
    type Error = String;

    fn fold(x: Mono<S>) -> Result<Self, String> {
        D::fold(x).map(Self::lift).map_err(|e| format!("{e:?}"))
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests of tapes, which read their vertices, hyperedges, inputs and
    //! outputs. A whole program built through the public API
    //! alone is in `tests/tape.rs`.

    use base::mono;
    use base::mono::{Copy, Drop, Mono};
    use base::poly::{self, Fold, Poly, Skip};

    use super::{Frame, Tape};
    use crate::fixtures::{
        Bool, Diagram, Int, Key, Op, Sort, Step, T, Value, ints, lift, run, run_from, test,
        test_between,
    };
    use crate::hypergraph::{Hypergraph, Vertex};

    /// The summands of the vertices of a tape, the numbers of its inputs, its
    /// hyperedges (each a step, its offset, its sources and its targets), and the
    /// numbers of its outputs.
    type Parts<'a> = (
        &'a [Mono<Sort>],
        &'a [usize],
        &'a [(Step, usize, &'a [usize], &'a [usize])],
        &'a [usize],
    );

    /// The vertices with the numbers `numbers`.
    fn vertices(numbers: &[usize]) -> Vec<Vertex> {
        numbers.iter().map(|&v| Vertex(v)).collect()
    }

    /// The tape of these parts.
    fn tape((summands, inputs, edges, outputs): Parts) -> T {
        let mut h = Hypergraph::new();
        h.add_vertices(summands.iter().cloned());
        for (step, offset, sources, targets) in edges {
            let frame = Frame {
                step: step.clone(),
                offset: *offset,
            };
            h.add_edge(frame, vertices(sources), vertices(targets));
        }
        Tape {
            hypergraph: h,
            inputs: vertices(inputs),
            outputs: vertices(outputs),
        }
    }

    /// Checks that `t` has these parts, under their numbering, where `==` compares
    /// tapes up to it, and that they satisfy the invariants.
    #[track_caller]
    fn assert_parts(t: &T, parts: Parts) {
        assert_eq!(t.parts(), tape(parts).parts());
        assert!(is_well_formed(t));
    }

    /// Whether the invariants of `t` hold.
    fn is_well_formed(t: &T) -> bool {
        let (h, inputs, outputs) = t.parts();
        let n = h.vertex_count();
        let (mut written, mut read) = (vec![0; n], vec![0; n]);
        for v in inputs {
            written[v.0] += 1;
        }
        for e in h.edges() {
            let ((step, offset), sources, targets) = (h.edge_label(e), h.sources(e), h.targets(e));
            let in_order = sources.iter().all(|v| written[v.0] > 0);
            // each endpoint, with the summand of the step it has, all with the same values
            // before and after those of the step
            let (dom, cod) = (poly::Boundary::dom(step), poly::Boundary::cod(step));
            let ends: Vec<_> = (sources.iter().zip(dom.iter()))
                .chain(targets.iter().zip(cod.iter()))
                .map(|(&v, m)| (h.vertex_label(v).as_slice(), m.as_slice()))
                .collect();
            let sides: Vec<_> = (ends.iter())
                .map(|&(label, m)| {
                    let fits =
                        label.len() >= offset + m.len() && &label[*offset..offset + m.len()] == m;
                    fits.then(|| (&label[..*offset], &label[offset + m.len()..]))
                })
                .collect();
            let typed = sources.len() == dom.len()
                && targets.len() == cod.len()
                && sides.iter().all(|side| side.is_some() && *side == sides[0]);
            if !in_order || !typed {
                return false;
            }
            for v in sources {
                read[v.0] += 1;
            }
            for v in targets {
                written[v.0] += 1;
            }
        }
        for v in outputs {
            read[v.0] += 1;
        }
        written.iter().chain(&read).all(|&times| times == 1)
    }

    /// The domain and codomain of `t`.
    fn boundary(t: &T) -> (Poly<Sort>, Poly<Sort>) {
        (poly::Boundary::dom(t), poly::Boundary::cod(t))
    }

    /// The merge of `n` summands `p`.
    fn merge(p: Mono<Sort>, n: usize) -> T {
        T::lift(Step::Merge(p, n))
    }

    /// `true`, then these integers.
    fn if_true(values: &[i64]) -> Vec<Value> {
        [vec![Value::Bool(true)], ints(values)].concat()
    }

    /// `false`, then these integers.
    fn if_false(values: &[i64]) -> Vec<Value> {
        [vec![Value::Bool(false)], ints(values)].concat()
    }

    /// The tapes that take no step.
    mod no_step {
        use super::*;

        #[test]
        fn the_identity_has_one_vertex_per_summand() {
            let t = T::skip([mono![Int, Bool], mono![]]);
            assert_parts(&t, (&[mono![Int, Bool], mono![]], &[0, 1], &[], &[0, 1]));
            assert_eq!(run_from(&t, 1, &[]), (1, vec![]));
        }

        #[test]
        fn skip_is_the_identity_of_any_summand() {
            for x in [mono![], mono![Int, Bool], mono![Key]] {
                assert_eq!(<T as Skip>::skip(x.clone()).unwrap(), T::skip([x]));
            }
        }

        #[test]
        fn the_identity_takes_the_summands_of_a_polynomial() {
            let p = mono![Int] + mono![Bool];
            assert_eq!(T::skip(p), T::skip([mono![Int], mono![Bool]]));
        }

        #[test]
        fn a_permutation_leaves_at_k_when_entered_at_position_k_of_the_order() {
            let summands = [mono![Int], mono![Bool], mono![]];
            let t = T::permutation(summands.clone(), [2, 0, 1]).unwrap();
            assert_parts(&t, (&summands, &[0, 1, 2], &[], &[2, 0, 1]));
            assert_eq!(run_from(&t, 0, &ints(&[5])), (1, ints(&[5])));
        }

        #[test]
        fn swapping_back_is_the_identity() {
            let swap = |p, q| T::permutation([p, q], [1, 0]).unwrap();
            let t = swap(mono![Int], mono![Bool]).then(swap(mono![Bool], mono![Int]));
            assert_eq!(t.unwrap(), T::skip([mono![Int], mono![Bool]]));
        }

        #[test]
        fn an_order_that_is_no_permutation_says_why() {
            let error = |order: &[usize]| {
                T::permutation([mono![Int], mono![Int]], order.iter().copied()).unwrap_err()
            };
            assert_eq!(
                error(&[0, 2]),
                "position 2 is out of range: there are 2 summands"
            );
            assert_eq!(error(&[0, 0]), "position 0 is given twice");
            assert_eq!(
                error(&[1]),
                "the order gives 1 positions, but there are 2 summands"
            );
        }
    }

    /// The tape of one step.
    mod one_step {
        use super::*;

        #[test]
        fn of_a_diagram_has_one_input_and_one_output() {
            let step = Step::Run(lift(Op::Lt));
            let summands = &[mono![Int, Int], mono![Bool]];
            let t = T::lift(step.clone());
            assert_parts(&t, (summands, &[0], &[(step, 0, &[0], &[1])], &[1]));
        }

        #[test]
        fn of_a_test_has_two_outputs() {
            let step = test_between(mono![], mono![Int]);
            let summands = &[mono![Bool, Int], mono![Int], mono![Int]];
            let t = T::lift(step.clone());
            assert_parts(&t, (summands, &[0], &[(step, 0, &[0], &[1, 2])], &[1, 2]));
            assert_eq!(run_from(&t, 0, &if_true(&[5])), (0, ints(&[5])));
            assert_eq!(run_from(&t, 0, &if_false(&[5])), (1, ints(&[5])));
        }

        #[test]
        fn of_a_merge_has_as_many_inputs_as_it_merges() {
            let p = mono![Int];
            let edges: &[(Step, usize, &[usize], &[usize])] =
                &[(Step::Merge(p.clone(), 3), 0, &[0, 1, 2], &[3])];
            let t = merge(p.clone(), 3);
            assert_parts(
                &t,
                (
                    &[p.clone(), p.clone(), p.clone(), p],
                    &[0, 1, 2],
                    edges,
                    &[3],
                ),
            );
            assert_eq!(run_from(&t, 2, &ints(&[5])), (0, ints(&[5])));
        }

        #[test]
        fn of_a_fold_joins_two_summands() {
            let x = mono![Int, Bool];
            let edges: &[(Step, usize, &[usize], &[usize])] =
                &[(Step::Merge(x.clone(), 2), 0, &[0, 1], &[2])];
            let summands = &[x.clone(), x.clone(), x.clone()];
            assert_parts(&T::fold(x).unwrap(), (summands, &[0, 1], edges, &[2]));
        }

        #[test]
        fn a_fold_fails_where_that_of_the_steps_does() {
            assert_eq!(
                T::fold(mono![Int, Key]).unwrap_err(),
                "\"a key is not folded\""
            );
        }

        #[test]
        fn a_merge_of_no_summand_is_entered_nowhere() {
            let p = mono![Int];
            let t = merge(p.clone(), 0);
            let edges: &[(Step, usize, &[usize], &[usize])] =
                &[(Step::Merge(p.clone(), 0), 0, &[], &[0])];
            assert_parts(&t, (&[p], &[], edges, &[0]));
            // A run entered beside it never takes it.
            let beside = t.sum(run(lift(Op::Neg)));
            assert_eq!(run_from(&beside, 0, &ints(&[5])), (1, ints(&[-5])));
        }

        #[test]
        fn of_a_string_diagram_needs_no_step_type() {
            let t: Tape<Sort, Diagram> = Tape::lift(lift(Op::Lt));
            assert_eq!(poly::Boundary::cod(&t), mono![Bool].into());
        }
    }

    /// Tapes side by side.
    mod sum {
        use super::*;

        #[test]
        fn puts_the_second_tape_after_the_first() {
            let t = T::lift(test()).sum(run(lift(Op::Neg)));
            let summands = &[mono![Bool], mono![], mono![], mono![Int], mono![Int]];
            let edges: &[(Step, usize, &[usize], &[usize])] = &[
                (test(), 0, &[0], &[1, 2]),
                (Step::Run(lift(Op::Neg)), 0, &[3], &[4]),
            ];
            assert_parts(&t, (summands, &[0, 3], edges, &[1, 2, 4]));
            assert_eq!(run_from(&t, 0, &[Value::Bool(false)]), (1, vec![]));
            assert_eq!(run_from(&t, 1, &ints(&[5])), (2, ints(&[-5])));
        }

        #[test]
        fn is_associative_and_the_empty_tape_is_its_unit() {
            let [a, b, c] = [T::lift(test()), run(lift(Op::Neg)), merge(mono![Bool], 2)];
            let left = a.clone().sum(b.clone()).sum(c.clone());
            assert_eq!(left, a.clone().sum(b.sum(c)));
            assert_eq!(T::skip([]).sum(a.clone()), a);
            assert_eq!(a.clone().sum(T::skip([])), a);
        }

        #[test]
        fn of_an_iterator_sums_in_order() {
            let [a, b, c] = [T::lift(test()), run(lift(Op::Neg)), merge(mono![Bool], 2)];
            let sum: T = [a.clone(), b.clone(), c.clone()].into_iter().sum();
            assert_eq!(sum, a.sum(b).sum(c));
            assert_eq!([].into_iter().sum::<T>(), T::skip([]));
        }

        #[test]
        fn is_written_with_plus() {
            let [a, b] = [T::lift(test()), run(lift(Op::Neg))];
            assert_eq!(a.clone() + b.clone(), a.sum(b));
        }

        #[test]
        fn of_tapes_that_may_fail_is_the_first_failure() {
            let orders = [[1, 0], [0, 0]];
            let tapes = orders.map(|order| T::permutation([mono![Int], mono![Int]], order));
            let sum: Result<T, String> = tapes.into_iter().sum();
            assert_eq!(sum.unwrap_err(), "position 0 is given twice");
        }
    }

    /// Tapes in sequence.
    mod then {
        use super::*;

        #[test]
        fn makes_each_output_of_the_first_one_with_an_input_of_the_second() {
            let t = T::lift(test()).then(merge(mono![], 2)).unwrap();
            let edges: &[(Step, usize, &[usize], &[usize])] = &[
                (test(), 0, &[0], &[1, 2]),
                (Step::Merge(mono![], 2), 0, &[1, 2], &[3]),
            ];
            let summands = &[mono![Bool], mono![], mono![], mono![]];
            assert_parts(&t, (summands, &[0], edges, &[3]));
            assert_eq!(run_from(&t, 0, &[Value::Bool(false)]), (0, vec![]));
        }

        #[test]
        fn is_associative_and_the_identity_is_its_unit() {
            let [a, b, c] = [run(lift(Op::Lt)), T::lift(test()), merge(mono![], 2)];
            let left = (a.clone().then(b.clone())).and_then(|ab| ab.then(c.clone()));
            let right = (b.clone().then(c)).and_then(|bc| a.then(bc));
            assert_eq!(left.unwrap(), right.unwrap());
            let (dom, cod) = boundary(&b);
            assert_eq!(T::skip(dom).then(b.clone()).unwrap(), b);
            assert_eq!(b.clone().then(T::skip(cod)).unwrap(), b);
        }

        #[test]
        fn of_a_test_its_branches_and_a_fold_runs_the_branch_of_the_test() {
            // From x and y, the first gives x, and the second y + y.
            let first = run(Diagram::skip([Int]).tensor(Diagram::drop(Int).unwrap()));
            let double = Diagram::copy(Int).unwrap().then(lift(Op::Add)).unwrap();
            let second = run(Diagram::drop(Int).unwrap().tensor(double));
            let test = T::lift(test_between(mono![], mono![Int, Int]));
            let t = (test.then(first.sum(second)))
                .and_then(|t| t.then(T::fold(mono![Int]).unwrap()))
                .unwrap();
            assert!(is_well_formed(&t));
            assert_eq!(
                boundary(&t),
                (mono![Bool, Int, Int].into(), mono![Int].into())
            );
            assert_eq!(run_from(&t, 0, &if_true(&[5, 7])), (0, ints(&[5])));
            assert_eq!(run_from(&t, 0, &if_false(&[5, 7])), (0, ints(&[14])));
        }

        #[test]
        fn a_merge_of_a_merge_is_not_the_merge_of_three() {
            let p = mono![Int];
            let id = || T::skip([mono![Int]]);
            let first = (merge(p.clone(), 2).sum(id())).then(merge(p.clone(), 2));
            let second = (id().sum(merge(p.clone(), 2))).then(merge(p.clone(), 2));
            assert_ne!(first.clone().unwrap(), second.unwrap());
            assert_ne!(first.unwrap(), merge(p, 3));
        }

        #[test]
        fn of_different_lengths_says_so() {
            assert_eq!(
                T::lift(test()).then(run(lift(Op::Neg))).unwrap_err(),
                "the first tape has 2 outputs, but the second has 1 inputs"
            );
        }

        #[test]
        fn of_different_summands_gives_the_first_position() {
            let p = T::skip([mono![Int], mono![Int, Bool]]);
            let q = T::skip([mono![Int], mono![Bool, Int]]);
            assert_eq!(
                p.then(q).unwrap_err(),
                "output 1 of the first tape and input 1 of the second have different summands"
            );
        }
    }

    /// Values carried along every summand.
    mod whisker {
        use super::*;

        /// Reads a boolean and an integer, and gives the opposite of the integer if
        /// the boolean is true, and the integer itself if not.
        fn opposite_if() -> T {
            let test = test_between(mono![], mono![Int]);
            let branches = run(lift(Op::Neg)).sum(T::skip([mono![Int]]));
            (T::lift(test).then(branches))
                .and_then(|t| t.then(merge(mono![Int], 2)))
                .unwrap()
        }

        /// `t` with values of the sorts `l` and `r` carried along.
        fn whisker(t: T, l: Mono<Sort>, r: Mono<Sort>) -> T {
            t.whisker(l, r)
        }

        #[test]
        fn adds_the_sorts_to_every_vertex_and_whiskers_every_step() {
            let t = T::lift(test()).then(merge(mono![], 2)).unwrap();
            let t = whisker(t, mono![Int], mono![Bool, Int]);
            let p = mono![Int, Bool, Int];
            let edges: &[(Step, usize, &[usize], &[usize])] = &[
                (test(), 1, &[0], &[1, 2]),
                (Step::Merge(mono![], 2), 1, &[1, 2], &[3]),
            ];
            let summands = &[mono![Int, Bool, Bool, Int], p.clone(), p.clone(), p];
            assert_parts(&t, (summands, &[0], edges, &[3]));
        }

        #[test]
        fn runs_with_the_values_passed_along() {
            let t = whisker(opposite_if(), mono![Int], mono![Int]);
            assert!(is_well_formed(&t));
            let values = |b, x: i64| {
                let [before, x, after] = [1, x, 2].map(Value::Int);
                vec![before, Value::Bool(b), x, after]
            };
            assert_eq!(run_from(&t, 0, &values(true, 5)), (0, ints(&[1, -5, 2])));
            assert_eq!(run_from(&t, 0, &values(false, 5)), (0, ints(&[1, 5, 2])));
        }

        #[test]
        fn by_nothing_changes_nothing() {
            assert_eq!(whisker(opposite_if(), mono![], mono![]), opposite_if());
        }

        #[test]
        fn twice_is_once_by_both() {
            let inner = whisker(opposite_if(), mono![Int], mono![Bool]);
            assert_eq!(
                whisker(inner, mono![Bool], mono![Int]),
                whisker(opposite_if(), mono![Bool, Int], mono![Bool, Int])
            );
        }

        #[test]
        fn of_a_sequence_and_of_a_sum_is_that_of_the_whiskers() {
            let whisker = |t: T| whisker(t, mono![Bool], mono![Int]);
            let (a, b) = (T::lift(test()), merge(mono![], 2));
            assert_eq!(
                whisker(a.clone().then(b.clone()).unwrap()),
                whisker(a.clone()).then(whisker(b.clone())).unwrap()
            );
            assert_eq!(
                whisker(a.clone().sum(b.clone())),
                whisker(a).sum(whisker(b))
            );
        }
    }

    /// Two tapes on separate values.
    mod tensor {
        use super::*;

        /// `a ⊗ b`.
        fn tensor(a: &T, b: &T) -> T {
            a.clone().tensor(b.clone()).unwrap()
        }

        /// Tapes with no step, one or several, and with no summand, one or
        /// several, on either side.
        fn tapes() -> Vec<T> {
            let test_before = || T::lift(test_between(mono![], mono![Int]));
            let opposite_or_same = run(lift(Op::Neg)).sum(T::skip([mono![Int]]));
            vec![
                T::skip([]),
                T::skip([mono![]]),
                T::permutation([mono![Int], mono![Bool]], [1, 0]).unwrap(),
                run(lift(Op::DivMod)),
                run(lift(Op::Lt)).then(T::lift(test())).unwrap(),
                merge(mono![Int], 2),
                merge(mono![Bool], 0),
                T::lift(test()).sum(merge(mono![], 2)),
                (test_before().then(opposite_or_same))
                    .and_then(|t| t.then(merge(mono![Int], 2)))
                    .unwrap(),
            ]
        }

        /// Some values of the sorts `x`.
        fn values(x: &Mono<Sort>) -> Vec<Vec<Value>> {
            x.iter().fold(vec![vec![]], |all, sort| {
                let of_sort = match sort {
                    Bool => [Value::Bool(true), Value::Bool(false)],
                    _ => [Value::Int(3), Value::Int(8)],
                };
                (all.iter())
                    .flat_map(|values| of_sort.map(|v| [&values[..], &[v]].concat()))
                    .collect()
            })
        }

        /// The products of a summand of `p` and one of `q`, in lexicographic order.
        fn product(p: &Poly<Sort>, q: &Poly<Sort>) -> Poly<Sort> {
            (p.iter())
                .flat_map(|x| q.iter().map(move |y| x.clone() * y.clone()))
                .collect()
        }

        #[test]
        fn of_two_tests_has_the_second_for_each_outcome_of_the_first() {
            let (first, second) = (T::lift(test()), T::lift(test_between(mono![Int], mono![])));
            let edges: &[(Step, usize, &[usize], &[usize])] = &[
                (test(), 0, &[0], &[1, 2]),
                (test_between(mono![Int], mono![]), 0, &[1], &[3, 4]),
                (test_between(mono![Int], mono![]), 0, &[2], &[5, 6]),
            ];
            let (whole, half, end) = (mono![Bool, Int, Bool], mono![Int, Bool], mono![Int]);
            let summands = &[
                whole,
                half.clone(),
                half,
                end.clone(),
                end.clone(),
                end.clone(),
                end,
            ];
            let expected = tape((summands, &[0], edges, &[3, 4, 5, 6]));
            assert_eq!(tensor(&first, &second), expected);
        }

        #[test]
        fn has_the_first_for_each_summand_the_second_starts_from() {
            let opposite = Step::Run(lift(Op::Neg));
            let p = mono![Int, Bool];
            let edges: &[(Step, usize, &[usize], &[usize])] = &[
                (opposite.clone(), 0, &[0], &[2]),
                (opposite, 0, &[1], &[3]),
                (Step::Merge(mono![Bool], 2), 1, &[2, 3], &[4]),
            ];
            let summands = &[p.clone(), p.clone(), p.clone(), p.clone(), p];
            let expected = tape((summands, &[0, 1], edges, &[4]));
            let t = tensor(&run(lift(Op::Neg)), &merge(mono![Bool], 2));
            assert_eq!(t, expected);
        }

        #[test]
        fn of_identities_is_the_identity_in_lexicographic_order() {
            let first = T::skip([mono![Int], mono![Bool]]);
            let second = T::skip([mono![], mono![Int], mono![Bool, Bool]]);
            let expected = T::skip([
                mono![Int],
                mono![Int, Int],
                mono![Int, Bool, Bool],
                mono![Bool],
                mono![Bool, Int],
                mono![Bool, Bool, Bool],
            ]);
            assert_eq!(tensor(&first, &second), expected);
        }

        #[test]
        fn goes_between_the_products_of_the_boundaries() {
            for a in &tapes() {
                for b in &tapes() {
                    let t = tensor(a, b);
                    assert!(is_well_formed(&t));
                    let ((p, p2), (q, q2)) = (boundary(a), boundary(b));
                    assert_eq!(boundary(&t), (product(&p, &q), product(&p2, &q2)));
                }
            }
        }

        #[test]
        fn runs_both_tapes_each_on_its_own_values() {
            for a in &tapes() {
                for b in &tapes() {
                    let t = tensor(a, b);
                    let ((p, _), (q, q2)) = (boundary(a), boundary(b));
                    for (i, x) in p.iter().enumerate() {
                        for (j, y) in q.iter().enumerate() {
                            for u in values(x) {
                                for v in values(y) {
                                    let (k, mut result) = run_from(a, i, &u);
                                    let (l, after) = run_from(b, j, &v);
                                    result.extend(after);
                                    assert_eq!(
                                        run_from(&t, i * q.len() + j, &[&u[..], &v].concat()),
                                        (k * q2.len() + l, result)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn with_the_identity_of_the_empty_summand_changes_nothing() {
            let unit = T::skip([mono![]]);
            for t in &tapes() {
                assert_eq!(&tensor(t, &unit), t);
                assert_eq!(&tensor(&unit, t), t);
            }
        }

        #[test]
        fn with_no_summand_has_no_summand() {
            let none = T::skip([]);
            for t in &tapes() {
                assert_eq!(boundary(&tensor(t, &none)), (Poly::zero(), Poly::zero()));
                assert_eq!(boundary(&tensor(&none, t)), (Poly::zero(), Poly::zero()));
            }
        }

        #[test]
        fn with_identities_is_the_whisker() {
            let [l, r] = [mono![Int, Bool], mono![Bool]];
            let [before, after] = [&l, &r].map(|x| T::skip([x.clone()]));
            for t in &tapes() {
                let whiskered = t.clone().whisker(l.clone(), r.clone());
                assert_eq!(tensor(&tensor(&before, t), &after), whiskered);
            }
        }

        #[test]
        fn running_the_second_first_is_not_the_product() {
            let (a, b) = (T::lift(test()), run(lift(Op::Neg)));
            let second = tensor(&T::skip([mono![Bool]]), &b);
            let first = tensor(&a, &T::skip([mono![Int]]));
            let other = second.then(first).unwrap();
            // The opposite is taken once, before the test, and not in each branch.
            assert_eq!(other.parts().0.edges().len(), 2);
            assert_eq!(tensor(&a, &b).parts().0.edges().len(), 3);
        }

        #[test]
        fn is_associative_only_up_to_the_order_of_steps() {
            let a = T::skip([mono![Int], mono![Bool]]);
            let b = T::lift(test());
            let (left, right) = (tensor(&tensor(&a, &b), &b), tensor(&a, &tensor(&b, &b)));
            assert_ne!(left, right);
            let steps = |t: &T| {
                let h = t.parts().0;
                let mut steps: Vec<_> = (h.edges())
                    .map(|e| format!("{:?}", h.edge_label(e)))
                    .collect();
                steps.sort();
                steps
            };
            assert_eq!(steps(&left), steps(&right));
            assert_eq!(boundary(&left), boundary(&right));
        }
    }

    /// Equality and hashing, up to the numbering of the vertices.
    mod equality {
        use super::*;
        use std::hash::{BuildHasher, RandomState};

        #[test]
        fn tapes_numbered_otherwise_are_equal() {
            let summands = &[mono![], mono![Bool], mono![]];
            let t = tape((summands, &[1], &[(test(), 0, &[1], &[2, 0])], &[2, 0]));
            assert!(is_well_formed(&t));
            assert_ne!(t.parts(), T::lift(test()).parts());
            assert_eq!(t, T::lift(test()));
        }

        #[test]
        fn tapes_numbered_otherwise_hash_alike() {
            let hash = |numbers: [usize; 2]| {
                let mut h = Hypergraph::new();
                let mut summands = [mono![Int, Int], mono![Int, Int]];
                summands[numbers[1]] = mono![Bool];
                h.add_vertices(summands);
                let [input, output] = numbers.map(Vertex);
                let frame = Frame {
                    step: lift(Op::Lt),
                    offset: 0,
                };
                h.add_edge(frame, [input], [output]);
                state().hash_one(Tape {
                    hypergraph: h,
                    inputs: vec![input],
                    outputs: vec![output],
                })
            };
            assert_eq!(hash([0, 1]), hash([1, 0]));
        }

        /// One state for every hash of a test.
        fn state() -> &'static RandomState {
            static STATE: std::sync::OnceLock<RandomState> = std::sync::OnceLock::new();
            STATE.get_or_init(RandomState::new)
        }

        #[test]
        fn different_steps_and_different_summands_are_not_equal() {
            assert_ne!(run(lift(Op::Const(1))), run(lift(Op::Const(2))));
            assert_ne!(T::skip([mono![Int]]), T::skip([mono![Bool]]));
            assert_ne!(T::skip([mono![], mono![]]), T::skip([mono![]]));
        }

        /// A step from this many summands to this many, all empty, that is equal to
        /// every other.
        #[derive(Debug)]
        struct Alike(usize, usize);

        impl PartialEq for Alike {
            fn eq(&self, _: &Self) -> bool {
                true
            }
        }

        impl poly::Boundary for Alike {
            type Gen = Sort;

            fn dom(&self) -> Poly<Sort> {
                std::iter::repeat_n(mono![], self.0).collect()
            }

            fn cod(&self) -> Poly<Sort> {
                std::iter::repeat_n(mono![], self.1).collect()
            }
        }

        #[test]
        fn different_boundaries_are_not_equal_even_if_the_steps_are() {
            let lift = |dom, cod| Tape::<Sort, Alike>::lift(Alike(dom, cod));
            assert_eq!(lift(1, 2), lift(1, 2));
            assert_ne!(lift(1, 0), lift(0, 1));
            assert_ne!(lift(1, 2), lift(2, 1));
        }

        #[test]
        fn outcomes_exchanged_are_not_equal() {
            let swap = T::permutation([mono![], mono![]], [1, 0]).unwrap();
            assert_ne!(T::lift(test()).then(swap).unwrap(), T::lift(test()));
        }
    }
}
