//! String diagrams, stored as hypergraphs.
//!
//! A [`String`] is a hypergraph with a list of input vertices and a list
//! of output vertices. Each vertex is a value, labelled by its sort. Each
//! hyperedge applies the operation it is labelled with to the values of its
//! sources, and produces the values of its targets.
//!
//! # Invariants
//!
//! - **Typed**: the sources and targets of a hyperedge labelled `op` have the
//!   sorts of `op.dom()` and `op.cod()`, in order (see [`mono::Boundary`]).
//! - **Written once**: every vertex is either an input or a target of one
//!   hyperedge, exactly once.
//! - **Read once**: every vertex is either an output or a source of one
//!   hyperedge, exactly once.
//! - **In order**: a hyperedge reads only inputs and targets of earlier
//!   hyperedges.
//!
//! The vertices may be numbered in any order. An input may be an output.
//!
//! A diagram is built only from the basic diagrams and the combinators, which
//! keep the invariants.

use std::convert::Infallible;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;

use base::differentiable::Differentiable;
use base::mono::{self, Mono, Rest};
use base::poly;

use crate::hypergraph::{Hypergraph, Vertex};

/// A string diagram of operations of type `O`, applied to values whose sorts
/// are of type `S`.
///
/// Each operation reads values given to the diagram or produced by earlier
/// operations, and the diagram gives back some of its values, in order. Every
/// value is read exactly once, by an operation or as an output.
///
/// # Meaning
///
/// String diagrams are the morphisms of the free symmetric monoidal category
/// over the operations. Nothing is assumed of the operations.
///
/// # Equality
///
/// Two diagrams are equal when they apply the same operations, in the same
/// order, to the same values, and give back the same values. Operations are
/// compared in order, so diagrams that differ only in the order of
/// independent operations are not equal. Comparing and hashing take linear
/// time.
///
/// # Building
///
/// [`skip`](Self::skip), [`permutation`](Self::permutation) and
/// [`lift`](Self::lift) build the basic diagrams. [`then`](Self::then) and
/// [`tensor`](Self::tensor) combine diagrams in sequence and in parallel, and
/// [`Product`](std::iter::Product) takes the tensor product of any number of
/// them. The product with an identity carries values along beside a diagram.
///
/// For operations that have them, [`mono::Copy`], [`mono::Drop`] and [`Rest`]
/// build the diagram of one structural operation. [`mono::Skip`] is the
/// identity of one sort, for any operations.
#[derive(Clone, Debug)]
pub struct String<S, O> {
    /// The values, labelled by their sorts, and the operations applied to
    /// them.
    hypergraph: Hypergraph<S, O>,
    /// The input vertices, in order.
    inputs: Vec<Vertex>,
    /// The output vertices, in order.
    outputs: Vec<Vertex>,
}

impl<S, O> String<S, O> {
    /// The identity on `sorts`.
    pub fn skip(sorts: impl IntoIterator<Item = S>) -> Self {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(sorts);
        let outputs = inputs.clone();
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }

    /// The permutation from `sorts` that gives back its input at position
    /// `order[k]` as output `k`, and applies no operation.
    ///
    /// # Errors
    ///
    /// If `order` is not a permutation of the positions of `sorts`, a message
    /// giving the first reason it is not.
    pub fn permutation(
        sorts: impl IntoIterator<Item = S>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, std::string::String> {
        let identity = Self::skip(sorts);
        let n = identity.inputs.len();
        let mut given = vec![false; n];
        let mut outputs = Vec::with_capacity(n);
        for k in order {
            if k >= n {
                return Err(format!("position {k} is out of range: there are {n} sorts"));
            }
            if mem::replace(&mut given[k], true) {
                return Err(format!("position {k} is given twice"));
            }
            outputs.push(identity.inputs[k]);
        }
        if outputs.len() != n {
            return Err(format!(
                "the order gives {} positions, but there are {n} sorts",
                outputs.len()
            ));
        }
        Ok(Self {
            outputs,
            ..identity
        })
    }

    /// The diagram of `op` alone, from `op.dom()` to `op.cod()`.
    pub fn lift(op: O) -> Self
    where
        O: mono::Boundary<Gen = S>,
    {
        let mut hypergraph = Hypergraph::new();
        let inputs = hypergraph.add_vertices(op.dom());
        let outputs = hypergraph.add_vertices(op.cod());
        hypergraph.add_edge(op, inputs.iter().copied(), outputs.iter().copied());
        Self {
            hypergraph,
            inputs,
            outputs,
        }
    }

    /// The parallel composition `self ⊗ other`.
    ///
    /// Takes time linear in the size of `other`.
    #[must_use = "the composition is returned, and both diagrams consumed"]
    pub fn tensor(mut self, other: Self) -> Self {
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
    /// or in sorts, a message saying so, with the first position whose
    /// sorts differ.
    pub fn then(self, other: Self) -> Result<Self, std::string::String>
    where
        S: PartialEq,
    {
        if self.outputs.len() != other.inputs.len() {
            return Err(format!(
                "the first diagram has {} outputs, but the second has {} inputs",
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
                    "output {k} of the first diagram and input {k} of the second have different sorts"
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
}

impl<S: Clone + PartialEq, O> String<S, O> {
    /// The diagram from `sorts` that gives back its input at position `sources[k]` as
    /// output `k`, and applies no operation but copies and drops: each input copied as
    /// often as it is given back, by the copy of its sort, dropped when it is not given
    /// back, by the drop of its sort, and passed through when it is given back once.
    ///
    /// # Errors
    ///
    /// If a source is out of range, or the copy or the drop of a sort fails, a message
    /// saying so.
    pub fn wire(
        sorts: impl IntoIterator<Item = S>,
        sources: impl IntoIterator<Item = usize>,
    ) -> Result<Self, std::string::String>
    where
        O: mono::Copy<Gen = S> + mono::Drop<Gen = S>,
        <O as mono::Copy>::Error: Debug,
        <O as mono::Drop>::Error: Debug,
    {
        let sorts: Vec<S> = sorts.into_iter().collect();
        let sources: Vec<usize> = sources.into_iter().collect();
        // how many times each input is given back
        let mut uses = vec![0; sorts.len()];
        for &k in &sources {
            let Some(n) = uses.get_mut(k) else {
                return Err(format!(
                    "position {k} is out of range: there are {} sorts",
                    sorts.len()
                ));
            };
            *n += 1;
        }
        // the copies of each input, all of the first, then all of the second, and so on:
        // none by its drop, one as it is, and more by copying the last copy, again and
        // again
        let mut copies = Self::skip([]);
        for (sort, &n) in sorts.iter().zip(&uses) {
            let mut copied = match n {
                0 => <Self as mono::Drop>::drop(sort.clone())?,
                _ => Self::skip([sort.clone()]),
            };
            for k in 1..n {
                let copy = <Self as mono::Copy>::copy(sort.clone())?;
                let before = Self::skip(std::iter::repeat_n(sort.clone(), k - 1));
                copied = copied.then(before.tensor(copy))?;
            }
            copies = copies.tensor(copied);
        }
        // the position of the next unused copy of each input
        let mut next: Vec<usize> = (uses.iter())
            .scan(0, |offset, &n| {
                let first = *offset;
                *offset += n;
                Some(first)
            })
            .collect();
        let order: Vec<usize> = (sources.iter())
            .map(|&k| {
                next[k] += 1;
                next[k] - 1
            })
            .collect();
        let copied = mono::Boundary::cod(&copies);
        copies.then(Self::permutation(copied, order)?)
    }
}

impl<S, O> String<S, O> {
    /// What equality compares, whatever the numbering of the vertices.
    ///
    /// The first list holds the sorts of the vertices in the order they are
    /// written, by the inputs and then the targets of each hyperedge. The
    /// second holds the operations in order. The third holds the numbers of
    /// sources and of targets of each hyperedge, and then the vertices in the
    /// order they are read, by the sources of each hyperedge and then the
    /// outputs, each given by its position in the first.
    fn canonical(&self) -> (Vec<&S>, Vec<&O>, Vec<usize>) {
        let h = &self.hypergraph;
        let written = (self.inputs.iter()).chain(h.edges().flat_map(|e| h.targets(e)));
        let read = (h.edges().flat_map(|e| h.sources(e))).chain(&self.outputs);

        let mut sorts = Vec::with_capacity(h.vertex_count());
        let mut position = vec![0; h.vertex_count()];
        for (k, &v) in written.enumerate() {
            sorts.push(h.vertex_label(v));
            position[v.0] = k;
        }
        let operations = h.edges().map(|e| h.edge_label(e)).collect();
        let arities = h
            .edges()
            .flat_map(|e| [h.sources(e).len(), h.targets(e).len()]);
        let read = read.map(|v| position[v.0]);
        (sorts, operations, arities.chain(read).collect())
    }

    /// The hypergraph, the inputs and the outputs.
    #[cfg(test)]
    pub(super) fn parts(&self) -> (&Hypergraph<S, O>, &[Vertex], &[Vertex]) {
        (&self.hypergraph, &self.inputs, &self.outputs)
    }
}

/// Equal up to the numbering of the vertices.
impl<S: PartialEq, O: PartialEq> PartialEq for String<S, O> {
    fn eq(&self, other: &Self) -> bool {
        self.canonical() == other.canonical()
    }
}

impl<S: Eq, O: Eq> Eq for String<S, O> {}

/// Agrees with equality.
impl<S: Hash, O: Hash> Hash for String<S, O> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical().hash(state);
    }
}

/// The sorts of the inputs and of the outputs, so that a diagram can label a
/// hyperedge of another.
impl<S: Clone, O> mono::Boundary for String<S, O> {
    type Gen = S;

    fn dom(&self) -> Mono<S> {
        (self.inputs.iter())
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }

    fn cod(&self) -> Mono<S> {
        (self.outputs.iter())
            .map(|&v| self.hypergraph.vertex_label(v).clone())
            .collect()
    }
}

/// The tensor product `self ⊗ other`, as [`tensor`](Self::tensor).
impl<S, O> std::ops::Mul for String<S, O> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.tensor(other)
    }
}

/// The tensor product of diagrams, in order. The empty product is the identity on no
/// sorts.
impl<S, O> std::iter::Product for String<S, O> {
    fn product<I: Iterator<Item = Self>>(diagrams: I) -> Self {
        diagrams.fold(Self::skip([]), Self::tensor)
    }
}

/// The identity of `x`, which is no operation, and never fails.
impl<S: Clone, O> mono::Skip for String<S, O> {
    type Error = Infallible;

    fn skip(x: S) -> Result<Self, Self::Error> {
        Ok(Self::skip([x]))
    }
}

// The other structural diagrams of a single sort `x`, each the structural operation of
// `x` of the same name, alone. A diagram fails where its operation does, with the
// operation's error, written by `Debug`.

/// The diagram `I -> T(x)` of the rate at rest of `x`.
impl<S, O> Rest for String<S, O>
where
    O: Rest<Gen = S>,
    O::Error: Debug,
    S: Clone + Differentiable<Tangent = S>,
{
    type Error = std::string::String;

    fn rest(x: S) -> Result<Self, Self::Error> {
        O::rest(x).map(Self::lift).map_err(|e| format!("{:?}", e))
    }
}

/// The diagram `x -> x ⊗ x` of the copy of `x`.
impl<S, O> mono::Copy for String<S, O>
where
    O: mono::Copy<Gen = S>,
    O::Error: Debug,
    S: Clone,
{
    type Error = std::string::String;

    fn copy(x: S) -> Result<Self, Self::Error> {
        O::copy(x).map(Self::lift).map_err(|e| format!("{:?}", e))
    }
}

/// The diagram `x -> I` of the dropping of `x`.
impl<S, O> mono::Drop for String<S, O>
where
    O: mono::Drop<Gen = S>,
    O::Error: Debug,
    S: Clone,
{
    type Error = std::string::String;

    fn drop(x: S) -> Result<Self, Self::Error> {
        O::drop(x).map(Self::lift).map_err(|e| format!("{:?}", e))
    }
}

// The structural diagrams of a whole summand `x`: the tensor product of the structural
// diagrams of its sorts, in order, failing where the first of them does.

/// The identity of `x`, which is no operation, and never fails.
impl<S: Clone, O> poly::Skip for String<S, O> {
    type Error = std::string::String;

    fn skip(x: Mono<S>) -> Result<Self, Self::Error> {
        Ok(Self::skip(x))
    }
}

/// The diagram `I -> T(x)` of the rates at rest of `x`.
impl<S, O> poly::Rest for String<S, O>
where
    O: Rest<Gen = S>,
    O::Error: Debug,
    S: Clone + Differentiable<Tangent = S>,
{
    type Error = std::string::String;

    fn rest(x: Mono<S>) -> Result<Self, Self::Error> {
        x.into_iter().map(<Self as Rest>::rest).product()
    }
}

/// The diagram `x -> I` of the dropping of `x`.
impl<S, O> poly::Drop for String<S, O>
where
    O: mono::Drop<Gen = S>,
    O::Error: Debug,
    S: Clone,
{
    type Error = std::string::String;

    fn drop(x: Mono<S>) -> Result<Self, Self::Error> {
        x.into_iter().map(<Self as mono::Drop>::drop).product()
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests of string diagrams, which read their vertices, hyperedges, inputs
    //! and outputs. The tests that need only the public API are in
    //! `tests/string.rs`.

    use base::mono;
    use base::mono::{Copy, Drop, Mono};

    use super::String;
    use crate::fixtures::{Bool, Diagram, Int, Key, Op, Run, Sort, Value, ints, lift};
    use crate::hypergraph::{Hypergraph, Vertex};

    /// Whether the invariants of `d` hold.
    fn is_well_formed<O: mono::Boundary<Gen = Sort>>(d: &String<Sort, O>) -> bool {
        let (h, inputs, outputs) = d.parts();
        let has = |vertices: &[Vertex], sorts: Mono<Sort>| {
            (vertices.iter().map(|&v| h.vertex_label(v))).eq(sorts.iter())
        };
        let n = h.vertex_count();
        let (mut written, mut read) = (vec![0; n], vec![0; n]);
        for v in inputs {
            written[v.0] += 1;
        }
        for e in h.edges() {
            let (op, sources, targets) = (h.edge_label(e), h.sources(e), h.targets(e));
            let in_order = sources.iter().all(|v| written[v.0] > 0);
            if !in_order || !has(sources, op.dom()) || !has(targets, op.cod()) {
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

    /// The sorts of the vertices of a diagram, the numbers of its inputs, its
    /// hyperedges (each an operation, its sources and its targets), and the numbers
    /// of its outputs.
    type Parts<'a> = (
        &'a [Sort],
        &'a [usize],
        &'a [(Op, &'a [usize], &'a [usize])],
        &'a [usize],
    );

    /// The vertices with the numbers `numbers`.
    fn vertices(numbers: &[usize]) -> Vec<Vertex> {
        numbers.iter().map(|&v| Vertex(v)).collect()
    }

    /// The diagram of these parts.
    fn diagram((sorts, inputs, edges, outputs): Parts) -> Diagram {
        let mut h = Hypergraph::new();
        h.add_vertices(sorts.iter().copied());
        for &(op, sources, targets) in edges {
            h.add_edge(op, vertices(sources), vertices(targets));
        }
        String {
            hypergraph: h,
            inputs: vertices(inputs),
            outputs: vertices(outputs),
        }
    }

    /// Checks that `d` has these parts, under their numbering, where `==` compares
    /// diagrams up to it, and that they satisfy the invariants.
    #[track_caller]
    fn assert_parts(d: &Diagram, parts: Parts) {
        assert_eq!(d.parts(), diagram(parts).parts());
        assert!(is_well_formed(d));
    }

    /// The identity on a list of sorts.
    mod identity {
        use super::*;

        #[test]
        fn has_one_vertex_per_sort_both_input_and_output() {
            let d = Diagram::skip([Int, Bool]);
            assert_parts(&d, (&[Int, Bool], &[0, 1], &[], &[0, 1]));
        }

        #[test]
        fn of_no_sorts_is_empty() {
            assert_parts(&Diagram::skip([]), (&[], &[], &[], &[]));
        }

        #[test]
        fn gives_back_its_inputs() {
            let d = Diagram::skip([Int, Int]);
            assert_eq!(d.run(&ints(&[1, 2])), ints(&[1, 2]));
        }
    }

    /// Permutations of a list of sorts.
    mod permutation {
        use super::*;

        #[test]
        fn output_k_is_the_input_at_position_k_of_the_order() {
            let d = Diagram::permutation([Int, Bool, Int], [2, 0, 1]).unwrap();
            assert_parts(&d, (&[Int, Bool, Int], &[0, 1, 2], &[], &[2, 0, 1]));
            let values = [Value::Int(1), Value::Bool(true), Value::Int(3)];
            assert_eq!(d.run(&values), [values[2], values[0], values[1]]);
        }
    }

    /// The diagram of one operation.
    mod lift {
        use super::*;

        #[test]
        fn reads_the_inputs_and_writes_the_outputs() {
            let d = lift(Op::DivMod);
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::DivMod, &[0, 1], &[2, 3])];
            assert_parts(&d, (&[Int; 4], &[0, 1], edges, &[2, 3]));
            assert_eq!(d.run(&ints(&[7, 2])), ints(&[3, 1]));
        }

        #[test]
        fn of_an_operation_that_reads_nothing_has_no_inputs() {
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::Const(3), &[], &[0])];
            assert_parts(&lift(Op::Const(3)), (&[Int], &[], edges, &[0]));
        }

        #[test]
        fn of_an_operation_that_writes_nothing_has_no_outputs() {
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::Drop(Bool), &[0], &[])];
            assert_parts(&lift(Op::Drop(Bool)), (&[Bool], &[0], edges, &[]));
        }

        #[test]
        fn of_a_diagram_is_a_diagram_of_diagrams() {
            let inner = lift(Op::Lt).then(lift(Op::Not)).unwrap();
            let outer = String::lift(inner);
            assert!(is_well_formed(&outer));
            assert_eq!(outer.run(&ints(&[1, 2])), [Value::Bool(false)]);
        }
    }

    /// The structural operations, as diagrams.
    mod structural {
        use super::*;

        #[test]
        fn a_copy_is_one_hyperedge() {
            let d = Diagram::copy(Int).unwrap();
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::Copy(Int), &[0], &[1, 2])];
            assert_parts(&d, (&[Int; 3], &[0], edges, &[1, 2]));
            assert_eq!(d.run(&ints(&[5])), ints(&[5, 5]));
        }

        #[test]
        fn a_drop_is_one_hyperedge() {
            let d = Diagram::drop(Int).unwrap();
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::Drop(Int), &[0], &[])];
            assert_parts(&d, (&[Int], &[0], edges, &[]));
            assert_eq!(d.run(&ints(&[5])), []);
        }
    }

    /// Parallel composition.
    mod tensor {
        use super::*;

        #[test]
        fn puts_the_second_diagram_after_the_first() {
            let d = lift(Op::Neg).tensor(lift(Op::Lt));
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Neg, &[0], &[1]), (Op::Lt, &[2, 3], &[4])];
            let sorts = &[Int, Int, Int, Int, Bool];
            assert_parts(&d, (sorts, &[0, 2, 3], edges, &[1, 4]));
            assert_eq!(
                d.run(&ints(&[1, 2, 3])),
                [Value::Int(-1), Value::Bool(true)]
            );
        }

        #[test]
        fn with_a_first_diagram_without_inputs() {
            let d = lift(Op::Const(1)).tensor(lift(Op::Neg));
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Const(1), &[], &[0]), (Op::Neg, &[1], &[2])];
            assert_parts(&d, (&[Int; 3], &[1], edges, &[0, 2]));
        }

        #[test]
        fn with_identities_carries_values_before_and_after() {
            let d = (Diagram::skip([Bool]).tensor(lift(Op::Neg))).tensor(Diagram::skip([Key]));
            let edges: &[(Op, &[usize], &[usize])] = &[(Op::Neg, &[1], &[2])];
            let sorts = &[Bool, Int, Int, Key];
            assert_parts(&d, (sorts, &[0, 1, 3], edges, &[0, 2, 3]));
        }
    }

    /// Sequential composition.
    mod then {
        use super::*;

        #[test]
        fn makes_each_output_of_the_first_one_with_an_input_of_the_second() {
            let d = lift(Op::Add).then(lift(Op::Neg)).unwrap();
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Add, &[0, 1], &[2]), (Op::Neg, &[2], &[3])];
            assert_parts(&d, (&[Int; 4], &[0, 1], edges, &[3]));
            assert_eq!(d.run(&ints(&[2, 3])), ints(&[-5]));
        }

        #[test]
        fn follows_the_order_of_the_outputs() {
            let d = (lift(Op::DivMod))
                .then(Diagram::permutation([Int, Int], [1, 0]).unwrap())
                .and_then(|d| d.then(lift(Op::Lt)))
                .unwrap();
            assert!(is_well_formed(&d));
            // 7 = 2 · 3 + 1, and 1 < 3.
            assert_eq!(d.run(&ints(&[7, 2])), [Value::Bool(true)]);
        }

        #[test]
        fn an_input_given_back_by_the_second_is_an_output_of_the_first() {
            let second = Diagram::skip([Int]).tensor(lift(Op::Neg));
            let d = lift(Op::DivMod).then(second).unwrap();
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::DivMod, &[0, 1], &[2, 3]), (Op::Neg, &[3], &[4])];
            assert_parts(&d, (&[Int; 5], &[0, 1], edges, &[2, 4]));
        }

        #[test]
        fn a_value_copied_is_read_once_by_the_copy() {
            let d = (Diagram::copy(Int).unwrap()).then(lift(Op::Add)).unwrap();
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Copy(Int), &[0], &[1, 2]), (Op::Add, &[1, 2], &[3])];
            assert_parts(&d, (&[Int; 4], &[0], edges, &[3]));
            assert_eq!(d.run(&ints(&[4])), ints(&[8]));
        }
    }

    /// Equality and hashing, up to the numbering of the vertices.
    mod equality {
        use super::*;
        use std::hash::{BuildHasher, RandomState};

        /// The diagram `x, y ↦ -(x + y)`, where the values `x`, `y`, `x + y` and
        /// `-(x + y)` are the vertices `order[0]`, ..., `order[3]`.
        fn add_neg(order: [usize; 4]) -> Diagram {
            let [x, y, sum, opposite] = order;
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Add, &[x, y], &[sum]), (Op::Neg, &[sum], &[opposite])];
            diagram((&[Int; 4], &[x, y], edges, &[opposite]))
        }

        #[test]
        fn diagrams_numbered_otherwise_are_equal_and_hash_alike() {
            let (a, b) = (add_neg([0, 1, 2, 3]), add_neg([3, 1, 0, 2]));
            assert_ne!(a.parts(), b.parts());
            assert_eq!(a, b);
            let state = RandomState::new();
            assert_eq!(state.hash_one(&a), state.hash_one(&b));
        }

        #[test]
        fn the_sorts_move_with_the_vertices() {
            let a = diagram((&[Int, Bool], &[0, 1], &[], &[0, 1]));
            let b = diagram((&[Bool, Int], &[1, 0], &[], &[1, 0]));
            assert_eq!(a, b);
        }

        #[test]
        fn different_sources_are_not_equal() {
            let a = add_neg([0, 1, 2, 3]);
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Add, &[1, 0], &[2]), (Op::Neg, &[2], &[3])];
            assert_ne!(a, diagram((&[Int; 4], &[0, 1], edges, &[3])));
        }
    }

    /// Compositions of every kind keep the invariants, and run as their parts.
    mod invariants {
        use super::*;

        /// Diagrams from two integers to two integers.
        fn diagrams() -> Vec<Diagram> {
            let twice = || Diagram::copy(Int).unwrap();
            vec![
                Diagram::skip([Int, Int]),
                Diagram::permutation([Int, Int], [1, 0]).unwrap(),
                lift(Op::DivMod),
                lift(Op::Add).then(twice()).unwrap(),
                lift(Op::Neg).tensor(Diagram::skip([Int])),
                (Diagram::drop(Int).unwrap()).tensor(twice()),
                (Diagram::drop(Int).unwrap())
                    .tensor(Diagram::drop(Int).unwrap())
                    .then(lift(Op::Const(3)).tensor(lift(Op::Const(4))))
                    .unwrap(),
            ]
        }

        #[test]
        fn hold_for_every_sequence_and_product_of_two() {
            for f in diagrams() {
                for g in diagrams() {
                    let sequence = f.clone().then(g.clone()).unwrap();
                    assert!(is_well_formed(&sequence), "{sequence:?}");
                    let x = ints(&[7, 2]);
                    // The remainder by zero is not defined.
                    let y = f.run(&x);
                    if y[1] != Value::Int(0) {
                        assert_eq!(sequence.run(&x), g.run(&y));
                    }
                    let product = f.clone().tensor(g.clone());
                    assert!(is_well_formed(&product), "{product:?}");
                    assert_eq!(
                        product.run(&ints(&[7, 2, 5, 3])),
                        [f.run(&ints(&[7, 2])), g.run(&ints(&[5, 3]))].concat()
                    );
                }
            }
        }
    }

    /// The check of the invariants that the tests use.
    mod is_well_formed {
        use super::*;

        #[track_caller]
        fn assert_ill_formed(parts: Parts) {
            assert!(!is_well_formed(&diagram(parts)));
        }

        #[test]
        fn a_vertex_is_written_once() {
            assert_ill_formed((&[Int], &[], &[], &[0]));
            assert_ill_formed((&[Int], &[0, 0], &[], &[0]));
            assert_ill_formed((&[Int], &[0], &[(Op::Const(1), &[], &[0])], &[0]));
        }

        #[test]
        fn a_vertex_is_read_once() {
            assert_ill_formed((&[Int], &[0], &[], &[]));
            assert_ill_formed((&[Int], &[0], &[], &[0, 0]));
            assert_ill_formed((&[Int, Int], &[0], &[(Op::Add, &[0, 0], &[1])], &[1]));
        }

        #[test]
        fn a_vertex_is_written_before_it_is_read() {
            let edges: &[(Op, &[usize], &[usize])] =
                &[(Op::Neg, &[1], &[2]), (Op::Neg, &[0], &[1])];
            assert_ill_formed((&[Int; 3], &[0], edges, &[2]));
        }

        #[test]
        fn a_hyperedge_has_the_sorts_of_its_operation() {
            assert_ill_formed((&[Bool, Int], &[0], &[(Op::Neg, &[0], &[1])], &[1]));
            assert_ill_formed((&[Int, Bool], &[0], &[(Op::Neg, &[0], &[1])], &[1]));
        }
    }

    mod wire {
        use super::*;

        #[test]
        fn gives_back_each_input_at_its_sources_copied_and_dropped() {
            // the second, the first, and the second again
            let d = Diagram::wire([Int, Int], [1, 0, 1]).unwrap();
            assert_eq!(d.run(&ints(&[5, 7])), ints(&[7, 5, 7]));
            // the first dropped
            let d = Diagram::wire([Int, Int], [1]).unwrap();
            assert_eq!(d.run(&ints(&[5, 7])), ints(&[7]));
            // the first copied three times
            let d = Diagram::wire([Int], [0, 0, 0]).unwrap();
            assert_eq!(d.run(&ints(&[5])), ints(&[5, 5, 5]));
            // each once, in order: the identity
            let d = Diagram::wire([Int, Int], [0, 1]).unwrap();
            assert_eq!(d, Diagram::skip([Int, Int]));
        }

        #[test]
        fn fails_out_of_range_or_where_a_sort_is_not_copied_or_dropped() {
            assert!(Diagram::wire([Int], [1]).is_err());
            assert!(Diagram::wire([Key], [0, 0]).is_err());
            assert!(Diagram::wire([Key], []).is_err());
            assert!(Diagram::wire([Key], [0]).is_ok());
        }
    }
}
