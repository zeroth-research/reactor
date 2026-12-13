use super::Term;
use super::Wire;
use base::differentiable::Differentiable;
use base::mono;
use base::mono::{Boundary, Init, Mono, Rest, Skip};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Debug;
use std::vec;
use theory::{Differential, Sequential};

#[derive(Debug, Clone)]
pub struct Block<T, S> {
    terms: Vec<Term<T, S>>,
    read: Vec<Wire<S>>,
    write: Vec<Wire<S>>,
}

impl<T, S> Block<T, S> {
    pub fn iter(&self) -> impl Iterator<Item = &Term<T, S>> {
        self.terms.iter()
    }

    /// Returns a reference to the *read interface* of the block.
    ///
    /// The read interface lists, in declared order, the wires provided
    /// externally to the block: its inputs, which no term writes.
    pub fn read(&self) -> &[Wire<S>] {
        self.read.as_slice()
    }

    /// Returns a reference to the *write interface* of the block.
    ///
    /// The write interface lists, in declared order, the wires the block
    /// exposes: its outputs, each written by a term. Other wires the terms
    /// write are local to the block.
    pub fn write(&self) -> &[Wire<S>] {
        self.write.as_slice()
    }

    /// Return a reference to the n-th term in the block
    pub fn get(&self, n: usize) -> Option<&Term<T, S>> {
        self.terms.get(n)
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn empty() -> Self {
        Self {
            terms: Vec::new(),
            read: Vec::new(),
            write: Vec::new(),
        }
    }
}

/// A block is a morphism from its read interface to its write interface: the
/// domain is the tuple of the sorts of [`Block::read`], the codomain that of
/// [`Block::write`], both in their declared order, so the ports of the
/// boundary are positional in the same order as the wires.
///
/// It is a single product on either side, hence a [monomial
/// boundary](base::mono::Boundary), and a [polynomial
/// boundary](base::poly::Boundary) by the blanket implementation.
impl<T, S: Clone> Boundary for Block<T, S> {
    type Gen = S;

    fn dom(&self) -> Mono<S> {
        self.read.iter().map(|w| w.dtype().clone()).collect()
    }

    fn cod(&self) -> Mono<S> {
        self.write.iter().map(|w| w.dtype().clone()).collect()
    }
}

/// The tensor product `a ⊗ b` of blocks, side by side: the disjoint union of their
/// graphs. The inputs, outputs and terms of `a` are followed by those of `b`, so that its
/// domain is `dom(a) ⊗ dom(b)` and its codomain `cod(a) ⊗ cod(b)`, as for [`Mono`]. Each
/// wire of `b` that `a` has too is replaced by a new wire of its sort, the same for each
/// of its occurrences, so that the two factors share no wire.
impl<T, S: Clone> std::ops::Mul for Block<T, S> {
    type Output = Self;

    fn mul(mut self, other: Self) -> Self {
        // the wires of a block are its inputs and the outputs of its terms: collect
        // those of `self`, against which the wires of `other` may clash
        let ours: HashSet<&Wire<S>> = self
            .read
            .iter()
            .chain(self.terms.iter().flat_map(|t| t.write()))
            .collect();
        // walk the wires of `other` likewise, its inputs then the outputs of its terms, and
        // map each that `self` has too to a new wire of its sort
        let clashing: HashMap<Wire<S>, Wire<S>> = other
            .read
            .iter()
            .chain(other.terms.iter().flat_map(|t| t.write()))
            .filter(|w| ours.contains(w))
            .map(|w| (w.clone(), Wire::new(w.dtype().clone())))
            .collect();
        // a clashing wire is replaced by a clone of its new wire, and any other is moved
        // as it is
        let rename = |w: Wire<S>| match clashing.get(&w) {
            Some(new) => new.clone(),
            None => w,
        };

        // append the terms of `other`, each with its wires renamed, then its inputs and
        // its outputs, renamed alike
        self.terms
            .extend(other.terms.into_iter().map(|t| t.rewire(rename)));
        self.read.extend(other.read.into_iter().map(rename));
        self.write.extend(other.write.into_iter().map(rename));
        self
    }
}

/// The tensor product of blocks, in order. The empty product is [`Block::empty`].
impl<T, S: Clone> std::iter::Product for Block<T, S> {
    fn product<I: Iterator<Item = Self>>(blocks: I) -> Self {
        blocks.fold(Block::empty(), |a, b| a * b)
    }
}

impl<'a, T, S> IntoIterator for &'a Block<T, S> {
    type Item = &'a Term<T, S>;
    type IntoIter = std::slice::Iter<'a, Term<T, S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.terms.iter()
    }
}

impl<T, S> IntoIterator for Block<T, S> {
    type Item = Term<T, S>;
    type IntoIter = vec::IntoIter<Term<T, S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.terms.into_iter()
    }
}

impl<T, S> Block<T, S>
where
    S: Clone + Debug,
{
    /// Builds a block of `terms` with the declared read and write
    /// interfaces, which are kept **as given**: the domain is the sorts of
    /// `read` and the codomain the sorts of `write`, in their order. Nothing
    /// is inferred; the terms are checked against the interfaces:
    ///
    /// - every wire a term reads is an input in `read` or written by an
    ///   earlier term,
    /// - no term writes an input, and no wire is written twice,
    /// - every output in `write` is written by a term.
    ///
    /// Inputs need not be read; inputs and outputs are unique. Wires the
    /// terms write but `write` does not list are local to the block.
    ///
    /// `terms` are *fallible* elements, mirroring the standard library's
    /// `FromIterator<Result<A, E>> for Result<V, E>`: the first `Err`
    /// short-circuits and is returned as the block's error. Terms over a
    /// convertible theory (`U: Into<T>`) are embedded into `T`. Infallible
    /// sources wrap their terms with `.map(Ok)`. The error type is fixed to
    /// `String`, the crate's uniform error model, so that `Ok` needs no
    /// annotation at infallible call sites.
    pub fn new<U, R, W, V>(read: R, write: W, terms: V) -> Result<Self, String>
    where
        U: Into<T>,
        R: IntoIterator<Item = Wire<S>>,
        W: IntoIterator<Item = Wire<S>>,
        V: IntoIterator<Item = Result<Term<U, S>, String>>,
    {
        let read: Vec<Wire<S>> = read.into_iter().collect();
        let write: Vec<Wire<S>> = write.into_iter().collect();
        let terms = terms.into_iter().map(|t| t.map(Term::convert));
        let terms: Vec<Term<T, S>> = terms.collect::<Result<Vec<_>, _>>()?;

        let mut read_set: BTreeSet<&Wire<S>> = BTreeSet::new();
        for rd in read.iter() {
            if !read_set.insert(rd) {
                return Err(format!("Input wire {:?} is declared twice", rd));
            }
        }

        let mut written: BTreeSet<&Wire<S>> = BTreeSet::new();
        for term in terms.iter() {
            for rd in term.read().iter() {
                if !read_set.contains(rd) & !written.contains(rd) {
                    return Err(format!(
                        "Wire {:?} is read, but is neither an input nor written by an earlier term",
                        rd
                    ));
                }
            }
            for wt in term.write().iter() {
                if read_set.contains(wt) {
                    return Err(format!("Input wire {:?} is written", wt));
                }
                if !written.insert(wt) {
                    return Err(format!("Wire {:?} is written more than once", wt));
                }
            }
        }

        let mut write_set: BTreeSet<&Wire<S>> = BTreeSet::new();
        for wt in write.iter() {
            if !write_set.insert(wt) {
                return Err(format!("Output wire {:?} is declared twice", wt));
            }
            if !written.contains(wt) {
                return Err(format!("Output wire {:?} is not written", wt));
            }
        }

        Ok(Block { terms, read, write })
    }

    pub fn convert<U>(block: Block<U, S>) -> Self
    where
        U: Into<T>,
    {
        Block {
            terms: block.terms.into_iter().map(Term::convert).collect(),
            read: block.read,
            write: block.write,
        }
    }
}

impl<F, S> Block<F, S>
where
    F: Differential<S>,
    S: Clone + Debug + Eq,
{
    /// Builds a block `dom -> cod` of one `ZERO` term per output, on fresh
    /// wires: the inputs are taken but not read, as in [`Block::new`], and
    /// theories can keep `ZERO` at a fixed arity, each term a single-wire
    /// node in the compute graph.
    pub fn zero(dom: Mono<S>, cod: Mono<S>) -> Result<Self, String> {
        let read: Vec<Wire<S>> = dom.into_iter().map(Wire::new).collect();
        let write: Vec<Wire<S>> = cod.into_iter().map(Wire::new).collect();
        let terms = write
            .iter()
            .map(|w| Term::constant(F::zero(w.dtype()), [w.clone()]));
        Block::new(read, write.clone(), terms)
    }
}

impl<J, S> Block<J, S>
where
    J: Sequential<S>,
    S: Clone + Debug + Eq,
{
    /// Builds a block over `dom`, on fresh wires, of one `SKIP` term per
    /// position in `from`: each copies the input at that position to a new
    /// output of its sort, in the order of `from`. Inputs no position names
    /// are taken but not read, as in [`Block::new`]. Theories can keep `SKIP`
    /// at a fixed arity, and each copy is an independent edge in the compute
    /// graph (no spurious dependency of one output on all the inputs).
    ///
    /// # Returns
    /// A `Result` containing the block, or an error string if a position is
    /// out of `dom`.
    pub fn skip<X>(dom: Mono<S>, from: X) -> Result<Self, String>
    where
        X: IntoIterator<Item = usize>,
    {
        let read: Vec<Wire<S>> = dom.into_iter().map(Wire::new).collect();
        let mut write: Vec<Wire<S>> = Vec::new();
        let mut terms = Vec::new();
        for n in from {
            let Some(r) = read.get(n) else {
                return Err(format!("Skip from input {:?} of {:?}", n, read.len()));
            };
            let w = Wire::new(r.dtype().clone());
            terms.push(Term::function(J::skip(w.dtype()), [w.clone()], [r.clone()]));
            write.push(w);
        }
        Block::new(read, write, terms)
    }
}

// The structural blocks of a single sort `x`: each is the block of one term, the
// structural operation of `x` of the same name, on fresh wires. A block fails where its
// operation does, with the operation's error, written by `Debug`.
//
// Being on fresh wires, these blocks stand whole, matched to an interface by position:
// mixing them with user-defined terms within the same block would require rewiring them
// onto the wires of those terms. No code does that, so no rewiring is provided.

/// The block `I -> x` of the initial value of `x`.
impl<T, S> Init for Block<T, S>
where
    T: Init<Gen = S>,
    T::Error: Debug,
    S: Clone + Debug + Eq,
{
    type Error = String;

    fn init(x: S) -> Result<Self, String> {
        let w = Wire::new(x.clone());
        let op = T::init(x).map_err(|e| format!("{:?}", e))?;
        let term = Term::constant(op, [w.clone()])?;
        Block::new([], [w], [Ok(term)])
    }
}

/// The block `x -> x` of the identity of `x`.
impl<T, S> Skip for Block<T, S>
where
    T: Skip<Gen = S>,
    T::Error: Debug,
    S: Clone + Debug + Eq,
{
    type Error = String;

    fn skip(x: S) -> Result<Self, String> {
        let (r, w) = (Wire::new(x.clone()), Wire::new(x.clone()));
        let op = T::skip(x).map_err(|e| format!("{:?}", e))?;
        let term = Term::function(op, [w.clone()], [r.clone()])?;
        Block::new([r], [w], [Ok(term)])
    }
}

/// The block `I -> T(x)` of the rate at rest of `x`.
impl<T, S> Rest for Block<T, S>
where
    T: Rest<Gen = S>,
    T::Error: Debug,
    S: Clone + Debug + Eq + Differentiable<Tangent = S>,
{
    type Error = String;

    fn rest(x: S) -> Result<Self, String> {
        let w = Wire::new(x.clone().tangent());
        let op = T::rest(x).map_err(|e| format!("{:?}", e))?;
        let term = Term::constant(op, [w.clone()])?;
        Block::new([], [w], [Ok(term)])
    }
}

/// The block `x -> I` of the dropping of `x`.
impl<T, S> mono::Drop for Block<T, S>
where
    T: mono::Drop<Gen = S>,
    T::Error: Debug,
    S: Clone + Debug + Eq,
{
    type Error = String;

    fn drop(x: S) -> Result<Self, String> {
        let r = Wire::new(x.clone());
        let op = T::drop(x).map_err(|e| format!("{:?}", e))?;
        let no_write: [Wire<S>; 0] = [];
        let term = Term::function(op, no_write, [r.clone()])?;
        Block::new([r], [], [Ok(term)])
    }
}
