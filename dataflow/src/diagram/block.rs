use super::Term;
use super::Wire;
use base::mono::{Boundary, Mono};
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::vec;
use theory::{Combinatorial, Differential, Sequential};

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
    /// Inputs need not be read and may repeat, each repetition a port of its
    /// own; outputs are unique. Wires the terms write but `write` does not
    /// list are local to the block.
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

        let read_set: BTreeSet<&Wire<S>> = read.iter().collect();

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
    /// Builds a block of one `ZERO` term per write wire, so that theories can
    /// keep `ZERO` at a fixed arity and each term stays a single-wire node in
    /// the compute graph. The inputs `read` are taken but not read, as in
    /// [`Block::new`].
    pub fn zero<R, W>(read: R, write: W) -> Result<Self, String>
    where
        R: IntoIterator<Item = Wire<S>>,
        W: IntoIterator<Item = Wire<S>>,
    {
        let write: Vec<Wire<S>> = write.into_iter().collect();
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
    /// Builds a block of one `SKIP` term per `(write, from)` wire pair, so
    /// that theories can keep `SKIP` at a fixed arity and each pair is an
    /// independent edge in the compute graph (no spurious dependency of one
    /// write on all the other reads). The wires `from` must be among the
    /// inputs `read`, which may hold more, as in [`Block::new`].
    pub fn skip<R, W, X>(read: R, write: W, from: X) -> Result<Self, String>
    where
        R: IntoIterator<Item = Wire<S>>,
        W: IntoIterator<Item = Wire<S>>,
        X: IntoIterator<Item = Wire<S>>,
    {
        let write: Vec<Wire<S>> = write.into_iter().collect();
        let from: Vec<Wire<S>> = from.into_iter().collect();
        if write.len() != from.len() {
            return Err("skip requires as many write as from wires".to_string());
        }
        let pairs = write.iter().zip(from.iter());
        let terms =
            pairs.map(|(w, r)| Term::function(J::skip(w.dtype()), [w.clone()], [r.clone()]));
        Block::new(read, write.clone(), terms)
    }
}

impl<I, S> Block<I, S>
where
    I: Combinatorial<S>,
    S: Clone + Debug + Eq,
{
    /// Builds a block of one `HAVOC` term per write wire. The inputs `read`
    /// are taken but not read, as in [`Block::new`].
    pub fn havoc<R, W>(read: R, write: W) -> Result<Self, String>
    where
        R: IntoIterator<Item = Wire<S>>,
        W: IntoIterator<Item = Wire<S>>,
    {
        let write: Vec<Wire<S>> = write.into_iter().collect();
        let terms = write
            .iter()
            .map(|w| Term::constant(I::havoc(w.dtype()), [w.clone()]));
        Block::new(read, write.clone(), terms)
    }
}
