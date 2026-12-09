//! The builder: combinators that put tapes together.

use super::check::Product;
use super::translate::translate;
use super::{Operation, Tape};
use base::mono::{self, Mono};
use base::poly::{self, Poly};
use std::fmt::{self, Debug, Display, Formatter};
use std::sync::atomic::{AtomicU32, Ordering};

/// A sum of products of sorts, written as in listings (`(R ⊗ D) ⊕ I`, or
/// `0` if empty), each sort by its `Debug`, for error messages.
struct Sum<'a, G>(&'a Poly<G>);

impl<G: Debug> Display for Sum<'_, G> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let summands = self.0.as_slice();
        if summands.is_empty() {
            return f.write_str("0");
        }
        for (k, m) in summands.iter().enumerate() {
            if k > 0 {
                f.write_str(" ⊕ ")?;
            }
            let product = Product(m.as_slice());
            if summands.len() > 1 && m.len() > 1 {
                write!(f, "({product})")?;
            } else {
                write!(f, "{product}")?;
            }
        }
        Ok(())
    }
}

/// A handle to a draft: a tape under construction in a [`Builder`].
///
/// A draft is only meaningful for the builder that created it, which it
/// records: using it with another builder panics. Its boundary is
/// [`Builder::dom`] to [`Builder::cod`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Draft {
    builder: u32,
    index: u32,
}

/// The id of the next builder, so that each builder has its own.
static NEXT_BUILDER: AtomicU32 = AtomicU32::new(0);

/// How a draft was made. Drafts are referred to by their index in the
/// builder.
#[derive(Clone, Debug)]
pub(super) enum Expr<O: Operation> {
    /// One operation.
    Lift(O),
    /// The values at these input positions, in order.
    Wiring(Vec<u32>),
    /// A split on the boolean after the first `n` strings.
    Case(u32),
    /// For each input summand, the output it goes to, with its values
    /// unchanged.
    Route(Vec<u32>),
    /// The draft from `0`, with no entries.
    Initial,
    /// The direct sum.
    Sum(u32, u32),
    /// The tensor product, distributed with the left factor major.
    Tensor(u32, u32),
    /// The sequential composition, first then second.
    Compose(u32, u32),
    /// An existing tape.
    Import(Box<Tape<O>>),
}

/// A draft: its boundary and its expression.
#[derive(Clone, Debug)]
pub(super) struct DraftData<O: Operation> {
    pub(super) dom: Poly<O::Gen>,
    pub(super) cod: Poly<O::Gen>,
    pub(super) expr: Expr<O>,
}

/// Puts tapes together.
///
/// Each combinator records a new *draft*, from operations or from earlier
/// drafts, and returns a [`Draft`] handle to it. Building a draft takes
/// constant time, apart from computing its boundary: nothing is translated
/// until [`build`](Self::build) is called. Combinators check the
/// boundaries of their arguments, and fail with a message if they do not
/// fit.
#[derive(Debug)]
pub struct Builder<O: Operation> {
    /// This builder's id, recorded in its drafts.
    id: u32,
    drafts: Vec<DraftData<O>>,
}

impl<O: Operation> Default for Builder<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: Operation> Builder<O> {
    /// An empty builder.
    ///
    /// # Panics
    /// If `u32::MAX` builders were already made, so that this one would not
    /// have an id of its own.
    pub fn new() -> Self {
        let id = NEXT_BUILDER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("too many builders");
        Self {
            id,
            drafts: Vec::new(),
        }
    }

    /// The domain of `draft`.
    ///
    /// # Panics
    /// If `draft` was not created by this builder.
    pub fn dom(&self, draft: Draft) -> &Poly<O::Gen> {
        &self.data(draft).dom
    }

    /// The codomain of `draft`.
    ///
    /// # Panics
    /// If `draft` was not created by this builder.
    pub fn cod(&self, draft: Draft) -> &Poly<O::Gen> {
        &self.data(draft).cod
    }

    /// Panics if `draft` was not created by this builder.
    fn check_owner(&self, draft: Draft) {
        assert_eq!(
            draft.builder, self.id,
            "the draft was created by another builder"
        );
    }

    /// The draft behind `draft`.
    ///
    /// # Panics
    /// If `draft` was not created by this builder.
    fn data(&self, draft: Draft) -> &DraftData<O> {
        self.check_owner(draft);
        &self.drafts[draft.index as usize]
    }

    /// The draft of index `d`.
    pub(super) fn draft(&self, d: u32) -> &DraftData<O> {
        &self.drafts[d as usize]
    }

    fn add(&mut self, dom: Poly<O::Gen>, cod: Poly<O::Gen>, expr: Expr<O>) -> Draft {
        let index = u32::try_from(self.drafts.len()).expect("at most u32::MAX drafts in a builder");
        self.drafts.push(DraftData { dom, cod, expr });
        Draft {
            builder: self.id,
            index,
        }
    }

    /// The draft `M → N` of one operation `op : M → N`: a single node, a
    /// draw if `op` is not deterministic.
    pub fn lift(&mut self, op: O) -> Draft {
        let dom = Poly::from(mono::Boundary::dom(&op));
        let cod = Poly::from(mono::Boundary::cod(&op));
        self.add(dom, cod, Expr::Lift(op))
    }

    /// The draft that only moves strings, the general form of
    /// [`copy`](Self::copy), [`discard`](Self::discard) and
    /// [`cross`](Self::cross).
    ///
    /// `outputs` lists, for each output string in order, the position of the
    /// input string it carries. An input listed several times is copied, and
    /// one never listed is discarded. The codomain is the product of the
    /// listed sorts. For instance, with inputs `x : R` and `d : D`:
    ///
    /// | `outputs` | draft | |
    /// |---|---|---|
    /// | `[0, 1]` | `R ⊗ D → R ⊗ D` | the identity |
    /// | `[1, 0]` | `R ⊗ D → D ⊗ R` | `cross(R, D)` |
    /// | `[0, 1, 0]` | `R ⊗ D → R ⊗ D ⊗ R` | a copy of `x` after both |
    /// | `[1]` | `R ⊗ D → D` | `x` is discarded |
    /// | `[]` | `R ⊗ D → I` | `discard(R ⊗ D)` |
    ///
    /// Fails if a listed position is not an input position.
    pub fn wiring(&mut self, inputs: Mono<O::Gen>, outputs: &[usize]) -> Result<Draft, String> {
        let sorts = inputs.as_slice();
        let mut cod = Vec::with_capacity(outputs.len());
        for &k in outputs {
            let sort = sorts.get(k).ok_or_else(|| {
                format!("wiring: there is no input {k} in {} inputs", sorts.len())
            })?;
            cod.push(sort.clone());
        }
        let cod = Poly::from(Mono::from_iter(cod));
        let picks = outputs.iter().map(|&k| k as u32).collect();
        Ok(self.add(Poly::from(inputs), cod, Expr::Wiring(picks)))
    }

    /// The copy `m → m ⊗ m`.
    pub fn copy(&mut self, m: Mono<O::Gen>) -> Draft {
        let n = m.len();
        let outputs: Vec<usize> = (0..n).chain(0..n).collect();
        self.wiring(m, &outputs).expect("copy picks only inputs")
    }

    /// The discard `m → I`.
    pub fn discard(&mut self, m: Mono<O::Gen>) -> Draft {
        self.wiring(m, &[]).expect("discard picks no inputs")
    }

    /// The symmetry of strings `a ⊗ b → b ⊗ a`, the counterpart for `⊗` of
    /// [`swap`](Self::swap).
    pub fn cross(&mut self, a: Mono<O::Gen>, b: Mono<O::Gen>) -> Draft {
        let (na, nb) = (a.len(), b.len());
        let outputs: Vec<usize> = (na..na + nb).chain(0..na).collect();
        self.wiring(a * b, &outputs)
            .expect("cross picks only inputs")
    }

    /// The case split `m ⊗ B → m ⊕ m`, for the boolean sort `B`: the values
    /// of `m` go to the first output if the boolean is true, to the second
    /// if it is false. The boolean is consumed.
    pub fn case(&mut self, m: Mono<O::Gen>) -> Draft {
        let n = m.len() as u32;
        let dom = m.clone() * Mono::from_iter([O::boolean()]);
        let cod = m.clone() + m;
        self.add(Poly::from(dom), cod, Expr::Case(n))
    }

    /// One entry per summand of `dom`: the `k`-th sends its inputs
    /// unchanged to output `target(k)`.
    fn routing(
        &mut self,
        dom: Poly<O::Gen>,
        cod: Poly<O::Gen>,
        target: impl Fn(u32) -> u32,
    ) -> Draft {
        let targets = (0..dom.len() as u32).map(target).collect();
        self.add(dom, cod, Expr::Route(targets))
    }

    /// The identity `p → p`.
    pub fn id(&mut self, p: Poly<O::Gen>) -> Draft {
        self.routing(p.clone(), p, |k| k)
    }

    /// The symmetry `p ⊕ q → q ⊕ p`.
    pub fn swap(&mut self, p: Poly<O::Gen>, q: Poly<O::Gen>) -> Draft {
        let (np, nq) = (p.len() as u32, q.len() as u32);
        let dom = p.clone() + q.clone();
        self.routing(dom, q + p, move |k| if k < np { nq + k } else { k - np })
    }

    /// The merge `p ⊕ p → p`: both copies of each summand go to that
    /// summand. This is how tapes join.
    pub fn merge(&mut self, p: Poly<O::Gen>) -> Draft {
        let n = p.len() as u32;
        self.routing(p.clone() + p.clone(), p, move |k| k % n)
    }

    /// The draft `0 → p` from the empty sum: it has no entries. With
    /// [`sum`](Self::sum) it gives the injections, for instance
    /// `inl = id(A) ⊕ initial(B) : A → A ⊕ B`.
    pub fn initial(&mut self, p: Poly<O::Gen>) -> Draft {
        self.add(Poly::zero(), p, Expr::Initial)
    }

    /// The direct sum `t ⊕ s`: the entries of `t`, then those of `s`, whose
    /// outputs follow those of `t`.
    ///
    /// # Panics
    /// If `t` or `s` was not created by this builder.
    pub fn sum(&mut self, t: Draft, s: Draft) -> Draft {
        let (dt, ds) = (self.data(t), self.data(s));
        let dom = dt.dom.clone() + ds.dom.clone();
        let cod = dt.cod.clone() + ds.cod.clone();
        self.add(dom, cod, Expr::Sum(t.index, s.index))
    }

    /// The tensor product `t ⊗ s`: `t` and `s` side by side, first `t`,
    /// then `s`.
    ///
    /// Both sides are distributed into sums of products with the left
    /// factor major: with `t : A₁ ⊕ … ⊕ Aₙ → B₁ ⊕ … ⊕ Bₗ` and
    /// `s : C₁ ⊕ … ⊕ Cₘ → D₁ ⊕ … ⊕ Dₖ`, the entry for `Aᵢ ⊗ Cⱼ` is the
    /// summand `i · m + j`, and the output for `Bₚ ⊗ D_q` is `p · k + q`.
    ///
    /// # Panics
    /// If `t` or `s` was not created by this builder.
    pub fn tensor(&mut self, t: Draft, s: Draft) -> Draft {
        let (dt, ds) = (self.data(t), self.data(s));
        let dom = distribute(&dt.dom, &ds.dom);
        let cod = distribute(&dt.cod, &ds.cod);
        self.add(dom, cod, Expr::Tensor(t.index, s.index))
    }

    /// The whiskering `l ⊗ t ⊗ r`: the strings `l` and `r` run alongside
    /// `t`, on every tape. Every summand `U` of the domain of `t` becomes
    /// `l ⊗ U ⊗ r`, and so does every summand of its codomain. It is
    /// `id(l) ⊗ t ⊗ id(r)`.
    ///
    /// # Panics
    /// If `t` was not created by this builder.
    pub fn whisker(&mut self, l: Mono<O::Gen>, t: Draft, r: Mono<O::Gen>) -> Draft {
        let l = self.id(Poly::from(l));
        let r = self.id(Poly::from(r));
        let lt = self.tensor(l, t);
        self.tensor(lt, r)
    }

    /// Sequential composition `t ; s`, first `t` then `s`. At each end of
    /// `t`, to output `i`, `s` continues from its entry `i` with the values
    /// carried there.
    ///
    /// Fails if the codomain of `t` is not the domain of `s`.
    ///
    /// # Panics
    /// If `t` or `s` was not created by this builder.
    pub fn compose(&mut self, t: Draft, s: Draft) -> Result<Draft, String> {
        let (dt, ds) = (self.data(t), self.data(s));
        if dt.cod != ds.dom {
            return Err(format!(
                "compose: a draft writing {} cannot feed a draft reading {}",
                Sum(&dt.cod),
                Sum(&ds.dom)
            ));
        }
        Ok(self.composed(t, s))
    }

    /// Records `t ; s`, whose boundaries are known to fit.
    fn composed(&mut self, t: Draft, s: Draft) -> Draft {
        let (dom, cod) = (self.data(t).dom.clone(), self.data(s).cod.clone());
        self.add(dom, cod, Expr::Compose(t.index, s.index))
    }

    /// The sequential composition `d₀ ; d₁ ; …` of `drafts`, in order:
    /// [`compose`](Self::compose) applied from the left. A single draft is
    /// returned as it is.
    ///
    /// Fails if `drafts` is empty, or if the codomain of a draft is not the
    /// domain of the next, naming the positions of the two.
    ///
    /// # Panics
    /// If a draft was not created by this builder.
    pub fn seq(&mut self, drafts: impl IntoIterator<Item = Draft>) -> Result<Draft, String> {
        let mut drafts = drafts.into_iter();
        let mut acc = drafts
            .next()
            .ok_or_else(|| "seq: no drafts to compose".to_string())?;
        self.check_owner(acc);
        for (k, d) in drafts.enumerate() {
            let (written, read) = (&self.data(acc).cod, &self.data(d).dom);
            if written != read {
                return Err(format!(
                    "seq: draft {k} writes {}, but draft {} reads {}",
                    Sum(written),
                    k + 1,
                    Sum(read)
                ));
            }
            acc = self.composed(acc, d);
        }
        Ok(acc)
    }
}

impl<O: Operation + Clone> Builder<O> {
    /// Brings an existing tape in as a draft, to build on it. Its blocks,
    /// draws and jumps are kept as they are.
    pub fn import(&mut self, tape: Tape<O>) -> Draft {
        let (dom, cod) = (poly::Boundary::dom(&tape), poly::Boundary::cod(&tape));
        self.add(dom, cod, Expr::Import(Box::new(tape)))
    }

    /// The tape of `draft`: a direct translation of the combinators it is
    /// built from, without simplifying anything. The builder is left
    /// unchanged, and `draft` can still be built on.
    ///
    /// See [Translation](super#translation) for the tape it gives, and its
    /// size.
    ///
    /// # Panics
    /// If `draft` was not created by this builder.
    pub fn build(&self, draft: Draft) -> Tape<O> {
        self.check_owner(draft);
        translate(self, draft.index)
    }
}

/// The tensor product `a ⊗ b` of two sums, distributed into a sum of products
/// with the left factor major: one summand for every pair of a summand of `a`
/// and a summand of `b`, in lexicographic order, so
/// `(A₁ ⊕ A₂) ⊗ (B₁ ⊕ B₂) = A₁ ⊗ B₁ ⊕ A₁ ⊗ B₂ ⊕ A₂ ⊗ B₁ ⊕ A₂ ⊗ B₂`. The summand
/// for the `i`-th summand of `a` and the `j`-th of `b` is at position
/// `i · |b| + j`.
///
/// Distributing the other way round gives an isomorphic sum, but not an equal
/// one, so the tapes built by [`Builder::tensor`] rely on this order.
fn distribute<G: Clone>(a: &Poly<G>, b: &Poly<G>) -> Poly<G> {
    a.iter()
        .flat_map(|m| b.iter().map(move |n| m.clone() * n.clone()))
        .collect()
}
