/*!
# Ops with their operand sorts

The op sets of this crate, [`SvOp`](crate::SvOp) and
[`qfbv::Op`](crate::qfbv::Op), carry no widths: the sorts carry them, and
an op's result sort is a function of the op and its operand sorts
([`OpSet::result_sort`]). The `dataflow` crate checks every term against the
boundary of its op (the sorts it reads and writes), which such an op cannot
state alone. A term therefore holds a [`Typed`] op: the op together with
the sorts of the wires it reads, its result sort computed from both.

Every width rule of Verilog is applied before any term exists (in
[`sizing`](crate::sizing)); a [`Typed`] op only records operand sorts that
are known and checked when the term is built ([`term`]).
*/

use base::boundary::{Boundary, Mono, Poly};
use dataflow::diagram::{Block, Term, Wire};
use std::fmt::{self, Debug, Display};
use std::hash::Hash;
use theory::{Combinatorial, Differential, Sequential};

/// An op set whose ops have no widths: the result sort of an op follows
/// from its operand sorts.
pub trait OpSet: Clone + Eq + Debug + Display {
    /// The sorts of the wires.
    type Sort: Copy + Eq + Hash + Ord + Debug + Display;

    /// The sort the op writes when it reads `dom`; fails if `dom` does not
    /// fit the op.
    fn result_sort(&self, dom: &[Self::Sort]) -> Result<Self::Sort, String>;

    /// Checks a term of this op that reads `read` and writes `write`: the
    /// operand sorts must fit the op, and it must write exactly its result.
    fn check(&self, read: &[Self::Sort], write: &[Self::Sort]) -> Result<(), String>;

    /// The op that chooses a value of `sort`, reading nothing.
    fn havoc(sort: Self::Sort) -> Self;

    /// The op that copies its one operand of `sort`.
    fn skip(sort: Self::Sort) -> Self;

    /// The op of the zero rate of change of `sort`, reading nothing.
    fn zero(sort: Self::Sort) -> Self;
}

/// An op with the sorts of the wires it reads. Made only by [`term`] and
/// the structural ops ([`Combinatorial::havoc`], [`Sequential::skip`],
/// [`Differential::zero`]), so its operand sorts always fit the op.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Typed<O: OpSet> {
    op: O,
    dom: Vec<O::Sort>,
}

impl<O: OpSet> Typed<O> {
    /// The op.
    pub fn op(&self) -> &O {
        &self.op
    }

    /// The sorts of the wires it reads, in order.
    pub fn operands(&self) -> &[O::Sort] {
        &self.dom
    }

    /// The sort of the wire it writes.
    pub fn result(&self) -> O::Sort {
        match self.op.result_sort(&self.dom) {
            Ok(s) => s,
            Err(e) => unreachable!("operand sorts checked when built: {e}"),
        }
    }
}

/// The boundary: the operand sorts, in order, to the result sort.
impl<O: OpSet> Boundary<O::Sort> for Typed<O> {
    fn dom(&self) -> Poly<O::Sort> {
        self.dom.iter().copied().collect::<Mono<_>>().into()
    }

    fn cod(&self) -> Poly<O::Sort> {
        Mono::from_iter([self.result()]).into()
    }
}

impl<O: OpSet> Combinatorial<O::Sort> for Typed<O> {
    fn havoc(range: &O::Sort) -> Self {
        Typed {
            op: O::havoc(*range),
            dom: vec![],
        }
    }
}

impl<O: OpSet> Sequential<O::Sort> for Typed<O> {
    fn skip(range: &O::Sort) -> Self {
        Typed {
            op: O::skip(*range),
            dom: vec![*range],
        }
    }
}

impl<O: OpSet> Differential<O::Sort> for Typed<O> {
    fn zero(range: &O::Sort) -> Self {
        Typed {
            op: O::zero(*range),
            dom: vec![],
        }
    }
}

/// Printed as its op: the sorts are those of the wires.
impl<O: OpSet> Display for Typed<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.op, f)
    }
}

/// A term of `op` writing `write` and reading `read`, after checking the
/// wire sorts against the op ([`OpSet::check`]).
pub fn term<O: OpSet>(
    op: O,
    write: impl IntoIterator<Item = Wire<O::Sort>>,
    read: impl IntoIterator<Item = Wire<O::Sort>>,
) -> Result<Term<Typed<O>, O::Sort>, String> {
    let write: Vec<Wire<O::Sort>> = write.into_iter().collect();
    let read: Vec<Wire<O::Sort>> = read.into_iter().collect();
    let sorts = |ws: &[Wire<O::Sort>]| ws.iter().map(|w| *w.dtype()).collect::<Vec<_>>();
    op.check(&sorts(&read), &sorts(&write))?;
    let dom = sorts(&read);
    Term::function(Typed { op, dom }, write, read)
}

/// Whether two blocks are the same terms, as the init and update blocks of
/// a combinatorial atom are.
pub fn same<O: OpSet>(a: &Block<Typed<O>, O::Sort>, b: &Block<Typed<O>, O::Sort>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.itype() == y.itype() && x.write() == y.write() && x.read() == y.read())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Sort, SvOp};

    fn poly(sorts: &[Sort]) -> Poly<Sort> {
        sorts.iter().copied().collect::<Mono<_>>().into()
    }

    /// The boundary is the operand sorts to the result sort; the structural
    /// ops read one value (`skip`) or none (`havoc`, `zero`).
    #[test]
    fn boundaries() {
        let (w8, w4) = (Sort(8), Sort(4));
        let (a, b, c) = (Wire::new(w8), Wire::new(w8), Wire::new(w8));
        let add = term(SvOp::Add, [c], [a, b]).unwrap();
        assert_eq!(add.itype().dom(), poly(&[w8, w8]));
        assert_eq!(add.itype().cod(), poly(&[w8]));
        let extract = term(SvOp::Extract { hi: 7, lo: 4 }, [Wire::new(w4)], [a]).unwrap();
        assert_eq!(extract.itype().cod(), poly(&[w4]));
        let skip = <Typed<SvOp> as Sequential<Sort>>::skip(&w4);
        assert_eq!((skip.dom(), skip.cod()), (poly(&[w4]), poly(&[w4])));
        let havoc = <Typed<SvOp> as Combinatorial<Sort>>::havoc(&w4);
        assert_eq!((havoc.dom(), havoc.cod()), (poly(&[]), poly(&[w4])));
        assert!(term(SvOp::Add, [Wire::new(w4)], [a, b]).is_err());
    }
}
