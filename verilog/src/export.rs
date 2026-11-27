/*!
# Into the `theory` crate

[`export`] renames a module over [`qfbv::Op`] term by term into a module
over the operations of the `theory` crate, the form the Python side takes.
Both follow SMT-LIB's `QF_BV`, so the renaming is one to one:

- each variable becomes one of sort `Word(w, [1, 1])` (a 1×1 matrix of
  `w`-bit words), each local wire one of the same sort, a `Bool` wire one
  of sort `Bool([1, 1])`;
- each op becomes the operation of `theory::word` of the same SMT-LIB name
  (`SKIP` and `HAVOC` the structural `theory::Skip` and `theory::Havoc`),
  with the same wires in the same places.

Atoms keep their order and kind, and the module is built by the same
constructors, which check it again. The `dataflow` crate does not check the
sorts of a term, so [`export`] checks each term's wires against the
boundary of its operation.

A constant holds a matrix of a type `T` of the caller's choice (a torch
tensor on the Python side); the caller passes the function that makes the
matrix of a value and a width.
*/

use crate::ast::{Error, ErrorKind};
use crate::qfbv::{self, Op as Q, Sort as QSort};
use ::theory::word::{self, BV, signed, unsigned};
use ::theory::{Any, Havoc, Matrix, Op, Skip, bool::Bool};
use base::boundary::{Boundary, Mono, Poly};
use dataflow::diagram::{Term, Wire};
use std::collections::{BTreeSet, HashMap, HashSet};

/// A module over the operations of the `theory` crate.
pub type Module<T> = reactive::Module<Op<T>, Op<T>, Op<T>, Any>;
/// A variable of such a module.
pub type Var = reactive::Var<Any>;

/// The module of a [`qfbv::Bridged`] module over the operations of `theory`.
pub struct Exported<T> {
    pub module: Module<T>,
    /// The new variable of each variable of the bridged module.
    pub vars: HashMap<qfbv::Var, Var>,
}

/// The sort of a word of `w` bits: a 1×1 matrix.
pub fn word_sort(w: usize) -> word::Word {
    word::Word::new_unchecked(w, [1, 1])
}

/// The sort of `s`.
pub fn sort(s: QSort) -> Any {
    match s {
        QSort::Word(w) => word_sort(w).into(),
        QSort::Bool => Bool::new_unchecked([1, 1]).into(),
    }
}

/// The module of `b` over the operations of `theory`, with the constants
/// held in the matrices made by `constant(value, width)`.
pub fn export<T: Matrix>(
    b: &qfbv::Bridged,
    mut constant: impl FnMut(u64, usize) -> T,
) -> Result<Exported<T>, Error> {
    let internal = |e: String| Error::unlocated(ErrorKind::Internal, e);
    let m = &b.module;
    let mut vars = HashMap::new();
    let mut wires: HashMap<qfbv::Wire, Wire<Any>> = HashMap::new();
    for old in m
        .extl()
        .iter()
        .chain(m.intf().iter())
        .chain(m.prvt().iter())
    {
        let new = Var::new(sort(*old.dtype()));
        vars.insert(*old, new.clone());
        wires.insert(**old, (*new).clone());
        wires.insert(reactive::var::X(old), reactive::var::X(&new));
    }
    let mut atoms = vec![];
    for a in m.atoms() {
        let scope: BTreeSet<Var> = (a.ctrl().iter().chain(a.wait().iter()))
            .chain(a.read().iter())
            .map(|v| vars[v].clone())
            .collect();
        let mut locals: HashMap<qfbv::Wire, Wire<Any>> = HashMap::new();
        let mut block = |terms: &mut dyn Iterator<Item = &qfbv::Term>| {
            let mut out = vec![];
            for t in terms {
                let mut wire = |w: &qfbv::Wire| match wires.get(w) {
                    Some(x) => x.clone(),
                    None => locals
                        .entry(*w)
                        .or_insert_with(|| Wire::new(sort(*w.dtype())))
                        .clone(),
                };
                let write: Vec<Wire<Any>> = t.write().iter().map(&mut wire).collect();
                let read: Vec<Wire<Any>> = t.read().iter().map(&mut wire).collect();
                let sorts = |ws: &[qfbv::Wire]| ws.iter().map(|w| *w.dtype()).collect::<Vec<_>>();
                let op = op(
                    *t.itype(),
                    &sorts(t.read()),
                    &sorts(t.write()),
                    &mut constant,
                )
                .map_err(|e| format!("{} ({e})", t.itype()))?;
                check(&op, &write, &read)?;
                out.push(Term::function(op, write, read)?);
            }
            Ok::<_, String>(out)
        };
        // A combinatorial atom (init = update) is built as a sequential one
        // with both blocks made from the same terms: the same atom, but
        // `Atom::combinatorial` would clone the block, and `theory` clones a
        // constant only for torch tensors.
        let init = block(&mut a.init().iter()).map_err(internal)?;
        let update = block(&mut a.update().iter()).map_err(internal)?;
        let atom = reactive::Atom::sequential(&scope, init, update);
        atoms.push(atom.map_err(internal)?);
    }
    let hidden: HashSet<Var> = m.prvt().iter().map(|v| vars[v].clone()).collect();
    let module = Module::partially_observable(atoms, |v| hidden.contains(v)).map_err(internal)?;
    Ok(Exported { module, vars })
}

/// Fails unless `op` reads the sorts of `read` and writes those of `write`.
fn check<T: Matrix>(op: &Op<T>, write: &[Wire<Any>], read: &[Wire<Any>]) -> Result<(), String> {
    let poly = |ws: &[Wire<Any>]| -> Poly<Any> {
        ws.iter()
            .map(|w| w.dtype().clone())
            .collect::<Mono<Any>>()
            .into()
    };
    let (dom, cod) = (Boundary::dom(op), Boundary::cod(op));
    if dom != poly(read) || cod != poly(write) {
        return Err(format!(
            "{} reads {dom} and writes {cod}, but its term reads {} and writes {}",
            describe(op),
            poly(read),
            poly(write)
        ));
    }
    Ok(())
}

/// The name of `op` in a message (a constant without its matrix, which need
/// not be printable).
fn describe<T>(op: &Op<T>) -> String {
    match op {
        Op::Word(BV::Num(n)) => format!("the {}-bit constant", n.width()),
        Op::Havoc(_) => "Havoc".to_string(),
        Op::Skip(_) => "Skip".to_string(),
        _ => "the operation".to_string(),
    }
}

/// The operation of `theory` of `op`, which reads the sorts `dom` and
/// writes those of `cod`.
fn op<T: Matrix>(
    op: Q,
    dom: &[QSort],
    cod: &[QSort],
    constant: &mut impl FnMut(u64, usize) -> T,
) -> Result<Op<T>, String> {
    let words = |ss: &[QSort]| -> Result<Vec<word::Word>, String> {
        ss.iter()
            .map(|s| match s {
                QSort::Word(w) => Ok(word_sort(*w)),
                QSort::Bool => Err("reads a `Bool` where a word is due".to_string()),
            })
            .collect()
    };
    let one = |ss: &[QSort]| -> Result<[word::Word; 1], String> {
        <[word::Word; 1]>::try_from(words(ss)?).map_err(|_| "expected 1 operand".to_string())
    };
    let two = |ss: &[QSort]| -> Result<[word::Word; 2], String> {
        <[word::Word; 2]>::try_from(words(ss)?).map_err(|_| "expected 2 operands".to_string())
    };
    let any1 = |ss: &[QSort]| -> Result<[Any; 1], String> {
        match ss {
            [s] => Ok([sort(*s)]),
            _ => Err("expected 1 sort".to_string()),
        }
    };
    let e = |e: ::theory::Error| e.0;
    let bv: BV<T> = match op {
        Q::Num { value, width } => {
            let n = word::Num::with_cod(constant(value, width), [word_sort(width)]).map_err(e)?;
            BV::Num(n)
        }
        Q::Skip => return Ok(Op::Skip(Skip::with_dom(any1(dom)?).map_err(e)?)),
        Q::Havoc(_) => return Ok(Op::Havoc(Havoc::with_cod(any1(cod)?).map_err(e)?)),
        Q::Zero(_) => return Err("ZERO in an init or update block".to_string()),
        Q::Not => BV::Not(word::Not::with_dom(one(dom)?).map_err(e)?),
        Q::And => BV::And(word::And::with_dom(two(dom)?).map_err(e)?),
        Q::Or => BV::Or(word::Or::with_dom(two(dom)?).map_err(e)?),
        Q::Xor => BV::Xor(word::Xor::with_dom(two(dom)?).map_err(e)?),
        Q::Neg => BV::Neg(word::Neg::with_dom(one(dom)?).map_err(e)?),
        Q::Add => BV::Add(word::Add::with_dom(two(dom)?).map_err(e)?),
        Q::Sub => BV::Sub(word::Sub::with_dom(two(dom)?).map_err(e)?),
        Q::Mul => BV::Mul(word::Mul::with_dom(two(dom)?).map_err(e)?),
        Q::UDiv => BV::UDiv(unsigned::Div::with_dom(two(dom)?).map_err(e)?),
        Q::URem => BV::URem(unsigned::Rem::with_dom(two(dom)?).map_err(e)?),
        Q::SDiv => BV::SDiv(signed::Div::with_dom(two(dom)?).map_err(e)?),
        Q::SRem => BV::SRem(signed::Rem::with_dom(two(dom)?).map_err(e)?),
        Q::Shl => BV::Shl(word::Shl::with_dom(two(dom)?).map_err(e)?),
        Q::LShr => BV::LShr(unsigned::Shr::with_dom(two(dom)?).map_err(e)?),
        Q::AShr => BV::AShr(signed::Shr::with_dom(two(dom)?).map_err(e)?),
        Q::Extract { hi, lo } => {
            BV::Extract(word::Extract::with_dom(hi, lo, one(dom)?).map_err(e)?)
        }
        Q::Concat => BV::Concat(word::Concat::with_dom(two(dom)?).map_err(e)?),
        Q::ZeroExtend(i) => BV::ZeroExtend(unsigned::Extend::with_dom(i, one(dom)?).map_err(e)?),
        Q::SignExtend(i) => BV::SignExtend(signed::Extend::with_dom(i, one(dom)?).map_err(e)?),
        Q::Eq => BV::Eq(word::Eq::with_dom(two(dom)?).map_err(e)?),
        Q::Ne => BV::Ne(word::Ne::with_dom(two(dom)?).map_err(e)?),
        Q::ULt => BV::ULt(unsigned::Lt::with_dom(two(dom)?).map_err(e)?),
        Q::ULe => BV::ULe(unsigned::Le::with_dom(two(dom)?).map_err(e)?),
        Q::SLt => BV::SLt(signed::Lt::with_dom(two(dom)?).map_err(e)?),
        Q::SLe => BV::SLe(signed::Le::with_dom(two(dom)?).map_err(e)?),
        Q::Ite => {
            let [c, x, y] = dom else {
                return Err("expected 3 operands".to_string());
            };
            let words = |s: &QSort| -> Result<::theory::Words, String> {
                match s {
                    QSort::Word(w) => Ok(word_sort(*w).into()),
                    QSort::Bool => Ok(Bool::new_unchecked([1, 1]).into()),
                }
            };
            BV::Ite(word::Ite::with_dom([words(c)?, words(x)?, words(y)?]).map_err(e)?)
        }
    };
    Ok(Op::Word(bv))
}
