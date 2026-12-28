//! Finite sorts: the sorts a run can branch on.

/// Sorts whose values are finitely many, in an order: a sort `s` of
/// `k` values is `I ⊕ … ⊕ I`, `k` times, and a branch on a value of
/// `s` goes to the summand of its position.
///
/// Only the size is given; the order is the sort's, stated where it is
/// declared, and each semantics must keep it: the booleans are true then
/// false, and an enumeration has its members in the order of their
/// declaration. A sort of finitely many values but no order, such as one
/// whose values no constant tells apart, is not finite here.
pub trait Finite {
    /// The number of values of `self`.
    fn size(&self) -> usize;
}

/// A product of finite sorts is finite: its values are the tuples of theirs,
/// the first factor outermost, and the unit has one value, the empty tuple.
///
/// # Panics
///
/// If the number of values does not fit in a `usize`.
impl<G: Finite> Finite for crate::mono::Mono<G> {
    fn size(&self) -> usize {
        self.iter()
            .try_fold(1usize, |size, g| size.checked_mul(g.size()))
            .unwrap_or_else(|| panic!("a product of {} sorts has too many values", self.len()))
    }
}

/// A sum of finite products is finite: its values are those of each summand,
/// the first summand's first, and the zero has none.
///
/// # Panics
///
/// If the number of values does not fit in a `usize`.
impl<G: Finite> Finite for crate::poly::Poly<G> {
    fn size(&self) -> usize {
        self.iter()
            .try_fold(0usize, |size, m| size.checked_add(m.size()))
            .unwrap_or_else(|| panic!("a sum of {} products has too many values", self.len()))
    }
}
