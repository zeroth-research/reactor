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
