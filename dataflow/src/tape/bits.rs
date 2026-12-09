//! Sets of small integers, as bitsets.

/// A set of small integers, as a growable bitset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Bits(Vec<u64>);

impl Bits {
    /// Adds `i`.
    pub(super) fn insert(&mut self, i: usize) {
        let w = i / 64;
        if w >= self.0.len() {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1 << (i % 64);
    }

    /// Whether `i` is in the set.
    pub(super) fn contains(&self, i: usize) -> bool {
        self.word(i / 64) & (1 << (i % 64)) != 0
    }

    /// Adds the elements of `other`.
    pub(super) fn union_with(&mut self, other: &Bits) {
        if other.0.len() > self.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        for (w, o) in self.0.iter_mut().zip(&other.0) {
            *w |= o;
        }
    }

    /// Keeps only the elements that are also in `other`.
    pub(super) fn intersect_with(&mut self, other: &Bits) {
        for (k, w) in self.0.iter_mut().enumerate() {
            *w &= other.word(k);
        }
    }

    /// Whether every element of `self` is in `other`.
    pub(super) fn is_subset(&self, other: &Bits) -> bool {
        self.0
            .iter()
            .enumerate()
            .all(|(k, w)| w & !other.word(k) == 0)
    }

    /// The `k`-th word, empty past the end.
    fn word(&self, k: usize) -> u64 {
        self.0.get(k).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(elements: &[usize]) -> Bits {
        let mut b = Bits::default();
        for &i in elements {
            b.insert(i);
        }
        b
    }

    #[test]
    fn contains_what_was_inserted() {
        let b = bits(&[0, 63, 64, 130]);
        for i in [0, 63, 64, 130] {
            assert!(b.contains(i), "{i}");
        }
        for i in [1, 62, 65, 129, 131, 1000] {
            assert!(!b.contains(i), "{i}");
        }
    }

    #[test]
    fn the_empty_set_contains_nothing() {
        assert!(!Bits::default().contains(0));
    }

    #[test]
    fn union_with_grows_to_the_longer_set() {
        let mut b = bits(&[1]);
        b.union_with(&bits(&[200]));
        assert_eq!(b, bits(&[1, 200]));
    }

    #[test]
    fn intersect_with_a_shorter_set_clears_the_rest() {
        let mut b = bits(&[1, 2, 200]);
        b.intersect_with(&bits(&[2]));
        assert!(b.contains(2));
        assert!(!b.contains(1) && !b.contains(200));
    }

    #[test]
    fn is_subset_ignores_trailing_empty_words() {
        let mut long = bits(&[3, 200]);
        long.intersect_with(&bits(&[3]));
        assert!(long.is_subset(&bits(&[3])));
        assert!(bits(&[3]).is_subset(&long));
        assert!(!bits(&[3, 4]).is_subset(&long));
        assert!(Bits::default().is_subset(&Bits::default()));
    }
}
