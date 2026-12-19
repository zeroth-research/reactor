use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

/// A variable of a reactive module: an identity and a sort.
///
/// A variable is identified by its `id`, a process-unique number minted at
/// creation: equality, hashing, and ordering all go through it, and ordering
/// doubles as creation order. The sort does not take part in identity.
///
/// A variable carries no wires: blocks refer to variables through their
/// ports, matched to the interfaces of an atom by position and sort.
#[derive(Clone, Copy, Debug)]
pub struct Var<S> {
    id: usize,
    dtype: S,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

impl<S> Var<S> {
    /// Creates a fresh variable of the given sort, with a globally unique id.
    pub fn new(dtype: S) -> Self {
        let id = NEXT_ID.fetch_add(1, AtomicOrdering::Relaxed);
        Self { id, dtype }
    }

    /// The variable's process-unique identity, assigned at creation;
    /// variables are equal, hash alike, and order exactly by it.
    pub fn id(&self) -> usize {
        self.id
    }

    /// The sort of the variable.
    pub fn dtype(&self) -> &S {
        &self.dtype
    }
}

/// Equality goes through the variable's id.
impl<S> PartialEq for Var<S> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<S> Eq for Var<S> {}

/// Hashing matches equality: only the id is hashed.
impl<S> Hash for Var<S> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

/// Variables are totally ordered by their id, which globally orders them by
/// creation.
impl<S> Ord for Var<S> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.id.cmp(&other.id)
    }
}

impl<S> PartialOrd for Var<S> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct Display<'a, S> {
    var: &'a Var<S>,
    name: Cow<'a, str>,
}

impl<S: fmt::Display> fmt::Display for Display<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} : {}", self.name, self.var.dtype())
    }
}

impl<S: Debug> Debug for Display<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} : {:?}", self.name, self.var.dtype())
    }
}

impl<'a, S> Var<S> {
    pub fn with_name(&'a self, name: Cow<'a, str>) -> Display<'a, S> {
        Display { var: self, name }
    }
}
