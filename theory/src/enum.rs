//! Enumerations: finite sets of members, each set a sort of its own.
//!
//! An enumeration declares its members by their names, such as `idle`,
//! `busy` and `done`. It is *nominal*: each declaration is a new
//! enumeration, of a process-unique identity, as a wire is. Two enumerations
//! declared with the same names are different sorts, and so are their
//! members, which are told apart by the enumeration they belong to: the
//! `idle` of one is not the `idle` of another.
//!
//! # Equality
//!
//! Enumerations are compared by identity: two enumerations are equal iff
//! they are the same declaration, or its copies. The comparison is derived:
//! it reads the identity first, which settles it, as only the copies of an
//! enumeration share its identity, and with it its members.
//!
//! # Operations
//!
//! The operations on enumerations, one type per operation:
//!
//! - [`Member`] — a member of an enumeration.
//! - [`Eq`](struct@Eq), [`Ne`] — equality and disequality of two values of
//!   an enumeration.
//!
//! Every operation carries the enumerations it reads or writes, and so
//! enough information to compute its [`Boundary`](base::mono::Boundary). The
//! comparisons write a [`Bool`] of the shape `[1, 1]`, so their boundary is
//! in the sorts of [`Enums`].

use crate::Enums;
use crate::bool::Bool;
use crate::zero::Real0;
use base::differentiable::Differentiable;
use base::mono;
use base::mono::Mono;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An enumeration: the sort of the members it declares, in the order of
/// their declaration.
///
/// Each enumeration has a process-unique identity, assigned at creation, and
/// is equal exactly to itself and its copies, which share the names of its
/// members, so that copying it is cheap.
#[derive(Clone, PartialEq, Debug, Eq)]
pub struct Enum {
    id: usize,
    /// The names of the members, in the order of their declaration, none
    /// repeated.
    members: Arc<[String]>,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

impl Enum {
    /// A new enumeration, of a fresh identity, declaring the members named
    /// `members`, in order: a sort that no other enumeration is, whatever
    /// its names.
    ///
    /// Fails when a name is repeated.
    pub fn new<I>(members: I) -> Result<Self, crate::Error>
    where
        I: IntoIterator,
        I::Item: Into<String>,
    {
        let members: Vec<String> = members.into_iter().map(Into::into).collect();
        for (i, m) in members.iter().enumerate() {
            if members[..i].contains(m) {
                return Err(crate::Error(format!(
                    "the member {m:?} of an enumeration is repeated"
                )));
            }
        }
        Ok(Enum {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            members: members.into(),
        })
    }

    /// Its member named `name`, or `None` when it declares none of that
    /// name.
    pub fn get(&self, name: &str) -> Option<Member> {
        let position = self.members.iter().position(|m| m == name)?;
        Some(Member {
            sort: self.clone(),
            position,
        })
    }
}

/// Writes it by its identity, as wires are, with the names of its members:
/// `Enum#3(idle, busy)`.
impl fmt::Display for Enum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Enum#{}(", self.id)?;
        for (i, m) in self.members.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{m}")?;
        }
        write!(f, ")")
    }
}

/// The enumerations are discrete, so their tangent is trivial: the singleton
/// sort [`Real0`].
impl Differentiable for Enum {
    type Tangent = Real0;

    fn tangent(self) -> Real0 {
        Real0
    }
}

/// A member of an enumeration: the constant that writes it, got from its
/// enumeration by its name, with [`Enum::get`].
///
/// It holds its enumeration and the position of the member among those the
/// enumeration declares, in the order of their declaration, from 0: not its
/// name, which the enumeration keeps.
#[derive(Clone)]
pub struct Member {
    /// Its enumeration.
    sort: Enum,
    /// The position of the member in its enumeration.
    #[expect(dead_code, reason = "read by the operations to come")]
    position: usize,
}

impl Member {
    /// The sorts it reads, as a tuple: none.
    fn dom(&self) -> Mono<Enum> {
        Mono::unit()
    }

    /// The sorts it writes, as a tuple: its enumeration.
    fn cod(&self) -> Mono<Enum> {
        mono![self.sort.clone()]
    }
}

impl_boundary!(Member, Enum);

/// Equality `x = y` of two values of an enumeration, writing a [`Bool`] of
/// the shape `[1, 1]`.
///
/// SMT-LIB2: `(= x y)`.
#[derive(Clone)]
pub struct Eq {
    sort: Enum,
}

/// Disequality `x ≠ y` of two values of an enumeration, writing a [`Bool`]
/// of the shape `[1, 1]`.
///
/// SMT-LIB2: `(distinct x y)`.
#[derive(Clone)]
pub struct Ne {
    sort: Enum,
}

impl Eq {
    /// The comparison reading the enumerations of `dom`; fails unless they
    /// are the same enumeration.
    pub fn with_dom(dom: [Enum; 2]) -> Result<Self, crate::Error> {
        let [x, y] = dom;
        if x != y {
            return Err(crate::Error(format!(
                "expected a domain of 2 values of one enumeration, got two, of the members {:?} and {:?}",
                x.members, y.members
            )));
        }
        Ok(Eq { sort: x })
    }

    /// The sorts it reads, as a tuple: its enumeration, twice.
    fn dom(&self) -> Mono<Enums> {
        mono![self.sort.clone().into(); 2]
    }

    /// The sorts it writes, as a tuple: a boolean of the shape `[1, 1]`.
    fn cod(&self) -> Mono<Enums> {
        mono![Bool::new_unchecked([1, 1]).into()]
    }
}

impl_boundary!(Eq, Enums);

impl Ne {
    /// The comparison reading the enumerations of `dom`; fails unless they
    /// are the same enumeration.
    pub fn with_dom(dom: [Enum; 2]) -> Result<Self, crate::Error> {
        let [x, y] = dom;
        if x != y {
            return Err(crate::Error(format!(
                "expected a domain of 2 values of one enumeration, got two, of the members {:?} and {:?}",
                x.members, y.members
            )));
        }
        Ok(Ne { sort: x })
    }

    /// The sorts it reads, as a tuple: its enumeration, twice.
    fn dom(&self) -> Mono<Enums> {
        mono![self.sort.clone().into(); 2]
    }

    /// The sorts it writes, as a tuple: a boolean of the shape `[1, 1]`.
    fn cod(&self) -> Mono<Enums> {
        mono![Bool::new_unchecked([1, 1]).into()]
    }
}

impl_boundary!(Ne, Enums);
