//! Events, [`theory::event`]: each a value of the inductive type `Event`, and
//! the operations of [`Op`], each a definition in the namespace `Event`.
//!
//! The type `Event` has two values, `Event.even` and `Event.odd`, the parity
//! of the number of times the event happened, and one operation,
//! `Event.toggle`, which turns each into the other, as the event happens: the
//! semantics of the events declares them. The definitions of [`Xor`] are made
//! of `Event.toggle` and of the equality of the values, and the one of
//! [`Even`] is `Event.even`.
//!
//! Every event is of the one type `Event`: that the value of an event meets
//! only those of the same event is the discipline of the sorts, which Lean
//! does not repeat.

use super::bool::boolean;
use super::{Definition, define, namespaced, tangent};
use crate::Lean;
use base::mono::Boundary;
use std::fmt;
use theory::Bools;
use theory::event::{Even, Event, Op, Xor};

/// The namespace of the operations, as a term names it.
const NS: &str = "Event";

/// The Lean type of the values of every event.
const EVENT: &str = "Event";

/// `Event`, the inductive type of the two values of every event, which its
/// semantics declares, with the only operation on its values, `Event.toggle`,
/// and its tangent, `Unit`.
impl Lean for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(EVENT)
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(SEMANTICS)?;
        let doc = "The tangent of an event, which does not change continuously, is `Real0`.";
        tangent(f, doc, "", EVENT, "Unit")
    }
}

/// The semantics of the events: the type `Event` and its operation
/// `Event.toggle`.
const SEMANTICS: &str = r"
/-- The value of an event: the parity of the number of times the event happened, which
means nothing but through its change, as the event happens. -/
inductive Event where
  | even
  | odd
  deriving DecidableEq

/-- The other value of an event, as it happens: the only operation on its values. -/
def Event.toggle : Event → Event
  | .even => .odd
  | .odd => .even
";

/// The definitions of [`Xor`], of each of its domains: `Xor` of a value of an
/// event and a boolean, `BoolXor` of a boolean and a value of an event, and
/// `Diff` of two values of an event.
fn xor() -> Result<[Definition; 3], fmt::Error> {
    Ok([
        define!(@definition NS; [
            " `event::Xor` of a value of an event and a boolean, `e ⊕ c`: the value toggled when the"
            " only entry of `c` holds, and kept otherwise, as the exclusive or toggles a boolean."
        ] Xor; | (e : EVENT) (c : boolean(1, 1)) : EVENT => "if c 0 0 then e.toggle else e"),
        define!(@definition NS; [
            " `event::Xor` of a boolean and a value of an event, `c ⊕ e`: the value toggled when the"
            " only entry of `c` holds, and kept otherwise."
        ] BoolXor; | (c : boolean(1, 1)) (e : EVENT) : EVENT => "if c 0 0 then e.toggle else e"),
        define!(@definition NS; [
            " `event::Xor` of two values of an event, `x ⊕ y`: whether they differ, whether the event"
            " happens between them."
        ] Diff; | (x y : EVENT) : boolean(1, 1) => "Matrix.of fun _ _ => decide (x ≠ y)"),
    ])
}

/// A definition of each of its domains: `Event.Xor` of a value of an event
/// and a boolean, `Event.BoolXor` of a boolean and a value of an event, and
/// `Event.Diff` of two values of an event.
impl Lean for Xor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [xor, bool_xor, diff] = xor()?;
        match Boundary::dom(self).as_slice() {
            [Bools::Event(_), Bools::Event(_)] => diff.apply(f),
            [Bools::Event(_), _] => xor.apply(f),
            _ => bool_xor.apply(f),
        }
    }

    fn semantics(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for definition in xor()? {
            definition.write(f)?;
        }
        Ok(())
    }
}

define! { NS;
    /// `event::Even`: the initial value of an event, `even`.
    Even | : EVENT, |_| () => ".even";
}

namespaced! { "Event";
    Op: Xor(Xor), Even(Even);
}
