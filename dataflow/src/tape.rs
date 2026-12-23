//! Tapes: programs drawn as diagrams.
//!
//! A [`Tape`] runs diagrams on values and branches on booleans. Its
//! straight-line parts are [string diagrams](StringDiagram): operations
//! applied to values, where a value may be read any number of times, or
//! never.

mod string_diagram;
#[expect(
    clippy::module_inception,
    reason = "each diagram of the namespace has a module of its own, the tape too"
)]
mod tape;

#[cfg(test)]
mod fixtures;

pub use string_diagram::StringDiagram;
pub use tape::{Boolean, Symmetric, Tape, Whisker};
