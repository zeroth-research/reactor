//! Tapes: programs drawn as diagrams.
//!
//! Their straight-line parts are [string diagrams](StringDiagram):
//! operations applied to values, where a value may be read any number of
//! times, or never.

mod string_diagram;

pub use string_diagram::{CompositionError, Mismatch, StringDiagram};
