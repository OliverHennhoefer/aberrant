//! Rust core of aberrant.
//!
//! The Python package `aberrant` is the reference implementation. This crate
//! reimplements parts of it so that they produce the same results, starting
//! with the seeded random stream in [`rng`] and the Random Cut Forest in
//! [`forest::random_cut`].

mod blake2b;
pub mod deep;
pub mod distance;
pub mod drift;
pub mod evaluate;
pub mod features;
pub mod forecast;
pub mod forest;
pub mod graph;
mod reduction;
pub mod rng;
mod score_cache;
pub mod sequence;
pub mod sketch;
pub mod stats;
pub mod svm;
pub mod timeseries;
pub mod transform;

/// Failures from numerical kernels with multiple error categories.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericError {
    /// Invalid dimensions or an argument outside its domain.
    Invalid(&'static str),
    /// Intermediate arithmetic exceeded the supported range.
    Overflow(&'static str),
    /// An exact zero denominator.
    DivisionByZero,
}

impl std::fmt::Display for NumericError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Overflow(message) => f.write_str(message),
            Self::DivisionByZero => f.write_str("float division by zero"),
        }
    }
}

impl std::error::Error for NumericError {}
