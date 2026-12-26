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
pub mod sequence;
pub mod sketch;
pub mod stats;
pub mod svm;
pub mod timeseries;
pub mod transform;
