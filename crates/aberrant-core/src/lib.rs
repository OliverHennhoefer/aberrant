//! Rust core of aberrant.
//!
//! The Python package `aberrant` is the reference implementation. This crate
//! reimplements parts of it so that they produce the same results, starting
//! with the seeded random stream in [`rng`] and the Random Cut Forest in
//! [`forest::random_cut`].

pub mod distance;
pub mod forest;
pub mod rng;
pub mod sketch;
