//! Python bindings of `aberrant-core`, imported as `aberrant_rs`.
//! Python owns the public model interfaces and the portable checkpoint format.

mod bayes;
mod buffers;
mod calibration;
mod checkpoint;
mod compose;
mod covariance;
mod datasets;
mod deep;
mod detectors;
mod distance;
mod drift;
mod evaluate;
mod extreme;
mod features;
mod forecast;
mod forecast_ensemble;
mod forecast_evaluation;
mod forest;
mod graph;
mod kalman;
mod recursive;
mod regression;
mod regression_trees;
mod rng;
mod sequence;
mod sketch;
mod stats;
mod svm;
mod tails;
mod timeseries;
mod transform;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fmt::Display;

fn value_error(error: impl Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn display_option(value: Option<impl Display>) -> String {
    value.map_or_else(|| "None".to_owned(), |v| v.to_string())
}

fn numeric_error(error: aberrant_core::NumericError) -> PyErr {
    use aberrant_core::NumericError;
    use pyo3::exceptions::{PyOverflowError, PyZeroDivisionError};

    match error {
        NumericError::Invalid(message) => PyValueError::new_err(message),
        NumericError::Overflow(message) => PyOverflowError::new_err(message),
        NumericError::DivisionByZero => PyZeroDivisionError::new_err("float division by zero"),
    }
}

/// Rust implementations of aberrant components, for testing and benchmarks.
#[pymodule]
fn aberrant_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<rng::Rng>()?;
    forest::register(module)?;
    distance::register(module)?;
    sketch::register(module)?;
    // `aberrant` uses this module only when the versions are equal.
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    detectors::register(module)?;
    stats::register(module)?;
    covariance::register(module)?;
    tails::register(module)?;
    svm::register(module)?;
    timeseries::register(module)?;
    deep::register(module)?;
    forecast::register(module)?;
    drift::register(module)?;
    transform::register(module)?;
    sequence::register(module)?;
    features::register(module)?;
    regression::register(module)?;
    regression_trees::register(module)?;
    recursive::register(module)?;
    kalman::register(module)?;
    forecast_ensemble::register(module)?;
    calibration::register(module)?;
    bayes::register(module)?;
    extreme::register(module)?;
    evaluate::register(module)?;
    forecast_evaluation::register(module)?;
    datasets::register(module)?;
    compose::register(module)?;
    graph::register(module)
}
