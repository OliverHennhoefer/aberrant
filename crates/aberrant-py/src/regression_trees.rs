//! Candidate histograms and Hoeffding split decisions.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::forecast::trees;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

type Array = PyBuffer<f64>;
type Split = (usize, usize, [f64; 3], [f64; 3]);

#[pyfunction]
fn regression_histogram(
    py: Python<'_>,
    state: (Array, Array),
    grid: (Array, Array, Array),
    weight: f64,
    target: f64,
    out: (Array, Array),
) -> PyResult<()> {
    let (histogram, outside) = state;
    let (x, low, width) = grid;
    let n = x.item_count();
    check(
        x.dimensions() == 1
            && low.shape() == [n]
            && width.shape() == [n]
            && histogram.dimensions() == 3
            && histogram.shape()[1] == n
            && outside.shape() == [n]
            && out.0.shape() == histogram.shape()
            && out.1.shape() == [n]
            && !out.0.readonly()
            && !out.1.readonly(),
    )?;
    let mut cells = histogram.to_vec(py)?;
    let mut counts = outside.to_vec(py)?;
    trees::record(
        &mut cells,
        &mut counts,
        (&x.to_vec(py)?, &low.to_vec(py)?, &width.to_vec(py)?),
        histogram.shape()[2],
        weight,
        target,
    )
    .map_err(|message| {
        if message.starts_with("invalid ") {
            PyValueError::new_err(message)
        } else {
            PyOverflowError::new_err(message)
        }
    })?;
    out.0.copy_from_slice(py, &cells)?;
    out.1.copy_from_slice(py, &counts)
}

#[pyfunction]
fn regression_split(
    py: Python<'_>,
    stats: Array,
    totals: Array,
    total: f64,
    minimum: f64,
    epsilon: f64,
    tau: f64,
) -> PyResult<Option<Split>> {
    check(stats.dimensions() == 3 && totals.shape() == &stats.shape()[..2])?;
    let shape = (stats.shape()[0], stats.shape()[1], stats.shape()[2]);
    let choice = trees::split(
        &stats.to_vec(py)?,
        &totals.to_vec(py)?,
        shape,
        total,
        minimum,
        epsilon,
        tau,
    )
    .map_err(PyValueError::new_err)?;
    Ok(choice.map(|c| (c.row, c.bin, c.left, c.right)))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(regression_histogram, module)?)?;
    module.add_function(wrap_pyfunction!(regression_split, module)?)?;
    Ok(())
}
