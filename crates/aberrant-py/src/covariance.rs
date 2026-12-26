//! Window transformations shared with Python's BLAS and LAPACK routines.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::stats::covariance;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn centered_preview(
    py: Python<'_>,
    x: Vec<f64>,
    y: Vec<f64>,
    next: (f64, f64),
    before: PyBuffer<f64>,
    after: PyBuffer<f64>,
    block: usize,
) -> PyResult<()> {
    check(
        before.shape() == [2, x.len()]
            && after.shape() == [2, x.len() + 1]
            && !before.readonly()
            && !after.readonly(),
    )?;
    let (a, b) = covariance::centered_preview(x, y, next, block).map_err(PyValueError::new_err)?;
    before.copy_from_slice(py, &a)?;
    after.copy_from_slice(py, &b)
}

#[pyfunction]
fn center_window(
    py: Python<'_>,
    points: PyBuffer<f64>,
    block: usize,
) -> PyResult<(f64, f64, Vec<f64>)> {
    check(points.dimensions() == 2)?;
    let mut values = points.to_vec(py)?;
    let result = covariance::center_window(&mut values, points.shape()[1], block)
        .map_err(PyValueError::new_err)?;
    points.copy_from_slice(py, &values)?;
    Ok(result)
}

#[pyfunction]
fn query_difference(
    py: Python<'_>,
    values: PyBuffer<f64>,
    origin: PyBuffer<f64>,
    factor: f64,
    scale: f64,
    means: PyBuffer<f64>,
) -> PyResult<()> {
    let mut data = values.to_vec(py)?;
    covariance::query_difference(
        &mut data,
        &origin.to_vec(py)?,
        factor,
        scale,
        &means.to_vec(py)?,
    )
    .map_err(PyValueError::new_err)?;
    values.copy_from_slice(py, &data)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(centered_preview, module)?)?;
    module.add_function(wrap_pyfunction!(center_window, module)?)?;
    module.add_function(wrap_pyfunction!(query_difference, module)?)?;
    Ok(())
}
