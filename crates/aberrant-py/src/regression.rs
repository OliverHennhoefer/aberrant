//! Buffer shapes and updates for online regression.

#![allow(
    clippy::needless_pass_by_value,
    reason = "owned buffers at the Python boundary"
)]
use crate::buffers::{check, vectors, writable};
use aberrant_core::forecast::regression;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

type Vector = PyBuffer<f64>;

fn finite(x: &[f64]) -> PyResult<()> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(PyOverflowError::new_err(
            "Regression arithmetic exceeds the float range",
        ))
    }
}

#[pyfunction]
fn regression_scale(
    py: Python<'_>,
    values: Vector,
    center: Vector,
    spread: Vector,
    out: Vector,
) -> PyResult<()> {
    check(vectors(&values, [&center, &spread, &out]))?;
    writable(&out)?;
    let mut row = values.to_vec(py)?;
    regression::standardize(&mut row, &center.to_vec(py)?, &spread.to_vec(py)?)
        .map_err(crate::numeric_error)?;
    out.copy_from_slice(py, &row)
}

#[pyfunction]
fn rls_reduce(
    py: Python<'_>,
    matrix: Vector,
    gain: Vector,
    projected: Vector,
    out: Vector,
) -> PyResult<()> {
    let n = gain.item_count();
    check(vectors(&gain, [&projected]) && matrix.shape() == [n, n] && out.shape() == [n, n])?;
    let mut data = matrix.to_vec(py)?;
    regression::reduce(&mut data, &gain.to_vec(py)?, &projected.to_vec(py)?)
        .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &data)
}

#[pyfunction]
fn rls_finish(
    py: Python<'_>,
    matrix: Vector,
    reduced: Vector,
    gain: Vector,
    forgetting: f64,
    weights: Vector,
) -> PyResult<()> {
    let n = gain.item_count();
    check(vectors(&gain, [&reduced, &weights]) && matrix.shape() == [n, n])?;
    let mut data = matrix.to_vec(py)?;
    regression::finish(
        &mut data,
        &reduced.to_vec(py)?,
        &gain.to_vec(py)?,
        forgetting,
    )
    .map_err(PyValueError::new_err)?;
    finite(&data)?;
    finite(&weights.to_vec(py)?)?;
    matrix.copy_from_slice(py, &data)
}

#[pyfunction]
fn pa_step(
    py: Python<'_>,
    weights: Vector,
    design: Vector,
    error: f64,
    norm_squared: f64,
    options: (f64, f64),
    out: Vector,
) -> PyResult<()> {
    check(vectors(&weights, [&design, &out]))?;
    let mut coeff = weights.to_vec(py)?;
    regression::passive(
        &mut coeff,
        &design.to_vec(py)?,
        error,
        norm_squared,
        options.0,
        options.1,
    )
    .map_err(crate::numeric_error)?;
    finite(&coeff)?;
    out.copy_from_slice(py, &coeff)
}

#[pyfunction]
fn sgd_step(
    py: Python<'_>,
    weights: Vector,
    squares: Vector,
    design: Vector,
    error: f64,
    options: (f64, f64, f64),
    out: (Vector, Vector),
) -> PyResult<()> {
    check(
        vectors(&weights, [&design, &squares, &out.0, &out.1])
            && !out.0.readonly()
            && !out.1.readonly(),
    )?;
    let mut coeff = weights.to_vec(py)?;
    let mut sums = squares.to_vec(py)?;
    regression::sgd(
        &mut coeff,
        &mut sums,
        &design.to_vec(py)?,
        error,
        options.0,
        options.1,
        options.2,
    )
    .map_err(crate::numeric_error)?;
    finite(&coeff)?;
    finite(&sums)?;
    out.0.copy_from_slice(py, &coeff)?;
    out.1.copy_from_slice(py, &sums)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(regression_scale, module)?)?;
    module.add_function(wrap_pyfunction!(rls_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(rls_finish, module)?)?;
    module.add_function(wrap_pyfunction!(pa_step, module)?)?;
    module.add_function(wrap_pyfunction!(sgd_step, module)?)?;
    Ok(())
}
