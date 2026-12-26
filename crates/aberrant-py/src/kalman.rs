//! Buffer boundaries for staged Kalman state and derivative updates.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::forecast::kalman::{self, Ratios, Tangents};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;

type Array = PyBuffer<f64>;
type Pair = (Array, Array);

fn check_shapes(first: &Pair, other: &Pair) -> PyResult<()> {
    check(
        first.0.shape() == other.0.shape()
            && first.1.shape() == other.1.shape()
            && !other.0.readonly()
            && !other.1.readonly(),
    )
}

#[pyfunction]
fn kalman_ratios(
    py: Python<'_>,
    params: Pair,
    derivatives: Pair,
    innovation: (f64, f64, f64),
    options: (f64, f64, f64, f64),
    out: Pair,
) -> PyResult<()> {
    check_shapes(&params, &out)?;
    check(
        params.0.dimensions() == 1
            && params.0.shape() == params.1.shape()
            && derivatives.0.shape() == params.0.shape()
            && derivatives.1.shape() == params.0.shape(),
    )?;
    if innovation.1 * innovation.2 == 0.0 {
        return Err(PyZeroDivisionError::new_err("float division by zero"));
    }
    let mut ratios = Ratios {
        logs: params.0.to_vec(py)?,
        squares: params.1.to_vec(py)?,
    };
    ratios
        .step(
            (&derivatives.0.to_vec(py)?, &derivatives.1.to_vec(py)?),
            innovation,
            options,
        )
        .map_err(PyValueError::new_err)?;
    out.0.copy_from_slice(py, &ratios.logs)?;
    out.1.copy_from_slice(py, &ratios.squares)
}

#[pyfunction]
fn kalman_tangents(
    py: Python<'_>,
    tangents: Pair,
    derivatives: (Array, Array, Array),
    m: Array,
    innovation: (f64, f64, f64),
    out: Pair,
) -> PyResult<()> {
    let (d_m, d_f, d_error) = derivatives;
    let (p, d) = (d_f.item_count(), m.item_count());
    check_shapes(&tangents, &out)?;
    check(
        m.dimensions() == 1
            && d_f.dimensions() == 1
            && d_error.shape() == [p]
            && d_m.shape() == [p, d]
            && tangents.0.shape() == [p, d]
            && tangents.1.shape() == [p, d, d],
    )?;
    let mut state = Tangents {
        state: tangents.0.to_vec(py)?,
        covariance: tangents.1.to_vec(py)?,
    };
    state
        .correct(
            &m.to_vec(py)?,
            (&d_m.to_vec(py)?, &d_f.to_vec(py)?, &d_error.to_vec(py)?),
            innovation,
        )
        .map_err(PyValueError::new_err)?;
    out.0.copy_from_slice(py, &state.state)?;
    out.1.copy_from_slice(py, &state.covariance)
}

#[pyfunction]
fn kalman_correct(
    py: Python<'_>,
    prior: Pair,
    m: Array,
    error: f64,
    f: f64,
    out: Pair,
) -> PyResult<()> {
    check_shapes(&prior, &out)?;
    let d = m.item_count();
    check(m.dimensions() == 1 && prior.0.shape() == [d] && prior.1.shape() == [d, d])?;
    let mut state = prior.0.to_vec(py)?;
    let mut matrix = prior.1.to_vec(py)?;
    kalman::correct(&mut state, &mut matrix, &m.to_vec(py)?, error, f)
        .map_err(PyValueError::new_err)?;
    out.0.copy_from_slice(py, &state)?;
    out.1.copy_from_slice(py, &matrix)
}

#[pyfunction]
fn kalman_predict(
    py: Python<'_>,
    matrix: Array,
    noise: Array,
    groups: Option<Vec<usize>>,
) -> PyResult<()> {
    let d = noise.item_count();
    check(
        noise.dimensions() == 1
            && if groups.is_some() {
                matrix.dimensions() == 3 && matrix.shape()[1..] == [d, d]
            } else {
                matrix.shape() == [d, d]
            },
    )?;
    let mut data = matrix.to_vec(py)?;
    kalman::predict(&mut data, &noise.to_vec(py)?, groups.as_deref())
        .map_err(PyValueError::new_err)?;
    matrix.copy_from_slice(py, &data)
}

#[pyfunction]
fn kalman_scales(
    py: Python<'_>,
    projected: Array,
    leads: Array,
    paths: Array,
    options: (f64, f64),
    block: usize,
    out: Array,
) -> PyResult<()> {
    check(
        leads.dimensions() == 2
            && projected.shape() == leads.shape()
            && paths.shape() == [leads.shape()[0]]
            && paths.shape() == out.shape(),
    )?;
    let scales = kalman::scales(
        projected.to_vec(py)?,
        &leads.to_vec(py)?,
        &paths.to_vec(py)?,
        options.0,
        options.1,
        block,
    )
    .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &scales)
}

#[pyfunction]
fn finite_arrays(py: Python<'_>, arrays: Vec<Array>) -> PyResult<bool> {
    for array in arrays {
        if array.item_count() > 0 && !array.to_vec(py)?.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kalman_ratios, module)?)?;
    module.add_function(wrap_pyfunction!(kalman_tangents, module)?)?;
    module.add_function(wrap_pyfunction!(kalman_correct, module)?)?;
    module.add_function(wrap_pyfunction!(kalman_predict, module)?)?;
    module.add_function(wrap_pyfunction!(kalman_scales, module)?)?;
    module.add_function(wrap_pyfunction!(finite_arrays, module)?)?;
    Ok(())
}
