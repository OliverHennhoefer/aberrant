//! Buffer adapters for per-lead forecast combination.
#![allow(clippy::needless_pass_by_value, reason = "PyO3 buffer arguments")]
use crate::buffers::check;
use aberrant_core::forecast::ensemble::Regrets;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

type State = (PyBuffer<f64>, PyBuffer<f64>);

fn read(py: Python<'_>, state: &State) -> PyResult<Regrets> {
    check(state.0.dimensions() == 2 && state.0.shape() == state.1.shape())?;
    Ok(Regrets {
        total: state.0.to_vec(py)?,
        squares: state.1.to_vec(py)?,
        width: state.0.shape()[1],
    })
}

#[pyfunction]
fn ensemble_update(
    py: Python<'_>,
    state: State,
    leads: Vec<usize>,
    combined: Vec<f64>,
    members: PyBuffer<f64>,
    target: f64,
    forgetting: f64,
) -> PyResult<()> {
    let mut regrets = read(py, &state)?;
    check(
        !state.0.readonly()
            && !state.1.readonly()
            && members.shape() == [leads.len(), regrets.width],
    )?;
    regrets
        .learn(&leads, &combined, &members.to_vec(py)?, target, forgetting)
        .map_err(PyValueError::new_err)?;
    state.0.copy_from_slice(py, &regrets.total)?;
    state.1.copy_from_slice(py, &regrets.squares)
}

#[pyfunction]
fn ensemble_weights(
    py: Python<'_>,
    state: State,
    block: usize,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    check(state.0.shape() == out.shape())?;
    let weights = read(py, &state)?
        .weights(block)
        .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &weights)
}

#[pyfunction]
fn ensemble_combine(
    py: Python<'_>,
    state: State,
    members: PyBuffer<f64>,
    age: usize,
    block: usize,
) -> PyResult<Vec<f64>> {
    let regrets = read(py, &state)?;
    check(members.shape() == [regrets.width, state.0.shape()[0]])?;
    let means = regrets
        .combine(&members.to_vec(py)?, age, block)
        .map_err(PyValueError::new_err)?;
    if means.iter().any(|v| !v.is_finite()) {
        return Err(PyOverflowError::new_err(
            "Forecast arithmetic exceeds the float range",
        ));
    }
    Ok(means)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ensemble_update, module)?)?;
    module.add_function(wrap_pyfunction!(ensemble_weights, module)?)?;
    module.add_function(wrap_pyfunction!(ensemble_combine, module)?)?;
    Ok(())
}
