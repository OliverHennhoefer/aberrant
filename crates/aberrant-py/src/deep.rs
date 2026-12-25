//! Buffer boundaries for lightweight autoencoders and CPU tensor checks.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::deep::{self, Failure, Moments, Weights};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

fn failure(error: Failure) -> PyErr {
    match error {
        Failure::Shape => PyValueError::new_err("incompatible autoencoder dimensions"),
        Failure::Overflow(label) => {
            PyOverflowError::new_err(format!("Autoencoder {label} exceeds the float64 range"))
        }
    }
}

type Stats = (PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>);
type Layers = (PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>);

fn moments(py: Python<'_>, state: &Stats) -> PyResult<Moments> {
    let d = state.0.item_count();
    check(state.0.dimensions() == 1 && state.1.shape() == [d] && state.2.shape() == [d, d])?;
    Ok(Moments {
        total: state.0.to_vec(py)?,
        squared: state.1.to_vec(py)?,
        cross: state.2.to_vec(py)?,
    })
}

#[pyfunction]
fn kitnet_preview(py: Python<'_>, x: PyBuffer<f64>, state: Stats, out: Stats) -> PyResult<()> {
    check(
        x.shape() == state.0.shape()
            && out.0.shape() == state.0.shape()
            && out.1.shape() == state.1.shape()
            && out.2.shape() == state.2.shape()
            && !out.0.readonly()
            && !out.1.readonly()
            && !out.2.readonly(),
    )?;
    let mut m = moments(py, &state)?;
    m.preview(&x.to_vec(py)?).map_err(failure)?;
    out.0.copy_from_slice(py, &m.total)?;
    out.1.copy_from_slice(py, &m.squared)?;
    out.2.copy_from_slice(py, &m.cross)
}

#[pyfunction]
fn kitnet_groups(
    py: Python<'_>,
    state: Stats,
    count: f64,
    limit: usize,
    block: usize,
) -> PyResult<Vec<Vec<usize>>> {
    moments(py, &state)?
        .groups(count, limit, block)
        .map_err(failure)
}

#[pyfunction]
fn kitnet_residual(
    py: Python<'_>,
    error: PyBuffer<f64>,
    gradient: Option<PyBuffer<f64>>,
) -> PyResult<f64> {
    check(error.dimensions() == 1 && !error.readonly())?;
    let mut data = error.to_vec(py)?;
    let scale = if let Some(grad) = gradient {
        check(!grad.readonly() && grad.shape() == error.shape())?;
        let mut values = vec![0.0; data.len()];
        let scale = deep::residual(&mut data, Some(&mut values)).map_err(failure)?;
        grad.copy_from_slice(py, &values)?;
        scale
    } else {
        deep::residual(&mut data, None).map_err(failure)?
    };
    error.copy_from_slice(py, &data)?;
    Ok(scale)
}

#[pyfunction]
fn kitnet_propose(
    py: Python<'_>,
    state: Layers,
    step: Layers,
    rate: f64,
    out: Layers,
) -> PyResult<()> {
    let (input, hidden, gradient, backprop) = step;
    let (width, units) = (input.item_count(), hidden.item_count());
    check(
        input.dimensions() == 1
            && hidden.dimensions() == 1
            && gradient.shape() == [width]
            && backprop.shape() == [units],
    )?;
    for p in [&state, &out] {
        check(
            p.0.shape() == [units, width]
                && p.1.shape() == [units]
                && p.2.shape() == [width, units]
                && p.3.shape() == [width],
        )?;
    }
    check(!out.0.readonly() && !out.1.readonly() && !out.2.readonly() && !out.3.readonly())?;
    let mut params = Weights {
        w1: state.0.to_vec(py)?,
        b1: state.1.to_vec(py)?,
        w2: state.2.to_vec(py)?,
        b2: state.3.to_vec(py)?,
    };
    params
        .propose(
            &input.to_vec(py)?,
            &hidden.to_vec(py)?,
            &gradient.to_vec(py)?,
            backprop.to_vec(py)?,
            rate,
        )
        .map_err(failure)?;
    out.0.copy_from_slice(py, &params.w1)?;
    out.1.copy_from_slice(py, &params.b1)?;
    out.2.copy_from_slice(py, &params.w2)?;
    out.3.copy_from_slice(py, &params.b2)
}

#[pyfunction]
fn tensor_input_f32(py: Python<'_>, sample: PyBuffer<f64>, out: PyBuffer<f32>) -> PyResult<()> {
    check(sample.dimensions() == 1 && sample.shape() == out.shape())?;
    let converted = deep::float_input(&sample.to_vec(py)?).map_err(|_| {
        PyOverflowError::new_err("Input exceeds the autoencoder tensor's numeric range")
    })?;
    out.copy_from_slice(py, &converted)
}

#[pyfunction]
fn tensor_finite_f32(py: Python<'_>, values: PyBuffer<f32>) -> PyResult<bool> {
    Ok(values.to_vec(py)?.iter().all(|v| v.is_finite()))
}

#[pyfunction]
fn tensor_finite_f64(py: Python<'_>, values: PyBuffer<f64>) -> PyResult<bool> {
    Ok(values.to_vec(py)?.iter().all(|v| v.is_finite()))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kitnet_preview, module)?)?;
    module.add_function(wrap_pyfunction!(kitnet_groups, module)?)?;
    module.add_function(wrap_pyfunction!(kitnet_residual, module)?)?;
    module.add_function(wrap_pyfunction!(kitnet_propose, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_input_f32, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_finite_f32, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_finite_f64, module)?)?;
    Ok(())
}
