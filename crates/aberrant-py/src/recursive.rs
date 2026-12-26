//! Per-origin autoregressive designs and reservoir transitions.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 buffer arguments")]
use crate::buffers::check;
use aberrant_core::forecast::recursive::{self, Path};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

#[pyclass(module = "aberrant_rs")]
struct ForecastPath(Path);

#[pymethods]
impl ForecastPath {
    #[new]
    fn new(
        lags: Vec<usize>,
        coefficients: Vec<(usize, f64)>,
        values: Vec<f64>,
        lagged: Vec<f64>,
    ) -> PyResult<Self> {
        Path::new(lags, coefficients, values, lagged)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn design(&mut self, py: Python<'_>, out: PyBuffer<f64>) -> PyResult<()> {
        check(out.dimensions() == 1)?;
        out.copy_from_slice(py, self.0.design())
    }
    fn features<'py>(
        &mut self,
        names: &Bound<'py, pyo3::types::PyTuple>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let design = self.0.design();
        check(names.len() == design.len() - 1)?;
        let result = pyo3::types::PyDict::new(names.py());
        for (name, value) in names.iter().zip(design) {
            result.set_item(name, *value)?;
        }
        Ok(result)
    }
    fn advance(&mut self, step: f64) -> PyResult<f64> {
        self.0
            .advance(step)
            .ok_or_else(|| PyOverflowError::new_err("Forecast arithmetic exceeds the float range"))
    }
}

#[pyfunction]
fn echo_drive(
    py: Python<'_>,
    projected: PyBuffer<f64>,
    inputs: PyBuffer<f64>,
    biases: PyBuffer<f64>,
    u: f64,
) -> PyResult<()> {
    check(
        projected.dimensions() == 1
            && projected.shape() == inputs.shape()
            && inputs.shape() == biases.shape(),
    )?;
    let mut z = projected.to_vec(py)?;
    recursive::drive(&mut z, &inputs.to_vec(py)?, &biases.to_vec(py)?, u);
    projected.copy_from_slice(py, &z)
}

#[pyfunction]
fn echo_readout(
    py: Python<'_>,
    state: PyBuffer<f64>,
    driven: PyBuffer<f64>,
    leak: f64,
    u: f64,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    check(
        state.dimensions() == 1
            && state.shape() == driven.shape()
            && out.shape() == [state.item_count().saturating_add(2)],
    )?;
    let next = recursive::readout(state.to_vec(py)?, &driven.to_vec(py)?, leak, u);
    out.copy_from_slice(py, &next)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ForecastPath>()?;
    module.add_function(wrap_pyfunction!(echo_drive, module)?)?;
    module.add_function(wrap_pyfunction!(echo_readout, module)?)?;
    Ok(())
}
