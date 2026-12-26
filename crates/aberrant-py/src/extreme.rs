//! Buffer and checkpoint adapters for the generalized Pareto tail fit.
#![allow(clippy::needless_pass_by_value, reason = "PyO3 buffer arguments")]
use crate::buffers::check;
use aberrant_core::stats::extreme::{self, Peaks, State};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;

type Snapshot = (Vec<f64>, Vec<f64>, Vec<f64>, Option<f64>, usize);

#[pyclass(module = "aberrant_rs")]
struct PeakWindow(Peaks);

#[pymethods]
impl PeakWindow {
    #[new]
    fn new(
        size: usize,
        depth: usize,
        level: f64,
        min_scores: usize,
        min_peaks: usize,
    ) -> PyResult<Self> {
        Peaks::new(size, depth, level, min_scores, min_peaks)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn snapshot(&self) -> Snapshot {
        let state = self.0.state();
        (
            state.window.iter().copied().collect(),
            state.ordered.clone(),
            state.recent.iter().copied().collect(),
            state.initial,
            state.since,
        )
    }
    fn restore(&mut self, state: Snapshot) -> PyResult<()> {
        let (window, ordered, recent, initial, since) = state;
        self.0
            .restore(State {
                window: window.into(),
                ordered,
                recent: recent.into(),
                initial,
                since,
            })
            .map_err(PyValueError::new_err)
    }
    fn push(&mut self, score: f64) -> PyResult<Option<bool>> {
        self.0.push(score).map_err(crate::numeric_error)
    }
    #[pyo3(signature=(alpha,tail=None))]
    fn predict(&self, alpha: f64, tail: Option<f64>) -> PyResult<f64> {
        self.0.predict(alpha, tail).map_err(crate::numeric_error)
    }
    fn excesses(&self, alpha: f64) -> Option<(f64, usize, Vec<f64>)> {
        self.0.excesses(alpha)
    }
}

#[pyfunction]
fn grimshaw_grid(
    py: Python<'_>,
    shifted: PyBuffer<f64>,
    logs: PyBuffer<f64>,
    block: usize,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    check(
        shifted.dimensions() == 2
            && shifted.shape() == logs.shape()
            && out.shape() == [shifted.shape()[0]],
    )?;
    if out.readonly() {
        return Err(PyBufferError::new_err("Object is not writable."));
    }
    let values = shifted.to_vec(py)?;
    let log_values = logs.to_vec(py)?;
    let width = shifted.shape()[1];
    let result = py
        .detach(|| extreme::grimshaw(values, &log_values, width, block))
        .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &result)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PeakWindow>()?;
    module.add_function(wrap_pyfunction!(grimshaw_grid, module)?)?;
    Ok(())
}
