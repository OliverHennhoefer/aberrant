//! Baseline scoring and exact float64 nearest-neighbor search.

use aberrant_core::distance::knn::Knn;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence, PyTuple};

use crate::buffers::check;

#[pyfunction]
fn null_scores<'py>(xs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PySequence>> {
    let count = if xs.is_exact_instance_of::<PyList>() || xs.is_exact_instance_of::<PyTuple>() {
        xs.len()?
    } else {
        xs.try_iter()?
            .try_fold(0, |n, event| event.map(|_| n + 1))?
    };
    PyList::new(xs.py(), [0.0])?.as_sequence().repeat(count)
}

// Use Python's rich comparison for bounds. Scalars can be arbitrary-size
// integers and unused entries of per-feature maps must never be coerced.
fn bound<'py>(
    limit: &Bound<'py, PyAny>,
    key: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if limit.is_none() {
        Ok(None)
    } else if let Ok(mapping) = limit.cast::<PyDict>() {
        mapping.get_item(key)
    } else {
        Ok(Some(limit.clone()))
    }
}

#[pyfunction]
fn threshold_score<'py>(
    values: &Bound<'py, PyDict>,
    ceiling: &Bound<'py, PyAny>,
    floor: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    for (key, value) in values {
        if let Some(upper) = bound(ceiling, &key)? {
            if value.gt(upper)? {
                return Ok(1.0);
            }
        }
        if let Some(lower) = bound(floor, &key)? {
            if value.lt(lower)? {
                return Ok(1.0);
            }
        }
    }
    Ok(0.0)
}

#[pyclass(module = "aberrant_rs")]
struct KnnWindow(Knn);

#[pymethods]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts owned buffers and vectors"
)]
impl KnnWindow {
    #[new]
    fn new(window_size: usize) -> PyResult<Self> {
        Knn::new(window_size)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn learn(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.0.learn(&values).map_err(PyValueError::new_err)
    }

    fn squared_distances(
        &self,
        py: Python<'_>,
        query: Vec<f64>,
        output: PyBuffer<f64>,
        block: usize,
    ) -> PyResult<()> {
        let distances = self
            .0
            .squared_distances(&query, block)
            .map_err(PyValueError::new_err)?;
        output.copy_from_slice(py, &distances)
    }

    fn export_rows(&self, py: Python<'_>, output: PyBuffer<f64>) -> PyResult<()> {
        output.copy_from_slice(py, self.0.rows())
    }

    fn import_rows(&mut self, py: Python<'_>, rows: PyBuffer<f64>, next: usize) -> PyResult<()> {
        check(rows.dimensions() == 2)?;
        self.0
            .restore(rows.to_vec(py)?, rows.shape()[1], next)
            .map_err(PyValueError::new_err)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KnnWindow>()?;
    module.add_function(wrap_pyfunction!(null_scores, module)?)?;
    module.add_function(wrap_pyfunction!(threshold_score, module)?)?;
    Ok(())
}
