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
enum Limit<'a, 'py> {
    None,
    Scalar(&'a Bound<'py, PyAny>),
    Mapping(&'a Bound<'py, PyDict>),
}

impl<'a, 'py> Limit<'a, 'py> {
    fn from_py(limit: &'a Bound<'py, PyAny>) -> Self {
        if limit.is_none() {
            Self::None
        } else if let Ok(mapping) = limit.cast::<PyDict>() {
            Self::Mapping(mapping)
        } else {
            Self::Scalar(limit)
        }
    }

    fn test(
        &self,
        key: &Bound<'py, PyAny>,
        compare: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<bool>,
    ) -> PyResult<bool> {
        match self {
            Self::None => Ok(false),
            Self::Scalar(value) => compare(value),
            Self::Mapping(mapping) => mapping.get_item(key)?.as_ref().map_or(Ok(false), compare),
        }
    }
}

#[pyfunction]
fn threshold_score<'py>(
    values: &Bound<'py, PyDict>,
    ceiling: &Bound<'py, PyAny>,
    floor: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    let upper = Limit::from_py(ceiling);
    let lower = Limit::from_py(floor);
    for (key, value) in values {
        if upper.test(&key, |limit| value.gt(limit))?
            || lower.test(&key, |limit| value.lt(limit))?
        {
            return Ok(1.0);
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
