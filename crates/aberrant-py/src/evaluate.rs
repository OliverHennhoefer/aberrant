//! Evaluation adapters. Only copy plain finite feature dictionaries here.
//! Event errors and nonstandard mappings use the original Python validation.
#![allow(clippy::needless_pass_by_value, reason = "PyO3 buffer arguments")]
use crate::buffers::check;
use crate::transform::event;
use aberrant_core::evaluate;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn evaluation_event<'py>(x: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(row) = event(x) else {
        return Ok(None);
    };
    if row.is_empty() || row.contains("")? {
        return Ok(None);
    }
    row.copy().map(Some)
}

#[pyfunction]
fn ranking_metrics(pairs: Vec<(u8, f64)>, block: usize) -> PyResult<evaluate::Ranking> {
    evaluate::ranking(pairs, block).map_err(PyValueError::new_err)
}

#[pyclass(frozen, module = "aberrant_rs")]
struct RangeCurves(evaluate::RangeCurves);

#[pymethods]
impl RangeCurves {
    #[new]
    #[pyo3(signature = (labels, scores, grid, max_margin = None))]
    fn new(
        py: Python<'_>,
        labels: PyBuffer<f64>,
        scores: PyBuffer<f64>,
        grid: PyBuffer<f64>,
        max_margin: Option<usize>,
    ) -> PyResult<Self> {
        check(
            labels.dimensions() == 1 && scores.shape() == labels.shape() && grid.dimensions() == 1,
        )?;
        evaluate::RangeCurves::new(
            labels.to_vec(py)?,
            scores.to_vec(py)?,
            grid.to_vec(py)?,
            max_margin,
        )
        .map(Self)
        .map_err(PyValueError::new_err)
    }
    fn curve(
        &self,
        py: Python<'_>,
        margin: usize,
        tpr: PyBuffer<f64>,
        fpr: PyBuffer<f64>,
        precision: PyBuffer<f64>,
    ) -> PyResult<()> {
        let [tp, fp, prec] = self.0.curve(margin);
        check(
            !tpr.readonly()
                && !fpr.readonly()
                && !precision.readonly()
                && tpr.shape() == [tp.len()]
                && fpr.shape() == [fp.len()]
                && precision.shape() == [prec.len()],
        )?;
        tpr.copy_from_slice(py, &tp)?;
        fpr.copy_from_slice(py, &fp)?;
        precision.copy_from_slice(py, &prec)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RangeCurves>()?;
    module.add_function(wrap_pyfunction!(evaluation_event, module)?)?;
    module.add_function(wrap_pyfunction!(ranking_metrics, module)?)?;
    Ok(())
}
