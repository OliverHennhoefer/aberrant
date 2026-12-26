//! Sliding statistics shared by detectors, calibration and preprocessing.

use aberrant_core::stats;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(module = "aberrant_rs")]
#[derive(Clone)]
struct ScoreWindow(stats::History);

#[pymethods]
impl ScoreWindow {
    #[new]
    #[pyo3(signature = (size, ordered, lookback = 0))]
    fn new(size: usize, ordered: bool, lookback: usize) -> PyResult<Self> {
        stats::History::new(size, lookback, ordered)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn __len__(&self) -> usize {
        self.0.recent().len()
    }

    #[getter]
    fn recent(&self) -> Vec<f64> {
        self.0.recent().iter().copied().collect()
    }

    #[getter]
    fn ordered(&self) -> Vec<f64> {
        self.0.ordered().to_vec()
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn add(&mut self, value: f64) {
        self.0.add(value);
    }

    fn extend(&mut self, values: Vec<f64>) {
        for v in values {
            self.0.add(v);
        }
    }

    fn robust_preview(&self, x: f64, fallback: f64) -> Option<(Self, (f64, f64))> {
        let mut next = self.clone();
        next.0.add(x);
        let stats = aberrant_core::transform::robust(next.0.ordered(), fallback)?;
        Some((next, stats))
    }

    fn rank(&self, score: f64) -> PyResult<f64> {
        self.0
            .rank(score)
            .ok_or_else(|| PyValueError::new_err("rank needs an ordered window"))
    }

    fn zscore(&self, score: f64) -> Option<f64> {
        self.0.zscore(score)
    }

    fn mad_score(&mut self, x: f64, floor: f64) -> PyResult<f64> {
        self.0
            .mad_score(x, floor)
            .ok_or_else(|| PyValueError::new_err("MAD needs an ordered window"))
    }
}

#[pyclass(module = "aberrant_rs")]
struct RollingMoments(stats::RollingMoments);

#[pymethods]
impl RollingMoments {
    #[new]
    fn new(size: usize) -> PyResult<Self> {
        stats::RollingMoments::new(size)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn __len__(&self) -> usize {
        self.0.values().len()
    }

    #[getter]
    fn recent(&self) -> Vec<f64> {
        self.0.values().iter().copied().collect()
    }

    #[getter]
    fn moments(&self) -> (f64, f64, usize) {
        self.0.moments()
    }

    fn restore(&mut self, values: Vec<f64>, mean: f64, m2: f64, updates: usize) -> PyResult<()> {
        self.0
            .restore(values, mean, m2, updates)
            .map_err(PyValueError::new_err)
    }

    fn add(&mut self, value: f64, block: usize) {
        self.0.add(value, block);
    }

    fn score(&self, x: f64, floor: f64) -> f64 {
        self.0.score(x, floor)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ScoreWindow>()?;
    module.add_class::<RollingMoments>()?;
    Ok(())
}
