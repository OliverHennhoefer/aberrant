//! Portable calibration windows shared by all score calibrators.
use aberrant_core::stats::calibration::{Calibration, Expert, Weighted, learn_experts};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

#[pyclass(module = "aberrant_rs")]
struct CalibrationWindow(Calibration);

#[pymethods]
impl CalibrationWindow {
    #[new]
    fn new(size: usize, lookback: usize) -> PyResult<Self> {
        Calibration::new(size, lookback)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn restore(&mut self, values: Vec<f64>, ordered: Vec<f64>) -> PyResult<()> {
        self.0
            .restore(values, ordered)
            .map_err(PyValueError::new_err)
    }
    fn push(&mut self, score: f64, maximum: f64) -> PyResult<f64> {
        self.0.push(score, maximum).map_err(PyValueError::new_err)
    }
    #[getter]
    fn ordered(&self) -> Vec<f64> {
        self.0.ordered().to_vec()
    }
    fn recent(&self, n: usize) -> Vec<f64> {
        self.0.recent(n)
    }
    fn range(&self, n: usize, spread: bool) -> f64 {
        self.0.range(n, spread)
    }
    fn moments(&self, n: usize) -> Option<(f64, f64)> {
        aberrant_core::stats::bayes::moments_iter(self.0.recent_iter(n))
    }
    fn beta(&self, score: f64) -> f64 {
        self.0.beta(score)
    }
    fn quantile(&self, beta: f64) -> f64 {
        self.0.quantile(beta)
    }
    #[staticmethod]
    fn learn_experts(
        mut experts: Vec<Expert>,
        score: f64,
        spread: f64,
        tau: f64,
        norm: f64,
    ) -> (f64, Vec<(f64, f64, f64, f64)>) {
        let next = learn_experts(&mut experts, score, spread, tau, norm);
        (
            next,
            experts
                .into_iter()
                .map(|(_, _, q, squares, z, wz)| (q, squares, z, wz))
                .collect(),
        )
    }
    fn thresholds(&self, alphas: Vec<f64>, maximum: f64, aggregate: bool) -> PyResult<Vec<f64>> {
        let empty = self.0.is_empty();
        let scale = (self.0.len() + 1) as f64;
        alphas
            .into_iter()
            .map(|alpha| {
                let beta = 1. - alpha;
                if !empty {
                    if beta.is_nan() {
                        return Err(PyValueError::new_err("cannot convert float NaN to integer"));
                    }
                    if beta > 0. && !(scale * beta).is_finite() {
                        return Err(PyOverflowError::new_err(
                            "cannot convert float infinity to integer",
                        ));
                    }
                }
                let threshold = self.0.quantile(beta);
                Ok(if aggregate {
                    if threshold.is_finite() {
                        threshold
                    } else {
                        maximum.copysign(threshold)
                    }
                } else if empty {
                    threshold
                } else if maximum == 0. || threshold <= -maximum {
                    -maximum
                } else if threshold >= maximum {
                    maximum
                } else {
                    threshold
                })
            })
            .collect()
    }
}

#[pyclass(module = "aberrant_rs")]
struct WeightedWindow {
    scores: Weighted,
    weights: Vec<f64>,
}

#[pymethods]
impl WeightedWindow {
    #[new]
    fn new(size: usize, weights: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            scores: Weighted::new(size).map_err(PyValueError::new_err)?,
            weights,
        })
    }
    fn push(&mut self, score: f64) -> PyResult<()> {
        self.scores.push(score).map_err(PyValueError::new_err)
    }
    fn recent(&self) -> Vec<f64> {
        self.scores.recent()
    }
    fn belief(&self, coefficient: f64, low: f64, high: f64, target: f64) -> PyResult<f64> {
        self.scores
            .belief(&self.weights, coefficient, low, high, target)
            .map_err(PyValueError::new_err)
    }
    #[allow(clippy::needless_pass_by_value, reason = "PyO3 argument conversion")]
    fn changepoint(&self, runs: Vec<(usize, f64)>, alpha: f64) -> PyResult<f64> {
        self.scores
            .changepoint(&runs, &self.weights, alpha)
            .map_err(PyValueError::new_err)
    }
    fn items(&self) -> Vec<(f64, usize)> {
        self.scores.items().collect()
    }
    fn quantile(&self, alpha: f64) -> PyResult<f64> {
        self.scores
            .quantile(&self.weights, alpha)
            .map_err(PyValueError::new_err)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CalibrationWindow>()?;
    module.add_class::<WeightedWindow>()?;
    Ok(())
}
