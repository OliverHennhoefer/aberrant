//! Arithmetic adapters for point forecasts, calibrated intervals and
//! seasonal updates. The caller retains the original portable containers.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts owned sequences"
)]

use aberrant_core::forecast::{self, seasonal};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

#[pyfunction]
fn residual_score(value: f64, expected: f64, spread: Option<f64>) -> (f64, f64) {
    forecast::residual(value, expected, spread)
}

#[pyfunction]
fn score_error(value: f64, expected: f64, spread: Option<f64>) -> f64 {
    forecast::residual(value, expected, spread).0
}

// Forecast validates that both tuples have the same length and the
// grid increases strictly. Read only the bracketing points, even for
// large grids. Errors return to the reference for its usual diagnostics.
fn bounds(
    levels: &Bound<'_, PyTuple>,
    row: &Bound<'_, PyTuple>,
    alpha: f64,
) -> PyResult<Option<(f64, f64)>> {
    let n = levels.len();
    let lower = alpha / 2.;
    let upper = 1. - lower;
    let grid = |i| levels.get_item(i)?.extract::<f64>();
    let value = |i| row.get_item(i)?.extract::<f64>();
    if n == 0 || row.len() != n || !(lower >= grid(0)? && upper <= grid(n - 1)?) {
        return Ok(None);
    }
    let quantile = |p: f64| -> PyResult<f64> {
        if n == 1 {
            return value(0);
        }
        // At an exact match interpolate from the preceding point too.
        // Simply returning the endpoint may change the last bit.
        let (mut low, mut high) = (0_usize, n - 1);
        while low + 1 < high {
            let mid = low.midpoint(high);
            if p <= grid(mid)? {
                high = mid;
            } else {
                low = mid;
            }
        }
        let left = grid(low)?;
        let weight = (p - left) / (grid(high)? - left);
        let x = value(low)?;
        Ok(x + weight * (value(high)? - x))
    };
    Ok(Some((quantile(lower)?, quantile(upper)?)))
}

#[pyfunction]
fn quantile_score(
    value: f64,
    levels: &Bound<'_, PyTuple>,
    row: &Bound<'_, PyTuple>,
    alpha: f64,
) -> PyResult<Option<f64>> {
    Ok(bounds(levels, row, alpha)?.map(|(low, high)| forecast::quantile_score(value, low, high)))
}

#[pyfunction]
fn score_interval(mean: f64, spread: Option<f64>, threshold: f64) -> (f64, f64) {
    forecast::interval(mean, spread, threshold)
}

#[pyfunction]
fn quantile_interval(
    threshold: f64,
    levels: &Bound<'_, PyTuple>,
    row: &Bound<'_, PyTuple>,
    alpha: f64,
) -> PyResult<Option<(f64, f64)>> {
    Ok(bounds(levels, row, alpha)?
        .map(|(low, high)| forecast::quantile_interval(low, high, threshold)))
}

#[pyfunction]
fn update_errors(
    mae: Vec<f64>,
    y: f64,
    predictions: Vec<Option<f64>>,
    alpha: f64,
    weights: Option<Vec<f64>>,
) -> PyResult<Vec<f64>> {
    forecast::update_errors(mae, y, &predictions, alpha, weights.as_deref()).map_err(|message| {
        if message == "invalid forecast error dimensions" {
            PyValueError::new_err(message)
        } else {
            PyOverflowError::new_err(message)
        }
    })
}

#[pyfunction]
fn lead_scales(
    py: Python<'_>,
    mae: Vec<f64>,
    floor: f64,
    stale: usize,
) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, forecast::scales(&mae, floor, stale))
}

#[pyfunction]
fn seasonal_forecast<'py>(
    values: &Bound<'py, PyList>,
    start: usize,
    horizon: usize,
    replacement: Option<(usize, f64)>,
    components: Option<(f64, f64)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let m = values.len();
    if m == 0 || start >= m || horizon == 0 || replacement.is_some_and(|(i, _)| i >= m) {
        return Err(PyValueError::new_err(
            "invalid seasonal forecast dimensions",
        ));
    }
    // Read only the horizon's offsets, including one pending replacement.
    // The full cycle can be much longer than the forecast.
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(horizon)
        .map_err(|_| PyMemoryError::new_err("forecast is too large"))?;
    for i in 0..horizon {
        let index = (start + i % m) % m;
        let offset = if let Some((_, value)) = replacement.filter(|(j, _)| *j == index) {
            value
        } else {
            values.get_item(index)?.extract::<f64>()?
        };
        offsets.push(offset);
    }
    seasonal::project(&mut offsets, components).map_err(PyOverflowError::new_err)?;
    PyTuple::new(values.py(), offsets)
}

#[pyfunction]
fn holt_update(
    state: (f64, f64, f64),
    value: Option<f64>,
    rates: (f64, f64, f64),
) -> PyResult<(f64, f64, f64)> {
    let (level, trend, season) = state;
    let next = seasonal::Components {
        level,
        trend,
        season,
    }
    .updated(value, rates)
    .map_err(PyOverflowError::new_err)?;
    Ok((next.level, next.trend, next.season))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(residual_score, module)?)?;
    module.add_function(wrap_pyfunction!(score_error, module)?)?;
    module.add_function(wrap_pyfunction!(quantile_score, module)?)?;
    module.add_function(wrap_pyfunction!(score_interval, module)?)?;
    module.add_function(wrap_pyfunction!(quantile_interval, module)?)?;
    module.add_function(wrap_pyfunction!(update_errors, module)?)?;
    module.add_function(wrap_pyfunction!(lead_scales, module)?)?;
    module.add_function(wrap_pyfunction!(seasonal_forecast, module)?)?;
    module.add_function(wrap_pyfunction!(holt_update, module)?)?;
    Ok(())
}
