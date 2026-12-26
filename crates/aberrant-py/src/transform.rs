//! Fast paths for plain feature dictionaries and dense projections.
//!
//! A missing result sends the event through Python's original coercion
//! and validation path. Learning validates the entire event before writes.

#![allow(
    clippy::needless_pass_by_value,
    reason = "owned buffer arguments at the Python boundary"
)]
use crate::buffers::check;
use aberrant_core::transform;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple};

pub(super) fn event<'py>(x: &Bound<'py, PyAny>) -> Option<Bound<'py, PyDict>> {
    let data = x.cast_exact::<PyDict>().ok()?;
    for (name, value) in data {
        if !name.is_exact_instance_of::<PyString>()
            || !value.cast_exact::<PyFloat>().ok()?.value().is_finite()
        {
            return None;
        }
    }
    Some(data.clone())
}

#[pyfunction]
fn minmax_learn(
    x: &Bound<'_, PyAny>,
    mins: &Bound<'_, PyDict>,
    maxes: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    let Some(values) = event(x) else {
        return Ok(false);
    };
    for (name, v) in values.iter() {
        let value = v.extract::<f64>()?;
        let lo = mins
            .get_item(&name)?
            .map_or(Ok(f64::INFINITY), |prev| prev.extract::<f64>())?;
        let hi = maxes
            .get_item(&name)?
            .map_or(Ok(f64::NEG_INFINITY), |prev| prev.extract::<f64>())?;
        if value < lo {
            mins.set_item(&name, &v)?;
        }
        if value > hi {
            maxes.set_item(&name, &v)?;
        }
    }
    Ok(true)
}

#[pyfunction]
fn minmax_transform<'py>(
    x: &Bound<'py, PyAny>,
    mins: &Bound<'py, PyDict>,
    maxes: &Bound<'py, PyDict>,
    range: (f64, f64),
    clip: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(values) = event(x) else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    for (name, v) in values.iter() {
        let value = if mins.is_empty() {
            range.0
        } else {
            let (Some(lo), Some(hi)) = (mins.get_item(&name)?, maxes.get_item(&name)?) else {
                return Ok(None);
            };
            transform::min_max(v.extract()?, lo.extract()?, hi.extract()?, range, clip)
        };
        out.set_item(name, value)?;
    }
    Ok(Some(out))
}

#[pyfunction]
fn standard_learn(
    x: &Bound<'_, PyAny>,
    counts: &Bound<'_, PyDict>,
    means: &Bound<'_, PyDict>,
    m2: &Bound<'_, PyDict>,
    with_std: bool,
) -> PyResult<bool> {
    let Some(values) = event(x) else {
        return Ok(false);
    };
    let mut pending = Vec::with_capacity(values.len());
    for (key, value) in values.iter() {
        let count = if let Some(n) = counts.get_item(&key)? {
            let Ok(n) = n.extract::<u64>() else {
                return Ok(false);
            };
            let Some(next) = n.checked_add(1) else {
                return Ok(false);
            };
            next
        } else {
            1
        };
        let old = means
            .get_item(&key)?
            .map_or(Ok(0.0), |v| v.extract::<f64>())?;
        let squares = if with_std {
            Some(m2.get_item(&key)?.map_or(Ok(0.), |v| v.extract::<f64>())?)
        } else {
            None
        };
        let (mean, squares) = transform::moments(value.extract()?, old, count, squares);
        pending.push((key, count, mean, squares));
    }
    for (key, count, mean, squares) in pending {
        counts.set_item(&key, count)?;
        means.set_item(&key, mean)?;
        if let Some(s) = squares {
            m2.set_item(key, s)?;
        }
    }
    Ok(true)
}

#[pyfunction]
fn standard_transform<'py>(
    x: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyDict>,
    means: &Bound<'py, PyDict>,
    m2: &Bound<'py, PyDict>,
    with_std: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(values) = event(x) else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    for (key, v) in values.iter() {
        if counts.is_empty() {
            out.set_item(key, 0.0)?;
            continue;
        }
        let Some(mean) = means.get_item(&key)? else {
            return Ok(None);
        };
        let var = if with_std {
            let (Some(n), Some(s)) = (counts.get_item(&key)?, m2.get_item(&key)?) else {
                return Ok(None);
            };
            let count = n.extract::<f64>()?;
            Some(if count > 0.0 {
                s.extract::<f64>()? / count
            } else {
                0.0
            })
        } else {
            None
        };
        let Some(scaled) = transform::standard(v.extract()?, mean.extract()?, var) else {
            return Ok(None);
        };
        out.set_item(key, scaled)?;
    }
    Ok(Some(out))
}

#[pyfunction]
fn projection_values(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    names: &Bound<'_, PyTuple>,
    out: PyBuffer<f64>,
) -> PyResult<bool> {
    let Ok(values) = x.cast_exact::<PyDict>() else {
        return Ok(false);
    };
    if values.len() != names.len() {
        return Ok(false);
    }
    check(out.shape() == [names.len()])?;
    let mut data = Vec::with_capacity(names.len());
    for name in names {
        let Some(obj) = values.get_item(name)? else {
            return Ok(false);
        };
        let Ok(value) = obj.cast_exact::<PyFloat>() else {
            return Ok(false);
        };
        if !value.value().is_finite() {
            return Ok(false);
        }
        data.push(value.value());
    }
    out.copy_from_slice(py, &data)?;
    Ok(true)
}

#[pyfunction]
fn projection_result(py: Python<'_>, data: PyBuffer<f64>) -> PyResult<Bound<'_, PyDict>> {
    check(data.dimensions() == 1)?;
    let result = PyDict::new(py);
    for (i, v) in data.to_vec(py)?.into_iter().enumerate() {
        result.set_item(format!("component_{i}"), v)?;
    }
    Ok(result)
}

#[pyfunction]
fn pca_matrix(
    py: Python<'_>,
    values: PyBuffer<f64>,
    projected: PyBuffer<f64>,
    decay: f64,
    residual: Option<f64>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    let width = values
        .item_count()
        .saturating_add(usize::from(residual.is_some()));
    check(
        values.dimensions() == 1
            && values.shape() == projected.shape()
            && out.shape() == [width, width],
    )?;
    let matrix = transform::rank_one(&values.to_vec(py)?, projected.to_vec(py)?, decay, residual)
        .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &matrix)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(minmax_learn, module)?)?;
    module.add_function(wrap_pyfunction!(minmax_transform, module)?)?;
    module.add_function(wrap_pyfunction!(standard_learn, module)?)?;
    module.add_function(wrap_pyfunction!(standard_transform, module)?)?;
    module.add_function(wrap_pyfunction!(projection_values, module)?)?;
    module.add_function(wrap_pyfunction!(projection_result, module)?)?;
    module.add_function(wrap_pyfunction!(pca_matrix, module)?)?;
    Ok(())
}
