//! Transform validated Python mappings without changing their order.
//! Unsupported input types and schema errors return to Python so coercion,
//! validation messages and handling of user-defined mappings stay shared.

use crate::transform::event;
use aberrant_core::features;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyFrozenSet, PyInt, PyString, PyTuple};

type Row<'py> = Option<Bound<'py, PyDict>>;

#[pyfunction]
fn copy_features<'py>(x: &Bound<'py, PyAny>) -> PyResult<Row<'py>> {
    event(x).map(|d| d.copy()).transpose()
}

#[pyfunction]
fn select_features<'py>(
    x: &Bound<'py, PyAny>,
    names: &Bound<'py, PyTuple>,
    exact: bool,
) -> PyResult<Row<'py>> {
    let Some(data) = event(x) else {
        return Ok(None);
    };
    if exact && data.len() != names.len() {
        return Ok(None);
    }
    let out = PyDict::new(x.py());
    for name in names {
        let Some(value) = data.get_item(&name)? else {
            return Ok(None);
        };
        out.set_item(name, value)?;
    }
    Ok(Some(out))
}

#[pyfunction]
fn rename_features<'py>(x: &Bound<'py, PyAny>, mapping: &Bound<'py, PyDict>) -> PyResult<Row<'py>> {
    let Some(data) = event(x) else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    let mut matched = 0;
    for (name, value) in data.iter() {
        if let Some(other) = mapping.get_item(&name)? {
            matched += 1;
            out.set_item(other, value)?;
        } else {
            out.set_item(name, value)?;
        }
    }
    Ok((matched == mapping.len() && data.len() == out.len()).then_some(out))
}

#[pyfunction]
fn signed_features<'py>(
    x: &Bound<'py, PyAny>,
    selected: Option<&Bound<'py, PyFrozenSet>>,
) -> PyResult<Row<'py>> {
    let Some(data) = event(x) else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    let mut matched = 0;
    for (name, value) in data.iter() {
        if let Some(names) = selected {
            if !names.contains(&name)? {
                out.set_item(name, value)?;
                continue;
            }
        }
        matched += 1;
        out.set_item(name, features::signed_log(value.extract()?))?;
    }
    Ok(selected
        .is_none_or(|names| names.len() == matched)
        .then_some(out))
}

#[pyfunction]
fn calendar_features<'py>(
    x: &Bound<'py, PyAny>,
    time_key: &Bound<'py, PyString>,
    date: (i32, usize, u32, u32),
    seconds: f64,
    cycles: Vec<Bound<'py, PyString>>,
) -> PyResult<Row<'py>> {
    let Ok(row) = x.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    if !row.contains(time_key)? {
        return Ok(None);
    }
    let Ok(prefix) = time_key.to_str() else {
        return Ok(None);
    };
    let (year, month, day, weekday) = date;
    let Some(phases) = features::phases(year, month, day, weekday, seconds) else {
        return Ok(None);
    };
    let out = row.copy()?;
    out.del_item(time_key)?;
    for cycle in cycles {
        let cycle = cycle.to_str()?;
        let i = match cycle {
            "day" => 0,
            "week" => 1,
            "year" => 2,
            _ => return Ok(None),
        };
        let (sin, cos) = features::cycle(phases[i]);
        for (part, value) in [("sin", sin), ("cos", cos)] {
            let key = format!("{prefix}_{cycle}_{part}");
            if out.contains(&key)? {
                return Ok(None);
            }
            out.set_item(key, value)?;
        }
    }
    Ok(Some(out))
}

#[pyfunction]
fn observed_values<'py>(
    x: &Bound<'py, PyAny>,
    names: &Bound<'py, PyTuple>,
    known: &Bound<'py, PyFrozenSet>,
) -> PyResult<Row<'py>> {
    let Ok(values) = x.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    for (name, _) in values {
        if !known.contains(&name)? {
            return Ok(None);
        }
    }
    let out = PyDict::new(x.py());
    for name in names {
        let Some(raw) = values.get_item(&name)? else {
            continue;
        };
        if raw.is_none() {
            continue;
        }
        if let Ok(py_float) = raw.cast_exact::<PyFloat>() {
            let number = py_float.value();
            if number.is_nan() {
                continue;
            }
            if !number.is_finite() {
                return Ok(None);
            }
            out.set_item(name, &raw)?;
        } else if raw.is_exact_instance_of::<PyInt>() {
            let number = raw.extract::<f64>()?;
            if !number.is_finite() {
                return Ok(None);
            }
            out.set_item(name, number)?;
        } else {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

#[pyfunction]
fn imputer_learn(
    observed: &Bound<'_, PyDict>,
    counts: &Bound<'_, PyDict>,
    means: &Bound<'_, PyDict>,
    last: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    let mut updates = Vec::with_capacity(observed.len());
    for (name, value) in observed {
        let count = if let Some(n) = counts.get_item(&name)? {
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
            .get_item(&name)?
            .map_or(Ok(0.), |v| v.extract::<f64>())?;
        let mean = features::imputed_mean(old, value.extract()?, count);
        updates.push((name, count, mean, value));
    }
    for (name, count, mean, value) in updates {
        counts.set_item(&name, count)?;
        means.set_item(&name, mean)?;
        last.set_item(name, value)?;
    }
    Ok(true)
}

#[pyfunction]
fn imputer_fill<'py>(
    names: &Bound<'py, PyTuple>,
    observed: &Bound<'py, PyDict>,
    replacements: Option<&Bound<'py, PyDict>>,
    default: f64,
    indicators: Option<&Bound<'py, PyTuple>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(names.py());
    for name in names {
        if let Some(v) = observed.get_item(&name)? {
            out.set_item(name, v)?;
        } else if let Some(v) = replacements
            .map(|d| d.get_item(&name))
            .transpose()?
            .flatten()
        {
            out.set_item(name, v)?;
        } else {
            out.set_item(name, default)?;
        }
    }
    if let Some(pairs) = indicators {
        for pair in pairs {
            let pair = pair.cast::<PyTuple>()?;
            let value = if observed.contains(pair.get_item(0)?)? {
                0.0
            } else {
                1.0
            };
            out.set_item(pair.get_item(1)?, value)?;
        }
    }
    Ok(out)
}

// None and NaN are missing. Err(()) asks Python to coerce nonstandard
// categories, including arbitrary precision integer-valued floats.
fn category<'py>(value: &Bound<'py, PyAny>) -> Result<Option<Bound<'py, PyString>>, ()> {
    if value.is_none() {
        return Ok(None);
    }
    if let Ok(text) = value.cast_exact::<PyString>() {
        return Ok(Some(text.clone()));
    }
    if value.is_exact_instance_of::<PyInt>() {
        return value.str().map(Some).map_err(|_| ());
    }
    if let Ok(number) = value.cast_exact::<PyFloat>() {
        let v = number.value();
        if v.is_nan() {
            return Ok(None);
        }
        if v.fract() == 0.0 && v.abs() <= 9_007_199_254_740_992.0 {
            return Ok(Some(PyString::new(value.py(), &(v as i64).to_string())));
        }
    }
    Err(())
}

#[pyfunction]
fn one_hot<'py>(
    x: &Bound<'py, PyAny>,
    maps: &Bound<'py, PyDict>,
    other: &Bound<'py, PyDict>,
    zeros: &Bound<'py, PyDict>,
    missing: &Bound<'py, PyDict>,
) -> PyResult<Row<'py>> {
    let Ok(data) = x.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    let mut size = 0;
    for (key, value) in data {
        if let Some(mapping) = maps.get_item(&key)? {
            let mapping = mapping.cast::<PyDict>()?;
            let Ok(label) = category(&value) else {
                return Ok(None);
            };
            let templates = if label.is_some() { zeros } else { missing };
            let Some(template) = templates.get_item(&key)? else {
                return Ok(None);
            };
            out.update(template.cast::<PyDict>()?.as_mapping())?;
            if let Some(text) = label {
                let column = if let Some(col) = mapping.get_item(text)? {
                    col
                } else {
                    let Some(col) = other.get_item(&key)? else {
                        return Ok(None);
                    };
                    col
                };
                out.set_item(column, 1.)?;
            }
            size += mapping.len() + 1;
        } else {
            out.set_item(key, value)?;
            size += 1;
        }
    }
    for (name, template) in missing {
        if !data.contains(name)? {
            let row = template.cast::<PyDict>()?;
            out.update(row.as_mapping())?;
            size += row.len();
        }
    }
    Ok((size == out.len()).then_some(out))
}

#[pyfunction]
fn observed_categories<'py>(
    x: &Bound<'py, PyAny>,
    names: &Bound<'py, PyDict>,
) -> PyResult<Row<'py>> {
    let Ok(data) = x.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    for (name, _) in names {
        if let Some(raw) = data.get_item(&name)? {
            let Ok(label) = category(&raw) else {
                return Ok(None);
            };
            if let Some(text) = label {
                out.set_item(name, text)?;
            }
        }
    }
    Ok(Some(out))
}

#[pyfunction]
fn frequencies<'py>(
    x: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyDict>,
    totals: &Bound<'py, PyDict>,
) -> PyResult<Row<'py>> {
    let Ok(data) = x.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    let out = PyDict::new(x.py());
    for (name, value) in data {
        if let Some(mapping) = counts.get_item(&name)? {
            let Ok(label) = category(&value) else {
                return Ok(None);
            };
            let Some(label) = label else {
                out.set_item(name, f64::NAN)?;
                continue;
            };
            let Some(total) = totals.get_item(&name)? else {
                return Ok(None);
            };
            let Ok(n) = total.extract::<u64>() else {
                return Ok(None);
            };
            if n > 1 << 53 {
                return Ok(None);
            }
            let count = mapping
                .cast::<PyDict>()?
                .get_item(label)?
                .map_or(Ok(0.), |v| v.extract::<f64>())?;
            out.set_item(name, if n == 0 { 0. } else { count / n as f64 })?;
        } else {
            out.set_item(name, value)?;
        }
    }
    for (name, _) in counts {
        if !data.contains(&name)? {
            out.set_item(name, f64::NAN)?;
        }
    }
    Ok(Some(out))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(copy_features, module)?)?;
    module.add_function(wrap_pyfunction!(select_features, module)?)?;
    module.add_function(wrap_pyfunction!(rename_features, module)?)?;
    module.add_function(wrap_pyfunction!(signed_features, module)?)?;
    module.add_function(wrap_pyfunction!(calendar_features, module)?)?;
    module.add_function(wrap_pyfunction!(observed_values, module)?)?;
    module.add_function(wrap_pyfunction!(imputer_learn, module)?)?;
    module.add_function(wrap_pyfunction!(imputer_fill, module)?)?;
    module.add_function(wrap_pyfunction!(one_hot, module)?)?;
    module.add_function(wrap_pyfunction!(observed_categories, module)?)?;
    module.add_function(wrap_pyfunction!(frequencies, module)?)?;
    Ok(())
}
