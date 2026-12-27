//! Sequence transitions on application-owned Python tuples. Keep the usual
//! arrays in the Python layer, including the sorted companion for ranks.
//! Any undefined update returns to the reference for a feature-specific error.

use crate::buffers::check;
use aberrant_core::sequence;
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet, PyTuple};

enum Op {
    Seasonal,
    Smooth,
    Lags,
    Difference,
    Percent,
    Despike,
    Statistic(&'static str),
    Unknown,
}

impl Op {
    fn from_name(name: &str) -> Self {
        match name {
            "seasonal" => Self::Seasonal,
            "smooth" => Self::Smooth,
            "lags" => Self::Lags,
            "difference" => Self::Difference,
            "percent" => Self::Percent,
            "despike" => Self::Despike,
            "sum" => Self::Statistic("sum"),
            "mean" => Self::Statistic("mean"),
            "std" => Self::Statistic("std"),
            "min" => Self::Statistic("min"),
            "max" => Self::Statistic("max"),
            "range" => Self::Statistic("range"),
            "median" => Self::Statistic("median"),
            "quantile" => Self::Statistic("quantile"),
            "iqr" => Self::Statistic("iqr"),
            "mad" => Self::Statistic("mad"),
            "slope" => Self::Statistic("slope"),
            "zscore" => Self::Statistic("zscore"),
            "robust_zscore" => Self::Statistic("robust_zscore"),
            "rank" => Self::Statistic("rank"),
            "rms" => Self::Statistic("rms"),
            "skewness" => Self::Statistic("skewness"),
            "kurtosis" => Self::Statistic("kurtosis"),
            _ => Self::Unknown,
        }
    }
}

enum Output {
    Scalar(f64),
    Many(Vec<f64>),
}

type Transition<'py> = Option<(Bound<'py, PyTuple>, Output)>;
type Event<'py> = Option<(Bound<'py, PyDict>, Bound<'py, PyDict>)>;

#[pyclass(module = "aberrant_rs", frozen)]
struct SequenceKernel {
    op: Op,
    size: usize,
    parameter: f64,
    lags: Vec<usize>,
    memory: u128,
    array: Py<PyAny>,
}

// An empty array('d') can have an unaligned sentinel buffer on CPython.
fn history(values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if values.is_empty()? {
        return Ok(Vec::new());
    }
    values.extract::<PyBuffer<f64>>()?.to_vec(values.py())
}

// Every other phase is unchanged. Reuse its Python values in the new tuple.
fn replaced<'py>(
    phases: &Bound<'py, PyTuple>,
    index: usize,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        phases.py(),
        phases.iter().enumerate().map(
            |(i, previous)| {
                if i == index { value.clone() } else { previous }
            },
        ),
    )
}

impl SequenceKernel {
    fn doubles<'py>(&self, py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyAny>> {
        let bytes = PyBytes::new_with(py, std::mem::size_of_val(data), |block| {
            for (dst, src) in block.chunks_exact_mut(8).zip(data) {
                dst.copy_from_slice(&src.to_ne_bytes());
            }
            Ok(())
        })?;
        self.array.bind(py).call1((pyo3::intern!(py, "d"), bytes))
    }

    fn seasonal<'py>(&self, state: &Bound<'py, PyTuple>, value: f64) -> PyResult<Transition<'py>> {
        let py = state.py();
        let count = state.get_item(0)?.extract::<u128>()?;
        let i = (count % self.size as u128) as usize;
        let levels = state.get_item(1)?.cast_into::<PyTuple>()?;
        let spreads = state.get_item(2)?.cast_into::<PyTuple>()?;
        let counts = state.get_item(3)?.cast_into::<PyTuple>()?;
        check(
            levels.len() == self.size && spreads.len() == self.size && counts.len() == self.size,
        )?;
        let seen = counts.get_item(i)?.extract::<u128>()?;
        let (Some(next), Some(pos)) = (count.checked_add(1), seen.checked_add(1)) else {
            return Ok(None);
        };
        let (out, level, spread) = sequence::seasonal(
            value,
            levels.get_item(i)?.extract()?,
            spreads.get_item(i)?.extract()?,
            seen,
            self.memory,
        );
        if !out.is_finite() {
            return Ok(None);
        }
        let stored = (
            next,
            replaced(&levels, i, level.into_pyobject(py)?.as_any())?,
            replaced(&spreads, i, spread.into_pyobject(py)?.as_any())?,
            replaced(&counts, i, pos.into_pyobject(py)?.as_any())?,
        )
            .into_pyobject(py)?;
        Ok(Some((stored, Output::Scalar(out))))
    }

    fn advance<'py>(&self, state: &Bound<'py, PyTuple>, value: f64) -> PyResult<Transition<'py>> {
        let py = state.py();
        match self.op {
            Op::Seasonal => return self.seasonal(state, value),
            Op::Smooth => {
                let previous = if state.is_empty() {
                    None
                } else {
                    Some(state.get_item(0)?.extract()?)
                };
                let level = sequence::smooth(previous, value, self.parameter);
                return if level.is_finite() {
                    Ok(Some(((level,).into_pyobject(py)?, Output::Scalar(level))))
                } else {
                    Ok(None)
                };
            }
            Op::Unknown => return Ok(None),
            _ => {}
        }
        let mut window = history(&state.get_item(0)?)?;
        let mut sorted = if state.len() == 2 {
            Some(history(&state.get_item(1)?)?)
        } else {
            None
        };
        let pre = match self.op {
            Op::Lags => sequence::lagged(&window, &self.lags, value).map(Output::Many),
            Op::Difference => {
                sequence::difference(&window, value, self.size, false).map(Output::Scalar)
            }
            Op::Percent => {
                sequence::difference(&window, value, self.size, true).map(Output::Scalar)
            }
            _ => None,
        };
        if !sequence::push(&mut window, sorted.as_mut(), self.size, value) {
            return Ok(None);
        }
        let output = if let Some(v) = pre {
            v
        } else {
            match self.op {
                Op::Despike => {
                    let Some(row) = &sorted else {
                        return Ok(None);
                    };
                    Output::Scalar(sequence::despike(row, value, self.parameter))
                }
                Op::Statistic(name) => {
                    let Some(v) =
                        sequence::statistic(name, &window, sorted.as_deref(), self.parameter)
                    else {
                        return Ok(None);
                    };
                    Output::Scalar(v)
                }
                _ => return Ok(None),
            }
        };
        let all_finite = match &output {
            Output::Scalar(v) => v.is_finite(),
            Output::Many(vs) => vs.iter().all(|v| v.is_finite()),
        };
        if !all_finite {
            return Ok(None);
        }
        let history = self.doubles(py, &window)?;
        let next = if let Some(row) = sorted {
            (history, self.doubles(py, &row)?).into_pyobject(py)?
        } else {
            (history,).into_pyobject(py)?
        };
        Ok(Some((next, output)))
    }
}

#[pymethods]
impl SequenceKernel {
    #[new]
    fn new(
        py: Python<'_>,
        name: &str,
        size: usize,
        parameter: f64,
        lags: Vec<usize>,
        memory: u128,
    ) -> PyResult<Self> {
        let op = Op::from_name(name);
        check(
            size > 0
                && memory > 0
                && (!matches!(op, Op::Lags) || (!lags.is_empty() && !lags.contains(&0))),
        )?;
        let array = py.import("array")?.getattr("array")?.unbind();
        Ok(Self {
            op,
            size,
            parameter,
            lags,
            memory,
            array,
        })
    }

    fn step<'py>(
        &self,
        state: &Bound<'py, PyTuple>,
        value: f64,
    ) -> PyResult<Option<(Bound<'py, PyTuple>, Bound<'py, PyTuple>)>> {
        let Some((next, outputs)) = self.advance(state, value)? else {
            return Ok(None);
        };
        let out_tuple = match outputs {
            Output::Scalar(v) => (v,).into_pyobject(state.py())?,
            Output::Many(vs) => PyTuple::new(state.py(), vs)?,
        };
        Ok(Some((next, out_tuple)))
    }

    fn outputs<'py>(
        &self,
        values: &Bound<'py, PyDict>,
        previous: &Bound<'py, PyDict>,
        initial: &Bound<'py, PyTuple>,
        selected: Option<&Bound<'py, PyFrozenSet>>,
    ) -> PyResult<Event<'py>> {
        let py = values.py();
        let result = PyDict::new(py);
        let states = PyDict::new(py);
        let mut appended = Vec::new();
        for (key, value) in values {
            if let Some(keys) = selected {
                if !keys.contains(&key)? {
                    result.set_item(key, value)?;
                    continue;
                }
            }
            let state = previous.get_item(&key)?;
            let current = match &state {
                Some(s) => s.cast::<PyTuple>()?,
                None => initial,
            };
            let Some((following, outputs)) = self.advance(current, value.extract()?)? else {
                return Ok(None);
            };
            states.set_item(&key, following)?;
            match (&self.op, outputs) {
                (Op::Lags, Output::Many(vs)) => {
                    let Ok(name) = key.extract::<String>() else {
                        return Ok(None);
                    };
                    result.set_item(key, value)?;
                    for (lag, val) in self.lags.iter().zip(vs) {
                        appended.push((format!("{name}_lag{lag}"), val));
                    }
                }
                (_, Output::Scalar(v)) => {
                    result.set_item(key, v)?;
                }
                (_, Output::Many(vs)) => {
                    result.set_item(key, vs[0])?;
                }
            }
        }
        for (key, val) in appended {
            if result.contains(&key)? {
                return Ok(None);
            }
            result.set_item(key, val)?;
        }
        Ok(Some((result, states)))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SequenceKernel>()?;
    Ok(())
}
