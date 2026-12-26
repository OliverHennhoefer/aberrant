//! Retain references to the original immutable forecast tuples. Stage
//! every due error before the user forecaster is allowed to learn.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 argument types")]
use crate::buffers::check;
use aberrant_core::evaluate::forecast::{self, Totals};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::collections::VecDeque;

type Forecast = (Py<PyTuple>, Py<PyTuple>, Option<Py<PyTuple>>);
type Snapshot = (u128, f64, f64, f64, u128, f64);

struct Row {
    forecast: Forecast,
    dense: bool,
}

impl Row {
    fn new(py: Python<'_>, forecast: Forecast) -> PyResult<Self> {
        let leads = forecast.0.bind(py);
        let len = leads.len();
        check(
            len > 0
                && forecast.1.bind(py).len() == len
                && forecast.2.as_ref().is_none_or(|s| s.bind(py).len() == len),
        )?;
        let dense = leads.get_item(0)?.eq(1)? && leads.get_item(len - 1)?.eq(len)?;
        Ok(Self { forecast, dense })
    }

    fn prediction(&self, py: Python<'_>, lead: usize) -> PyResult<forecast::Error> {
        let (leads, means, spreads) = &self.forecast;
        let leads = leads.bind(py);
        let index = if self.dense {
            if lead > leads.len() {
                return Ok(None);
            }
            lead - 1
        } else {
            // Compare Python integers directly. A legal sparse lead may be
            // larger than the platform word size.
            let (mut low, mut high) = (0, leads.len());
            while low < high {
                let middle = low + (high - low) / 2;
                if leads.get_item(middle)?.lt(lead)? {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            if low == leads.len() || !leads.get_item(low)?.eq(lead)? {
                return Ok(None);
            }
            low
        };
        let mean = means.bind(py).get_item(index)?.extract::<f64>()?;
        let spread = spreads
            .as_ref()
            .map(|s| s.bind(py).get_item(index)?.extract::<f64>())
            .transpose()?;
        Ok(Some((mean, spread)))
    }
}

struct Pending {
    current: Option<Row>,
    errors: Vec<forecast::Error>,
    trace: Py<PyTuple>,
    position: u128,
}

#[pyclass(module = "aberrant_rs", name = "_PendingForecast")]
struct Proposed(Option<Pending>);

#[pyclass(module = "aberrant_rs")]
struct ForecastLedger {
    pending: VecDeque<Option<Row>>,
    totals: Vec<Totals>,
    position: u128,
}

impl ForecastLedger {
    fn append(&mut self, row: Option<Row>) {
        if self.pending.len() == self.totals.len() {
            self.pending.pop_front();
        }
        self.pending.push_back(row);
    }
}

#[pymethods]
impl ForecastLedger {
    #[new]
    fn new(initial: Vec<(f64, f64, f64, f64)>) -> PyResult<Self> {
        if initial.is_empty() {
            return Err(PyValueError::new_err("empty forecast horizon"));
        }
        let totals = initial
            .into_iter()
            .map(|(absolute, squared, signed, spread)| Totals {
                absolute,
                squared,
                signed,
                spread,
                ..Totals::default()
            })
            .collect();
        Ok(Self {
            pending: VecDeque::new(),
            totals,
            position: 0,
        })
    }

    fn totals(&self) -> Vec<Snapshot> {
        self.totals
            .iter()
            .map(|t| {
                (
                    t.samples,
                    t.absolute,
                    t.squared,
                    t.signed,
                    t.with_spread,
                    t.spread,
                )
            })
            .collect()
    }

    #[pyo3(signature=(forecast))]
    fn restore(&mut self, py: Python<'_>, forecast: Option<Forecast>) -> PyResult<()> {
        self.append(forecast.map(|row| Row::new(py, row)).transpose()?);
        Ok(())
    }

    #[pyo3(signature=(value,forecast))]
    fn prepare(
        &self,
        py: Python<'_>,
        value: Option<f64>,
        forecast: Option<Forecast>,
    ) -> PyResult<Proposed> {
        let current = forecast.map(|row| Row::new(py, row)).transpose()?;
        let mut errors = vec![None; self.totals.len()];
        if value.is_some() {
            for (index, row) in std::iter::once(&current)
                .chain(self.pending.iter().rev())
                .take(errors.len())
                .enumerate()
            {
                if let Some(row) = row {
                    errors[index] = forecast::residual(value, row.prediction(py, index + 1)?);
                }
            }
        }
        let trace =
            PyTuple::new(py, errors.iter().map(|e| e.map(|(residual, _)| residual)))?.unbind();
        Ok(Proposed(Some(Pending {
            current,
            errors,
            trace,
            position: self.position,
        })))
    }
    fn publish(&mut self, step: &mut Proposed) -> PyResult<Py<PyTuple>> {
        let update = step
            .0
            .take()
            .ok_or_else(|| PyValueError::new_err("forecast already published"))?;
        if update.position != self.position || update.errors.len() != self.totals.len() {
            return Err(PyValueError::new_err("stale forecast or different horizon"));
        }
        self.append(update.current);
        for (sum, error) in self.totals.iter_mut().zip(update.errors) {
            sum.add(error);
        }
        self.position += 1;
        Ok(update.trace)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ForecastLedger>()?;
    Ok(())
}
