//! Bounded histories and the native steps on either side of the FFT.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::timeseries::{
    self, damp,
    profile::{self, Query, Screen},
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(module = "aberrant_rs")]
struct ProfileRows(profile::Rows);

#[pymethods]
impl ProfileRows {
    #[new]
    fn new(width: usize, capacity: usize) -> PyResult<Self> {
        profile::Rows::new(width, capacity)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn __len__(&self) -> usize {
        self.0.count()
    }
    fn append(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.0.append(&values).map_err(PyValueError::new_err)
    }
    fn read(&self, py: Python<'_>, start: usize, out: PyBuffer<f64>) -> PyResult<()> {
        check(out.dimensions() >= 1)?;
        let rows = self
            .0
            .rows(start, out.shape()[0])
            .map_err(PyValueError::new_err)?;
        out.copy_from_slice(py, &rows)
    }
}

#[pyfunction]
fn profile_center(
    py: Python<'_>,
    values: PyBuffer<f64>,
    out: PyBuffer<f64>,
    block: usize,
) -> PyResult<(i32, f64)> {
    check(values.dimensions() == 1 && values.shape() == out.shape())?;
    let mut row = values.to_vec(py)?;
    let result = timeseries::center(&mut row, block).map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &row)?;
    Ok(result)
}

type Pair = (PyBuffer<f64>, PyBuffer<f64>);
type Triple = (PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>);

#[pyfunction]
fn profile_transform(
    py: Python<'_>,
    series: PyBuffer<f64>,
    query: PyBuffer<f64>,
    stats: (i32, f64, f64),
    normalize: bool,
    out: Pair,
) -> PyResult<(i32, usize, f64, f64)> {
    check(
        series.dimensions() == 1
            && query.dimensions() == 1
            && series.shape() == out.0.shape()
            && query.shape() == out.1.shape()
            && !out.0.readonly()
            && !out.1.readonly(),
    )?;
    let (mut data, mut target) = (series.to_vec(py)?, query.to_vec(py)?);
    let params = profile::transform(&mut data, &mut target, stats, normalize)
        .map_err(PyValueError::new_err)?;
    out.0.copy_from_slice(py, &data)?;
    out.1.copy_from_slice(py, &target)?;
    Ok((
        params.exponent,
        params.length,
        params.rounding,
        params.product_error,
    ))
}

#[pyfunction]
fn profile_bounds(
    py: Python<'_>,
    inputs: Triple,
    params: (i32, usize, f64, f64),
    reduction: f64,
    normalize: bool,
    joint: bool,
    out: Pair,
) -> PyResult<()> {
    let (centered, stats, products) = inputs;
    check(
        centered.dimensions() == 1
            && products.dimensions() == 1
            && stats.shape() == [products.item_count(), 3]
            && products.shape() == out.0.shape()
            && products.shape() == out.1.shape()
            && !out.0.readonly()
            && !out.1.readonly(),
    )?;
    let (exponent, length, rounding, product_error) = params;
    let screen = Screen {
        exponent,
        length,
        rounding,
        product_error,
    };
    let scalar = if normalize {
        Query::Normalized(reduction)
    } else {
        Query::Raw(reduction)
    };
    let (lo, hi) = screen
        .bounds(
            &centered.to_vec(py)?,
            &stats.to_vec(py)?,
            &products.to_vec(py)?,
            scalar,
            joint,
        )
        .map_err(PyValueError::new_err)?;
    out.0.copy_from_slice(py, &lo)?;
    out.1.copy_from_slice(py, &hi)
}

#[pyfunction]
fn mass_prepare(
    py: Python<'_>,
    series: PyBuffer<f64>,
    query: PyBuffer<f64>,
    eps: f64,
    block: usize,
    out: Triple,
) -> PyResult<Option<f64>> {
    let (centered, padded, std) = out;
    check(
        series.dimensions() == 1
            && query.dimensions() == 1
            && query.item_count() >= 2
            && series.item_count() >= query.item_count()
            && series.shape() == centered.shape()
            && series.shape() == padded.shape()
            && std.shape() == [series.item_count() - query.item_count() + 1]
            && !centered.readonly()
            && !padded.readonly()
            && !std.readonly(),
    )?;
    let Some(mass) = damp::prepare(series.to_vec(py)?, query.to_vec(py)?, eps, block)
        .map_err(PyValueError::new_err)?
    else {
        return Ok(None);
    };
    centered.copy_from_slice(py, &mass.series)?;
    padded.copy_from_slice(py, &mass.query)?;
    std.copy_from_slice(py, &mass.deviations)?;
    Ok(Some(mass.query_std))
}

#[pyfunction]
fn mass_minimum(
    py: Python<'_>,
    products: PyBuffer<f64>,
    std: PyBuffer<f64>,
    query_std: f64,
    length: usize,
) -> PyResult<Option<f64>> {
    check(products.dimensions() == 1 && std.shape() == products.shape())?;
    damp::minimum(&products.to_vec(py)?, &std.to_vec(py)?, query_std, length)
        .map_err(PyValueError::new_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ProfileRows>()?;
    module.add_function(wrap_pyfunction!(profile_center, module)?)?;
    module.add_function(wrap_pyfunction!(profile_transform, module)?)?;
    module.add_function(wrap_pyfunction!(profile_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(mass_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(mass_minimum, module)?)?;
    Ok(())
}
