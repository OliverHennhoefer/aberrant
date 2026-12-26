//! Portable arrays on the Python side, row-wise arithmetic in Rust.

#![allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
use crate::buffers::check;
use aberrant_core::svm;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn svm_update(
    py: Python<'_>,
    x: PyBuffer<f64>,
    mean: PyBuffer<f64>,
    m2: PyBuffer<f64>,
    count: f64,
    std: PyBuffer<f64>,
) -> PyResult<()> {
    check(
        x.dimensions() == 1
            && x.shape() == mean.shape()
            && mean.shape() == m2.shape()
            && m2.shape() == std.shape()
            && !mean.readonly()
            && !m2.readonly()
            && !std.readonly(),
    )?;
    let mut centers = mean.to_vec(py)?;
    let mut sums = m2.to_vec(py)?;
    let scales = svm::update_moments(&x.to_vec(py)?, &mut centers, &mut sums, count)
        .map_err(PyValueError::new_err)?;
    mean.copy_from_slice(py, &centers)?;
    m2.copy_from_slice(py, &sums)?;
    std.copy_from_slice(py, &scales)
}

#[pyfunction]
fn svm_scales(py: Python<'_>, m2: PyBuffer<f64>, count: f64, std: PyBuffer<f64>) -> PyResult<()> {
    check(m2.dimensions() == 1 && m2.shape() == std.shape())?;
    std.copy_from_slice(py, &svm::scales(&m2.to_vec(py)?, count))
}

fn check_matrix(matrix: &PyBuffer<f64>, mean: &PyBuffer<f64>, std: &PyBuffer<f64>) -> PyResult<()> {
    check(
        matrix.dimensions() == 2
            && mean.shape() == [matrix.shape()[1]]
            && std.shape() == mean.shape(),
    )
}

#[pyfunction]
fn svm_support(
    py: Python<'_>,
    raw: PyBuffer<f64>,
    mean: PyBuffer<f64>,
    std: PyBuffer<f64>,
    standardized: PyBuffer<f64>,
    norms: PyBuffer<f64>,
    block: usize,
) -> PyResult<()> {
    check_matrix(&raw, &mean, &std)?;
    check(
        raw.shape() == standardized.shape()
            && norms.shape() == [raw.shape()[0]]
            && !norms.readonly()
            && !standardized.readonly(),
    )?;
    let mut data = raw.to_vec(py)?;
    let squares = svm::support_norms(&mut data, &mean.to_vec(py)?, &std.to_vec(py)?, block)
        .map_err(PyValueError::new_err)?;
    standardized.copy_from_slice(py, &data)?;
    norms.copy_from_slice(py, &squares)
}

#[pyfunction]
fn svm_exponents(
    py: Python<'_>,
    products: PyBuffer<f64>,
    norms: PyBuffer<f64>,
    gamma: f64,
) -> PyResult<()> {
    check(norms.dimensions() == 1 && products.shape() == [norms.shape()[0]; 2])?;
    let mut data = products.to_vec(py)?;
    svm::kernel_exponents(&mut data, &norms.to_vec(py)?, gamma).map_err(PyValueError::new_err)?;
    products.copy_from_slice(py, &data)
}

#[pyfunction]
fn svm_differences(
    py: Python<'_>,
    raw: PyBuffer<f64>,
    query: PyBuffer<f64>,
    mean: PyBuffer<f64>,
    std: PyBuffer<f64>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    check_matrix(&raw, &mean, &std)?;
    check(raw.shape() == out.shape() && query.shape() == mean.shape())?;
    let mut data = raw.to_vec(py)?;
    svm::differences(
        &mut data,
        query.to_vec(py)?,
        &mean.to_vec(py)?,
        &std.to_vec(py)?,
    )
    .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &data)
}

#[pyfunction]
fn svm_pairs(
    py: Python<'_>,
    raw: PyBuffer<f64>,
    mean: PyBuffer<f64>,
    std: PyBuffer<f64>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    check_matrix(&raw, &mean, &std)?;
    check(out.dimensions() == 2 && out.shape()[1] == raw.shape()[1])?;
    let pairs = svm::near_pairs(&mut raw.to_vec(py)?, &mean.to_vec(py)?, &std.to_vec(py)?)
        .map_err(PyValueError::new_err)?;
    out.copy_from_slice(py, &pairs)
}

#[pyfunction]
fn svm_rho(py: Python<'_>, values: PyBuffer<f64>) -> PyResult<f64> {
    check(values.dimensions() == 1)?;
    svm::rho(&mut values.to_vec(py)?).ok_or_else(|| PyValueError::new_err("empty decision values"))
}

#[pyfunction]
fn svm_eviction(alpha: Vec<f64>, ages: Vec<f64>) -> PyResult<usize> {
    svm::eviction(&alpha, &ages).map_err(PyValueError::new_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(svm_update, module)?)?;
    module.add_function(wrap_pyfunction!(svm_scales, module)?)?;
    module.add_function(wrap_pyfunction!(svm_support, module)?)?;
    module.add_function(wrap_pyfunction!(svm_exponents, module)?)?;
    module.add_function(wrap_pyfunction!(svm_differences, module)?)?;
    module.add_function(wrap_pyfunction!(svm_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(svm_rho, module)?)?;
    module.add_function(wrap_pyfunction!(svm_eviction, module)?)?;
    Ok(())
}
