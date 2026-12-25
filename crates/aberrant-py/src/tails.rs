//! Empirical tail query, compression and moment kernels.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts owned buffers and sequences"
)]

use crate::buffers::check;
use aberrant_core::stats::tails::{self, Aggregation, Centroid, Moments};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

#[pyclass(module = "aberrant_rs")]
struct TailWindow(tails::WindowRanks);

#[pymethods]
impl TailWindow {
    #[new]
    fn new(rows: Vec<Vec<f64>>) -> PyResult<Self> {
        tails::WindowRanks::new(rows)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn learn(&mut self, values: Vec<f64>, old: Option<Vec<f64>>) -> PyResult<()> {
        self.0
            .learn(&values, old.as_deref())
            .map_err(PyValueError::new_err)
    }
    fn masses(&self, x: Vec<f64>) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.0.masses(&x).map_err(PyValueError::new_err)
    }
    fn row(&self, feature: usize) -> PyResult<Vec<f64>> {
        self.0
            .rows()
            .get(feature)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("invalid feature index"))
    }
}

fn centroids(py: Python<'_>, columns: &[PyBuffer<f64>]) -> PyResult<Vec<Centroid>> {
    check(columns.len() == 7)?;
    let len = columns[0].item_count();
    check(columns.iter().all(|c| c.shape() == [len]))?;
    let arrays = columns
        .iter()
        .map(|column| column.to_vec(py))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((0..len)
        .map(|i| Centroid::from(std::array::from_fn::<_, 7, _>(|j| arrays[j][i])))
        .collect())
}

#[pyclass(module = "aberrant_rs")]
struct DigestIndex(tails::DigestIndex);

#[pymethods]
impl DigestIndex {
    #[new]
    fn new(py: Python<'_>, features: Vec<Vec<PyBuffer<f64>>>) -> PyResult<Self> {
        let data = features
            .iter()
            .map(|row| centroids(py, row))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(tails::DigestIndex::new(data)))
    }
    fn masses(&self, x: Vec<f64>, block: usize) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.0.masses(&x, block).map_err(PyValueError::new_err)
    }
}

#[pyfunction]
fn compress_tail(
    py: Python<'_>,
    columns: Vec<PyBuffer<f64>>,
    total: f64,
    growth: f64,
    output: PyBuffer<f64>,
) -> PyResult<usize> {
    let mut points = centroids(py, &columns)?;
    check(output.shape() == [7, points.len()])?;
    tails::compress(&mut points, total, growth);
    let mut out = vec![0.0; output.item_count()];
    let stride = output.shape()[1];
    for (i, p) in points.iter().enumerate() {
        for (j, v) in p.columns().into_iter().enumerate() {
            out[j * stride + i] = v;
        }
    }
    output.copy_from_slice(py, &out)?;
    Ok(points.len())
}

#[pyfunction]
fn tail_moments(
    py: Python<'_>,
    weight: f64,
    state: (PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>),
    delta: PyBuffer<f64>,
    cubes: PyBuffer<f64>,
    preview: bool,
) -> PyResult<Option<Vec<f64>>> {
    let (means, second, third) = state;
    let n = means.item_count();
    check(
        [&means, &second, &third, &delta, &cubes]
            .iter()
            .all(|a| a.shape() == [n]),
    )?;
    let (mut mean, mut m2, mut m3) = (means.to_vec(py)?, second.to_vec(py)?, third.to_vec(py)?);
    let (diff, power) = (delta.to_vec(py)?, cubes.to_vec(py)?);
    let mut signs = preview.then(|| Vec::with_capacity(n));
    for i in 0..n {
        let updated = Moments {
            mean: mean[i],
            m2: m2[i],
            m3: m3[i],
        }
        .augmented(weight, diff[i], power[i]);
        if let Some(result) = &mut signs {
            result.push(updated.sign(weight + 1.0));
        } else {
            mean[i] = updated.mean;
            m2[i] = updated.m2;
            m3[i] = updated.m3;
        }
    }
    if !preview {
        if means.readonly() || second.readonly() || third.readonly() {
            return Err(PyValueError::new_err("expected writable moments"));
        }
        means.copy_from_slice(py, &mean)?;
        second.copy_from_slice(py, &m2)?;
        third.copy_from_slice(py, &m3)?;
    }
    Ok(signs)
}

#[pyfunction]
fn aggregate_tails(
    py: Python<'_>,
    left: PyBuffer<f64>,
    right: PyBuffer<f64>,
    signs: PyBuffer<f64>,
    mode: &str,
    block: usize,
) -> PyResult<(f64, Vec<f64>)> {
    let kind = match mode {
        "paper" => Aggregation::Paper,
        "ecod" => Aggregation::Ecod,
        "copod" => Aggregation::Copod,
        _ => return Err(PyValueError::new_err("unknown aggregation")),
    };
    tails::aggregate(
        left.to_vec(py)?,
        right.to_vec(py)?,
        &signs.to_vec(py)?,
        kind,
        block,
    )
    .map_err(PyValueError::new_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TailWindow>()?;
    module.add_class::<DigestIndex>()?;
    module.add_function(wrap_pyfunction!(compress_tail, module)?)?;
    module.add_function(wrap_pyfunction!(tail_moments, module)?)?;
    module.add_function(wrap_pyfunction!(aggregate_tails, module)?)?;
    Ok(())
}
