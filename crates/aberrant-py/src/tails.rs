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

const STACK_FLOATS: usize = 384;

fn with_scratch<R>(total: usize, f: impl FnOnce(&mut [f64]) -> PyResult<R>) -> PyResult<R> {
    if total <= STACK_FLOATS {
        let mut stack = [0.0; STACK_FLOATS];
        f(&mut stack[..total])
    } else {
        let mut heap = vec![0.0; total];
        f(&mut heap)
    }
}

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
    fn learn(
        &mut self,
        py: Python<'_>,
        values: PyBuffer<f64>,
        old: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let n = self.0.rows().len();
        check(values.shape() == [n] && old.as_ref().is_none_or(|leaving| leaving.shape() == [n]))?;
        let count = if old.is_some() { 2 } else { 1 };
        with_scratch(n * count, |scratch| {
            if let Some(leaving) = &old {
                let (vals, prev) = scratch.split_at_mut(n);
                values.copy_to_slice(py, vals)?;
                leaving.copy_to_slice(py, prev)?;
                self.0.learn(vals, Some(prev))
            } else {
                values.copy_to_slice(py, scratch)?;
                self.0.learn(scratch, None)
            }
            .map_err(PyValueError::new_err)
        })
    }
    fn masses(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        left_out: PyBuffer<f64>,
        right_out: PyBuffer<f64>,
    ) -> PyResult<()> {
        let n = self.0.rows().len();
        check(
            x.shape() == [n]
                && left_out.shape() == [n]
                && right_out.shape() == [n]
                && !left_out.readonly()
                && !right_out.readonly(),
        )?;
        with_scratch(n * 3, |scratch| {
            let (query, outputs) = scratch.split_at_mut(n);
            let (left, right) = outputs.split_at_mut(n);
            x.copy_to_slice(py, query)?;
            self.0
                .masses_into(query, left, right)
                .map_err(PyValueError::new_err)?;
            left_out.copy_from_slice(py, left)?;
            right_out.copy_from_slice(py, right)
        })
    }
    fn row(&self, feature: usize) -> PyResult<Vec<f64>> {
        self.0
            .rows()
            .get(feature)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("invalid feature index"))
    }
}

fn check_centroid_columns(columns: &[PyBuffer<f64>]) -> PyResult<usize> {
    check(columns.len() == 7)?;
    let len = columns[0].item_count();
    check(columns.iter().all(|c| c.shape() == [len]))?;
    Ok(len)
}

fn centroids(py: Python<'_>, columns: &[PyBuffer<f64>], len: usize) -> PyResult<Vec<Centroid>> {
    let arrays = columns
        .iter()
        .map(|column| column.to_vec(py))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((0..len)
        .map(|i| Centroid::from(std::array::from_fn::<_, 7, _>(|j| arrays[j][i])))
        .collect())
}

#[pyclass(frozen, module = "aberrant_rs")]
struct DigestIndex(tails::DigestIndex);

#[pymethods]
impl DigestIndex {
    #[new]
    fn new(py: Python<'_>, features: Vec<Vec<PyBuffer<f64>>>) -> PyResult<Self> {
        let data = features
            .iter()
            .map(|row| {
                let len = check_centroid_columns(row)?;
                centroids(py, row, len)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(tails::DigestIndex::new(data)))
    }
    fn masses(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        left_out: PyBuffer<f64>,
        right_out: PyBuffer<f64>,
        block: usize,
    ) -> PyResult<()> {
        let n = self.0.len();
        check(
            x.shape() == [n]
                && left_out.shape() == [n]
                && right_out.shape() == [n]
                && !left_out.readonly()
                && !right_out.readonly(),
        )?;
        with_scratch(n * 3, |scratch| {
            let (query, outputs) = scratch.split_at_mut(n);
            let (left, right) = outputs.split_at_mut(n);
            x.copy_to_slice(py, query)?;
            self.0
                .masses_into(query, left, right, block)
                .map_err(PyValueError::new_err)?;
            left_out.copy_from_slice(py, left)?;
            right_out.copy_from_slice(py, right)
        })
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
    let len = check_centroid_columns(&columns)?;
    check(output.shape() == [7, len] && !output.readonly())?;
    let mut points = centroids(py, &columns, len)?;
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
#[pyo3(signature = (weight, state, delta, cubes, preview, signs = None))]
fn tail_moments(
    py: Python<'_>,
    weight: f64,
    state: (PyBuffer<f64>, PyBuffer<f64>, PyBuffer<f64>),
    delta: PyBuffer<f64>,
    cubes: PyBuffer<f64>,
    preview: bool,
    signs: Option<PyBuffer<f64>>,
) -> PyResult<Option<Vec<f64>>> {
    let (means, second, third) = state;
    let n = means.item_count();
    check(
        [&means, &second, &third, &delta, &cubes]
            .iter()
            .all(|a| a.shape() == [n]),
    )?;
    if preview {
        if let Some(out) = &signs {
            check(out.shape() == [n] && !out.readonly())?;
        }
    } else {
        if signs.is_some() {
            return Err(PyValueError::new_err(
                "signs output is only valid when preview is true",
            ));
        }
        if means.readonly() || second.readonly() || third.readonly() {
            return Err(PyValueError::new_err("expected writable moments"));
        }
    }
    with_scratch(n * 5, |scratch| {
        let (mu, rest) = scratch.split_at_mut(n);
        let (m2, rest) = rest.split_at_mut(n);
        let (m3, rest) = rest.split_at_mut(n);
        let (diff, power) = rest.split_at_mut(n);
        means.copy_to_slice(py, mu)?;
        second.copy_to_slice(py, m2)?;
        third.copy_to_slice(py, m3)?;
        delta.copy_to_slice(py, diff)?;
        cubes.copy_to_slice(py, power)?;
        if preview {
            if let Some(out) = signs {
                for i in 0..n {
                    let updated = Moments {
                        mean: mu[i],
                        m2: m2[i],
                        m3: m3[i],
                    }
                    .augmented(weight, diff[i], power[i]);
                    mu[i] = updated.sign(weight + 1.0);
                }
                out.copy_from_slice(py, mu)?;
                return Ok(None);
            }
            let mut result = Vec::with_capacity(n);
            for i in 0..n {
                let updated = Moments {
                    mean: mu[i],
                    m2: m2[i],
                    m3: m3[i],
                }
                .augmented(weight, diff[i], power[i]);
                result.push(updated.sign(weight + 1.0));
            }
            return Ok(Some(result));
        }
        for i in 0..n {
            let updated = Moments {
                mean: mu[i],
                m2: m2[i],
                m3: m3[i],
            }
            .augmented(weight, diff[i], power[i]);
            mu[i] = updated.mean;
            m2[i] = updated.m2;
            m3[i] = updated.m3;
        }
        means.copy_from_slice(py, mu)?;
        second.copy_from_slice(py, m2)?;
        third.copy_from_slice(py, m3)?;
        Ok(None)
    })
}

#[pyfunction]
#[pyo3(signature = (left, right, signs, mode, block, terms = None))]
fn aggregate_tails(
    py: Python<'_>,
    left: PyBuffer<f64>,
    right: PyBuffer<f64>,
    signs: PyBuffer<f64>,
    mode: &str,
    block: usize,
    terms: Option<PyBuffer<f64>>,
) -> PyResult<f64> {
    let kind = match mode {
        "paper" => Aggregation::Paper,
        "ecod" => Aggregation::Ecod,
        "copod" => Aggregation::Copod,
        _ => return Err(PyValueError::new_err("unknown aggregation")),
    };
    let n = left.item_count();
    check(
        left.shape() == [n]
            && right.shape() == [n]
            && signs.shape() == [n]
            && terms
                .as_ref()
                .is_none_or(|out| out.shape() == [n] && !out.readonly()),
    )?;
    let count = if terms.is_some() { 4 } else { 3 };
    with_scratch(n * count, |scratch| {
        let (l, rest) = scratch.split_at_mut(n);
        let (r, rest) = rest.split_at_mut(n);
        let (s, out_buf) = rest.split_at_mut(n);
        left.copy_to_slice(py, l)?;
        right.copy_to_slice(py, r)?;
        signs.copy_to_slice(py, s)?;
        if let Some(out) = terms {
            let score = tails::aggregate_into(l, r, s, kind, block, Some(out_buf))
                .map_err(PyValueError::new_err)?;
            out.copy_from_slice(py, out_buf)?;
            return Ok(score);
        }
        tails::aggregate_into(l, r, s, kind, block, None).map_err(PyValueError::new_err)
    })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TailWindow>()?;
    module.add_class::<DigestIndex>()?;
    module.add_function(wrap_pyfunction!(compress_tail, module)?)?;
    module.add_function(wrap_pyfunction!(tail_moments, module)?)?;
    module.add_function(wrap_pyfunction!(aggregate_tails, module)?)?;
    Ok(())
}
