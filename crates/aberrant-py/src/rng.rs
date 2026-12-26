//! Bindings for the reproducible random stream and its array fills.

use aberrant_core::rng as core;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyBufferError, PyMemoryError, PyValueError};
use pyo3::prelude::*;

const TWO_64: i128 = 1 << 64;

fn value_error(error: core::RngError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

// Resolve any caller-specific override before asking Python for entropy.
pub(super) fn resolve_seed(py: Python<'_>, seed: Option<u64>) -> PyResult<u64> {
    match seed {
        Some(seed) => Ok(seed),
        None => py
            .import("secrets")?
            .call_method1("randbits", (64,))?
            .extract(),
    }
}

/// A seeded PCG64-DXSM stream, the Rust port of `aberrant`'s `Rng`.
#[pyclass(module = "aberrant_rs", name = "Rng")]
#[derive(Clone)]
pub(super) struct Rng {
    inner: core::Rng,
}

fn output_too_large() -> PyErr {
    PyMemoryError::new_err("RNG output is too large")
}

impl Rng {
    fn many<T>(&mut self, n: usize, draw: impl Fn(&mut core::Rng) -> T) -> PyResult<Vec<T>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(n)
            .map_err(|_| output_too_large())?;
        values.extend((0..n).map(|_| draw(&mut self.inner)));
        Ok(values)
    }

    fn fill<T: Element>(
        &mut self,
        py: Python<'_>,
        output: &PyBuffer<T>,
        draw: impl Fn(&mut core::Rng) -> T,
    ) -> PyResult<()> {
        if output.readonly() {
            return Err(PyBufferError::new_err("cannot write to read-only buffer"));
        }
        let (state, increment) = self.inner.state();
        let values = self.many(output.item_count(), draw)?;
        output.copy_from_slice(py, &values).inspect_err(|_| {
            self.inner.set_state(state, increment);
        })
    }
}

#[pymethods]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 converts Python sequences into owned vectors"
)]
impl Rng {
    #[new]
    #[pyo3(signature = (seed = None, *, path = Vec::new()))]
    fn new(py: Python<'_>, seed: Option<u64>, path: Vec<u64>) -> PyResult<Self> {
        let seed = resolve_seed(py, seed)?;
        Ok(Self {
            inner: core::Rng::with_path(seed, &path),
        })
    }

    /// The independent stream whose key extends this one's.
    #[pyo3(signature = (*path))]
    fn child(&self, path: Vec<u64>) -> Self {
        Self {
            inner: self.inner.child(&path),
        }
    }

    /// The key that named this stream.
    #[getter]
    fn key(&self) -> Vec<u64> {
        self.inner.key().to_vec()
    }

    /// The 128-bit generator state and increment.
    #[getter]
    fn get_state(&self) -> (u128, u128) {
        self.inner.state()
    }

    #[setter]
    fn set_state(&mut self, value: (u128, u128)) {
        self.inner.set_state(value.0, value.1);
    }

    /// Move the stream as if `delta` outputs were drawn; negative rewinds.
    fn advance(&mut self, delta: i128) {
        self.inner.advance(delta);
    }

    /// One generator output.
    fn raw(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// `n` generator outputs.
    fn raw_many(&mut self, n: usize) -> PyResult<Vec<u64>> {
        self.many(n, core::Rng::next_u64)
    }

    fn fill_raw(&mut self, py: Python<'_>, output: PyBuffer<u64>) -> PyResult<()> {
        self.fill(py, &output, core::Rng::next_u64)
    }

    fn fill_bounded(&mut self, py: Python<'_>, output: PyBuffer<u64>, span: u128) -> PyResult<()> {
        if span == TWO_64 as u128 {
            return self.fill_raw(py, output);
        }
        if span == 0 || span > u128::from(u64::MAX) {
            return Err(PyValueError::new_err("span must be in [1, 2**64]"));
        }
        self.fill(py, &output, |rng| rng.below(span as u64))
    }

    /// A double in `[0, 1)`.
    fn random(&mut self) -> f64 {
        self.inner.random()
    }

    /// `n` doubles in `[0, 1)`.
    fn random_many(&mut self, n: usize) -> PyResult<Vec<f64>> {
        self.many(n, core::Rng::random)
    }

    fn fill_random(&mut self, py: Python<'_>, output: PyBuffer<f64>) -> PyResult<()> {
        self.fill(py, &output, core::Rng::random)
    }

    /// `low + (high - low) * random()`.
    #[pyo3(signature = (low = 0.0, high = 1.0))]
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        self.inner.uniform(low, high)
    }

    /// An integer in `[low, high)`, or `[0, low)` without `high`.
    #[pyo3(signature = (low, high = None))]
    fn integers(&mut self, low: i128, high: Option<i128>) -> PyResult<i128> {
        let (low, high) = match high {
            Some(high) => (low, high),
            None => (0, low),
        };
        let span = high.checked_sub(low).unwrap_or(0);
        if !(0 < span && span <= TWO_64) {
            return Err(PyValueError::new_err(
                "integers needs low < high and high - low <= 2**64",
            ));
        }
        let offset = if span == TWO_64 {
            self.inner.next_u64()
        } else {
            self.inner.below(span as u64)
        };
        Ok(low + offset as i128)
    }

    /// `size` distinct integers from `range(n)`, as
    /// `choice(n, size, replace=False)`.
    fn sample(&mut self, n: u64, size: usize) -> PyResult<Vec<u64>> {
        if n == 0 {
            return Err(PyValueError::new_err("choice needs a non-empty population"));
        }
        if size as u128 > n as u128 {
            return Err(PyValueError::new_err(
                "cannot take more samples than entries without replacement",
            ));
        }
        self.inner.try_sample(n, size).ok_or_else(output_too_large)
    }

    /// An index drawn with weights `p`, as `choice(len(p), p=p)`.
    fn weighted(&mut self, p: Vec<f64>) -> PyResult<usize> {
        let weights = core::WeightedIndex::new(&p).map_err(value_error)?;
        Ok(weights.sample(&mut self.inner))
    }

    /// A Box-Muller normal from two uniforms.
    fn standard_normal(&mut self) -> f64 {
        self.inner.standard_normal()
    }

    /// `loc + scale * standard_normal()`.
    #[pyo3(signature = (loc = 0.0, scale = 1.0))]
    fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        self.inner.normal(loc, scale)
    }

    /// `-log(1 - random())`.
    fn standard_exponential(&mut self) -> f64 {
        self.inner.standard_exponential()
    }

    /// A Poisson count by table inversion.
    fn poisson(&mut self, lam: f64) -> PyResult<u64> {
        self.inner.poisson(lam).map_err(value_error)
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    fn __repr__(&self) -> String {
        let words: Vec<String> = self.inner.key().iter().map(u64::to_string).collect();
        if words.len() == 1 {
            format!("Rng(key=({},))", words[0])
        } else {
            format!("Rng(key=({}))", words.join(", "))
        }
    }
}
