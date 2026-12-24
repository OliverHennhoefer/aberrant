//! Python bindings of `aberrant-core`, imported as `aberrant_rs`.
//!
//! The bindings mirror the Python `aberrant._utils.rng.Rng` closely enough
//! that tests can run both side by side; they are not a public API yet.

use pyo3::pymodule;

/// Rust implementations of aberrant components, for testing and benchmarks.
#[pymodule]
mod aberrant_rs {
    use aberrant_core::forest::random_cut as rcf;
    use aberrant_core::rng as core;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyList, PyString};
    use std::borrow::Cow;

    const TWO_64: i128 = 1 << 64;

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        // `aberrant` uses this module only when the versions are equal.
        module.add("__version__", env!("CARGO_PKG_VERSION"))
    }

    fn value_error(error: core::RngError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// A seeded PCG64-DXSM stream, the Rust port of `aberrant`'s `Rng`.
    #[pyclass(module = "aberrant_rs", name = "Rng")]
    #[derive(Clone)]
    struct Rng {
        inner: core::Rng,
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
            let seed = match seed {
                Some(seed) => seed,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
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
        fn raw_many(&mut self, n: usize) -> Vec<u64> {
            (0..n).map(|_| self.inner.next_u64()).collect()
        }

        /// A double in `[0, 1)`.
        fn random(&mut self) -> f64 {
            self.inner.random()
        }

        /// `n` doubles in `[0, 1)`.
        fn random_many(&mut self, n: usize) -> Vec<f64> {
            (0..n).map(|_| self.inner.random()).collect()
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
            Ok(self.inner.sample(n, size))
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

    fn required<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        state
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("forest state lacks '{key}'")))
    }

    fn words(item: &Bound<'_, PyAny>) -> PyResult<Vec<[u8; 8]>> {
        let bytes: Cow<'_, [u8]> = item.extract()?;
        if bytes.len() % 8 != 0 {
            return Err(PyValueError::new_err(
                "forest state arrays must hold whole 8-byte values",
            ));
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|chunk| chunk.try_into().expect("chunks of 8"))
            .collect())
    }

    fn floats(item: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        Ok(words(item)?.into_iter().map(f64::from_le_bytes).collect())
    }

    fn ints(item: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        Ok(words(item)?.into_iter().map(i64::from_le_bytes).collect())
    }

    fn counts(item: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        ints(item)?
            .into_iter()
            .map(|value| {
                u64::try_from(value)
                    .map_err(|_| PyValueError::new_err("forest state counts must not be negative"))
            })
            .collect()
    }

    fn float_bytes(values: &[f64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn int_bytes(values: &[i64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn count_bytes(values: &[u64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| {
                i64::try_from(value)
                    .expect("counts fit in int64")
                    .to_le_bytes()
            })
            .collect()
    }

    fn forest_error(error: rcf::ForestError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// A finite float feature value, validated as the Python schema does.
    fn feature_value(value: &Bound<'_, PyAny>, key: &str) -> PyResult<f64> {
        let number: f64 = value
            .extract()
            .map_err(|_| PyValueError::new_err(format!("Feature '{key}' must be numeric")))?;
        if !number.is_finite() {
            return Err(PyValueError::new_err(format!(
                "Feature '{key}' must be finite"
            )));
        }
        Ok(number)
    }

    /// The Rust port of `aberrant`'s `RandomCutForest`.
    ///
    /// Takes the same dict events. Feature names are sorted and fixed by the
    /// first learned event, as the Python model's schema does.
    #[pyclass(module = "aberrant_rs", name = "RandomCutForest")]
    struct RandomCutForest {
        inner: rcf::RandomCutForest,
        seed: Option<u64>,
        names: Option<Vec<Py<PyString>>>,
        values: Vec<f64>,
    }

    impl RandomCutForest {
        /// Read `x` into `values` in feature order. Before the names are
        /// fixed, returns the sorted names of `x`.
        fn read(&mut self, x: &Bound<'_, PyDict>) -> PyResult<Option<Vec<Py<PyString>>>> {
            let py = x.py();
            self.values.clear();
            if x.is_empty() {
                return Err(PyValueError::new_err("Input dictionary cannot be empty"));
            }
            if let Some(names) = &self.names {
                let inconsistent = || {
                    let expected: Vec<String> = names.iter().map(ToString::to_string).collect();
                    PyValueError::new_err(format!(
                        "Inconsistent feature keys. Expected [{}].",
                        expected.join(", ")
                    ))
                };
                if x.len() != names.len() {
                    return Err(inconsistent());
                }
                for name in names {
                    let name = name.bind(py);
                    let value = x.get_item(name)?.ok_or_else(inconsistent)?;
                    self.values.push(feature_value(&value, name.to_str()?)?);
                }
                return Ok(None);
            }
            let mut items = Vec::with_capacity(x.len());
            for (key, value) in x.iter() {
                let key: String = key
                    .extract()
                    .map_err(|_| PyValueError::new_err("All feature keys must be strings"))?;
                let value = feature_value(&value, &key)?;
                items.push((key, value));
            }
            // Byte order of UTF-8 is code point order, as Python sorts str.
            items.sort_by(|a, b| a.0.cmp(&b.0));
            self.values.extend(items.iter().map(|item| item.1));
            Ok(Some(
                items
                    .iter()
                    .map(|item| PyString::new(py, &item.0).unbind())
                    .collect(),
            ))
        }
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl RandomCutForest {
        #[new]
        #[pyo3(signature = (*, n_trees = 40, sample_size = 256, shingle_size = 1, warm_up = None, seed = None))]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            sample_size: usize,
            shingle_size: usize,
            warm_up: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(seed) => seed,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner =
                rcf::RandomCutForest::new(n_trees, sample_size, shingle_size, warm_up, stream_seed)
                    .map_err(forest_error)?;
            Ok(Self {
                inner,
                seed,
                names: None,
                values: Vec::new(),
            })
        }

        /// Update the forest with one event.
        fn learn_one(&mut self, x: &Bound<'_, PyDict>) -> PyResult<()> {
            let names = self.read(x)?;
            self.inner.learn(&self.values).map_err(forest_error)?;
            if names.is_some() {
                self.names = names;
            }
            Ok(())
        }

        /// The anomaly score of one event, without changing the forest.
        fn score_one(&mut self, x: &Bound<'_, PyDict>) -> PyResult<f64> {
            self.read(x)?;
            self.inner.score(&self.values).map_err(forest_error)
        }

        /// Update the forest with one event's values in feature order.
        ///
        /// For callers that validate events themselves, as `aberrant` does.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(forest_error)
        }

        /// The anomaly score of one event's values in feature order.
        fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(forest_error)
        }

        /// The learned state in the portable layout that `aberrant`'s
        /// Python model reads and writes: plain ints, and arrays as
        /// little-endian `float64` or `int64` bytes.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let trees = PyList::empty(py);
            for tree in &state.trees {
                let item = PyDict::new(py);
                item.set_item("rng", tree.rng)?;
                item.set_item("cut_dim", PyBytes::new(py, &int_bytes(&tree.cut_dim)))?;
                item.set_item("cut", PyBytes::new(py, &float_bytes(&tree.cut)))?;
                item.set_item("size", PyBytes::new(py, &count_bytes(&tree.size)))?;
                item.set_item("low", PyBytes::new(py, &float_bytes(&tree.low)))?;
                item.set_item("high", PyBytes::new(py, &float_bytes(&tree.high)))?;
                item.set_item("leaves", PyBytes::new(py, &count_bytes(&tree.leaves)))?;
                trees.append(item)?;
            }
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("history", PyBytes::new(py, &float_bytes(&state.history)))?;
            out.set_item("inserted", state.inserted)?;
            out.set_item("window", state.window)?;
            out.set_item("trees", trees)?;
            Ok(out)
        }

        /// Replace the learned state with one from `export_state` or from
        /// the Python model; the forest continues exactly where that one
        /// stopped.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let trees = required(state, "trees")?
                .cast::<PyList>()
                .map_err(|_| PyValueError::new_err("forest state 'trees' must be a list"))?
                .iter()
                .map(|tree| {
                    let tree = tree
                        .cast::<PyDict>()
                        .map_err(|_| PyValueError::new_err("forest state trees must be dicts"))?;
                    Ok(rcf::TreeState {
                        rng: required(tree, "rng")?.extract()?,
                        cut_dim: ints(&required(tree, "cut_dim")?)?,
                        cut: floats(&required(tree, "cut")?)?,
                        size: counts(&required(tree, "size")?)?,
                        low: floats(&required(tree, "low")?)?,
                        high: floats(&required(tree, "high")?)?,
                        leaves: counts(&required(tree, "leaves")?)?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let state = rcf::ForestState {
                dim: required(state, "dim")?.extract()?,
                history: floats(&required(state, "history")?)?,
                inserted: required(state, "inserted")?.extract()?,
                window: required(state, "window")?.extract()?,
                trees,
            };
            self.inner.import(&state).map_err(forest_error)
        }

        /// Score and then learn each row of values in feature order; return
        /// the scores. Skips the dict handling, for benchmarks.
        fn score_learn_many(&mut self, rows: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
            let mut scores = Vec::with_capacity(rows.len());
            for row in &rows {
                scores.push(self.inner.score(row).map_err(forest_error)?);
                self.inner.learn(row).map_err(forest_error)?;
            }
            Ok(scores)
        }

        /// Whether `warm_up` shingles have been inserted.
        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        /// `(ready, observed, required)`, counted in events.
        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        /// The committed feature names, once an event was learned.
        #[getter]
        fn feature_names(&self, py: Python<'_>) -> Option<Vec<Py<PyString>>> {
            self.names
                .as_ref()
                .map(|names| names.iter().map(|name| name.clone_ref(py)).collect())
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "RandomCutForest(n_trees={}, sample_size={}, shingle_size={}, warm_up={}, seed={seed})",
                self.inner.n_trees(),
                self.inner.sample_size(),
                self.inner.shingle_size(),
                self.inner.warm_up(),
            )
        }
    }
}
