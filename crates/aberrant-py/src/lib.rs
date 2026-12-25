//! Python bindings of `aberrant-core`, imported as `aberrant_rs`.
//!
//! The bindings mirror the Python `aberrant._utils.rng.Rng` closely enough
//! that tests can run both side by side; they are not a public API yet.

mod buffers;
mod covariance;
mod deep;
mod detectors;
mod forecast;
mod graph;
mod stats;
mod svm;
mod tails;
mod timeseries;

use pyo3::pymodule;

/// Rust implementations of aberrant components, for testing and benchmarks.
#[pymodule]
mod aberrant_rs {
    use aberrant_core::distance::lof;
    use aberrant_core::distance::nets;
    use aberrant_core::distance::sdostream;
    use aberrant_core::forest::asd;
    use aberrant_core::forest::halfspace;
    use aberrant_core::forest::mondrian;
    use aberrant_core::forest::online;
    use aberrant_core::forest::rand_hist;
    use aberrant_core::forest::random_cut as rcf;
    use aberrant_core::forest::xstream;
    use aberrant_core::rng as core;
    use aberrant_core::sketch::loda;
    use aberrant_core::sketch::mstream;
    use aberrant_core::sketch::rshash;
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::{PyOverflowError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyList, PyString};
    use std::borrow::Cow;

    const TWO_64: i128 = 1 << 64;

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        // `aberrant` uses this module only when the versions are equal.
        module.add("__version__", env!("CARGO_PKG_VERSION"))?;
        crate::detectors::register(module)?;
        crate::stats::register(module)?;
        crate::covariance::register(module)?;
        crate::tails::register(module)?;
        crate::svm::register(module)?;
        crate::timeseries::register(module)?;
        crate::deep::register(module)?;
        crate::forecast::register(module)?;
        crate::graph::register(module)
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

        fn fill_raw(&mut self, py: Python<'_>, output: PyBuffer<u64>) -> PyResult<()> {
            let state = self.inner.state();
            let values = self.raw_many(output.item_count());
            output.copy_from_slice(py, &values).inspect_err(|_| {
                self.inner.set_state(state.0, state.1);
            })
        }

        fn fill_bounded(
            &mut self,
            py: Python<'_>,
            output: PyBuffer<u64>,
            span: u128,
        ) -> PyResult<()> {
            if span == TWO_64 as u128 {
                return self.fill_raw(py, output);
            }
            if span == 0 || span > u128::from(u64::MAX) {
                return Err(PyValueError::new_err("span must be in [1, 2**64]"));
            }
            let state = self.inner.state();
            let values: Vec<_> = (0..output.item_count())
                .map(|_| self.inner.below(span as u64))
                .collect();
            output.copy_from_slice(py, &values).inspect_err(|_| {
                self.inner.set_state(state.0, state.1);
            })
        }

        /// A double in `[0, 1)`.
        fn random(&mut self) -> f64 {
            self.inner.random()
        }

        /// `n` doubles in `[0, 1)`.
        fn random_many(&mut self, n: usize) -> Vec<f64> {
            (0..n).map(|_| self.inner.random()).collect()
        }

        fn fill_random(&mut self, py: Python<'_>, output: PyBuffer<f64>) -> PyResult<()> {
            let state = self.inner.state();
            let values = self.random_many(output.item_count());
            output.copy_from_slice(py, &values).inspect_err(|_| {
                self.inner.set_state(state.0, state.1);
            })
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

    pub(super) fn required<'py>(
        state: &Bound<'py, PyDict>,
        key: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        state
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("model state lacks '{key}'")))
    }

    fn words(item: &Bound<'_, PyAny>) -> PyResult<Vec<[u8; 8]>> {
        let bytes: Cow<'_, [u8]> = item.extract()?;
        if bytes.len() % 8 != 0 {
            return Err(PyValueError::new_err(
                "model state arrays must hold whole 8-byte values",
            ));
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|chunk| chunk.try_into().expect("chunks of 8"))
            .collect())
    }

    pub(super) fn floats(item: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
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

    pub(super) fn float_bytes(values: &[f64]) -> Vec<u8> {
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

    fn indices(item: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        ints(item)?
            .into_iter()
            .map(|value| {
                usize::try_from(value)
                    .map_err(|_| PyValueError::new_err("forest state indices must not be negative"))
            })
            .collect()
    }

    fn index_bytes(values: &[usize]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| {
                i64::try_from(value)
                    .expect("indices fit in int64")
                    .to_le_bytes()
            })
            .collect()
    }

    fn mondrian_error(error: mondrian::MondrianError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// The Rust port of `aberrant`'s `MondrianIsolationForest`.
    #[pyclass(module = "aberrant_rs", name = "MondrianIsolationForest")]
    struct MondrianIsolationForest {
        inner: mondrian::MondrianIsolationForest,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl MondrianIsolationForest {
        #[new]
        #[pyo3(signature = (*, n_trees = 100, subspace_size = 256, lifetime = 1.0, seed = None, window_size = None))]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            subspace_size: usize,
            lifetime: f64,
            seed: Option<u64>,
            window_size: Option<usize>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(seed) => seed,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = mondrian::MondrianIsolationForest::new(
                n_trees,
                subspace_size,
                lifetime,
                stream_seed,
                window_size,
            )
            .map_err(mondrian_error)?;
            Ok(Self { inner, seed })
        }

        /// Update all trees with one event's values in feature order.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(mondrian_error)
        }

        /// Compute anomaly score for one event's values in feature order.
        fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(mondrian_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let trees = PyList::empty(py);
            for tree in &state.trees {
                let item = PyDict::new(py);
                item.set_item("rng", tree.rng)?;
                item.set_item(
                    "selected_indices",
                    PyBytes::new(py, &index_bytes(&tree.selected_indices)),
                )?;
                item.set_item("n_samples", tree.n_samples)?;
                item.set_item(
                    "split_feature",
                    PyBytes::new(py, &int_bytes(&tree.split_feature)),
                )?;
                item.set_item(
                    "split_threshold",
                    PyBytes::new(py, &float_bytes(&tree.split_threshold)),
                )?;
                item.set_item(
                    "split_time",
                    PyBytes::new(py, &float_bytes(&tree.split_time)),
                )?;
                item.set_item("count", PyBytes::new(py, &count_bytes(&tree.count)))?;
                item.set_item("min", PyBytes::new(py, &float_bytes(&tree.min)))?;
                item.set_item("max", PyBytes::new(py, &float_bytes(&tree.max)))?;
                trees.append(item)?;
            }
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("n_samples", state.n_samples)?;
            out.set_item("window", PyBytes::new(py, &float_bytes(&state.window)))?;
            out.set_item("trees", trees)?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let trees = required(state, "trees")?
                .cast::<PyList>()
                .map_err(|_| PyValueError::new_err("forest state 'trees' must be a list"))?
                .iter()
                .map(|tree| {
                    let tree = tree
                        .cast::<PyDict>()
                        .map_err(|_| PyValueError::new_err("forest state trees must be dicts"))?;
                    Ok(mondrian::TreeState {
                        rng: required(tree, "rng")?.extract()?,
                        selected_indices: indices(&required(tree, "selected_indices")?)?,
                        n_samples: required(tree, "n_samples")?.extract()?,
                        split_feature: ints(&required(tree, "split_feature")?)?,
                        split_threshold: floats(&required(tree, "split_threshold")?)?,
                        split_time: floats(&required(tree, "split_time")?)?,
                        count: counts(&required(tree, "count")?)?,
                        min: floats(&required(tree, "min")?)?,
                        max: floats(&required(tree, "max")?)?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let state = mondrian::ForestState {
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                n_samples: required(state, "n_samples")?.extract()?,
                window: floats(&required(state, "window")?)?,
                trees,
            };
            self.inner.import(&state).map_err(mondrian_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, u64, u64) {
            self.inner.readiness()
        }

        #[getter]
        fn n_samples(&self) -> u64 {
            self.inner.n_samples()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            let window = self
                .inner
                .window_size()
                .map_or_else(|| "None".to_owned(), |w| w.to_string());
            format!(
                "MondrianIsolationForest(n_trees={}, subspace_size={}, lifetime={}, seed={seed}, window_size={window})",
                self.inner.n_trees(),
                self.inner.subspace_size(),
                self.inner.lifetime(),
            )
        }
    }

    fn raw_bytes(item: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let bytes: Cow<'_, [u8]> = item.extract()?;
        Ok(bytes.into_owned())
    }

    fn online_error(error: online::OnlineError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// The Rust port of `aberrant`'s `OnlineIsolationForest`.
    #[pyclass(module = "aberrant_rs", name = "OnlineIsolationForest")]
    struct OnlineIsolationForest {
        inner: online::OnlineIsolationForest,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl OnlineIsolationForest {
        #[new]
        #[pyo3(signature = (*, n_trees = 100, max_leaf_samples = 32, tree_type = "adaptive", subsample = 1.0, window_size = 2048, branching_factor = 2, seed = None))]
        #[allow(
            clippy::too_many_arguments,
            reason = "matches Python OnlineIsolationForest constructor"
        )]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            max_leaf_samples: usize,
            tree_type: &str,
            subsample: f64,
            window_size: usize,
            branching_factor: usize,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let parsed_type = match tree_type {
                "fixed" => online::TreeType::Fixed,
                "adaptive" => online::TreeType::Adaptive,
                _ => {
                    return Err(PyValueError::new_err(
                        "tree_type must be 'fixed' or 'adaptive'",
                    ));
                }
            };
            let stream_seed = match seed {
                Some(seed) => seed,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = online::OnlineIsolationForest::new(
                n_trees,
                max_leaf_samples,
                parsed_type,
                subsample,
                window_size,
                branching_factor,
                stream_seed,
            )
            .map_err(online_error)?;
            Ok(Self { inner, seed })
        }

        /// Learn one event's values in feature order.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(online_error)
        }

        /// Score one event's values in feature order.
        fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(online_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let trees = PyList::empty(py);
            for tree in &state.trees {
                let item = PyDict::new(py);
                item.set_item("rng", tree.rng)?;
                item.set_item("data_size", tree.data_size)?;
                item.set_item("depth_limit_population", tree.depth_limit_population)?;
                item.set_item("next_node_index", tree.next_node_index)?;
                item.set_item(
                    "sample_membership",
                    PyBytes::new(py, &tree.sample_membership),
                )?;
                item.set_item("kind", PyBytes::new(py, &tree.kind))?;
                item.set_item("node_size", PyBytes::new(py, &index_bytes(&tree.node_size)))?;
                item.set_item("depth", PyBytes::new(py, &index_bytes(&tree.depth)))?;
                item.set_item(
                    "node_index",
                    PyBytes::new(py, &index_bytes(&tree.node_index)),
                )?;
                item.set_item("feature", PyBytes::new(py, &int_bytes(&tree.feature)))?;
                item.set_item(
                    "split_values",
                    PyBytes::new(py, &float_bytes(&tree.split_values)),
                )?;
                item.set_item("has_bounds", PyBytes::new(py, &tree.has_bounds))?;
                item.set_item(
                    "bounds_min",
                    PyBytes::new(py, &float_bytes(&tree.bounds_min)),
                )?;
                item.set_item(
                    "bounds_max",
                    PyBytes::new(py, &float_bytes(&tree.bounds_max)),
                )?;
                trees.append(item)?;
            }
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("data_size", state.data_size)?;
            out.set_item("normalization_factor", state.normalization_factor)?;
            out.set_item("window", PyBytes::new(py, &float_bytes(&state.window)))?;
            out.set_item("trees", trees)?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let trees = required(state, "trees")?
                .cast::<PyList>()
                .map_err(|_| PyValueError::new_err("forest state 'trees' must be a list"))?
                .iter()
                .map(|tree| {
                    let tree = tree
                        .cast::<PyDict>()
                        .map_err(|_| PyValueError::new_err("forest state trees must be dicts"))?;
                    Ok(online::TreeState {
                        rng: required(tree, "rng")?.extract()?,
                        data_size: required(tree, "data_size")?.extract()?,
                        depth_limit_population: required(tree, "depth_limit_population")?
                            .extract()?,
                        next_node_index: required(tree, "next_node_index")?.extract()?,
                        sample_membership: raw_bytes(&required(tree, "sample_membership")?)?,
                        kind: raw_bytes(&required(tree, "kind")?)?,
                        node_size: indices(&required(tree, "node_size")?)?,
                        depth: indices(&required(tree, "depth")?)?,
                        node_index: indices(&required(tree, "node_index")?)?,
                        feature: ints(&required(tree, "feature")?)?,
                        split_values: floats(&required(tree, "split_values")?)?,
                        has_bounds: raw_bytes(&required(tree, "has_bounds")?)?,
                        bounds_min: floats(&required(tree, "bounds_min")?)?,
                        bounds_max: floats(&required(tree, "bounds_max")?)?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let state = online::ForestState {
                dim: required(state, "dim")?.extract()?,
                data_size: required(state, "data_size")?.extract()?,
                normalization_factor: required(state, "normalization_factor")?.extract()?,
                window: floats(&required(state, "window")?)?,
                trees,
            };
            self.inner.import(&state).map_err(online_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        #[getter]
        fn data_size(&self) -> usize {
            self.inner.data_size()
        }

        #[getter]
        fn normalization_factor(&self) -> f64 {
            self.inner.normalization_factor()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            let tree_type = match self.inner.tree_type() {
                online::TreeType::Fixed => "'fixed'",
                online::TreeType::Adaptive => "'adaptive'",
            };
            format!(
                "OnlineIsolationForest(n_trees={}, max_leaf_samples={}, tree_type={tree_type}, subsample={}, window_size={}, branching_factor={}, seed={seed})",
                self.inner.n_trees(),
                self.inner.max_leaf_samples(),
                self.inner.subsample(),
                self.inner.window_size(),
                self.inner.branching_factor(),
            )
        }
    }

    fn xstream_error(error: xstream::XStreamError) -> PyErr {
        match error {
            xstream::XStreamError::Overflow => PyOverflowError::new_err(error.to_string()),
            _ => PyValueError::new_err(error.to_string()),
        }
    }

    fn optional_floats(state: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<f64>>> {
        let item = required(state, key)?;
        if item.is_none() {
            Ok(None)
        } else {
            Ok(Some(floats(&item)?))
        }
    }

    fn optional_ints(state: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<i64>>> {
        let item = required(state, key)?;
        if item.is_none() {
            Ok(None)
        } else {
            Ok(Some(ints(&item)?))
        }
    }

    /// The Rust port of `aberrant`'s `XStream`.
    #[pyclass(module = "aberrant_rs", name = "XStream")]
    struct XStream {
        inner: xstream::XStream,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl XStream {
        #[new]
        #[pyo3(signature = (*, k = 100, n_chains = 100, depth = 15, sketch_width = 1024, n_hashes = 4, window_size = 256, warm_up = 256, density = 1.0 / 3.0, max_feature_cache_size = Some(10_000), seed = None, rng_seed = None))]
        #[allow(
            clippy::too_many_arguments,
            reason = "matches Python XStream constructor"
        )]
        fn new(
            py: Python<'_>,
            k: usize,
            n_chains: usize,
            depth: usize,
            sketch_width: usize,
            n_hashes: usize,
            window_size: usize,
            warm_up: usize,
            density: f64,
            max_feature_cache_size: Option<usize>,
            seed: Option<u64>,
            rng_seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match rng_seed.or(seed) {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = xstream::XStream::new(
                k,
                n_chains,
                depth,
                sketch_width,
                n_hashes,
                window_size,
                warm_up,
                density,
                max_feature_cache_size,
                seed,
                stream_seed,
            )
            .map_err(xstream_error)?;
            Ok(Self { inner, seed })
        }

        /// Update detector state with one event's validated `(feature, value)` pairs.
        fn learn_items(
            &mut self,
            items: Vec<(Bound<'_, pyo3::types::PyString>, f64)>,
        ) -> PyResult<()> {
            let mut refs = Vec::with_capacity(items.len());
            for (k, v) in &items {
                refs.push((k.to_str()?, *v));
            }
            self.inner.learn(&refs).map_err(xstream_error)
        }

        /// Score one event's validated `(feature, value)` pairs.
        fn score_items(
            &mut self,
            items: Vec<(Bound<'_, pyo3::types::PyString>, f64)>,
        ) -> PyResult<f64> {
            let mut refs = Vec::with_capacity(items.len());
            for (k, v) in &items {
                refs.push((k.to_str()?, *v));
            }
            self.inner.score(&refs).map_err(xstream_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let exported = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("rng", exported.rng)?;
            out.set_item(
                "init_buffer",
                PyBytes::new(py, &float_bytes(&exported.init_buffer)),
            )?;
            if let Some(s) = &exported.state {
                let inner = PyDict::new(py);
                inner.set_item("deltamax", PyBytes::new(py, &float_bytes(&s.deltamax)))?;
                inner.set_item("chain_dims", PyBytes::new(py, &index_bytes(&s.chain_dims)))?;
                inner.set_item("shift", PyBytes::new(py, &float_bytes(&s.shift)))?;
                inner.set_item(
                    "hash_coeffs_mod",
                    PyBytes::new(py, &int_bytes(&s.hash_coeffs_mod)),
                )?;
                inner.set_item(
                    "hash_offsets_mod",
                    PyBytes::new(py, &int_bytes(&s.hash_offsets_mod)),
                )?;
                match &s.current_points {
                    Some(v) => {
                        inner.set_item("current_points", PyBytes::new(py, &float_bytes(v)))?;
                    }
                    None => inner.set_item("current_points", py.None())?,
                }
                match &s.reference_points {
                    Some(v) => {
                        inner.set_item("reference_points", PyBytes::new(py, &float_bytes(v)))?;
                    }
                    None => inner.set_item("reference_points", py.None())?,
                }
                match &s.cms_current {
                    Some(v) => inner.set_item("cms_current", PyBytes::new(py, &int_bytes(v)))?,
                    None => inner.set_item("cms_current", py.None())?,
                }
                match &s.cms_reference {
                    Some(v) => inner.set_item("cms_reference", PyBytes::new(py, &int_bytes(v)))?,
                    None => inner.set_item("cms_reference", py.None())?,
                }
                inner.set_item("samples_seen", s.samples_seen)?;
                inner.set_item("samples_in_window", s.samples_in_window)?;
                inner.set_item("completed_windows", s.completed_windows)?;
                out.set_item("state", inner)?;
            } else {
                out.set_item("state", py.None())?;
            }
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let inner_obj = required(state, "state")?;
            let inner_state = if inner_obj.is_none() {
                None
            } else {
                let s = inner_obj
                    .cast::<PyDict>()
                    .map_err(|_| PyValueError::new_err("xstream 'state' must be a dict or None"))?;
                Some(xstream::InitializedState {
                    deltamax: floats(&required(s, "deltamax")?)?,
                    chain_dims: indices(&required(s, "chain_dims")?)?,
                    shift: floats(&required(s, "shift")?)?,
                    hash_coeffs_mod: ints(&required(s, "hash_coeffs_mod")?)?,
                    hash_offsets_mod: ints(&required(s, "hash_offsets_mod")?)?,
                    current_points: optional_floats(s, "current_points")?,
                    reference_points: optional_floats(s, "reference_points")?,
                    cms_current: optional_ints(s, "cms_current")?,
                    cms_reference: optional_ints(s, "cms_reference")?,
                    samples_seen: required(s, "samples_seen")?.extract()?,
                    samples_in_window: required(s, "samples_in_window")?.extract()?,
                    completed_windows: required(s, "completed_windows")?.extract()?,
                })
            };
            let exported = xstream::XStreamState {
                rng: required(state, "rng")?.extract()?,
                init_buffer: floats(&required(state, "init_buffer")?)?,
                state: inner_state,
            };
            self.inner.import(&exported).map_err(xstream_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "XStream(k={}, n_chains={}, depth={}, sketch_width={}, n_hashes={}, window_size={}, warm_up={}, density={}, seed={seed})",
                self.inner.k(),
                self.inner.n_chains(),
                self.inner.depth(),
                self.inner.sketch_width(),
                self.inner.n_hashes(),
                self.inner.window_size(),
                self.inner.warm_up(),
                self.inner.density(),
            )
        }
    }

    fn asd_error(error: asd::AsdError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// The Rust port of `aberrant`'s `ASDIsolationForest`.
    #[pyclass(module = "aberrant_rs", name = "ASDIsolationForest")]
    struct ASDIsolationForest {
        inner: asd::ASDIsolationForest,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl ASDIsolationForest {
        #[new]
        #[pyo3(signature = (*, n_trees = 100, max_samples = 256, window_size = None, retrain_interval = None, seed = None))]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            max_samples: usize,
            window_size: Option<usize>,
            retrain_interval: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let resolved_window = window_size.unwrap_or(max_samples);
            let resolved_interval = retrain_interval.unwrap_or(resolved_window);
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = asd::ASDIsolationForest::new(
                n_trees,
                max_samples,
                resolved_window,
                resolved_interval,
                stream_seed,
            )
            .map_err(asd_error)?;
            Ok(Self { inner, seed })
        }

        /// Learn one event's values in feature order.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(asd_error)
        }

        /// Score one event's values in feature order.
        fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(asd_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("c_n", state.c_n)?;
            out.set_item("samples_since_retrain", state.samples_since_retrain)?;
            out.set_item("fits_completed", state.fits_completed)?;
            out.set_item("window", PyBytes::new(py, &float_bytes(&state.window)))?;
            out.set_item(
                "node_feature",
                PyBytes::new(py, &int_bytes(&state.node_feature)),
            )?;
            out.set_item(
                "node_value",
                PyBytes::new(py, &float_bytes(&state.node_value)),
            )?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = asd::ForestState {
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                c_n: required(state, "c_n")?.extract()?,
                samples_since_retrain: required(state, "samples_since_retrain")?.extract()?,
                fits_completed: required(state, "fits_completed")?.extract()?,
                window: floats(&required(state, "window")?)?,
                node_feature: ints(&required(state, "node_feature")?)?,
                node_value: floats(&required(state, "node_value")?)?,
            };
            self.inner.import(&exported).map_err(asd_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        #[getter]
        fn c_n(&self) -> f64 {
            self.inner.c_n()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "ASDIsolationForest(n_trees={}, max_samples={}, window_size={}, retrain_interval={}, seed={seed})",
                self.inner.n_trees(),
                self.inner.max_samples(),
                self.inner.window_size(),
                self.inner.retrain_interval(),
            )
        }
    }

    fn hst_error(error: halfspace::HstError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// The Rust port of `aberrant`'s `HalfSpaceTrees`.
    #[pyclass(module = "aberrant_rs", name = "HalfSpaceTrees")]
    struct HalfSpaceTrees {
        inner: halfspace::HalfSpaceTrees,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl HalfSpaceTrees {
        #[new]
        #[pyo3(signature = (*, n_trees = 10, height = 8, window_size = 250, seed = None))]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            height: usize,
            window_size: usize,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = halfspace::HalfSpaceTrees::new(n_trees, height, window_size, stream_seed)
                .map_err(hst_error)?;
            Ok(Self { inner, seed })
        }

        /// Learn one event's values in feature order.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(hst_error)
        }

        /// Score one event's values in feature order.
        fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(hst_error)
        }

        /// Attribute one event's score across features in schema order.
        fn attribute_values(&self, values: Vec<f64>) -> PyResult<Vec<f64>> {
            self.inner.attribute(&values).map_err(hst_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("initialized", state.initialized)?;
            out.set_item("samples_in_window", state.samples_in_window)?;
            out.set_item("reference_window_size", state.reference_window_size)?;
            out.set_item(
                "workspaces_lower",
                PyBytes::new(py, &float_bytes(&state.workspaces_lower)),
            )?;
            out.set_item(
                "workspaces_upper",
                PyBytes::new(py, &float_bytes(&state.workspaces_upper)),
            )?;
            out.set_item("features", PyBytes::new(py, &int_bytes(&state.features)))?;
            out.set_item(
                "thresholds",
                PyBytes::new(py, &float_bytes(&state.thresholds)),
            )?;
            out.set_item("l_mass", PyBytes::new(py, &count_bytes(&state.l_mass)))?;
            out.set_item("r_mass", PyBytes::new(py, &count_bytes(&state.r_mass)))?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = halfspace::ForestState {
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                initialized: required(state, "initialized")?.extract()?,
                samples_in_window: required(state, "samples_in_window")?.extract()?,
                reference_window_size: required(state, "reference_window_size")?.extract()?,
                workspaces_lower: floats(&required(state, "workspaces_lower")?)?,
                workspaces_upper: floats(&required(state, "workspaces_upper")?)?,
                features: ints(&required(state, "features")?)?,
                thresholds: floats(&required(state, "thresholds")?)?,
                l_mass: counts(&required(state, "l_mass")?)?,
                r_mass: counts(&required(state, "r_mass")?)?,
            };
            self.inner.import(&exported).map_err(hst_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "HalfSpaceTrees(n_trees={}, height={}, window_size={}, seed={seed})",
                self.inner.n_trees(),
                self.inner.height(),
                self.inner.window_size(),
            )
        }
    }

    fn rhf_error(error: rand_hist::RhfError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// The Rust port of `aberrant`'s `RHF` (`STREamRHF`).
    #[pyclass(module = "aberrant_rs", name = "RHF")]
    struct Rhf {
        inner: rand_hist::RHF,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl Rhf {
        #[new]
        #[pyo3(signature = (*, n_trees = 25, max_depth = 5, window_size = 256, seed = None))]
        fn new(
            py: Python<'_>,
            n_trees: usize,
            max_depth: usize,
            window_size: usize,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = rand_hist::RHF::new(n_trees, max_depth, window_size, stream_seed)
                .map_err(rhf_error)?;
            Ok(Self { inner, seed })
        }

        /// Insert one event's values in feature order.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(rhf_error)
        }

        /// Score one event's values in feature order (caching preview).
        fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(rhf_error)
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let trees = PyList::empty(py);
            for ts in &state.trees {
                let item = PyDict::new(py);
                let nr = PyList::empty(py);
                for (words, a, b) in &ts.node_random {
                    nr.append((words.clone(), *a, *b))?;
                }
                item.set_item("node_random", nr)?;
                item.set_item("is_branch", PyBytes::new(py, &ts.is_branch))?;
                item.set_item("depth", PyBytes::new(py, &index_bytes(&ts.depth)))?;
                let nids = PyList::empty(py);
                for words in &ts.node_ids {
                    nids.append(words.clone())?;
                }
                item.set_item("node_ids", nids)?;
                item.set_item(
                    "split_feature",
                    PyBytes::new(py, &index_bytes(&ts.split_feature)),
                )?;
                item.set_item(
                    "split_value",
                    PyBytes::new(py, &float_bytes(&ts.split_value)),
                )?;
                item.set_item("moments", PyBytes::new(py, &float_bytes(&ts.moments)))?;
                item.set_item("leaf_sizes", PyBytes::new(py, &index_bytes(&ts.leaf_sizes)))?;
                item.set_item(
                    "leaf_points",
                    PyBytes::new(py, &float_bytes(&ts.leaf_points)),
                )?;
                trees.append(item)?;
            }
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("root_seed", state.root_seed)?;
            out.set_item("forest_size", state.forest_size)?;
            out.set_item(
                "initial_window",
                PyBytes::new(py, &float_bytes(&state.initial_window)),
            )?;
            out.set_item(
                "current_window",
                PyBytes::new(py, &float_bytes(&state.current_window)),
            )?;
            out.set_item("trees", trees)?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let trees = required(state, "trees")?
                .cast::<PyList>()
                .map_err(|_| PyValueError::new_err("forest state 'trees' must be a list"))?
                .iter()
                .map(|tree| {
                    let t = tree
                        .cast::<PyDict>()
                        .map_err(|_| PyValueError::new_err("forest state trees must be dicts"))?;
                    let node_random: Vec<(Vec<u64>, f64, f64)> =
                        required(t, "node_random")?.extract()?;
                    let node_ids: Vec<Vec<u64>> = required(t, "node_ids")?.extract()?;
                    Ok(rand_hist::TreeState {
                        node_random,
                        is_branch: raw_bytes(&required(t, "is_branch")?)?,
                        depth: indices(&required(t, "depth")?)?,
                        node_ids,
                        split_feature: indices(&required(t, "split_feature")?)?,
                        split_value: floats(&required(t, "split_value")?)?,
                        moments: floats(&required(t, "moments")?)?,
                        leaf_sizes: indices(&required(t, "leaf_sizes")?)?,
                        leaf_points: floats(&required(t, "leaf_points")?)?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let exported = rand_hist::ForestState {
                dim: required(state, "dim")?.extract()?,
                root_seed: required(state, "root_seed")?.extract()?,
                forest_size: required(state, "forest_size")?.extract()?,
                initial_window: floats(&required(state, "initial_window")?)?,
                current_window: floats(&required(state, "current_window")?)?,
                trees,
            };
            self.inner.import(&exported).map_err(rhf_error)
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "RHF(n_trees={}, max_depth={}, window_size={}, seed={seed})",
                self.inner.n_trees(),
                self.inner.max_depth(),
                self.inner.window_size(),
            )
        }
    }

    // The host controls the order of tied ranks and the last bit of
    // vector logarithms. Share its implementations across the detectors.
    // Send a complete vector per call and retain no data between events.
    struct HostVector {
        frombuffer: Py<PyAny>,
        function: Py<PyAny>,
    }

    impl HostVector {
        fn new(py: Python<'_>, function: &str) -> PyResult<Self> {
            let np = py.import("numpy")?;
            Ok(Self {
                frombuffer: np.getattr("frombuffer")?.unbind(),
                function: np.getattr(function)?.unbind(),
            })
        }

        fn array<'py>(&self, py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
            let bytes = PyBytes::new_with(py, std::mem::size_of_val(values), |data| {
                for (target, x) in data.chunks_exact_mut(8).zip(values) {
                    target.copy_from_slice(&x.to_ne_bytes());
                }
                Ok(())
            })?;
            self.frombuffer.bind(py).call1((bytes,))
        }

        fn call<'py>(&self, py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
            self.function.bind(py).call1((self.array(py, values)?,))
        }

        fn apply(&self, py: Python<'_>, values: &mut [f64]) -> PyResult<()> {
            let result = self.call(py, values)?;
            result.extract::<PyBuffer<f64>>()?.copy_to_slice(py, values)
        }
    }

    fn lof_error(error: lof::LofError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.distance.LocalOutlierFactor`.
    #[pyclass(module = "aberrant_rs", name = "LocalOutlierFactor")]
    struct LocalOutlierFactor {
        inner: lof::LocalOutlierFactor,
        argsort: HostVector,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl LocalOutlierFactor {
        #[new]
        #[pyo3(signature = (*, k = 10, window_size = 1000, distance = "euclidean"))]
        fn new(py: Python<'_>, k: usize, window_size: usize, distance: &str) -> PyResult<Self> {
            let metric = match distance {
                "euclidean" => lof::DistanceMetric::Euclidean,
                "manhattan" => lof::DistanceMetric::Manhattan,
                _ => {
                    return Err(PyValueError::new_err(
                        "distance must be 'euclidean' or 'manhattan'",
                    ));
                }
            };
            let inner = lof::LocalOutlierFactor::new(k, window_size, metric).map_err(lof_error)?;
            Ok(Self {
                inner,
                argsort: HostVector::new(py, "argsort")?,
            })
        }

        /// Add one event's values in feature order to the sliding window.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(lof_error)
        }

        /// Compute the LOF score for one event's values without mutating state.
        fn score_values(&self, py: Python<'_>, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score_with_order(&values, lof_error, |arrival| {
                let order = self.argsort.call(py, arrival)?;
                order.call_method0("tolist")?.extract().map(Some)
            })
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("window", PyBytes::new(py, &float_bytes(&state.window)))?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = lof::LofState {
                dim: required(state, "dim")?.extract()?,
                window: floats(&required(state, "window")?)?,
            };
            self.inner.import(&exported).map_err(lof_error)
        }

        #[getter]
        fn n_points(&self) -> usize {
            self.inner.n_points()
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let distance = match self.inner.distance() {
                lof::DistanceMetric::Euclidean => "euclidean",
                lof::DistanceMetric::Manhattan => "manhattan",
            };
            format!(
                "LocalOutlierFactor(k={}, window_size={}, distance={distance:?})",
                self.inner.k(),
                self.inner.window_size(),
            )
        }
    }

    fn nets_error(error: nets::NetsError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.distance.CellNeighborhoodDetector`.
    #[pyclass(module = "aberrant_rs", name = "CellNeighborhoodDetector")]
    struct CellNeighborhoodDetector {
        inner: nets::CellNeighborhoodDetector,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl CellNeighborhoodDetector {
        #[new]
        #[pyo3(signature = (*, k = 50, radius = 1.5, window_size = 10_000, slide_size = 500, warm_up = 1, distance_tolerance = 1e-9))]
        fn new(
            k: usize,
            radius: f64,
            window_size: usize,
            slide_size: usize,
            warm_up: usize,
            distance_tolerance: f64,
        ) -> PyResult<Self> {
            let inner = nets::CellNeighborhoodDetector::new(
                k,
                radius,
                window_size,
                slide_size,
                warm_up,
                distance_tolerance,
            )
            .map_err(nets_error)?;
            Ok(Self { inner })
        }

        /// Retain one validated observation and evict the oldest when full.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(nets_error)
        }

        /// Count exact neighbors within `radius`, returning `1 - min(count / k, 1)`.
        fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
            self.inner.score(&values).map_err(nets_error)
        }

        /// Reset learned state while keeping hyperparameters.
        fn reset(&mut self) {
            self.inner.reset();
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("samples_seen", state.samples_seen)?;
            out.set_item("window", PyBytes::new(py, &float_bytes(&state.window)))?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = nets::NetsState {
                dim: required(state, "dim")?.extract()?,
                samples_seen: required(state, "samples_seen")?.extract()?,
                window: floats(&required(state, "window")?)?,
            };
            self.inner.import(&exported).map_err(nets_error)
        }

        #[getter]
        fn n_samples_seen(&self) -> usize {
            self.inner.n_samples_seen()
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            format!(
                "CellNeighborhoodDetector(k={}, radius={}, window_size={}, slide_size={}, warm_up={})",
                self.inner.k(),
                self.inner.radius(),
                self.inner.window_size(),
                self.inner.slide_size(),
                self.inner.warm_up(),
            )
        }
    }

    fn sdo_error(error: sdostream::SdoError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.distance.SDOStream`.
    #[pyclass(module = "aberrant_rs", name = "SDOStream")]
    struct SdoStream {
        inner: sdostream::SDOStream,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl SdoStream {
        #[new]
        #[pyo3(signature = (*, max_observers = 256, time_scale = 512.0, inactive_quantile = 0.3, n_neighbors = 6, distance = "euclidean", minkowski_p = 2.0, warm_up = None, seed = None))]
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors Python SDOStream constructor signature"
        )]
        fn new(
            py: Python<'_>,
            max_observers: usize,
            time_scale: f64,
            inactive_quantile: f64,
            n_neighbors: usize,
            distance: &str,
            minkowski_p: f64,
            warm_up: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let metric = match distance {
                "euclidean" => sdostream::SdoMetric::Euclidean,
                "manhattan" => sdostream::SdoMetric::Manhattan,
                "chebyshev" => sdostream::SdoMetric::Chebyshev,
                "minkowski" => sdostream::SdoMetric::Minkowski(minkowski_p),
                _ => {
                    return Err(PyValueError::new_err(
                        "distance must be one of: euclidean, manhattan, chebyshev, minkowski",
                    ));
                }
            };
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = sdostream::SDOStream::new(
                max_observers,
                time_scale,
                inactive_quantile,
                n_neighbors,
                metric,
                warm_up,
                stream_seed,
            )
            .map_err(sdo_error)?;
            Ok(Self { inner, seed })
        }

        /// Update model state with one validated observation and timestamp.
        fn learn_values(&mut self, values: Vec<f64>, current_time: f64) -> PyResult<()> {
            self.inner.learn(&values, current_time).map_err(sdo_error)
        }

        /// Compute anomaly score for one observation and timestamp without mutating state.
        fn score_values(&self, values: Vec<f64>, current_time: f64) -> PyResult<f64> {
            self.inner.score(&values, current_time).map_err(sdo_error)
        }

        /// Reset learned state and re-seed the internal generator.
        #[pyo3(signature = (seed = None))]
        fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
            let stream_seed = match seed.or(self.seed) {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            self.inner.reset(stream_seed);
            Ok(())
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("n_observers", state.n_observers)?;
            out.set_item("sample_index", state.sample_index)?;
            out.set_item("last_added_index", state.last_added_index)?;
            out.set_item("last_added_time", state.last_added_time)?;
            out.set_item(
                "observers",
                PyBytes::new(py, &float_bytes(&state.observers)),
            )?;
            out.set_item(
                "observations",
                PyBytes::new(py, &float_bytes(&state.observations)),
            )?;
            out.set_item(
                "time_added",
                PyBytes::new(py, &float_bytes(&state.time_added)),
            )?;
            out.set_item(
                "time_touched",
                PyBytes::new(py, &float_bytes(&state.time_touched)),
            )?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = sdostream::SdoState {
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                n_observers: required(state, "n_observers")?.extract()?,
                sample_index: required(state, "sample_index")?.extract()?,
                last_added_index: required(state, "last_added_index")?.extract()?,
                last_added_time: required(state, "last_added_time")?.extract()?,
                observers: floats(&required(state, "observers")?)?,
                observations: floats(&required(state, "observations")?)?,
                time_added: floats(&required(state, "time_added")?)?,
                time_touched: floats(&required(state, "time_touched")?)?,
            };
            self.inner.import(&exported).map_err(sdo_error)
        }

        #[getter]
        fn n_observers(&self) -> usize {
            self.inner.n_observers()
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let distance = match self.inner.distance() {
                sdostream::SdoMetric::Euclidean => "euclidean",
                sdostream::SdoMetric::Manhattan => "manhattan",
                sdostream::SdoMetric::Chebyshev => "chebyshev",
                sdostream::SdoMetric::Minkowski(_) => "minkowski",
            };
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "SDOStream(max_observers={}, time_scale={}, inactive_quantile={}, n_neighbors={}, distance={distance:?}, warm_up={}, seed={seed})",
                self.inner.max_observers(),
                self.inner.time_scale(),
                self.inner.inactive_quantile(),
                self.inner.n_neighbors(),
                self.inner.warm_up(),
            )
        }
    }

    fn loda_error(error: loda::LodaError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.sketch.LODA`.
    #[pyclass(module = "aberrant_rs", name = "LODA")]
    struct Loda {
        inner: loda::Loda,
        log: HostVector,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl Loda {
        #[new]
        #[pyo3(signature = (*, n_projections = 100, n_bins = 32, sparsity = None, warm_up = 256, decay = 1.0, pseudocount = 1.0, seed = None))]
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors Python LODA constructor signature"
        )]
        fn new(
            py: Python<'_>,
            n_projections: usize,
            n_bins: usize,
            sparsity: Option<f64>,
            warm_up: usize,
            decay: f64,
            pseudocount: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = loda::Loda::new(
                n_projections,
                n_bins,
                sparsity,
                warm_up,
                decay,
                pseudocount,
                stream_seed,
            )
            .map_err(loda_error)?;
            Ok(Self {
                inner,
                seed,
                log: HostVector::new(py, "log")?,
            })
        }

        /// Update detector state with one validated observation.
        fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
            self.inner.learn(&values).map_err(loda_error)
        }

        /// Compute anomaly score for one observation without mutating state.
        #[pyo3(signature=(values,block=0))]
        fn score_values(&self, py: Python<'_>, values: Vec<f64>, block: usize) -> PyResult<f64> {
            self.inner
                .score_with_log(&values, block, loda_error, |data| self.log.apply(py, data))
        }

        /// Compute per-feature attribution shares above histogram entropy baseline.
        #[pyo3(signature=(values,block=0))]
        fn attribute_values(
            &self,
            py: Python<'_>,
            values: Vec<f64>,
            block: usize,
        ) -> PyResult<Vec<f64>> {
            let Some(weights) =
                self.inner
                    .contributions_with_log(&values, block, loda_error, |data| {
                        self.log.apply(py, data)
                    })?
            else {
                return Ok(vec![0.0; values.len()]);
            };
            // Use the reference BLAS reduction order for the final product.
            let active = PyBytes::new(py, &self.inner.active_features());
            let mask = self
                .log
                .frombuffer
                .bind(py)
                .call1((active, "?"))?
                .call_method1("reshape", (weights.len(), values.len()))?;
            let product = self
                .log
                .array(py, &weights)?
                .call_method1("__matmul__", (mask,))?;
            let mut shares = product.extract::<PyBuffer<f64>>()?.to_vec(py)?;
            for share in &mut shares {
                *share /= weights.len() as f64;
            }
            Ok(shares)
        }

        /// Reset learned state and re-seed the internal generator.
        #[pyo3(signature = (seed = None))]
        fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
            let stream_seed = match seed.or(self.seed) {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            self.inner.reset(stream_seed);
            Ok(())
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("ready", state.ready)?;
            out.set_item("samples_seen", state.samples_seen)?;
            out.set_item(
                "projection_matrix",
                PyBytes::new(py, &float_bytes(&state.projection_matrix)),
            )?;
            out.set_item(
                "warmup_buffer",
                PyBytes::new(py, &float_bytes(&state.warmup_buffer)),
            )?;
            out.set_item(
                "bin_edges",
                PyBytes::new(py, &float_bytes(&state.bin_edges)),
            )?;
            out.set_item(
                "bin_counts",
                PyBytes::new(py, &float_bytes(&state.bin_counts)),
            )?;
            out.set_item(
                "bin_totals",
                PyBytes::new(py, &float_bytes(&state.bin_totals)),
            )?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = loda::LodaState {
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                ready: required(state, "ready")?.extract()?,
                samples_seen: required(state, "samples_seen")?.extract()?,
                projection_matrix: floats(&required(state, "projection_matrix")?)?,
                warmup_buffer: floats(&required(state, "warmup_buffer")?)?,
                bin_edges: floats(&required(state, "bin_edges")?)?,
                bin_counts: floats(&required(state, "bin_counts")?)?,
                bin_totals: floats(&required(state, "bin_totals")?)?,
            };
            self.inner.import(&exported).map_err(loda_error)
        }

        #[getter]
        fn n_samples_seen(&self) -> usize {
            self.inner.n_samples_seen()
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            let sparsity = self
                .inner
                .sparsity()
                .map_or_else(|| "None".to_owned(), |s| s.to_string());
            format!(
                "LODA(n_projections={}, n_bins={}, sparsity={sparsity}, warm_up={}, decay={}, pseudocount={}, seed={seed})",
                self.inner.n_projections(),
                self.inner.n_bins(),
                self.inner.warm_up(),
                self.inner.decay(),
                self.inner.pseudocount(),
            )
        }
    }

    fn mstream_error(error: mstream::MStreamError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.sketch.MStream`.
    #[pyclass(module = "aberrant_rs", name = "MStream")]
    struct MStream {
        inner: mstream::MStream,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl MStream {
        #[new]
        #[pyo3(signature = (*, n_hashes = 2, sketch_width = 1024, alpha = 0.6, seed = None))]
        fn new(
            py: Python<'_>,
            n_hashes: usize,
            sketch_width: usize,
            alpha: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = mstream::MStream::new(n_hashes, sketch_width, alpha, stream_seed)
                .map_err(mstream_error)?;
            Ok(Self { inner, seed })
        }

        /// Update sketches with one validated sample and rollover flag.
        #[pyo3(signature = (values, rollover, numeric_indices = None, categorical_indices = None))]
        fn learn_values(
            &mut self,
            values: Vec<f64>,
            rollover: bool,
            numeric_indices: Option<Vec<usize>>,
            categorical_indices: Option<Vec<usize>>,
        ) -> PyResult<()> {
            self.inner
                .learn(
                    &values,
                    rollover,
                    numeric_indices.as_deref(),
                    categorical_indices.as_deref(),
                )
                .map_err(mstream_error)
        }

        /// Compute candidate-inclusive anomaly score without mutating state.
        fn score_values(
            &self,
            values: Vec<f64>,
            rollover: bool,
            inv_time: f64,
            log_time: f64,
            log1p_term: f64,
        ) -> PyResult<f64> {
            self.inner
                .score(&values, rollover, inv_time, log_time, log1p_term)
                .map_err(mstream_error)
        }

        /// Reset learned state and re-seed the internal generator.
        #[pyo3(signature = (seed = None))]
        fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
            let stream_seed = match seed.or(self.seed) {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            self.inner.reset(stream_seed);
            Ok(())
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let out = PyDict::new(py);
            out.set_item("initialized", state.initialized)?;
            out.set_item("dim", state.dim)?;
            out.set_item("rng", state.rng)?;
            out.set_item("samples_seen", state.samples_seen)?;
            out.set_item(
                "numeric_indices",
                PyBytes::new(py, &index_bytes(&state.numeric_indices)),
            )?;
            out.set_item(
                "categorical_indices",
                PyBytes::new(py, &index_bytes(&state.categorical_indices)),
            )?;
            out.set_item(
                "numeric_min",
                PyBytes::new(py, &float_bytes(&state.numeric_min)),
            )?;
            out.set_item(
                "numeric_max",
                PyBytes::new(py, &float_bytes(&state.numeric_max)),
            )?;
            out.set_item(
                "numeric_current",
                PyBytes::new(py, &float_bytes(&state.numeric_current)),
            )?;
            out.set_item(
                "numeric_total",
                PyBytes::new(py, &float_bytes(&state.numeric_total)),
            )?;
            out.set_item(
                "cat_hash_a",
                PyBytes::new(py, &int_bytes(&state.cat_hash_a)),
            )?;
            out.set_item(
                "cat_hash_b",
                PyBytes::new(py, &int_bytes(&state.cat_hash_b)),
            )?;
            out.set_item(
                "cat_current",
                PyBytes::new(py, &float_bytes(&state.cat_current)),
            )?;
            out.set_item(
                "cat_total",
                PyBytes::new(py, &float_bytes(&state.cat_total)),
            )?;
            out.set_item(
                "rec_planes",
                PyBytes::new(py, &float_bytes(&state.rec_planes)),
            )?;
            out.set_item(
                "rec_cat_weights",
                PyBytes::new(py, &int_bytes(&state.rec_cat_weights)),
            )?;
            out.set_item(
                "rec_current",
                PyBytes::new(py, &float_bytes(&state.rec_current)),
            )?;
            out.set_item(
                "rec_total",
                PyBytes::new(py, &float_bytes(&state.rec_total)),
            )?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let exported = mstream::MStreamState {
                initialized: required(state, "initialized")?.extract()?,
                dim: required(state, "dim")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                samples_seen: required(state, "samples_seen")?.extract()?,
                numeric_indices: indices(&required(state, "numeric_indices")?)?,
                categorical_indices: indices(&required(state, "categorical_indices")?)?,
                numeric_min: floats(&required(state, "numeric_min")?)?,
                numeric_max: floats(&required(state, "numeric_max")?)?,
                numeric_current: floats(&required(state, "numeric_current")?)?,
                numeric_total: floats(&required(state, "numeric_total")?)?,
                cat_hash_a: ints(&required(state, "cat_hash_a")?)?,
                cat_hash_b: ints(&required(state, "cat_hash_b")?)?,
                cat_current: floats(&required(state, "cat_current")?)?,
                cat_total: floats(&required(state, "cat_total")?)?,
                rec_planes: floats(&required(state, "rec_planes")?)?,
                rec_cat_weights: ints(&required(state, "rec_cat_weights")?)?,
                rec_current: floats(&required(state, "rec_current")?)?,
                rec_total: floats(&required(state, "rec_total")?)?,
            };
            self.inner.import(&exported).map_err(mstream_error)
        }

        #[getter]
        fn initialized(&self) -> bool {
            self.inner.initialized()
        }

        #[getter]
        fn n_samples_seen(&self) -> usize {
            self.inner.n_samples_seen()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "MStream(n_hashes={}, sketch_width={}, alpha={}, seed={seed})",
                self.inner.n_hashes(),
                self.inner.sketch_width(),
                self.inner.alpha(),
            )
        }
    }

    fn rshash_error(error: rshash::RSHashError) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    /// Rust port of `aberrant.model.sketch.RSHash`.
    #[pyclass(module = "aberrant_rs", name = "RSHash")]
    struct RsHash {
        inner: rshash::RSHash,
        log1p: HostVector,
        seed: Option<u64>,
    }

    #[pymethods]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 converts Python sequences into owned vectors"
    )]
    impl RsHash {
        #[new]
        #[pyo3(signature = (*, n_members = 24, n_hashes = 4, sketch_width = 256, subspace_size = None, bin_width = 1.0, decay = 0.01, warm_up = 64, seed = None))]
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors Python RSHash constructor signature"
        )]
        fn new(
            py: Python<'_>,
            n_members: usize,
            n_hashes: usize,
            sketch_width: usize,
            subspace_size: Option<usize>,
            bin_width: f64,
            decay: f64,
            warm_up: usize,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let stream_seed = match seed {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            let inner = rshash::RSHash::new(
                n_members,
                n_hashes,
                sketch_width,
                subspace_size,
                bin_width,
                decay,
                warm_up,
                stream_seed,
            )
            .map_err(rshash_error)?;
            Ok(Self {
                inner,
                seed,
                log1p: HostVector::new(py, "log1p")?,
            })
        }

        /// Update detector state with one sample and precomputed fading factor.
        fn learn_values(&mut self, values: Vec<f64>, decay_factor: f64) -> PyResult<()> {
            self.inner
                .learn(&values, decay_factor)
                .map_err(rshash_error)
        }

        /// Compute anomaly score for one sample and precomputed fading factor.
        #[pyo3(signature=(values,decay_factor,block=0))]
        fn score_values(
            &mut self,
            py: Python<'_>,
            values: Vec<f64>,
            decay_factor: f64,
            block: usize,
        ) -> PyResult<f64> {
            self.inner
                .score_with_log1p(&values, decay_factor, block, rshash_error, |data| {
                    self.log1p.apply(py, data)
                })
        }

        /// Reset learned state and re-seed the internal generator.
        #[pyo3(signature = (seed = None))]
        fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
            let stream_seed = match seed.or(self.seed) {
                Some(s) => s,
                None => py
                    .import("secrets")?
                    .call_method1("randbits", (64,))?
                    .extract()?,
            };
            self.inner.reset(stream_seed);
            Ok(())
        }

        /// Export learned state in the portable layout shared with Python.
        fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let state = self.inner.export();
            let sub_idx_i64: Vec<i64> = state
                .subspace_indices
                .iter()
                .map(|&v| i64::from(v))
                .collect();
            let out = PyDict::new(py);
            out.set_item("dim", state.dim)?;
            out.set_item("resolved_subspace_size", state.resolved_subspace_size)?;
            out.set_item("rng", state.rng)?;
            out.set_item(
                "subspace_indices",
                PyBytes::new(py, &int_bytes(&sub_idx_i64)),
            )?;
            out.set_item(
                "subspace_shifts",
                PyBytes::new(py, &float_bytes(&state.subspace_shifts)),
            )?;
            out.set_item("hash_a", PyBytes::new(py, &int_bytes(&state.hash_a)))?;
            out.set_item("hash_b", PyBytes::new(py, &int_bytes(&state.hash_b)))?;
            out.set_item("counts", PyBytes::new(py, &float_bytes(&state.counts)))?;
            out.set_item("mean", PyBytes::new(py, &float_bytes(&state.mean)))?;
            out.set_item("m2", PyBytes::new(py, &float_bytes(&state.m2)))?;
            out.set_item("n_stats", state.n_stats)?;
            out.set_item("samples_seen", state.samples_seen)?;
            out.set_item("mass", state.mass)?;
            out.set_item("scale", state.scale)?;
            Ok(out)
        }

        /// Replace learned state with one from `export_state` or Python.
        fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let raw_sub = ints(&required(state, "subspace_indices")?)?;
            let subspace_indices: Vec<i32> = raw_sub
                .into_iter()
                .map(|v| {
                    i32::try_from(v).map_err(|_| {
                        PyValueError::new_err("Invalid RSHash state: subspace index out of range")
                    })
                })
                .collect::<PyResult<_>>()?;
            let exported = rshash::RSHashState {
                dim: required(state, "dim")?.extract()?,
                resolved_subspace_size: required(state, "resolved_subspace_size")?.extract()?,
                rng: required(state, "rng")?.extract()?,
                subspace_indices,
                subspace_shifts: floats(&required(state, "subspace_shifts")?)?,
                hash_a: ints(&required(state, "hash_a")?)?,
                hash_b: ints(&required(state, "hash_b")?)?,
                counts: floats(&required(state, "counts")?)?,
                mean: floats(&required(state, "mean")?)?,
                m2: floats(&required(state, "m2")?)?,
                n_stats: required(state, "n_stats")?.extract()?,
                samples_seen: required(state, "samples_seen")?.extract()?,
                mass: required(state, "mass")?.extract()?,
                scale: required(state, "scale")?.extract()?,
            };
            self.inner.import(&exported).map_err(rshash_error)
        }

        #[getter]
        fn n_samples_seen(&self) -> usize {
            self.inner.n_samples_seen()
        }

        #[getter]
        fn scale(&self) -> f64 {
            self.inner.scale()
        }

        #[getter]
        fn ready(&self) -> bool {
            self.inner.ready()
        }

        #[getter]
        fn readiness(&self) -> (bool, usize, usize) {
            self.inner.readiness()
        }

        fn __repr__(&self) -> String {
            let seed = self
                .seed
                .map_or_else(|| "None".to_owned(), |seed| seed.to_string());
            format!(
                "RSHash(n_members={}, n_hashes={}, sketch_width={}, bin_width={}, decay={}, warm_up={}, seed={seed})",
                self.inner.n_members(),
                self.inner.n_hashes(),
                self.inner.sketch_width(),
                self.inner.bin_width(),
                self.inner.decay(),
                self.inner.warm_up(),
            )
        }
    }
}
