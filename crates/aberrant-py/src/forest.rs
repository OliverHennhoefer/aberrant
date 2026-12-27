//! Tree ensembles and their ordered per-tree checkpoint fields.

use crate::checkpoint::{
    counts, float_bytes, floats, indices, int_bytes, ints, raw_bytes, required,
};
use crate::rng::resolve_seed;
use crate::{display_option, value_error};
use aberrant_core::forest::{
    asd, halfspace, mondrian, online, rand_hist, random_cut as rcf, xstream,
};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RandomCutForest>()?;
    module.add_class::<MondrianIsolationForest>()?;
    module.add_class::<OnlineIsolationForest>()?;
    module.add_class::<XStream>()?;
    module.add_class::<ASDIsolationForest>()?;
    module.add_class::<HalfSpaceTrees>()?;
    module.add_class::<Rhf>()
}

fn read_trees<T>(
    state: &Bound<'_, PyDict>,
    read: impl Fn(&Bound<'_, PyDict>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    required(state, "trees")?
        .cast::<PyList>()
        .map_err(|_| PyValueError::new_err("forest state 'trees' must be a list"))?
        .iter()
        .map(|tree| {
            let tree = tree
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("forest state trees must be dicts"))?;
            read(tree)
        })
        .collect()
}

// Pickle memoizes by identity. Every tree should reuse the same field
// names so that a checkpoint only stores each string once.
macro_rules! tree_state {
    ($py:ident, $($key:literal => $value:expr),+ $(,)?) => {{
        let item = PyDict::new($py);
        $(item.set_item(pyo3::intern!($py, $key), $value)?;)+
        item
    }};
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner =
            rcf::RandomCutForest::new(n_trees, sample_size, shingle_size, warm_up, stream_seed)
                .map_err(value_error)?;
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
        self.inner.learn(&self.values).map_err(value_error)?;
        if names.is_some() {
            self.names = names;
        }
        Ok(())
    }

    /// The anomaly score of one event, without changing the forest.
    fn score_one(&mut self, x: &Bound<'_, PyDict>) -> PyResult<f64> {
        self.read(x)?;
        self.inner.score(&self.values).map_err(value_error)
    }

    /// Update the forest with one event's values in feature order.
    ///
    /// For callers that validate events themselves, as `aberrant` does.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// The anomaly score of one event's values in feature order.
    fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    /// The learned state in the portable layout that `aberrant`'s
    /// Python model reads and writes: plain ints, and arrays as
    /// little-endian `float64` or `int64` bytes.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let trees = PyList::empty(py);
        for tree in &state.trees {
            trees.append(tree_state!(py,
                "rng" => tree.rng,
                "cut_dim" => int_bytes(py, &tree.cut_dim)?,
                "cut" => float_bytes(py, &tree.cut)?,
                "size" => int_bytes(py, &tree.size)?,
                "low" => float_bytes(py, &tree.low)?,
                "high" => float_bytes(py, &tree.high)?,
                "leaves" => int_bytes(py, &tree.leaves)?,
            ))?;
        }
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item("history", float_bytes(py, &state.history)?)?;
        out.set_item("inserted", state.inserted)?;
        out.set_item("window", state.window)?;
        out.set_item("trees", trees)?;
        Ok(out)
    }

    /// Replace the learned state with one from `export_state` or from
    /// the Python model; the forest continues exactly where that one
    /// stopped.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let trees = read_trees(state, |tree| {
            Ok(rcf::TreeState {
                rng: required(tree, "rng")?.extract()?,
                cut_dim: ints(&required(tree, "cut_dim")?)?,
                cut: floats(&required(tree, "cut")?)?,
                size: counts(&required(tree, "size")?)?,
                low: floats(&required(tree, "low")?)?,
                high: floats(&required(tree, "high")?)?,
                leaves: counts(&required(tree, "leaves")?)?,
            })
        })?;
        let state = rcf::ForestState {
            dim: required(state, "dim")?.extract()?,
            history: floats(&required(state, "history")?)?,
            inserted: required(state, "inserted")?.extract()?,
            window: required(state, "window")?.extract()?,
            trees,
        };
        self.inner.import(&state).map_err(value_error)
    }

    /// Score and then learn each row of values in feature order; return
    /// the scores. Skips the dict handling, for benchmarks.
    fn score_learn_many(&mut self, rows: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        let mut scores = Vec::with_capacity(rows.len());
        for row in &rows {
            scores.push(self.inner.score(row).map_err(value_error)?);
            self.inner.learn(row).map_err(value_error)?;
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
        let seed = display_option(self.seed);
        format!(
            "RandomCutForest(n_trees={}, sample_size={}, shingle_size={}, warm_up={}, seed={seed})",
            self.inner.n_trees(),
            self.inner.sample_size(),
            self.inner.shingle_size(),
            self.inner.warm_up(),
        )
    }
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = mondrian::MondrianIsolationForest::new(
            n_trees,
            subspace_size,
            lifetime,
            stream_seed,
            window_size,
        )
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Update all trees with one event's values in feature order.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Compute anomaly score for one event's values in feature order.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    /// Export learned state in the portable layout shared with Python.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let trees = PyList::empty(py);
        for tree in &state.trees {
            trees.append(tree_state!(py,
                "rng" => tree.rng,
                "selected_indices" => int_bytes(py, &tree.selected_indices)?,
                "n_samples" => tree.n_samples,
                "split_feature" => int_bytes(py, &tree.split_feature)?,
                "split_threshold" => float_bytes(py, &tree.split_threshold)?,
                "split_time" => float_bytes(py, &tree.split_time)?,
                "count" => int_bytes(py, &tree.count)?,
                "min" => float_bytes(py, &tree.min)?,
                "max" => float_bytes(py, &tree.max)?,
            ))?;
        }
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item(pyo3::intern!(py, "rng"), state.rng)?;
        out.set_item(pyo3::intern!(py, "n_samples"), state.n_samples)?;
        out.set_item("window", float_bytes(py, &state.window)?)?;
        out.set_item("trees", trees)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let trees = read_trees(state, |tree| {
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
        })?;
        let state = mondrian::ForestState {
            dim: required(state, "dim")?.extract()?,
            rng: required(state, "rng")?.extract()?,
            n_samples: required(state, "n_samples")?.extract()?,
            window: floats(&required(state, "window")?)?,
            trees,
        };
        self.inner.import(&state).map_err(value_error)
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
        let seed = display_option(self.seed);
        let window = display_option(self.inner.window_size());
        format!(
            "MondrianIsolationForest(n_trees={}, subspace_size={}, lifetime={}, seed={seed}, window_size={window})",
            self.inner.n_trees(),
            self.inner.subspace_size(),
            self.inner.lifetime(),
        )
    }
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = online::OnlineIsolationForest::new(
            n_trees,
            max_leaf_samples,
            parsed_type,
            subsample,
            window_size,
            branching_factor,
            stream_seed,
        )
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Learn one event's values in feature order.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Score one event's values in feature order.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    /// Export learned state in the portable layout shared with Python.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let trees = PyList::empty(py);
        for tree in &state.trees {
            trees.append(tree_state!(py,
                "rng" => tree.rng,
                "data_size" => tree.data_size,
                "depth_limit_population" => tree.depth_limit_population,
                "next_node_index" => tree.next_node_index,
                "sample_membership" => PyBytes::new(py, &tree.sample_membership),
                "kind" => PyBytes::new(py, &tree.kind),
                "node_size" => int_bytes(py, &tree.node_size)?,
                "depth" => int_bytes(py, &tree.depth)?,
                "node_index" => int_bytes(py, &tree.node_index)?,
                "feature" => int_bytes(py, &tree.feature)?,
                "split_values" => float_bytes(py, &tree.split_values)?,
                "has_bounds" => PyBytes::new(py, &tree.has_bounds),
                "bounds_min" => float_bytes(py, &tree.bounds_min)?,
                "bounds_max" => float_bytes(py, &tree.bounds_max)?,
            ))?;
        }
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item(pyo3::intern!(py, "data_size"), state.data_size)?;
        out.set_item("normalization_factor", state.normalization_factor)?;
        out.set_item("window", float_bytes(py, &state.window)?)?;
        out.set_item("trees", trees)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let trees = read_trees(state, |tree| {
            Ok(online::TreeState {
                rng: required(tree, "rng")?.extract()?,
                data_size: required(tree, "data_size")?.extract()?,
                depth_limit_population: required(tree, "depth_limit_population")?.extract()?,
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
        })?;
        let state = online::ForestState {
            dim: required(state, "dim")?.extract()?,
            data_size: required(state, "data_size")?.extract()?,
            normalization_factor: required(state, "normalization_factor")?.extract()?,
            window: floats(&required(state, "window")?)?,
            trees,
        };
        self.inner.import(&state).map_err(value_error)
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
        let seed = display_option(self.seed);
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
        _ => value_error(error),
    }
}

fn optional<T>(
    state: &Bound<'_, PyDict>,
    key: &str,
    read: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    let item = required(state, key)?;
    (!item.is_none()).then(|| read(&item)).transpose()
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
        let stream_seed = resolve_seed(py, rng_seed.or(seed))?;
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
    fn learn_items(&mut self, items: Vec<(Bound<'_, pyo3::types::PyString>, f64)>) -> PyResult<()> {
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
        out.set_item("init_buffer", float_bytes(py, &exported.init_buffer)?)?;
        if let Some(s) = &exported.state {
            let inner = PyDict::new(py);
            inner.set_item("deltamax", float_bytes(py, &s.deltamax)?)?;
            inner.set_item("chain_dims", int_bytes(py, &s.chain_dims)?)?;
            inner.set_item("shift", float_bytes(py, &s.shift)?)?;
            inner.set_item("hash_coeffs_mod", int_bytes(py, &s.hash_coeffs_mod)?)?;
            inner.set_item("hash_offsets_mod", int_bytes(py, &s.hash_offsets_mod)?)?;
            for (key, data) in [
                ("current_points", &s.current_points),
                ("reference_points", &s.reference_points),
            ] {
                inner.set_item(key, data.as_ref().map(|v| float_bytes(py, v)).transpose()?)?;
            }
            for (key, data) in [
                ("cms_current", &s.cms_current),
                ("cms_reference", &s.cms_reference),
            ] {
                inner.set_item(key, data.as_ref().map(|v| int_bytes(py, v)).transpose()?)?;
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
                current_points: optional(s, "current_points", floats)?,
                reference_points: optional(s, "reference_points", floats)?,
                cms_current: optional(s, "cms_current", ints)?,
                cms_reference: optional(s, "cms_reference", ints)?,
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
        let seed = display_option(self.seed);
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = asd::ASDIsolationForest::new(
            n_trees,
            max_samples,
            resolved_window,
            resolved_interval,
            stream_seed,
        )
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Learn one event's values in feature order.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Score one event's values in feature order.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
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
        out.set_item("window", float_bytes(py, &state.window)?)?;
        out.set_item("node_feature", int_bytes(py, &state.node_feature)?)?;
        out.set_item("node_value", float_bytes(py, &state.node_value)?)?;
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
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
        format!(
            "ASDIsolationForest(n_trees={}, max_samples={}, window_size={}, retrain_interval={}, seed={seed})",
            self.inner.n_trees(),
            self.inner.max_samples(),
            self.inner.window_size(),
            self.inner.retrain_interval(),
        )
    }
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = halfspace::HalfSpaceTrees::new(n_trees, height, window_size, stream_seed)
            .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Learn one event's values in feature order.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Score one event's values in feature order.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    /// Attribute one event's score across features in schema order.
    fn attribute_values(&self, values: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.attribute(&values).map_err(value_error)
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
            float_bytes(py, &state.workspaces_lower)?,
        )?;
        out.set_item(
            "workspaces_upper",
            float_bytes(py, &state.workspaces_upper)?,
        )?;
        out.set_item("features", int_bytes(py, &state.features)?)?;
        out.set_item("thresholds", float_bytes(py, &state.thresholds)?)?;
        out.set_item("l_mass", int_bytes(py, &state.l_mass)?)?;
        out.set_item("r_mass", int_bytes(py, &state.r_mass)?)?;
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
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
        format!(
            "HalfSpaceTrees(n_trees={}, height={}, window_size={}, seed={seed})",
            self.inner.n_trees(),
            self.inner.height(),
            self.inner.window_size(),
        )
    }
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = rand_hist::RHF::new(n_trees, max_depth, window_size, stream_seed)
            .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Insert one event's values in feature order.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Score one event's values in feature order (caching preview).
    fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    /// Export learned state in the portable layout shared with Python.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let trees = PyList::empty(py);
        for ts in &state.trees {
            let nr = PyList::empty(py);
            for (words, a, b) in &ts.node_random {
                nr.append((words.clone(), *a, *b))?;
            }
            let nids = PyList::empty(py);
            for words in &ts.node_ids {
                nids.append(words.clone())?;
            }
            trees.append(tree_state!(py,
                "node_random" => nr,
                "is_branch" => PyBytes::new(py, &ts.is_branch),
                "depth" => int_bytes(py, &ts.depth)?,
                "node_ids" => nids,
                "split_feature" => int_bytes(py, &ts.split_feature)?,
                "split_value" => float_bytes(py, &ts.split_value)?,
                "moments" => float_bytes(py, &ts.moments)?,
                "leaf_sizes" => int_bytes(py, &ts.leaf_sizes)?,
                "leaf_points" => float_bytes(py, &ts.leaf_points)?,
            ))?;
        }
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item("root_seed", state.root_seed)?;
        out.set_item("forest_size", state.forest_size)?;
        out.set_item("initial_window", float_bytes(py, &state.initial_window)?)?;
        out.set_item("current_window", float_bytes(py, &state.current_window)?)?;
        out.set_item("trees", trees)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let trees = read_trees(state, |t| {
            let node_random: Vec<(Vec<u64>, f64, f64)> = required(t, "node_random")?.extract()?;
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
        })?;
        let exported = rand_hist::ForestState {
            dim: required(state, "dim")?.extract()?,
            root_seed: required(state, "root_seed")?.extract()?,
            forest_size: required(state, "forest_size")?.extract()?,
            initial_window: floats(&required(state, "initial_window")?)?,
            current_window: floats(&required(state, "current_window")?)?,
            trees,
        };
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
        format!(
            "RHF(n_trees={}, max_depth={}, window_size={}, seed={seed})",
            self.inner.n_trees(),
            self.inner.max_depth(),
            self.inner.window_size(),
        )
    }
}
