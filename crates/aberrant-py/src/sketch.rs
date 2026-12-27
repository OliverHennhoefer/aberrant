//! Sketch detectors and their retained score components.

use crate::checkpoint::{
    checked_ints, encode, float_bytes, floats, indices, int_bytes, ints, required,
};
use crate::rng::resolve_seed;
use crate::{display_option, value_error};
use aberrant_core::sketch::{loda, mstream, rshash};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Loda>()?;
    module.add_class::<MStream>()?;
    module.add_class::<RsHash>()
}

/// Rust port of `aberrant.model.sketch.LODA`.
#[pyclass(module = "aberrant_rs", name = "LODA")]
struct Loda {
    inner: loda::Loda,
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = loda::Loda::new(
            n_projections,
            n_bins,
            sparsity,
            warm_up,
            decay,
            pseudocount,
            stream_seed,
        )
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Update detector state with one validated observation.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Compute anomaly score for one observation without mutating state.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    fn bin_probabilities<'py>(
        &self,
        py: Python<'py>,
        values: Vec<f64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let probabilities = self.inner.bin_probabilities(&values).map_err(value_error)?;
        encode(py, probabilities.map(|p| Ok(p.to_le_bytes())))
    }

    /// Compute per-feature attribution shares above histogram entropy baseline.
    fn attribute_values(&self, values: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.attribute(&values).map_err(value_error)
    }

    /// Reset learned state and re-seed the internal generator.
    #[pyo3(signature = (seed = None))]
    fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
        let stream_seed = resolve_seed(py, seed.or(self.seed))?;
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
            float_bytes(py, &state.projection_matrix)?,
        )?;
        out.set_item("warmup_buffer", float_bytes(py, &state.warmup_buffer)?)?;
        out.set_item("bin_edges", float_bytes(py, &state.bin_edges)?)?;
        out.set_item("bin_counts", float_bytes(py, &state.bin_counts)?)?;
        out.set_item("bin_totals", float_bytes(py, &state.bin_totals)?)?;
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
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
        let sparsity = display_option(self.inner.sparsity());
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
    if let mstream::MStreamError::Projection(source) = error {
        return match source.downcast::<PyErr>() {
            Ok(original) => *original,
            Err(other) => value_error(other),
        };
    }
    value_error(error)
}

fn projection(row: &[f64], values: &[f64]) -> Result<f64, mstream::MStreamError> {
    Python::attach(|py| {
        py.import(pyo3::intern!(py, "numpy"))?
            .call_method1(
                pyo3::intern!(py, "einsum"),
                (pyo3::intern!(py, "i,i->"), row, values),
            )?
            .extract::<f64>()
    })
    .map_err(|error| mstream::MStreamError::Projection(error.into()))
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
        let stream_seed = resolve_seed(py, seed)?;
        let mut inner = mstream::MStream::new(n_hashes, sketch_width, alpha, stream_seed)
            .map_err(mstream_error)?;
        inner.resolve_cancellation_with(projection);
        Ok(Self { inner, seed })
    }

    /// Update sketches with one validated sample and rollover flag.
    #[pyo3(signature = (values, rollover, numeric_indices = None, categorical_indices = None, planes = None))]
    fn learn_values(
        &mut self,
        py: Python<'_>,
        values: Vec<f64>,
        rollover: bool,
        numeric_indices: Option<Vec<usize>>,
        categorical_indices: Option<Vec<usize>>,
        planes: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        self.inner
            .learn_with_planes(
                &values,
                rollover,
                numeric_indices.as_deref(),
                categorical_indices.as_deref(),
                planes.map(|p| p.to_vec(py)).transpose()?,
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
        let stream_seed = resolve_seed(py, seed.or(self.seed))?;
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
        out.set_item("numeric_indices", int_bytes(py, &state.numeric_indices)?)?;
        out.set_item(
            "categorical_indices",
            int_bytes(py, &state.categorical_indices)?,
        )?;
        out.set_item("numeric_min", float_bytes(py, &state.numeric_min)?)?;
        out.set_item("numeric_max", float_bytes(py, &state.numeric_max)?)?;
        out.set_item("numeric_current", float_bytes(py, &state.numeric_current)?)?;
        out.set_item("numeric_total", float_bytes(py, &state.numeric_total)?)?;
        out.set_item("cat_hash_a", int_bytes(py, &state.cat_hash_a)?)?;
        out.set_item("cat_hash_b", int_bytes(py, &state.cat_hash_b)?)?;
        out.set_item("cat_current", float_bytes(py, &state.cat_current)?)?;
        out.set_item("cat_total", float_bytes(py, &state.cat_total)?)?;
        out.set_item("rec_planes", float_bytes(py, &state.rec_planes)?)?;
        out.set_item("rec_cat_weights", int_bytes(py, &state.rec_cat_weights)?)?;
        out.set_item("rec_current", float_bytes(py, &state.rec_current)?)?;
        out.set_item("rec_total", float_bytes(py, &state.rec_total)?)?;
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
        let seed = display_option(self.seed);
        format!(
            "MStream(n_hashes={}, sketch_width={}, alpha={}, seed={seed})",
            self.inner.n_hashes(),
            self.inner.sketch_width(),
            self.inner.alpha(),
        )
    }
}

/// Rust port of `aberrant.model.sketch.RSHash`.
#[pyclass(module = "aberrant_rs", name = "RSHash")]
struct RsHash {
    inner: rshash::RSHash,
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
        let stream_seed = resolve_seed(py, seed)?;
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
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Update detector state with one sample and precomputed fading factor.
    fn learn_values(&mut self, values: Vec<f64>, decay_factor: f64) -> PyResult<()> {
        self.inner.learn(&values, decay_factor).map_err(value_error)
    }

    /// Compute anomaly score for one sample and precomputed fading factor.
    fn score_values(&mut self, values: Vec<f64>, decay_factor: f64) -> PyResult<f64> {
        self.inner.score(&values, decay_factor).map_err(value_error)
    }

    fn occupancies<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
        decay_factor: f64,
    ) -> PyResult<(f64, Bound<'py, PyBytes>)> {
        let (mass, count) = self
            .inner
            .occupancies(&values, decay_factor)
            .map_err(value_error)?;
        Ok((mass, encode(py, count.map(|n| Ok(n.to_le_bytes())))?))
    }

    /// Reset learned state and re-seed the internal generator.
    #[pyo3(signature = (seed = None))]
    fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<()> {
        let stream_seed = resolve_seed(py, seed.or(self.seed))?;
        self.inner.reset(stream_seed);
        Ok(())
    }

    /// Export learned state in the portable layout shared with Python.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item("resolved_subspace_size", state.resolved_subspace_size)?;
        out.set_item("rng", state.rng)?;
        out.set_item("subspace_indices", int_bytes(py, &state.subspace_indices)?)?;
        out.set_item("subspace_shifts", float_bytes(py, &state.subspace_shifts)?)?;
        out.set_item("hash_a", int_bytes(py, &state.hash_a)?)?;
        out.set_item("hash_b", int_bytes(py, &state.hash_b)?)?;
        out.set_item("counts", float_bytes(py, &state.counts)?)?;
        out.set_item("mean", float_bytes(py, &state.mean)?)?;
        out.set_item("m2", float_bytes(py, &state.m2)?)?;
        out.set_item("n_stats", state.n_stats)?;
        out.set_item("samples_seen", state.samples_seen)?;
        out.set_item("mass", state.mass)?;
        out.set_item("scale", state.scale)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let subspace_indices = checked_ints(
            &required(state, "subspace_indices")?,
            "Invalid RSHash state: subspace index out of range",
        )?;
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
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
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
