//! Distance-based detectors and their portable window state.

use crate::checkpoint::{float_bytes, floats, required};
use crate::rng::resolve_seed;
use crate::{display_option, value_error};
use aberrant_core::distance::{lof, nets, sdostream};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LocalOutlierFactor>()?;
    module.add_class::<CellNeighborhoodDetector>()?;
    module.add_class::<SdoStream>()
}

/// Rust port of `aberrant.model.distance.LocalOutlierFactor`.
#[pyclass(module = "aberrant_rs", name = "LocalOutlierFactor")]
struct LocalOutlierFactor {
    inner: lof::LocalOutlierFactor,
}

#[pymethods]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 converts Python sequences into owned vectors"
)]
impl LocalOutlierFactor {
    #[new]
    #[pyo3(signature = (*, k = 10, window_size = 1000, distance = "euclidean"))]
    fn new(k: usize, window_size: usize, distance: &str) -> PyResult<Self> {
        let metric = match distance {
            "euclidean" => lof::DistanceMetric::Euclidean,
            "manhattan" => lof::DistanceMetric::Manhattan,
            _ => {
                return Err(PyValueError::new_err(
                    "distance must be 'euclidean' or 'manhattan'",
                ));
            }
        };
        let inner = lof::LocalOutlierFactor::new(k, window_size, metric).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Add one event's values in feature order to the sliding window.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Compute the LOF score for one event's values without mutating state.
    fn score_values(&self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
    }

    fn score_with_ties(&self, values: Vec<f64>, argsort: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.inner.score_with_order(
            &values,
            value_error,
            Some(&|arrival| {
                argsort
                    .call1((float_bytes(argsort.py(), arrival)?,))?
                    .extract::<PyBuffer<usize>>()?
                    .to_vec(argsort.py())
            }),
        )
    }

    /// Export learned state in the portable layout shared with Python.
    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.inner.export();
        let out = PyDict::new(py);
        out.set_item("dim", state.dim)?;
        out.set_item("window", float_bytes(py, &state.window)?)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let exported = lof::LofState {
            dim: required(state, "dim")?.extract()?,
            window: floats(&required(state, "window")?)?,
        };
        self.inner.import(&exported).map_err(value_error)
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
        .map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Retain one validated observation and evict the oldest when full.
    fn learn_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.learn(&values).map_err(value_error)
    }

    /// Count exact neighbors within `radius`, returning `1 - min(count / k, 1)`.
    fn score_values(&mut self, values: Vec<f64>) -> PyResult<f64> {
        self.inner.score(&values).map_err(value_error)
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
        out.set_item("window", float_bytes(py, &state.window)?)?;
        Ok(out)
    }

    /// Replace learned state with one from `export_state` or Python.
    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let exported = nets::NetsState {
            dim: required(state, "dim")?.extract()?,
            samples_seen: required(state, "samples_seen")?.extract()?,
            window: floats(&required(state, "window")?)?,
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
        let stream_seed = resolve_seed(py, seed)?;
        let inner = sdostream::SDOStream::new(
            max_observers,
            time_scale,
            inactive_quantile,
            n_neighbors,
            metric,
            warm_up,
            stream_seed,
        )
        .map_err(value_error)?;
        Ok(Self { inner, seed })
    }

    /// Update model state with one validated observation and timestamp.
    fn learn_values(&mut self, values: Vec<f64>, current_time: f64) -> PyResult<()> {
        self.inner.learn(&values, current_time).map_err(value_error)
    }

    /// Compute anomaly score for one observation and timestamp without mutating state.
    fn score_values(&self, values: Vec<f64>, current_time: f64) -> PyResult<f64> {
        self.inner.score(&values, current_time).map_err(value_error)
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
        out.set_item("n_observers", state.n_observers)?;
        out.set_item("sample_index", state.sample_index)?;
        out.set_item("last_added_index", state.last_added_index)?;
        out.set_item("last_added_time", state.last_added_time)?;
        out.set_item("observers", float_bytes(py, &state.observers)?)?;
        out.set_item("observations", float_bytes(py, &state.observations)?)?;
        out.set_item("time_added", float_bytes(py, &state.time_added)?)?;
        out.set_item("time_touched", float_bytes(py, &state.time_touched)?)?;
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
        self.inner.import(&exported).map_err(value_error)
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
        let seed = display_option(self.seed);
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
