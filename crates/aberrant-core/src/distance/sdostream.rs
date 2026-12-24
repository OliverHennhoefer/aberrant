//! Streaming Density Observer (`SDOStream`) anomaly detector.
//!
//! Port of `aberrant.model.distance.sdostream.SDOStream`. Uses the same
//! PCG64-DXSM `Rng`, direct Euclidean squaring, `NumPy`-compatible reduction
//! order, and deterministic tie-breaking so Python and Rust agree bit-for-bit.

use crate::distance::sum_like_numpy;
use crate::rng::Rng;
use std::fmt;

/// Distance metric supported by [`SDOStream`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SdoMetric {
    /// Euclidean (L2) distance using direct squaring.
    Euclidean,
    /// Manhattan (L1) distance.
    Manhattan,
    /// Chebyshev (L-infinity) distance.
    Chebyshev,
    /// Minkowski (Lp) distance with positive exponent `p`.
    Minkowski(f64),
}

/// Errors returned by [`SDOStream`] construction, ingestion, scoring, or state import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdoError {
    /// Invalid hyperparameter passed to [`SDOStream::new`].
    InvalidParam(&'static str),
    /// Empty feature vector passed to learn or score.
    Empty,
    /// Feature vector length differs from the committed schema width.
    Dimension {
        /// Width established on the first learned event.
        expected: usize,
        /// Width of the rejected event.
        got: usize,
    },
    /// Non-finite feature value or timestamp encountered.
    NotFinite,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
}

impl fmt::Display for SdoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values and timestamps must be finite"),
            Self::InvalidState(msg) => write!(f, "Invalid SDOStream state: {msg}"),
        }
    }
}

impl std::error::Error for SdoError {}

/// Portable snapshot of an [`SDOStream`] detector.
#[derive(Debug, Clone, PartialEq)]
pub struct SdoState {
    /// Feature dimension once established, or `None` before any learning.
    pub dim: Option<usize>,
    /// PCG64-DXSM `(state, inc)` tuple.
    pub rng: (u128, u128),
    /// Number of active observer slots populated (`<= max_observers`).
    pub n_observers: usize,
    /// Number of learned samples processed so far.
    pub sample_index: usize,
    /// Sample index at which the most recent observer was added (`-1` if none).
    pub last_added_index: i64,
    /// Timestamp at which the most recent observer was added.
    pub last_added_time: f64,
    /// Flat row-major observer coordinates (`n_observers * dim`).
    pub observers: Vec<f64>,
    /// Lazy-decayed observation counts for the `n_observers` populated slots.
    pub observations: Vec<f64>,
    /// Timestamps at which each observer was inserted.
    pub time_added: Vec<f64>,
    /// Timestamps at which each observer was last touched.
    pub time_touched: Vec<f64>,
}

/// Streaming Density Observer (`SDOStream`) detector.
#[derive(Clone, Debug)]
pub struct SDOStream {
    max_observers: usize,
    time_scale: f64,
    inactive_quantile: f64,
    n_neighbors: usize,
    distance: SdoMetric,
    warm_up: usize,
    fading: f64,
    ln_fading: f64,
    sampling_prefactor: f64,

    rng: Rng,
    dim: Option<usize>,
    observers: Vec<f64>,
    observations: Vec<f64>,
    time_added: Vec<f64>,
    time_touched: Vec<f64>,
    n_observers: usize,
    sample_index: usize,
    last_added_index: i64,
    last_added_time: f64,
}

impl SDOStream {
    /// Construct a new `SDOStream` detector.
    ///
    /// # Errors
    ///
    /// Returns [`SdoError::InvalidParam`] when hyperparameters are out of range.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Python SDOStream hyperparameters directly"
    )]
    pub fn new(
        max_observers: usize,
        time_scale: f64,
        inactive_quantile: f64,
        n_neighbors: usize,
        distance: SdoMetric,
        warm_up: Option<usize>,
        seed: u64,
    ) -> Result<Self, SdoError> {
        if max_observers == 0 {
            return Err(SdoError::InvalidParam(
                "max_observers must be a positive integer",
            ));
        }
        if n_neighbors == 0 {
            return Err(SdoError::InvalidParam(
                "n_neighbors must be a positive integer",
            ));
        }
        if !time_scale.is_finite() || time_scale <= 0.0 {
            return Err(SdoError::InvalidParam("time_scale must be positive"));
        }
        if !inactive_quantile.is_finite() || !(0.0..1.0).contains(&inactive_quantile) {
            return Err(SdoError::InvalidParam(
                "inactive_quantile must be in [0, 1)",
            ));
        }
        if n_neighbors > max_observers {
            return Err(SdoError::InvalidParam(
                "n_neighbors must be less than or equal to max_observers",
            ));
        }
        if let SdoMetric::Minkowski(p) = distance {
            if !p.is_finite() || p <= 0.0 {
                return Err(SdoError::InvalidParam(
                    "minkowski_p must be positive when distance='minkowski'",
                ));
            }
        }
        let resolved_warm_up = match warm_up {
            None => max_observers.min(n_neighbors.max(2)),
            Some(0) => return Err(SdoError::InvalidParam("warm_up must be positive")),
            Some(w) if w > max_observers => {
                return Err(SdoError::InvalidParam(
                    "warm_up must be less than or equal to max_observers",
                ));
            }
            Some(w) => max_observers.min(w.max(2)),
        };

        let fading = (-1.0 / time_scale).exp();
        let ln_fading = fading.ln();
        let max_obs_f = max_observers as f64;
        let sampling_prefactor = (max_obs_f * max_obs_f) / ((n_neighbors as f64) * time_scale);

        Ok(Self {
            max_observers,
            time_scale,
            inactive_quantile,
            n_neighbors,
            distance,
            warm_up: resolved_warm_up,
            fading,
            ln_fading,
            sampling_prefactor,
            rng: Rng::new(seed),
            dim: None,
            observers: Vec::new(),
            observations: Vec::new(),
            time_added: Vec::new(),
            time_touched: Vec::new(),
            n_observers: 0,
            sample_index: 0,
            last_added_index: -1,
            last_added_time: 0.0,
        })
    }

    /// Configured `max_observers`.
    #[must_use]
    pub const fn max_observers(&self) -> usize {
        self.max_observers
    }

    /// Configured `time_scale`.
    #[must_use]
    pub const fn time_scale(&self) -> f64 {
        self.time_scale
    }

    /// Configured `inactive_quantile`.
    #[must_use]
    pub const fn inactive_quantile(&self) -> f64 {
        self.inactive_quantile
    }

    /// Configured `n_neighbors`.
    #[must_use]
    pub const fn n_neighbors(&self) -> usize {
        self.n_neighbors
    }

    /// Configured distance metric.
    #[must_use]
    pub const fn distance(&self) -> SdoMetric {
        self.distance
    }

    /// Resolved `warm_up`.
    #[must_use]
    pub const fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Number of observers currently maintained.
    #[must_use]
    pub const fn n_observers(&self) -> usize {
        self.n_observers
    }

    /// Whether enough observers exist to produce non-zero scores.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.n_observers >= self.warm_up.max(self.n_neighbors)
    }

    /// `(ready, observed, required)` matching `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let required = self.warm_up.max(self.n_neighbors);
        (self.n_observers >= required, self.n_observers, required)
    }

    /// Reset all learned state and re-seed the internal RNG.
    pub fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.dim = None;
        self.observers.clear();
        self.observations.clear();
        self.time_added.clear();
        self.time_touched.clear();
        self.n_observers = 0;
        self.sample_index = 0;
        self.last_added_index = -1;
        self.last_added_time = 0.0;
    }

    fn validate_inputs(&self, values: &[f64], current_time: f64) -> Result<(), SdoError> {
        if values.is_empty() {
            return Err(SdoError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(SdoError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !current_time.is_finite() || !values.iter().all(|v| v.is_finite()) {
            return Err(SdoError::NotFinite);
        }
        Ok(())
    }

    fn ensure_arrays(&mut self, dim: usize) {
        if self.dim.is_some() {
            return;
        }
        self.dim = Some(dim);
        self.observers = vec![0.0; self.max_observers * dim];
        self.observations = vec![0.0; self.max_observers];
        self.time_added = vec![0.0; self.max_observers];
        self.time_touched = vec![0.0; self.max_observers];
    }

    #[inline]
    fn decay_factor(&self, delta: f64) -> f64 {
        if delta == 0.0 {
            1.0
        } else if self.fading == 0.0 {
            0.0
        } else {
            (delta * self.ln_fading).exp()
        }
    }

    fn distance_to(&self, obs: &[f64], query: &[f64], scratch: &mut [f64]) -> f64 {
        let dim = query.len();
        match self.distance {
            SdoMetric::Euclidean => {
                if dim < 8 {
                    let mut total = 0.0f64;
                    for i in 0..dim {
                        let d = obs[i] - query[i];
                        total += d * d;
                    }
                    total.sqrt()
                } else {
                    for i in 0..dim {
                        let d = obs[i] - query[i];
                        scratch[i] = d * d;
                    }
                    sum_like_numpy(scratch).sqrt()
                }
            }
            SdoMetric::Manhattan => {
                if dim < 8 {
                    let mut total = 0.0f64;
                    for i in 0..dim {
                        total += (obs[i] - query[i]).abs();
                    }
                    total
                } else {
                    for i in 0..dim {
                        scratch[i] = (obs[i] - query[i]).abs();
                    }
                    sum_like_numpy(scratch)
                }
            }
            SdoMetric::Chebyshev => {
                let mut best = 0.0f64;
                for i in 0..dim {
                    let a = (obs[i] - query[i]).abs();
                    if a > best || a.is_nan() {
                        best = a;
                    }
                }
                best
            }
            SdoMetric::Minkowski(p) => {
                if dim < 8 {
                    let mut total = 0.0f64;
                    for i in 0..dim {
                        total += (obs[i] - query[i]).abs().powf(p);
                    }
                    total.powf(1.0 / p)
                } else {
                    for i in 0..dim {
                        scratch[i] = (obs[i] - query[i]).abs().powf(p);
                    }
                    sum_like_numpy(scratch).powf(1.0 / p)
                }
            }
        }
    }

    /// Return the `count` smallest indices in deterministic ascending `(value, index)` order.
    fn nearest_indices(values: &[f64], count: usize) -> Vec<usize> {
        let n = values.len();
        if n == 0 || count == 0 {
            return Vec::new();
        }
        if count >= n {
            return (0..n).collect();
        }
        let mut pairs: Vec<(f64, usize)> = values
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        pairs.select_nth_unstable_by(count - 1, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        pairs.truncate(count);
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pairs.into_iter().map(|(_, idx)| idx).collect()
    }

    fn active_indices(&self, current_time: f64) -> Vec<usize> {
        let n = self.n_observers;
        if n == 0 {
            return Vec::new();
        }
        let quantile_count = ((1.0 - self.inactive_quantile) * (n as f64)) as usize;
        let active_count = self.n_neighbors.max(quantile_count).min(n);
        if active_count >= n {
            return (0..n).collect();
        }
        let mut pairs: Vec<(f64, usize)> = (0..n)
            .map(|i| {
                let d =
                    self.observations[i] * self.decay_factor(current_time - self.time_touched[i]);
                (d, i)
            })
            .collect();
        let threshold = n - active_count;
        pairs.select_nth_unstable_by(threshold, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        pairs[threshold..].iter().map(|&(_, idx)| idx).collect()
    }

    fn replace_observer(&mut self, index: usize, values: &[f64], current_time: f64) {
        let dim = values.len();
        self.observers[index * dim..(index + 1) * dim].copy_from_slice(values);
        self.observations[index] = 1.0;
        self.time_added[index] = current_time;
        self.time_touched[index] = current_time;
    }

    fn choose_replacement_index(&self, current_time: f64, decayed: &[f64]) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = f64::INFINITY;
        for (i, &dec) in decayed.iter().enumerate() {
            let reachable = 1.0 - self.decay_factor(current_time - self.time_added[i]);
            let norm = if reachable > 0.0 {
                dec / reachable
            } else {
                f64::INFINITY
            };
            if norm < best_val {
                best_val = norm;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Update model state with one validated sample and finite timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`SdoError`] if `values` is empty, non-finite, or mismatched in
    /// width, or if `current_time` is non-finite.
    pub fn learn(&mut self, values: &[f64], current_time: f64) -> Result<(), SdoError> {
        self.validate_inputs(values, current_time)?;
        let dim = values.len();
        self.ensure_arrays(dim);

        if self.n_observers == 0 {
            self.replace_observer(0, values, current_time);
            self.n_observers = 1;
            self.last_added_index = self.sample_index as i64;
            self.last_added_time = current_time;
            self.sample_index += 1;
            return Ok(());
        }

        let n = self.n_observers;
        let current_index = self.sample_index as i64;
        let mut scratch = if dim >= 8 { vec![0.0; dim] } else { Vec::new() };
        let mut distances = Vec::with_capacity(n);
        for i in 0..n {
            let obs = &self.observers[i * dim..(i + 1) * dim];
            distances.push(self.distance_to(obs, values, &mut scratch));
        }

        let nn_count = self.n_neighbors.min(n);
        let nn_idx = Self::nearest_indices(&distances, nn_count);

        for &idx in &nn_idx {
            let delta = current_time - self.time_touched[idx];
            self.observations[idx] = self.observations[idx] * self.decay_factor(delta) + 1.0;
            self.time_touched[idx] = current_time;
        }

        let decayed: Vec<f64> = (0..n)
            .map(|i| self.observations[i] * self.decay_factor(current_time - self.time_touched[i]))
            .collect();
        let obs_sum = sum_like_numpy(&decayed);
        let nn_obs: Vec<f64> = nn_idx.iter().map(|&idx| self.observations[idx]).collect();
        let nn_obs_sum = sum_like_numpy(&nn_obs);

        let lhs = self.rng.random() * obs_sum * ((current_index - self.last_added_index) as f64);
        let rhs = self.sampling_prefactor * nn_obs_sum * (current_time - self.last_added_time);

        if lhs < rhs {
            if self.n_observers < self.max_observers {
                let slot = self.n_observers;
                self.replace_observer(slot, values, current_time);
                self.n_observers += 1;
            } else {
                let replace_idx = self.choose_replacement_index(current_time, &decayed);
                self.replace_observer(replace_idx, values, current_time);
            }
            self.last_added_index = current_index;
            self.last_added_time = current_time;
        }

        self.sample_index += 1;
        Ok(())
    }

    /// Compute the anomaly score for one sample without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`SdoError`] if `values` is empty, non-finite, or mismatched in
    /// width, or if `current_time` is non-finite.
    pub fn score(&self, values: &[f64], current_time: f64) -> Result<f64, SdoError> {
        self.validate_inputs(values, current_time)?;
        if self.n_observers < self.warm_up || self.dim.is_none() {
            return Ok(0.0);
        }
        let dim = values.len();
        let active_idx = self.active_indices(current_time);
        if active_idx.len() < self.n_neighbors {
            return Ok(0.0);
        }

        let mut scratch = if dim >= 8 { vec![0.0; dim] } else { Vec::new() };
        let mut distances = Vec::with_capacity(active_idx.len());
        for &idx in &active_idx {
            let obs = &self.observers[idx * dim..(idx + 1) * dim];
            distances.push(self.distance_to(obs, values, &mut scratch));
        }

        let k = self.n_neighbors;
        if distances.len() > k {
            distances.select_nth_unstable_by(k - 1, f64::total_cmp);
            distances.truncate(k);
        }
        distances.sort_by(f64::total_cmp);
        let median = if k % 2 == 1 {
            distances[k / 2]
        } else {
            #[allow(
                clippy::manual_midpoint,
                reason = "matches NumPy median (a + b) / 2.0 and MSRV 1.85"
            )]
            {
                0.5 * (distances[k / 2 - 1] + distances[k / 2])
            }
        };
        Ok(if median > 0.0 { median } else { 0.0 })
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> SdoState {
        let Some(dim) = self.dim else {
            return SdoState {
                dim: None,
                rng: self.rng.state(),
                n_observers: 0,
                sample_index: self.sample_index,
                last_added_index: self.last_added_index,
                last_added_time: self.last_added_time,
                observers: Vec::new(),
                observations: Vec::new(),
                time_added: Vec::new(),
                time_touched: Vec::new(),
            };
        };
        let n = self.n_observers;
        SdoState {
            dim: Some(dim),
            rng: self.rng.state(),
            n_observers: n,
            sample_index: self.sample_index,
            last_added_index: self.last_added_index,
            last_added_time: self.last_added_time,
            observers: self.observers[..n * dim].to_vec(),
            observations: self.observations[..n].to_vec(),
            time_added: self.time_added[..n].to_vec(),
            time_touched: self.time_touched[..n].to_vec(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`SdoError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &SdoState) -> Result<(), SdoError> {
        let invalid = SdoError::InvalidState;
        if state.n_observers > self.max_observers {
            return Err(invalid("n_observers exceeds max_observers"));
        }
        if !state.last_added_time.is_finite() {
            return Err(invalid("last_added_time must be finite"));
        }
        if state.last_added_index < -1 {
            return Err(invalid("last_added_index must be >= -1"));
        }

        match state.dim {
            None => {
                if state.n_observers != 0
                    || !state.observers.is_empty()
                    || !state.observations.is_empty()
                    || !state.time_added.is_empty()
                    || !state.time_touched.is_empty()
                {
                    return Err(invalid("uninitialized SDOStream cannot hold observers"));
                }
                self.dim = None;
                self.observers.clear();
                self.observations.clear();
                self.time_added.clear();
                self.time_touched.clear();
                self.n_observers = 0;
            }
            Some(d) => {
                let n = state.n_observers;
                if d == 0
                    || state.observers.len() != n * d
                    || state.observations.len() != n
                    || state.time_added.len() != n
                    || state.time_touched.len() != n
                {
                    return Err(invalid("observer array lengths mismatch"));
                }
                if !state.observers.iter().all(|v| v.is_finite())
                    || !state
                        .observations
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.0)
                    || !state.time_added.iter().all(|v| v.is_finite())
                    || !state.time_touched.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("observer arrays must hold finite valid values"));
                }
                self.dim = Some(d);
                self.observers = vec![0.0; self.max_observers * d];
                self.observers[..n * d].copy_from_slice(&state.observers);
                self.observations = vec![0.0; self.max_observers];
                self.observations[..n].copy_from_slice(&state.observations);
                self.time_added = vec![0.0; self.max_observers];
                self.time_added[..n].copy_from_slice(&state.time_added);
                self.time_touched = vec![0.0; self.max_observers];
                self.time_touched[..n].copy_from_slice(&state.time_touched);
                self.n_observers = n;
            }
        }

        self.rng.set_state(state.rng.0, state.rng.1);
        self.sample_index = state.sample_index;
        self.last_added_index = state.last_added_index;
        self.last_added_time = state.last_added_time;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(31);
        let mut original =
            SDOStream::new(16, 32.0, 0.3, 4, SdoMetric::Euclidean, Some(4), 42).unwrap();
        for i in 0..80 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            original.learn(&p, i as f64).unwrap();
        }
        let snapshot = original.export();
        let mut restored =
            SDOStream::new(16, 32.0, 0.3, 4, SdoMetric::Euclidean, Some(4), 999).unwrap();
        restored.import(&snapshot).unwrap();

        for i in 80..120 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            assert_eq!(
                original.score(&p, i as f64).unwrap(),
                restored.score(&p, i as f64).unwrap()
            );
            original.learn(&p, i as f64).unwrap();
            restored.learn(&p, i as f64).unwrap();
        }
    }

    #[test]
    fn all_metrics_work_and_inconsistent_state_rejected() {
        for metric in [
            SdoMetric::Euclidean,
            SdoMetric::Manhattan,
            SdoMetric::Chebyshev,
            SdoMetric::Minkowski(3.0),
        ] {
            let mut m = SDOStream::new(12, 16.0, 0.25, 3, metric, Some(3), 7).unwrap();
            for i in 0..40 {
                let p = [(i % 5) as f64 * 0.2, (i % 3) as f64 * 0.3];
                let s = m.score(&p, i as f64).unwrap();
                assert!(s >= 0.0 && s.is_finite());
                m.learn(&p, i as f64).unwrap();
            }
            assert!(m.n_observers() > 0);
        }

        let mut det = SDOStream::new(4, 10.0, 0.3, 2, SdoMetric::Euclidean, Some(2), 1).unwrap();
        let bad = SdoState {
            dim: Some(2),
            rng: (1, 1),
            n_observers: 5, // > max_observers 4
            sample_index: 5,
            last_added_index: 4,
            last_added_time: 4.0,
            observers: vec![0.0; 10],
            observations: vec![1.0; 5],
            time_added: vec![0.0; 5],
            time_touched: vec![0.0; 5],
        };
        assert!(det.import(&bad).is_err());
        assert_eq!(det.n_observers(), 0);
    }
}
