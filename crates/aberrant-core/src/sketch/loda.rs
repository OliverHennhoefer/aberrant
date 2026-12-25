//! Bounded streaming LODA anomaly detector.
//!
//! Port of `aberrant.model.sketch.loda.LODA`. Uses sparse `+/- 1 / sqrt(k)`
//! random projections drawn from `crate::rng::Rng`, fixed warm-up equal-width
//! histograms, optional multiplicative count decay, and additive per-feature
//! attribution matching Python.

use crate::distance::array_sum;
use crate::rng::Rng;
use std::fmt;

const CONSTANT_RANGE: f64 = 1e-12;

/// Errors returned by [`Loda`] construction, ingestion, scoring, or import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodaError {
    /// Invalid hyperparameter passed to [`Loda::new`].
    InvalidParam(&'static str),
    /// Empty feature vector passed to learn, score, or attribute.
    Empty,
    /// Feature vector length differs from the committed schema width.
    Dimension {
        /// Width established on the first learned event.
        expected: usize,
        /// Width of the rejected event.
        got: usize,
    },
    /// Non-finite feature value encountered.
    NotFinite,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
}

impl fmt::Display for LodaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(msg) => write!(f, "Invalid LODA state: {msg}"),
        }
    }
}

impl std::error::Error for LodaError {}

/// Portable snapshot of a [`Loda`] detector shared with Python.
#[derive(Debug, Clone, PartialEq)]
pub struct LodaState {
    /// Feature dimension once established, or `None` before any learning.
    pub dim: Option<usize>,
    /// PCG64-DXSM `(state, inc)` tuple.
    pub rng: (u128, u128),
    /// Whether warm-up histograms have been fitted.
    pub ready: bool,
    /// Total number of learned samples processed so far.
    pub samples_seen: usize,
    /// Dense row-major projection matrix (`n_projections * dim`), or empty before init.
    pub projection_matrix: Vec<f64>,
    /// Projected warm-up rows (`len * n_projections`), empty once ready.
    pub warmup_buffer: Vec<f64>,
    /// Per-projection bin edges (`n_projections * (n_bins + 1)`), empty before ready.
    pub bin_edges: Vec<f64>,
    /// Per-projection bin counts (`n_projections * n_bins`), empty before ready.
    pub bin_counts: Vec<f64>,
    /// Per-projection total counts (`n_projections`), empty before ready.
    pub bin_totals: Vec<f64>,
}

/// Sparse representation of one projection row (active `(feature, weight)` pairs
/// sorted by ascending feature index for deterministic summation order).
#[derive(Clone, Debug)]
struct SparseRow {
    entries: Vec<(usize, f64)>,
}

/// Bounded streaming adaptation of LODA.
#[derive(Clone, Debug)]
pub struct Loda {
    n_projections: usize,
    n_bins: usize,
    sparsity: Option<f64>,
    warm_up: usize,
    decay: f64,
    pseudocount: f64,

    rng: Rng,
    dim: Option<usize>,
    /// Dense projection matrix `(n_projections, dim)` for exact export.
    projection_matrix: Vec<f64>,
    /// Sparse non-zero entries per projection for fast O(sqrt(d)) projection.
    sparse_rows: Vec<SparseRow>,
    /// Warm-up projected samples stored row-major (`rows * n_projections`).
    warmup_buffer: Vec<f64>,
    /// Bin edges `(n_projections, n_bins + 1)`.
    bin_edges: Vec<f64>,
    /// Interior bin edges `(n_projections, n_bins - 1)` for O(log `n_bins`) lookup.
    inner_edges: Vec<f64>,
    /// Bin counts `(n_projections, n_bins)`.
    bin_counts: Vec<f64>,
    /// Bin totals `(n_projections,)`.
    bin_totals: Vec<f64>,
    ready: bool,
    samples_seen: usize,
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "shares the fallible vector logarithm interface with the host"
)]
fn scalar_log<E>(xs: &mut [f64]) -> Result<(), E> {
    for x in xs {
        *x = x.ln();
    }
    Ok(())
}

impl Loda {
    /// Construct a new LODA detector.
    ///
    /// # Errors
    ///
    /// Returns [`LodaError::InvalidParam`] when hyperparameters are out of range.
    pub fn new(
        n_projections: usize,
        n_bins: usize,
        sparsity: Option<f64>,
        warm_up: usize,
        decay: f64,
        pseudocount: f64,
        seed: u64,
    ) -> Result<Self, LodaError> {
        if n_projections == 0 {
            return Err(LodaError::InvalidParam(
                "n_projections must be a positive integer",
            ));
        }
        if n_bins < 2 {
            return Err(LodaError::InvalidParam(
                "n_bins must be an integer greater than 1",
            ));
        }
        if let Some(s) = sparsity {
            if !(s.is_finite() && s > 0.0 && s <= 1.0) {
                return Err(LodaError::InvalidParam(
                    "sparsity must be in (0, 1] or None",
                ));
            }
        }
        if warm_up == 0 {
            return Err(LodaError::InvalidParam(
                "warm_up must be a positive integer",
            ));
        }
        if !(decay.is_finite() && decay > 0.0 && decay <= 1.0) {
            return Err(LodaError::InvalidParam("decay must be in (0, 1]"));
        }
        if !pseudocount.is_finite() || pseudocount <= 0.0 {
            return Err(LodaError::InvalidParam("pseudocount must be positive"));
        }

        Ok(Self {
            n_projections,
            n_bins,
            sparsity,
            warm_up,
            decay,
            pseudocount,
            rng: Rng::new(seed),
            dim: None,
            projection_matrix: Vec::new(),
            sparse_rows: Vec::new(),
            warmup_buffer: Vec::new(),
            bin_edges: Vec::new(),
            inner_edges: Vec::new(),
            bin_counts: Vec::new(),
            bin_totals: Vec::new(),
            ready: false,
            samples_seen: 0,
        })
    }

    /// Configured `n_projections`.
    #[must_use]
    pub const fn n_projections(&self) -> usize {
        self.n_projections
    }

    /// Configured `n_bins`.
    #[must_use]
    pub const fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// Configured `sparsity`.
    #[must_use]
    pub const fn sparsity(&self) -> Option<f64> {
        self.sparsity
    }

    /// Configured `warm_up`.
    #[must_use]
    pub const fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Configured `decay`.
    #[must_use]
    pub const fn decay(&self) -> f64 {
        self.decay
    }

    /// Configured `pseudocount`.
    #[must_use]
    pub const fn pseudocount(&self) -> f64 {
        self.pseudocount
    }

    /// Number of samples processed via [`Self::learn`].
    #[must_use]
    pub const fn n_samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Whether warm-up histograms are fitted and ready for scoring.
    #[must_use]
    pub const fn ready(&self) -> bool {
        self.ready
    }

    /// `(ready, observed, required)` matching `Readiness`.
    #[must_use]
    pub const fn readiness(&self) -> (bool, usize, usize) {
        (self.ready, self.samples_seen, self.warm_up)
    }

    /// Reset all learned state and re-seed the internal RNG.
    pub fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.dim = None;
        self.projection_matrix.clear();
        self.sparse_rows.clear();
        self.warmup_buffer.clear();
        self.bin_edges.clear();
        self.inner_edges.clear();
        self.bin_counts.clear();
        self.bin_totals.clear();
        self.ready = false;
        self.samples_seen = 0;
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), LodaError> {
        if values.is_empty() {
            return Err(LodaError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(LodaError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(LodaError::NotFinite);
        }
        Ok(())
    }

    fn rebuild_sparse_rows(&mut self, dim: usize) {
        self.sparse_rows.clear();
        self.sparse_rows.reserve(self.n_projections);
        for p in 0..self.n_projections {
            let row = &self.projection_matrix[p * dim..(p + 1) * dim];
            let mut entries = Vec::new();
            for (feat, &w) in row.iter().enumerate() {
                if w != 0.0 {
                    entries.push((feat, w));
                }
            }
            self.sparse_rows.push(SparseRow { entries });
        }
    }

    fn rebuild_inner_edges(&mut self) {
        let n_inner = self.n_bins - 1;
        let stride = self.n_bins + 1;
        self.inner_edges.clear();
        self.inner_edges.reserve(self.n_projections * n_inner);
        for p in 0..self.n_projections {
            let row = &self.bin_edges[p * stride..(p + 1) * stride];
            self.inner_edges.extend_from_slice(&row[1..self.n_bins]);
        }
    }

    fn initialize_projection_matrix(&mut self, dim: usize) {
        if self.dim.is_some() {
            return;
        }
        self.dim = Some(dim);
        let density = self
            .sparsity
            .unwrap_or_else(|| (1.0 / (dim as f64).sqrt()).min(1.0));
        let active_features = ((density * (dim as f64)).round_ties_even() as usize).max(1);
        let scale = 1.0 / (active_features as f64).sqrt();

        self.projection_matrix = vec![0.0; self.n_projections * dim];
        for p in 0..self.n_projections {
            let indices = self.rng.sample(dim as u64, active_features);
            let row = &mut self.projection_matrix[p * dim..(p + 1) * dim];
            for idx in indices {
                let sign = if self.rng.below(2) == 0 { -1.0 } else { 1.0 };
                row[idx as usize] = sign * scale;
            }
        }
        self.rebuild_sparse_rows(dim);
    }

    #[inline]
    fn project_into(&self, values: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.reserve(self.n_projections);
        for row in &self.sparse_rows {
            let mut acc = 0.0f64;
            for &(feat, weight) in &row.entries {
                acc += weight * values[feat];
            }
            out.push(acc);
        }
    }

    #[inline]
    fn bin_index(&self, projection: usize, value: f64) -> usize {
        let n_inner = self.n_bins - 1;
        let inner = &self.inner_edges[projection * n_inner..(projection + 1) * n_inner];
        inner.partition_point(|&edge| edge <= value)
    }

    fn fit_histograms_from_buffer(&mut self) {
        let n_rows = self.warmup_buffer.len() / self.n_projections;
        if n_rows < self.warm_up {
            return;
        }
        let np = self.n_projections;
        let nb = self.n_bins;

        let mut mins = vec![f64::INFINITY; np];
        let mut maxs = vec![f64::NEG_INFINITY; np];
        for row in self.warmup_buffer.chunks_exact(np) {
            for p in 0..np {
                let v = row[p];
                if v < mins[p] {
                    mins[p] = v;
                }
                if v > maxs[p] {
                    maxs[p] = v;
                }
            }
        }

        self.bin_edges = vec![0.0; np * (nb + 1)];
        for p in 0..np {
            let mut low = mins[p];
            let mut high = maxs[p];
            if (high - low).abs() <= CONSTANT_RANGE {
                low -= 0.5;
                high += 0.5;
            }
            let step = (high - low) / (nb as f64);
            let dst = &mut self.bin_edges[p * (nb + 1)..(p + 1) * (nb + 1)];
            dst[0] = low;
            for (b, slot) in dst.iter_mut().enumerate().take(nb).skip(1) {
                *slot = low + (b as f64) * step;
            }
            dst[nb] = high;
        }
        self.rebuild_inner_edges();

        self.bin_counts = vec![0.0; np * nb];
        for row in self.warmup_buffer.chunks_exact(np) {
            for (p, &val) in row.iter().enumerate() {
                let b = self.bin_index(p, val);
                self.bin_counts[p * nb + b] += 1.0;
            }
        }
        self.bin_totals = vec![n_rows as f64; np];
        self.warmup_buffer.clear();
        self.warmup_buffer.shrink_to_fit();
        self.ready = true;
    }

    fn update_histograms(&mut self, projected: &[f64]) {
        if self.decay < 1.0 {
            let decay = self.decay;
            for c in &mut self.bin_counts {
                *c *= decay;
            }
            for t in &mut self.bin_totals {
                *t *= decay;
            }
        }
        let nb = self.n_bins;
        for (p, &val) in projected.iter().enumerate() {
            let b = self.bin_index(p, val);
            self.bin_counts[p * nb + b] += 1.0;
            self.bin_totals[p] += 1.0;
        }
    }

    /// Update detector state with one validated sample.
    ///
    /// # Errors
    ///
    /// Returns [`LodaError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), LodaError> {
        self.validate_values(values)?;
        self.initialize_projection_matrix(values.len());

        let mut projected = Vec::with_capacity(self.n_projections);
        self.project_into(values, &mut projected);

        if self.ready {
            self.update_histograms(&projected);
        } else {
            self.warmup_buffer.extend_from_slice(&projected);
            if self.warmup_buffer.len() / self.n_projections >= self.warm_up {
                self.fit_histograms_from_buffer();
            }
        }
        self.samples_seen += 1;
        Ok(())
    }

    /// Compute the anomaly score for one sample without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`LodaError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, LodaError> {
        self.score_with_log(values, 0, std::convert::identity, scalar_log)
    }

    /// Use the host's vector logarithm and reduction block size.
    ///
    /// # Errors
    /// Propagates validation errors through `map_error` and logarithm failures.
    pub fn score_with_log<E>(
        &self,
        values: &[f64],
        block: usize,
        map_error: impl FnOnce(LodaError) -> E,
        log: impl FnOnce(&mut [f64]) -> Result<(), E>,
    ) -> Result<f64, E> {
        self.validate_values(values).map_err(map_error)?;
        if !self.ready {
            return Ok(0.0);
        }
        let terms = self.terms(values, log)?;
        Ok((0.0 + array_sum(&terms, block)) / (self.n_projections as f64))
    }

    fn terms<E>(
        &self,
        values: &[f64],
        log: impl FnOnce(&mut [f64]) -> Result<(), E>,
    ) -> Result<Vec<f64>, E> {
        let nb = self.n_bins;
        let pseudo = self.pseudocount;
        let pseudo_bins = pseudo * (nb as f64);

        let mut terms = Vec::with_capacity(self.n_projections);
        for (p, row) in self.sparse_rows.iter().enumerate() {
            let mut proj = 0.0f64;
            for &(feat, weight) in &row.entries {
                proj += weight * values[feat];
            }
            let b = self.bin_index(p, proj);
            let count = self.bin_counts[p * nb + b];
            let mass = (count + pseudo) / (self.bin_totals[p] + pseudo_bins);
            terms.push(mass);
        }
        log(&mut terms)?;
        for term in &mut terms {
            *term = -*term;
        }
        Ok(terms)
    }

    /// Compute per-feature attribution shares above the mean histogram entropy.
    ///
    /// # Errors
    /// Returns `LodaError` on invalid input.
    pub fn attribute(&self, values: &[f64]) -> Result<Vec<f64>, LodaError> {
        let mut shares = vec![0.0; values.len()];
        if let Some(contributions) =
            self.contributions_with_log(values, 0, std::convert::identity, scalar_log)?
        {
            for (row, contribution) in self.sparse_rows.iter().zip(contributions) {
                for &(feat, _) in &row.entries {
                    shares[feat] += contribution;
                }
            }
            for share in &mut shares {
                *share /= self.n_projections as f64;
            }
        }
        Ok(shares)
    }

    /// Projection weights for the attribution matrix product, before the
    /// final division by the projection count. One log call per contiguous
    /// input matches the host's vectorized tail handling.
    ///
    /// # Errors
    /// Propagates validation errors through `map_error` and logarithm failures.
    pub fn contributions_with_log<E>(
        &self,
        values: &[f64],
        block: usize,
        map_error: impl FnOnce(LodaError) -> E,
        mut log: impl FnMut(&mut [f64]) -> Result<(), E>,
    ) -> Result<Option<Vec<f64>>, E> {
        self.validate_values(values).map_err(map_error)?;
        if !self.ready {
            return Ok(None);
        }
        let nb = self.n_bins;
        let pseudo = self.pseudocount;
        let pseudo_bins = pseudo * (nb as f64);
        let mut masses = Vec::with_capacity(self.bin_counts.len());
        for (counts, &total) in self.bin_counts.chunks_exact(nb).zip(&self.bin_totals) {
            let denom = total + pseudo_bins;
            masses.extend(counts.iter().map(|&c| (c + pseudo) / denom));
        }
        let mut logs = masses.clone();
        log(&mut logs)?;
        for (m, log_m) in masses.iter_mut().zip(logs) {
            *m = -*m * log_m;
        }
        let mut terms = self.terms(values, log)?;
        for ((term, row), entropy) in terms
            .iter_mut()
            .zip(&self.sparse_rows)
            .zip(masses.chunks_exact(nb))
        {
            *term = if row.entries.is_empty() {
                0.0
            } else {
                (*term - array_sum(entropy, block)) / row.entries.len() as f64
            };
        }
        Ok(Some(terms))
    }

    /// Dense row-major support for the host's attribution matrix product.
    #[must_use]
    pub fn active_features(&self) -> Vec<u8> {
        self.projection_matrix
            .iter()
            .map(|&x| u8::from(x != 0.0))
            .collect()
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> LodaState {
        LodaState {
            dim: self.dim,
            rng: self.rng.state(),
            ready: self.ready,
            samples_seen: self.samples_seen,
            projection_matrix: self.projection_matrix.clone(),
            warmup_buffer: self.warmup_buffer.clone(),
            bin_edges: self.bin_edges.clone(),
            bin_counts: self.bin_counts.clone(),
            bin_totals: self.bin_totals.clone(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`LodaError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &LodaState) -> Result<(), LodaError> {
        let invalid = LodaError::InvalidState;
        let np = self.n_projections;
        let nb = self.n_bins;

        match state.dim {
            None => {
                if state.ready
                    || state.samples_seen != 0
                    || !state.projection_matrix.is_empty()
                    || !state.warmup_buffer.is_empty()
                    || !state.bin_edges.is_empty()
                    || !state.bin_counts.is_empty()
                    || !state.bin_totals.is_empty()
                {
                    return Err(invalid("uninitialized LODA cannot hold learned data"));
                }
                self.dim = None;
                self.projection_matrix.clear();
                self.sparse_rows.clear();
                self.warmup_buffer.clear();
                self.bin_edges.clear();
                self.inner_edges.clear();
                self.bin_counts.clear();
                self.bin_totals.clear();
                self.ready = false;
                self.samples_seen = 0;
                self.rng.set_state(state.rng.0, state.rng.1);
                return Ok(());
            }
            Some(d) => {
                if d == 0
                    || state.projection_matrix.len() != np * d
                    || !state.projection_matrix.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("projection_matrix shape or values invalid"));
                }
                if state.ready {
                    if !state.warmup_buffer.is_empty()
                        || state.bin_edges.len() != np * (nb + 1)
                        || state.bin_counts.len() != np * nb
                        || state.bin_totals.len() != np
                    {
                        return Err(invalid("ready histogram array lengths mismatch"));
                    }
                    if !state.bin_edges.iter().all(|v| v.is_finite())
                        || !state.bin_counts.iter().all(|v| v.is_finite() && *v >= 0.0)
                        || !state.bin_totals.iter().all(|v| v.is_finite() && *v >= 0.0)
                    {
                        return Err(invalid("ready histogram arrays contain invalid values"));
                    }
                } else {
                    if state.warmup_buffer.len() % np != 0
                        || !state.warmup_buffer.iter().all(|v| v.is_finite())
                        || !state.bin_edges.is_empty()
                        || !state.bin_counts.is_empty()
                        || !state.bin_totals.is_empty()
                    {
                        return Err(invalid("unready LODA state arrays inconsistent"));
                    }
                    if state.warmup_buffer.len() / np >= self.warm_up {
                        return Err(invalid("unready warmup_buffer meets or exceeds warm_up"));
                    }
                }

                self.dim = Some(d);
                self.projection_matrix.clone_from(&state.projection_matrix);
                self.rebuild_sparse_rows(d);
                self.warmup_buffer.clone_from(&state.warmup_buffer);
                self.bin_edges.clone_from(&state.bin_edges);
                if state.ready {
                    self.rebuild_inner_edges();
                } else {
                    self.inner_edges.clear();
                }
                self.bin_counts.clone_from(&state.bin_counts);
                self.bin_totals.clone_from(&state.bin_totals);
                self.ready = state.ready;
                self.samples_seen = state.samples_seen;
                self.rng.set_state(state.rng.0, state.rng.1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(13);
        let mut original = Loda::new(16, 12, Some(0.5), 20, 0.99, 0.5, 42).unwrap();
        for _ in 0..35 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            original.learn(&p).unwrap();
        }
        let snapshot = original.export();
        let mut restored = Loda::new(16, 12, Some(0.5), 20, 0.99, 0.5, 999).unwrap();
        restored.import(&snapshot).unwrap();

        for _ in 0..25 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            assert_eq!(original.score(&p).unwrap(), restored.score(&p).unwrap());
            assert_eq!(
                original.attribute(&p).unwrap(),
                restored.attribute(&p).unwrap()
            );
            original.learn(&p).unwrap();
            restored.learn(&p).unwrap();
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut det = Loda::new(4, 8, None, 10, 1.0, 1.0, 7).unwrap();
        let bad = LodaState {
            dim: Some(2),
            rng: (1, 1),
            ready: true,
            samples_seen: 10,
            projection_matrix: vec![0.0; 8],
            warmup_buffer: Vec::new(),
            bin_edges: vec![0.0; 10], // wrong length
            bin_counts: vec![0.0; 32],
            bin_totals: vec![10.0; 4],
        };
        assert!(det.import(&bad).is_err());
        assert_eq!(det.n_samples_seen(), 0);
    }
}
