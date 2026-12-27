//! Bounded-memory streaming RS-Hash anomaly detector.
//!
//! Port of `aberrant.model.sketch.rshash.RSHash`. Exact arbitrary-precision
//! timestamp fading factors are computed by Python's boundary helper and passed
//! into Rust as a single `decay_factor: f64` per event; Rust owns subspace
//! hashing, online Welford z-score normalization, lazy-scaled count sketches,
//! and single-point bucket caching across `score_one` -> `learn_one`.

use crate::reduction::map_sum;
use crate::rng::Rng;
use std::fmt;

const HASH_MODULUS: i64 = 2_147_483_647;
const SCALE_RENORM_THRESHOLD: f64 = 1e-12;
const STD_FLOOR_SQ: f64 = 1e-12; // (1e-6)^2

/// Errors returned by [`RSHash`] construction, ingestion, scoring, or import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RSHashError {
    /// Invalid hyperparameter passed to [`RSHash::new`].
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
    /// Configured `subspace_size` exceeds the number of input features.
    SubspaceTooLarge {
        /// Number of features present in the event.
        n_features: usize,
    },
    /// Non-finite feature value or decay factor encountered.
    NotFinite,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
}

impl fmt::Display for RSHashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::SubspaceTooLarge { n_features } => {
                write!(
                    f,
                    "subspace_size cannot exceed the number of input features ({n_features})"
                )
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(msg) => write!(f, "Invalid RSHash state: {msg}"),
        }
    }
}

impl std::error::Error for RSHashError {}

/// Portable snapshot of an [`RSHash`] detector shared with Python.
#[derive(Debug, Clone, PartialEq)]
pub struct RSHashState {
    /// Feature dimension once established, or `None` before learning.
    pub dim: Option<usize>,
    /// Resolved subspace width once initialized, or `None` before learning.
    pub resolved_subspace_size: Option<usize>,
    /// PCG64-DXSM `(state, inc)` tuple.
    pub rng: (u128, u128),
    /// Subspace feature indices (`n_members * resolved_subspace_size`).
    pub subspace_indices: Vec<i32>,
    /// Subspace random shifts (`n_members * resolved_subspace_size`).
    pub subspace_shifts: Vec<f64>,
    /// Hash multipliers `a` (`n_members * n_hashes * resolved_subspace_size`).
    pub hash_a: Vec<i64>,
    /// Hash offsets `b` (`n_members * n_hashes`).
    pub hash_b: Vec<i64>,
    /// Count tables (`n_members * n_hashes * sketch_width`).
    pub counts: Vec<f64>,
    /// Welford running mean (`dim`), empty before first sample.
    pub mean: Vec<f64>,
    /// Welford running sum of squared deviations (`dim`), empty before first sample.
    pub m2: Vec<f64>,
    /// Number of samples accumulated into Welford statistics.
    pub n_stats: usize,
    /// Number of learned events processed so far.
    pub samples_seen: usize,
    /// Faded total mass in `counts` units.
    pub mass: f64,
    /// Current lazy fading scale factor.
    pub scale: f64,
}

/// Bounded-memory streaming RS-Hash anomaly detector.
#[derive(Clone, Debug)]
pub struct RSHash {
    n_members: usize,
    n_hashes: usize,
    sketch_width: usize,
    subspace_size: Option<usize>,
    bin_width: f64,
    decay: f64,
    warm_up: usize,

    rng: Rng,
    dim: Option<usize>,
    resolved_subspace_size: Option<usize>,
    subspace_indices: Vec<i32>,
    subspace_shifts: Vec<f64>,
    hash_a: Vec<i64>,
    hash_b: Vec<i64>,
    counts: Vec<f64>,

    mean: Vec<f64>,
    m2: Vec<f64>,
    n_stats: usize,
    samples_seen: usize,
    mass: f64,
    scale: f64,
    /// Cached query bits and flat count indices, omitted from checkpoints.
    scored: Option<(Vec<u64>, Vec<usize>)>,
}

impl RSHash {
    /// Construct a new `RSHash` detector.
    ///
    /// # Errors
    ///
    /// Returns [`RSHashError::InvalidParam`] when hyperparameters are out of range.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Python RSHash hyperparameters directly"
    )]
    pub fn new(
        n_members: usize,
        n_hashes: usize,
        sketch_width: usize,
        subspace_size: Option<usize>,
        bin_width: f64,
        decay: f64,
        warm_up: usize,
        seed: u64,
    ) -> Result<Self, RSHashError> {
        if n_members == 0 {
            return Err(RSHashError::InvalidParam(
                "n_members must be a positive integer",
            ));
        }
        if n_hashes == 0 {
            return Err(RSHashError::InvalidParam(
                "n_hashes must be a positive integer",
            ));
        }
        if sketch_width == 0 {
            return Err(RSHashError::InvalidParam(
                "sketch_width must be a positive integer",
            ));
        }
        if warm_up == 0 {
            return Err(RSHashError::InvalidParam(
                "warm_up must be a positive integer",
            ));
        }
        if let Some(s) = subspace_size {
            if s == 0 {
                return Err(RSHashError::InvalidParam(
                    "subspace_size must be positive or None",
                ));
            }
        }
        if !bin_width.is_finite() || bin_width <= 0.0 {
            return Err(RSHashError::InvalidParam("bin_width must be positive"));
        }
        if !decay.is_finite() || decay < 0.0 {
            return Err(RSHashError::InvalidParam("decay must be non-negative"));
        }

        Ok(Self {
            n_members,
            n_hashes,
            sketch_width,
            subspace_size,
            bin_width,
            decay,
            warm_up,
            rng: Rng::new(seed),
            dim: None,
            resolved_subspace_size: None,
            subspace_indices: Vec::new(),
            subspace_shifts: Vec::new(),
            hash_a: Vec::new(),
            hash_b: Vec::new(),
            counts: Vec::new(),
            mean: Vec::new(),
            m2: Vec::new(),
            n_stats: 0,
            samples_seen: 0,
            mass: 0.0,
            scale: 1.0,
            scored: None,
        })
    }

    /// Configured `n_members`.
    #[must_use]
    pub const fn n_members(&self) -> usize {
        self.n_members
    }

    /// Configured `n_hashes`.
    #[must_use]
    pub const fn n_hashes(&self) -> usize {
        self.n_hashes
    }

    /// Configured `sketch_width`.
    #[must_use]
    pub const fn sketch_width(&self) -> usize {
        self.sketch_width
    }

    /// Configured `bin_width`.
    #[must_use]
    pub const fn bin_width(&self) -> f64 {
        self.bin_width
    }

    /// Configured `decay`.
    #[must_use]
    pub const fn decay(&self) -> f64 {
        self.decay
    }

    /// Configured `warm_up`.
    #[must_use]
    pub const fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Number of samples processed via [`Self::learn`].
    #[must_use]
    pub const fn n_samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Current lazy fading scale factor.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Whether enough samples have been learned to emit non-zero scores.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.samples_seen >= self.warm_up.max(1)
    }

    /// `(ready, observed, required)` matching `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let required = self.warm_up.max(1);
        (self.samples_seen >= required, self.samples_seen, required)
    }

    /// Reset all learned state and re-seed the internal RNG.
    pub fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.dim = None;
        self.resolved_subspace_size = None;
        self.subspace_indices.clear();
        self.subspace_shifts.clear();
        self.hash_a.clear();
        self.hash_b.clear();
        self.counts.clear();
        self.mean.clear();
        self.m2.clear();
        self.n_stats = 0;
        self.samples_seen = 0;
        self.mass = 0.0;
        self.scale = 1.0;
        self.scored = None;
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), RSHashError> {
        if values.is_empty() {
            return Err(RSHashError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(RSHashError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(RSHashError::NotFinite);
        }
        Ok(())
    }

    fn initialize_hash_state(&mut self, dim: usize) -> Result<(), RSHashError> {
        if self.resolved_subspace_size.is_some() {
            return Ok(());
        }
        let sub_size = self
            .subspace_size
            .unwrap_or_else(|| ((dim as f64).sqrt().ceil() as usize).max(1));
        if sub_size > dim {
            return Err(RSHashError::SubspaceTooLarge { n_features: dim });
        }

        let m = self.n_members;
        let h = self.n_hashes;
        let mut indices = Vec::with_capacity(m * sub_size);
        for _ in 0..m {
            let chosen = self.rng.sample(dim as u64, sub_size);
            for c in chosen {
                indices.push(c as i32);
            }
        }
        let shifts: Vec<f64> = (0..m * sub_size)
            .map(|_| self.rng.uniform(0.0, self.bin_width))
            .collect();
        let a_span = (HASH_MODULUS - 1) as u64;
        let hash_a: Vec<i64> = (0..m * h * sub_size)
            .map(|_| 1 + self.rng.below(a_span) as i64)
            .collect();
        let b_span = HASH_MODULUS as u64;
        let hash_b: Vec<i64> = (0..m * h).map(|_| self.rng.below(b_span) as i64).collect();

        self.dim = Some(dim);
        self.resolved_subspace_size = Some(sub_size);
        self.subspace_indices = indices;
        self.subspace_shifts = shifts;
        self.hash_a = hash_a;
        self.hash_b = hash_b;
        self.counts = vec![0.0; m * h * self.sketch_width];
        Ok(())
    }

    fn normalized(&self, values: &[f64]) -> Vec<f64> {
        if self.mean.is_empty() {
            return values.to_vec();
        }
        let centered = values.iter().zip(&self.mean).map(|(x, mean)| x - mean);
        if self.n_stats < 2 {
            return centered.collect();
        }
        let denom = (self.n_stats - 1) as f64;
        centered
            .zip(&self.m2)
            .map(|(x, m2)| x / (m2 / denom).max(STD_FLOOR_SQ).sqrt())
            .collect()
    }

    fn query_scale(&self, decay_factor: f64) -> f64 {
        if self.samples_seen == 0 || self.decay == 0.0 {
            self.scale
        } else {
            self.scale * decay_factor
        }
    }

    fn update_running_stats(&mut self, values: &[f64]) {
        if self.mean.is_empty() {
            self.mean = values.to_vec();
            self.m2 = vec![0.0; values.len()];
            self.n_stats = 1;
            return;
        }
        self.n_stats += 1;
        let n = self.n_stats as f64;
        for (i, &v) in values.iter().enumerate() {
            let delta = v - self.mean[i];
            self.mean[i] += delta / n;
            let delta2 = v - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    fn bucket_indices(&self, values: &[f64]) -> Vec<usize> {
        let normalized = self.normalized(values);
        let n_hashes = self.n_hashes;
        let sub_size = self.resolved_subspace_size.expect("initialized subspaces");
        let width = self.sketch_width;
        let bin_width = self.bin_width;

        let mut residues = vec![0i64; sub_size];
        let mut buckets = Vec::with_capacity(self.hash_b.len());
        for member in 0..self.n_members {
            let idx_row = &self.subspace_indices[member * sub_size..(member + 1) * sub_size];
            let shift_row = &self.subspace_shifts[member * sub_size..(member + 1) * sub_size];
            for j in 0..sub_size {
                let value = (normalized[idx_row[j] as usize] + shift_row[j]) / bin_width;
                // Python uses i64::MIN for every out-of-range coordinate.
                // A direct Rust cast would saturate positive values to MAX.
                let bound = -(i64::MIN as f64);
                let quant = if (-bound..bound).contains(&value) {
                    // Cast once, correcting truncation only for negative fractions.
                    let trunc = value as i64;
                    trunc - i64::from(value < trunc as f64)
                } else {
                    i64::MIN
                };
                residues[j] = quant.rem_euclid(HASH_MODULUS);
            }
            for table in member * n_hashes..(member + 1) * n_hashes {
                let a = &self.hash_a[table * sub_size..(table + 1) * sub_size];
                // Both factors are in [0, 2^31), including after import.
                // Only their sum needs the wider type.
                let acc = a
                    .iter()
                    .zip(&residues)
                    .fold(self.hash_b[table] as u128, |sum, (&coef, &r)| {
                        sum + (coef * r) as u128
                    });
                let hashed = (acc % HASH_MODULUS as u128) as usize;
                buckets.push(table * width + hashed % width);
            }
        }
        buckets
    }

    /// Update detector state with one validated sample and precomputed fading
    /// factor `decay_factor = exp(-decay * elapsed_time)`.
    ///
    /// # Errors
    ///
    /// Returns [`RSHashError`] if `values` is invalid or `subspace_size > dim`.
    pub fn learn(&mut self, values: &[f64], decay_factor: f64) -> Result<(), RSHashError> {
        self.validate_values(values)?;
        if !decay_factor.is_finite() || decay_factor < 0.0 {
            return Err(RSHashError::NotFinite);
        }
        let scored = self.scored.take();
        self.initialize_hash_state(values.len())?;

        let buckets = match scored {
            Some((bits, indices))
                if bits.iter().copied().eq(values.iter().map(|x| x.to_bits())) =>
            {
                indices
            }
            _ => self.bucket_indices(values),
        };
        let mut scale = self.query_scale(decay_factor);
        if scale < SCALE_RENORM_THRESHOLD {
            for c in &mut self.counts {
                *c *= scale;
            }
            self.mass *= scale;
            scale = 1.0;
        }
        self.scale = scale;

        let increment = 1.0 / self.scale;
        for index in buckets {
            self.counts[index] += increment;
        }
        self.mass += increment;

        self.update_running_stats(values);
        self.samples_seen += 1;
        Ok(())
    }

    /// Compute anomaly score for one sample without mutating learned state
    /// (caches buckets for an immediate matching [`Self::learn`] call).
    ///
    /// # Errors
    ///
    /// Returns [`RSHashError`] if `values` is invalid.
    pub fn score(&mut self, values: &[f64], decay_factor: f64) -> Result<f64, RSHashError> {
        let (mass, minima) = self.occupancies(values, decay_factor)?;
        let minima: Vec<_> = minima.collect();
        let normalizer = (1.0 + mass).ln();
        let total = map_sum(&minima, 0, |value| {
            if value >= mass {
                0.0
            } else {
                (1.0 - value.ln_1p() / normalizer).clamp(0.0, 1.0)
            }
        });
        Ok((total / self.n_members as f64).max(0.0))
    }

    /// Faded stream mass and per-member bucket minima. Before warm-up the
    /// minima are empty. This also caches the bucket addresses for learning.
    ///
    /// # Errors
    /// Returns a validation error for invalid features or decay.
    pub fn occupancies(
        &mut self,
        values: &[f64],
        decay_factor: f64,
    ) -> Result<(f64, impl ExactSizeIterator<Item = f64>), RSHashError> {
        self.validate_values(values)?;
        if !decay_factor.is_finite() || decay_factor < 0.0 {
            return Err(RSHashError::NotFinite);
        }
        let scale = self.query_scale(decay_factor);
        let (mass, buckets) =
            if self.resolved_subspace_size.is_none() || self.samples_seen < self.warm_up {
                (1.0, &[][..])
            } else {
                let indices = self.bucket_indices(values);
                let bits = values.iter().map(|x| x.to_bits()).collect();
                let saved = self.scored.insert((bits, indices));
                ((self.mass * scale).max(1.0), saved.1.as_slice())
            };
        let counts = &self.counts;
        let minima = buckets.chunks_exact(self.n_hashes).map(move |row| {
            row.iter()
                .map(|&i| counts[i] * scale)
                .fold(f64::INFINITY, f64::min)
                .max(0.)
        });
        Ok((mass, minima))
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> RSHashState {
        RSHashState {
            dim: self.dim,
            resolved_subspace_size: self.resolved_subspace_size,
            rng: self.rng.state(),
            subspace_indices: self.subspace_indices.clone(),
            subspace_shifts: self.subspace_shifts.clone(),
            hash_a: self.hash_a.clone(),
            hash_b: self.hash_b.clone(),
            counts: self.counts.clone(),
            mean: self.mean.clone(),
            m2: self.m2.clone(),
            n_stats: self.n_stats,
            samples_seen: self.samples_seen,
            mass: self.mass,
            scale: self.scale,
        }
    }

    fn validate_initialized_state(
        &self,
        state: &RSHashState,
        dim: usize,
        sub_size: usize,
    ) -> Result<(), RSHashError> {
        let invalid = RSHashError::InvalidState;
        let expected_sub_size = self
            .subspace_size
            .unwrap_or_else(|| ((dim as f64).sqrt().ceil() as usize).max(1));
        if dim == 0 || sub_size == 0 || sub_size > dim || sub_size != expected_sub_size {
            return Err(invalid("dim or resolved_subspace_size out of range"));
        }
        let mh = self
            .n_members
            .checked_mul(self.n_hashes)
            .ok_or(invalid("hash array length overflows"))?;
        let ms = self
            .n_members
            .checked_mul(sub_size)
            .ok_or(invalid("subspace array length overflows"))?;
        let mhs = mh
            .checked_mul(sub_size)
            .ok_or(invalid("hash_a array length overflows"))?;
        let mhw = mh
            .checked_mul(self.sketch_width)
            .ok_or(invalid("counts array length overflows"))?;
        if state.subspace_indices.len() != ms
            || state.subspace_shifts.len() != ms
            || state.hash_a.len() != mhs
            || state.hash_b.len() != mh
            || state.counts.len() != mhw
        {
            return Err(invalid("hash or count array lengths mismatch"));
        }
        if state
            .subspace_indices
            .iter()
            .any(|&idx| idx < 0 || (idx as usize) >= dim)
        {
            return Err(invalid("subspace index out of feature range"));
        }
        if state
            .hash_a
            .iter()
            .any(|&a| !(1..HASH_MODULUS).contains(&a))
            || state
                .hash_b
                .iter()
                .any(|&b| !(0..HASH_MODULUS).contains(&b))
        {
            return Err(invalid("hash parameters out of range"));
        }
        if !state.subspace_shifts.iter().all(|v| v.is_finite())
            || !state.counts.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(invalid("shifts or counts contain invalid values"));
        }
        let stats_valid = if state.n_stats == 0 {
            state.mean.is_empty() && state.m2.is_empty()
        } else {
            state.mean.len() == dim
                && state.m2.len() == dim
                && state.mean.iter().all(|v| v.is_finite())
                && state.m2.iter().all(|v| v.is_finite() && *v >= 0.0)
        };
        if !stats_valid {
            return Err(invalid("running stats mismatch"));
        }
        Ok(())
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`RSHashError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &RSHashState) -> Result<(), RSHashError> {
        let invalid = RSHashError::InvalidState;
        if !state.mass.is_finite()
            || state.mass < 0.0
            || !state.scale.is_finite()
            || state.scale <= 0.0
        {
            return Err(invalid("mass or scale out of valid range"));
        }

        match (state.dim, state.resolved_subspace_size) {
            (None, None) => {
                if state.samples_seen != 0
                    || state.n_stats != 0
                    || !state.subspace_indices.is_empty()
                    || !state.subspace_shifts.is_empty()
                    || !state.hash_a.is_empty()
                    || !state.hash_b.is_empty()
                    || !state.counts.is_empty()
                    || !state.mean.is_empty()
                    || !state.m2.is_empty()
                {
                    return Err(invalid("uninitialized RSHash cannot hold data"));
                }
                self.reset(0);
                self.rng.set_state(state.rng.0, state.rng.1);
                self.mass = state.mass;
                self.scale = state.scale;
                Ok(())
            }
            (Some(dim), Some(sub_size)) => {
                self.validate_initialized_state(state, dim, sub_size)?;
                self.dim = Some(dim);
                self.resolved_subspace_size = Some(sub_size);
                self.rng.set_state(state.rng.0, state.rng.1);
                self.subspace_indices.clone_from(&state.subspace_indices);
                self.subspace_shifts.clone_from(&state.subspace_shifts);
                self.hash_a.clone_from(&state.hash_a);
                self.hash_b.clone_from(&state.hash_b);
                self.counts.clone_from(&state.counts);
                self.mean.clone_from(&state.mean);
                self.m2.clone_from(&state.m2);
                self.n_stats = state.n_stats;
                self.samples_seen = state.samples_seen;
                self.mass = state.mass;
                self.scale = state.scale;
                self.scored = None;
                Ok(())
            }
            _ => Err(invalid(
                "dim and resolved_subspace_size must both be set or None",
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn bins_round_down_and_use_the_numpy_sentinel_on_overflow() {
        let mut model = RSHash::new(1, 1, 17, Some(1), 1., 0., 1, 42).unwrap();
        model.initialize_hash_state(1).unwrap();
        model.subspace_shifts.fill(0.);
        model.hash_a.fill(1);
        model.hash_b.fill(0);
        let bound = -(i64::MIN as f64);
        for x in [
            -bound,
            -1.5,
            -f64::from_bits(1),
            -0.,
            0.9,
            bound - 1024.,
            bound,
            f64::MAX,
        ] {
            let bin = if x >= bound {
                i64::MIN
            } else {
                x.floor() as i64
            };
            assert_eq!(
                model.bucket_indices(&[x]),
                [bin.rem_euclid(HASH_MODULUS) as usize % 17]
            );
        }
    }

    #[test]
    fn large_products_keep_the_correct_bucket_in_each_table() {
        let mut model = RSHash::new(1, 2, 17, Some(8), 1., 0., 1, 42).unwrap();
        model.initialize_hash_state(8).unwrap();
        model.subspace_shifts.fill(0.);
        model.hash_a.fill(HASH_MODULUS - 1);
        model.hash_b = vec![0, HASH_MODULUS - 1];
        // Each product is one modulo p, but their sum exceeds i64.
        model.learn(&[-1.; 8], 1.).unwrap();
        assert_eq!(model.counts[8], 1.);
        assert_eq!(model.counts[17 + 7], 1.);
    }

    #[test]
    fn retained_counts_do_not_change_the_next_update() {
        let mut a = RSHash::new(4, 2, 8, None, 1., 0.1, 2, 42).unwrap();
        let mut b = a.clone();
        let probe = [0., 1.];
        assert_eq!(a.occupancies(&probe, 1.).unwrap().1.len(), 0);
        for x in [0., 1., -0., 9., 7.] {
            if a.samples_seen >= 2 {
                let (_, mut counts) = a.occupancies(&probe, 0.75).unwrap();
                assert_eq!(counts.len(), 4);
                assert!(counts.all(|v| v >= 0.));
            }
            for model in [&mut a, &mut b] {
                model.learn(&[x, 1.], 0.75).unwrap();
            }
            assert_eq!(a.counts, b.counts);
            assert_eq!(a.rng.state(), b.rng.state());
        }
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(41);
        let mut original = RSHash::new(12, 4, 64, Some(2), 1.0, 0.01, 16, 42).unwrap();
        let decay_step = (-0.01f64).exp();
        for _ in 0..35 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            original.learn(&p, decay_step).unwrap();
        }
        let snapshot = original.export();
        let mut restored = RSHash::new(12, 4, 64, Some(2), 1.0, 0.01, 16, 999).unwrap();
        restored.import(&snapshot).unwrap();

        for _ in 0..25 {
            let p = [
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
                rng.normal(0.0, 1.0),
            ];
            assert_eq!(
                original.score(&p, decay_step).unwrap(),
                restored.score(&p, decay_step).unwrap()
            );
            original.learn(&p, decay_step).unwrap();
            restored.learn(&p, decay_step).unwrap();
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut m = RSHash::new(4, 2, 16, Some(2), 1.0, 0.01, 4, 7).unwrap();
        let bad = RSHashState {
            dim: Some(3),
            resolved_subspace_size: Some(2),
            rng: (1, 1),
            subspace_indices: vec![0, 5, 0, 1, 0, 1, 0, 1], // index 5 >= dim 3
            subspace_shifts: vec![0.0; 8],
            hash_a: vec![1; 16],
            hash_b: vec![0; 8],
            counts: vec![0.0; 128],
            mean: vec![0.0; 3],
            m2: vec![0.0; 3],
            n_stats: 1,
            samples_seen: 1,
            mass: 1.0,
            scale: 1.0,
        };
        assert!(m.import(&bad).is_err());
        assert_eq!(m.n_samples_seen(), 0);
    }

    #[test]
    fn hardened_import_and_dot_product_parity() {
        let mut m = RSHash::new(4, 2, 16, Some(2), 1.0, 0.01, 4, 7).unwrap();
        let uninit = m.export();

        // Uninitialized non-empty arrays must be rejected.
        let mut bad_shifts = uninit.clone();
        bad_shifts.subspace_shifts = vec![0.0];
        assert!(matches!(
            m.import(&bad_shifts),
            Err(RSHashError::InvalidState(_))
        ));
        let mut bad_a = uninit.clone();
        bad_a.hash_a = vec![1];
        assert!(matches!(
            m.import(&bad_a),
            Err(RSHashError::InvalidState(_))
        ));
        let mut bad_b = uninit;
        bad_b.hash_b = vec![0];
        assert!(matches!(
            m.import(&bad_b),
            Err(RSHashError::InvalidState(_))
        ));

        let valid = RSHashState {
            dim: Some(3),
            resolved_subspace_size: Some(2),
            rng: (1, 1),
            subspace_indices: vec![0, 1, 0, 2, 1, 2, 0, 1],
            subspace_shifts: vec![0.0; 8],
            hash_a: vec![HASH_MODULUS - 1; 16],
            hash_b: vec![HASH_MODULUS - 1; 8],
            counts: vec![0.0; 128],
            mean: vec![0.0; 3],
            m2: vec![0.0; 3],
            n_stats: 1,
            samples_seen: 1,
            mass: 1.0,
            scale: 1.0,
        };

        // resolved_subspace_size must match configured subspace_size.
        let mut bad_sub = valid.clone();
        bad_sub.resolved_subspace_size = Some(1);
        assert!(matches!(
            m.import(&bad_sub),
            Err(RSHashError::InvalidState(_))
        ));

        // hash_a must be in 1..HASH_MODULUS; hash_b must be in 0..HASH_MODULUS.
        for a in [0, -1, HASH_MODULUS] {
            let mut bad = valid.clone();
            bad.hash_a[0] = a;
            assert!(matches!(m.import(&bad), Err(RSHashError::InvalidState(_))));
        }
        for b in [-1, HASH_MODULUS] {
            let mut bad = valid.clone();
            bad.hash_b[0] = b;
            assert!(matches!(m.import(&bad), Err(RSHashError::InvalidState(_))));
        }

        // Default resolved_subspace_size must equal ceil(sqrt(dim)) when subspace_size is None.
        let mut auto_sub = RSHash::new(4, 2, 16, None, 1.0, 0.01, 4, 7).unwrap();
        let mut auto_bad = valid.clone();
        auto_bad.dim = Some(5); // ceil(sqrt(5)) == 3 != 2
        auto_bad.mean = vec![0.0; 5];
        auto_bad.m2 = vec![0.0; 5];
        assert!(matches!(
            auto_sub.import(&auto_bad),
            Err(RSHashError::InvalidState(_))
        ));

        // Checked multiplication prevents overflow on huge configured counts.
        let mut huge = RSHash::new(usize::MAX, 2, 1, Some(2), 1.0, 0.0, 1, 0).unwrap();
        assert!(matches!(
            huge.import(&valid),
            Err(RSHashError::InvalidState(_))
        ));

        // Verify i128 deferred modular reduction matches per-term modular reduction at max values.
        m.import(&valid).unwrap();
        let query = [1e6, -1e6, (HASH_MODULUS - 1) as f64];
        let buckets = m.bucket_indices(&query);
        let norm = m.normalized(&query);
        let mut residues = [0i64; 2];
        for member in 0..m.n_members {
            for j in 0..2 {
                let col = m.subspace_indices[member * 2 + j] as usize;
                let v = (norm[col] + m.subspace_shifts[member * 2 + j]).floor();
                residues[j] = (v as i64).rem_euclid(HASH_MODULUS);
            }
            for table in 0..m.n_hashes {
                let mut ref_acc = i128::from(m.hash_b[member * m.n_hashes + table]);
                for (j, &res) in residues.iter().enumerate() {
                    let a = m.hash_a[(member * m.n_hashes + table) * 2 + j];
                    ref_acc += i128::from((a * res).rem_euclid(HASH_MODULUS));
                }
                let expected =
                    (ref_acc.rem_euclid(i128::from(HASH_MODULUS)) as usize) % m.sketch_width;
                let index = member * m.n_hashes + table;
                assert_eq!(buckets[index], index * m.sketch_width + expected);
            }
        }
    }
}
