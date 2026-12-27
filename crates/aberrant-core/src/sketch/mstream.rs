//! Multi-aspect streaming anomaly detector (`MStream`).
//!
//! Port of `aberrant.model.sketch.mstream.MStream`. Bucket timestamps are owned
//! by Python's `NumericEventBoundary` (supporting arbitrary-precision buckets
//! such as `10**400`), while Rust executes all numeric normalization,
//! categorical hashing, LSH complete-record hashing, sketch updates, and
//! log-domain scoring.

use crate::rng::Rng;
use std::error::Error;
use std::fmt;
use std::sync::OnceLock;

const INTEGER_TOLERANCE: f64 = 1e-9;

/// Errors returned by [`MStream`] construction, ingestion, scoring, or import.
#[derive(Debug)]
pub enum MStreamError {
    /// Invalid hyperparameter passed to [`MStream::new`].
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
    /// Non-finite feature value encountered.
    NotFinite,
    /// Configured categorical feature was not integer-like.
    NotIntegerLike,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
    /// A caller's projection callback failed before the sketch update.
    Projection(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for MStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::NotIntegerLike => {
                f.write_str("Configured categorical features must be integer-like")
            }
            Self::InvalidState(msg) => write!(f, "Invalid MStream state: {msg}"),
            Self::Projection(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl Error for MStreamError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Projection(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// Portable snapshot of an [`MStream`] detector shared with Python.
#[derive(Debug, Clone, PartialEq)]
pub struct MStreamState {
    /// Whether the sketch arrays have been initialized on the first learned event.
    pub initialized: bool,
    /// Feature count once initialized, or `None` before learning.
    pub dim: Option<usize>,
    /// PCG64-DXSM `(state, inc)` tuple.
    pub rng: (u128, u128),
    /// Number of learned events processed so far.
    pub samples_seen: usize,
    /// Feature indices treated as numeric.
    pub numeric_indices: Vec<usize>,
    /// Feature indices treated as categorical.
    pub categorical_indices: Vec<usize>,
    /// Running per-numeric transformed minima (`n_numeric`).
    pub numeric_min: Vec<f64>,
    /// Running per-numeric transformed maxima (`n_numeric`).
    pub numeric_max: Vec<f64>,
    /// Current-bucket numeric counts (`n_numeric * sketch_width`).
    pub numeric_current: Vec<f64>,
    /// Total numeric counts (`n_numeric * sketch_width`).
    pub numeric_total: Vec<f64>,
    /// Categorical hash multipliers (`n_categorical * n_hashes`).
    pub cat_hash_a: Vec<i64>,
    /// Categorical hash offsets (`n_categorical * n_hashes`).
    pub cat_hash_b: Vec<i64>,
    /// Current-bucket categorical counts (`n_categorical * n_hashes * sketch_width`).
    pub cat_current: Vec<f64>,
    /// Total categorical counts (`n_categorical * n_hashes * sketch_width`).
    pub cat_total: Vec<f64>,
    /// Complete-record random hyperplanes (`n_hashes * n_record_bits * n_numeric`).
    pub rec_planes: Vec<f64>,
    /// Complete-record categorical weights (`n_hashes * n_categorical`).
    pub rec_cat_weights: Vec<i64>,
    /// Current-bucket complete-record counts (`n_hashes * sketch_width`).
    pub rec_current: Vec<f64>,
    /// Total complete-record counts (`n_hashes * sketch_width`).
    pub rec_total: Vec<f64>,
}

#[inline]
fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

#[inline]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a.to_bits() == b.to_bits() {
        if a.is_infinite() && a.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            a + std::f64::consts::LN_2
        }
    } else {
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        if lo == f64::NEG_INFINITY {
            hi
        } else {
            hi + (lo - hi).exp().ln_1p()
        }
    }
}

#[inline]
fn log_anomaly_with_terms(
    total: f64,
    current: f64,
    inv_time: f64,
    log_time: f64,
    log1p_term: f64,
) -> f64 {
    let residual = (current - total * inv_time).max(0.0);
    if residual == 0.0 {
        f64::NEG_INFINITY
    } else {
        2.0 * residual.ln() - total.ln() + log_time + log1p_term
    }
}

#[inline]
fn transform_numeric(x: f64) -> f64 {
    (1.0 + x.abs()).log10().copysign(x)
}

/// Re-evaluate only a dot product whose rounding could change a record hash.
pub type Projection = fn(&[f64], &[f64]) -> Result<f64, MStreamError>;

#[derive(Clone, Debug)]
struct Bins {
    numeric: Vec<(usize, f64, f64)>,
    // Record cells come first, then one group per categorical feature.
    cells: Vec<usize>,
    reusable: bool,
}

/// Bounded multi-aspect stream anomaly detector (`MStream`).
#[derive(Clone, Debug)]
pub struct MStream {
    n_hashes: usize,
    sketch_width: usize,
    n_record_bits: usize,
    alpha: f64,

    rng: Rng,
    initialized: bool,
    dim: Option<usize>,
    samples_seen: usize,

    numeric_indices: Vec<usize>,
    categorical_indices: Vec<usize>,
    numeric_min: Vec<f64>,
    numeric_max: Vec<f64>,
    numeric_current: Vec<f64>,
    numeric_total: Vec<f64>,

    cat_hash_a: Vec<i64>,
    cat_hash_b: Vec<i64>,
    cat_current: Vec<f64>,
    cat_total: Vec<f64>,

    rec_planes: Vec<f64>,
    resolve_sign: Option<Projection>,
    preview: OnceLock<(Vec<u64>, Bins)>,
    roundoff: f64,
    rec_cat_weights: Vec<i64>,
    rec_current: Vec<f64>,
    rec_total: Vec<f64>,
}

impl MStream {
    /// Construct a new `MStream` detector.
    ///
    /// # Errors
    ///
    /// Returns [`MStreamError::InvalidParam`] when hyperparameters are out of range.
    pub fn new(
        n_hashes: usize,
        sketch_width: usize,
        alpha: f64,
        seed: u64,
    ) -> Result<Self, MStreamError> {
        if n_hashes == 0 {
            return Err(MStreamError::InvalidParam(
                "n_hashes must be a positive integer",
            ));
        }
        if sketch_width == 0 {
            return Err(MStreamError::InvalidParam(
                "sketch_width must be a positive integer",
            ));
        }
        if !(alpha.is_finite() && alpha > 0.0 && alpha <= 1.0) {
            return Err(MStreamError::InvalidParam("alpha must be in (0, 1]"));
        }

        Ok(Self {
            n_hashes,
            sketch_width,
            n_record_bits: ceil_log2(sketch_width),
            alpha,
            rng: Rng::new(seed),
            initialized: false,
            dim: None,
            samples_seen: 0,
            numeric_indices: Vec::new(),
            categorical_indices: Vec::new(),
            numeric_min: Vec::new(),
            numeric_max: Vec::new(),
            numeric_current: Vec::new(),
            numeric_total: Vec::new(),
            cat_hash_a: Vec::new(),
            cat_hash_b: Vec::new(),
            cat_current: Vec::new(),
            cat_total: Vec::new(),
            rec_planes: Vec::new(),
            resolve_sign: None,
            preview: OnceLock::new(),
            roundoff: 0.0,
            rec_cat_weights: Vec::new(),
            rec_current: Vec::new(),
            rec_total: Vec::new(),
        })
    }

    /// Use the caller's reduction order if cancellation can change the sign.
    pub fn resolve_cancellation_with(&mut self, project: Projection) {
        self.resolve_sign = Some(project);
        self.preview.take();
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

    /// Configured `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Whether the sketch arrays have been initialized on a learned event.
    #[must_use]
    pub const fn initialized(&self) -> bool {
        self.initialized
    }

    /// Number of samples processed via [`Self::learn`].
    #[must_use]
    pub const fn n_samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Reset all learned state and re-seed the internal RNG.
    pub fn reset(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
        self.initialized = false;
        self.dim = None;
        self.samples_seen = 0;
        self.numeric_indices.clear();
        self.categorical_indices.clear();
        self.numeric_min.clear();
        self.numeric_max.clear();
        self.numeric_current.clear();
        self.numeric_total.clear();
        self.cat_hash_a.clear();
        self.cat_hash_b.clear();
        self.cat_current.clear();
        self.cat_total.clear();
        self.rec_planes.clear();
        self.preview.take();
        self.rec_cat_weights.clear();
        self.rec_current.clear();
        self.rec_total.clear();
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), MStreamError> {
        if values.is_empty() {
            return Err(MStreamError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(MStreamError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(MStreamError::NotFinite);
        }
        Ok(())
    }

    fn extract_categorical(
        &self,
        values: &[f64],
        cat_indices: &[usize],
    ) -> Result<Vec<i64>, MStreamError> {
        let mut out = Vec::with_capacity(cat_indices.len());
        let w = self.sketch_width as f64;
        for &idx in cat_indices {
            let v = values[idx];
            let rounded = v.round_ties_even();
            if (v - rounded).abs() > INTEGER_TOLERANCE {
                return Err(MStreamError::NotIntegerLike);
            }
            let mut rem = rounded.rem_euclid(w);
            if rem >= w {
                rem = 0.0;
            }
            out.push(rem as i64);
        }
        Ok(out)
    }

    fn normalized(&self, values: &[f64]) -> impl Iterator<Item = (f64, (usize, f64, f64))> {
        self.numeric_indices
            .iter()
            .enumerate()
            .map(move |(i, &feature)| {
                let x = transform_numeric(values[feature]);
                // NumPy selects the incoming value on equality, including opposite zeros.
                let (lo, hi) = (self.numeric_min[i], self.numeric_max[i]);
                let min = if lo < x { lo } else { x };
                let max = if hi > x { hi } else { x };
                let range = max - min;
                let unit = if range > 0.0 { (x - min) / range } else { 0.0 };
                let cell = i * self.sketch_width + (unit * (self.sketch_width - 1) as f64) as usize;
                (unit, (cell, min, max))
            })
    }

    fn hash_cell(&self, row: usize, hash: i128) -> usize {
        let w = self.sketch_width;
        let bin = if w.is_power_of_two() {
            // The low bits give the Euclidean remainder even for negative hashes.
            hash as usize & (w - 1)
        } else {
            hash.rem_euclid(w as i128) as usize
        };
        row * w + bin
    }

    fn set_planes(&mut self, planes: Vec<f64>) {
        // Normalized inputs lie in [0,1]. Each sum of absolute products
        // is at most n * max(|coefficient|). Bound the rounding from both
        // reduction orders once instead of adding magnitudes on every event.
        let n = self.numeric_indices.len() as f64;
        let scale = planes.iter().map(|x| x.abs()).fold(0.0, f64::max);
        self.roundoff = 4.0 * n * n * f64::EPSILON * scale;
        self.rec_planes = planes;
        self.preview.take();
    }

    fn initialize_state(
        &mut self,
        dim: usize,
        numeric_indices: &[usize],
        categorical_indices: &[usize],
        planes: Option<Vec<f64>>,
    ) {
        let n_num = numeric_indices.len();
        let n_cat = categorical_indices.len();
        let w = self.sketch_width;
        let h = self.n_hashes;
        let bits = self.n_record_bits;

        self.dim = Some(dim);
        self.numeric_indices = numeric_indices.to_vec();
        self.categorical_indices = categorical_indices.to_vec();

        self.numeric_min = vec![f64::INFINITY; n_num];
        self.numeric_max = vec![f64::NEG_INFINITY; n_num];
        self.numeric_current = vec![0.0; n_num * w];
        self.numeric_total = vec![0.0; n_num * w];

        let high = w.max(2) as u64;
        let a_span = high - 1;
        self.cat_hash_a = (0..n_cat * h)
            .map(|_| 1 + self.rng.below(a_span) as i64)
            .collect();
        self.cat_hash_b = (0..n_cat * h)
            .map(|_| self.rng.below(w as u64) as i64)
            .collect();
        self.cat_current = vec![0.0; n_cat * h * w];
        self.cat_total = vec![0.0; n_cat * h * w];

        let coefficients = if let Some(draws) = planes {
            // Box-Muller always consumes two uniforms per plane coefficient.
            self.rng.advance(2 * draws.len() as i128);
            draws
        } else {
            (0..h * bits * n_num)
                .map(|_| self.rng.standard_normal())
                .collect()
        };
        self.set_planes(coefficients);
        self.rec_cat_weights = (0..h * n_cat)
            .map(|_| self.rng.below(w as u64) as i64)
            .collect();
        self.rec_current = vec![0.0; h * w];
        self.rec_total = vec![0.0; h * w];

        self.initialized = true;
    }

    fn project(&self, values: &[f64]) -> Result<Bins, MStreamError> {
        let categorical = self.extract_categorical(values, &self.categorical_indices)?;
        self.bins(values, &categorical)
    }

    fn bins(&self, values: &[f64], categorical: &[i64]) -> Result<Bins, MStreamError> {
        let (normalized, numeric): (Vec<_>, Vec<_>) = self.normalized(values).unzip();
        let mut cells = Vec::with_capacity((1 + categorical.len()) * self.n_hashes);
        let mut reusable = true;
        let bits = self.n_record_bits;
        let dimensions = normalized.len();
        let stride = bits * dimensions;
        let zero = normalized.iter().all(|&x| x == 0.0);
        for r in 0..self.n_hashes {
            let mut hash = 0_i128;
            if zero {
                // All finite planes project zero to zero, setting every sign bit.
                hash = (1_i128 << bits) - 1;
            } else {
                let planes = &self.rec_planes[r * stride..(r + 1) * stride];
                for (b, row) in planes.chunks_exact(dimensions).enumerate() {
                    let mut dot: f64 = row.iter().zip(&normalized).map(|(x, y)| x * y).sum();
                    if dot.abs() <= self.roundoff {
                        if let Some(project) = self.resolve_sign {
                            dot = project(row, &normalized)?;
                            // A callback can return a different result or fail on learn.
                            reusable = false;
                        }
                    }
                    if dot >= 0.0 {
                        hash += 1i128 << b;
                    }
                }
            }
            let start = r * categorical.len();
            for (&weight, &val) in self.rec_cat_weights[start..].iter().zip(categorical) {
                hash += i128::from(weight) * i128::from(val);
            }
            cells.push(self.hash_cell(r, hash));
        }

        for (c, &value) in categorical.iter().enumerate() {
            let start = c * self.n_hashes;
            for row in start..start + self.n_hashes {
                let a = i128::from(self.cat_hash_a[row]);
                let b = i128::from(self.cat_hash_b[row]);
                cells.push(self.hash_cell(row, i128::from(value) * a + b));
            }
        }
        Ok(Bins {
            numeric,
            cells,
            reusable,
        })
    }

    /// Initialize (on first call) and update sketches with one validated sample.
    ///
    /// `numeric_indices` and `categorical_indices` are required only on the
    /// first call (ignored thereafter).
    ///
    /// # Errors
    ///
    /// Returns [`MStreamError`] if `values` is empty, non-finite, mismatched in
    /// width, or has non-integer-like categorical values.
    pub fn learn(
        &mut self,
        values: &[f64],
        rollover: bool,
        numeric_indices: Option<&[usize]>,
        categorical_indices: Option<&[usize]>,
    ) -> Result<(), MStreamError> {
        self.learn_with_planes(values, rollover, numeric_indices, categorical_indices, None)
    }

    /// Like [`Self::learn`], with optional Box-Muller coefficients on the first
    /// observation. A binding can use its own vector math library for these
    /// persistent hash parameters without changing the order of the draws.
    ///
    /// # Errors
    /// Also rejects nonfinite planes, a wrong shape or a second initialization.
    pub fn learn_with_planes(
        &mut self,
        values: &[f64],
        rollover: bool,
        numeric_indices: Option<&[usize]>,
        categorical_indices: Option<&[usize]>,
        planes: Option<Vec<f64>>,
    ) -> Result<(), MStreamError> {
        if let Some(ref draws) = planes {
            let count = self
                .n_hashes
                .checked_mul(self.n_record_bits)
                .and_then(|n| n.checked_mul(numeric_indices.map_or(0, <[usize]>::len)));
            if self.initialized
                || count != Some(draws.len())
                || draws.iter().any(|d| !d.is_finite())
            {
                return Err(MStreamError::InvalidState("invalid initial record planes"));
            }
        }
        self.validate_values(values)?;

        // The incoming sign wins when bounds tie at zero.
        let cached = self
            .preview
            .take()
            .filter(|(point, _)| point.iter().copied().eq(values.iter().map(|x| x.to_bits())));
        // Resolve every projection before updating bounds or counts.
        let bins = if let Some((_, bins)) = cached {
            bins
        } else if self.initialized {
            self.project(values)?
        } else {
            let num_idx = numeric_indices.ok_or(MStreamError::InvalidState(
                "missing numeric_indices on initial learn",
            ))?;
            let cat_idx = categorical_indices.ok_or(MStreamError::InvalidState(
                "missing categorical_indices on initial learn",
            ))?;
            if num_idx.len() + cat_idx.len() != values.len()
                || num_idx.iter().any(|&i| i >= values.len())
                || cat_idx.iter().any(|&i| i >= values.len())
            {
                return Err(MStreamError::InvalidState(
                    "invalid feature partition indices",
                ));
            }
            let categorical = self.extract_categorical(values, cat_idx)?;
            self.initialize_state(values.len(), num_idx, cat_idx, planes);
            self.bins(values, &categorical)?
        };
        if rollover && self.alpha < 1.0 {
            // Keep each inner loop contiguous so the compiler can vectorize it.
            for counts in [
                &mut self.numeric_current,
                &mut self.cat_current,
                &mut self.rec_current,
            ] {
                for count in counts {
                    *count *= self.alpha;
                }
            }
        }
        for (i, (cell, lo, hi)) in bins.numeric.into_iter().enumerate() {
            (self.numeric_min[i], self.numeric_max[i]) = (lo, hi);
            self.numeric_current[cell] += 1.0;
            self.numeric_total[cell] += 1.0;
        }
        let (records, categorical) = bins.cells.split_at(self.n_hashes);
        for &cell in categorical {
            self.cat_current[cell] += 1.0;
            self.cat_total[cell] += 1.0;
        }
        for &cell in records {
            self.rec_current[cell] += 1.0;
            self.rec_total[cell] += 1.0;
        }

        self.samples_seen += 1;
        Ok(())
    }

    /// Compute candidate-inclusive anomaly score without mutating state.
    ///
    /// `inv_time`, `log_time`, and `log1p_term` are precomputed in Python from
    /// arbitrary-precision `time_index = bucket - first_bucket + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MStreamError`] if `values` is invalid or categorical features
    /// are not integer-like.
    pub fn score(
        &self,
        values: &[f64],
        rollover: bool,
        inv_time: f64,
        log_time: f64,
        log1p_term: f64,
    ) -> Result<f64, MStreamError> {
        self.validate_values(values)?;
        if !self.initialized {
            return Ok(0.0);
        }

        let bins = self.project(values)?;
        let decay = if rollover { self.alpha } else { 1.0 };
        let mut acc = 0.0;
        let mut add = |current, total| {
            let stat = log_anomaly_with_terms(
                total + 1.0,
                current * decay + 1.0,
                inv_time,
                log_time,
                log1p_term,
            );
            acc = logaddexp(acc, stat);
        };
        for &(cell, _, _) in &bins.numeric {
            add(self.numeric_current[cell], self.numeric_total[cell]);
        }
        let mut add_min = |cells: &[usize], current: &[f64], total: &[f64]| {
            let mut min_curr = f64::INFINITY;
            let mut min_tot = f64::INFINITY;
            for &cell in cells {
                min_curr = min_curr.min(current[cell]);
                min_tot = min_tot.min(total[cell]);
            }
            add(min_curr, min_tot);
        };
        let (records, categorical) = bins.cells.split_at(self.n_hashes);
        for group in categorical.chunks_exact(self.n_hashes) {
            add_min(group, &self.cat_current, &self.cat_total);
        }
        add_min(records, &self.rec_current, &self.rec_total);
        if bins.reusable && self.preview.get().is_none() {
            let _ = self
                .preview
                .set((values.iter().map(|x| x.to_bits()).collect(), bins));
        }
        Ok(acc)
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> MStreamState {
        MStreamState {
            initialized: self.initialized,
            dim: self.dim,
            rng: self.rng.state(),
            samples_seen: self.samples_seen,
            numeric_indices: self.numeric_indices.clone(),
            categorical_indices: self.categorical_indices.clone(),
            numeric_min: self.numeric_min.clone(),
            numeric_max: self.numeric_max.clone(),
            numeric_current: self.numeric_current.clone(),
            numeric_total: self.numeric_total.clone(),
            cat_hash_a: self.cat_hash_a.clone(),
            cat_hash_b: self.cat_hash_b.clone(),
            cat_current: self.cat_current.clone(),
            cat_total: self.cat_total.clone(),
            rec_planes: self.rec_planes.clone(),
            rec_cat_weights: self.rec_cat_weights.clone(),
            rec_current: self.rec_current.clone(),
            rec_total: self.rec_total.clone(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`MStreamError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &MStreamState) -> Result<(), MStreamError> {
        let invalid = MStreamError::InvalidState;
        if !state.initialized {
            if state.dim.is_some()
                || state.samples_seen != 0
                || !state.numeric_indices.is_empty()
                || !state.categorical_indices.is_empty()
                || !state.numeric_current.is_empty()
                || !state.cat_current.is_empty()
                || !state.rec_current.is_empty()
            {
                return Err(invalid("uninitialized MStream cannot hold sketch data"));
            }
            self.reset(0);
            self.rng.set_state(state.rng.0, state.rng.1);
            return Ok(());
        }

        let Some(d) = state.dim else {
            return Err(invalid("initialized MStream requires dim"));
        };
        let n_num = state.numeric_indices.len();
        let n_cat = state.categorical_indices.len();
        if d == 0 || n_num + n_cat != d {
            return Err(invalid("invalid feature index partition"));
        }
        let mut seen = vec![false; d];
        for &i in state
            .numeric_indices
            .iter()
            .chain(state.categorical_indices.iter())
        {
            if i >= d || seen[i] {
                return Err(invalid("invalid feature index partition"));
            }
            seen[i] = true;
        }
        let w = self.sketch_width;
        let h = self.n_hashes;
        let bits = self.n_record_bits;
        if state.numeric_min.len() != n_num
            || state.numeric_max.len() != n_num
            || state.numeric_current.len() != n_num * w
            || state.numeric_total.len() != n_num * w
            || state.cat_hash_a.len() != n_cat * h
            || state.cat_hash_b.len() != n_cat * h
            || state.cat_current.len() != n_cat * h * w
            || state.cat_total.len() != n_cat * h * w
            || state.rec_planes.len() != h * bits * n_num
            || state.rec_cat_weights.len() != h * n_cat
            || state.rec_current.len() != h * w
            || state.rec_total.len() != h * w
        {
            return Err(invalid("sketch array lengths mismatch"));
        }
        let non_neg_finite = |xs: &[f64]| xs.iter().all(|v| v.is_finite() && *v >= 0.0);
        if !state
            .numeric_min
            .iter()
            .zip(&state.numeric_max)
            .all(|(&lo, &hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
            || !non_neg_finite(&state.numeric_current)
            || !non_neg_finite(&state.numeric_total)
            || !non_neg_finite(&state.cat_current)
            || !non_neg_finite(&state.cat_total)
            || !state.rec_planes.iter().all(|v| v.is_finite())
            || !non_neg_finite(&state.rec_current)
            || !non_neg_finite(&state.rec_total)
        {
            return Err(invalid(
                "sketch arrays contain non-finite or negative values",
            ));
        }

        self.initialized = true;
        self.dim = Some(d);
        self.samples_seen = state.samples_seen;
        self.rng.set_state(state.rng.0, state.rng.1);
        self.numeric_indices.clone_from(&state.numeric_indices);
        self.categorical_indices
            .clone_from(&state.categorical_indices);
        self.numeric_min.clone_from(&state.numeric_min);
        self.numeric_max.clone_from(&state.numeric_max);
        self.numeric_current.clone_from(&state.numeric_current);
        self.numeric_total.clone_from(&state.numeric_total);
        self.cat_hash_a.clone_from(&state.cat_hash_a);
        self.cat_hash_b.clone_from(&state.cat_hash_b);
        self.cat_current.clone_from(&state.cat_current);
        self.cat_total.clone_from(&state.cat_total);
        self.set_planes(state.rec_planes.clone());
        self.rec_cat_weights.clone_from(&state.rec_cat_weights);
        self.rec_current.clone_from(&state.rec_current);
        self.rec_total.clone_from(&state.rec_total);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn learn_uses_the_incoming_zero_sign() {
        let mut model = MStream::new(1, 4, 0.6, 42).unwrap();
        model.learn(&[0.0], false, Some(&[0]), Some(&[])).unwrap();
        model.score(&[-0.0], false, 1.0, 0.0, 0.0).unwrap();
        model.learn(&[0.0], true, None, None).unwrap();
        assert_eq!(model.numeric_min[0].to_bits(), 0);
        assert_eq!(model.numeric_max[0].to_bits(), 0);
    }

    #[test]
    fn a_projection_callback_can_fail_after_scoring() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let mut model = MStream::new(1, 2, 0.6, 42).unwrap();
        model
            .learn_with_planes(&[0.0], false, Some(&[0]), Some(&[]), Some(vec![0.0]))
            .unwrap();
        model.resolve_cancellation_with(|_, _| {
            if CALLS.fetch_add(1, Ordering::Relaxed) == 0 {
                Ok(0.0)
            } else {
                Err(MStreamError::InvalidState("projection failed"))
            }
        });
        let before = model.export();
        model
            .score(&[1.0], true, 0.5, 2_f64.ln(), 2_f64.ln())
            .unwrap();
        assert!(model.learn(&[1.0], true, None, None).is_err());
        assert_eq!(model.export(), before);
    }

    #[test]
    fn projections_ignore_the_rollover_but_follow_the_point_and_state() {
        let mut a = MStream::new(2, 16, 0.7, 42).unwrap();
        let mut b = a.clone();
        for i in 0..40 {
            let x = [f64::from(i), f64::from(i % 5)];
            let query = if i % 2 == 0 { x } else { [1.0, -1.0] };
            a.score(&query, false, 0.5, 2_f64.ln(), 2_f64.ln()).unwrap();
            if i == 12 {
                b.reset(17);
                a.import(&b.export()).unwrap();
            }
            for model in [&mut a, &mut b] {
                model.learn(&x, true, Some(&[0]), Some(&[1])).unwrap();
            }
            assert_eq!(a.export(), b.export());
        }
    }

    #[test]
    fn zero_record_sets_all_sign_bits_without_a_callback() {
        for width in [1, 2, 3, 5, 16, 23] {
            let mut model = MStream::new(2, width, 0.7, 42).unwrap();
            model.resolve_cancellation_with(|_, _| panic!("zero projection is exact"));
            model
                .learn(&[0., -0.], false, Some(&[0, 1]), Some(&[]))
                .unwrap();
            let state = model.export();
            let last = ((1_usize << ceil_log2(width)) - 1) % width;
            for row in state.rec_total.chunks_exact(width) {
                assert_eq!(row[last], 1.);
                assert_eq!(row.iter().sum::<f64>(), 1.);
            }
            assert!(model.score(&[0., 0.], true, 0.5, 0.69, 0.69).is_ok());
        }
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(29);
        let mut original = MStream::new(2, 64, 0.7, 42).unwrap();
        let num_idx = [0usize, 1];
        let cat_idx = [2usize];
        for i in 0..40 {
            let p = [rng.normal(0.0, 2.0), rng.normal(0.0, 2.0), (i % 7) as f64];
            let rollover = i > 0 && i % 4 == 0;
            original
                .learn(&p, rollover, Some(&num_idx), Some(&cat_idx))
                .unwrap();
        }
        let snapshot = original.export();
        let mut restored = MStream::new(2, 64, 0.7, 999).unwrap();
        restored.import(&snapshot).unwrap();

        for i in 40..65 {
            let p = [rng.normal(0.0, 2.0), rng.normal(0.0, 2.0), (i % 7) as f64];
            let rollover = i % 4 == 0;
            let time_idx = (i / 4 + 1) as f64;
            let inv_t = 1.0 / time_idx;
            let log_t = time_idx.ln();
            let log1p_t = (1.0 / (time_idx - 1.0).max(1.0)).ln_1p();
            assert_eq!(
                original.score(&p, rollover, inv_t, log_t, log1p_t).unwrap(),
                restored.score(&p, rollover, inv_t, log_t, log1p_t).unwrap()
            );
            original.learn(&p, rollover, None, None).unwrap();
            restored.learn(&p, rollover, None, None).unwrap();
        }
    }

    #[test]
    fn large_categorical_ids_do_not_overflow() {
        let mut m = MStream::new(2, 31, 0.6, 3).unwrap();
        for cat in [1e20, -1e20, 1e100, -1e100] {
            m.learn(&[1.0, cat], false, Some(&[0]), Some(&[1])).unwrap();
            let s = m
                .score(&[1.0, cat], false, 1.0, 0.0, 1.0f64.ln_1p())
                .unwrap();
            assert!(s.is_finite());
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut m = MStream::new(2, 16, 0.6, 1).unwrap();
        let bad = MStreamState {
            initialized: true,
            dim: Some(2),
            rng: (1, 1),
            samples_seen: 1,
            numeric_indices: vec![0, 1],
            categorical_indices: Vec::new(),
            numeric_min: vec![0.0], // wrong length
            numeric_max: vec![1.0, 1.0],
            numeric_current: vec![0.0; 32],
            numeric_total: vec![0.0; 32],
            cat_hash_a: Vec::new(),
            cat_hash_b: Vec::new(),
            cat_current: Vec::new(),
            cat_total: Vec::new(),
            rec_planes: vec![0.0; 16],
            rec_cat_weights: Vec::new(),
            rec_current: vec![0.0; 32],
            rec_total: vec![0.0; 32],
        };
        assert!(m.import(&bad).is_err());
        assert!(!m.initialized());

        let mut dup = bad.clone();
        dup.numeric_indices = vec![0, 0];
        dup.numeric_min = vec![0.0, 0.0];
        assert!(m.import(&dup).is_err());

        let mut inf_bounds = bad.clone();
        inf_bounds.numeric_min = vec![f64::NEG_INFINITY, 0.0];
        inf_bounds.numeric_max = vec![f64::INFINITY, 1.0];
        assert!(m.import(&inf_bounds).is_err());

        let mut inverted = bad;
        inverted.numeric_min = vec![2.0, 0.0];
        inverted.numeric_max = vec![1.0, 1.0];
        assert!(m.import(&inverted).is_err());
    }
}
