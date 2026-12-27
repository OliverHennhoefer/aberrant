//! xStream anomaly detector for feature-evolving streams, ported from
//! `aberrant/model/forest/xstream.py`.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use crate::blake2b::blake2b_u64;
use crate::rng::Rng;

/// Errors returned by [`XStream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XStreamError {
    /// A constructor parameter is out of range.
    InvalidParameter(&'static str),
    /// An event dictionary was empty.
    Empty,
    /// A feature value was NaN or infinite.
    NotFinite,
    /// A half-space chain coordinate overflowed to infinity before binning.
    Overflow,
    /// Imported state did not fit the model parameters or was inconsistent.
    InvalidState(&'static str),
}

impl fmt::Display for XStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::Overflow => f.write_str("cannot convert float infinity to integer"),
            Self::InvalidState(message) => write!(f, "Invalid forest state: {message}"),
        }
    }
}

impl std::error::Error for XStreamError {}

// Compact counter storage matching Python's `_counter_dtype(window_size)`.
#[derive(Debug, Clone)]
enum Counters {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl Counters {
    fn new(len: usize, window_size: usize) -> Self {
        if i8::try_from(window_size).is_ok() {
            Self::I8(vec![0; len])
        } else if i16::try_from(window_size).is_ok() {
            Self::I16(vec![0; len])
        } else if i32::try_from(window_size).is_ok() {
            Self::I32(vec![0; len])
        } else {
            Self::I64(vec![0; len])
        }
    }

    fn item_bytes(window_size: usize) -> usize {
        if i8::try_from(window_size).is_ok() {
            1
        } else if i16::try_from(window_size).is_ok() {
            2
        } else if i32::try_from(window_size).is_ok() {
            4
        } else {
            8
        }
    }

    fn nbytes(&self) -> usize {
        match self {
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len() * 2,
            Self::I32(v) => v.len() * 4,
            Self::I64(v) => v.len() * 8,
        }
    }

    fn clear(&mut self) {
        match self {
            Self::I8(v) => v.fill(0),
            Self::I16(v) => v.fill(0),
            Self::I32(v) => v.fill(0),
            Self::I64(v) => v.fill(0),
        }
    }

    #[inline]
    fn inc(&mut self, index: usize) {
        match self {
            Self::I8(v) => v[index] += 1,
            Self::I16(v) => v[index] += 1,
            Self::I32(v) => v[index] += 1,
            Self::I64(v) => v[index] += 1,
        }
    }

    fn to_i64_vec(&self) -> Vec<i64> {
        match self {
            Self::I8(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::I16(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::I64(v) => v.clone(),
        }
    }

    fn from_i64_slice(values: &[i64], window_size: usize) -> Result<Self, XStreamError> {
        let limit = i64::try_from(window_size).unwrap_or(i64::MAX);
        if values.iter().any(|&v| v < 0 || v > limit) {
            return Err(XStreamError::InvalidState(
                "sketch counter is out of [0, window_size]",
            ));
        }
        Ok(if i8::try_from(window_size).is_ok() {
            Self::I8(values.iter().map(|&x| x as i8).collect())
        } else if i16::try_from(window_size).is_ok() {
            Self::I16(values.iter().map(|&x| x as i16).collect())
        } else if i32::try_from(window_size).is_ok() {
            Self::I32(values.iter().map(|&x| x as i32).collect())
        } else {
            Self::I64(values.to_vec())
        })
    }
}

// O(1) bounded LRU cache for feature projections.
#[derive(Debug, Clone)]
struct LruEntry {
    key: String,
    indices: Vec<usize>,
    signs: Vec<f64>,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Debug, Clone)]
struct FeatureCache {
    capacity: Option<usize>,
    map: HashMap<String, usize>,
    entries: Vec<Option<LruEntry>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl FeatureCache {
    fn new(capacity: Option<usize>) -> Self {
        Self {
            capacity,
            map: HashMap::new(),
            entries: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let e = self.entries[idx].as_ref().expect("live entry");
            (e.prev, e.next)
        };
        if let Some(p) = prev {
            self.entries[p].as_mut().expect("prev").next = next;
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            self.entries[n].as_mut().expect("next").prev = prev;
        } else {
            self.tail = prev;
        }
        let e = self.entries[idx].as_mut().expect("live entry");
        e.prev = None;
        e.next = None;
    }

    fn push_back(&mut self, idx: usize) {
        if let Some(t) = self.tail {
            self.entries[t].as_mut().expect("tail").next = Some(idx);
            let e = self.entries[idx].as_mut().expect("live entry");
            e.prev = Some(t);
            e.next = None;
            self.tail = Some(idx);
        } else {
            let e = self.entries[idx].as_mut().expect("live entry");
            e.prev = None;
            e.next = None;
            self.head = Some(idx);
            self.tail = Some(idx);
        }
    }

    fn get_or_insert<F>(&mut self, feature: &str, build: F) -> (&[usize], &[f64])
    where
        F: FnOnce(&str) -> (Vec<usize>, Vec<f64>),
    {
        if let Some(&idx) = self.map.get(feature) {
            if self.tail != Some(idx) {
                self.detach(idx);
                self.push_back(idx);
            }
            let e = self.entries[idx].as_ref().expect("live entry");
            return (&e.indices, &e.signs);
        }

        let (indices, signs) = build(feature);
        let entry = LruEntry {
            key: feature.to_owned(),
            indices,
            signs,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.entries[slot] = Some(entry);
            slot
        } else {
            let slot = self.entries.len();
            self.entries.push(Some(entry));
            slot
        };
        self.map.insert(feature.to_owned(), idx);
        self.push_back(idx);

        if let Some(cap) = self.capacity {
            while self.map.len() > cap {
                if let Some(oldest) = self.head {
                    self.detach(oldest);
                    if let Some(removed) = self.entries[oldest].take() {
                        self.map.remove(&removed.key);
                    }
                    self.free.push(oldest);
                } else {
                    break;
                }
            }
        }
        let e = self.entries[idx].as_ref().expect("just inserted");
        (&e.indices, &e.signs)
    }
}

/// Serializable initialized state of an [`XStream`] detector.
#[derive(Debug, Clone)]
pub struct InitializedState {
    /// Per-projection-dimension half-ranges (`k`).
    pub deltamax: Vec<f64>,
    /// Split dimensions (`n_chains * depth`, row-major).
    pub chain_dims: Vec<usize>,
    /// Per-chain shifts (`n_chains * k`, row-major).
    pub shift: Vec<f64>,
    /// Hash coefficients reduced modulo `sketch_width` (`n_hashes * k`).
    pub hash_coeffs_mod: Vec<i64>,
    /// Hash offsets reduced modulo `sketch_width` (`n_chains * depth * n_hashes`).
    pub hash_offsets_mod: Vec<i64>,
    /// Current window projected points (`samples_in_window * k`) when compact.
    pub current_points: Option<Vec<f64>>,
    /// Reference window projected points (`window_size * k` if ready else empty) when compact.
    pub reference_points: Option<Vec<f64>>,
    /// Raw current counters when window points are omitted.
    pub cms_current: Option<Vec<i64>>,
    /// Raw reference counters when window points are omitted.
    pub cms_reference: Option<Vec<i64>>,
    /// Total learned events.
    pub samples_seen: usize,
    /// Events in the current window (`0..window_size`).
    pub samples_in_window: usize,
    /// Number of completed windows (`> 0` means ready).
    pub completed_windows: usize,
}

/// Serializable state of an [`XStream`] detector.
#[derive(Debug, Clone)]
pub struct XStreamState {
    /// Generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Buffered projected points before warm-up completes (`rows * k`).
    pub init_buffer: Vec<f64>,
    /// Initialized chain/sketch state, or `None` during warm-up.
    pub state: Option<InitializedState>,
}

#[derive(Debug, Clone)]
struct ChainState {
    deltamax: Vec<f64>,
    chain_dims: Vec<usize>,
    shift: Vec<f64>,
    /// Precomputed per-split parameters in `(chain, level)` order.
    prev_level: Vec<usize>,
    split_shift: Vec<f64>,
    split_deltamax: Vec<f64>,
    scaled_shift: Vec<f64>,
    /// Hash coefficients laid out in `(chain, level, hash)` order.
    split_coeffs: Vec<u64>,
    /// Hash offsets laid out in `(chain, level, hash)` order.
    hash_offsets_u64: Vec<u64>,
    hash_coeffs_mod: Vec<i64>,
    hash_offsets_mod: Vec<i64>,
    /// Precomputed `log2(1 + count)` for `0..=window_size` when bounded.
    log2_1p: Vec<f64>,
    /// Precomputed `2**(1 - (log2(1 + count) + level + 1))` table when bounded.
    score_table: Option<Vec<f64>>,
    cms_current: Counters,
    cms_reference: Counters,
    current_points: Option<Vec<f64>>,
    reference_points: Option<Vec<f64>>,
    samples_seen: usize,
    samples_in_window: usize,
    completed_windows: usize,
    /// Reusable scratch buffers for `compute_cells`.
    z_buf: Vec<f64>,
    bin_buf: Vec<u64>,
    hash_dots: Vec<u64>,
    /// Cached projected point and its flat sketch indices (`n_chains * depth * n_hashes`).
    last_point: Vec<f64>,
    last_cells: Vec<usize>,
    has_last: bool,
}

const MAX_SCORE_TABLE: usize = 1 << 16;
const EXACT_INT_LIMIT: f64 = 9_007_199_254_740_992.0; // 2^53

/// `StreamHash` and half-space-chain detector for evolving feature streams.
#[derive(Debug, Clone)]
pub struct XStream {
    k: usize,
    n_chains: usize,
    depth: usize,
    sketch_width: usize,
    n_hashes: usize,
    window_size: usize,
    warm_up: usize,
    density: f64,
    max_feature_cache_size: Option<usize>,
    feature_seed: Option<u64>,
    nnz: usize,
    rng: Rng,
    init_buffer: VecDeque<Vec<f64>>,
    state: Option<ChainState>,
    cache: FeatureCache,
    proj_buf: Vec<f64>,
}

impl XStream {
    /// Create a new detector matching Python's `XStream`.
    ///
    /// # Errors
    ///
    /// Returns [`XStreamError::InvalidParameter`] when a parameter is out of
    /// range.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches Python XStream constructor"
    )]
    pub fn new(
        k: usize,
        n_chains: usize,
        depth: usize,
        sketch_width: usize,
        n_hashes: usize,
        window_size: usize,
        warm_up: usize,
        density: f64,
        max_feature_cache_size: Option<usize>,
        feature_seed: Option<u64>,
        rng_seed: u64,
    ) -> Result<Self, XStreamError> {
        if k < 1 {
            return Err(XStreamError::InvalidParameter("k must be >= 1"));
        }
        if n_chains < 1 {
            return Err(XStreamError::InvalidParameter("n_chains must be >= 1"));
        }
        if depth < 1 {
            return Err(XStreamError::InvalidParameter("depth must be >= 1"));
        }
        if sketch_width < 1 {
            return Err(XStreamError::InvalidParameter("sketch_width must be >= 1"));
        }
        if n_hashes < 1 {
            return Err(XStreamError::InvalidParameter("n_hashes must be >= 1"));
        }
        if window_size < 1 {
            return Err(XStreamError::InvalidParameter("window_size must be >= 1"));
        }
        if warm_up < 1 {
            return Err(XStreamError::InvalidParameter("warm_up must be >= 1"));
        }
        if !(density > 0.0 && density <= 1.0) {
            return Err(XStreamError::InvalidParameter("density must be in (0, 1]"));
        }
        if let Some(cap) = max_feature_cache_size {
            if cap < 1 {
                return Err(XStreamError::InvalidParameter(
                    "max_feature_cache_size must be >= 1",
                ));
            }
        }
        let nnz = ((k as f64) * density).round_ties_even().max(1.0) as usize;
        Ok(Self {
            k,
            n_chains,
            depth,
            sketch_width,
            n_hashes,
            window_size,
            warm_up,
            density,
            max_feature_cache_size,
            feature_seed,
            nnz,
            rng: Rng::new(rng_seed),
            init_buffer: VecDeque::with_capacity(warm_up),
            state: None,
            cache: FeatureCache::new(max_feature_cache_size),
            proj_buf: vec![0.0; k],
        })
    }

    /// Projection width.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Number of chains.
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.n_chains
    }

    /// Depth per chain.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Counters per sketch row.
    #[must_use]
    pub fn sketch_width(&self) -> usize {
        self.sketch_width
    }

    /// Hash rows per count-min sketch.
    #[must_use]
    pub fn n_hashes(&self) -> usize {
        self.n_hashes
    }

    /// Window size for reference swaps.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Number of warm-up points.
    #[must_use]
    pub fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Projection density.
    #[must_use]
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Feature projection cache bound.
    #[must_use]
    pub fn max_feature_cache_size(&self) -> Option<usize> {
        self.max_feature_cache_size
    }

    /// Whether a complete reference window exists.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.completed_windows > 0)
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let required = self.warm_up.max(self.window_size);
        match &self.state {
            None => (false, self.init_buffer.len(), required),
            Some(s) => (s.completed_windows > 0, s.samples_seen, required),
        }
    }

    fn sketch_len(&self) -> usize {
        self.n_chains * self.depth * self.n_hashes * self.sketch_width
    }

    fn keeps_points(&self) -> bool {
        let sketch_bytes = self
            .sketch_len()
            .saturating_mul(Counters::item_bytes(self.window_size));
        let points_bytes = self.window_size.saturating_mul(self.k).saturating_mul(8);
        points_bytes <= sketch_bytes
    }

    fn feature_seed_u64(feature_seed: Option<u64>, feature: &str) -> u64 {
        let payload = match feature_seed {
            None => format!("none|{feature}"),
            Some(seed) => format!("{seed}|{feature}"),
        };
        blake2b_u64(payload.as_bytes())
    }

    fn validate_items(items: &[(&str, f64)]) -> Result<(), XStreamError> {
        if items.is_empty() {
            return Err(XStreamError::Empty);
        }
        for &(_, value) in items {
            if !value.is_finite() {
                return Err(XStreamError::NotFinite);
            }
        }
        Ok(())
    }

    fn project_into_buf(&mut self, items: &[(&str, f64)]) -> Result<(), XStreamError> {
        Self::validate_items(items)?;
        let k = self.k;
        let nnz = self.nnz;
        let feature_seed = self.feature_seed;
        self.proj_buf.fill(0.0);
        for &(name, value) in items {
            let (indices, signs) = self.cache.get_or_insert(name, |feat| {
                let mut local_rng = Rng::new(Self::feature_seed_u64(feature_seed, feat));
                let indices: Vec<usize> = local_rng
                    .sample(k as u64, nnz)
                    .into_iter()
                    .map(|i| i as usize)
                    .collect();
                let signs: Vec<f64> = (0..nnz)
                    .map(|_| if local_rng.below(2) == 0 { -1.0 } else { 1.0 })
                    .collect();
                (indices, signs)
            });
            for (&idx, &sign) in indices.iter().zip(signs.iter()) {
                self.proj_buf[idx] += value * sign;
            }
        }
        if !self.proj_buf.iter().all(|v| v.is_finite()) {
            return Err(XStreamError::Overflow);
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "builds all derived ChainState lookup tables together"
    )]
    fn build_chain_state(
        k: usize,
        n_chains: usize,
        depth: usize,
        n_hashes: usize,
        window_size: usize,
        deltamax: Vec<f64>,
        chain_dims: Vec<usize>,
        shift: Vec<f64>,
        hash_coeffs_mod: Vec<i64>,
        hash_offsets_mod: Vec<i64>,
        cms_current: Counters,
        cms_reference: Counters,
        current_points: Option<Vec<f64>>,
        reference_points: Option<Vec<f64>>,
        samples_seen: usize,
        samples_in_window: usize,
        completed_windows: usize,
    ) -> Result<ChainState, XStreamError> {
        let n_splits = n_chains * depth;
        let mut prev_level = vec![usize::MAX; n_splits];
        let mut split_shift = Vec::with_capacity(n_splits);
        let mut split_deltamax = Vec::with_capacity(n_splits);
        let mut scaled_shift = Vec::with_capacity(n_splits);
        let mut split_coeffs = Vec::with_capacity(n_splits * n_hashes);
        let mut last_seen = vec![usize::MAX; k];

        for c in 0..n_chains {
            last_seen.fill(usize::MAX);
            for level in 0..depth {
                let split_idx = c * depth + level;
                let dim = chain_dims[split_idx];
                prev_level[split_idx] = last_seen[dim];
                last_seen[dim] = level;
                let sh = shift[c * k + dim];
                let dm = deltamax[dim];
                split_shift.push(sh);
                split_deltamax.push(dm);
                scaled_shift.push(sh / dm);
                for h in 0..n_hashes {
                    split_coeffs.push(hash_coeffs_mod[h * k + dim] as u64);
                }
            }
        }
        let hash_offsets_u64: Vec<u64> = hash_offsets_mod.iter().map(|&v| v as u64).collect();
        let stride = window_size.checked_add(1).ok_or(XStreamError::Overflow)?;
        let log2_len = stride.min(MAX_SCORE_TABLE);
        let log2_1p: Vec<f64> = (0..log2_len).map(|c| (1.0 + (c as f64)).log2()).collect();
        let score_table = if depth.saturating_mul(stride) <= MAX_SCORE_TABLE {
            let mut table = Vec::with_capacity(depth * stride);
            for level in 0..depth {
                let level_f = (level + 1) as f64;
                for &log_c in &log2_1p {
                    table.push(super::isolation_score(1.0 - (log_c + level_f)));
                }
            }
            Some(table)
        } else {
            None
        };
        let total_cells = n_splits * n_hashes;
        Ok(ChainState {
            deltamax,
            chain_dims,
            shift,
            prev_level,
            split_shift,
            split_deltamax,
            scaled_shift,
            split_coeffs,
            hash_offsets_u64,
            hash_coeffs_mod,
            hash_offsets_mod,
            log2_1p,
            score_table,
            cms_current,
            cms_reference,
            current_points,
            reference_points,
            samples_seen,
            samples_in_window,
            completed_windows,
            z_buf: vec![0.0; depth],
            bin_buf: vec![0; depth],
            hash_dots: vec![0; n_hashes],
            last_point: Vec::with_capacity(k),
            last_cells: vec![0; total_cells],
            has_last: false,
        })
    }

    fn create_state(&self, buffered: &[&[f64]], rng: &mut Rng) -> Result<ChainState, XStreamError> {
        let k = self.k;
        let mut min_col = buffered[0].to_vec();
        let mut max_col = buffered[0].to_vec();
        for row in buffered.iter().skip(1) {
            for d in 0..k {
                if row[d] < min_col[d] {
                    min_col[d] = row[d];
                }
                if row[d] > max_col[d] {
                    max_col[d] = row[d];
                }
            }
        }
        let deltamax: Vec<f64> = (0..k)
            .map(|d| {
                let half = (max_col[d] - min_col[d]) / 2.0;
                if half <= 0.0 { 1.0 } else { half }
            })
            .collect();

        let n_chains = self.n_chains;
        let depth = self.depth;
        let n_hashes = self.n_hashes;
        let width = self.sketch_width as i64;

        let chain_dims: Vec<usize> = (0..n_chains * depth)
            .map(|_| rng.below(k as u64) as usize)
            .collect();
        let mut shift = Vec::with_capacity(n_chains * k);
        for _ in 0..n_chains {
            for &dm in &deltamax {
                shift.push(rng.random() * dm);
            }
        }
        let max_i32 = i64::from(i32::MAX);
        let hash_coeffs_mod: Vec<i64> = (0..n_hashes * k)
            .map(|_| rng.integers(1, max_i32) % width)
            .collect();
        let hash_offsets_mod: Vec<i64> = (0..n_chains * depth * n_hashes)
            .map(|_| rng.integers(0, max_i32) % width)
            .collect();

        let sketch_len = self.sketch_len();
        let cms_current = Counters::new(sketch_len, self.window_size);
        let cms_reference = Counters::new(sketch_len, self.window_size);
        let keeps = self.window_size.saturating_mul(k).saturating_mul(8) <= cms_current.nbytes();
        Self::build_chain_state(
            k,
            n_chains,
            depth,
            n_hashes,
            self.window_size,
            deltamax,
            chain_dims,
            shift,
            hash_coeffs_mod,
            hash_offsets_mod,
            cms_current,
            cms_reference,
            keeps.then(|| vec![0.0; self.window_size * k]),
            keeps.then(|| vec![0.0; self.window_size * k]),
            0,
            0,
            0,
        )
    }

    fn compute_cells(
        n_chains: usize,
        depth: usize,
        n_hashes: usize,
        sketch_width: usize,
        state: &mut ChainState,
        y: &[f64],
    ) -> Result<(), XStreamError> {
        if state.has_last
            && state.last_point.len() == y.len()
            && state
                .last_point
                .iter()
                .zip(y.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Ok(());
        }
        // A later split can overflow after earlier cells have been overwritten.
        // Only publish this cache again once every chain has succeeded.
        state.has_last = false;
        let width = sketch_width as u64;
        let signed_width = sketch_width as i64;
        let width_f = sketch_width as f64;
        let pow2 = sketch_width.is_power_of_two();
        let mask = width - 1;
        let fits_u64_mul = width <= (1u64 << 31);

        let mut row_start = 0usize;
        for c in 0..n_chains {
            state.hash_dots.fill(0);
            let chain_base = c * depth;
            for level in 0..depth {
                let split_idx = chain_base + level;
                let prev_lvl = state.prev_level[split_idx];
                let z_val = if prev_lvl == usize::MAX {
                    let dim = state.chain_dims[split_idx];
                    (y[dim] + state.split_shift[split_idx]) / state.split_deltamax[split_idx]
                } else {
                    2.0 * state.z_buf[prev_lvl] - state.scaled_shift[split_idx]
                };
                state.z_buf[level] = z_val;
                let bin_f = z_val.floor();
                if !bin_f.is_finite() {
                    return Err(XStreamError::Overflow);
                }

                let reduced_bin = if pow2 {
                    if bin_f.abs() < EXACT_INT_LIMIT {
                        ((bin_f as i64) as u64) & mask
                    } else {
                        (((bin_f % width_f) as i64) as u64) & mask
                    }
                } else if bin_f.abs() < EXACT_INT_LIMIT {
                    (bin_f as i64).rem_euclid(signed_width) as u64
                } else {
                    ((bin_f % width_f) as i64).rem_euclid(signed_width) as u64
                };
                state.bin_buf[level] = reduced_bin;

                let prev_bin = if prev_lvl == usize::MAX {
                    0
                } else {
                    state.bin_buf[prev_lvl]
                };
                let offset_base = split_idx * n_hashes;

                if pow2 {
                    let step = reduced_bin.wrapping_sub(prev_bin) & mask;
                    for h in 0..n_hashes {
                        let idx = offset_base + h;
                        let dot = state.hash_dots[h]
                            .wrapping_add(step.wrapping_mul(state.split_coeffs[idx]))
                            & mask;
                        state.hash_dots[h] = dot;
                        let bucket = ((dot + state.hash_offsets_u64[idx]) & mask) as usize;
                        state.last_cells[idx] = row_start + bucket;
                        row_start += sketch_width;
                    }
                } else {
                    let step = if reduced_bin >= prev_bin {
                        reduced_bin - prev_bin
                    } else {
                        reduced_bin + width - prev_bin
                    };
                    for h in 0..n_hashes {
                        let idx = offset_base + h;
                        let coeff = state.split_coeffs[idx];
                        let dot = if fits_u64_mul {
                            (state.hash_dots[h] + step * coeff) % width
                        } else {
                            ((u128::from(state.hash_dots[h])
                                + u128::from(step) * u128::from(coeff))
                                % u128::from(width)) as u64
                        };
                        state.hash_dots[h] = dot;
                        let sum = dot + state.hash_offsets_u64[idx];
                        let bucket = if sum >= width {
                            (sum - width) as usize
                        } else {
                            sum as usize
                        };
                        state.last_cells[idx] = row_start + bucket;
                        row_start += sketch_width;
                    }
                }
            }
        }
        state.last_point.clear();
        state.last_point.extend_from_slice(y);
        state.has_last = true;
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "avoids borrowing self while mutating state"
    )]
    fn learn_projected_into(
        k: usize,
        n_chains: usize,
        depth: usize,
        n_hashes: usize,
        sketch_width: usize,
        window_size: usize,
        state: &mut ChainState,
        y: &[f64],
    ) -> Result<(), XStreamError> {
        Self::compute_cells(n_chains, depth, n_hashes, sketch_width, state, y)?;
        match &mut state.cms_current {
            Counters::I8(v) => {
                for &cell in &state.last_cells {
                    v[cell] += 1;
                }
            }
            Counters::I16(v) => {
                for &cell in &state.last_cells {
                    v[cell] += 1;
                }
            }
            Counters::I32(v) => {
                for &cell in &state.last_cells {
                    v[cell] += 1;
                }
            }
            Counters::I64(v) => {
                for &cell in &state.last_cells {
                    v[cell] += 1;
                }
            }
        }
        if let Some(points) = state.current_points.as_mut() {
            let start = state.samples_in_window * k;
            points[start..start + k].copy_from_slice(y);
        }
        state.samples_seen += 1;
        state.samples_in_window += 1;
        if state.samples_in_window >= window_size {
            std::mem::swap(&mut state.cms_reference, &mut state.cms_current);
            std::mem::swap(&mut state.reference_points, &mut state.current_points);
            state.cms_current.clear();
            state.samples_in_window = 0;
            state.completed_windows += 1;
        }
        Ok(())
    }

    /// Update the detector with one `(feature, value)` slice.
    ///
    /// # Errors
    ///
    /// Returns [`XStreamError`] if empty, non-finite, or overflowing during binning.
    pub fn learn(&mut self, items: &[(&str, f64)]) -> Result<(), XStreamError> {
        self.project_into_buf(items)?;
        if let Some(state) = self.state.as_mut() {
            return Self::learn_projected_into(
                self.k,
                self.n_chains,
                self.depth,
                self.n_hashes,
                self.sketch_width,
                self.window_size,
                state,
                &self.proj_buf,
            );
        }
        let new_point = self.proj_buf.clone();
        if self.init_buffer.len() < self.warm_up - 1 {
            self.init_buffer.push_back(new_point);
            return Ok(());
        }
        let mut candidate_rng = self.rng.clone();
        let skip = usize::from(self.init_buffer.len() == self.warm_up);
        let mut buffered: Vec<&[f64]> = self
            .init_buffer
            .iter()
            .skip(skip)
            .map(Vec::as_slice)
            .collect();
        buffered.push(new_point.as_slice());
        let mut state = self.create_state(&buffered, &mut candidate_rng)?;
        for point in &buffered {
            Self::learn_projected_into(
                self.k,
                self.n_chains,
                self.depth,
                self.n_hashes,
                self.sketch_width,
                self.window_size,
                &mut state,
                point,
            )?;
        }
        self.rng = candidate_rng;
        self.state = Some(state);
        self.init_buffer.clear();
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "hoists counter type dispatch outside the chain loop"
    )]
    fn score_with_counters<T: Copy + Into<i64>>(
        counters: &[T],
        last_cells: &[usize],
        n_chains: usize,
        depth: usize,
        n_hashes: usize,
        log2_1p: &[f64],
        score_table: Option<&[f64]>,
        stride: usize,
    ) -> f64 {
        let mut total = 0.0;
        let chain_stride = depth * n_hashes;
        for c in 0..n_chains {
            let mut best_score = f64::INFINITY;
            let mut best_level = 0usize;
            let mut best_count = 0usize;
            let chain_base = c * chain_stride;
            for level in 0..depth {
                let base = chain_base + level * n_hashes;
                let mut min_count = counters[last_cells[base]].into();
                for h in 1..n_hashes {
                    let cnt = counters[last_cells[base + h]].into();
                    if cnt < min_count {
                        min_count = cnt;
                    }
                }
                let mc = min_count as usize;
                let log_c = if mc < log2_1p.len() {
                    log2_1p[mc]
                } else {
                    (1.0 + (mc as f64)).log2()
                };
                let level_score = log_c + ((level + 1) as f64);
                if level_score < best_score {
                    best_score = level_score;
                    best_level = level;
                    best_count = mc;
                }
            }
            total += if let Some(table) = score_table {
                table[best_level * stride + best_count]
            } else {
                super::isolation_score(1.0 - best_score)
            };
        }
        (total / (n_chains as f64)).clamp(0.0, 1.0)
    }

    /// Score one `(feature, value)` slice in `[0, 1]` without modifying learned counts.
    ///
    /// # Errors
    ///
    /// Returns [`XStreamError`] if empty, non-finite, or overflowing during binning.
    pub fn score(&mut self, items: &[(&str, f64)]) -> Result<f64, XStreamError> {
        Self::validate_items(items)?;
        if !self.ready() {
            return Ok(0.0);
        }
        self.project_into_buf(items)?;
        let stride = self
            .window_size
            .checked_add(1)
            .ok_or(XStreamError::Overflow)?;
        let Some(state) = self.state.as_mut() else {
            return Ok(0.0);
        };
        Self::compute_cells(
            self.n_chains,
            self.depth,
            self.n_hashes,
            self.sketch_width,
            state,
            &self.proj_buf,
        )?;
        let table = state.score_table.as_deref();
        let score = match &state.cms_reference {
            Counters::I8(v) => Self::score_with_counters(
                v,
                &state.last_cells,
                self.n_chains,
                self.depth,
                self.n_hashes,
                &state.log2_1p,
                table,
                stride,
            ),
            Counters::I16(v) => Self::score_with_counters(
                v,
                &state.last_cells,
                self.n_chains,
                self.depth,
                self.n_hashes,
                &state.log2_1p,
                table,
                stride,
            ),
            Counters::I32(v) => Self::score_with_counters(
                v,
                &state.last_cells,
                self.n_chains,
                self.depth,
                self.n_hashes,
                &state.log2_1p,
                table,
                stride,
            ),
            Counters::I64(v) => Self::score_with_counters(
                v,
                &state.last_cells,
                self.n_chains,
                self.depth,
                self.n_hashes,
                &state.log2_1p,
                table,
                stride,
            ),
        };
        Ok(score)
    }

    /// Export state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> XStreamState {
        let init_buffer: Vec<f64> = self.init_buffer.iter().flatten().copied().collect();
        let state = self.state.as_ref().map(|s| {
            let (current_points, reference_points, cms_current, cms_reference) =
                if let (Some(cp), Some(rp)) = (&s.current_points, &s.reference_points) {
                    let cur = cp[..s.samples_in_window * self.k].to_vec();
                    let refp = if s.completed_windows > 0 {
                        rp.clone()
                    } else {
                        Vec::new()
                    };
                    (Some(cur), Some(refp), None, None)
                } else {
                    (
                        None,
                        None,
                        Some(s.cms_current.to_i64_vec()),
                        Some(s.cms_reference.to_i64_vec()),
                    )
                };
            InitializedState {
                deltamax: s.deltamax.clone(),
                chain_dims: s.chain_dims.clone(),
                shift: s.shift.clone(),
                hash_coeffs_mod: s.hash_coeffs_mod.clone(),
                hash_offsets_mod: s.hash_offsets_mod.clone(),
                current_points,
                reference_points,
                cms_current,
                cms_reference,
                samples_seen: s.samples_seen,
                samples_in_window: s.samples_in_window,
                completed_windows: s.completed_windows,
            }
        });
        XStreamState {
            rng: self.rng.state(),
            init_buffer,
            state,
        }
    }

    /// Replace learned state with `exported` from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`XStreamError::InvalidState`] without modifying the detector if
    /// `exported` is inconsistent.
    pub fn import(&mut self, exported: &XStreamState) -> Result<(), XStreamError> {
        let invalid = XStreamError::InvalidState;
        let k = self.k;
        if exported.init_buffer.len() % k != 0
            || !exported.init_buffer.iter().all(|v| v.is_finite())
        {
            return Err(invalid("init_buffer does not hold finite k-wide points"));
        }
        let init_rows = exported.init_buffer.len() / k;
        if init_rows > self.warm_up {
            return Err(invalid("init_buffer exceeds warm_up"));
        }
        let chain_state = match &exported.state {
            None => None,
            Some(s) => {
                if init_rows != 0 {
                    return Err(invalid("init_buffer must be empty once initialized"));
                }
                Some(self.build_imported_state(s)?)
            }
        };
        self.rng.set_state(exported.rng.0, exported.rng.1);
        self.init_buffer = exported
            .init_buffer
            .chunks(k)
            .map(<[f64]>::to_vec)
            .collect();
        self.state = chain_state;
        self.cache = FeatureCache::new(self.max_feature_cache_size);
        Ok(())
    }

    fn build_imported_state(&self, s: &InitializedState) -> Result<ChainState, XStreamError> {
        let invalid = XStreamError::InvalidState;
        let k = self.k;
        let n_chains = self.n_chains;
        let depth = self.depth;
        let n_hashes = self.n_hashes;
        let width = self.sketch_width as i64;

        if s.deltamax.len() != k
            || !s.deltamax.iter().all(|v| v.is_finite() && *v > 0.0)
            || s.chain_dims.len() != n_chains * depth
            || s.chain_dims.iter().any(|&d| d >= k)
            || s.shift.len() != n_chains * k
            || !s.shift.iter().all(|v| v.is_finite())
            || s.hash_coeffs_mod.len() != n_hashes * k
            || s.hash_coeffs_mod.iter().any(|&v| v < 0 || v >= width)
            || s.hash_offsets_mod.len() != n_chains * depth * n_hashes
            || s.hash_offsets_mod.iter().any(|&v| v < 0 || v >= width)
            || s.samples_in_window >= self.window_size
        {
            return Err(invalid("initialized parameters do not fit this XStream"));
        }
        let sketch_len = self.sketch_len();
        let keeps = self.keeps_points();

        let (cms_current, cms_reference, current_points, reference_points) =
            if let (Some(cp), Some(rp)) = (&s.current_points, &s.reference_points) {
                if cp.len() != s.samples_in_window * k
                    || !cp.iter().all(|v| v.is_finite())
                    || !rp.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("window points do not match samples_in_window"));
                }
                let expected_ref = if s.completed_windows > 0 {
                    self.window_size * k
                } else {
                    0
                };
                if rp.len() != expected_ref {
                    return Err(invalid("reference points do not match completed_windows"));
                }
                let mut cur_buf = vec![0.0; self.window_size * k];
                cur_buf[..cp.len()].copy_from_slice(cp);
                let mut ref_buf = vec![0.0; self.window_size * k];
                if !rp.is_empty() {
                    ref_buf.copy_from_slice(rp);
                }
                (
                    Counters::new(sketch_len, self.window_size),
                    Counters::new(sketch_len, self.window_size),
                    keeps.then_some(cur_buf),
                    keeps.then_some(ref_buf),
                )
            } else if let (Some(cc), Some(cr)) = (&s.cms_current, &s.cms_reference) {
                if cc.len() != sketch_len || cr.len() != sketch_len {
                    return Err(invalid("sketch length does not match parameters"));
                }
                (
                    Counters::from_i64_slice(cc, self.window_size)?,
                    Counters::from_i64_slice(cr, self.window_size)?,
                    None,
                    None,
                )
            } else {
                return Err(invalid("state lacks both window points and sketches"));
            };

        let mut built = Self::build_chain_state(
            k,
            n_chains,
            depth,
            n_hashes,
            self.window_size,
            s.deltamax.clone(),
            s.chain_dims.clone(),
            s.shift.clone(),
            s.hash_coeffs_mod.clone(),
            s.hash_offsets_mod.clone(),
            cms_current,
            cms_reference,
            current_points,
            reference_points,
            s.samples_seen,
            s.samples_in_window,
            s.completed_windows,
        )?;

        if let (Some(cp), Some(rp)) = (&s.current_points, &s.reference_points) {
            self.recount_points(&mut built, cp, rp)?;
        }
        Ok(built)
    }

    fn recount_points(
        &self,
        built: &mut ChainState,
        cur_points: &[f64],
        ref_points: &[f64],
    ) -> Result<(), XStreamError> {
        for point in cur_points.chunks_exact(self.k) {
            Self::compute_cells(
                self.n_chains,
                self.depth,
                self.n_hashes,
                self.sketch_width,
                built,
                point,
            )?;
            for &cell in &built.last_cells {
                built.cms_current.inc(cell);
            }
        }
        for point in ref_points.chunks_exact(self.k) {
            Self::compute_cells(
                self.n_chains,
                self.depth,
                self.n_hashes,
                self.sketch_width,
                built,
                point,
            )?;
            for &cell in &built.last_cells {
                built.cms_reference.inc(cell);
            }
        }
        built.has_last = false;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn imported_state_continues_exactly_both_compact_and_sketch() {
        let mut rng = Rng::new(7);
        let events: Vec<Vec<(&str, f64)>> = (0..120)
            .map(|_| {
                vec![
                    ("a", rng.standard_normal()),
                    ("b", rng.standard_normal()),
                    ("c", rng.standard_normal()),
                ]
            })
            .collect();
        for (sketch_width, window_size) in [(128, 16), (4, 32)] {
            for stop in [0, 5, 16, 40] {
                let mut orig = XStream::new(
                    8,
                    4,
                    4,
                    sketch_width,
                    2,
                    window_size,
                    12,
                    0.5,
                    Some(16),
                    Some(42),
                    42,
                )
                .unwrap();
                for e in &events[..stop] {
                    orig.learn(e).unwrap();
                }
                let mut restored = XStream::new(
                    8,
                    4,
                    4,
                    sketch_width,
                    2,
                    window_size,
                    12,
                    0.5,
                    Some(16),
                    Some(42),
                    999,
                )
                .unwrap();
                restored.import(&orig.export()).unwrap();
                for e in &events[stop..] {
                    assert_eq!(restored.score(e).unwrap(), orig.score(e).unwrap());
                    orig.learn(e).unwrap();
                    restored.learn(e).unwrap();
                }
            }
        }
    }

    #[test]
    fn feature_seed_respects_none_vs_some() {
        assert_ne!(
            XStream::feature_seed_u64(None, "x"),
            XStream::feature_seed_u64(Some(42), "x")
        );
    }

    #[test]
    fn projection_overflow_returns_error_without_state_change() {
        let mut model = XStream::new(1, 2, 3, 8, 2, 2, 2, 1.0, None, Some(1), 7).unwrap();
        for v in [0.0, 1.0, 0.2, 0.8] {
            model.learn(&[("a", v)]).unwrap();
        }
        let before = model.export();
        let overflow_items = [("a", 1e308), ("a", 1e308)];
        assert_eq!(model.learn(&overflow_items), Err(XStreamError::Overflow));
        assert_eq!(model.score(&overflow_items), Err(XStreamError::Overflow));
        let after = model.export();
        assert_eq!(after.rng, before.rng);
        assert_eq!(after.init_buffer, before.init_buffer);
        assert_eq!(
            after.state.as_ref().unwrap().samples_seen,
            before.state.as_ref().unwrap().samples_seen
        );
    }

    #[test]
    fn score_before_ready_validates_without_populating_cache() {
        let mut model = XStream::new(4, 2, 3, 8, 2, 4, 2, 0.5, None, Some(5), 9).unwrap();
        assert_eq!(model.score(&[]), Err(XStreamError::Empty));
        assert_eq!(
            model.score(&[("x", f64::NAN)]),
            Err(XStreamError::NotFinite)
        );
        assert_eq!(model.score(&[("x", 1.0)]), Ok(0.0));
        assert!(model.cache.map.is_empty());

        model.learn(&[("a", 0.0)]).unwrap();
        model.learn(&[("a", 1.0)]).unwrap();
        assert!(!model.ready());
        let cached_before = model.cache.map.len();
        assert_eq!(model.score(&[("unseen", 1.0)]), Ok(0.0));
        assert_eq!(model.cache.map.len(), cached_before);
    }

    #[test]
    fn warmup_overflow_leaves_rng_buffer_and_state_unchanged() {
        let mut model = XStream::new(1, 1, 1025, 8, 1, 2, 2, 1.0, None, Some(42), 7).unwrap();
        model.learn(&[("x", 0.0)]).unwrap();
        let rng_before = model.rng.state();
        let buffer_before = model.init_buffer.clone();
        assert_eq!(model.learn(&[("x", 1.0)]), Err(XStreamError::Overflow));
        assert_eq!(model.rng.state(), rng_before);
        assert_eq!(model.init_buffer, buffer_before);
        assert!(model.state.is_none());
    }

    #[test]
    fn window_size_max_is_rejected_without_wrapping() {
        let mut model = XStream::new(1, 1, 1, 1, 1, usize::MAX, 1, 1.0, None, Some(1), 1).unwrap();
        assert_eq!(model.learn(&[("x", 1.0)]), Err(XStreamError::Overflow));
        assert!(model.state.is_none());
        assert!(model.init_buffer.is_empty());
    }
}
