//! Half-Space Trees (HST) for streaming anomaly detection, ported from
//! `aberrant/model/forest/halfspace.py`.
//!
//! Every tree is a complete binary tree of fixed `height` stored in flat
//! heap-indexed arrays (`left = 2 * i + 1`, `right = 2 * i + 2`), so traversal
//! touches contiguous memory with zero pointer chasing and scores and feature
//! attributions match Python bit for bit.

use std::fmt;

use crate::rng::Rng;

/// Errors returned by [`HalfSpaceTrees`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HstError {
    /// A constructor parameter is out of range.
    InvalidParameter(&'static str),
    /// A point had no features.
    Empty,
    /// A point's width differed from the first learned point.
    Dimension {
        /// Width established by the first learned point.
        expected: usize,
        /// Width of the rejected point.
        got: usize,
    },
    /// A point held a NaN or infinite coordinate.
    NotFinite,
    /// Imported state did not fit the forest parameters or was inconsistent.
    InvalidState(&'static str),
}

impl fmt::Display for HstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(message) => write!(f, "Invalid forest state: {message}"),
        }
    }
}

impl std::error::Error for HstError {}

/// Serializable state of a [`HalfSpaceTrees`] detector shared with Python.
#[derive(Debug, Clone)]
pub struct ForestState {
    /// Feature count once established, or `None` before the first point.
    pub dim: Option<usize>,
    /// Generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Whether trees have been built.
    pub initialized: bool,
    /// Samples observed in the current learning window.
    pub samples_in_window: usize,
    /// Samples in the active reference window (`0` before the first pivot).
    pub reference_window_size: usize,
    /// Per-tree workspace lower bounds (`n_trees * dim`) when initialized.
    pub workspaces_lower: Vec<f64>,
    /// Per-tree workspace upper bounds (`n_trees * dim`) when initialized.
    pub workspaces_upper: Vec<f64>,
    /// Internal split features in heap order (`n_trees * (2**height - 1)`).
    pub features: Vec<i64>,
    /// Internal split thresholds in heap order (`n_trees * (2**height - 1)`).
    pub thresholds: Vec<f64>,
    /// Learning masses in heap order (`n_trees * (2**(height + 1) - 1)`).
    pub l_mass: Vec<u64>,
    /// Reference masses in heap order (`n_trees * (2**(height + 1) - 1)`).
    pub r_mass: Vec<u64>,
}

/// Half-Space Trees ensemble for streaming anomaly detection.
#[derive(Debug, Clone)]
pub struct HalfSpaceTrees {
    n_trees: usize,
    height: usize,
    window_size: usize,
    internal_per_tree: usize,
    nodes_per_tree: usize,
    dim: Option<usize>,
    rng: Rng,
    initialized: bool,
    samples_in_window: usize,
    reference_window_size: usize,
    workspaces_lower: Vec<f64>,
    workspaces_upper: Vec<f64>,
    features: Vec<u32>,
    thresholds: Vec<f64>,
    l_mass: Vec<u64>,
    r_mass: Vec<u64>,
}

impl HalfSpaceTrees {
    /// Create a new detector matching Python's `HalfSpaceTrees`.
    ///
    /// # Errors
    ///
    /// Returns [`HstError::InvalidParameter`] when a parameter is out of range.
    pub fn new(
        n_trees: usize,
        height: usize,
        window_size: usize,
        seed: u64,
    ) -> Result<Self, HstError> {
        if n_trees < 1 {
            return Err(HstError::InvalidParameter(
                "n_trees must be a positive integer",
            ));
        }
        if height < 1 {
            return Err(HstError::InvalidParameter(
                "height must be a positive integer",
            ));
        }
        if window_size < 1 {
            return Err(HstError::InvalidParameter(
                "window_size must be a positive integer",
            ));
        }
        if height >= usize::BITS as usize - 1 {
            return Err(HstError::InvalidParameter("height is too large"));
        }
        let nodes_per_tree = (1usize << (height + 1)) - 1;
        let internal_per_tree = (1usize << height) - 1;
        if n_trees.checked_mul(nodes_per_tree).is_none() {
            return Err(HstError::InvalidParameter(
                "n_trees * 2**(height + 1) overflows",
            ));
        }
        Ok(Self {
            n_trees,
            height,
            window_size,
            internal_per_tree,
            nodes_per_tree,
            dim: None,
            rng: Rng::new(seed),
            initialized: false,
            samples_in_window: 0,
            reference_window_size: 0,
            workspaces_lower: Vec::new(),
            workspaces_upper: Vec::new(),
            features: Vec::new(),
            thresholds: Vec::new(),
            l_mass: Vec::new(),
            r_mass: Vec::new(),
        })
    }

    /// Number of trees in the ensemble.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Depth of each complete binary tree.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Samples per reference window.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Whether the first reference window has completed.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.initialized && self.reference_window_size > 0
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let ready = self.ready();
        let observed = if ready {
            self.window_size
        } else {
            self.samples_in_window
        };
        (ready, observed, self.window_size)
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), HstError> {
        if values.is_empty() {
            return Err(HstError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(HstError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(HstError::NotFinite);
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "passes reusable scratch slices through preorder recursion"
    )]
    fn build_subtree(
        rng: &mut Rng,
        dim: usize,
        height: usize,
        ibase: usize,
        idx: usize,
        depth: usize,
        lower: &mut [f64],
        upper: &mut [f64],
        features: &mut [u32],
        thresholds: &mut [f64],
    ) {
        if depth >= height {
            return;
        }
        let feature = rng.below(dim as u64) as usize;
        #[allow(
            clippy::manual_midpoint,
            reason = "must match Python's (lower + upper) / 2.0 rounding"
        )]
        let threshold = (lower[feature] + upper[feature]) / 2.0;
        features[ibase + idx] = feature as u32;
        thresholds[ibase + idx] = threshold;

        let saved_upper = upper[feature];
        upper[feature] = threshold;
        Self::build_subtree(
            rng,
            dim,
            height,
            ibase,
            2 * idx + 1,
            depth + 1,
            lower,
            upper,
            features,
            thresholds,
        );
        upper[feature] = saved_upper;

        let saved_lower = lower[feature];
        lower[feature] = threshold;
        Self::build_subtree(
            rng,
            dim,
            height,
            ibase,
            2 * idx + 2,
            depth + 1,
            lower,
            upper,
            features,
            thresholds,
        );
        lower[feature] = saved_lower;
    }

    fn initialize_trees(&mut self, dim: usize) {
        let total_internal = self.n_trees * self.internal_per_tree;
        let total_nodes = self.n_trees * self.nodes_per_tree;
        let mut workspaces_lower = Vec::with_capacity(self.n_trees * dim);
        let mut workspaces_upper = Vec::with_capacity(self.n_trees * dim);
        let mut features = vec![0u32; total_internal];
        let mut thresholds = vec![0.0f64; total_internal];
        let mut lower = vec![0.0f64; dim];
        let mut upper = vec![0.0f64; dim];

        for t in 0..self.n_trees {
            for f in 0..dim {
                let center = self.rng.uniform(0.0, 1.0);
                let half_width = 2.0 * center.max(1.0 - center);
                lower[f] = center - half_width;
                upper[f] = center + half_width;
            }
            workspaces_lower.extend_from_slice(&lower);
            workspaces_upper.extend_from_slice(&upper);
            Self::build_subtree(
                &mut self.rng,
                dim,
                self.height,
                t * self.internal_per_tree,
                0,
                0,
                &mut lower,
                &mut upper,
                &mut features,
                &mut thresholds,
            );
        }

        self.workspaces_lower = workspaces_lower;
        self.workspaces_upper = workspaces_upper;
        self.features = features;
        self.thresholds = thresholds;
        self.l_mass = vec![0u64; total_nodes];
        self.r_mass = vec![0u64; total_nodes];
        self.initialized = true;
    }

    /// Update mass counters along each tree's path to `values`, pivoting at
    /// window boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`HstError`] if empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), HstError> {
        self.validate_values(values)?;
        if self.dim.is_none() {
            self.dim = Some(values.len());
        }
        if !self.initialized {
            self.initialize_trees(values.len());
        }

        for t in 0..self.n_trees {
            let base = t * self.nodes_per_tree;
            let mut idx = 0;
            for _ in 0..self.height {
                self.l_mass[base + idx] += 1;
                (_, idx) = self.branch(values, t, idx);
            }
            self.l_mass[base + idx] += 1;
        }

        self.samples_in_window += 1;
        if self.samples_in_window >= self.window_size {
            self.reference_window_size = self.samples_in_window;
            std::mem::swap(&mut self.r_mass, &mut self.l_mass);
            self.l_mass.fill(0);
            self.samples_in_window = 0;
        }
        Ok(())
    }

    // Learning, scoring and attribution take the same child at equality.
    fn branch(&self, values: &[f64], tree: usize, node: usize) -> (usize, usize) {
        let i = tree * self.internal_per_tree + node;
        let feature = self.features[i] as usize;
        let child = if values[feature] < self.thresholds[i] {
            2 * node + 1
        } else {
            2 * node + 2
        };
        (feature, child)
    }

    fn max_score(&self) -> f64 {
        // Construction checks n_trees * (2^(height + 1) - 1) fits in usize.
        // Multiplying the smaller leaf count by a window size fits in u128.
        let leaves = self.n_trees << self.height;
        (leaves as u128 * self.reference_window_size as u128) as f64
    }

    // Attribution uses the drop in weighted mass at each split. Scoring
    // needs just the last mass on each path, with the same stopping rule.
    // Scaling an integer mass by 2^depth only changes its exponent, so
    // converting before scaling rounds exactly as converting the product.
    #[inline]
    fn walk(&self, values: &[f64], mut shares: Option<&mut [f64]>) -> f64 {
        let size_limit = 0.1 * (self.window_size as f64);
        let mut total = 0.0;
        for t in 0..self.n_trees {
            let base = t * self.nodes_per_tree;
            let mut idx = 0;
            let mut weight = 1.0;
            for _ in 0..self.height {
                let mass = self.r_mass[base + idx] as f64;
                if mass <= size_limit {
                    break;
                }
                let (feat, next) = self.branch(values, t, idx);
                idx = next;
                if let Some(shares) = shares.as_deref_mut() {
                    let child = self.r_mass[base + idx] as f64;
                    shares[feat] += mass * weight - child * (2.0 * weight);
                }
                weight *= 2.0;
            }
            total += self.r_mass[base + idx] as f64 * weight;
        }
        total
    }

    /// Compute the normalized anomaly score in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`HstError`] if empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, HstError> {
        self.validate_values(values)?;
        if !self.ready() {
            return Ok(0.0);
        }
        let total = self.walk(values, None);
        Ok((1.0 - total / self.max_score()).clamp(0.0, 1.0))
    }

    /// Return each feature's share of `score(values)` above its baseline.
    ///
    /// # Errors
    ///
    /// Returns [`HstError`] if empty, non-finite, or mismatched in width.
    pub fn attribute(&self, values: &[f64]) -> Result<Vec<f64>, HstError> {
        self.validate_values(values)?;
        let mut shares = vec![0.0f64; values.len()];
        if !self.ready() {
            return Ok(shares);
        }
        self.walk(values, Some(&mut shares));
        let total = self.max_score();
        for share in &mut shares {
            *share /= total;
        }
        Ok(shares)
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> ForestState {
        ForestState {
            dim: self.dim,
            rng: self.rng.state(),
            initialized: self.initialized,
            samples_in_window: self.samples_in_window,
            reference_window_size: self.reference_window_size,
            workspaces_lower: self.workspaces_lower.clone(),
            workspaces_upper: self.workspaces_upper.clone(),
            features: self.features.iter().map(|&f| i64::from(f)).collect(),
            thresholds: self.thresholds.clone(),
            l_mass: self.l_mass.clone(),
            r_mass: self.r_mass.clone(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`HstError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &ForestState) -> Result<(), HstError> {
        let invalid = HstError::InvalidState;
        if state.samples_in_window >= self.window_size {
            return Err(invalid("samples_in_window must be < window_size"));
        }
        if !state.initialized {
            if state.dim.is_some()
                || !state.features.is_empty()
                || !state.thresholds.is_empty()
                || !state.l_mass.is_empty()
                || !state.r_mass.is_empty()
                || !state.workspaces_lower.is_empty()
                || !state.workspaces_upper.is_empty()
                || state.samples_in_window != 0
                || state.reference_window_size != 0
            {
                return Err(invalid("uninitialized HST cannot contain tree data"));
            }
            self.dim = None;
            self.rng.set_state(state.rng.0, state.rng.1);
            self.initialized = false;
            self.samples_in_window = 0;
            self.reference_window_size = 0;
            self.workspaces_lower.clear();
            self.workspaces_upper.clear();
            self.features.clear();
            self.thresholds.clear();
            self.l_mass.clear();
            self.r_mass.clear();
            return Ok(());
        }

        let Some(d) = state.dim else {
            return Err(invalid("initialized HST requires dim"));
        };
        if d == 0 {
            return Err(invalid("dim must be positive"));
        }
        if state.reference_window_size != 0 && state.reference_window_size != self.window_size {
            return Err(invalid("reference_window_size must be 0 or window_size"));
        }
        let expected_ws = self
            .n_trees
            .checked_mul(d)
            .ok_or(invalid("workspace size overflows"))?;
        let expected_internal = self.n_trees * self.internal_per_tree;
        let expected_nodes = self.n_trees * self.nodes_per_tree;
        if state.workspaces_lower.len() != expected_ws
            || state.workspaces_upper.len() != expected_ws
            || !state.workspaces_lower.iter().all(|v| v.is_finite())
            || !state.workspaces_upper.iter().all(|v| v.is_finite())
            || state.features.len() != expected_internal
            || state.thresholds.len() != expected_internal
            || !state.thresholds.iter().all(|v| v.is_finite())
            || state.l_mass.len() != expected_nodes
            || state.r_mass.len() != expected_nodes
        {
            return Err(invalid("array lengths do not match HST parameters"));
        }
        if state
            .workspaces_lower
            .iter()
            .zip(&state.workspaces_upper)
            .any(|(lo, hi)| lo > hi)
        {
            return Err(invalid("workspace lower bound exceeds upper bound"));
        }
        let max_mass = self.window_size as u64;
        if state.l_mass.iter().any(|&m| m > max_mass) || state.r_mass.iter().any(|&m| m > max_mass)
        {
            return Err(invalid("node mass exceeds window_size"));
        }
        let mut features = Vec::with_capacity(expected_internal);
        for &f in &state.features {
            let idx = u32::try_from(f)
                .ok()
                .filter(|&idx| usize::try_from(idx).is_ok_and(|u| u < d))
                .ok_or(invalid("split feature out of range"))?;
            features.push(idx);
        }

        self.dim = Some(d);
        self.rng.set_state(state.rng.0, state.rng.1);
        self.initialized = true;
        self.samples_in_window = state.samples_in_window;
        self.reference_window_size = state.reference_window_size;
        self.workspaces_lower.clone_from(&state.workspaces_lower);
        self.workspaces_upper.clone_from(&state.workspaces_upper);
        self.features = features;
        self.thresholds.clone_from(&state.thresholds);
        self.l_mass.clone_from(&state.l_mass);
        self.r_mass.clone_from(&state.r_mass);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn equality_goes_right_and_large_masses_round_like_weighted_integers() {
        let n = (1u64 << 54) + 7;
        let left = (1u64 << 53) + 1;
        let mut hst = HalfSpaceTrees::new(1, 1, n as usize, 7).unwrap();
        hst.learn(&[0.0]).unwrap();
        hst.reference_window_size = n as usize;
        hst.r_mass.copy_from_slice(&[n, left, n - left]);
        let max = (2 * n) as f64;
        for (x, count) in [
            (hst.thresholds[0] - 1.0, left),
            (hst.thresholds[0], n - left),
        ] {
            let weighted = (2 * count) as f64;
            assert_eq!(hst.score(&[x]).unwrap(), 1.0 - weighted / max);
            assert_eq!(hst.attribute(&[x]).unwrap(), [(n as f64 - weighted) / max]);
        }
    }

    #[test]
    fn invalid_heights_are_rejected_before_shift_or_narrowing() {
        for height in [usize::BITS as usize - 1, usize::MAX, usize::MAX / 2 + 1] {
            assert!(matches!(
                HalfSpaceTrees::new(1, height, 1, 0),
                Err(HstError::InvalidParameter("height is too large"))
            ));
        }
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(7);
        let points: Vec<[f64; 3]> = (0..80)
            .map(|_| [rng.random(), rng.random(), rng.random()])
            .collect();
        for stop in [0, 1, 10, 20, 45] {
            let mut orig = HalfSpaceTrees::new(6, 5, 20, 42).unwrap();
            for p in &points[..stop] {
                orig.learn(p).unwrap();
            }
            let mut restored = HalfSpaceTrees::new(6, 5, 20, 999).unwrap();
            restored.import(&orig.export()).unwrap();
            for p in &points[stop..] {
                assert_eq!(restored.score(p).unwrap(), orig.score(p).unwrap());
                assert_eq!(restored.attribute(p).unwrap(), orig.attribute(p).unwrap());
                orig.learn(p).unwrap();
                restored.learn(p).unwrap();
            }
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut hst = HalfSpaceTrees::new(2, 3, 4, 1).unwrap();
        hst.learn(&[0.2, 0.8]).unwrap();
        let mut bad = hst.export();
        bad.features[0] = 5;
        assert!(hst.import(&bad).is_err());

        let mut bad2 = hst.export();
        bad2.l_mass.pop();
        assert!(hst.import(&bad2).is_err());
    }

    #[test]
    fn hardened_import_rejects_invalid_state() {
        let mut hst = HalfSpaceTrees::new(2, 3, 4, 1).unwrap();
        let mut uninit_with_dim = hst.export();
        uninit_with_dim.dim = Some(2);
        assert!(matches!(
            hst.import(&uninit_with_dim),
            Err(HstError::InvalidState(_))
        ));

        hst.learn(&[0.2, 0.8]).unwrap();
        let good = hst.export();

        let mut bad_ref = good.clone();
        bad_ref.reference_window_size = 2;
        assert!(matches!(
            hst.import(&bad_ref),
            Err(HstError::InvalidState(_))
        ));

        let mut bad_ws = good.clone();
        bad_ws.workspaces_lower[0] = bad_ws.workspaces_upper[0] + 1.0;
        assert!(matches!(
            hst.import(&bad_ws),
            Err(HstError::InvalidState(_))
        ));

        let mut bad_learning_mass = good.clone();
        bad_learning_mass.l_mass[0] = 5;
        assert!(matches!(
            hst.import(&bad_learning_mass),
            Err(HstError::InvalidState(_))
        ));

        let mut bad_reference_mass = good.clone();
        bad_reference_mass.r_mass[0] = 5;
        assert!(matches!(
            hst.import(&bad_reference_mass),
            Err(HstError::InvalidState(_))
        ));

        let mut bad_feat = good.clone();
        bad_feat.features[0] = i64::from(u32::MAX) + 1;
        assert!(matches!(
            hst.import(&bad_feat),
            Err(HstError::InvalidState(_))
        ));

        let mut overflow_ws = good;
        overflow_ws.dim = Some(usize::MAX);
        assert!(matches!(
            hst.import(&overflow_ws),
            Err(HstError::InvalidState(_))
        ));
    }
}
