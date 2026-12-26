//! Sliding-window iForestASD anomaly detector, ported from
//! `aberrant/model/forest/asd.py`.

use std::collections::VecDeque;
use std::fmt;

use crate::rng::Rng;

const LEAF: u32 = u32::MAX;
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// Errors returned by [`ASDIsolationForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsdError {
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

impl fmt::Display for AsdError {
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

impl std::error::Error for AsdError {}

fn average_path_length(n: u64) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n == 2 {
        return 1.0;
    }
    let m = (n - 1) as f64;
    2.0 * (m.ln() + EULER_MASCHERONI) - (2.0 * m) / (n as f64)
}

#[derive(Debug, Clone, Copy)]
struct Node {
    /// `LEAF` marks a leaf, otherwise the split feature index.
    feature: u32,
    left: u32,
    right: u32,
    /// Split threshold for branches; `depth + correction` for leaves.
    value: f64,
    /// Leaf correction `c(n_samples)` kept for exact preorder export.
    correction: f64,
}

/// Serializable state of an [`ASDIsolationForest`] shared with Python.
#[derive(Debug, Clone)]
pub struct ForestState {
    /// Feature count once established, or `None` before the first point.
    pub dim: Option<usize>,
    /// Generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Normalization constant `c(n)`.
    pub c_n: f64,
    /// Samples learned since the last forest replacement.
    pub samples_since_retrain: usize,
    /// Number of completed forest fits.
    pub fits_completed: usize,
    /// Sliding reference window flattened row-major (`rows * dim`).
    pub window: Vec<f64>,
    /// Preorder node features across all `n_trees` trees (`-1` for leaves).
    pub node_feature: Vec<i64>,
    /// Preorder thresholds (branches) or corrections (leaves).
    pub node_value: Vec<f64>,
}

/// Sliding-window iForestASD anomaly detector.
#[derive(Debug, Clone)]
pub struct ASDIsolationForest {
    n_trees: usize,
    max_samples: usize,
    window_size: usize,
    retrain_interval: usize,
    dim: Option<usize>,
    rng: Rng,
    window: VecDeque<Vec<f64>>,
    roots: Vec<usize>,
    nodes: Vec<Node>,
    c_n: f64,
    samples_since_retrain: usize,
    fits_completed: usize,
}

impl ASDIsolationForest {
    /// Create a new detector matching Python's `ASDIsolationForest`.
    ///
    /// # Errors
    ///
    /// Returns [`AsdError::InvalidParameter`] when a parameter is out of range.
    pub fn new(
        n_trees: usize,
        max_samples: usize,
        window_size: usize,
        retrain_interval: usize,
        seed: u64,
    ) -> Result<Self, AsdError> {
        if n_trees < 1 {
            return Err(AsdError::InvalidParameter(
                "n_trees must be a positive integer",
            ));
        }
        if max_samples < 2 {
            return Err(AsdError::InvalidParameter(
                "max_samples must be an integer greater than 1",
            ));
        }
        if window_size <= 1 {
            return Err(AsdError::InvalidParameter(
                "window_size must be greater than 1",
            ));
        }
        if retrain_interval == 0 {
            return Err(AsdError::InvalidParameter(
                "retrain_interval must be positive",
            ));
        }
        let c_n = average_path_length(max_samples.min(window_size) as u64);
        Ok(Self {
            n_trees,
            max_samples,
            window_size,
            retrain_interval,
            dim: None,
            rng: Rng::new(seed),
            window: VecDeque::with_capacity(window_size),
            roots: Vec::new(),
            nodes: Vec::new(),
            c_n,
            samples_since_retrain: 0,
            fits_completed: 0,
        })
    }

    /// Number of trees per replacement forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Maximum subsample size per tree.
    #[must_use]
    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Sliding window capacity.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// New samples between forest replacements.
    #[must_use]
    pub fn retrain_interval(&self) -> usize {
        self.retrain_interval
    }

    /// Whether the first full window has been fitted.
    #[must_use]
    pub fn ready(&self) -> bool {
        !self.roots.is_empty() && self.c_n > 0.0
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        (self.ready(), self.window.len(), self.window_size)
    }

    /// Current normalization factor `c(n)`.
    #[must_use]
    pub fn c_n(&self) -> f64 {
        self.c_n
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), AsdError> {
        if values.is_empty() {
            return Err(AsdError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(AsdError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(AsdError::NotFinite);
        }
        Ok(())
    }

    /// Add one sample to the sliding window and retrain when due.
    ///
    /// # Errors
    ///
    /// Returns [`AsdError`] if empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), AsdError> {
        self.validate_values(values)?;
        if self.dim.is_none() {
            self.dim = Some(values.len());
        }
        if self.window.len() == self.window_size {
            self.window.pop_front();
        }
        self.window.push_back(values.to_vec());
        self.samples_since_retrain += 1;

        let initial_fit_due = self.roots.is_empty() && self.window.len() == self.window_size;
        let replacement_due =
            !self.roots.is_empty() && self.samples_since_retrain >= self.retrain_interval;
        if initial_fit_due || replacement_due {
            self.fit_forest();
        }
        Ok(())
    }

    fn fit_forest(&mut self) {
        let n = self.window.len();
        if n <= 1 {
            return;
        }
        let dim = self.dim.expect("dim established before fit");
        let sample_size = self.max_samples.min(n);
        let max_height = (usize::BITS - (sample_size.max(2) - 1).leading_zeros()) as usize;

        // Column-major copy of the current window for cache-local scans.
        let mut cols = vec![0.0f64; dim * n];
        for (row_idx, row) in self.window.iter().enumerate() {
            for f in 0..dim {
                cols[f * n + row_idx] = row[f];
            }
        }

        self.roots.clear();
        self.roots.reserve(self.n_trees);
        self.nodes.clear();
        self.nodes
            .reserve(self.n_trees.saturating_mul(2 * sample_size));
        let mut variable_features = Vec::with_capacity(dim);
        let mut lows = vec![0.0f64; dim];
        let mut highs = vec![0.0f64; dim];

        for _ in 0..self.n_trees {
            let mut indices: Vec<usize> = self
                .rng
                .sample(n as u64, sample_size)
                .into_iter()
                .map(|i| i as usize)
                .collect();
            let root = self.nodes.len();
            self.roots.push(root);
            Self::build_node(
                &cols,
                n,
                dim,
                &mut indices,
                max_height,
                0,
                &mut self.rng,
                &mut self.nodes,
                &mut variable_features,
                &mut lows,
                &mut highs,
            );
        }

        self.c_n = average_path_length(sample_size as u64);
        self.samples_since_retrain = 0;
        self.fits_completed += 1;
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "passes reusable scratch buffers through recursion without allocating"
    )]
    fn build_node(
        cols: &[f64],
        n_rows: usize,
        dim: usize,
        indices: &mut [usize],
        max_height: usize,
        depth: usize,
        rng: &mut Rng,
        nodes: &mut Vec<Node>,
        variable_features: &mut Vec<usize>,
        lows: &mut [f64],
        highs: &mut [f64],
    ) -> u32 {
        let count = indices.len();
        if count <= 1 || depth >= max_height {
            let correction = average_path_length(count as u64);
            let id = nodes.len() as u32;
            nodes.push(Node {
                feature: LEAF,
                left: id,
                right: id,
                value: (depth as f64) + correction,
                correction,
            });
            return id;
        }

        variable_features.clear();
        for f in 0..dim {
            let col = &cols[f * n_rows..(f + 1) * n_rows];
            let first = col[indices[0]];
            let mut lo = first;
            let mut hi = first;
            for &r in &indices[1..] {
                let v = col[r];
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            lows[f] = lo;
            highs[f] = hi;
            if hi > lo {
                variable_features.push(f);
            }
        }

        if variable_features.is_empty() {
            let correction = average_path_length(count as u64);
            let id = nodes.len() as u32;
            nodes.push(Node {
                feature: LEAF,
                left: id,
                right: id,
                value: (depth as f64) + correction,
                correction,
            });
            return id;
        }

        let pick = rng.below(variable_features.len() as u64) as usize;
        let feature = variable_features[pick];
        let split_value = rng.uniform(lows[feature], highs[feature]);

        let col = &cols[feature * n_rows..(feature + 1) * n_rows];
        let mut split_pos = 0usize;
        for i in 0..indices.len() {
            if col[indices[i]] < split_value {
                indices.swap(split_pos, i);
                split_pos += 1;
            }
        }
        let (left_idx, right_idx) = indices.split_at_mut(split_pos);

        let id = nodes.len() as u32;
        nodes.push(Node {
            feature: feature as u32,
            left: id,
            right: id,
            value: split_value,
            correction: 0.0,
        });
        let left_id = Self::build_node(
            cols,
            n_rows,
            dim,
            left_idx,
            max_height,
            depth + 1,
            rng,
            nodes,
            variable_features,
            lows,
            highs,
        );
        let right_id = Self::build_node(
            cols,
            n_rows,
            dim,
            right_idx,
            max_height,
            depth + 1,
            rng,
            nodes,
            variable_features,
            lows,
            highs,
        );
        nodes[id as usize].left = left_id;
        nodes[id as usize].right = right_id;
        id
    }

    /// Score one point without modifying state.
    ///
    /// # Errors
    ///
    /// Returns [`AsdError`] if empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, AsdError> {
        self.validate_values(values)?;
        if self.roots.is_empty() || self.c_n <= 0.0 {
            return Ok(0.0);
        }
        let mut total = 0.0;
        for &root in &self.roots {
            let mut idx = root;
            loop {
                let node = self.nodes[idx];
                if node.feature == LEAF {
                    total += node.value;
                    break;
                }
                idx = if values[node.feature as usize] < node.value {
                    node.left as usize
                } else {
                    node.right as usize
                };
            }
        }
        let average_path = total / (self.roots.len() as f64);
        Ok(super::isolation_score(-average_path / self.c_n))
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> ForestState {
        let window: Vec<f64> = self.window.iter().flatten().copied().collect();
        let mut node_feature = Vec::with_capacity(self.nodes.len());
        let mut node_value = Vec::with_capacity(self.nodes.len());
        for &root in &self.roots {
            let mut stack = vec![root];
            while let Some(idx) = stack.pop() {
                let node = self.nodes[idx];
                if node.feature == LEAF {
                    node_feature.push(-1);
                    node_value.push(node.correction);
                } else {
                    node_feature.push(i64::from(node.feature));
                    node_value.push(node.value);
                    stack.push(node.right as usize);
                    stack.push(node.left as usize);
                }
            }
        }
        ForestState {
            dim: self.dim,
            rng: self.rng.state(),
            c_n: self.c_n,
            samples_since_retrain: self.samples_since_retrain,
            fits_completed: self.fits_completed,
            window,
            node_feature,
            node_value,
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`AsdError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &ForestState) -> Result<(), AsdError> {
        let invalid = AsdError::InvalidState;
        if !state.c_n.is_finite() || state.c_n < 0.0 {
            return Err(invalid("c_n must be finite and non-negative"));
        }
        if state.node_feature.len() != state.node_value.len() {
            return Err(invalid("node_feature and node_value length mismatch"));
        }
        let (window, roots, nodes) = match state.dim {
            None => {
                if !state.window.is_empty() || !state.node_feature.is_empty() {
                    return Err(invalid("uninitialized forest cannot hold window or trees"));
                }
                (
                    VecDeque::with_capacity(self.window_size),
                    Vec::new(),
                    Vec::new(),
                )
            }
            Some(d) => {
                if d == 0
                    || state.window.len() % d != 0
                    || !state.window.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("window does not hold finite d-wide points"));
                }
                let rows = state.window.len() / d;
                if rows > self.window_size {
                    return Err(invalid("window exceeds window_size"));
                }
                let mut win = VecDeque::with_capacity(self.window_size);
                for chunk in state.window.chunks_exact(d) {
                    win.push_back(chunk.to_vec());
                }
                let (roots, nodes) = if state.node_feature.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    Self::decode_trees(self.n_trees, d, &state.node_feature, &state.node_value)?
                };
                (win, roots, nodes)
            }
        };

        self.dim = state.dim;
        self.rng.set_state(state.rng.0, state.rng.1);
        self.c_n = state.c_n;
        self.samples_since_retrain = state.samples_since_retrain;
        self.fits_completed = state.fits_completed;
        self.window = window;
        self.roots = roots;
        self.nodes = nodes;
        Ok(())
    }

    fn decode_trees(
        n_trees: usize,
        dim: usize,
        node_feature: &[i64],
        node_value: &[f64],
    ) -> Result<(Vec<usize>, Vec<Node>), AsdError> {
        let invalid = AsdError::InvalidState;
        let mut roots = Vec::with_capacity(n_trees);
        let mut nodes: Vec<Node> = Vec::with_capacity(node_feature.len());
        let mut cursor = 0usize;

        for _ in 0..n_trees {
            let root_id = nodes.len();
            roots.push(root_id);
            // Stack entries: (parent_index_opt, is_left, depth).
            let mut stack: Vec<(Option<usize>, bool, usize)> = vec![(None, true, 0)];
            while let Some((parent, is_left, depth)) = stack.pop() {
                if cursor >= node_feature.len() {
                    return Err(invalid("truncated preorder tree"));
                }
                let feat = node_feature[cursor];
                let val = node_value[cursor];
                cursor += 1;
                if !val.is_finite() {
                    return Err(invalid("non-finite node value"));
                }
                let id = nodes.len();
                if let Some(p) = parent {
                    if is_left {
                        nodes[p].left = id as u32;
                    } else {
                        nodes[p].right = id as u32;
                    }
                }
                if feat == -1 {
                    if val < 0.0 {
                        return Err(invalid("negative leaf correction"));
                    }
                    nodes.push(Node {
                        feature: LEAF,
                        left: id as u32,
                        right: id as u32,
                        value: (depth as f64) + val,
                        correction: val,
                    });
                } else if feat >= 0 && (feat as usize) < dim {
                    nodes.push(Node {
                        feature: feat as u32,
                        left: id as u32,
                        right: id as u32,
                        value: val,
                        correction: 0.0,
                    });
                    stack.push((Some(id), false, depth + 1));
                    stack.push((Some(id), true, depth + 1));
                } else {
                    return Err(invalid("split feature out of range"));
                }
            }
        }
        if cursor != node_feature.len() {
            return Err(invalid("trailing nodes after n_trees"));
        }
        Ok((roots, nodes))
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(7);
        let points: Vec<[f64; 3]> = (0..90)
            .map(|_| {
                [
                    rng.standard_normal(),
                    rng.standard_normal(),
                    rng.standard_normal(),
                ]
            })
            .collect();
        for stop in [0, 5, 16, 25, 40] {
            let mut orig = ASDIsolationForest::new(8, 12, 16, 7, 42).unwrap();
            for p in &points[..stop] {
                orig.learn(p).unwrap();
            }
            let mut restored = ASDIsolationForest::new(8, 12, 16, 7, 999).unwrap();
            restored.import(&orig.export()).unwrap();
            for p in &points[stop..] {
                assert_eq!(restored.score(p).unwrap(), orig.score(p).unwrap());
                orig.learn(p).unwrap();
                restored.learn(p).unwrap();
            }
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut forest = ASDIsolationForest::new(2, 4, 4, 4, 1).unwrap();
        for i in 0..4 {
            forest.learn(&[i as f64, (i * 2) as f64]).unwrap();
        }
        let mut bad = forest.export();
        bad.node_feature.pop();
        assert!(forest.import(&bad).is_err());

        let mut bad2 = forest.export();
        bad2.node_feature[0] = 99;
        assert!(forest.import(&bad2).is_err());
    }
}
