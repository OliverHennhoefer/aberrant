//! Online Mondrian isolation forest, ported from
//! `aberrant/model/forest/mondrian.py`.
//!
//! Each tree grows online via Mondrian block extension with exponential clocks
//! over positive extension rates and scores via Isolation Forest path-length
//! normalization. Every arithmetic sum is left to right so scores match Python
//! bit for bit on the same platform.

use std::collections::VecDeque;
use std::fmt;

use crate::rng::Rng;

const LEAF: u32 = u32::MAX;
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// Errors returned by [`MondrianIsolationForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MondrianError {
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

impl fmt::Display for MondrianError {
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

impl std::error::Error for MondrianError {}

fn average_path_length(n: u64) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n == 2 {
        return 1.0;
    }
    let m = (n - 1) as f64;
    2.0 * (m.ln() + EULER_MASCHERONI) - 2.0 * m / (n as f64)
}

#[derive(Debug, Clone, Copy)]
struct Node {
    count: u64,
    split_time: f64,
    split_feature: u32,
    split_threshold: f64,
    left: u32,
    right: u32,
}

impl Node {
    fn leaf(count: u64, split_time: f64) -> Self {
        Self {
            count,
            split_time,
            split_feature: LEAF,
            split_threshold: 0.0,
            left: 0,
            right: 0,
        }
    }

    fn branch(
        count: u64,
        split_time: f64,
        split_feature: u32,
        split_threshold: f64,
        left: u32,
        right: u32,
    ) -> Self {
        Self {
            count,
            split_time,
            split_feature,
            split_threshold,
            left,
            right,
        }
    }

    fn is_leaf(self) -> bool {
        self.split_feature == LEAF
    }
}

#[derive(Debug, Clone, Default)]
struct Scratch {
    projected: Vec<f64>,
    path: Vec<u32>,
    weights: Vec<f64>,
    sums: Vec<f64>,
    below: Vec<bool>,
    above: Vec<bool>,
}

/// Serializable state of one Mondrian tree, in preorder.
#[derive(Debug, Clone)]
pub struct TreeState {
    /// Generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Feature indices projected into this tree's subspace.
    pub selected_indices: Vec<usize>,
    /// Samples currently represented by the tree.
    pub n_samples: u64,
    /// Split feature per node (`-1` for leaves).
    pub split_feature: Vec<i64>,
    /// Split threshold per node (`0.0` for leaves).
    pub split_threshold: Vec<f64>,
    /// Split time per node (`lifetime` for leaves).
    pub split_time: Vec<f64>,
    /// Sample count per node.
    pub count: Vec<u64>,
    /// Flat lower bounds per node (`n_nodes * subspace`).
    pub min: Vec<f64>,
    /// Flat upper bounds per node (`n_nodes * subspace`).
    pub max: Vec<f64>,
}

/// Serializable state of a [`MondrianIsolationForest`].
#[derive(Debug, Clone)]
pub struct ForestState {
    /// Established feature width, or `None` before the first learn.
    pub dim: Option<usize>,
    /// Root forest generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Total samples learned by the forest.
    pub n_samples: u64,
    /// Flattened sliding window of points (`rows * dim`), empty without a window.
    pub window: Vec<f64>,
    /// Per-tree state; empty when `dim` is `None`, else `n_trees` entries.
    pub trees: Vec<TreeState>,
}

#[derive(Debug, Clone)]
struct Tree {
    selected_indices: Vec<usize>,
    sub: usize,
    lifetime: f64,
    rng: Rng,
    nodes: Vec<Node>,
    /// Contiguous `[min_0..min_sub, max_0..max_sub]` per node (`2 * sub` floats).
    bounds: Vec<f64>,
    root: Option<u32>,
    n_samples: u64,
}

impl Tree {
    fn new(selected_indices: Vec<usize>, lifetime: f64, rng: Rng) -> Self {
        let sub = selected_indices.len();
        Self {
            selected_indices,
            sub,
            lifetime,
            rng,
            nodes: Vec::new(),
            bounds: Vec::new(),
            root: None,
            n_samples: 0,
        }
    }

    fn clear_nodes(&mut self) {
        self.nodes.clear();
        self.bounds.clear();
        self.root = None;
        self.n_samples = 0;
    }

    #[inline]
    fn min_slice(&self, index: u32) -> &[f64] {
        let start = (index as usize) * 2 * self.sub;
        &self.bounds[start..start + self.sub]
    }

    #[inline]
    fn max_slice(&self, index: u32) -> &[f64] {
        let start = (index as usize) * 2 * self.sub + self.sub;
        &self.bounds[start..start + self.sub]
    }

    #[inline]
    fn bounds_mut(&mut self, index: u32) -> (&mut [f64], &mut [f64]) {
        let start = (index as usize) * 2 * self.sub;
        let slice = &mut self.bounds[start..start + 2 * self.sub];
        slice.split_at_mut(self.sub)
    }

    fn alloc_leaf(&mut self, point: &[f64]) -> u32 {
        let index = u32::try_from(self.nodes.len()).expect("tree node index fits u32");
        self.nodes.push(Node::leaf(1, self.lifetime));
        self.bounds.extend_from_slice(point);
        self.bounds.extend_from_slice(point);
        index
    }

    fn alloc_branch(
        &mut self,
        left: u32,
        right: u32,
        split_feature: u32,
        split_threshold: f64,
        split_time: f64,
    ) -> u32 {
        let index = u32::try_from(self.nodes.len()).expect("tree node index fits u32");
        let count = self.nodes[left as usize].count + self.nodes[right as usize].count;
        let sub = self.sub;
        let l_start = (left as usize) * 2 * sub;
        let r_start = (right as usize) * 2 * sub;
        let out_start = self.bounds.len();
        self.bounds.resize(out_start + 2 * sub, 0.0);
        // NumPy keeps the right operand on ties, including signed zeros.
        for d in 0..sub {
            let (lo, other_lo) = (self.bounds[l_start + d], self.bounds[r_start + d]);
            self.bounds[out_start + d] = if lo < other_lo { lo } else { other_lo };
            let (hi, other_hi) = (
                self.bounds[l_start + sub + d],
                self.bounds[r_start + sub + d],
            );
            self.bounds[out_start + sub + d] = if hi > other_hi { hi } else { other_hi };
        }
        self.nodes.push(Node::branch(
            count,
            split_time,
            split_feature,
            split_threshold,
            left,
            right,
        ));
        index
    }

    fn project(&self, point: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for &idx in &self.selected_indices {
            out.push(point[idx]);
        }
    }

    fn walk(&self, projected: &[f64], path: &mut Vec<u32>) {
        path.clear();
        let Some(mut node_idx) = self.root else {
            return;
        };
        path.push(node_idx);
        loop {
            let node = self.nodes[node_idx as usize];
            if node.is_leaf() {
                break;
            }
            node_idx = if projected[node.split_feature as usize] <= node.split_threshold {
                node.left
            } else {
                node.right
            };
            path.push(node_idx);
        }
    }

    fn compute_extension_rates(&self, scratch: &mut Scratch) -> usize {
        let depth = scratch.path.len();
        let sub = self.sub;
        scratch.weights.clear();
        scratch.sums.clear();
        scratch.below.clear();
        scratch.above.clear();
        let mut first = depth;
        for level in (0..depth).rev() {
            let node_idx = scratch.path[level];
            let min = self.min_slice(node_idx);
            let max = self.max_slice(node_idx);
            let mut sum = 0.0;
            let mut has_below = false;
            let mut has_above = false;
            let row_start = scratch.weights.len();
            for d in 0..sub {
                let x = scratch.projected[d];
                let lower = (min[d] - x).max(0.0);
                let upper = (x - max[d]).max(0.0);
                if lower > 0.0 {
                    has_below = true;
                }
                if upper > 0.0 {
                    has_above = true;
                }
                let weight = lower + upper;
                scratch.weights.push(weight);
                sum += weight;
            }
            if sum > 0.0 {
                first = level;
                scratch.sums.push(sum);
                scratch.below.push(has_below);
                scratch.above.push(has_above);
            } else {
                scratch.weights.truncate(row_start);
                break;
            }
        }
        first
    }

    fn insert(&mut self, full_point: &[f64], scratch: &mut Scratch) {
        self.project(full_point, &mut scratch.projected);
        if self.root.is_none() {
            let leaf = self.alloc_leaf(&scratch.projected);
            self.root = Some(leaf);
            self.n_samples += 1;
            return;
        }
        self.walk(&scratch.projected, &mut scratch.path);
        let depth = scratch.path.len();
        let sub = self.sub;
        let first = self.compute_extension_rates(scratch);

        let mut stop = depth - 1;
        let mut split_occurred = false;
        let mut parent_split_time = if first > 0 {
            self.nodes[scratch.path[first - 1] as usize].split_time
        } else {
            0.0
        };
        for level in first..depth {
            let rev_idx = depth - 1 - level;
            let node_idx = scratch.path[level];
            let node_split_time = self.nodes[node_idx as usize].split_time;
            let extension_rate = scratch.sums[rev_idx];
            let split_time =
                parent_split_time + (1.0 / extension_rate) * self.rng.standard_exponential();
            if split_time < node_split_time {
                let row_start = rev_idx * sub;
                let row = &scratch.weights[row_start..row_start + sub];
                let split_feature = sample_split_feature(&mut self.rng, row, extension_rate);
                let value = scratch.projected[split_feature];
                let lower = self.min_slice(node_idx)[split_feature];
                let upper = self.max_slice(node_idx)[split_feature];
                let split_threshold = if value > upper {
                    self.rng.uniform(upper, value)
                } else if value < lower {
                    self.rng.uniform(value, lower)
                } else {
                    value
                };
                let new_leaf = self.alloc_leaf(&scratch.projected);
                let (left, right) = if value <= split_threshold {
                    (new_leaf, node_idx)
                } else {
                    (node_idx, new_leaf)
                };
                let branch = self.alloc_branch(
                    left,
                    right,
                    u32::try_from(split_feature).expect("feature index fits u32"),
                    split_threshold,
                    split_time,
                );
                if level == 0 {
                    self.root = Some(branch);
                } else {
                    let parent_idx = scratch.path[level - 1];
                    let parent = &mut self.nodes[parent_idx as usize];
                    if scratch.projected[parent.split_feature as usize] <= parent.split_threshold {
                        parent.left = branch;
                    } else {
                        parent.right = branch;
                    }
                }
                stop = level;
                split_occurred = true;
                break;
            }
            parent_split_time = node_split_time;
        }

        self.update_ancestors(scratch, first, stop, split_occurred);
        self.n_samples += 1;
    }

    fn update_ancestors(
        &mut self,
        scratch: &Scratch,
        first: usize,
        stop: usize,
        split_occurred: bool,
    ) {
        let depth = scratch.path.len();
        let sub = self.sub;
        if !split_occurred {
            let leaf_idx = scratch.path[stop];
            self.nodes[leaf_idx as usize].count += 1;
            let (min, max) = self.bounds_mut(leaf_idx);
            for d in 0..sub {
                let x = scratch.projected[d];
                if x <= min[d] {
                    min[d] = x;
                }
                if x >= max[d] {
                    max[d] = x;
                }
            }
        }
        for &node_idx in &scratch.path[..stop] {
            self.nodes[node_idx as usize].count += 1;
        }
        for level in first..stop {
            let rev_idx = depth - 1 - level;
            let node_idx = scratch.path[level];
            let do_below = scratch.below[rev_idx];
            let do_above = scratch.above[rev_idx];
            if do_below || do_above {
                let (min, max) = self.bounds_mut(node_idx);
                if do_below {
                    for d in 0..sub {
                        if scratch.projected[d] <= min[d] {
                            min[d] = scratch.projected[d];
                        }
                    }
                }
                if do_above {
                    for d in 0..sub {
                        if scratch.projected[d] >= max[d] {
                            max[d] = scratch.projected[d];
                        }
                    }
                }
            }
        }
    }

    fn path_length(&self, full_point: &[f64]) -> f64 {
        let Some(mut node_idx) = self.root else {
            return 0.0;
        };
        let mut depth: u64 = 0;
        loop {
            let node = self.nodes[node_idx as usize];
            if node.is_leaf() {
                return (depth as f64) + average_path_length(node.count);
            }
            let value = full_point[self.selected_indices[node.split_feature as usize]];
            node_idx = if value <= node.split_threshold {
                node.left
            } else {
                node.right
            };
            depth += 1;
        }
    }

    fn export(&self) -> TreeState {
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack = Vec::new();
        if let Some(root) = self.root {
            stack.push(root);
        }
        while let Some(idx) = stack.pop() {
            order.push(idx);
            let node = self.nodes[idx as usize];
            if !node.is_leaf() {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        let n = order.len();
        let mut split_feature = Vec::with_capacity(n);
        let mut split_threshold = Vec::with_capacity(n);
        let mut split_time = Vec::with_capacity(n);
        let mut count = Vec::with_capacity(n);
        let mut min = Vec::with_capacity(n * self.sub);
        let mut max = Vec::with_capacity(n * self.sub);
        for idx in order {
            let node = self.nodes[idx as usize];
            if node.is_leaf() {
                split_feature.push(-1);
                split_threshold.push(0.0);
            } else {
                split_feature.push(i64::from(node.split_feature));
                split_threshold.push(node.split_threshold);
            }
            split_time.push(node.split_time);
            count.push(node.count);
            min.extend_from_slice(self.min_slice(idx));
            max.extend_from_slice(self.max_slice(idx));
        }
        TreeState {
            rng: self.rng.state(),
            selected_indices: self.selected_indices.clone(),
            n_samples: self.n_samples,
            split_feature,
            split_threshold,
            split_time,
            count,
            min,
            max,
        }
    }

    fn import(
        dim: usize,
        expected_sub: usize,
        lifetime: f64,
        state: &TreeState,
    ) -> Result<Self, MondrianError> {
        let invalid = MondrianError::InvalidState;
        if state.selected_indices.len() != expected_sub
            || state.selected_indices.iter().any(|&idx| idx >= dim)
        {
            return Err(invalid("selected_indices do not fit the feature width"));
        }
        let mut rng = Rng::new(0);
        rng.set_state(state.rng.0, state.rng.1);
        let n = state.count.len();
        if state.split_feature.len() != n
            || state.split_threshold.len() != n
            || state.split_time.len() != n
            || state.min.len() != n * expected_sub
            || state.max.len() != n * expected_sub
        {
            return Err(invalid("tree arrays differ in length"));
        }
        if !state.min.iter().all(|v| v.is_finite()) || !state.max.iter().all(|v| v.is_finite()) {
            return Err(invalid("tree bounds hold values that are not finite"));
        }
        if state.split_time.iter().any(|v| v.is_nan()) {
            return Err(invalid("split_time holds NaN"));
        }

        let mut tree = Self::new(state.selected_indices.clone(), lifetime, rng);
        tree.n_samples = state.n_samples;
        if n == 0 {
            if state.n_samples != 0 {
                return Err(invalid("empty tree with non-zero sample count"));
            }
            return Ok(tree);
        }

        // Preorder build via an explicit stack of open branches waiting for
        // their left (false) then right (true) child.
        tree.nodes.reserve(n);
        tree.bounds.reserve(n * 2 * expected_sub);
        let mut open: Vec<(u32, bool)> = Vec::new();
        for i in 0..n {
            if i > 0 && open.is_empty() {
                return Err(invalid("extra nodes after the root finished"));
            }
            let count = state.count[i];
            if count == 0 {
                return Err(invalid("a node has count zero"));
            }
            let feature = state.split_feature[i];
            let node_idx = u32::try_from(tree.nodes.len()).expect("node index fits u32");
            let is_branch = feature >= 0;
            if is_branch {
                let f = usize::try_from(feature)
                    .ok()
                    .filter(|&f| f < expected_sub)
                    .ok_or(invalid("split_feature out of range"))?;
                if !state.split_threshold[i].is_finite() {
                    return Err(invalid("split_threshold is not finite"));
                }
                tree.nodes.push(Node::branch(
                    count,
                    state.split_time[i],
                    u32::try_from(f).expect("feature fits u32"),
                    state.split_threshold[i],
                    0,
                    0,
                ));
            } else {
                tree.nodes.push(Node::leaf(count, state.split_time[i]));
            }
            let start = i * expected_sub;
            tree.bounds
                .extend_from_slice(&state.min[start..start + expected_sub]);
            tree.bounds
                .extend_from_slice(&state.max[start..start + expected_sub]);

            if let Some(&mut (parent, ref mut has_left)) = open.last_mut() {
                if *has_left {
                    tree.nodes[parent as usize].right = node_idx;
                    open.pop();
                } else {
                    tree.nodes[parent as usize].left = node_idx;
                    *has_left = true;
                }
            } else {
                tree.root = Some(node_idx);
            }
            if is_branch {
                open.push((node_idx, false));
            }
        }
        if !open.is_empty() {
            return Err(invalid("a branch is missing a child"));
        }
        for node in &tree.nodes {
            if !node.is_leaf() {
                let left_count = tree.nodes[node.left as usize].count;
                let right_count = tree.nodes[node.right as usize].count;
                if node.count != left_count.saturating_add(right_count) {
                    return Err(invalid("branch count differs from its children"));
                }
            }
        }
        if tree.nodes[tree.root.expect("non-empty") as usize].count != state.n_samples {
            return Err(invalid("root count differs from tree n_samples"));
        }
        Ok(tree)
    }
}

fn sample_split_feature(rng: &mut Rng, weights: &[f64], total: f64) -> usize {
    if total <= 0.0 {
        return 0;
    }
    let offset = rng.random() * total;
    let mut cumulative = 0.0;
    for (idx, &weight) in weights.iter().enumerate() {
        cumulative += weight;
        if offset <= cumulative {
            return idx;
        }
    }
    weights.len() - 1
}

/// Online Mondrian isolation forest.
#[derive(Debug, Clone)]
pub struct MondrianIsolationForest {
    n_trees: usize,
    subspace_size: usize,
    lifetime: f64,
    window_size: Option<usize>,
    rng: Rng,
    dim: Option<usize>,
    n_samples: u64,
    trees: Vec<Tree>,
    window: VecDeque<Vec<f64>>,
    scratch: Scratch,
}

impl MondrianIsolationForest {
    /// Create a new forest with the same parameters as Python's
    /// `MondrianIsolationForest`.
    ///
    /// # Errors
    ///
    /// Returns [`MondrianError::InvalidParameter`] when a parameter is out of
    /// range.
    pub fn new(
        n_trees: usize,
        subspace_size: usize,
        lifetime: f64,
        seed: u64,
        window_size: Option<usize>,
    ) -> Result<Self, MondrianError> {
        if n_trees < 1 {
            return Err(MondrianError::InvalidParameter("n_trees must be >= 1"));
        }
        if subspace_size < 1 {
            return Err(MondrianError::InvalidParameter(
                "subspace_size must be >= 1",
            ));
        }
        if lifetime <= 0.0 || lifetime.is_nan() {
            return Err(MondrianError::InvalidParameter("lifetime must be positive"));
        }
        if let Some(w) = window_size {
            if w < 2 {
                return Err(MondrianError::InvalidParameter("window_size must be >= 2"));
            }
        }
        Ok(Self {
            n_trees,
            subspace_size,
            lifetime,
            window_size,
            rng: Rng::new(seed),
            dim: None,
            n_samples: 0,
            trees: Vec::new(),
            window: VecDeque::with_capacity(window_size.unwrap_or(0)),
            scratch: Scratch::default(),
        })
    }

    /// Number of trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Requested subspace size per tree.
    #[must_use]
    pub fn subspace_size(&self) -> usize {
        self.subspace_size
    }

    /// Mondrian lifetime budget.
    #[must_use]
    pub fn lifetime(&self) -> f64 {
        self.lifetime
    }

    /// Sliding window bound, or `None` for lifetime mode.
    #[must_use]
    pub fn window_size(&self) -> Option<usize> {
        self.window_size
    }

    /// Established feature width, or `None` before learning.
    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.dim
    }

    /// Total events learned.
    #[must_use]
    pub fn n_samples(&self) -> u64 {
        self.n_samples
    }

    /// Whether the forest is ready to score (`n_samples > 1`).
    #[must_use]
    pub fn ready(&self) -> bool {
        self.n_samples > 1 && !self.trees.is_empty()
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, u64, u64) {
        (self.ready(), self.n_samples, 2)
    }

    fn check(&self, point: &[f64]) -> Result<(), MondrianError> {
        if point.is_empty() {
            return Err(MondrianError::Empty);
        }
        if let Some(expected) = self.dim {
            if point.len() != expected {
                return Err(MondrianError::Dimension {
                    expected,
                    got: point.len(),
                });
            }
        }
        if !point.iter().all(|v| v.is_finite()) {
            return Err(MondrianError::NotFinite);
        }
        Ok(())
    }

    fn initialize_features(&mut self, dim: usize) {
        let sub = self.subspace_size.min(dim);
        self.trees.clear();
        self.trees.reserve(self.n_trees);
        for _ in 0..self.n_trees {
            let selected = self
                .rng
                .sample(dim as u64, sub)
                .into_iter()
                .map(|i| i as usize)
                .collect();
            let tree_seed = self.rng.integers(0, i64::MAX) as u64;
            self.trees
                .push(Tree::new(selected, self.lifetime, Rng::new(tree_seed)));
        }
        self.dim = Some(dim);
    }

    /// Update all trees with one event.
    ///
    /// # Errors
    ///
    /// Returns [`MondrianError`] when `point` is empty, has the wrong width,
    /// or holds non-finite values.
    pub fn learn(&mut self, point: &[f64]) -> Result<(), MondrianError> {
        self.check(point)?;
        if self.dim.is_none() {
            self.initialize_features(point.len());
        }
        for tree in &mut self.trees {
            tree.insert(point, &mut self.scratch);
        }
        self.n_samples += 1;
        if let Some(window_size) = self.window_size {
            if self.window.len() == window_size {
                self.window.pop_front();
            }
            self.window.push_back(point.to_vec());
            if self.trees[0].n_samples >= 2 * (window_size as u64) {
                for tree in &mut self.trees {
                    tree.clear_nodes();
                }
                for buffered in &self.window {
                    for tree in &mut self.trees {
                        tree.insert(buffered, &mut self.scratch);
                    }
                }
            }
        }
        Ok(())
    }

    /// Compute normalized anomaly score in `[0, 1]` without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`MondrianError`] when `point` is empty, has the wrong width,
    /// or holds non-finite values.
    pub fn score(&self, point: &[f64]) -> Result<f64, MondrianError> {
        self.check(point)?;
        if !self.ready() {
            return Ok(0.0);
        }
        let mut path_length_sum = 0.0;
        for tree in &self.trees {
            path_length_sum += tree.path_length(point);
        }
        let avg_path_length = path_length_sum / (self.trees.len() as f64);
        let population = if self.window_size.is_some() {
            self.trees[0].n_samples
        } else {
            self.n_samples
        };
        let c_factor = average_path_length(population);
        if c_factor <= 0.0 {
            return Ok(0.0);
        }
        let score = super::isolation_score(-avg_path_length / c_factor);
        Ok(score.clamp(0.0, 1.0))
    }

    /// Export the learned state in the portable layout.
    #[must_use]
    pub fn export(&self) -> ForestState {
        ForestState {
            dim: self.dim,
            rng: self.rng.state(),
            n_samples: self.n_samples,
            window: self.window.iter().flatten().copied().collect(),
            trees: self.trees.iter().map(Tree::export).collect(),
        }
    }

    /// Replace learned state with `state` from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`MondrianError::InvalidState`] without modifying the forest if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &ForestState) -> Result<(), MondrianError> {
        let invalid = MondrianError::InvalidState;
        let (trees, window) = match state.dim {
            None => {
                if state.n_samples != 0 || !state.trees.is_empty() || !state.window.is_empty() {
                    return Err(invalid("learned state without a feature width"));
                }
                (Vec::new(), VecDeque::new())
            }
            Some(0) => return Err(invalid("points without features")),
            Some(dim) => {
                if state.trees.len() != self.n_trees {
                    return Err(invalid("the number of trees differs from n_trees"));
                }
                let window = match self.window_size {
                    None => {
                        if !state.window.is_empty() {
                            return Err(invalid("window points given without window_size"));
                        }
                        VecDeque::new()
                    }
                    Some(limit) => {
                        if state.window.len() % dim != 0 {
                            return Err(invalid("window is not whole points"));
                        }
                        if !state.window.iter().all(|v| v.is_finite()) {
                            return Err(invalid("window holds values that are not finite"));
                        }
                        let rows = state.window.len() / dim;
                        if rows > limit {
                            return Err(invalid("window exceeds window_size"));
                        }
                        state.window.chunks(dim).map(<[f64]>::to_vec).collect()
                    }
                };
                let sub = self.subspace_size.min(dim);
                let trees = state
                    .trees
                    .iter()
                    .map(|tree| Tree::import(dim, sub, self.lifetime, tree))
                    .collect::<Result<Vec<_>, _>>()?;
                (trees, window)
            }
        };
        self.rng.set_state(state.rng.0, state.rng.1);
        self.dim = state.dim;
        self.n_samples = state.n_samples;
        self.trees = trees;
        self.window = window;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "the port must match Python exactly")]
mod tests {
    use super::*;

    fn stream(seed: u64, n: usize, dim: usize) -> Vec<Vec<f64>> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.standard_normal()).collect())
            .collect()
    }

    #[test]
    fn scores_zero_until_ready_and_in_unit_interval() {
        let points = stream(1, 80, 4);
        let mut forest = MondrianIsolationForest::new(10, 3, 1.0, 42, None).unwrap();
        assert!(!forest.ready());
        assert_eq!(forest.score(&points[0]).unwrap(), 0.0);
        forest.learn(&points[0]).unwrap();
        assert!(!forest.ready());
        assert_eq!(forest.score(&points[1]).unwrap(), 0.0);
        forest.learn(&points[1]).unwrap();
        assert!(forest.ready());
        for point in &points[2..] {
            let s = forest.score(point).unwrap();
            assert!((0.0..=1.0).contains(&s));
            forest.learn(point).unwrap();
        }
    }

    #[test]
    fn imported_state_continues_exactly() {
        let points = stream(2, 160, 5);
        for window_size in [None, Some(16)] {
            for stop in [0, 1, 2, 10, 40] {
                let mut original = MondrianIsolationForest::new(8, 3, 2.5, 7, window_size).unwrap();
                for p in &points[..stop] {
                    original.learn(p).unwrap();
                }
                let mut restored =
                    MondrianIsolationForest::new(8, 3, 2.5, 999, window_size).unwrap();
                restored.import(&original.export()).unwrap();
                for p in &points[stop..] {
                    assert_eq!(restored.score(p).unwrap(), original.score(p).unwrap());
                    original.learn(p).unwrap();
                    restored.learn(p).unwrap();
                }
            }
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let points = stream(3, 40, 3);
        let mut forest = MondrianIsolationForest::new(4, 2, 1.0, 5, Some(16)).unwrap();
        for p in &points {
            forest.learn(p).unwrap();
        }
        let state = forest.export();
        let edits: Vec<fn(&mut ForestState)> = vec![
            |s| {
                s.trees.pop();
            },
            |s| s.window.push(1.0),
            |s| s.window[0] = f64::NAN,
            |s| s.trees[0].selected_indices[0] = 99,
            |s| s.trees[0].count[0] += 1,
            |s| {
                s.trees[0].split_feature.pop();
            },
        ];
        for edit in edits {
            let mut broken = state.clone();
            edit(&mut broken);
            let mut target = MondrianIsolationForest::new(4, 2, 1.0, 5, Some(16)).unwrap();
            assert!(matches!(
                target.import(&broken),
                Err(MondrianError::InvalidState(_))
            ));
        }
    }
}
