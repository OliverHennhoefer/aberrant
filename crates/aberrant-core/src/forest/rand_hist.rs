//! `STREamRHF` tree-based streaming anomaly detector, ported from
//! `aberrant/model/forest/rand_hist.py`.

use std::collections::HashMap;
use std::fmt;

use crate::rng::Rng;

/// Smallest positive subnormal f64 (`numpy.nextafter(0.0, 1.0)`).
const OPEN_UNIT_LOW: f64 = f64::from_bits(1);

/// Errors returned by [`RHF`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhfError {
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

impl fmt::Display for RhfError {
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

impl std::error::Error for RhfError {}

/// Arbitrary-precision non-negative heap node identifier.
/// Uses an inline `u64` for depths `<= 62` (zero heap allocation) and spills
/// to canonical little-endian 64-bit limbs for deeper trees.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum NodeId {
    Small(u64),
    Big(Vec<u64>),
}

impl NodeId {
    fn root() -> Self {
        Self::Small(0)
    }

    fn from_words(mut words: Vec<u64>) -> Self {
        while words.len() > 1 && words.last() == Some(&0) {
            words.pop();
        }
        match words.as_slice() {
            [] => Self::Small(0),
            [only] => Self::Small(*only),
            _ => Self::Big(words),
        }
    }

    fn child(&self, addend: u64) -> Self {
        match self {
            Self::Small(v) => {
                let wide = (u128::from(*v) << 1) + u128::from(addend);
                if wide <= u128::from(u64::MAX) {
                    Self::Small(wide as u64)
                } else {
                    Self::Big(vec![wide as u64, (wide >> 64) as u64])
                }
            }
            Self::Big(limbs) => {
                let mut out = Vec::with_capacity(limbs.len() + 1);
                let mut carry = u128::from(addend);
                for &limb in limbs {
                    let v = (u128::from(limb) << 1) + carry;
                    out.push(v as u64);
                    carry = v >> 64;
                }
                if carry != 0 {
                    out.push(carry as u64);
                }
                Self::from_words(out)
            }
        }
    }

    fn words(&self) -> &[u64] {
        match self {
            Self::Small(v) => std::slice::from_ref(v),
            Self::Big(limbs) => limbs,
        }
    }
}

#[inline]
fn step_moment(m: &mut [f64; 5], value: f64) {
    let [mean, m2, m3, m4, n] = *m;
    let prev_n = n;
    let next_n = n + 1.0;
    let delta = value - mean;
    let delta_n = delta / next_n;
    let delta_n_sq = delta_n * delta_n;
    let term = delta * delta_n * prev_n;
    m[0] = mean + delta_n;
    m[3] = m4
        + (term * delta_n_sq * (next_n * next_n - 3.0 * next_n + 3.0) + 6.0 * delta_n_sq * m2
            - 4.0 * delta_n * m3);
    m[2] = m3 + (term * delta_n * (next_n - 2.0) - 3.0 * delta_n * m2);
    m[1] = m2 + term;
    m[4] = next_n;
}

fn fold_moments_into(points: &[f64], dim: usize, out: &mut Vec<[f64; 5]>) {
    out.clear();
    out.resize(dim, [0.0; 5]);
    for point in points.chunks_exact(dim) {
        for (m, &v) in out.iter_mut().zip(point.iter()) {
            step_moment(m, v);
        }
    }
}

fn updated_moments_into(moments: &[[f64; 5]], point: &[f64], out: &mut Vec<[f64; 5]>) {
    out.clear();
    out.extend_from_slice(moments);
    for (m, &v) in out.iter_mut().zip(point.iter()) {
        step_moment(m, v);
    }
}

#[inline]
fn kurtosis_weight(m: &[f64; 5]) -> f64 {
    let m2 = m[1];
    let m4 = m[3];
    let n = m[4];
    let kurtosis = if m2 != 0.0 && m4 != 0.0 {
        (n * m4) / (m2 * m2)
    } else {
        0.0
    };
    // Match `np.maximum(kurtosis, 0.0)` which propagates NaN.
    let clamped = if kurtosis.is_nan() {
        f64::NAN
    } else if kurtosis > 0.0 {
        kurtosis
    } else {
        0.0
    };
    clamped.ln_1p()
}

fn kurtosis_weights_into(moments: &[[f64; 5]], out: &mut Vec<f64>) {
    out.clear();
    out.extend(moments.iter().map(kurtosis_weight));
}

fn feature_bounds(points: &[f64], dim: usize, feature: usize) -> (f64, f64) {
    let first = points[feature];
    let mut minimum = first;
    let mut maximum = first;
    for p in points.chunks_exact(dim).skip(1) {
        let v = p[feature];
        if v < minimum {
            minimum = v;
        }
        if v > maximum {
            maximum = v;
        }
    }
    (minimum, maximum)
}

#[derive(Debug, Clone, Default)]
struct BuildScratch {
    moments: Vec<[f64; 5]>,
    weights: Vec<f64>,
    left_points: Vec<f64>,
    right_points: Vec<f64>,
}

#[derive(Debug, Clone, Default)]
struct Scratch {
    points: Vec<f64>,
    build: BuildScratch,
}

/// Match `np.searchsorted(np.cumsum(weights), feature_random * total, side="left")`
/// including `NumPy`'s `finite < +inf < NaN` total ordering.
fn select_feature(weights: &[f64], feature_random: f64) -> Option<usize> {
    if weights.is_empty() {
        return None;
    }
    let mut total = 0.0f64;
    for &w in weights {
        total += w;
    }
    if total <= 0.0 {
        return None;
    }
    let target = feature_random * total;
    let mut running = 0.0f64;
    if target.is_nan() {
        for (i, &w) in weights.iter().enumerate() {
            running += w;
            if running.is_nan() {
                return Some(i);
            }
        }
    } else {
        for (i, &w) in weights.iter().enumerate() {
            running += w;
            if running.is_nan() || running >= target {
                return Some(i);
            }
        }
    }
    Some(weights.len() - 1)
}

#[derive(Debug, Clone)]
enum Node {
    Leaf {
        depth: usize,
        node_id: NodeId,
        /// Flat row-major points (`n_points * dim`).
        points: Vec<f64>,
    },
    Branch {
        depth: usize,
        node_id: NodeId,
        moments: Vec<[f64; 5]>,
        split_feature: usize,
        split_value: f64,
        left: Box<Self>,
        right: Box<Self>,
    },
}

impl Node {
    fn depth(&self) -> usize {
        match self {
            Self::Leaf { depth, .. } | Self::Branch { depth, .. } => *depth,
        }
    }

    fn node_id(&self) -> &NodeId {
        match self {
            Self::Leaf { node_id, .. } | Self::Branch { node_id, .. } => node_id,
        }
    }

    fn collect_points<'a>(&'a self, out: &mut Vec<f64>, stack: &mut Vec<&'a Self>) {
        match self {
            Self::Leaf { points, .. } => out.extend_from_slice(points),
            Self::Branch { left, right, .. } => {
                stack.clear();
                stack.push(right);
                stack.push(left);
                while let Some(node) = stack.pop() {
                    match node {
                        Self::Leaf { points, .. } => out.extend_from_slice(points),
                        Self::Branch { left, right, .. } => {
                            stack.push(right);
                            stack.push(left);
                        }
                    }
                }
            }
        }
    }

    fn leaf_size(&self, point: &[f64], dim: usize) -> usize {
        let mut node = self;
        loop {
            match node {
                Self::Leaf { points, .. } => return points.len() / dim,
                Self::Branch {
                    split_feature,
                    split_value,
                    left,
                    right,
                    ..
                } => {
                    node = if point[*split_feature] <= *split_value {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Insertion {
    path: Vec<(bool, Vec<[f64; 5]>)>,
    subtree: Node,
    draws: HashMap<NodeId, (f64, f64)>,
}

#[derive(Debug, Clone)]
struct Tree {
    max_depth: usize,
    dim: usize,
    rng: Rng,
    node_random: HashMap<NodeId, (f64, f64)>,
    root: Option<Node>,
}

impl Tree {
    fn new(max_depth: usize, dim: usize, rng: Rng) -> Self {
        Self {
            max_depth,
            dim,
            rng,
            node_random: HashMap::new(),
            root: None,
        }
    }

    fn random_values(
        rng: &Rng,
        cache: &HashMap<NodeId, (f64, f64)>,
        draws: &mut HashMap<NodeId, (f64, f64)>,
        node_id: &NodeId,
    ) -> (f64, f64) {
        if let Some(&v) = cache.get(node_id) {
            return v;
        }
        if let Some(&v) = draws.get(node_id) {
            return v;
        }
        let mut child_rng = match node_id {
            NodeId::Small(v) => rng.child(&[1, *v]),
            NodeId::Big(words) => {
                let mut path = Vec::with_capacity(1 + words.len());
                path.push(words.len() as u64);
                path.extend_from_slice(words);
                rng.child(&path)
            }
        };
        let v0 = child_rng.uniform(OPEN_UNIT_LOW, 1.0);
        let v1 = child_rng.uniform(OPEN_UNIT_LOW, 1.0);
        let pair = (v0, v1);
        draws.insert(node_id.clone(), pair);
        pair
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "recursive builder threads immutable cache, separate preview draws, and reusable scratch"
    )]
    fn build_node(
        rng: &Rng,
        max_depth: usize,
        dim: usize,
        cache: &HashMap<NodeId, (f64, f64)>,
        draws: &mut HashMap<NodeId, (f64, f64)>,
        points: &mut [f64],
        depth: usize,
        node_id: NodeId,
        precomputed: Option<(&[[f64; 5]], &[f64])>,
        scratch: &mut BuildScratch,
    ) -> Node {
        let n_points = points.len() / dim;
        if n_points <= 1 || depth >= max_depth {
            return Node::Leaf {
                depth,
                node_id,
                points: points.to_vec(),
            };
        }
        if let Some((m, w)) = precomputed {
            scratch.moments.clear();
            scratch.moments.extend_from_slice(m);
            scratch.weights.clear();
            scratch.weights.extend_from_slice(w);
        } else {
            fold_moments_into(points, dim, &mut scratch.moments);
            kurtosis_weights_into(&scratch.moments, &mut scratch.weights);
        }
        let total: f64 = scratch.weights.iter().copied().fold(0.0, |acc, w| acc + w);
        if total <= 0.0 {
            return Node::Leaf {
                depth,
                node_id,
                points: points.to_vec(),
            };
        }
        let (feature_random, split_random) = Self::random_values(rng, cache, draws, &node_id);
        let Some(feature) = select_feature(&scratch.weights, feature_random) else {
            return Node::Leaf {
                depth,
                node_id,
                points: points.to_vec(),
            };
        };

        let (minimum, maximum) = feature_bounds(points, dim, feature);
        if maximum <= minimum {
            return Node::Leaf {
                depth,
                node_id,
                points: points.to_vec(),
            };
        }
        let split_value = minimum + split_random * (maximum - minimum);
        scratch.left_points.clear();
        scratch.right_points.clear();
        for p in points.chunks_exact(dim) {
            if p[feature] <= split_value {
                scratch.left_points.extend_from_slice(p);
            } else {
                scratch.right_points.extend_from_slice(p);
            }
        }
        if scratch.left_points.is_empty() || scratch.right_points.is_empty() {
            return Node::Leaf {
                depth,
                node_id,
                points: points.to_vec(),
            };
        }

        // Preserve exact point ordering for Welford moment accumulation by
        // staging into reusable buffers and copying back before recursing.
        let left_len = scratch.left_points.len();
        points[..left_len].copy_from_slice(&scratch.left_points);
        points[left_len..].copy_from_slice(&scratch.right_points);
        let moments = scratch.moments.clone();
        let (left_points, right_points) = points.split_at_mut(left_len);

        let left_id = node_id.child(1);
        let right_id = node_id.child(2);
        let left = Self::build_node(
            rng,
            max_depth,
            dim,
            cache,
            draws,
            left_points,
            depth + 1,
            left_id,
            None,
            scratch,
        );
        let right = Self::build_node(
            rng,
            max_depth,
            dim,
            cache,
            draws,
            right_points,
            depth + 1,
            right_id,
            None,
            scratch,
        );
        Node::Branch {
            depth,
            node_id,
            moments,
            split_feature: feature,
            split_value,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    fn build(
        &mut self,
        points: &[f64],
        precomputed: Option<(&[[f64; 5]], &[f64])>,
        scratch: &mut Scratch,
    ) {
        let mut draws = HashMap::new();
        scratch.points.clear();
        scratch.points.extend_from_slice(points);
        let root = Self::build_node(
            &self.rng,
            self.max_depth,
            self.dim,
            &self.node_random,
            &mut draws,
            &mut scratch.points,
            0,
            NodeId::root(),
            precomputed,
            &mut scratch.build,
        );
        self.node_random.extend(draws);
        self.root = Some(root);
    }

    fn plan_insertion<'a>(
        &'a self,
        point: &[f64],
        scratch: &mut Scratch,
        stack: &mut Vec<&'a Node>,
    ) -> Insertion {
        let mut path: Vec<(bool, Vec<[f64; 5]>)> = Vec::new();
        let mut current = self.root.as_ref().expect("tree is built");
        loop {
            match current {
                Node::Leaf { .. } => break,
                Node::Branch {
                    node_id,
                    moments,
                    split_feature,
                    split_value,
                    left,
                    right,
                    ..
                } => {
                    updated_moments_into(moments, point, &mut scratch.build.moments);
                    kurtosis_weights_into(&scratch.build.moments, &mut scratch.build.weights);
                    let feature_random = self
                        .node_random
                        .get(node_id)
                        .expect("existing branch has cached random values")
                        .0;
                    let selected = select_feature(&scratch.build.weights, feature_random);
                    if selected != Some(*split_feature) {
                        break;
                    }
                    let go_left = point[*split_feature] <= *split_value;
                    path.push((go_left, scratch.build.moments.clone()));
                    current = if go_left { left } else { right };
                }
            }
        }
        scratch.points.clear();
        current.collect_points(&mut scratch.points, stack);
        scratch.points.extend_from_slice(point);
        let mut draws = HashMap::new();
        let subtree = Self::build_node(
            &self.rng,
            self.max_depth,
            self.dim,
            &self.node_random,
            &mut draws,
            &mut scratch.points,
            current.depth(),
            current.node_id().clone(),
            None,
            &mut scratch.build,
        );
        Insertion {
            path,
            subtree,
            draws,
        }
    }

    fn apply(&mut self, insertion: Insertion) {
        self.node_random.extend(insertion.draws);
        if insertion.path.is_empty() {
            self.root = Some(insertion.subtree);
            return;
        }
        let mut slot = self.root.as_mut().expect("tree is built");
        let last_idx = insertion.path.len() - 1;
        for (idx, (go_left, moments)) in insertion.path.into_iter().enumerate() {
            match slot {
                Node::Branch {
                    moments: branch_moments,
                    left,
                    right,
                    ..
                } => {
                    *branch_moments = moments;
                    if idx == last_idx {
                        if go_left {
                            **left = insertion.subtree;
                        } else {
                            **right = insertion.subtree;
                        }
                        return;
                    }
                    slot = if go_left { left } else { right };
                }
                Node::Leaf { .. } => unreachable!("path follows existing branches"),
            }
        }
    }
}

/// Serializable state of one tree in an [`RHF`] detector.
#[derive(Debug, Clone)]
pub struct TreeState {
    /// Cached `(node_id_words, feature_random, split_random)` entries.
    pub node_random: Vec<(Vec<u64>, f64, f64)>,
    /// Preorder node kinds (`1` = branch, `0` = leaf).
    pub is_branch: Vec<u8>,
    /// Preorder depths.
    pub depth: Vec<usize>,
    /// Preorder `NodeId` word lists.
    pub node_ids: Vec<Vec<u64>>,
    /// Branch split features in preorder.
    pub split_feature: Vec<usize>,
    /// Branch split values in preorder.
    pub split_value: Vec<f64>,
    /// Branch moments in preorder (`n_branches * dim * 5`).
    pub moments: Vec<f64>,
    /// Leaf point counts in preorder.
    pub leaf_sizes: Vec<usize>,
    /// Leaf points flattened in preorder (`sum(leaf_sizes) * dim`).
    pub leaf_points: Vec<f64>,
}

/// Serializable state of an [`RHF`] detector shared with Python.
#[derive(Debug, Clone)]
pub struct ForestState {
    /// Feature count once established, or `None` before the first point.
    pub dim: Option<usize>,
    /// Root stream seed (`_root_rng.key[0]`).
    pub root_seed: u64,
    /// Number of observations represented in the active reference forest.
    pub forest_size: usize,
    /// Buffered initial window points (`rows * dim`).
    pub initial_window: Vec<f64>,
    /// Buffered current replacement window points (`rows * dim`).
    pub current_window: Vec<f64>,
    /// Built trees (`0` before initial window completes, else `n_trees`).
    pub trees: Vec<TreeState>,
}

/// `STREamRHF` tree-based streaming anomaly detector.
#[derive(Debug, Clone)]
pub struct RHF {
    n_trees: usize,
    max_depth: usize,
    window_size: usize,
    dim: Option<usize>,
    root_seed: u64,
    root_rng: Rng,
    initial_window: Vec<f64>,
    current_window: Vec<f64>,
    trees: Vec<Tree>,
    forest_size: usize,
    previewed: Option<(Vec<f64>, Vec<Insertion>)>,
    scratch: Scratch,
}

enum ImportFrame {
    Visit,
    AssembleBranch {
        depth: usize,
        node_id: NodeId,
        moments: Vec<[f64; 5]>,
        split_feature: usize,
        split_value: f64,
    },
}

impl RHF {
    /// Create a new detector matching Python's `RHF`.
    ///
    /// # Errors
    ///
    /// Returns [`RhfError::InvalidParameter`] when a parameter is out of range.
    pub fn new(
        n_trees: usize,
        max_depth: usize,
        window_size: usize,
        root_seed: u64,
    ) -> Result<Self, RhfError> {
        if n_trees < 1 {
            return Err(RhfError::InvalidParameter(
                "n_trees must be a positive integer",
            ));
        }
        if max_depth < 1 {
            return Err(RhfError::InvalidParameter(
                "max_depth must be a positive integer",
            ));
        }
        if window_size < 2 {
            return Err(RhfError::InvalidParameter(
                "window_size must be an integer greater than 1",
            ));
        }
        Ok(Self {
            n_trees,
            max_depth,
            window_size,
            dim: None,
            root_seed,
            root_rng: Rng::new(root_seed),
            initial_window: Vec::new(),
            current_window: Vec::new(),
            trees: Vec::new(),
            forest_size: 0,
            previewed: None,
            scratch: Scratch::default(),
        })
    }

    /// Number of trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Maximum depth per tree.
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Window size for initial fit and replacements.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Whether the reference forest has been built.
    #[must_use]
    pub fn ready(&self) -> bool {
        !self.trees.is_empty()
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let observed = if self.trees.is_empty() {
            self.dim.map_or(0, |d| self.initial_window.len() / d)
        } else {
            self.forest_size
        };
        (!self.trees.is_empty(), observed, self.window_size)
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), RhfError> {
        if values.is_empty() {
            return Err(RhfError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(RhfError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(RhfError::NotFinite);
        }
        Ok(())
    }

    fn build_forest(&mut self, points: &[f64]) {
        let dim = self.dim.expect("dim established before building forest");
        let n_points = points.len() / dim;
        let root_stats = if n_points > 1 && self.max_depth > 0 {
            let mut m = Vec::with_capacity(dim);
            fold_moments_into(points, dim, &mut m);
            let mut w = Vec::with_capacity(dim);
            kurtosis_weights_into(&m, &mut w);
            Some((m, w))
        } else {
            None
        };
        let precomputed = root_stats
            .as_ref()
            .map(|(m, w)| (m.as_slice(), w.as_slice()));
        self.trees.clear();
        self.trees.reserve(self.n_trees);
        for tree_index in 0..self.n_trees {
            let mut tree = Tree::new(
                self.max_depth,
                dim,
                self.root_rng.child(&[tree_index as u64]),
            );
            tree.build(points, precomputed, &mut self.scratch);
            self.trees.push(tree);
        }
        self.forest_size = n_points;
    }

    /// Insert one sample and replace the forest at window boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`RhfError`] if empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), RhfError> {
        self.validate_values(values)?;
        let dim = *self.dim.get_or_insert(values.len());
        if self.trees.is_empty() {
            self.initial_window.extend_from_slice(values);
            if self.initial_window.len() == self.window_size * dim {
                let points = std::mem::take(&mut self.initial_window);
                self.build_forest(&points);
            }
            return Ok(());
        }

        let previewed = self.previewed.take();
        let insertions = match previewed {
            Some((prev_pt, ins))
                if prev_pt.len() == values.len()
                    && prev_pt
                        .iter()
                        .zip(values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()) =>
            {
                ins
            }
            _ => {
                let mut stack = Vec::new();
                self.trees
                    .iter()
                    .map(|tree| tree.plan_insertion(values, &mut self.scratch, &mut stack))
                    .collect()
            }
        };
        for (tree, ins) in self.trees.iter_mut().zip(insertions) {
            tree.apply(ins);
        }
        self.forest_size += 1;
        self.current_window.extend_from_slice(values);
        if self.current_window.len() == self.window_size * dim {
            let points = std::mem::take(&mut self.current_window);
            self.build_forest(&points);
        }
        Ok(())
    }

    /// Return the candidate-inclusive `STREamRHF` leaf-mass score.
    ///
    /// Caches planned insertions so learning the exact same point next applies
    /// them directly without replanning.
    ///
    /// # Errors
    ///
    /// Returns [`RhfError`] if empty, non-finite, or mismatched in width.
    pub fn score(&mut self, values: &[f64]) -> Result<f64, RhfError> {
        self.validate_values(values)?;
        if self.trees.is_empty() {
            return Ok(0.0);
        }
        let dim = values.len();
        let candidate_size = (self.forest_size + 1) as f64;
        let mut stack = Vec::new();
        let insertions: Vec<Insertion> = self
            .trees
            .iter()
            .map(|tree| tree.plan_insertion(values, &mut self.scratch, &mut stack))
            .collect();
        let mut score = 0.0f64;
        for ins in &insertions {
            let leaf_size = ins.subtree.leaf_size(values, dim);
            if leaf_size > 0 {
                score += (candidate_size / (leaf_size as f64)).ln();
            }
        }
        self.previewed = Some((values.to_vec(), insertions));
        Ok(score)
    }

    /// Export learned state in the portable layout shared with Python.
    /// Transient `previewed` insertions are intentionally omitted.
    #[must_use]
    pub fn export(&self) -> ForestState {
        let trees: Vec<TreeState> = self.trees.iter().map(Self::export_tree).collect();
        ForestState {
            dim: self.dim,
            root_seed: self.root_seed,
            forest_size: self.forest_size,
            initial_window: self.initial_window.clone(),
            current_window: self.current_window.clone(),
            trees,
        }
    }

    fn export_tree(tree: &Tree) -> TreeState {
        let mut node_random: Vec<(Vec<u64>, f64, f64)> = tree
            .node_random
            .iter()
            .map(|(k, &(a, b))| (k.words().to_vec(), a, b))
            .collect();
        // Deterministic ordering by (len, words) so pickles are byte-reproducible.
        node_random.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut is_branch = Vec::new();
        let mut depth = Vec::new();
        let mut node_ids = Vec::new();
        let mut split_feature = Vec::new();
        let mut split_value = Vec::new();
        let mut moments = Vec::new();
        let mut leaf_sizes = Vec::new();
        let mut leaf_points = Vec::new();

        if let Some(root) = &tree.root {
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                match node {
                    Node::Leaf {
                        depth: d,
                        node_id,
                        points,
                    } => {
                        is_branch.push(0);
                        depth.push(*d);
                        node_ids.push(node_id.words().to_vec());
                        leaf_sizes.push(points.len() / tree.dim);
                        leaf_points.extend_from_slice(points);
                    }
                    Node::Branch {
                        depth: d,
                        node_id,
                        moments: m,
                        split_feature: sf,
                        split_value: sv,
                        left,
                        right,
                    } => {
                        is_branch.push(1);
                        depth.push(*d);
                        node_ids.push(node_id.words().to_vec());
                        split_feature.push(*sf);
                        split_value.push(*sv);
                        for row in m {
                            moments.extend_from_slice(row);
                        }
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
        }
        TreeState {
            node_random,
            is_branch,
            depth,
            node_ids,
            split_feature,
            split_value,
            moments,
            leaf_sizes,
            leaf_points,
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`RhfError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &ForestState) -> Result<(), RhfError> {
        let invalid = RhfError::InvalidState;
        let root_rng = Rng::new(state.root_seed);

        let (initial_window, current_window, trees) = match state.dim {
            None => {
                if !state.initial_window.is_empty()
                    || !state.current_window.is_empty()
                    || !state.trees.is_empty()
                    || state.forest_size != 0
                {
                    return Err(invalid("uninitialized RHF cannot hold windows or trees"));
                }
                (Vec::new(), Vec::new(), Vec::new())
            }
            Some(d) => {
                if d == 0 {
                    return Err(invalid("dim must be positive"));
                }
                if state.initial_window.len() % d != 0
                    || state.current_window.len() % d != 0
                    || !state.initial_window.iter().all(|v| v.is_finite())
                    || !state.current_window.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("windows must hold finite d-wide points"));
                }
                let init_rows = state.initial_window.len() / d;
                let cur_rows = state.current_window.len() / d;
                if init_rows >= self.window_size || cur_rows >= self.window_size {
                    return Err(invalid("window length must be < window_size"));
                }
                let trees = if state.trees.is_empty() {
                    if cur_rows != 0 || state.forest_size != 0 {
                        return Err(invalid(
                            "unfitted RHF cannot hold current_window or forest_size",
                        ));
                    }
                    Vec::new()
                } else {
                    if state.trees.len() != self.n_trees || init_rows != 0 {
                        return Err(invalid("fitted RHF tree count or initial_window mismatch"));
                    }
                    state
                        .trees
                        .iter()
                        .enumerate()
                        .map(|(idx, ts)| {
                            Self::import_tree(ts, self.max_depth, d, root_rng.child(&[idx as u64]))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                (
                    state.initial_window.clone(),
                    state.current_window.clone(),
                    trees,
                )
            }
        };

        self.dim = state.dim;
        self.root_seed = state.root_seed;
        self.root_rng = root_rng;
        self.forest_size = state.forest_size;
        self.initial_window = initial_window;
        self.current_window = current_window;
        self.trees = trees;
        self.previewed = None;
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "iterative preorder decoder with full validation"
    )]
    fn import_tree(
        ts: &TreeState,
        max_depth: usize,
        dim: usize,
        rng: Rng,
    ) -> Result<Tree, RhfError> {
        let invalid = RhfError::InvalidState;
        let n_nodes = ts.is_branch.len();
        if n_nodes == 0 || ts.depth.len() != n_nodes || ts.node_ids.len() != n_nodes {
            return Err(invalid("tree preorder metadata mismatch"));
        }
        let mut node_random = HashMap::with_capacity(ts.node_random.len());
        for (words, a, b) in &ts.node_random {
            if !a.is_finite() || !b.is_finite() {
                return Err(invalid("non-finite node_random value"));
            }
            node_random.insert(NodeId::from_words(words.clone()), (*a, *b));
        }

        let mut cursor = 0usize;
        let mut branch_cursor = 0usize;
        let mut leaf_cursor = 0usize;
        let mut point_cursor = 0usize;
        let mut work = vec![ImportFrame::Visit];
        let mut built: Vec<Node> = Vec::new();

        while let Some(frame) = work.pop() {
            match frame {
                ImportFrame::AssembleBranch {
                    depth,
                    node_id,
                    moments,
                    split_feature,
                    split_value,
                } => {
                    let right = built.pop().ok_or(invalid("missing right child"))?;
                    let left = built.pop().ok_or(invalid("missing left child"))?;
                    built.push(Node::Branch {
                        depth,
                        node_id,
                        moments,
                        split_feature,
                        split_value,
                        left: Box::new(left),
                        right: Box::new(right),
                    });
                }
                ImportFrame::Visit => {
                    if cursor >= n_nodes {
                        return Err(invalid("truncated preorder RHF tree"));
                    }
                    let kind = ts.is_branch[cursor];
                    let d = ts.depth[cursor];
                    let nid = NodeId::from_words(ts.node_ids[cursor].clone());
                    cursor += 1;
                    if kind == 0 {
                        if leaf_cursor >= ts.leaf_sizes.len() {
                            return Err(invalid("truncated leaf_sizes"));
                        }
                        let sz = ts.leaf_sizes[leaf_cursor];
                        leaf_cursor += 1;
                        let needed = sz.checked_mul(dim).ok_or(invalid("leaf point overflow"))?;
                        if point_cursor + needed > ts.leaf_points.len() {
                            return Err(invalid("truncated leaf_points"));
                        }
                        let slice = &ts.leaf_points[point_cursor..point_cursor + needed];
                        if !slice.iter().all(|v| v.is_finite()) {
                            return Err(invalid("non-finite leaf point"));
                        }
                        let points = slice.to_vec();
                        point_cursor += needed;
                        built.push(Node::Leaf {
                            depth: d,
                            node_id: nid,
                            points,
                        });
                    } else if kind == 1 {
                        if branch_cursor >= ts.split_feature.len()
                            || branch_cursor >= ts.split_value.len()
                        {
                            return Err(invalid("truncated branch metadata"));
                        }
                        let sf = ts.split_feature[branch_cursor];
                        let sv = ts.split_value[branch_cursor];
                        if sf >= dim || !sv.is_finite() {
                            return Err(invalid("invalid branch split"));
                        }
                        let m_start = branch_cursor * dim * 5;
                        let m_end = m_start + dim * 5;
                        if m_end > ts.moments.len() {
                            return Err(invalid("truncated branch moments"));
                        }
                        let mut moments = Vec::with_capacity(dim);
                        for chunk in ts.moments[m_start..m_end].chunks_exact(5) {
                            moments.push([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4]]);
                        }
                        branch_cursor += 1;
                        if !node_random.contains_key(&nid) {
                            return Err(invalid("branch missing cached node_random"));
                        }
                        work.push(ImportFrame::AssembleBranch {
                            depth: d,
                            node_id: nid,
                            moments,
                            split_feature: sf,
                            split_value: sv,
                        });
                        work.push(ImportFrame::Visit);
                        work.push(ImportFrame::Visit);
                    } else {
                        return Err(invalid("invalid node kind"));
                    }
                }
            }
        }

        if cursor != n_nodes
            || branch_cursor != ts.split_feature.len()
            || branch_cursor != ts.split_value.len()
            || branch_cursor * dim * 5 != ts.moments.len()
            || leaf_cursor != ts.leaf_sizes.len()
            || point_cursor != ts.leaf_points.len()
            || built.len() != 1
        {
            return Err(invalid("trailing data in RHF tree state"));
        }

        Ok(Tree {
            max_depth,
            dim,
            rng,
            node_random,
            root: Some(built.pop().expect("single root")),
        })
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    #[test]
    fn node_id_handles_depths_past_64() {
        let mut id = NodeId::root();
        for _ in 0..70 {
            id = id.child(2);
        }
        assert!(id.words().len() >= 2);
    }

    #[test]
    fn select_feature_handles_inf_and_nan_like_numpy() {
        assert_eq!(select_feature(&[0.0, 0.0, 0.0], 0.5), None);
        assert_eq!(select_feature(&[1.0, f64::INFINITY, 2.0], 0.5), Some(1));
        assert_eq!(select_feature(&[f64::NAN, 1.0, 2.0], 0.5), Some(0));
        assert_eq!(select_feature(&[1.0, f64::NAN, 2.0], 0.5), Some(1));
        assert_eq!(select_feature(&[1.0, 2.0, f64::NAN], 0.5), Some(2));
        assert_eq!(
            select_feature(
                &[f64::INFINITY, 0.0, f64::NAN, 1.0, 0.0, f64::INFINITY, 2.0],
                0.5
            ),
            Some(2)
        );
    }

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
            let mut orig = RHF::new(4, 5, 16, 42).unwrap();
            for p in &points[..stop] {
                orig.learn(p).unwrap();
            }
            let mut restored = RHF::new(4, 5, 16, 999).unwrap();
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
        let mut rhf = RHF::new(2, 4, 6, 1).unwrap();
        for i in 0..8 {
            rhf.learn(&[(i % 3) as f64, ((i * 5) % 7) as f64]).unwrap();
        }
        let mut bad = rhf.export();
        bad.trees[0].is_branch.pop();
        assert!(rhf.import(&bad).is_err());

        let mut bad2 = rhf.export();
        bad2.trees[0].node_random.clear();
        assert!(rhf.import(&bad2).is_err());
    }
}
