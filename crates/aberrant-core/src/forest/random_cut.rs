//! Random Cut Forest, a port of `aberrant/model/forest/random_cut.py`.
//!
//! Given the same seed, parameters and stream, [`RandomCutForest`] builds the
//! same trees as the Python model and returns the same scores, bit for bit:
//! the trees draw the same uniforms from the same [`Rng`] streams, and all
//! arithmetic is plain IEEE 754 in the same order (sums run left to right).
//!
//! Each tree keeps its nodes in an arena. A node is a leaf when it has no
//! children; a leaf stores its point as a box whose corners are equal, and
//! counts the window entries that hold that point. Removal always takes the
//! oldest point, so each tree maps the window to leaves with a queue.
//!
//! The Python model reuses the walks it planned while scoring when it learns
//! the same point; that is a speed-up with the same result as walking again,
//! which is what this port does.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;

use crate::rng::Rng;

/// The index of a missing node.
const NONE: u32 = u32::MAX;
/// The largest supported `sample_size`, so that node indices fit in `u32`.
const MAX_SAMPLE_SIZE: usize = 1 << 30;

/// Invalid parameters or input of a [`RandomCutForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForestError {
    /// A parameter was out of range; the message names it.
    InvalidParameter(&'static str),
    /// A point was empty.
    Empty,
    /// A point had a different number of values than the first one learned.
    Dimension {
        /// The number of values of the first learned point.
        expected: usize,
        /// The number of values received.
        got: usize,
    },
    /// A point held a NaN or an infinite value.
    NotFinite,
    /// Two points lay so far apart that their distance overflowed.
    Overflow,
    /// An imported [`ForestState`] was inconsistent; the message says how.
    InvalidState(&'static str),
}

impl fmt::Display for ForestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Empty => f.write_str("Input cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::Overflow => f.write_str("The sum of the window spans overflows"),
            Self::InvalidState(message) => write!(f, "Invalid forest state: {message}"),
        }
    }
}

impl Error for ForestError {}

/// One arena slot: a branch with two children or a leaf without any.
#[derive(Debug, Clone, Copy)]
struct Node {
    parent: u32,
    left: u32,
    right: u32,
    /// Points below the node, duplicates included.
    size: u32,
    cut_dim: u32,
    cut: f64,
}

impl Node {
    fn leaf() -> Self {
        Self {
            parent: NONE,
            left: NONE,
            right: NONE,
            size: 1,
            cut_dim: 0,
            cut: 0.0,
        }
    }

    fn is_leaf(self) -> bool {
        self.left == NONE
    }
}

/// Where inserting a point into one tree would attach it.
///
/// The walk passes the branches in `path`, each with whether it goes left,
/// and stops at `end`: a node that the sampled `cut` (dimension and value)
/// separates from the point, or, without a cut, the leaf the point reaches.
#[derive(Debug, Clone, Default)]
struct Walk {
    path: Vec<(u32, bool)>,
    end: u32,
    cut: Option<(usize, f64)>,
    /// Running sums of spans, one per dimension.
    sums: Vec<f64>,
}

/// One random cut tree over the points of the window.
#[derive(Debug, Clone)]
struct Tree {
    rng: Rng,
    dim: usize,
    nodes: Vec<Node>,
    /// `2 * dim` values per node: the lower corner, then the upper corner.
    boxes: Vec<f64>,
    free: Vec<u32>,
    root: u32,
    /// The leaf of each window entry, oldest first.
    leaves: VecDeque<u32>,
}

impl Tree {
    fn new(rng: Rng) -> Self {
        Self {
            rng,
            dim: 0,
            nodes: Vec::new(),
            boxes: Vec::new(),
            free: Vec::new(),
            root: NONE,
            leaves: VecDeque::new(),
        }
    }

    fn node(&self, index: u32) -> Node {
        self.nodes[index as usize]
    }

    fn node_mut(&mut self, index: u32) -> &mut Node {
        &mut self.nodes[index as usize]
    }

    /// The offset of a node's box in `boxes`.
    fn start(&self, index: u32) -> usize {
        index as usize * 2 * self.dim
    }

    fn low(&self, index: u32) -> &[f64] {
        let start = self.start(index);
        &self.boxes[start..start + self.dim]
    }

    fn alloc(&mut self, node: Node) -> u32 {
        if let Some(index) = self.free.pop() {
            self.nodes[index as usize] = node;
            return index;
        }
        let index = u32::try_from(self.nodes.len()).expect("sample_size bounds the arena");
        self.nodes.push(node);
        self.boxes.resize(self.boxes.len() + 2 * self.dim, 0.0);
        index
    }

    fn new_leaf(&mut self, point: &[f64]) -> u32 {
        let index = self.alloc(Node::leaf());
        let (start, dim) = (self.start(index), self.dim);
        self.boxes[start..start + dim].copy_from_slice(point);
        self.boxes[start + dim..start + 2 * dim].copy_from_slice(point);
        index
    }

    /// Set the box of `target` to the box of `source` grown to hold `point`.
    fn set_grown_box(&mut self, target: u32, source: u32, point: &[f64]) {
        let (to, from, dim) = (self.start(target), self.start(source), self.dim);
        for (j, &value) in point.iter().enumerate() {
            self.boxes[to + j] = self.boxes[from + j].min(value);
            self.boxes[to + dim + j] = self.boxes[from + dim + j].max(value);
        }
    }

    /// Walk `point` down as an insertion would, drawing cuts.
    ///
    /// At each branch, the cut is sampled from the branch's box grown to
    /// hold the point: a uniform offset along the spans laid end to end. A
    /// box without span draws nothing. The walk stops at the first cut that
    /// falls outside the branch's own box, or at a leaf.
    fn walk(&mut self, point: &[f64], walk: &mut Walk) {
        let dim = self.dim;
        walk.path.clear();
        walk.cut = None;
        walk.sums.resize(dim, 0.0);
        let mut node = self.root;
        while !self.node(node).is_leaf() {
            let start = self.start(node);
            let low = &self.boxes[start..start + dim];
            let high = &self.boxes[start + dim..start + 2 * dim];
            let mut total = 0.0;
            for j in 0..dim {
                let span = high[j].max(point[j]) - low[j].min(point[j]);
                total = if j == 0 { span } else { total + span };
                walk.sums[j] = total;
            }
            let drawing = total > 0.0;
            let u = if drawing { self.rng.random() } else { 0.0 };
            let offset = u * total;
            // The running sums are sorted, so this counts the sums at or
            // below the offset. A NaN offset, from a zero draw on an infinite
            // span, counts all of them, as NumPy's searchsorted does.
            let cut_dim = walk
                .sums
                .iter()
                .position(|&sum| sum > offset)
                .unwrap_or(dim)
                .min(dim - 1);
            let before = if cut_dim == 0 {
                0.0
            } else {
                walk.sums[cut_dim - 1]
            };
            let cut = low[cut_dim].min(point[cut_dim]) + (offset - before);
            if drawing && (cut <= low[cut_dim] || cut >= high[cut_dim]) {
                walk.end = node;
                walk.cut = Some((cut_dim, cut));
                return;
            }
            let branch = self.node(node);
            let go_left = point[branch.cut_dim as usize] <= branch.cut;
            walk.path.push((node, go_left));
            node = if go_left { branch.left } else { branch.right };
        }
        walk.end = node;
    }

    /// The collusive displacement `point` would have after the insertion `walk` describes.
    ///
    /// That is the largest ratio of a sibling's size to the size of the
    /// subtree that holds the point, over the point's ancestors.
    fn codisp(&self, point: &[f64], walk: &Walk) -> f64 {
        let end = self.node(walk.end);
        let mut largest = if end.is_leaf() && self.low(walk.end) == point {
            // A duplicate joins the leaf it reaches.
            0.0
        } else {
            // The point becomes a new leaf whose sibling is `end`.
            f64::from(end.size)
        };
        let mut size = end.size + 1;
        for &(parent, go_left) in walk.path.iter().rev() {
            let parent = self.node(parent);
            let sibling = if go_left { parent.right } else { parent.left };
            let ratio = f64::from(self.node(sibling).size) / f64::from(size);
            if ratio > largest {
                largest = ratio;
            }
            size = parent.size + 1;
        }
        largest
    }

    /// The collusive displacement of `point`, leaving the generator where it was.
    fn score(&mut self, point: &[f64], walk: &mut Walk) -> f64 {
        let (state, increment) = self.rng.state();
        self.walk(point, walk);
        self.rng.set_state(state, increment);
        self.codisp(point, walk)
    }

    /// Insert `point` as the newest window entry.
    fn insert(&mut self, point: &[f64], walk: &mut Walk) -> Result<(), ForestError> {
        if self.root == NONE {
            self.dim = point.len();
            let leaf = self.new_leaf(point);
            self.root = leaf;
            self.leaves.push_back(leaf);
            return Ok(());
        }
        self.walk(point, walk);
        let end = walk.end;
        let node = if let Some((cut_dim, cut)) = walk.cut {
            let leaf = self.new_leaf(point);
            self.join(leaf, end, cut_dim, cut, point)
        } else if self.low(end) == point {
            self.node_mut(end).size += 1;
            self.leaves.push_back(end);
            end
        } else {
            let (cut_dim, cut) = self.split(end, point, &mut walk.sums)?;
            let leaf = self.new_leaf(point);
            self.join(leaf, end, cut_dim, cut, point)
        };

        let Some(&(parent, go_left)) = walk.path.last() else {
            self.root = node;
            self.node_mut(node).parent = NONE;
            return Ok(());
        };
        if go_left {
            self.node_mut(parent).left = node;
        } else {
            self.node_mut(parent).right = node;
        }
        self.node_mut(node).parent = parent;
        // Each ancestor gains the point.
        for &(ancestor, _) in &walk.path {
            self.node_mut(ancestor).size += 1;
            self.set_grown_box(ancestor, ancestor, point);
        }
        Ok(())
    }

    /// Make a branch over the new `leaf` and `other` that cuts at `cut`.
    fn join(&mut self, leaf: u32, other: u32, cut_dim: usize, cut: f64, point: &[f64]) -> u32 {
        let (left, right) = if point[cut_dim] <= cut {
            (leaf, other)
        } else {
            (other, leaf)
        };
        let branch = self.alloc(Node {
            parent: NONE,
            left,
            right,
            size: self.node(other).size + 1,
            cut_dim: u32::try_from(cut_dim).expect("dimension fits in u32"),
            cut,
        });
        self.set_grown_box(branch, other, point);
        self.node_mut(left).parent = branch;
        self.node_mut(right).parent = branch;
        self.leaves.push_back(leaf);
        branch
    }

    /// Draw a cut between the point of `leaf` and a different `point`.
    ///
    /// The dimension is drawn with weights proportional to the distances
    /// along each dimension, and the value uniformly between the two points;
    /// a value that does not separate them falls back to the midpoint.
    fn split(
        &mut self,
        leaf: u32,
        point: &[f64],
        cdf: &mut [f64],
    ) -> Result<(usize, f64), ForestError> {
        let dim = self.dim;
        let start = self.start(leaf);
        let existing = &self.boxes[start..start + dim];
        let mut total = 0.0;
        for j in 0..dim {
            let diff = (existing[j] - point[j]).abs();
            total = if j == 0 { diff } else { total + diff };
        }
        if total <= 0.0 {
            return Ok((0, existing[0]));
        }
        if !total.is_finite() {
            return Err(ForestError::Overflow);
        }
        // `rng.choice(dim, p=diffs / total)`: a uniform searched in the
        // cumulative probabilities, normalized by their last entry.
        let mut sum = 0.0;
        for j in 0..dim {
            let prob = (existing[j] - point[j]).abs() / total;
            sum = if j == 0 { prob } else { sum + prob };
            cdf[j] = sum;
        }
        let last = cdf[dim - 1];
        let u = self.rng.random();
        let cut_dim = cdf[..dim]
            .iter()
            .position(|&value| value / last > u)
            .unwrap_or(dim)
            .min(dim - 1);

        let (existing, new) = (existing[cut_dim], point[cut_dim]);
        // Python's min and max keep the first argument on ties.
        let low = if new < existing { new } else { existing };
        let high = if new > existing { new } else { existing };
        let mut cut = self.rng.uniform(low, high);
        if (existing <= cut) == (new <= cut) {
            // Python's midpoint, which overflows where f64::midpoint would not.
            #[expect(clippy::manual_midpoint, reason = "must match Python")]
            {
                cut = (low + high) / 2.0;
            }
        }
        Ok((cut_dim, cut))
    }

    /// Remove the oldest window entry.
    fn remove_oldest(&mut self) {
        let Some(leaf) = self.leaves.pop_front() else {
            return;
        };
        if self.node(leaf).size > 1 {
            // The leaf keeps its point, so no box changes.
            let mut ancestor = leaf;
            while ancestor != NONE {
                self.node_mut(ancestor).size -= 1;
                ancestor = self.node(ancestor).parent;
            }
            return;
        }
        self.free.push(leaf);
        let parent = self.node(leaf).parent;
        if parent == NONE {
            self.root = NONE;
            return;
        }
        let Node {
            left,
            right,
            parent: grandparent,
            ..
        } = self.node(parent);
        let sibling = if left == leaf { right } else { left };
        self.free.push(parent);
        self.node_mut(sibling).parent = grandparent;
        if grandparent == NONE {
            self.root = sibling;
            return;
        }
        if self.node(grandparent).left == parent {
            self.node_mut(grandparent).left = sibling;
        } else {
            self.node_mut(grandparent).right = sibling;
        }
        // Every ancestor loses one point. A box merges its children's boxes,
        // so boxes shrink only up to the first one that stays the same.
        let mut node = grandparent;
        let mut settled = false;
        while node != NONE {
            self.node_mut(node).size -= 1;
            if !settled {
                settled = !self.merge_children(node);
            }
            node = self.node(node).parent;
        }
    }

    /// Set a branch's box to the merge of its children's; return whether it
    /// changed.
    fn merge_children(&mut self, branch: u32) -> bool {
        let Node { left, right, .. } = self.node(branch);
        let (to, a, b, dim) = (
            self.start(branch),
            self.start(left),
            self.start(right),
            self.dim,
        );
        let mut changed = false;
        for j in 0..dim {
            let low = self.boxes[a + j].min(self.boxes[b + j]);
            let high = self.boxes[a + dim + j].max(self.boxes[b + dim + j]);
            changed |= low.to_bits() != self.boxes[to + j].to_bits();
            changed |= high.to_bits() != self.boxes[to + dim + j].to_bits();
            self.boxes[to + j] = low;
            self.boxes[to + dim + j] = high;
        }
        changed
    }

    /// The tree in the portable layout of [`TreeState`].
    fn export(&self) -> TreeState {
        let dim = self.dim;
        let mut state = TreeState {
            rng: self.rng.state(),
            ..TreeState::default()
        };
        if self.root == NONE {
            return state;
        }
        let mut order = vec![NONE; self.nodes.len()];
        let mut stack = vec![self.root];
        while let Some(index) = stack.pop() {
            order[index as usize] = u32::try_from(state.size.len()).expect("arena index");
            let node = self.node(index);
            let start = self.start(index);
            state.size.push(u64::from(node.size));
            state.low.extend_from_slice(&self.boxes[start..start + dim]);
            state
                .high
                .extend_from_slice(&self.boxes[start + dim..start + 2 * dim]);
            if node.is_leaf() {
                state.cut_dim.push(-1);
                state.cut.push(0.0);
            } else {
                state.cut_dim.push(i64::from(node.cut_dim));
                state.cut.push(node.cut);
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        state.leaves = self
            .leaves
            .iter()
            .map(|&leaf| u64::from(order[leaf as usize]))
            .collect();
        state
    }

    /// A tree of `dim`-valued points from `state`, holding `window` entries.
    ///
    /// Nodes keep their preorder positions as arena indices.
    fn import(
        mut rng: Rng,
        dim: usize,
        state: &TreeState,
        window: usize,
    ) -> Result<Self, ForestError> {
        let invalid = ForestError::InvalidState;
        let count = state.size.len();
        let box_values = count
            .checked_mul(dim)
            .ok_or(invalid("tree box array length overflows"))?;
        if state.cut_dim.len() != count
            || state.cut.len() != count
            || state.low.len() != box_values
            || state.high.len() != box_values
        {
            return Err(invalid("tree arrays differ in length"));
        }
        if state.leaves.len() != window || (count == 0) != (window == 0) {
            return Err(invalid("tree does not hold the window"));
        }
        if count > 2 * MAX_SAMPLE_SIZE {
            return Err(invalid("tree is too large"));
        }
        if !state.cut.iter().all(|v| v.is_finite())
            || !state.low.iter().all(|v| v.is_finite())
            || !state.high.iter().all(|v| v.is_finite())
        {
            return Err(invalid("tree holds non-finite floats"));
        }
        let boxes_cap = box_values
            .checked_mul(2)
            .ok_or(invalid("tree box buffer length overflows"))?;
        let (state_bits, increment) = state.rng;
        rng.set_state(state_bits, increment);
        let mut tree = Self::new(rng);
        tree.dim = dim;
        tree.nodes = Vec::with_capacity(count);
        tree.boxes = Vec::with_capacity(boxes_cap);
        // Branches whose children are not all placed yet.
        let mut open: Vec<u32> = Vec::new();
        for i in 0..count {
            let index = u32::try_from(i).expect("bounded above");
            let parent = match open.last() {
                Some(&parent) => {
                    let node = &mut tree.nodes[parent as usize];
                    if node.left == NONE {
                        node.left = index;
                    } else {
                        node.right = index;
                        open.pop();
                    }
                    parent
                }
                None if i == 0 => NONE,
                None => return Err(invalid("nodes after the end of the tree")),
            };
            let size = u32::try_from(state.size[i])
                .ok()
                .filter(|&size| size >= 1)
                .ok_or(invalid("node size out of range"))?;
            let mut node = Node {
                parent,
                size,
                ..Node::leaf()
            };
            let (low, high) = (
                &state.low[i * dim..(i + 1) * dim],
                &state.high[i * dim..(i + 1) * dim],
            );
            if state.cut_dim[i] >= 0 {
                node.cut_dim = u32::try_from(state.cut_dim[i])
                    .ok()
                    .filter(|&cut_dim| (cut_dim as usize) < dim)
                    .ok_or(invalid("cut dimension out of range"))?;
                if low.iter().zip(high).any(|(a, b)| a > b) {
                    return Err(invalid("branch box lower corner exceeds upper corner"));
                }
                node.cut = state.cut[i];
                open.push(index);
            } else if state.cut_dim[i] == -1 {
                if low
                    .iter()
                    .zip(high)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(invalid("leaf box is not a point"));
                }
            } else {
                return Err(invalid("leaf cut_dim must be -1"));
            }
            tree.nodes.push(node);
            tree.boxes.extend_from_slice(low);
            tree.boxes.extend_from_slice(high);
        }
        if !open.is_empty() {
            return Err(invalid("tree ends before its branches"));
        }
        tree.check_sizes(&state.leaves)?;
        tree.leaves = state
            .leaves
            .iter()
            .map(|&leaf| u32::try_from(leaf).expect("checked by check_sizes"))
            .collect();
        tree.root = if count == 0 { NONE } else { 0 };
        Ok(tree)
    }

    /// Check that each branch holds the sum of its children's entries and
    /// that each leaf holds as many window entries as `leaves` names it.
    ///
    /// Nodes must be in preorder.
    fn check_sizes(&self, leaves: &[u64]) -> Result<(), ForestError> {
        let invalid = ForestError::InvalidState;
        let count = self.nodes.len();
        // Children follow their parents in preorder, so a reverse pass sees
        // every child before its parent.
        let mut below = vec![0u64; count];
        for i in (0..count).rev() {
            let node = self.nodes[i];
            if node.is_leaf() {
                below[i] = u64::from(node.size);
            } else {
                below[i] = below[node.left as usize]
                    .checked_add(below[node.right as usize])
                    .ok_or(invalid("branch size sum overflows"))?;
                if below[i] != u64::from(node.size) {
                    return Err(invalid("branch size is not the sum of its children"));
                }
            }
        }
        let mut entries = vec![0u64; count];
        for &leaf in leaves {
            let leaf = usize::try_from(leaf)
                .ok()
                .filter(|&leaf| leaf < count && self.nodes[leaf].is_leaf())
                .ok_or(invalid("window entry is not a leaf"))?;
            entries[leaf] += 1;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.is_leaf() && entries[i] != u64::from(node.size) {
                return Err(invalid("leaf size does not match the window"));
            }
        }
        Ok(())
    }
}

/// One tree in a portable layout that the Python model reads and writes too.
///
/// Nodes are listed in preorder: each branch is followed by its left subtree
/// and then its right subtree. The Python model keeps the integer arrays as
/// `NumPy` `int64`, which holds every value here.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TreeState {
    /// The generator state and increment.
    pub rng: (u128, u128),
    /// The cut dimension of each node, or `-1` for a leaf.
    pub cut_dim: Vec<i64>,
    /// The cut value of each node, `0.0` for a leaf.
    pub cut: Vec<f64>,
    /// The number of window entries below each node.
    pub size: Vec<u64>,
    /// The lower corner of each node's box, one point after another.
    pub low: Vec<f64>,
    /// The upper corner of each node's box, one point after another.
    pub high: Vec<f64>,
    /// The leaf of each window entry, oldest first.
    pub leaves: Vec<u64>,
}

/// The learned state of a [`RandomCutForest`], without its parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ForestState {
    /// The number of values per point, once a point was learned.
    pub dim: Option<usize>,
    /// The last points learned, at most `shingle_size`, oldest first and
    /// laid end to end.
    pub history: Vec<f64>,
    /// The number of shingles inserted so far.
    pub inserted: u64,
    /// The number of shingles the trees hold.
    pub window: u64,
    /// One state per tree.
    pub trees: Vec<TreeState>,
}

/// Random Cut Forest for streaming anomaly detection.
///
/// Keeps `n_trees` random cut trees over the last `sample_size` shingles,
/// each the concatenation of `shingle_size` consecutive points. A score is
/// the mean, over trees, of the collusive displacement (`CoDisp`) the query
/// would have if it were inserted; scoring changes no state.
#[derive(Debug, Clone)]
pub struct RandomCutForest {
    sample_size: usize,
    shingle_size: usize,
    warm_up: usize,
    /// The number of values per point, set by the first learned point.
    dim: Option<usize>,
    history: VecDeque<Vec<f64>>,
    /// The number of shingles the trees hold.
    window: usize,
    inserted: usize,
    trees: Vec<Tree>,
    walk: Walk,
    shingle: Vec<f64>,
}

impl RandomCutForest {
    /// A forest with the Python model's parameters; `warm_up` defaults to
    /// `sample_size`.
    ///
    /// Tree `i` draws from `Rng::new(seed).child(&[i])`.
    ///
    /// # Errors
    ///
    /// [`ForestError::InvalidParameter`] unless `n_trees >= 1`,
    /// `2 <= sample_size <= 2**30`, `shingle_size >= 1` and `warm_up` is
    /// positive.
    pub fn new(
        n_trees: usize,
        sample_size: usize,
        shingle_size: usize,
        warm_up: Option<usize>,
        seed: u64,
    ) -> Result<Self, ForestError> {
        if n_trees < 1 {
            return Err(ForestError::InvalidParameter(
                "n_trees must be a positive integer",
            ));
        }
        if sample_size < 2 {
            return Err(ForestError::InvalidParameter(
                "sample_size must be an integer greater than 1",
            ));
        }
        if sample_size > MAX_SAMPLE_SIZE {
            return Err(ForestError::InvalidParameter(
                "sample_size must be <= 2**30",
            ));
        }
        if shingle_size < 1 {
            return Err(ForestError::InvalidParameter(
                "shingle_size must be a positive integer",
            ));
        }
        if warm_up == Some(0) {
            return Err(ForestError::InvalidParameter(
                "warm_up must be positive or None",
            ));
        }
        let root = Rng::new(seed);
        Ok(Self {
            sample_size,
            shingle_size,
            warm_up: warm_up.unwrap_or(sample_size),
            dim: None,
            history: VecDeque::with_capacity(shingle_size),
            window: 0,
            inserted: 0,
            trees: (0..n_trees as u64)
                .map(|i| Tree::new(root.child(&[i])))
                .collect(),
            walk: Walk::default(),
            shingle: Vec::new(),
        })
    }

    /// The number of trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// The largest number of shingles the trees hold.
    #[must_use]
    pub fn sample_size(&self) -> usize {
        self.sample_size
    }

    /// The number of consecutive points per shingle.
    #[must_use]
    pub fn shingle_size(&self) -> usize {
        self.shingle_size
    }

    /// The number of inserted shingles before scores are not zero.
    #[must_use]
    pub fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// The number of values per point, once a point was learned.
    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.dim
    }

    /// Whether `warm_up` shingles have been inserted.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.inserted >= self.warm_up
    }

    /// `(ready, observed, required)` as the Python model's `readiness`
    /// counts them, in points.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let lag = self.shingle_size - 1;
        let observed = if self.inserted > 0 {
            self.inserted + lag
        } else {
            self.history.len()
        };
        (self.ready(), observed, self.warm_up + lag)
    }

    fn check(&self, point: &[f64]) -> Result<(), ForestError> {
        if point.is_empty() {
            return Err(ForestError::Empty);
        }
        match self.dim {
            Some(expected) if point.len() != expected => {
                return Err(ForestError::Dimension {
                    expected,
                    got: point.len(),
                });
            }
            _ => {}
        }
        if !point.iter().all(|value| value.is_finite()) {
            return Err(ForestError::NotFinite);
        }
        Ok(())
    }

    fn prepare_shingle(&mut self, point: &[f64]) {
        let lag = self.shingle_size - 1;
        self.shingle.clear();
        for values in self.history.iter().skip(self.history.len() - lag) {
            self.shingle.extend_from_slice(values);
        }
        self.shingle.extend_from_slice(point);
    }

    // The total span of the root bounds every split in every tree. Check
    // it before mutating history, evicting leaves or drawing any cuts.
    fn check_span(&self) -> Result<(), ForestError> {
        let tree = &self.trees[0];
        let start = tree.start(tree.root);
        let mut total = 0.0;
        for (j, &value) in self.shingle.iter().enumerate() {
            let lo = tree.boxes[start + j].min(value);
            let hi = tree.boxes[start + tree.dim + j].max(value);
            total += hi - lo;
        }
        if !total.is_finite() && self.window == self.sample_size {
            // Eviction can make an otherwise overflowing window fit.
            total = 0.0;
            for (j, &value) in self.shingle.iter().enumerate() {
                let (mut lo, mut hi) = (value, value);
                for &leaf in tree.leaves.iter().skip(1) {
                    let v = tree.low(leaf)[j];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                total += hi - lo;
            }
        }
        if total.is_finite() {
            Ok(())
        } else {
            Err(ForestError::Overflow)
        }
    }

    /// Update the forest with one point.
    ///
    /// Once `shingle_size` points have arrived, every point completes a
    /// shingle, which replaces the oldest one when the trees are full.
    ///
    /// # Errors
    ///
    /// When `point` is empty, holds a value that is not finite or has a
    /// different length than the first learned point, or when the sum of
    /// window spans overflows. These errors leave the forest unchanged.
    pub fn learn(&mut self, point: &[f64]) -> Result<(), ForestError> {
        self.check(point)?;
        if self.history.len() >= self.shingle_size - 1 {
            self.prepare_shingle(point);
            if self.window > 0 {
                self.check_span()?;
            }
        }
        self.dim = Some(point.len());
        if self.history.len() == self.shingle_size {
            self.history.pop_front();
        }
        self.history.push_back(point.to_vec());
        if self.history.len() < self.shingle_size {
            return Ok(());
        }
        if self.window >= self.sample_size {
            for tree in &mut self.trees {
                tree.remove_oldest();
            }
            self.window -= 1;
        }
        self.window += 1;
        for tree in &mut self.trees {
            tree.insert(&self.shingle, &mut self.walk)?;
        }
        self.inserted += 1;
        Ok(())
    }

    /// The anomaly score of one point, without changing the forest.
    ///
    /// The query is the point after the last `shingle_size - 1` learned
    /// points. Scores are zero until the forest is ready.
    ///
    /// # Errors
    ///
    /// When `point` is empty, holds a value that is not finite or has a
    /// different length than the first learned point.
    pub fn score(&mut self, point: &[f64]) -> Result<f64, ForestError> {
        self.check(point)?;
        if !self.ready() || self.window == 0 {
            return Ok(0.0);
        }
        self.prepare_shingle(point);
        // A plain left-to-right sum, as in Python.
        let mut total = 0.0;
        for tree in &mut self.trees {
            total += tree.score(&self.shingle, &mut self.walk);
        }
        Ok(total / self.trees.len() as f64)
    }

    /// The learned state, in the layout the Python model reads and writes.
    #[must_use]
    pub fn export(&self) -> ForestState {
        ForestState {
            dim: self.dim,
            history: self.history.iter().flatten().copied().collect(),
            inserted: self.inserted as u64,
            window: self.window as u64,
            trees: self.trees.iter().map(Tree::export).collect(),
        }
    }

    /// Replace the learned state with `state`, as [`RandomCutForest::export`]
    /// or the Python model returns it, so that the forest continues exactly
    /// where that one stopped.
    ///
    /// # Errors
    ///
    /// [`ForestError::InvalidState`] when `state` does not fit the
    /// parameters or is inconsistent; the forest is then unchanged.
    pub fn import(&mut self, state: &ForestState) -> Result<(), ForestError> {
        let invalid = ForestError::InvalidState;
        if state.trees.len() != self.trees.len() {
            return Err(invalid("the number of trees differs from n_trees"));
        }
        let inserted = usize::try_from(state.inserted)
            .ok()
            .ok_or(invalid("the inserted shingle count is too large"))?;
        let window = usize::try_from(state.window)
            .ok()
            .filter(|&window| window == inserted.min(self.sample_size))
            .ok_or(invalid(
                "the window does not match inserted shingles and sample_size",
            ))?;
        let history: VecDeque<Vec<f64>> = match state.dim {
            None if state.history.is_empty() && inserted == 0 => VecDeque::new(),
            None => return Err(invalid("history without a dimension")),
            Some(0) => return Err(invalid("points without values")),
            Some(dim) => {
                if state.history.len() % dim != 0 {
                    return Err(invalid("history is not whole points"));
                }
                if !state.history.iter().all(|value| value.is_finite()) {
                    return Err(invalid("history holds values that are not finite"));
                }
                state.history.chunks(dim).map(<[f64]>::to_vec).collect()
            }
        };
        let complete = history.len() == self.shingle_size;
        if history.len() > self.shingle_size || complete != (inserted > 0) {
            return Err(invalid("history does not match the inserted shingles"));
        }
        let point_dim = state
            .dim
            .unwrap_or(0)
            .checked_mul(self.shingle_size)
            .ok_or(invalid("shingled dimension overflows"))?;
        let trees = self
            .trees
            .iter()
            .zip(&state.trees)
            .map(|(tree, tree_state)| Tree::import(tree.rng.clone(), point_dim, tree_state, window))
            .collect::<Result<Vec<_>, _>>()?;
        self.dim = state.dim;
        self.history = history;
        self.window = window;
        self.inserted = inserted;
        self.trees = trees;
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
            .map(|_| (0..dim).map(|_| rng.normal(0.0, 1.0)).collect())
            .collect()
    }

    /// Check sizes, parents, boxes and cuts of every node below `node`, and
    /// return the number of points there.
    fn check_subtree(tree: &Tree, node: u32, parent: u32) -> u32 {
        let current = tree.node(node);
        assert_eq!(current.parent, parent);
        let start = tree.start(node);
        let (low, high) = (
            &tree.boxes[start..start + tree.dim],
            &tree.boxes[start + tree.dim..start + 2 * tree.dim],
        );
        if current.is_leaf() {
            assert_eq!(low, high);
            assert!(current.size >= 1);
            return current.size;
        }
        let size =
            check_subtree(tree, current.left, node) + check_subtree(tree, current.right, node);
        assert_eq!(current.size, size);
        let (a, b) = (tree.start(current.left), tree.start(current.right));
        let dim = tree.dim;
        for j in 0..dim {
            assert_eq!(low[j], tree.boxes[a + j].min(tree.boxes[b + j]));
            assert_eq!(
                high[j],
                tree.boxes[a + dim + j].max(tree.boxes[b + dim + j])
            );
        }
        let cut_dim = current.cut_dim as usize;
        assert!(tree.boxes[a + dim + cut_dim] <= current.cut);
        // A cut can land exactly on the lower corner of the subtree it
        // separates, which then lies right of it.
        assert!(tree.boxes[b + cut_dim] >= current.cut);
        size
    }

    fn check_forest(forest: &RandomCutForest) {
        for tree in &forest.trees {
            assert_eq!(tree.leaves.len(), forest.window);
            let size = check_subtree(tree, tree.root, NONE);
            assert_eq!(size as usize, forest.window);
            let reachable = tree.nodes.len() - tree.free.len();
            assert_eq!(reachable, 2 * count_leaves(tree, tree.root) - 1);
        }
    }

    fn count_leaves(tree: &Tree, node: u32) -> usize {
        let current = tree.node(node);
        if current.is_leaf() {
            1
        } else {
            count_leaves(tree, current.left) + count_leaves(tree, current.right)
        }
    }

    #[test]
    fn trees_stay_consistent() {
        let mut forest = RandomCutForest::new(5, 16, 2, None, 7).unwrap();
        for (i, point) in stream(1, 200, 3).iter().enumerate() {
            forest.score(point).unwrap();
            forest.learn(point).unwrap();
            if i >= 1 {
                check_forest(&forest);
            }
        }
        assert_eq!(forest.window, 16);
    }

    #[test]
    fn duplicates_share_leaves() {
        let mut forest = RandomCutForest::new(3, 4, 1, Some(1), 0).unwrap();
        for _ in 0..10 {
            forest.learn(&[1.0, 2.0]).unwrap();
            check_forest(&forest);
        }
        for tree in &forest.trees {
            assert!(tree.node(tree.root).is_leaf());
            assert_eq!(tree.node(tree.root).size, 4);
        }
        assert_eq!(forest.score(&[1.0, 2.0]).unwrap(), 0.0);
        assert_eq!(forest.score(&[1.0, 3.0]).unwrap(), 4.0);
    }

    #[test]
    fn scores_are_zero_until_ready() {
        let mut forest = RandomCutForest::new(4, 8, 1, Some(5), 3).unwrap();
        let points = stream(2, 6, 2);
        for point in &points[..5] {
            assert_eq!(forest.score(point).unwrap(), 0.0);
            assert!(!forest.ready());
            forest.learn(point).unwrap();
        }
        assert!(forest.ready());
        assert!(forest.score(&points[5]).unwrap() > 0.0);
    }

    #[test]
    fn scoring_changes_nothing() {
        let mut forest = RandomCutForest::new(6, 32, 1, None, 11).unwrap();
        let points = stream(4, 100, 4);
        for point in &points[..60] {
            forest.learn(point).unwrap();
        }
        let states: Vec<_> = forest.trees.iter().map(|tree| tree.rng.state()).collect();
        let first = forest.score(&points[60]).unwrap();
        assert_eq!(forest.score(&points[60]).unwrap(), first);
        let after: Vec<_> = forest.trees.iter().map(|tree| tree.rng.state()).collect();
        assert_eq!(states, after);
    }

    #[test]
    fn same_seed_same_scores() {
        let points = stream(5, 120, 3);
        let run = |seed| {
            let mut forest = RandomCutForest::new(4, 16, 1, None, seed).unwrap();
            points
                .iter()
                .map(|point| {
                    let score = forest.score(point).unwrap();
                    forest.learn(point).unwrap();
                    score
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(9), run(9));
        assert_ne!(run(9), run(10));
    }

    #[test]
    fn rejects_bad_input() {
        assert!(RandomCutForest::new(0, 4, 1, None, 0).is_err());
        assert!(RandomCutForest::new(1, 1, 1, None, 0).is_err());
        assert!(RandomCutForest::new(1, 4, 0, None, 0).is_err());
        assert!(RandomCutForest::new(1, 4, 1, Some(0), 0).is_err());
        let mut forest = RandomCutForest::new(2, 4, 1, None, 0).unwrap();
        assert_eq!(forest.learn(&[]), Err(ForestError::Empty));
        assert_eq!(forest.learn(&[f64::NAN]), Err(ForestError::NotFinite));
        forest.learn(&[1.0, 2.0]).unwrap();
        assert_eq!(
            forest.score(&[1.0]),
            Err(ForestError::Dimension {
                expected: 2,
                got: 1
            })
        );
    }

    #[test]
    fn overflowing_distance_is_an_error() {
        let mut forest = RandomCutForest::new(1, 4, 1, None, 0).unwrap();
        forest.learn(&[f64::MAX, 0.0]).unwrap();
        assert_eq!(forest.learn(&[-f64::MAX, 0.0]), Err(ForestError::Overflow));
    }

    fn scores(forest: &mut RandomCutForest, points: &[Vec<f64>]) -> Vec<f64> {
        points
            .iter()
            .map(|point| {
                let score = forest.score(point).unwrap();
                forest.learn(point).unwrap();
                score
            })
            .collect()
    }

    #[test]
    fn imported_state_continues_exactly() {
        let points = stream(6, 300, 3);
        for stop in [0, 1, 2, 10, 40, 150] {
            let mut original = RandomCutForest::new(5, 24, 2, Some(6), 13).unwrap();
            scores(&mut original, &points[..stop]);
            let state = original.export();
            let mut copy = RandomCutForest::new(5, 24, 2, Some(6), 99).unwrap();
            copy.import(&state).unwrap();
            assert_eq!(copy.export(), state);
            if stop > 2 {
                check_forest(&copy);
            }
            assert_eq!(
                scores(&mut copy, &points[stop..]),
                scores(&mut original, &points[stop..])
            );
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut forest = RandomCutForest::new(3, 8, 1, None, 0).unwrap();
        scores(&mut forest, &stream(7, 30, 2));
        let good = forest.export();
        let corruptions: Vec<fn(&mut ForestState)> = vec![
            |s| {
                s.trees.pop();
            },
            |s| s.window = 9,
            |s| s.inserted = 3,
            |s| s.dim = None,
            |s| s.dim = Some(3),
            |s| s.history.push(1.0),
            |s| s.history[0] = f64::NAN,
            |s| s.trees[0].size[0] += 1,
            |s| s.trees[0].cut_dim[0] = 2,
            |s| s.trees[0].cut_dim.push(-1),
            |s| s.trees[1].leaves[0] = 0,
            |s| {
                s.trees[1].leaves.pop();
            },
            |s| {
                let last = s.trees[2].low.len() - 1;
                s.trees[2].low[last] += 1.0;
            },
        ];
        for corrupt in corruptions {
            let mut state = good.clone();
            corrupt(&mut state);
            let before = forest.export();
            assert!(matches!(
                forest.import(&state),
                Err(ForestError::InvalidState(_))
            ));
            assert_eq!(forest.export(), before);
        }
        forest.import(&good).unwrap();
    }

    #[test]
    fn hardened_import_rejects_corrupted_state() {
        let mut forest = RandomCutForest::new(3, 8, 1, None, 0).unwrap();
        scores(&mut forest, &stream(7, 30, 2));
        let good = forest.export();
        let corruptions: Vec<fn(&mut ForestState)> = vec![
            |s| s.trees[0].cut[0] = f64::NAN,
            |s| s.trees[0].cut[0] = f64::INFINITY,
            |s| s.trees[0].low[0] = f64::NEG_INFINITY,
            |s| s.trees[0].high[0] = f64::INFINITY,
            |s| {
                let leaf = s.trees[0].cut_dim.iter().position(|&d| d == -1).unwrap();
                s.trees[0].cut_dim[leaf] = -2;
            },
            |s| s.trees[0].low[0] = s.trees[0].high[0] + 1.0,
            |s| s.inserted = 4, // window is 8, min(4, 8) = 4
            |s| s.inserted = 3, // window != min(inserted, sample_size)
        ];
        for corrupt in corruptions {
            let mut state = good.clone();
            corrupt(&mut state);
            let before = forest.export();
            assert!(matches!(
                forest.import(&state),
                Err(ForestError::InvalidState(_))
            ));
            assert_eq!(forest.export(), before);
        }

        // window < min(inserted, sample_size).
        let mut small = RandomCutForest::new(1, 4, 1, None, 0).unwrap();
        small.learn(&[1.0]).unwrap();
        let mut bad_window = small.export();
        bad_window.inserted = 2; // window == 1 != min(2, 4) == 2
        assert!(matches!(
            small.import(&bad_window),
            Err(ForestError::InvalidState(_))
        ));

        // dim * shingle_size overflow.
        let mut shingled = RandomCutForest::new(1, 2, 2, None, 0).unwrap();
        let overflow = ForestState {
            dim: Some(usize::MAX / 2 + 1),
            history: vec![],
            inserted: 0,
            window: 0,
            trees: vec![TreeState::default()],
        };
        assert!(matches!(
            shingled.import(&overflow),
            Err(ForestError::InvalidState(_))
        ));
    }
}
