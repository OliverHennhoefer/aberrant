//! Incremental Online Isolation Forest with sliding-window unlearning, ported
//! from `aberrant/model/forest/online.py` and `_online_tree.py`.

use std::collections::VecDeque;
use std::fmt;

use crate::rng::Rng;

/// Split-threshold growth mode for [`OnlineIsolationForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeType {
    /// Constant split threshold `max_leaf_samples` at every depth.
    Fixed,
    /// Depth-scaled split threshold `max_leaf_samples << depth`.
    Adaptive,
}

/// Errors returned by [`OnlineIsolationForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnlineError {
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
    /// A point held a non-finite value (including float32 overflow).
    NotFinite,
    /// Imported state did not fit the forest parameters or was inconsistent.
    InvalidState(&'static str),
}

impl fmt::Display for OnlineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, received {got}")
            }
            Self::NotFinite => f.write_str("data must contain only finite values"),
            Self::InvalidState(message) => write!(f, "Invalid forest state: {message}"),
        }
    }
}

impl std::error::Error for OnlineError {}

fn events_to_normalize(max_leaf_samples: usize, subsample: f64) -> Option<usize> {
    let limit = max_leaf_samples as f64;
    let ratio = (limit / subsample).floor();
    if !ratio.is_finite() || ratio >= usize::MAX as f64 {
        return None;
    }
    let mut count = (ratio as usize).checked_add(1)?;
    while (count as f64) * subsample <= limit {
        count = count.checked_add(1)?;
    }
    while count > 1 && ((count - 1) as f64) * subsample > limit {
        count -= 1;
    }
    Some(count)
}

fn random_path_length(branching_factor: usize, max_leaf_samples: usize, num_samples: f64) -> f64 {
    if num_samples < (max_leaf_samples as f64) {
        return 0.0;
    }
    (num_samples / (max_leaf_samples as f64)).ln() / ((2 * branching_factor) as f64).ln()
}

fn split_threshold(tree_type: TreeType, max_leaf_samples: usize, depth: usize) -> usize {
    match tree_type {
        TreeType::Fixed => max_leaf_samples,
        TreeType::Adaptive => 1usize
            .checked_shl(u32::try_from(depth).unwrap_or(u32::MAX))
            .map_or(usize::MAX, |mult| max_leaf_samples.saturating_mul(mult)),
    }
}

#[derive(Debug, Clone)]
enum Node {
    EmptyLeaf {
        depth: usize,
        node_index: usize,
    },
    Leaf {
        data_size: usize,
        depth: usize,
        node_index: usize,
        min: Vec<f64>,
        max: Vec<f64>,
    },
    Branch {
        data_size: usize,
        depth: usize,
        node_index: usize,
        feature: usize,
        split_values: Vec<f64>,
        split_bounds: Option<(Vec<f64>, Vec<f64>)>,
        children: Vec<u32>,
    },
    Free,
}

impl Node {
    fn data_size(&self) -> usize {
        match self {
            Self::EmptyLeaf { .. } | Self::Free => 0,
            Self::Leaf { data_size, .. } | Self::Branch { data_size, .. } => *data_size,
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::EmptyLeaf { depth, .. }
            | Self::Leaf { depth, .. }
            | Self::Branch { depth, .. } => *depth,
            Self::Free => 0,
        }
    }
}

fn union_into(target_min: &mut [f64], target_max: &mut [f64], min: &[f64], max: &[f64]) {
    // NumPy keeps the incoming bound on ties, including signed zeros.
    for d in 0..target_min.len() {
        if min[d] <= target_min[d] {
            target_min[d] = min[d];
        }
        if max[d] >= target_max[d] {
            target_max[d] = max[d];
        }
    }
}

/// Serializable state of one [`OnlineIsolationForest`] tree, in preorder.
#[derive(Debug, Clone)]
pub struct TreeState {
    /// Generator `(state, increment)`.
    pub rng: (u128, u128),
    /// Number of observations currently in this tree.
    pub data_size: usize,
    /// Population tracked for `depth_limit`.
    pub depth_limit_population: f64,
    /// Next node index assigned by `recursive_build`.
    pub next_node_index: usize,
    /// Per-window-event membership flags (`0` or `1`).
    pub sample_membership: Vec<u8>,
    /// Preorder node kinds (`0` = empty leaf, `1` = leaf, `2` = branch).
    pub kind: Vec<u8>,
    /// Preorder node sample counts.
    pub node_size: Vec<usize>,
    /// Preorder node depths.
    pub depth: Vec<usize>,
    /// Preorder node indices.
    pub node_index: Vec<usize>,
    /// Preorder split feature (`-1` for non-branches).
    pub feature: Vec<i64>,
    /// Flattened split values for all branches (`n_branches * (branching_factor - 1)`).
    pub split_values: Vec<f64>,
    /// Per-node flag (`0` or `1`) indicating presence of bounds (`bounds_min`/`bounds_max`).
    pub has_bounds: Vec<u8>,
    /// Flattened lower bounds for nodes with `has_bounds == 1`.
    pub bounds_min: Vec<f64>,
    /// Flattened upper bounds for nodes with `has_bounds == 1`.
    pub bounds_max: Vec<f64>,
}

/// Serializable state of an [`OnlineIsolationForest`].
#[derive(Debug, Clone)]
pub struct ForestState {
    /// Established feature width, or `None` before learning.
    pub dim: Option<usize>,
    /// Retained window size.
    pub data_size: usize,
    /// Current path-length normalization factor.
    pub normalization_factor: f64,
    /// Flattened retained window rows (`data_size * dim`).
    pub window: Vec<f64>,
    /// Per-tree state (`n_trees` entries).
    pub trees: Vec<TreeState>,
}

#[derive(Debug, Clone)]
struct Tree {
    max_leaf_samples: usize,
    kind: TreeType,
    subsample: f64,
    branching_factor: usize,
    data_size: usize,
    rng: Rng,
    depth_limit_population: f64,
    depth_limit_memo: Option<(f64, f64)>,
    nodes: Vec<Node>,
    free: Vec<u32>,
    root: Option<u32>,
    next_node_index: usize,
    sample_membership: VecDeque<bool>,
}

impl Tree {
    fn new(
        max_leaf_samples: usize,
        kind: TreeType,
        subsample: f64,
        branching_factor: usize,
        rng: Rng,
    ) -> Self {
        Self {
            max_leaf_samples,
            kind,
            subsample,
            branching_factor,
            data_size: 0,
            rng,
            depth_limit_population: 0.0,
            depth_limit_memo: None,
            nodes: Vec::new(),
            free: Vec::new(),
            root: None,
            next_node_index: 0,
            sample_membership: VecDeque::new(),
        }
    }

    fn alloc(&mut self, node: Node) -> u32 {
        if let Some(slot) = self.free.pop() {
            self.nodes[slot as usize] = node;
            slot
        } else {
            let slot = u32::try_from(self.nodes.len()).expect("node index fits u32");
            self.nodes.push(node);
            slot
        }
    }

    fn free_subtree(&mut self, root: u32) {
        let mut stack = vec![root];
        while let Some(idx) = stack.pop() {
            let node = std::mem::replace(&mut self.nodes[idx as usize], Node::Free);
            if let Node::Branch { children, .. } = node {
                stack.extend(children);
            }
            self.free.push(idx);
        }
    }

    fn depth_limit(&mut self) -> f64 {
        let population = self.depth_limit_population;
        if let Some((cached_pop, limit)) = self.depth_limit_memo {
            if cached_pop.to_bits() == population.to_bits() {
                return limit;
            }
        }
        let limit = random_path_length(self.branching_factor, self.max_leaf_samples, population);
        self.depth_limit_memo = Some((population, limit));
        limit
    }

    fn is_full(&mut self, data_size: usize, depth: usize) -> bool {
        data_size >= split_threshold(self.kind, self.max_leaf_samples, depth)
            && (depth as f64) < self.depth_limit()
    }

    fn replace_child(&mut self, parent: Option<u32>, child_slot: usize, new_node: u32) {
        if let Some(parent_idx) = parent {
            if let Node::Branch { children, .. } = &mut self.nodes[parent_idx as usize] {
                children[child_slot] = new_node;
            }
        } else {
            self.root = Some(new_node);
        }
    }

    fn learn_point(&mut self, point: &[f64]) {
        let selected = self.rng.random() < self.subsample;
        self.sample_membership.push_back(selected);
        if !selected {
            return;
        }
        self.data_size += 1;
        self.depth_limit_population = self.data_size as f64;
        if self.root.is_none() {
            let dim = point.len();
            let root = self.recursive_build(point, 1, dim, 0);
            self.root = Some(root);
            return;
        }

        let mut node_idx = self.root.expect("root present");
        let mut parent: Option<u32> = None;
        let mut child_slot = 0usize;
        while let Node::Branch {
            data_size,
            feature,
            split_values,
            children,
            ..
        } = &mut self.nodes[node_idx as usize]
        {
            *data_size += 1;
            let value = point[*feature];
            let slot = split_values.partition_point(|&s| s <= value);
            let next = children[slot];
            parent = Some(node_idx);
            child_slot = slot;
            node_idx = next;
        }

        match &mut self.nodes[node_idx as usize] {
            Node::EmptyLeaf { depth, node_index } => {
                let depth = *depth;
                let n_idx = *node_index;
                self.nodes[node_idx as usize] = Node::Leaf {
                    data_size: 1,
                    depth,
                    node_index: n_idx,
                    min: point.to_vec(),
                    max: point.to_vec(),
                };
            }
            Node::Leaf {
                data_size,
                min,
                max,
                ..
            } => {
                *data_size += 1;
                union_into(min, max, point, point);
            }
            Node::Branch { .. } | Node::Free => unreachable!(),
        }

        let (leaf_size, leaf_depth) = {
            let n = &self.nodes[node_idx as usize];
            (n.data_size(), n.depth())
        };
        if self.is_full(leaf_size, leaf_depth) {
            let replacement = self.split_leaf(node_idx, parent);
            self.replace_child(parent, child_slot, replacement);
            self.nodes[node_idx as usize] = Node::Free;
            self.free.push(node_idx);
        }
    }

    fn split_leaf(&mut self, leaf_idx: u32, parent: Option<u32>) -> u32 {
        let (data_size, depth, min, max) = match &self.nodes[leaf_idx as usize] {
            Node::Leaf {
                data_size,
                depth,
                min,
                max,
                ..
            } => (*data_size, *depth, min.clone(), max.clone()),
            _ => unreachable!("split_leaf requires a Leaf"),
        };
        let dim = min.len();
        let mut sampled = Vec::with_capacity(data_size * dim);
        for _ in 0..data_size {
            for d in 0..dim {
                sampled.push(min[d] + (max[d] - min[d]) * self.rng.random());
            }
        }
        if let Some(parent_idx) = parent {
            if let Node::Branch { split_bounds, .. } = &mut self.nodes[parent_idx as usize] {
                if let Some((b_min, b_max)) = split_bounds.as_mut() {
                    union_into(b_min, b_max, &min, &max);
                } else {
                    *split_bounds = Some((min, max));
                }
            }
        }
        self.recursive_build(&sampled, data_size, dim, depth)
    }

    fn recursive_build(&mut self, data: &[f64], n_rows: usize, dim: usize, depth: usize) -> u32 {
        if n_rows == 0 {
            let idx = self.next_node_index;
            self.next_node_index += 1;
            return self.alloc(Node::EmptyLeaf {
                depth,
                node_index: idx,
            });
        }
        if n_rows < split_threshold(self.kind, self.max_leaf_samples, depth)
            || (depth as f64) >= self.depth_limit()
        {
            let mut min = data[..dim].to_vec();
            let mut max = data[..dim].to_vec();
            for row in data.chunks_exact(dim).skip(1) {
                union_into(&mut min, &mut max, row, row);
            }
            let idx = self.next_node_index;
            self.next_node_index += 1;
            return self.alloc(Node::Leaf {
                data_size: n_rows,
                depth,
                node_index: idx,
                min,
                max,
            });
        }

        let feature = self.rng.below(dim as u64) as usize;
        let mut col_min = data[feature];
        let mut col_max = data[feature];
        for row in data.chunks_exact(dim).skip(1) {
            let v = row[feature];
            if v < col_min {
                col_min = v;
            }
            if v > col_max {
                col_max = v;
            }
        }
        let n_splits = self.branching_factor - 1;
        let mut split_values = Vec::with_capacity(n_splits);
        for _ in 0..n_splits {
            split_values.push(col_min + (col_max - col_min) * self.rng.random());
        }
        split_values.sort_by(f64::total_cmp);

        let mut buckets: Vec<Vec<f64>> = (0..self.branching_factor).map(|_| Vec::new()).collect();
        for row in data.chunks_exact(dim) {
            let slot = split_values.partition_point(|&s| s <= row[feature]);
            buckets[slot].extend_from_slice(row);
        }

        let mut children = Vec::with_capacity(self.branching_factor);
        for bucket in buckets {
            let count = bucket.len() / dim;
            if count > 0 {
                let child = self.recursive_build(&bucket, count, dim, depth + 1);
                children.push(child);
            } else {
                let idx = self.next_node_index;
                self.next_node_index += 1;
                children.push(self.alloc(Node::EmptyLeaf {
                    depth: depth + 1,
                    node_index: idx,
                }));
            }
        }

        let idx = self.next_node_index;
        self.next_node_index += 1;
        self.alloc(Node::Branch {
            data_size: n_rows,
            depth,
            node_index: idx,
            feature,
            split_values,
            split_bounds: None,
            children,
        })
    }

    fn node_bounds(&self, root: u32) -> (Vec<f64>, Vec<f64>) {
        let mut stack = vec![root];
        let mut bounds: Option<(Vec<f64>, Vec<f64>)> = None;
        while let Some(idx) = stack.pop() {
            match &self.nodes[idx as usize] {
                Node::EmptyLeaf { .. } | Node::Free => {}
                Node::Leaf { min, max, .. } => {
                    if let Some((b_min, b_max)) = bounds.as_mut() {
                        union_into(b_min, b_max, min, max);
                    } else {
                        bounds = Some((min.clone(), max.clone()));
                    }
                }
                Node::Branch {
                    children,
                    split_bounds,
                    ..
                } => {
                    if let Some((s_min, s_max)) = split_bounds {
                        if let Some((b_min, b_max)) = bounds.as_mut() {
                            union_into(b_min, b_max, s_min, s_max);
                        } else {
                            bounds = Some((s_min.clone(), s_max.clone()));
                        }
                    }
                    stack.extend(children.iter().copied());
                }
            }
        }
        bounds.expect("non-empty branch has bounds")
    }

    fn unlearn_point(&mut self, point: &[f64]) {
        let selected = self
            .sample_membership
            .pop_front()
            .expect("membership tracks window");
        if !selected {
            return;
        }
        self.data_size -= 1;
        self.depth_limit_population = self.data_size as f64;
        let Some(mut node_idx) = self.root else {
            return;
        };
        let mut parent: Option<u32> = None;
        let mut child_slot = 0usize;
        loop {
            match &mut self.nodes[node_idx as usize] {
                Node::Branch {
                    data_size,
                    depth,
                    node_index,
                    feature,
                    split_values,
                    split_bounds,
                    children,
                } => {
                    *data_size -= 1;
                    let cur_size = *data_size;
                    let cur_depth = *depth;
                    let cur_index = *node_index;
                    if cur_size < split_threshold(self.kind, self.max_leaf_samples, cur_depth) {
                        let collapsed = if cur_size == 0 {
                            Node::EmptyLeaf {
                                depth: cur_depth,
                                node_index: cur_index,
                            }
                        } else {
                            let (min, max) = self.node_bounds(node_idx);
                            Node::Leaf {
                                data_size: cur_size,
                                depth: cur_depth,
                                node_index: cur_index,
                                min,
                                max,
                            }
                        };
                        let old_children = if let Node::Branch { children, .. } =
                            &mut self.nodes[node_idx as usize]
                        {
                            std::mem::take(children)
                        } else {
                            Vec::new()
                        };
                        for child in old_children {
                            self.free_subtree(child);
                        }
                        self.nodes[node_idx as usize] = collapsed;
                        return;
                    }
                    *split_bounds = None;
                    let slot = split_values.partition_point(|&s| s <= point[*feature]);
                    let next = children[slot];
                    parent = Some(node_idx);
                    child_slot = slot;
                    node_idx = next;
                }
                Node::Leaf {
                    data_size,
                    depth,
                    node_index,
                    ..
                } => {
                    *data_size -= 1;
                    if *data_size == 0 {
                        let d = *depth;
                        let n_idx = *node_index;
                        let empty = self.alloc(Node::EmptyLeaf {
                            depth: d,
                            node_index: n_idx,
                        });
                        self.replace_child(parent, child_slot, empty);
                        self.nodes[node_idx as usize] = Node::Free;
                        self.free.push(node_idx);
                    }
                    return;
                }
                Node::EmptyLeaf { .. } | Node::Free => return,
            }
        }
    }

    fn leaf_path(&self, point: &[f64]) -> (usize, usize) {
        let Some(mut node_idx) = self.root else {
            return (0, 0);
        };
        loop {
            match &self.nodes[node_idx as usize] {
                Node::Branch {
                    feature,
                    split_values,
                    children,
                    ..
                } => {
                    let slot = split_values.partition_point(|&s| s <= point[*feature]);
                    node_idx = children[slot];
                }
                Node::Leaf {
                    depth, data_size, ..
                } => return (*depth, *data_size),
                Node::EmptyLeaf { depth, .. } => return (*depth, 0),
                Node::Free => unreachable!(),
            }
        }
    }

    fn export(&self) -> TreeState {
        let mut kind = Vec::new();
        let mut node_size = Vec::new();
        let mut depth = Vec::new();
        let mut node_index = Vec::new();
        let mut feature = Vec::new();
        let mut split_values = Vec::new();
        let mut has_bounds = Vec::new();
        let mut bounds_min = Vec::new();
        let mut bounds_max = Vec::new();

        let mut stack = Vec::new();
        if let Some(root) = self.root {
            stack.push(root);
        }
        while let Some(idx) = stack.pop() {
            match &self.nodes[idx as usize] {
                Node::EmptyLeaf {
                    depth: d,
                    node_index: ni,
                } => {
                    kind.push(0);
                    node_size.push(0);
                    depth.push(*d);
                    node_index.push(*ni);
                    feature.push(-1);
                    has_bounds.push(0);
                }
                Node::Leaf {
                    data_size,
                    depth: d,
                    node_index: ni,
                    min,
                    max,
                } => {
                    kind.push(1);
                    node_size.push(*data_size);
                    depth.push(*d);
                    node_index.push(*ni);
                    feature.push(-1);
                    has_bounds.push(1);
                    bounds_min.extend_from_slice(min);
                    bounds_max.extend_from_slice(max);
                }
                Node::Branch {
                    data_size,
                    depth: d,
                    node_index: ni,
                    feature: f,
                    split_values: sv,
                    split_bounds,
                    children,
                } => {
                    kind.push(2);
                    node_size.push(*data_size);
                    depth.push(*d);
                    node_index.push(*ni);
                    feature.push(i64::try_from(*f).expect("feature fits i64"));
                    split_values.extend_from_slice(sv);
                    if let Some((b_min, b_max)) = split_bounds {
                        has_bounds.push(1);
                        bounds_min.extend_from_slice(b_min);
                        bounds_max.extend_from_slice(b_max);
                    } else {
                        has_bounds.push(0);
                    }
                    for &child in children.iter().rev() {
                        stack.push(child);
                    }
                }
                Node::Free => unreachable!(),
            }
        }

        TreeState {
            rng: self.rng.state(),
            data_size: self.data_size,
            depth_limit_population: self.depth_limit_population,
            next_node_index: self.next_node_index,
            sample_membership: self
                .sample_membership
                .iter()
                .map(|&b| u8::from(b))
                .collect(),
            kind,
            node_size,
            depth,
            node_index,
            feature,
            split_values,
            has_bounds,
            bounds_min,
            bounds_max,
        }
    }

    fn import(
        max_leaf_samples: usize,
        tree_type: TreeType,
        subsample: f64,
        branching_factor: usize,
        dim: Option<usize>,
        window_len: usize,
        state: &TreeState,
    ) -> Result<Self, OnlineError> {
        let invalid = OnlineError::InvalidState;
        if state.sample_membership.len() != window_len {
            return Err(invalid("sample_membership differs from window size"));
        }
        if !state.depth_limit_population.is_finite() || state.depth_limit_population < 0.0 {
            return Err(invalid("depth_limit_population is invalid"));
        }
        let mut rng = Rng::new(0);
        rng.set_state(state.rng.0, state.rng.1);
        let mut tree = Self::new(
            max_leaf_samples,
            tree_type,
            subsample,
            branching_factor,
            rng,
        );
        tree.data_size = state.data_size;
        tree.depth_limit_population = state.depth_limit_population;
        tree.next_node_index = state.next_node_index;
        tree.sample_membership = state
            .sample_membership
            .iter()
            .map(|&b| match b {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(invalid("sample_membership must hold 0 or 1")),
            })
            .collect::<Result<_, _>>()?;
        if tree.sample_membership.iter().filter(|&&m| m).count() != state.data_size {
            return Err(invalid(
                "sample_membership count differs from tree data_size",
            ));
        }

        let n = state.kind.len();
        if state.node_size.len() != n
            || state.depth.len() != n
            || state.node_index.len() != n
            || state.feature.len() != n
            || state.has_bounds.len() != n
        {
            return Err(invalid("tree arrays differ in length"));
        }
        if n == 0 {
            if state.data_size != 0
                || !state.split_values.is_empty()
                || !state.bounds_min.is_empty()
                || !state.bounds_max.is_empty()
            {
                return Err(invalid("empty tree with non-empty data"));
            }
            return Ok(tree);
        }
        let dim = dim.ok_or(invalid("non-empty tree without a feature width"))?;
        if !state.split_values.iter().all(|v| v.is_finite())
            || !state.bounds_min.iter().all(|v| v.is_finite())
            || !state.bounds_max.iter().all(|v| v.is_finite())
        {
            return Err(invalid("tree holds non-finite floats"));
        }

        tree.import_nodes(dim, branching_factor, state)?;
        Ok(tree)
    }

    fn take_bounds(
        state: &TreeState,
        pos: &mut usize,
        dim: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), OnlineError> {
        let invalid = OnlineError::InvalidState;
        let end = pos
            .checked_add(dim)
            .ok_or(invalid("bounds array index overflow"))?;
        if end > state.bounds_min.len() || end > state.bounds_max.len() {
            return Err(invalid("bounds array is too short"));
        }
        let min = state.bounds_min[*pos..end].to_vec();
        let max = state.bounds_max[*pos..end].to_vec();
        if min.iter().zip(&max).any(|(lo, hi)| lo > hi) {
            return Err(invalid("bounds_min exceeds bounds_max"));
        }
        *pos = end;
        Ok((min, max))
    }

    fn check_branch_sizes(&self) -> Result<(), OnlineError> {
        let invalid = OnlineError::InvalidState;
        for node in &self.nodes {
            if let Node::Branch {
                data_size,
                children,
                ..
            } = node
            {
                let mut sum = 0usize;
                for &child in children {
                    sum = sum
                        .checked_add(self.nodes[child as usize].data_size())
                        .ok_or(invalid("branch child size sum overflow"))?;
                }
                // unlearn_point decrements a branch before descending and returns
                // without decrementing when an evicted point routes into an
                // EmptyLeaf created from synthetic samples during split_leaf, so
                // valid branches satisfy sum(children.data_size) >= branch.data_size.
                if sum < *data_size {
                    return Err(invalid("branch data_size exceeds sum of children"));
                }
            }
        }
        Ok(())
    }

    fn take_split_values(
        state: &TreeState,
        pos: &mut usize,
        n_splits: usize,
    ) -> Result<Vec<f64>, OnlineError> {
        let invalid = OnlineError::InvalidState;
        let end = pos
            .checked_add(n_splits)
            .ok_or(invalid("split_values index overflow"))?;
        if end > state.split_values.len() {
            return Err(invalid("split_values array is too short"));
        }
        let sv = state.split_values[*pos..end].to_vec();
        if !sv.is_sorted() {
            return Err(invalid("branch split_values must be sorted"));
        }
        *pos = end;
        Ok(sv)
    }

    fn import_nodes(
        &mut self,
        dim: usize,
        branching_factor: usize,
        state: &TreeState,
    ) -> Result<(), OnlineError> {
        let invalid = OnlineError::InvalidState;
        let n_splits = branching_factor - 1;
        let mut split_pos = 0usize;
        let mut bounds_pos = 0usize;
        let mut open: Vec<(u32, usize)> = Vec::new();
        for i in 0..state.kind.len() {
            if i > 0 && open.is_empty() {
                return Err(invalid("extra nodes after the root finished"));
            }
            let node_idx =
                u32::try_from(self.nodes.len()).map_err(|_| invalid("node index exceeds u32"))?;
            let is_branch = match state.kind[i] {
                0 => {
                    if state.has_bounds[i] != 0 || state.node_size[i] != 0 {
                        return Err(invalid("empty leaf has bounds or non-zero size"));
                    }
                    self.nodes.push(Node::EmptyLeaf {
                        depth: state.depth[i],
                        node_index: state.node_index[i],
                    });
                    false
                }
                1 => {
                    if state.node_size[i] < 1 {
                        return Err(invalid("leaf data_size must be >= 1"));
                    }
                    if state.has_bounds[i] != 1 {
                        return Err(invalid("leaf is missing bounds"));
                    }
                    let (min, max) = Self::take_bounds(state, &mut bounds_pos, dim)?;
                    self.nodes.push(Node::Leaf {
                        data_size: state.node_size[i],
                        depth: state.depth[i],
                        node_index: state.node_index[i],
                        min,
                        max,
                    });
                    false
                }
                2 => {
                    if state.node_size[i] < 1 {
                        return Err(invalid("branch data_size must be >= 1"));
                    }
                    let f = usize::try_from(state.feature[i])
                        .ok()
                        .filter(|&f| f < dim)
                        .ok_or(invalid("branch feature out of range"))?;
                    let sv = Self::take_split_values(state, &mut split_pos, n_splits)?;
                    let split_bounds = match state.has_bounds[i] {
                        0 => None,
                        1 => Some(Self::take_bounds(state, &mut bounds_pos, dim)?),
                        _ => return Err(invalid("has_bounds must be 0 or 1")),
                    };
                    self.nodes.push(Node::Branch {
                        data_size: state.node_size[i],
                        depth: state.depth[i],
                        node_index: state.node_index[i],
                        feature: f,
                        split_values: sv,
                        split_bounds,
                        children: Vec::with_capacity(branching_factor),
                    });
                    true
                }
                _ => return Err(invalid("unknown node kind")),
            };

            if let Some(&mut (parent_idx, ref mut remaining)) = open.last_mut() {
                if let Node::Branch { children, .. } = &mut self.nodes[parent_idx as usize] {
                    children.push(node_idx);
                }
                *remaining -= 1;
                if *remaining == 0 {
                    open.pop();
                }
            } else {
                self.root = Some(node_idx);
            }
            if is_branch {
                open.push((node_idx, branching_factor));
            }
        }
        if !open.is_empty()
            || split_pos != state.split_values.len()
            || bounds_pos != state.bounds_min.len()
            || bounds_pos != state.bounds_max.len()
        {
            return Err(invalid("tree structure or arrays have leftover entries"));
        }
        self.check_branch_sizes()?;
        if self.nodes[self.root.expect("non-empty") as usize].data_size() != state.data_size {
            return Err(invalid("root data_size differs from tree data_size"));
        }
        Ok(())
    }
}

/// Incremental Online Isolation Forest with sliding-window unlearning.
#[derive(Debug, Clone)]
pub struct OnlineIsolationForest {
    n_trees: usize,
    max_leaf_samples: usize,
    tree_type: TreeType,
    subsample: f64,
    window_size: usize,
    branching_factor: usize,
    trees: Vec<Tree>,
    data_window: VecDeque<Vec<f64>>,
    data_size: usize,
    normalization_factor: f64,
    dim: Option<usize>,
}

impl OnlineIsolationForest {
    /// Create a new forest matching Python's `OnlineIsolationForest`.
    ///
    /// # Errors
    ///
    /// Returns [`OnlineError::InvalidParameter`] when a parameter is out of
    /// range.
    pub fn new(
        n_trees: usize,
        max_leaf_samples: usize,
        tree_type: TreeType,
        subsample: f64,
        window_size: usize,
        branching_factor: usize,
        seed: u64,
    ) -> Result<Self, OnlineError> {
        if n_trees < 1 {
            return Err(OnlineError::InvalidParameter("n_trees must be >= 1"));
        }
        if max_leaf_samples < 1 {
            return Err(OnlineError::InvalidParameter(
                "max_leaf_samples must be >= 1",
            ));
        }
        if window_size < 1 {
            return Err(OnlineError::InvalidParameter("window_size must be >= 1"));
        }
        if branching_factor < 2 {
            return Err(OnlineError::InvalidParameter(
                "branching_factor must be >= 2",
            ));
        }
        if !(subsample > 0.0 && subsample <= 1.0) {
            return Err(OnlineError::InvalidParameter(
                "subsample must be in (0.0, 1.0]",
            ));
        }
        if events_to_normalize(max_leaf_samples, subsample)
            .is_none_or(|required| window_size < required)
        {
            return Err(OnlineError::InvalidParameter(
                "window_size is too small for the forest to ever score",
            ));
        }
        let root = Rng::new(seed);
        let trees = (0..n_trees)
            .map(|index| {
                Tree::new(
                    max_leaf_samples,
                    tree_type,
                    subsample,
                    branching_factor,
                    root.child(&[index as u64]),
                )
            })
            .collect();
        Ok(Self {
            n_trees,
            max_leaf_samples,
            tree_type,
            subsample,
            window_size,
            branching_factor,
            trees,
            data_window: VecDeque::with_capacity(window_size),
            data_size: 0,
            normalization_factor: 0.0,
            dim: None,
        })
    }

    /// Number of trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Base leaf split capacity.
    #[must_use]
    pub fn max_leaf_samples(&self) -> usize {
        self.max_leaf_samples
    }

    /// Split-threshold growth mode.
    #[must_use]
    pub fn tree_type(&self) -> TreeType {
        self.tree_type
    }

    /// Per-tree sampling probability.
    #[must_use]
    pub fn subsample(&self) -> f64 {
        self.subsample
    }

    /// Maximum retained window size.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Children per branch.
    #[must_use]
    pub fn branching_factor(&self) -> usize {
        self.branching_factor
    }

    /// Current retained window count.
    #[must_use]
    pub fn data_size(&self) -> usize {
        self.data_size
    }

    /// Current path-length normalization factor.
    #[must_use]
    pub fn normalization_factor(&self) -> f64 {
        self.normalization_factor
    }

    /// Whether the forest is ready to score.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.normalization_factor > 0.0
    }

    /// `(ready, observed, required)` matching Python's `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        (
            self.ready(),
            self.data_size,
            events_to_normalize(self.max_leaf_samples, self.subsample).unwrap_or(usize::MAX),
        )
    }

    fn quantize(&self, point: &[f64]) -> Result<Vec<f64>, OnlineError> {
        if point.is_empty() {
            return Err(OnlineError::Empty);
        }
        if let Some(expected) = self.dim {
            if point.len() != expected {
                return Err(OnlineError::Dimension {
                    expected,
                    got: point.len(),
                });
            }
        }
        let mut out = Vec::with_capacity(point.len());
        for &v in point {
            let q = f64::from(v as f32);
            if !q.is_finite() {
                return Err(OnlineError::NotFinite);
            }
            out.push(q);
        }
        Ok(out)
    }

    /// Learn one point (quantized to float32 like Python).
    ///
    /// # Errors
    ///
    /// Returns [`OnlineError`] when `point` is empty, has the wrong width, or
    /// overflows float32.
    pub fn learn(&mut self, point: &[f64]) -> Result<(), OnlineError> {
        let values = self.quantize(point)?;
        if self.dim.is_none() {
            self.dim = Some(values.len());
        }
        for tree in &mut self.trees {
            tree.learn_point(&values);
        }
        self.data_size += 1;
        self.data_window.push_back(values);
        if self.data_size > self.window_size {
            if let Some(oldest) = self.data_window.pop_front() {
                for tree in &mut self.trees {
                    tree.unlearn_point(&oldest);
                }
                self.data_size -= 1;
            }
        } else {
            self.normalization_factor = random_path_length(
                self.branching_factor,
                self.max_leaf_samples,
                (self.data_size as f64) * self.subsample,
            );
        }
        Ok(())
    }

    /// Score one point without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`OnlineError`] when `point` is empty, has the wrong width, or
    /// overflows float32.
    pub fn score(&self, point: &[f64]) -> Result<f64, OnlineError> {
        let values = self.quantize(point)?;
        if self.normalization_factor <= 0.0 {
            return Ok(0.0);
        }
        let mut total = 0.0;
        for tree in &self.trees {
            let (depth, leaf_size) = tree.leaf_path(&values);
            let adj = random_path_length(
                self.branching_factor,
                self.max_leaf_samples,
                leaf_size as f64,
            );
            total += (depth as f64) + adj;
        }
        let mean_depth = total / (self.trees.len() as f64);
        Ok(super::isolation_score(
            -mean_depth / self.normalization_factor,
        ))
    }

    /// Export learned state in the portable layout shared with Python.
    #[must_use]
    pub fn export(&self) -> ForestState {
        ForestState {
            dim: self.dim,
            data_size: self.data_size,
            normalization_factor: self.normalization_factor,
            window: self.data_window.iter().flatten().copied().collect(),
            trees: self.trees.iter().map(Tree::export).collect(),
        }
    }

    /// Replace learned state with `state` from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`OnlineError::InvalidState`] without modifying the forest if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &ForestState) -> Result<(), OnlineError> {
        let invalid = OnlineError::InvalidState;
        if state.trees.len() != self.n_trees {
            return Err(invalid("the number of trees differs from n_trees"));
        }
        if state.data_size > self.window_size {
            return Err(invalid("data_size exceeds window_size"));
        }
        if !state.normalization_factor.is_finite() || state.normalization_factor < 0.0 {
            return Err(invalid("normalization_factor is invalid"));
        }
        let window: VecDeque<Vec<f64>> = match state.dim {
            None => {
                if state.data_size != 0 || !state.window.is_empty() {
                    return Err(invalid("window data without a feature width"));
                }
                VecDeque::new()
            }
            Some(0) => return Err(invalid("points without features")),
            Some(dim) => {
                let expected_window_len = state
                    .data_size
                    .checked_mul(dim)
                    .ok_or(invalid("window length overflows"))?;
                if state.window.len() != expected_window_len {
                    return Err(invalid("window length differs from data_size * dim"));
                }
                if !state.window.iter().all(|v| v.is_finite()) {
                    return Err(invalid("window holds non-finite values"));
                }
                state.window.chunks(dim).map(<[f64]>::to_vec).collect()
            }
        };
        let trees = state
            .trees
            .iter()
            .map(|t| {
                Tree::import(
                    self.max_leaf_samples,
                    self.tree_type,
                    self.subsample,
                    self.branching_factor,
                    state.dim,
                    state.data_size,
                    t,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.dim = state.dim;
        self.data_size = state.data_size;
        self.normalization_factor = state.normalization_factor;
        self.data_window = window;
        self.trees = trees;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;

    fn stream(seed: u64, n: usize, dim: usize) -> Vec<Vec<f64>> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.standard_normal()).collect())
            .collect()
    }

    #[test]
    fn imported_state_continues_exactly() {
        let points = stream(10, 180, 4);
        for (tree_type, branching_factor, subsample) in
            [(TreeType::Adaptive, 2, 1.0), (TreeType::Fixed, 3, 0.7)]
        {
            for stop in [0, 1, 15, 65] {
                let mut original =
                    OnlineIsolationForest::new(6, 4, tree_type, subsample, 40, branching_factor, 7)
                        .unwrap();
                for p in &points[..stop] {
                    original.learn(p).unwrap();
                }
                let mut restored = OnlineIsolationForest::new(
                    6,
                    4,
                    tree_type,
                    subsample,
                    40,
                    branching_factor,
                    999,
                )
                .unwrap();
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
        let points = stream(11, 50, 3);
        let mut forest =
            OnlineIsolationForest::new(4, 4, TreeType::Adaptive, 1.0, 20, 2, 5).unwrap();
        for p in &points {
            forest.learn(p).unwrap();
        }
        let state = forest.export();
        let edits: Vec<fn(&mut ForestState)> = vec![
            |s| {
                s.trees.pop();
            },
            |s| s.data_size = 21,
            |s| s.window.push(0.0),
            |s| {
                s.trees[0].sample_membership.pop();
            },
            |s| s.trees[0].kind[0] = 9,
        ];
        for edit in edits {
            let mut broken = state.clone();
            edit(&mut broken);
            let mut target =
                OnlineIsolationForest::new(4, 4, TreeType::Adaptive, 1.0, 20, 2, 5).unwrap();
            assert!(matches!(
                target.import(&broken),
                Err(OnlineError::InvalidState(_))
            ));
        }
    }

    #[test]
    fn events_to_normalize_handles_huge_ratios_without_overflow_or_hang() {
        assert_eq!(events_to_normalize(usize::MAX, 1.0), None);
        assert_eq!(events_to_normalize(1, 1e-300), None);
        assert_eq!(events_to_normalize(1, f64::MIN_POSITIVE), None);
        assert!(matches!(
            OnlineIsolationForest::new(1, usize::MAX, TreeType::Fixed, 1.0, 10, 2, 0),
            Err(OnlineError::InvalidParameter(_))
        ));
        assert!(matches!(
            OnlineIsolationForest::new(1, 1, TreeType::Fixed, 1e-300, 10, 2, 0),
            Err(OnlineError::InvalidParameter(_))
        ));
    }

    #[test]
    fn hardened_import_rejects_invalid_tree_invariants() {
        let points = stream(12, 60, 3);
        let mut forest = OnlineIsolationForest::new(2, 3, TreeType::Fixed, 1.0, 30, 3, 9).unwrap();
        for p in &points {
            forest.learn(p).unwrap();
        }
        let state = forest.export();
        let make_target =
            || OnlineIsolationForest::new(2, 3, TreeType::Fixed, 1.0, 30, 3, 9).unwrap();

        // sample_membership ones count differs from tree.data_size.
        let mut bad_member = state.clone();
        bad_member.trees[0].sample_membership[0] = 0;
        assert!(matches!(
            make_target().import(&bad_member),
            Err(OnlineError::InvalidState(_))
        ));

        // Unsorted split_values on a 3-way branch.
        let mut bad_splits = state.clone();
        let sv = &mut bad_splits.trees[0].split_values;
        let pair_start = (0..sv.len() - 1)
            .step_by(2)
            .find(|&i| sv[i] < sv[i + 1])
            .expect("expected distinct split values");
        sv.swap(pair_start, pair_start + 1);
        assert!(matches!(
            make_target().import(&bad_splits),
            Err(OnlineError::InvalidState(_))
        ));

        // Inverted leaf bounds.
        let mut bad_bounds = state.clone();
        bad_bounds.trees[0].bounds_min[0] = bad_bounds.trees[0].bounds_max[0] + 1.0;
        assert!(matches!(
            make_target().import(&bad_bounds),
            Err(OnlineError::InvalidState(_))
        ));
    }

    #[test]
    fn hardened_import_checks_node_and_branch_sizes() {
        // Branch data_size larger than sum of children is impossible and rejected.
        let mut bad_branch_sum = ForestState {
            dim: Some(1),
            data_size: 2,
            normalization_factor: 0.0,
            window: vec![0.0, 1.0],
            trees: vec![TreeState {
                rng: (1, 1),
                data_size: 2,
                depth_limit_population: 2.0,
                next_node_index: 3,
                sample_membership: vec![1, 1],
                kind: vec![2, 1, 0],
                node_size: vec![2, 1, 0],
                depth: vec![0, 1, 1],
                node_index: vec![0, 1, 2],
                feature: vec![0, -1, -1],
                split_values: vec![0.5],
                has_bounds: vec![0, 1, 0],
                bounds_min: vec![0.0],
                bounds_max: vec![0.0],
            }],
        };
        let mut tiny = OnlineIsolationForest::new(1, 2, TreeType::Fixed, 1.0, 4, 2, 0).unwrap();
        assert!(matches!(
            tiny.import(&bad_branch_sum),
            Err(OnlineError::InvalidState(_))
        ));

        // Legitimate unlearning gap (branch.data_size < sum(children.data_size)) is accepted.
        bad_branch_sum.data_size = 1;
        bad_branch_sum.window = vec![0.0];
        let gap_tree = &mut bad_branch_sum.trees[0];
        gap_tree.data_size = 1;
        gap_tree.sample_membership = vec![1];
        gap_tree.kind = vec![2, 1, 1];
        gap_tree.node_size = vec![1, 1, 1];
        gap_tree.has_bounds = vec![0, 1, 1];
        gap_tree.bounds_min = vec![0.0, 0.5];
        gap_tree.bounds_max = vec![0.0, 0.5];
        assert!(tiny.import(&bad_branch_sum).is_ok());

        // Leaf with data_size == 0 (using a tiny valid single-leaf state).
        let mut zero_leaf = ForestState {
            dim: Some(1),
            data_size: 1,
            normalization_factor: 0.0,
            window: vec![0.0],
            trees: vec![TreeState {
                rng: (1, 1),
                data_size: 1,
                depth_limit_population: 1.0,
                next_node_index: 1,
                sample_membership: vec![1],
                kind: vec![1],
                node_size: vec![0],
                depth: vec![0],
                node_index: vec![0],
                feature: vec![-1],
                split_values: vec![],
                has_bounds: vec![1],
                bounds_min: vec![0.0],
                bounds_max: vec![0.0],
            }],
        };
        assert!(matches!(
            tiny.import(&zero_leaf),
            Err(OnlineError::InvalidState(_))
        ));

        // Branch with data_size == 0.
        zero_leaf.data_size = 0;
        zero_leaf.window.clear();
        let bt = &mut zero_leaf.trees[0];
        bt.data_size = 0;
        bt.sample_membership.clear();
        bt.kind = vec![2, 0, 0];
        bt.node_size = vec![0, 0, 0];
        bt.depth = vec![0, 1, 1];
        bt.node_index = vec![0, 1, 2];
        bt.feature = vec![0, -1, -1];
        bt.split_values = vec![0.5];
        bt.has_bounds = vec![0, 0, 0];
        bt.bounds_min.clear();
        bt.bounds_max.clear();
        assert!(matches!(
            tiny.import(&zero_leaf),
            Err(OnlineError::InvalidState(_))
        ));

        // data_size * dim overflow.
        let overflow_state = ForestState {
            dim: Some(usize::MAX / 2 + 1),
            data_size: 2,
            normalization_factor: 0.0,
            window: vec![],
            trees: vec![],
        };
        assert!(matches!(
            tiny.import(&overflow_state),
            Err(OnlineError::InvalidState(_))
        ));
    }
}
