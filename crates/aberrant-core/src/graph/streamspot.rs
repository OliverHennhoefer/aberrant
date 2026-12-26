//! Signed edge-shingle sketches with online Euclidean centroids.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::blake2b::KeyedHash;
use crate::distance::sum_like_numpy;
use crate::rng::Rng;

/// One graph's learned state.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    /// Finite identifier, preserving the first occurrence of signed zero.
    pub id: f64,
    /// Zero-based sample number of the latest learned edge.
    pub last_seen: usize,
    /// Signed counts.
    pub sketch: Vec<f64>,
    /// Unfinished shingle in arrival order, oldest token first.
    pub tail: VecDeque<Vec<u8>>,
}

fn key(id: f64) -> u64 {
    // Python dictionaries identify -0.0 and 0.0, unlike their raw bytes.
    if id == 0.0 { 0 } else { id.to_bits() }
}

/// Bounded graph sketches. The order index stores one entry per active
/// graph, even if a single graph receives many successive updates.
#[derive(Debug)]
pub struct StreamSpot {
    dim: usize,
    shingle_size: usize,
    max_graphs: usize,
    n_clusters: usize,
    index_hash: KeyedHash,
    sign_hash: KeyedHash,
    graphs: HashMap<u64, Graph>,
    order: BTreeMap<usize, u64>,
    centers: Vec<f64>,
    counts: Vec<f64>,
}

impl StreamSpot {
    /// Initialize the two independent keyed hashes in index, sign order.
    ///
    /// # Errors
    /// Returns an error for invalid sketch, cluster or shingle dimensions.
    pub fn new(
        dim: usize,
        shingle_size: usize,
        n_clusters: usize,
        max_graphs: usize,
        seed: u64,
    ) -> Result<Self, &'static str> {
        if dim == 0 || shingle_size == 0 || n_clusters == 0 || n_clusters > max_graphs {
            return Err("Invalid StreamSpot dimensions");
        }
        let size = dim
            .checked_mul(n_clusters)
            .ok_or("Invalid StreamSpot dimensions")?;
        let mut rng = Rng::new(seed);
        Ok(Self {
            dim,
            shingle_size,
            max_graphs,
            n_clusters,
            index_hash: KeyedHash::new(rng.below(u64::MAX), 8),
            sign_hash: KeyedHash::new(rng.below(u64::MAX), 1),
            graphs: HashMap::new(),
            order: BTreeMap::new(),
            centers: super::reserve(size)?,
            counts: super::reserve(n_clusters)?,
        })
    }

    /// The number of active graph sketches, also used for readiness.
    #[must_use]
    pub fn active_graphs(&self) -> usize {
        self.graphs.len()
    }

    fn shingle(&self, graph: Option<&Graph>, token: &[u8]) -> Option<(usize, f64)> {
        let mut payload = Vec::new();
        let data = if self.shingle_size == 1 {
            token
        } else {
            let tail = &graph?.tail;
            if tail.len() < self.shingle_size - 1 {
                return None;
            }
            payload.reserve((token.len() + 1) * self.shingle_size);
            for part in tail {
                payload.extend_from_slice(part);
                payload.push(0x1f);
            }
            payload.extend_from_slice(token);
            &payload
        };
        let index = (self.index_hash.hash(data) % self.dim as u64) as usize;
        let sign = if self.sign_hash.hash(data) & 1 == 0 {
            1.0
        } else {
            -1.0
        };
        Some((index, sign))
    }

    fn nearest(centers: &[f64], sketch: &[f64]) -> (usize, f64) {
        let mut best = (0, f64::INFINITY);
        let mut squares = vec![0.0; sketch.len()];
        for (index, center) in centers.chunks_exact(sketch.len()).enumerate() {
            for ((x, y), square) in center.iter().zip(sketch).zip(&mut squares) {
                let diff = x - y;
                *square = diff * diff;
            }
            // Match the Python model's pairwise reduction of the entire row.
            let distance = sum_like_numpy(&squares);
            if distance < best.1 {
                best = (index, distance);
            }
        }
        if !best.1.is_finite() {
            best.1 = 0.0;
        }
        best
    }

    /// Score a tagged edge token without allocating a graph or touching
    /// its eviction order. The caller handles the active-graph warm-up.
    #[must_use]
    pub fn score(&self, graph_id: f64, token: &[u8]) -> f64 {
        let graph = self.graphs.get(&key(graph_id));
        let mut sketch = graph.map_or_else(|| vec![0.0; self.dim], |g| g.sketch.clone());
        let mut novelty = 0.0;
        if let Some((index, sign)) = self.shingle(graph, token) {
            novelty = 1.0 / ((sketch[index] * sign).max(0.0) + 1.0);
            sketch[index] += sign;
        }
        let distance = Self::nearest(&self.centers, &sketch).1.sqrt();
        distance / (1.0 + distance) + novelty
    }

    /// Observe one validated edge token and update the nearest cluster.
    pub fn learn(&mut self, graph_id: f64, token: &[u8]) {
        let id = key(graph_id);
        let seen = match self.order.last_key_value() {
            None => 0,
            Some((&last, _)) if last < usize::MAX => last + 1,
            Some(_) => {
                let ordered: Vec<u64> = self.order.values().copied().collect();
                self.order.clear();
                for (rank, existing) in ordered.into_iter().enumerate() {
                    if let Some(entry) = self.graphs.get_mut(&existing) {
                        entry.last_seen = rank;
                    }
                    self.order.insert(rank, existing);
                }
                self.order.len()
            }
        };
        let update = self.shingle(self.graphs.get(&id), token);
        let graph = self.graphs.entry(id).or_insert_with(|| Graph {
            id: graph_id,
            last_seen: seen,
            sketch: vec![0.0; self.dim],
            tail: VecDeque::new(),
        });
        self.order.remove(&graph.last_seen);
        graph.last_seen = seen;
        self.order.insert(seen, id);
        if let Some((index, sign)) = update {
            graph.sketch[index] += sign;
        }
        if self.shingle_size > 1 {
            if graph.tail.len() == self.shingle_size - 1 {
                graph.tail.pop_front();
            }
            graph.tail.push_back(token.to_vec());
        }
        if self.counts.len() < self.n_clusters {
            self.centers.extend_from_slice(&graph.sketch);
            self.counts.push(1.0);
        } else {
            let (index, _) = Self::nearest(&self.centers, &graph.sketch);
            self.counts[index] += 1.0;
            let eta = self.counts[index].recip();
            let start = index * self.dim;
            for (center, &value) in self.centers[start..start + self.dim]
                .iter_mut()
                .zip(&graph.sketch)
            {
                *center += eta * (value - *center);
            }
        }
        if self.graphs.len() > self.max_graphs {
            if let Some((_, oldest)) = self.order.pop_first() {
                self.graphs.remove(&oldest);
            }
        }
    }

    /// Active graphs, least recently learned first.
    pub fn graphs(&self) -> impl Iterator<Item = &Graph> {
        self.order.values().map(|id| &self.graphs[id])
    }

    /// Initialized row-major centers and their observation counts.
    #[must_use]
    pub fn clusters(&self) -> (&[f64], &[f64]) {
        (&self.centers, &self.counts)
    }

    /// Load graphs, shingle tails and initialized clusters atomically.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, order, token sizes and counts.
    pub fn import(
        &mut self,
        graphs: Vec<Graph>,
        centers: Vec<f64>,
        counts: Vec<f64>,
        token_size: usize,
    ) -> Result<(), &'static str> {
        if graphs.len() > self.max_graphs
            || graphs.is_empty() != counts.is_empty()
            || counts.len() > self.n_clusters
            || centers.len() != counts.len() * self.dim
            || counts.iter().any(|&v| !v.is_finite() || v < 1.0)
            || centers.iter().any(|v| !v.is_finite())
        {
            return Err("Invalid StreamSpot state: inconsistent clusters");
        }
        let mut states = HashMap::new();
        let mut order = BTreeMap::new();
        for graph in graphs {
            let id = key(graph.id);
            if !graph.id.is_finite()
                || states.contains_key(&id)
                || order
                    .last_key_value()
                    .is_some_and(|(&last, _)| last >= graph.last_seen)
                || graph.last_seen == usize::MAX
                || graph.sketch.len() != self.dim
                || graph.sketch.iter().any(|v| !v.is_finite())
                || graph.tail.len() >= self.shingle_size
                || graph.tail.iter().any(|t| t.len() != token_size)
            {
                return Err("Invalid StreamSpot state: inconsistent graph or tail");
            }
            order.insert(graph.last_seen, id);
            states.insert(id, graph);
        }
        self.graphs = states;
        self.order = order;
        self.centers = centers;
        self.counts = counts;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_zero_and_read_only_queries_preserve_eviction_order() {
        let mut model = StreamSpot::new(13, 2, 1, 2, 5).unwrap();
        model.learn(-0.0, b"a");
        model.learn(1.0, b"a");
        model.learn(0.0, b"b");
        assert_eq!(model.graphs[&0].tail[0], b"b");
        assert_eq!(model.graphs[&0].id.to_bits(), (-0.0_f64).to_bits());
        let _ = model.score(1.0, b"c");
        model.learn(2.0, b"c");
        assert_eq!(
            model.graphs().map(|g| g.last_seen).collect::<Vec<_>>(),
            [2, 3]
        );
    }

    #[test]
    fn ties_choose_first_center() {
        let (index, _) = StreamSpot::nearest(&[1.0, 0.0, 0.0, 1.0], &[1.0, 1.0]);
        assert_eq!(index, 0);
    }

    #[test]
    fn recency_compacts_at_usize_max() {
        let mut model = StreamSpot::new(13, 2, 1, 2, 5).unwrap();
        model
            .import(
                vec![Graph {
                    id: 1.0,
                    last_seen: usize::MAX - 1,
                    sketch: vec![0.0; 13],
                    tail: VecDeque::new(),
                }],
                vec![0.0; 13],
                vec![1.0],
                1,
            )
            .unwrap();
        model.learn(2.0, b"a");
        model.learn(3.0, b"b");
        assert_eq!(model.graphs().map(|g| g.id).collect::<Vec<_>>(), [2.0, 3.0]);
    }
}
