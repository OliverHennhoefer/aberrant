//! Local Outlier Factor (LOF) for online anomaly detection, ported from
//! `aberrant/model/distance/lof.py`.

use super::{manhattan_distance, squared_distance};
use crate::score_cache::ScoreCache;
use std::fmt;

// A distance and the physical slot of its point in the circular window.
type Neighbor = (f64, usize);

// A score that becomes a member of an ordered history must retain the
// host's tie order. Standalone scores use the native order.
type TieOrder<'a, E> = Option<&'a dyn Fn(&[f64]) -> Result<Vec<usize>, E>>;

/// Distance metric supported by [`LocalOutlierFactor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Euclidean (L2) distance.
    Euclidean,
    /// Manhattan (L1) distance.
    Manhattan,
}

/// Errors returned by [`LocalOutlierFactor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LofError {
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
    /// Imported state did not fit the model parameters or was inconsistent.
    InvalidState(&'static str),
}

impl fmt::Display for LofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(message) => write!(f, "Invalid LOF state: {message}"),
        }
    }
}

impl std::error::Error for LofError {}

/// Serializable state of a [`LocalOutlierFactor`] detector shared with Python.
#[derive(Debug, Clone)]
pub struct LofState {
    /// Feature count once established, or `None` before the first point.
    pub dim: Option<usize>,
    /// Retained window points in arrival order (oldest first), flattened (`rows * dim`).
    pub window: Vec<f64>,
}

/// Incremental sliding-window Local Outlier Factor detector.
#[derive(Debug, Clone)]
pub struct LocalOutlierFactor {
    k: usize,
    window_size: usize,
    distance: DistanceMetric,
    list_size: usize,
    dim: Option<usize>,
    oldest: usize,
    /// Flat row-major point buffer (`n_points * dim`).
    window: Vec<f64>,
    near: Vec<Vec<Neighbor>>,
    holders: Vec<Vec<usize>>,
    k_distances: Vec<f64>,
    complete: Vec<bool>,
    scored: ScoreCache<f64>,
}

impl LocalOutlierFactor {
    /// Create a new detector matching Python's `LocalOutlierFactor`.
    ///
    /// # Errors
    ///
    /// Returns [`LofError::InvalidParameter`] when a parameter is out of range.
    pub fn new(k: usize, window_size: usize, distance: DistanceMetric) -> Result<Self, LofError> {
        if k < 1 {
            return Err(LofError::InvalidParameter("k must be a positive integer"));
        }
        if window_size < 1 {
            return Err(LofError::InvalidParameter(
                "window_size must be a positive integer",
            ));
        }
        if k >= window_size {
            return Err(LofError::InvalidParameter(
                "k must be less than window_size",
            ));
        }
        let list_size = k.saturating_mul(2).min(window_size - 1);
        Ok(Self {
            k,
            window_size,
            distance,
            list_size,
            dim: None,
            oldest: 0,
            window: Vec::new(),
            near: Vec::new(),
            holders: Vec::new(),
            k_distances: Vec::new(),
            complete: Vec::new(),
            scored: ScoreCache::default(),
        })
    }

    /// Number of neighbors `k`.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Maximum sliding window size.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Configured distance metric.
    #[must_use]
    pub fn distance(&self) -> DistanceMetric {
        self.distance
    }

    /// Current number of points in the window.
    #[must_use]
    pub fn n_points(&self) -> usize {
        self.near.len()
    }

    /// Whether the window holds at least `k + 1` points.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.n_points() > self.k
    }

    /// `(ready, observed, required)` matching Python's `Readiness.after(n_points, k + 1)`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        (self.ready(), self.n_points(), self.k + 1)
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), LofError> {
        if values.is_empty() {
            return Err(LofError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(LofError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(LofError::NotFinite);
        }
        Ok(())
    }

    fn distances(&self, point: &[f64]) -> Vec<f64> {
        let mut row = Vec::with_capacity(self.n_points() + 1);
        self.compute_distances(point, &mut row);
        row
    }

    fn compute_distances(&self, point: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(
            self.window
                .chunks_exact(point.len())
                .map(|row| match self.distance {
                    DistanceMetric::Euclidean => squared_distance(row, point, 0).sqrt(),
                    DistanceMetric::Manhattan => manhattan_distance(row, point),
                }),
        );
    }

    #[inline]
    fn remove_holder(holders: &mut Vec<usize>, row: usize) {
        if let Some(pos) = holders.iter().position(|&x| x == row) {
            holders.swap_remove(pos);
        }
    }

    #[inline]
    fn refresh_k_distance(&mut self, slot: usize) {
        let near = &self.near[slot];
        self.k_distances[slot] = near.get(self.k - 1).map_or(f64::INFINITY, |p| p.0);
    }

    fn forget(&mut self, slot: usize) -> Vec<usize> {
        let holders = std::mem::take(&mut self.holders[slot]);
        for &row in &holders {
            if let Some(pos) = self.near[row].iter().position(|&(_, s)| s == slot) {
                self.near[row].remove(pos);
                self.refresh_k_distance(row);
            }
        }
        holders
    }

    fn set_list(&mut self, slot: usize, distances: &[f64]) {
        let near = &mut self.near[slot];
        for (_, other) in near.drain(..) {
            Self::remove_holder(&mut self.holders[other], slot);
        }
        let mut candidates = Vec::with_capacity(distances.len() - 1);
        for (other, &d) in distances.iter().enumerate() {
            if other != slot {
                candidates.push((d, other));
            }
        }
        let by_distance =
            |a: &Neighbor, b: &Neighbor| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
        self.complete[slot] = candidates.len() <= self.list_size;
        if !self.complete[slot] {
            candidates.select_nth_unstable_by(self.list_size - 1, by_distance);
            candidates.truncate(self.list_size);
        }
        candidates.sort_unstable_by(by_distance);
        near.extend_from_slice(&candidates);
        for (_, other) in candidates {
            self.holders[other].push(slot);
        }
        self.refresh_k_distance(slot);
    }

    /// Add one point to the sliding window and update affected neighbor lists.
    ///
    /// # Errors
    ///
    /// Returns [`LofError`] if empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), LofError> {
        self.validate_values(values)?;
        let dim = *self.dim.get_or_insert(values.len());
        let (slot, shortened) = if self.n_points() == self.window_size {
            let slot = self.oldest;
            self.oldest = (slot + 1) % self.window_size;
            self.window[slot * dim..(slot + 1) * dim].copy_from_slice(values);
            let shortened = self.forget(slot);
            (slot, shortened)
        } else {
            let slot = self.n_points();
            self.window.extend_from_slice(values);
            self.near.push(Vec::new());
            self.holders.push(Vec::new());
            self.k_distances.push(f64::INFINITY);
            self.complete.push(false);
            (slot, Vec::new())
        };

        let mut distances = if let Some(mut row) = self.scored.take(values) {
            // Previous distances still name physical slots. Only the new
            // point's own slot changed, whether appended or overwritten.
            row.resize(self.n_points(), 0.0);
            row[slot] = 0.0;
            row
        } else {
            self.distances(values)
        };

        let size = self.list_size;
        for (row, &dist) in distances.iter().enumerate() {
            if row == slot {
                continue;
            }
            let near = &mut self.near[row];
            // An empty, incomplete list has to be rebuilt. For k=1 a
            // single insertion would hide the missing nearest neighbor.
            let accept = self.complete[row] || near.last().is_some_and(|p| dist < p.0);
            if !accept {
                continue;
            }
            let idx = near.partition_point(|&(d, _)| d < dist);
            near.insert(idx, (dist, slot));
            self.holders[slot].push(row);
            if near.len() > size {
                if let Some((_, evicted)) = near.pop() {
                    Self::remove_holder(&mut self.holders[evicted], row);
                }
                self.complete[row] = false;
            }
            self.refresh_k_distance(row);
        }

        self.set_list(slot, &distances);

        for row in shortened {
            if self.near[row].len() < self.k && !self.complete[row] {
                self.compute_distances(&self.window[row * dim..(row + 1) * dim], &mut distances);
                self.set_list(row, &distances);
            }
        }
        Ok(())
    }

    fn neighborhood<E>(
        &self,
        distances: &[f64],
        radius: f64,
        exclude: Option<usize>,
        order: TieOrder<'_, E>,
    ) -> Result<Vec<Neighbor>, E> {
        // Stable distance sorting breaks ties in arrival order, even after eviction.
        let n = distances.len();
        let mut members = Vec::with_capacity(self.k);
        for slot in (self.oldest..n).chain(0..self.oldest) {
            if Some(slot) != exclude && distances[slot] <= radius {
                members.push((distances[slot], slot));
            }
        }
        members.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(argsort) = order {
            if members
                .windows(2)
                .any(|w| w[0].0.to_bits() == w[1].0.to_bits())
            {
                // For learned scores NumPy sorts the full window before filtering.
                let mut arrival = distances.to_vec();
                arrival.rotate_left(self.oldest);
                members.clear();
                for i in argsort(&arrival)? {
                    if i < n && arrival[i] <= radius {
                        let slot = (i + self.oldest) % n;
                        if Some(slot) != exclude {
                            members.push((arrival[i], slot));
                        }
                    }
                }
            }
        }
        Ok(members)
    }

    fn reach(&self, (distance, slot): Neighbor) -> f64 {
        distance.max(self.k_distances[slot])
    }

    fn lrd(&self, neighbors: &[Neighbor]) -> f64 {
        let sum: f64 = neighbors.iter().map(|&p| self.reach(p)).sum();
        if sum <= 0.0 {
            f64::INFINITY
        } else {
            neighbors.len() as f64 / sum
        }
    }

    fn neighbor_lrd<E>(
        &self,
        slot: usize,
        dim: usize,
        dist_buf: &mut Vec<f64>,
        order: TieOrder<'_, E>,
    ) -> Result<f64, E> {
        let near = &self.near[slot];
        let k_distance = self.k_distances[slot];
        let size = near.partition_point(|&(d, _)| d <= k_distance);
        // A truncated list may omit ties at the boundary. Within a complete
        // neighborhood, only ties with different reach distances need sorting.
        if size < near.len() || self.complete[slot] {
            let members = &near[..size];
            if !members.windows(2).any(|w| {
                w[0].0.to_bits() == w[1].0.to_bits()
                    && self.reach(w[0]).to_bits() != self.reach(w[1]).to_bits()
            }) {
                return Ok(self.lrd(members));
            }
        }
        self.compute_distances(&self.window[slot * dim..(slot + 1) * dim], dist_buf);
        let members = self.neighborhood(dist_buf, k_distance, Some(slot), order)?;
        Ok(self.lrd(&members))
    }

    /// Compute the Local Outlier Factor score for `values` without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`LofError`] if empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, LofError> {
        self.score_with_order(values, std::convert::identity, None)
    }

    /// Use the host's sort when a tie could affect a subsequent rank.
    /// The callback takes distances in arrival order and returns sorted indices.
    ///
    /// # Errors
    /// Returns validation or sorting errors before changing any state.
    pub fn score_with_order<E>(
        &self,
        values: &[f64],
        map_error: impl FnOnce(LofError) -> E,
        order: TieOrder<'_, E>,
    ) -> Result<f64, E> {
        self.validate_values(values).map_err(map_error)?;
        if !self.ready() {
            return Ok(0.0);
        }
        let dim = values.len();
        let distances = self.scored.get(values, || self.distances(values));
        let mut sorted_d = distances.to_vec();
        let (_, k_dist_ref, _) = sorted_d.select_nth_unstable_by(self.k - 1, f64::total_cmp);
        let k_distance = *k_dist_ref;

        let neighbors = self.neighborhood(&distances, k_distance, None, order)?;
        let lrd_query = self.lrd(&neighbors);
        if lrd_query <= 0.0 {
            return Ok(0.0);
        }

        let mut lof_sum = 0.0f64;
        let mut scratch_dist = sorted_d;
        for &(_, neighbor) in &neighbors {
            let lrd_neighbor = self.neighbor_lrd(neighbor, dim, &mut scratch_dist, order)?;
            if lrd_neighbor > 0.0 {
                if lrd_neighbor.is_infinite() && lrd_query.is_infinite() {
                    lof_sum += 1.0;
                } else if !lrd_query.is_infinite() {
                    lof_sum += lrd_neighbor / lrd_query;
                }
            }
        }
        Ok(lof_sum / (neighbors.len() as f64))
    }

    /// Export retained window points in arrival order (oldest first).
    #[must_use]
    pub fn export(&self) -> LofState {
        let Some(dim) = self.dim else {
            return LofState {
                dim: None,
                window: Vec::new(),
            };
        };
        let mut window = self.window.clone();
        window.rotate_left(self.oldest * dim);
        LofState {
            dim: Some(dim),
            window,
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`LofError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &LofState) -> Result<(), LofError> {
        let invalid = LofError::InvalidState;
        let (dim, rows) = match state.dim {
            None => {
                if !state.window.is_empty() {
                    return Err(invalid("uninitialized LOF cannot hold window points"));
                }
                (None, 0)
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
                (Some(d), rows)
            }
        };

        self.scored = ScoreCache::default();
        self.dim = dim;
        self.oldest = 0;
        self.window.clone_from(&state.window);
        self.near = vec![Vec::new(); rows];
        self.holders = vec![Vec::new(); rows];
        self.k_distances = vec![f64::INFINITY; rows];
        self.complete = vec![false; rows];

        if let Some(d) = dim {
            let mut distances = Vec::with_capacity(rows);
            for slot in 0..rows {
                self.compute_distances(&self.window[slot * d..(slot + 1) * d], &mut distances);
                self.set_list(slot, &distances);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip checks")]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn scoring_different_queries_and_restoring_never_reuses_stale_distances() {
        let mut model = LocalOutlierFactor::new(2, 5, DistanceMetric::Euclidean).unwrap();
        let mut direct = model.clone();
        for i in 0..20 {
            let point = [f64::from(i)];
            if i == 10 {
                model.score(&point).unwrap();
                let state = LofState {
                    dim: Some(1),
                    window: vec![20., 21., 22.],
                };
                model.import(&state).unwrap();
                direct.import(&state).unwrap();
            } else {
                if i % 2 == 0 {
                    model.score(&[-1.]).unwrap();
                }
                model.score(&point).unwrap();
            }
            model.learn(&point).unwrap();
            direct.learn(&point).unwrap();
            assert_eq!(model.near, direct.near);
            assert_eq!(model.k_distances, direct.k_distances);
        }
    }

    #[test]
    fn large_k_allocates_only_for_present_neighbors() {
        let mut model =
            LocalOutlierFactor::new(usize::MAX - 1, usize::MAX, DistanceMetric::Euclidean).unwrap();
        model.learn(&[0.0]).unwrap();
        model.learn(&[1.0]).unwrap();
        model.import(&model.export()).unwrap();
        assert_eq!(model.readiness(), (false, 2, usize::MAX));
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(7);
        let points: Vec<[f64; 3]> = (0..60)
            .map(|_| {
                [
                    rng.standard_normal(),
                    rng.standard_normal(),
                    rng.standard_normal(),
                ]
            })
            .collect();
        for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
            for stop in [0, 3, 12, 25] {
                let mut orig = LocalOutlierFactor::new(4, 16, metric).unwrap();
                for p in &points[..stop] {
                    orig.learn(p).unwrap();
                }
                let mut restored = LocalOutlierFactor::new(4, 16, metric).unwrap();
                restored.import(&orig.export()).unwrap();
                for p in &points[stop..] {
                    assert_eq!(restored.score(p).unwrap(), orig.score(p).unwrap());
                    orig.learn(p).unwrap();
                    restored.learn(p).unwrap();
                }
            }
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut lof = LocalOutlierFactor::new(2, 4, DistanceMetric::Euclidean).unwrap();
        let bad = LofState {
            dim: Some(2),
            window: vec![1.0, 2.0, 3.0],
        };
        assert!(lof.import(&bad).is_err());

        let too_many = LofState {
            dim: Some(1),
            window: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        };
        assert!(lof.import(&too_many).is_err());
    }
}
