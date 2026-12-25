//! Local Outlier Factor (LOF) for online anomaly detection, ported from
//! `aberrant/model/distance/lof.py`.

use crate::distance::sum_like_numpy;
use std::fmt;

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

#[inline]
fn distance_between(a: &[f64], b: &[f64], metric: DistanceMetric, scratch: &mut [f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut total = 0.0f64;
        match metric {
            DistanceMetric::Euclidean => {
                for i in 0..n {
                    let d = a[i] - b[i];
                    total += d * d;
                }
                return total.sqrt();
            }
            DistanceMetric::Manhattan => {
                for i in 0..n {
                    total += (a[i] - b[i]).abs();
                }
                return total;
            }
        }
    }
    match metric {
        DistanceMetric::Euclidean => {
            for i in 0..n {
                let d = a[i] - b[i];
                scratch[i] = d * d;
            }
            sum_like_numpy(&scratch[..n]).sqrt()
        }
        DistanceMetric::Manhattan => {
            for i in 0..n {
                scratch[i] = (a[i] - b[i]).abs();
            }
            sum_like_numpy(&scratch[..n])
        }
    }
}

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
    n_points: usize,
    oldest: usize,
    /// Flat row-major point buffer (`n_points * dim`).
    window: Vec<f64>,
    near_dist: Vec<Vec<f64>>,
    near_slots: Vec<Vec<usize>>,
    holders: Vec<Vec<usize>>,
    k_distances: Vec<f64>,
    complete: Vec<bool>,
    last: Vec<f64>,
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
        let list_size = (2 * k).min(window_size - 1);
        Ok(Self {
            k,
            window_size,
            distance,
            list_size,
            dim: None,
            n_points: 0,
            oldest: 0,
            window: Vec::new(),
            near_dist: Vec::new(),
            near_slots: Vec::new(),
            holders: Vec::new(),
            k_distances: Vec::new(),
            complete: Vec::new(),
            last: Vec::new(),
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
        self.n_points
    }

    /// Whether the window holds at least `k + 1` points.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.n_points > self.k
    }

    /// `(ready, observed, required)` matching Python's `Readiness.after(n_points, k + 1)`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        (self.n_points > self.k, self.n_points, self.k + 1)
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

    fn compute_distances(&self, point: &[f64], out: &mut Vec<f64>) {
        let dim = point.len();
        let n = self.n_points;
        out.clear();
        out.reserve(n);
        let mut scratch = if dim >= 8 { vec![0.0; dim] } else { Vec::new() };
        for slot in 0..n {
            let row = &self.window[slot * dim..(slot + 1) * dim];
            out.push(distance_between(row, point, self.distance, &mut scratch));
        }
    }

    #[inline]
    fn remove_holder(holders: &mut Vec<usize>, row: usize) {
        if let Some(pos) = holders.iter().position(|&x| x == row) {
            holders.swap_remove(pos);
        }
    }

    #[inline]
    fn refresh_listed(&mut self, slot: usize) {
        let near = &self.near_dist[slot];
        self.k_distances[slot] = if near.len() >= self.k {
            near[self.k - 1]
        } else {
            f64::INFINITY
        };
        self.last[slot] = near.last().copied().unwrap_or(f64::INFINITY);
    }

    fn forget(&mut self, slot: usize) -> Vec<usize> {
        let holders = std::mem::take(&mut self.holders[slot]);
        for &row in &holders {
            if let Some(pos) = self.near_slots[row].iter().position(|&s| s == slot) {
                self.near_slots[row].remove(pos);
                self.near_dist[row].remove(pos);
                self.refresh_listed(row);
            }
        }
        holders
    }

    fn set_list(&mut self, slot: usize, distances: &[f64]) {
        let old_slots = std::mem::take(&mut self.near_slots[slot]);
        for other in old_slots {
            Self::remove_holder(&mut self.holders[other], slot);
        }
        let n = distances.len();
        let size = self.list_size;
        let complete = n.saturating_sub(1) <= size;

        let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(n.saturating_sub(1));
        for (other, &d) in distances.iter().enumerate() {
            if other != slot {
                candidates.push((d, other));
            }
        }
        if complete {
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        } else {
            candidates.select_nth_unstable_by(size - 1, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            candidates.truncate(size);
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        let mut near_d = Vec::with_capacity(candidates.len());
        let mut near_s = Vec::with_capacity(candidates.len());
        for (d, other) in candidates {
            near_d.push(d);
            near_s.push(other);
            self.holders[other].push(slot);
        }
        self.near_dist[slot] = near_d;
        self.near_slots[slot] = near_s;
        self.complete[slot] = complete;
        self.refresh_listed(slot);
    }

    /// Add one point to the sliding window and update affected neighbor lists.
    ///
    /// # Errors
    ///
    /// Returns [`LofError`] if empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), LofError> {
        self.validate_values(values)?;
        let dim = *self.dim.get_or_insert(values.len());
        let (slot, shortened) = if self.n_points == self.window_size {
            let slot = self.oldest;
            self.oldest = (slot + 1) % self.window_size;
            let shortened = self.forget(slot);
            (slot, shortened)
        } else {
            let slot = self.n_points;
            self.n_points += 1;
            self.window.resize(self.n_points * dim, 0.0);
            self.near_dist.push(Vec::with_capacity(self.list_size + 1));
            self.near_slots.push(Vec::with_capacity(self.list_size + 1));
            self.holders.push(Vec::new());
            self.k_distances.push(f64::INFINITY);
            self.complete.push(false);
            self.last.push(f64::INFINITY);
            (slot, Vec::new())
        };

        self.window[slot * dim..(slot + 1) * dim].copy_from_slice(values);

        let mut distances = Vec::with_capacity(self.n_points);
        self.compute_distances(values, &mut distances);

        let size = self.list_size;
        for (row, &dist) in distances.iter().enumerate() {
            if row == slot {
                continue;
            }
            if !self.complete[row] && (dist >= self.last[row] || dist.is_nan()) {
                continue;
            }
            let idx = self.near_dist[row].partition_point(|&d| d < dist);
            self.near_dist[row].insert(idx, dist);
            self.near_slots[row].insert(idx, slot);
            self.holders[slot].push(row);
            if self.near_dist[row].len() > size {
                self.near_dist[row].pop();
                if let Some(evicted) = self.near_slots[row].pop() {
                    Self::remove_holder(&mut self.holders[evicted], row);
                }
                self.complete[row] = false;
            }
            self.refresh_listed(row);
        }

        self.set_list(slot, &distances);

        let mut row_distances = Vec::new();
        for row in shortened {
            if self.near_dist[row].len() < self.k && !self.complete[row] {
                let row_vec = self.window[row * dim..(row + 1) * dim].to_vec();
                self.compute_distances(&row_vec, &mut row_distances);
                self.set_list(row, &row_distances);
            }
        }
        Ok(())
    }

    #[inline]
    fn arrival_order(&self, slot: usize) -> usize {
        if slot >= self.oldest {
            slot - self.oldest
        } else {
            slot + self.n_points - self.oldest
        }
    }

    fn neighborhood<E>(
        &self,
        distances: &[f64],
        radius: f64,
        exclude: Option<usize>,
        tie_order: &mut impl FnMut(&[f64]) -> Result<Option<Vec<usize>>, E>,
    ) -> Result<Vec<usize>, E> {
        let mut members: Vec<(f64, usize, usize)> = Vec::new();
        for (slot, &d) in distances.iter().enumerate() {
            if exclude == Some(slot) {
                continue;
            }
            if d <= radius {
                members.push((d, self.arrival_order(slot), slot));
            }
        }
        members.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        if members
            .windows(2)
            .any(|w| w[0].0.to_bits() == w[1].0.to_bits())
        {
            // The reference calls argsort on the *whole* window in
            // arrival order, then removes the excluded point and truncates.
            // NumPy's default sort is unstable and CPU dependent.
            let mut arrival = distances.to_vec();
            arrival.rotate_left(self.oldest);
            if let Some(order) = tie_order(&arrival)? {
                let n = distances.len();
                return Ok(order
                    .into_iter()
                    .filter(|&i| i < n && arrival[i] <= radius)
                    .map(|i| (i + self.oldest) % n)
                    .filter(|&slot| exclude != Some(slot))
                    .collect());
            }
        }
        Ok(members.into_iter().map(|(_, _, slot)| slot).collect())
    }

    #[inline]
    fn reachability(reach_dists: &[f64]) -> f64 {
        let mut sum = 0.0f64;
        for &r in reach_dists {
            sum += r;
        }
        if sum <= 0.0 {
            f64::INFINITY
        } else {
            (reach_dists.len() as f64) / sum
        }
    }

    fn lrd_from_slots(&self, distances: &[f64], slots: &[usize]) -> f64 {
        let mut sum = 0.0f64;
        for &slot in slots {
            let d = distances[slot];
            let kd = self.k_distances[slot];
            sum += if kd > d { kd } else { d };
        }
        if sum <= 0.0 {
            f64::INFINITY
        } else {
            (slots.len() as f64) / sum
        }
    }

    fn neighbor_lrd<E>(
        &self,
        slot: usize,
        dim: usize,
        dist_buf: &mut Vec<f64>,
        tie_order: &mut impl FnMut(&[f64]) -> Result<Option<Vec<usize>>, E>,
    ) -> Result<f64, E> {
        let near = &self.near_dist[slot];
        let k_distance = self.k_distances[slot];
        let size = near.partition_point(|&d| d <= k_distance);
        if size < near.len() || self.complete[slot] {
            let slots = &self.near_slots[slot];
            let mut reach = Vec::with_capacity(size);
            for i in 0..size {
                let d = near[i];
                let kd = self.k_distances[slots[i]];
                reach.push(if kd > d { kd } else { d });
            }
            let mut order_sensitive_tie = false;
            for i in 0..size.saturating_sub(1) {
                if near[i].to_bits() == near[i + 1].to_bits()
                    && reach[i].to_bits() != reach[i + 1].to_bits()
                {
                    order_sensitive_tie = true;
                    break;
                }
            }
            if !order_sensitive_tie {
                return Ok(Self::reachability(&reach));
            }
        }
        let point = &self.window[slot * dim..(slot + 1) * dim];
        self.compute_distances(point, dist_buf);
        let members = self.neighborhood(dist_buf, k_distance, Some(slot), tie_order)?;
        Ok(self.lrd_from_slots(dist_buf, &members))
    }

    /// Compute the Local Outlier Factor score for `values` without mutating state.
    ///
    /// # Errors
    ///
    /// Returns [`LofError`] if empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, LofError> {
        self.score_with_order(values, std::convert::identity, |_| Ok(None))
    }

    /// Score using the host's sort for tied distances. The callback
    /// receives the full window in arrival order. Return its sorted
    /// indices, or `None` for a stable sort. Distinct distances stay native.
    ///
    /// # Errors
    /// Propagates point validation errors through `map_error` and errors
    /// from the host sort.
    pub fn score_with_order<E>(
        &self,
        values: &[f64],
        map_error: impl FnOnce(LofError) -> E,
        mut tie_order: impl FnMut(&[f64]) -> Result<Option<Vec<usize>>, E>,
    ) -> Result<f64, E> {
        self.validate_values(values).map_err(map_error)?;
        if !self.ready() {
            return Ok(0.0);
        }
        let dim = values.len();
        let mut distances = Vec::with_capacity(self.n_points);
        self.compute_distances(values, &mut distances);

        let mut sorted_d = distances.clone();
        let (_, k_dist_ref, _) = sorted_d.select_nth_unstable_by(self.k - 1, f64::total_cmp);
        let k_distance = *k_dist_ref;

        let neighbors = self.neighborhood(&distances, k_distance, None, &mut tie_order)?;
        let lrd_query = self.lrd_from_slots(&distances, &neighbors);
        if lrd_query <= 0.0 {
            return Ok(0.0);
        }

        let mut lof_sum = 0.0f64;
        let mut scratch_dist = Vec::new();
        for &neighbor in &neighbors {
            let lrd_neighbor =
                self.neighbor_lrd(neighbor, dim, &mut scratch_dist, &mut tie_order)?;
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
        let mut window = Vec::with_capacity(self.n_points * dim);
        for offset in 0..self.n_points {
            let slot = (self.oldest + offset) % self.n_points;
            window.extend_from_slice(&self.window[slot * dim..(slot + 1) * dim]);
        }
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

        self.dim = dim;
        self.n_points = rows;
        self.oldest = 0;
        self.window.clone_from(&state.window);
        self.near_dist = (0..rows)
            .map(|_| Vec::with_capacity(self.list_size + 1))
            .collect();
        self.near_slots = (0..rows)
            .map(|_| Vec::with_capacity(self.list_size + 1))
            .collect();
        self.holders = (0..rows).map(|_| Vec::new()).collect();
        self.k_distances = vec![f64::INFINITY; rows];
        self.complete = vec![false; rows];
        self.last = vec![f64::INFINITY; rows];

        if let Some(d) = dim {
            let mut distances = Vec::with_capacity(rows);
            for slot in 0..rows {
                let point = self.window[slot * d..(slot + 1) * d].to_vec();
                self.compute_distances(&point, &mut distances);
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
