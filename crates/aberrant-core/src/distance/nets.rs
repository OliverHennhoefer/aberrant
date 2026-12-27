//! Bounded cell-neighborhood detector (`NETS`) for streaming anomaly detection.
//!
//! The grid only rules out impossible matches. Count neighbors with the
//! reference full-dimensional distance, including its boundary correction.

use std::collections::{HashMap, VecDeque};
use std::fmt;

// Match the Python boundary decision even when a naive sum loses the
// contributions of small coordinates. Most rows need only the fast sum.
fn within_radius(row: &[f64], query: &[f64], limit: f64, close: f64) -> bool {
    let squares = row.iter().zip(query).map(|(x, y)| {
        let diff = x - y;
        diff * diff
    });
    // Check a short prefix before finishing a wide distance. All terms
    // are nonnegative, so only borderline sums need the full correction.
    let mut terms = squares.clone();
    let prefix = terms.by_ref().take(8).sum::<f64>();
    if prefix - limit > close {
        return false;
    }
    let distance = terms.fold(prefix, |a, b| a + b);
    if (distance - limit).abs() <= close {
        let mut total = 0.0;
        let mut correction = 0.0;
        for square in squares {
            let term = square - correction;
            let updated = total + term;
            correction = (updated - total) - term;
            total = updated;
        }
        return total <= limit;
    }
    distance <= limit
}

/// Errors returned by [`CellNeighborhoodDetector`] construction, ingestion,
/// scoring, or state import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetsError {
    /// Invalid hyperparameter passed to [`CellNeighborhoodDetector::new`].
    InvalidParam(&'static str),
    /// Empty feature vector passed to learn or score.
    Empty,
    /// Feature vector length differs from the committed schema width.
    Dimension {
        /// Width established on the first learned event.
        expected: usize,
        /// Width of the rejected event.
        got: usize,
    },
    /// Non-finite feature value encountered.
    NotFinite,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
}

impl fmt::Display for NetsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(msg) => write!(f, "Invalid NETS state: {msg}"),
        }
    }
}

impl std::error::Error for NetsError {}

/// Portable snapshot of a [`CellNeighborhoodDetector`].
///
/// Stores the retained window points in FIFO arrival order (oldest first)
/// together with `samples_seen`. Cell indexes are rebuilt
/// deterministically on import.
#[derive(Debug, Clone, PartialEq)]
pub struct NetsState {
    /// Feature dimension once established, or `None` before any learning.
    pub dim: Option<usize>,
    /// Total number of learned events seen so far.
    pub samples_seen: usize,
    /// Flat row-major retained window points (`n_retained * dim`), oldest first.
    pub window: Vec<f64>,
}

// Only nonnegative squared distances and radii reach this helper.
fn next_up_f64(x: f64) -> f64 {
    if x.is_infinite() {
        x
    } else {
        f64::from_bits(x.to_bits() + 1)
    }
}

// Choose a power of two strictly above the largest accepted coordinate
// gap. An infinite width puts all rows together.
fn cell_width(bound: f64) -> f64 {
    if bound.is_infinite() {
        return bound;
    }
    // Even sqrt(the smallest subnormal) is normal.
    f64::from_bits(((bound.to_bits() >> 52) + 1) << 52)
}

// Index at most three axes so a query probes at most 27 cells regardless
// of dimension. Power-of-two scaling preserves cell boundaries. Saturating
// large coordinates into the end cells can only add distance checks.
type CellKey = [i64; 3];

/// FIFO flat row buffer for one occupied cell, mirroring Python `_CellMembers`.
#[derive(Clone, Debug, Default)]
struct CellMembers {
    rows: Vec<f64>,
    start: usize,
}

impl CellMembers {
    fn pop_oldest(&mut self, dim: usize) {
        self.start += dim;
        let live = self.rows.len() - self.start;
        if self.rows.len() > 2 * dim && 2 * live <= self.rows.len() {
            self.rows.drain(..self.start);
            self.start = 0;
            self.rows.shrink_to(2 * live + dim);
        }
    }
}

/// Bounded cell-neighborhood streaming outlier detector (`NETS`).
#[derive(Clone, Debug)]
pub struct CellNeighborhoodDetector {
    k: usize,
    radius: f64,
    window_size: usize,
    slide_size: usize,
    warm_up: usize,
    distance_tolerance: f64,
    cell_scale: f64,
    gap: f64,
    /// Feature and original cell on each axis that has varied.
    axes: Vec<(usize, i64)>,
    distance_limit_sq: f64,

    dim: Option<usize>,
    samples_seen: usize,
    /// Parallel FIFO queues for O(1) eviction and deterministic export.
    window_cells: VecDeque<CellKey>,
    window_points: VecDeque<f64>,
    /// Occupied cells -> flat member points.
    cell_members: HashMap<CellKey, CellMembers>,
}

impl CellNeighborhoodDetector {
    /// Construct a new bounded cell-neighborhood detector.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError::InvalidParam`] when hyperparameters are out of range.
    pub fn new(
        k: usize,
        radius: f64,
        window_size: usize,
        slide_size: usize,
        warm_up: usize,
        distance_tolerance: f64,
    ) -> Result<Self, NetsError> {
        if k == 0 {
            return Err(NetsError::InvalidParam("k must be a positive integer"));
        }
        if window_size == 0 {
            return Err(NetsError::InvalidParam(
                "window_size must be a positive integer",
            ));
        }
        if slide_size == 0 {
            return Err(NetsError::InvalidParam(
                "slide_size must be a positive integer",
            ));
        }
        if warm_up == 0 {
            return Err(NetsError::InvalidParam(
                "warm_up must be a positive integer",
            ));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(NetsError::InvalidParam(
                "radius must be finite and positive",
            ));
        }
        if window_size <= k {
            return Err(NetsError::InvalidParam(
                "window_size must be greater than k",
            ));
        }
        if !distance_tolerance.is_finite() || distance_tolerance < 0.0 {
            return Err(NetsError::InvalidParam(
                "distance_tolerance must be finite and non-negative",
            ));
        }

        let distance_limit_sq = radius * radius + distance_tolerance;
        // Round outward to include squared differences that underflow to zero.
        let gap = next_up_f64(next_up_f64(distance_limit_sq).sqrt());
        Ok(Self {
            k,
            radius,
            window_size,
            slide_size,
            warm_up,
            distance_tolerance,
            cell_scale: 1.0 / cell_width(gap),
            gap,
            axes: Vec::new(),
            distance_limit_sq,
            dim: None,
            samples_seen: 0,
            window_cells: VecDeque::new(),
            window_points: VecDeque::new(),
            cell_members: HashMap::new(),
        })
    }

    /// Configured `k`.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Configured `radius`.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Configured `window_size`.
    #[must_use]
    pub const fn window_size(&self) -> usize {
        self.window_size
    }

    /// Configured `slide_size`.
    #[must_use]
    pub const fn slide_size(&self) -> usize {
        self.slide_size
    }

    /// Configured `warm_up`.
    #[must_use]
    pub const fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Configured `distance_tolerance`.
    #[must_use]
    pub const fn distance_tolerance(&self) -> f64 {
        self.distance_tolerance
    }

    /// Number of samples processed via [`Self::learn`].
    #[must_use]
    pub const fn n_samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Whether the detector is ready to emit non-zero scores.
    #[must_use]
    pub fn ready(&self) -> bool {
        let warm_target = self.warm_up.saturating_mul(self.slide_size);
        self.samples_seen >= warm_target && self.window_cells.len() > self.k
    }

    /// `(ready, observed, required)` matching `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let warm_target = self.warm_up.saturating_mul(self.slide_size);
        let required = warm_target.max(self.k + 1);
        (self.ready(), self.samples_seen, required)
    }

    /// Reset all learned state while preserving hyperparameters.
    pub fn reset(&mut self) {
        self.dim = None;
        self.samples_seen = 0;
        self.axes.clear();
        self.window_cells.clear();
        self.window_points.clear();
        self.cell_members.clear();
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), NetsError> {
        if values.is_empty() {
            return Err(NetsError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(NetsError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(NetsError::NotFinite);
        }
        Ok(())
    }

    /// Retain one validated observation and evict the oldest when full.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), NetsError> {
        self.validate_values(values)?;
        self.dim = Some(values.len());
        self.append(values);
        self.samples_seen += 1;
        Ok(())
    }

    fn coordinate(&self, x: f64) -> i64 {
        // Truncation gives a wider central cell, keeping small fluctuations
        // on either side of zero together. The mapping remains monotone.
        (x * self.cell_scale) as i64
    }

    fn append(&mut self, values: &[f64]) {
        let dim = values.len();
        // Index the first three features to occupy distinct cells. On a
        // new axis all retained rows share one cell. Treat it as zero so
        // the existing keys stay valid, even after a long constant prefix.
        if self.axes.len() < dim.min(3) && !self.window_cells.is_empty() {
            for (i, &v) in values.iter().enumerate() {
                let origin = self.coordinate(self.window_points[i]);
                if self.coordinate(v) != origin && !self.axes.iter().any(|&(j, _)| i == j) {
                    self.axes.push((i, origin));
                    if self.axes.len() == 3 {
                        break;
                    }
                }
            }
        }
        let mut cell = [0; 3];
        for (key, &(i, origin)) in cell.iter_mut().zip(&self.axes) {
            *key = self.coordinate(values[i]).saturating_sub(origin);
        }
        self.window_cells.push_back(cell);
        self.window_points.extend(values);
        self.cell_members
            .entry(cell)
            .or_default()
            .rows
            .extend_from_slice(values);
        if self.window_cells.len() > self.window_size {
            let old = self.window_cells.pop_front().unwrap();
            self.window_points.drain(..dim);
            let members = self.cell_members.get_mut(&old).expect("retained cell");
            members.pop_oldest(dim);
            if members.start == members.rows.len() {
                self.cell_members.remove(&old);
            }
        }
    }

    /// Count exact neighbors within `radius`, returning `1 - min(count / k, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn score(&self, values: &[f64]) -> Result<f64, NetsError> {
        self.validate_values(values)?;
        if !self.ready() {
            return Ok(0.0);
        }
        let dim = values.len();
        let limit = self.distance_limit_sq;
        let close = 4.0 * (dim + 2) as f64 * f64::EPSILON * limit.abs() + 1e-300;
        let mut neighbors = 0;
        let mut enough = |members: &CellMembers| {
            for row in members.rows[members.start..].chunks_exact(dim) {
                if within_radius(row, values, limit, close) {
                    neighbors += 1;
                    if neighbors == self.k {
                        return true;
                    }
                }
            }
            false
        };
        // A cell need only be searched if it intersects the query box.
        // Rounding either endpoint cannot skip a representable coordinate
        // inside that interval. Both endpoint keys saturate just like rows.
        let range = |axis: usize| {
            self.axes.get(axis).map_or(0..=0, |&(i, origin)| {
                let key = |offset| self.coordinate(values[i] + offset).saturating_sub(origin);
                key(-self.gap)..=key(self.gap)
            })
        };
        let (x, y, z) = (range(0), range(1), range(2));
        if self.cell_members.len() <= 3_usize.pow(self.axes.len() as u32) {
            for (&[a, b, c], members) in &self.cell_members {
                if x.contains(&a) && y.contains(&b) && z.contains(&c) && enough(members) {
                    return Ok(0.0);
                }
            }
        } else {
            for a in x {
                for b in y.clone() {
                    for c in z.clone() {
                        if self.cell_members.get(&[a, b, c]).is_some_and(&mut enough) {
                            return Ok(0.0);
                        }
                    }
                }
            }
        }
        Ok(1.0 - neighbors as f64 / self.k as f64)
    }

    /// Export learned state in FIFO arrival order (oldest first).
    #[must_use]
    pub fn export(&self) -> NetsState {
        NetsState {
            dim: self.dim,
            samples_seen: self.samples_seen,
            window: self.window_points.iter().copied().collect(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &NetsState) -> Result<(), NetsError> {
        let invalid = NetsError::InvalidState;
        let (dim, rows) = match state.dim {
            None => {
                if !state.window.is_empty() || state.samples_seen != 0 {
                    return Err(invalid(
                        "uninitialized NETS cannot hold window points or samples_seen",
                    ));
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
                if rows == 0 && state.samples_seen > 0 {
                    return Err(invalid("samples_seen > 0 requires non-empty window"));
                }
                if state.samples_seen < rows {
                    return Err(invalid("samples_seen cannot be smaller than window length"));
                }
                (Some(d), rows)
            }
        };

        self.reset();
        self.dim = dim;
        self.samples_seen = state.samples_seen;
        if let Some(d) = dim {
            self.window_cells.reserve(rows);
            self.window_points.reserve(state.window.len());
            for row in state.window.chunks_exact(d) {
                self.append(row);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip and boundary checks")]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn adjacent_cells_match_a_full_scan_through_evictions() {
        let mut model = CellNeighborhoodDetector::new(7, 0.9, 96, 1, 1, 0.0).unwrap();
        let mut window = VecDeque::<[f64; 4]>::new();
        for i in 0..300 {
            let [x, y, z, w] =
                [i % 5 - 2, i / 5 % 5 - 2, i / 25 % 3 - 1, i / 75 % 2].map(f64::from);
            let query = [x - 0.5, y + 0.5, z - 0.5, w];
            if model.ready() {
                let count = window
                    .iter()
                    .filter(|row| {
                        row.iter()
                            .zip(query)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            <= 0.9 * 0.9
                    })
                    .count();
                assert_eq!(
                    model.score(&query).unwrap(),
                    1.0 - count.min(7) as f64 / 7.0
                );
            }
            model.learn(&[x, y, z, w]).unwrap();
            window.push_back([x, y, z, w]);
            if window.len() > 96 {
                window.pop_front();
            }
        }
        assert_eq!(
            model.export().window,
            window.into_iter().flatten().collect::<Vec<_>>()
        );
    }

    #[test]
    fn late_varying_features_keep_prior_rows_in_their_original_bucket() {
        let mut model = CellNeighborhoodDetector::new(2, 0.25, 5, 1, 1, 0.).unwrap();
        let initial = [7.; 8];
        for _ in 0..5 {
            model.learn(&initial).unwrap();
        }
        let mut point = initial;
        for feature in [7, 4, 6, 3] {
            point[feature] = -1.;
            assert_eq!(model.score(&point).unwrap(), 1.);
            model.learn(&point).unwrap();
            assert_eq!(model.score(&point).unwrap(), 0.5);
        }
        assert!(model.axes.iter().map(|&(i, _)| i).eq([7, 4, 6]));
        assert_eq!(model.score(&initial).unwrap(), 0.5);
        model.reset();
        model.learn(&[0.]).unwrap();
    }

    #[test]
    fn saturated_cells_are_counted_once() {
        let mut model = CellNeighborhoodDetector::new(2, 1.0, 8, 1, 1, 0.0).unwrap();
        for v in [f64::MIN, 0.0, 3.0, 6.0, f64::MAX] {
            model.learn(&[v]).unwrap();
        }
        for v in [f64::MIN, f64::MAX] {
            assert_eq!(model.score(&[v]).unwrap(), 0.5);
        }
    }

    #[test]
    fn small_radius_and_subnormal_and_large_offset() {
        // A squared difference can round to zero even across many radii.
        let mut small = CellNeighborhoodDetector::new(2, 1e-320, 5, 1, 1, 0.0).unwrap();
        for v in [-1e-162, 1.0, 2.0, 3.0] {
            small.learn(&[v]).unwrap();
        }
        assert_eq!(small.score(&[0.0]).unwrap(), 0.5);
        assert_eq!(small.score(&[1.0]).unwrap(), 0.5);

        // Subnormal squared distance rounding.
        let mut sub = CellNeighborhoodDetector::new(2, 1e-200, 5, 1, 1, f64::from_bits(1)).unwrap();
        for v in [2.5e-162, 1.0, 2.0] {
            sub.learn(&[v]).unwrap();
        }
        assert_eq!(sub.score(&[0.0]).unwrap(), 0.5);

        // Large offset 1e16.
        let eps = next_up_f64(3.51);
        let mut far = CellNeighborhoodDetector::new(2, 0.7, 5, 1, 1, eps).unwrap();
        let offset = 1e16;
        for v in [offset, offset + 100.0, offset + 200.0] {
            far.learn(&[v]).unwrap();
        }
        assert_eq!(far.score(&[offset + 2.0]).unwrap(), 0.5);
    }

    #[test]
    fn adjacent_cells_follow_the_window() {
        let mut model = CellNeighborhoodDetector::new(4, 1.0, 25, 1, 1, 0.0).unwrap();
        for x in 0..5 {
            model.learn(&[f64::from(x)]).unwrap();
        }
        assert_eq!(model.score(&[0.0]).unwrap(), 0.5);
        assert_eq!(model.score(&[-1.0]).unwrap(), 0.75);

        model.reset();
        for x in 0..5 {
            for y in 0..5 {
                model.learn(&[f64::from(x), f64::from(y)]).unwrap();
            }
        }
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.25);
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.25);
        model.learn(&[4.0, 4.0]).unwrap();
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.5);
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(19);
        let mut original = CellNeighborhoodDetector::new(4, 1.0, 16, 2, 2, 1e-9).unwrap();
        for _ in 0..30 {
            let p = [rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)];
            original.learn(&p).unwrap();
        }
        let snapshot = original.export();
        let mut restored = CellNeighborhoodDetector::new(4, 1.0, 16, 2, 2, 1e-9).unwrap();
        restored.import(&snapshot).unwrap();

        for _ in 0..25 {
            let p = [rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)];
            assert_eq!(original.score(&p).unwrap(), restored.score(&p).unwrap());
            original.learn(&p).unwrap();
            restored.learn(&p).unwrap();
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut det = CellNeighborhoodDetector::new(2, 1.0, 4, 1, 1, 1e-9).unwrap();
        let bad = NetsState {
            dim: Some(2),
            samples_seen: 10,
            window: vec![0.0; 10], // 5 rows > window_size 4
        };
        assert!(det.import(&bad).is_err());
        assert_eq!(det.n_samples_seen(), 0);
    }
}
