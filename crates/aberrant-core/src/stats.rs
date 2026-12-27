//! Shared statistics for detectors and stream processing.

#![allow(
    clippy::manual_midpoint,
    reason = "use the reference's order of operations, including overflow"
)]
pub mod bayes;
pub mod calibration;
pub mod covariance;
pub mod extreme;
pub mod tails;

use crate::reduction::{array_sum, map_sum};
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Numerically exact summation of finite inputs, rounded once as in
/// `math.fsum`. Return `None` for infinities and intermediate overflow so
/// callers can apply the reference's exception and nonfinite semantics.
pub fn precise_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    // Most expansions fit locally. Keep a growable fallback for terms
    // spanning many exponents, without assuming a fixed rounding bound.
    let mut local = [0.0_f64; 8];
    let mut overflow: Option<Vec<f64>> = None;
    let mut len = 0;
    for mut x in values {
        let partials = overflow.as_deref_mut().unwrap_or(&mut local);
        let mut used = 0;
        for i in 0..len {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[used] = lo;
                used += 1;
            }
            x = hi;
        }
        if !x.is_finite() {
            return None;
        }
        len = used;
        if x != 0.0 {
            if let Some(slot) = partials.get_mut(len) {
                *slot = x;
            } else {
                overflow.get_or_insert_with(|| local.to_vec()).push(x);
            }
            len += 1;
        }
    }
    let mut partials = overflow.as_deref().unwrap_or(&local)[..len].iter().rev();
    let mut total = partials.next().copied().unwrap_or(0.0);
    while let Some(&part) = partials.next() {
        let hi = total + part;
        let lo = part - (hi - total);
        total = hi;
        if lo != 0.0 {
            // At a half-ulp tie, remaining pieces on the same side change
            // the rounding direction. Test exactness by subtracting again.
            if partials
                .next()
                .is_some_and(|p| p.is_sign_positive() == lo.is_sign_positive())
            {
                let step = 2.0 * lo;
                let adjusted = total + step;
                if (adjusted - total).to_bits() == step.to_bits() {
                    total = adjusted;
                }
            }
            break;
        }
    }
    Some(total)
}

/// Median of a nonempty sorted slice.
#[must_use]
pub fn median(sorted: &[f64]) -> Option<f64> {
    let mid = sorted.len() / 2;
    match sorted.len() {
        0 => None,
        n if n % 2 == 1 => Some(sorted[mid]),
        _ => Some(0.5 * (sorted[mid - 1] + sorted[mid])),
    }
}

// Find the insertion point before changing the sorted window. A replacement
// moves only the values between the two positions, each by one slot.
fn insert_sorted<T: Copy>(
    row: &mut Vec<T>,
    value: T,
    expired: Option<usize>,
    before: impl Fn(&T) -> bool,
) {
    let at = row.partition_point(before);
    match expired {
        None => row.insert(at, value),
        Some(old) if old < at => {
            row.copy_within(old + 1..at, old);
            row[at - 1] = value;
        }
        Some(old) => {
            row.copy_within(at..old, at + 1);
            row[at] = value;
        }
    }
}

// The k closest values form a contiguous block in sorted order. Move
// right while the next value is closer than the left endpoint.
fn deviation(sorted: &[f64], center: f64, rank: usize) -> f64 {
    let mut lo = 0;
    let mut hi = sorted.len() - rank;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if center - sorted[mid] > sorted[mid + rank] - center {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let left = center - sorted[lo];
    let right = sorted[lo + rank - 1] - center;
    // Keep the first distance on a tie, including opposite signs of zero.
    if right > left { right } else { left }
}

/// Median absolute deviation in a nonempty sorted window. Sequence features
/// weight each endpoint before adding. `MovingMAD` follows the `NumPy` median
/// and adds the pair before dividing, which matters at the limits of f64.
pub(crate) fn median_deviation(
    sorted: &[f64],
    center: f64,
    average: impl FnOnce(f64, f64) -> f64,
) -> f64 {
    let mid = sorted.len() / 2;
    let high = deviation(sorted, center, mid + 1);
    if sorted.len() % 2 == 1 {
        high
    } else {
        average(deviation(sorted, center, mid), high)
    }
}

/// Backing store for sliding ranks, deviations and calibrator quantiles.
#[derive(Clone, Debug)]
pub struct History {
    size: usize,
    lookback: usize,
    recent: VecDeque<f64>,
    ordered: Option<Vec<f64>>,
    scale: Option<f64>,
    saw_nan: bool,
}

impl History {
    /// Keep a window of `size` and, if larger, `lookback` arrivals.
    ///
    /// # Errors
    /// The window must hold at least one observation.
    pub fn new(size: usize, lookback: usize, ordered: bool) -> Result<Self, &'static str> {
        if size == 0 {
            return Err("window_size must be positive");
        }
        Ok(Self {
            size,
            lookback: size.max(lookback),
            recent: VecDeque::new(),
            ordered: ordered.then(Vec::new),
            scale: None,
            saw_nan: false,
        })
    }

    /// Append, dropping the oldest live observation. Insert equal values
    /// on the right, matching `bisect.insort`.
    pub fn add(&mut self, value: f64) {
        if let Some(ordered) = &mut self.ordered {
            self.saw_nan |= value.is_nan();
            let expired = if ordered.len() == self.size {
                let old = self.recent[self.recent.len() - self.size];
                let index = ordered.partition_point(|&v| v < old).min(ordered.len() - 1);
                // With NaNs the insertion search depends on the exact slice
                // length. Follow Python's remove-then-bisect order in that case.
                if self.saw_nan {
                    ordered.remove(index);
                    None
                } else {
                    Some(index)
                }
            } else {
                None
            };
            insert_sorted(ordered, value, expired, |&v| {
                value.partial_cmp(&v) != Some(Ordering::Less)
            });
        }
        if self.recent.len() == self.lookback {
            self.recent.pop_front();
        }
        self.recent.push_back(value);
        self.scale = None;
    }

    /// Recent values in arrival order, including any extra lookback.
    #[must_use]
    pub fn recent(&self) -> &VecDeque<f64> {
        &self.recent
    }

    /// Ordered live window, empty when kept in arrival order only.
    #[must_use]
    pub fn ordered(&self) -> &[f64] {
        self.ordered.as_deref().unwrap_or_default()
    }

    /// Fraction smaller, counting ties at half weight.
    #[must_use]
    pub fn rank(&self, x: f64) -> Option<f64> {
        let sorted = self.ordered();
        if sorted.is_empty() {
            return None;
        }
        let below = sorted.partition_point(|&v| v < x);
        let through = if self.saw_nan || x.is_nan() || sorted.get(below) == Some(&x) {
            sorted.partition_point(|&v| x.partial_cmp(&v) != Some(Ordering::Less))
        } else {
            below
        };
        Some((below as f64 + through as f64) * 0.5 / sorted.len() as f64)
    }

    /// Signed population z-score for a score-ensemble member. Match
    /// Python exponentiation (libm `pow`) even when it differs from `x*x`.
    #[must_use]
    pub fn zscore(&self, score: f64) -> Option<f64> {
        let count = self.recent.len().min(self.size);
        if count == 0 {
            return None;
        }
        let values = self.recent.iter().skip(self.recent.len() - count).copied();
        let mean = precise_sum(values.clone())? / count as f64;
        let squares = values.map(|x| (x - mean).powf(std::hint::black_box(2.0)));
        let spread = (precise_sum(squares)? / count as f64).sqrt();
        Some(if spread > 0.0 {
            (score - mean) / spread
        } else {
            0.0
        })
    }

    /// Absolute deviation from the median, divided by the scaled median
    /// absolute deviation. Cache the denominator across repeated scores.
    pub fn mad_score(&mut self, x: f64, floor: f64) -> Option<f64> {
        let center = median(self.ordered())?;
        let scale = if let Some(scale) = self.scale {
            scale
        } else {
            let mad = median_deviation(self.ordered(), center, |lo, hi| 0.5 * (hi + lo)).abs();
            let scale = 1.482_602_218_505_602 * mad;
            self.scale = Some(scale);
            scale
        };
        Some((x - center).abs() / scale.max(floor))
    }
}

/// Incremental population moments, periodically recomputed to bound drift.
#[derive(Clone, Debug)]
pub struct RollingMoments {
    size: usize,
    values: VecDeque<f64>,
    mean: f64,
    m2: f64,
    updates: usize,
}

impl RollingMoments {
    /// Start empty with the given window size.
    ///
    /// # Errors
    /// At least two observations must fit in the window.
    pub fn new(size: usize) -> Result<Self, &'static str> {
        if size < 2 {
            return Err("window_size must be at least two");
        }
        Ok(Self {
            size,
            values: VecDeque::new(),
            mean: 0.0,
            m2: 0.0,
            updates: 0,
        })
    }

    /// Update the variance with eviction before insertion.
    pub fn add(&mut self, value: f64, block: usize) {
        let leaving = if self.values.len() == self.size {
            self.values.pop_front()
        } else {
            None
        };
        self.values.push_back(value);
        self.updates += 1;
        if self.updates == self.size {
            let values = self.values.make_contiguous();
            self.mean = array_sum(values, block) / values.len() as f64;
            self.m2 = map_sum(values, block, |x| {
                let delta = x - self.mean;
                delta * delta
            });
            self.updates = 0;
            return;
        }
        if let Some(old) = leaving {
            let delta = old - self.mean;
            self.mean -= delta / (self.values.len() - 1) as f64;
            self.m2 -= delta * (old - self.mean);
        }
        let delta = value - self.mean;
        self.mean += delta / self.values.len() as f64;
        self.m2 += delta * (value - self.mean);
    }

    /// Absolute z-score with a positive standard deviation floor.
    #[must_use]
    pub fn score(&self, x: f64, floor: f64) -> f64 {
        // Comparisons, rather than f64::max, preserve a NaN after overflow.
        let variance = if self.m2 < 0.0 {
            0.0
        } else {
            self.m2 / self.values.len() as f64
        };
        let std = variance.sqrt();
        (x - self.mean).abs() / if std < floor { floor } else { std }
    }

    /// Current observations from oldest to newest.
    #[must_use]
    pub fn values(&self) -> &VecDeque<f64> {
        &self.values
    }

    /// The mean, centered sum of squares and number of updates since refresh.
    #[must_use]
    pub fn moments(&self) -> (f64, f64, usize) {
        (self.mean, self.m2, self.updates)
    }

    /// Restore the exact incremental state without replay or recomputation.
    ///
    /// # Errors
    /// Reject a window or refresh counter larger than the configuration.
    pub fn restore(
        &mut self,
        values: Vec<f64>,
        mean: f64,
        m2: f64,
        updates: usize,
    ) -> Result<(), &'static str> {
        if values.len() > self.size || updates >= self.size || updates > values.len() {
            return Err("invalid moving moments");
        }
        self.values = values.into();
        self.mean = mean;
        self.m2 = m2;
        self.updates = updates;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_sum_keeps_small_terms_and_rounds_ties() {
        assert_eq!(precise_sum([1e100, 1.0, -1e100]), Some(1.0));
        assert_eq!(
            precise_sum([1e16, 1.0, 1e-16]),
            Some(10_000_000_000_000_002.0)
        );
        assert_eq!(precise_sum([f64::MAX, f64::MAX]), None);
        // Keep 37 non-overlapping terms, then cancel all but the smallest.
        let terms: Vec<_> = (-18..=18).map(|i| 2_f64.powi(i * 55)).collect();
        let cancel = terms[1..].iter().rev().map(|x| -x);
        assert_eq!(
            precise_sum(terms.iter().copied().chain(cancel)),
            Some(terms[0])
        );
    }

    #[test]
    fn deviation_ranks_match_sorted_distances() {
        let tiny = f64::from_bits(1);
        let zeros = [0., -0., -0., -0.];
        assert!(median_deviation(&zeros, -0., |a, b| 0.5 * a + 0.5 * b).is_sign_negative());
        for sorted in [
            &[-3., -2., -2., 1., 9.][..],
            &[-tiny, -0., 0., tiny],
            &[1., 1., 1., 1., 1., 2.],
            &[-f64::MAX, f64::MAX],
            &[f64::MAX, f64::MAX],
        ] {
            let center = median(sorted).unwrap();
            let mut expected: Vec<_> = sorted.iter().map(|x| (x - center).abs()).collect();
            expected.sort_by(f64::total_cmp);
            for (i, &distance) in expected.iter().enumerate() {
                assert_eq!(deviation(sorted, center, i + 1).abs(), distance);
            }
        }
    }

    #[test]
    fn ordered_window_evicts_ties_and_keeps_lookback() {
        let mut w = History::new(4, 5, true).unwrap();
        for x in [9., 2., 3., 1., 2., 2.] {
            w.add(x);
        }
        assert_eq!(w.ordered(), &[1., 2., 2., 3.]);
        assert_eq!(w.recent().len(), 5);
        assert_eq!(w.rank(2.), Some(0.5));
        assert_eq!(w.mad_score(3., 1.), Some(1.0));
    }

    #[test]
    fn nan_preserves_remove_then_bisect_order() {
        let mut w = History::new(3, 3, true).unwrap();
        for x in [1., 2., f64::NAN, 1.] {
            w.add(x);
        }
        let values = w.ordered();
        assert!(values[1].is_nan());
        assert_eq!([values[0], values[2]], [2., 1.]);
        assert_eq!(w.rank(1.), Some(0.5));
        assert_eq!(w.rank(f64::NAN), Some(0.5));
    }
}
