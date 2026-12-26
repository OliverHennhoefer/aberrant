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

use crate::distance::array_sum;
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Numerically exact summation of finite inputs, rounded once as in
/// `math.fsum`. Return `None` for infinities and intermediate overflow so
/// callers can apply the reference's exception and nonfinite semantics.
pub fn precise_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut partials = Vec::<f64>::new();
    for mut x in values {
        let mut used = 0;
        for i in 0..partials.len() {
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
        partials.truncate(used);
        if x != 0.0 {
            partials.push(x);
        }
    }
    let mut total = partials.pop().unwrap_or(0.0);
    while let Some(part) = partials.pop() {
        let hi = total + part;
        let lo = part - (hi - total);
        total = hi;
        if lo != 0.0 {
            // At a half-ulp tie, remaining pieces on the same side change
            // the rounding direction. Test exactness by subtracting again.
            if partials
                .last()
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

/// Backing store for sliding ranks, deviations and calibrator quantiles.
#[derive(Clone, Debug)]
pub struct History {
    size: usize,
    lookback: usize,
    recent: VecDeque<f64>,
    ordered: Option<Vec<f64>>,
    scale: Option<f64>,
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
        })
    }

    /// Append, dropping the oldest live observation. Insert equal values
    /// on the right, matching `bisect.insort`.
    pub fn add(&mut self, value: f64) {
        if let Some(ordered) = &mut self.ordered {
            if ordered.len() == self.size {
                let old = self.recent[self.recent.len() - self.size];
                let index = ordered.partition_point(|&v| v < old);
                ordered.remove(index.min(ordered.len() - 1));
            }
            let i = ordered.partition_point(|&v| value.partial_cmp(&v) != Some(Ordering::Less));
            ordered.insert(i, value);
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
        let through = sorted.partition_point(|&v| x.partial_cmp(&v) != Some(Ordering::Less));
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
            let mut deviations: Vec<_> =
                self.ordered().iter().map(|&v| (v - center).abs()).collect();
            let mid = deviations.len() / 2;
            let even = deviations.len() % 2 == 0;
            let (left, high, _) = deviations.select_nth_unstable_by(mid, f64::total_cmp);
            let mad = if even {
                0.5 * (*high + left.iter().copied().reduce(f64::max)?)
            } else {
                *high
            };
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
            let squares: Vec<_> = values
                .iter()
                .map(|&x| (x - self.mean) * (x - self.mean))
                .collect();
            self.m2 = array_sum(&squares, block);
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
}
