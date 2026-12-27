//! Sliding score histories for online conformal calibration.

use super::History;

/// A conformal window with extra arrival history for adaptive methods.
/// Equal scores are inserted on the left *before* removing the expired
/// value. This order matters when zeroes of both signs are present.
#[derive(Clone, Debug)]
pub struct Calibration(History);

impl Calibration {
    /// Start an empty history.
    ///
    /// # Errors
    /// Require a nonzero window and room for one extra arrival.
    pub fn new(size: usize, lookback: usize) -> Result<Self, &'static str> {
        let capacity = size
            .max(lookback)
            .checked_add(1)
            .ok_or("lookback too large")?;
        History::new(size, capacity, true).map(Self)
    }

    /// Restore the exact ordering of equal values in a portable checkpoint.
    ///
    /// # Errors
    /// Reject a mismatched or unsorted calibration window.
    pub fn restore(&mut self, values: Vec<f64>, ordered: Vec<f64>) -> Result<(), &'static str> {
        if values.len() > self.0.lookback
            || ordered.len() != self.0.size.min(values.len())
            || !ordered.is_sorted()
            || ordered.iter().chain(&values).any(|s| !s.is_finite())
        {
            return Err("invalid calibration window");
        }
        let mut live = values[values.len() - ordered.len()..].to_vec();
        live.sort_unstable_by(f64::total_cmp);
        if live != ordered {
            return Err("calibration window disagrees with score history");
        }
        self.0.recent = values.into();
        self.0.ordered = Some(ordered);
        Ok(())
    }

    /// Insert a finite score and return the updated lifetime maximum.
    ///
    /// # Errors
    /// Reject non-finite scores before changing either history.
    pub fn push(&mut self, score: f64, maximum: f64) -> Result<f64, &'static str> {
        if !score.is_finite() {
            return Err("score must be finite");
        }
        let history = &mut self.0;
        if history.recent.len() == history.lookback {
            history.recent.pop_front();
        }
        history.recent.push_back(score);
        if let Some(window) = &mut history.ordered {
            let expired = if window.len() == history.size {
                let old = history.recent[history.recent.len() - history.size - 1];
                // On an exact tie the freshly inserted score would be removed.
                #[allow(
                    clippy::float_cmp,
                    reason = "exact equality includes both signed zeros"
                )]
                if old == score {
                    return Ok(maximum.max(score.abs()));
                }
                Some(window.partition_point(|&v| v < old))
            } else {
                None
            };
            super::insert_sorted(window, score, expired, |&v| v < score);
        }
        Ok(maximum.max(score.abs()))
    }

    /// Current sorted scores.
    #[must_use]
    pub fn ordered(&self) -> &[f64] {
        self.0.ordered()
    }

    /// Whether the calibration window has no scores.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ordered().is_empty()
    }

    /// Number of scores currently in the calibration window.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ordered().len()
    }

    /// Tail of the history in arrival order without allocating.
    pub fn recent_iter(&self, n: usize) -> impl ExactSizeIterator<Item = f64> + '_ {
        let values = self.0.recent();
        values.range(values.len().saturating_sub(n)..).copied()
    }

    /// Tail of the history in arrival order.
    #[must_use]
    pub fn recent(&self, n: usize) -> Vec<f64> {
        self.recent_iter(n).collect()
    }

    /// Either the spread or the maximum absolute score over the last n arrivals.
    #[must_use]
    pub fn range(&self, n: usize, spread: bool) -> f64 {
        let (low, high) = if n == self.0.size {
            let sorted = self.ordered();
            let Some(&v) = sorted.first() else { return 0. };
            (v, sorted[sorted.len() - 1])
        } else {
            let mut entries = self.0.recent().iter().rev().take(n);
            let Some(&v) = entries.next() else { return 0. };
            entries.fold((v, v), |(low, high), &x| (low.min(x), high.max(x)))
        };
        if spread {
            if high > low { high - low } else { 0. }
        } else {
            low.abs().max(high.abs())
        }
    }

    /// Adaptive miscoverage uses a left rank to retain all ties.
    #[must_use]
    pub fn beta(&self, score: f64) -> f64 {
        let ordered = self.ordered();
        1. - ordered.partition_point(|&v| v < score) as f64 / (ordered.len() + 1) as f64
    }

    /// Conformal order statistic with one extra place for an unseen score.
    #[must_use]
    pub fn quantile(&self, beta: f64) -> f64 {
        conformal_quantile(self.ordered(), beta)
    }
}

/// Conformal order statistic with one extra place for an unseen score.
#[must_use]
pub fn conformal_quantile(window: &[f64], beta: f64) -> f64 {
    if beta.is_nan() {
        return f64::NAN;
    }
    if beta <= 0. {
        return f64::NEG_INFINITY;
    }
    if window.is_empty() {
        return f64::INFINITY;
    }
    let rank = ((window.len() + 1) as f64 * beta - 1e-12).ceil();
    if rank > window.len() as f64 {
        return f64::INFINITY;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "order statistic bounded by the window"
    )]
    let index = (rank.max(1.) as usize) - 1;
    window[index]
}

/// A second window for methods that weight the scores by their age.
/// Slots wrap at the window boundary, so no lifetime counter is needed.
#[derive(Clone, Debug)]
pub struct Weighted {
    slots: Vec<f64>,
    sorted: Vec<(f64, usize)>,
    size: usize,
    next: usize,
}

impl Weighted {
    /// Start a bounded history for positive weights.
    ///
    /// # Errors
    /// Require at least one slot.
    pub fn new(size: usize) -> Result<Self, &'static str> {
        if size == 0 {
            return Err("window_size must be positive");
        }
        Ok(Self {
            slots: Vec::new(),
            sorted: Vec::new(),
            size,
            next: 0,
        })
    }

    /// Keep tied scores in reverse arrival order.
    ///
    /// # Errors
    /// Require a finite score so the sorted order is defined.
    pub fn push(&mut self, score: f64) -> Result<(), &'static str> {
        if !score.is_finite() {
            return Err("score must be finite");
        }
        let expired = if self.slots.len() == self.size {
            let old = std::mem::replace(&mut self.slots[self.next], score);
            // The outgoing score is the oldest among its ties.
            Some(self.sorted.partition_point(|&(x, _)| x <= old) - 1)
        } else {
            self.slots.push(score);
            None
        };
        super::insert_sorted(&mut self.sorted, (score, self.next), expired, |&(x, _)| {
            x < score
        });
        self.next = (self.next + 1) % self.size;
        Ok(())
    }

    /// Oldest to newest in the portable checkpoint.
    #[must_use]
    pub fn recent(&self) -> Vec<f64> {
        self.slots[self.next..]
            .iter()
            .chain(&self.slots[..self.next])
            .copied()
            .collect()
    }

    /// The score and its age, iterating in increasing score order.
    pub fn items(&self) -> impl Iterator<Item = (f64, usize)> + '_ {
        self.sorted.iter().map(|&(score, slot)| {
            let age = if slot < self.next {
                self.next - slot - 1
            } else {
                self.size - slot - 1 + self.next
            };
            (score, age)
        })
    }

    /// Geometrically or adaptively weighted conformal quantile, counting
    /// a test point of unit mass at positive infinity.
    ///
    /// # Errors
    /// Require a weight for every referenced age.
    pub fn quantile(&self, weights: &[f64], alpha: f64) -> Result<f64, &'static str> {
        if weights.len() < self.sorted.len() {
            return Err("missing age weights");
        }
        let mut total = 1.;
        for (_, age) in self.items() {
            total += weights[age];
        }
        let mut cumulative = 0.;
        for (score, age) in self.items() {
            cumulative += weights[age];
            if cumulative / total >= 1. - alpha {
                return Ok(score);
            }
        }
        Ok(f64::INFINITY)
    }
}

/// One SAOCP expert's prior, age, threshold, squared gradients and betting sums.
pub type Expert = (f64, f64, f64, f64, f64, f64);

fn weight((_, age, _, _, z, wz): Expert) -> f64 {
    if age == 0. { 0. } else { z / age * (1. + wz) }
}

fn average(experts: &[Expert]) -> f64 {
    let (mut prior_sum, mut weight_sum, mut num, mut fallback) = (0., 0., 0., 0.);
    for &expert in experts {
        let (prior, _, q, ..) = expert;
        let w = prior * weight(expert).max(0.);
        prior_sum += prior;
        weight_sum += w;
        num += w * q;
        fallback += prior * q;
    }
    if weight_sum > 0. {
        num / weight_sum
    } else {
        fallback / prior_sum
    }
}

/// Update the live experts after expiry and return the next combined threshold.
/// Python keeps the integer ages, start times and lifetimes in the checkpoint.
pub fn learn_experts(experts: &mut [Expert], score: f64, spread: f64, tau: f64, norm: f64) -> f64 {
    let loss = |q| {
        let d = score - q;
        if d >= 0. { tau * d } else { (tau - 1.) * d }
    };
    let baseline = loss(average(experts));
    for e in &mut *experts {
        let w = weight(*e);
        let (_, age, q, squares, z, wz) = e;
        let floor = if w > 0. { -1. } else { 0. };
        let gain = ((baseline - loss(*q)) / norm).max(floor).min(1.);
        *z += gain;
        *wz += gain * w;
        *age += 1.;
        let grad = if score > *q { -tau } else { 1. - tau };
        *squares += grad * grad;
        *q -= spread / squares.sqrt() * grad;
    }
    average(experts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn left_ties_and_longer_lookback() {
        let mut h = Calibration::new(2, 4).unwrap();
        h.push(0., 0.).unwrap();
        h.push(1., 0.).unwrap();
        h.push(-0., 1.).unwrap();
        assert_eq!(h.quantile(0.1).to_bits(), 0_f64.to_bits());
        assert_eq!(h.quantile(1.), f64::INFINITY);
        assert_eq!(h.beta(0.), 1.);
        assert_eq!(h.range(2, true), 1.);
        h.push(-3., 1.).unwrap();
        h.push(2., 3.).unwrap();
        assert_eq!(h.recent(3), [-0., -3., 2.]);
        assert_eq!(h.range(4, true), 5.);
        assert_eq!(h.range(0, false), 0.);
    }
    #[test]
    fn portable_state_checks_shape_and_contents() {
        let mut h = Calibration::new(1, 1).unwrap();
        assert!(h.restore(vec![1., 2.], vec![1.]).is_err());
        assert!(h.restore(vec![1., 2.], vec![2.]).is_ok());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(h.push(invalid, 2.).is_err());
            assert_eq!(h.recent(2), [1., 2.]);
            assert_eq!(h.ordered(), [2.]);
        }
        h.push(-1., 2.).unwrap();
        assert_eq!(h.ordered(), [-1.]);
    }

    #[test]
    fn weighted_wraparound_keeps_tie_order() {
        let mut h = Weighted::new(4).unwrap();
        for v in [2., 3., 1., 1., 2., 2., 3.] {
            h.push(v).unwrap();
        }
        assert_eq!(h.recent(), [1., 2., 2., 3.]);
        assert_eq!(
            h.items().collect::<Vec<_>>(),
            [(1., 3), (2., 1), (2., 2), (3., 0)]
        );
        assert_eq!(h.quantile(&[1.; 4], 0.5).unwrap(), 2.);
        assert!(h.quantile(&[1.; 3], 0.5).is_err());
        assert!(h.push(f64::NAN).is_err());
    }

    #[test]
    fn recent_iter_and_len_track_window() {
        let mut h = Calibration::new(2, 4).unwrap();
        assert!(h.is_empty());
        assert_eq!(h.len(), 0);
        assert_eq!(h.recent_iter(3).len(), 0);
        assert_eq!(h.recent_iter(3).collect::<Vec<_>>(), Vec::<f64>::new());
        for v in [1., 2., 3., 4., 5.] {
            h.push(v, v).unwrap();
        }
        assert!(!h.is_empty());
        assert_eq!(h.len(), 2);
        let tail = h.recent_iter(3);
        assert_eq!(tail.len(), 3);
        assert_eq!(tail.collect::<Vec<_>>(), [3., 4., 5.]);
        assert_eq!(h.recent_iter(0).collect::<Vec<_>>(), Vec::<f64>::new());
        assert_eq!(h.recent_iter(10).collect::<Vec<_>>(), [1., 2., 3., 4., 5.]);
    }
}
