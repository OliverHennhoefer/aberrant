//! Rolling peaks over a fixed threshold, with optional detrending.
//! The generalized Pareto root search shares the caller's logarithm.

use std::collections::VecDeque;

use super::precise_sum;
use crate::NumericError;
use crate::reduction::array_sum;

/// A checkpoint of scores, deviations and refit boundaries.
#[derive(Clone, Debug, Default)]
pub struct State {
    /// Deviations in arrival order.
    pub window: VecDeque<f64>,
    /// Deviations in increasing order.
    pub ordered: Vec<f64>,
    /// Last raw scores for detrending.
    pub recent: VecDeque<f64>,
    /// Threshold held until the next complete window.
    pub initial: Option<f64>,
    /// Events since the initial threshold was last recomputed.
    pub since: usize,
}

/// SPOT and detrended SPOT share the same bounded state.
#[derive(Clone, Debug)]
pub struct Peaks {
    state: State,
    size: usize,
    depth: usize,
    level: f64,
    min_scores: usize,
    min_excesses: usize,
}

impl Peaks {
    /// Construct a window with enough room above the threshold for a fit.
    ///
    /// # Errors
    /// Require positive capacity, a valid level and consistent fit boundaries.
    pub fn new(
        size: usize,
        depth: usize,
        level: f64,
        min_scores: usize,
        min_excesses: usize,
    ) -> Result<Self, &'static str> {
        if size == 0
            || !(0.0..=1.0).contains(&level)
            || min_excesses == 0
            || min_scores <= min_excesses
        {
            return Err("invalid tail window parameters");
        }
        Ok(Self {
            state: State::default(),
            size,
            depth,
            level,
            min_scores,
            min_excesses,
        })
    }

    /// Access the data copied into Python checkpoints.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Replace the window with the portable representation.
    ///
    /// # Errors
    /// Check the two orderings and every bound before replacing the state.
    pub fn restore(&mut self, state: State) -> Result<(), &'static str> {
        if state.window.len() > self.size
            || state.recent.len() > self.depth.max(1)
            || state.since >= self.size
            || state.window.len() != state.ordered.len()
            || state
                .window
                .iter()
                .chain(&state.recent)
                .any(|s| !s.is_finite())
            || state.initial.is_some_and(|s| !s.is_finite())
        {
            return Err("invalid SPOT checkpoint");
        }
        let mut values: Vec<_> = state.window.iter().copied().collect();
        values.sort_unstable_by(f64::total_cmp);
        if values != state.ordered {
            return Err("invalid sorted SPOT scores");
        }
        self.state = state;
        Ok(())
    }

    /// Before fitting, use the same conformal order statistic.
    ///
    /// # Errors
    /// Report arithmetic overflow in the moving mean.
    pub fn predict(&self, alpha: f64, tail: Option<f64>) -> Result<f64, NumericError> {
        let Some(base) = self.base()? else {
            return Ok(f64::INFINITY);
        };
        let threshold = tail.unwrap_or_else(|| {
            super::calibration::conformal_quantile(&self.state.ordered, 1. - alpha)
        });
        Ok(base + threshold)
    }

    fn base(&self) -> Result<Option<f64>, NumericError> {
        if self.depth == 0 {
            return Ok(Some(0.));
        }
        if self.state.recent.len() < self.depth {
            return Ok(None);
        }
        let total = precise_sum(self.state.recent.iter().copied())
            .ok_or(NumericError::Overflow("intermediate overflow in fsum"))?;
        Ok(Some(total / self.depth as f64))
    }

    /// Publish one score and flag entries, removals or threshold changes
    /// requiring a refit. Return `None` for a nonfinite deviation so Python
    /// can take its existing exceptional path without a double update.
    ///
    /// # Errors
    /// Report arithmetic overflow in the moving mean before changing state.
    pub fn push(&mut self, score: f64) -> Result<Option<bool>, NumericError> {
        let base = self.base()?;
        let difference = base.map(|mean| score - mean);
        if !score.is_finite() || difference.is_some_and(|v| !v.is_finite()) {
            return Ok(None);
        }
        let state = &mut self.state;
        if state.recent.len() == self.depth.max(1) {
            state.recent.pop_front();
        }
        state.recent.push_back(score);
        let Some(value) = difference else {
            return Ok(Some(false));
        };
        let mut changed = state.initial.is_none_or(|threshold| value > threshold);
        if state.window.len() == self.size {
            if let Some(leaving) = state.window.pop_front() {
                let index = state.ordered.partition_point(|&x| x < leaving);
                state.ordered.remove(index);
                changed |= state.initial.is_none_or(|threshold| leaving > threshold);
            }
        }
        state.window.push_back(value);
        let index = state.ordered.partition_point(|&x| x < value);
        state.ordered.insert(index, value);
        state.since += 1;
        if state.initial.is_none() || state.since >= self.size {
            let n = state.ordered.len();
            state.initial = (n >= self.min_scores).then(|| {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a fraction of the window, floored"
                )]
                let index = (self.level * n as f64) as usize;
                state.ordered[index.min(n - self.min_excesses - 1)]
            });
            state.since = 0;
            changed = true;
        }
        Ok(Some(changed))
    }

    /// Excesses strictly above the current threshold, in ascending order.
    /// Skip materializing them when the conformal fallback is known to apply.
    #[must_use]
    pub fn excesses(&self, alpha: f64) -> Option<(f64, usize, Vec<f64>)> {
        let threshold = self.state.initial?;
        let sorted = &self.state.ordered;
        let start = sorted.partition_point(|&x| x <= threshold);
        let n = sorted.len();
        if n - start < self.min_excesses
            || !alpha.is_finite()
            || alpha * n as f64 / (n - start) as f64 >= 1.
        {
            return None;
        }
        Some((
            threshold,
            n,
            sorted[start..].iter().map(|&x| x - threshold).collect(),
        ))
    }
}

/// Evaluate the two row means in Grimshaw's equation. The logarithm stays
/// with `NumPy` to match its platform-specific scalar and vector kernels.
///
/// # Errors
/// Require two equal-sized arrays of whole, nonempty rows.
pub fn grimshaw(
    mut shifted: Vec<f64>,
    logs: &[f64],
    width: usize,
    block: usize,
) -> Result<Vec<f64>, &'static str> {
    if width == 0 || shifted.len() != logs.len() || shifted.len() % width != 0 {
        return Err("invalid peak grid dimensions");
    }
    for value in &mut shifted {
        *value = 1. / *value;
    }
    Ok(shifted
        .chunks_exact(width)
        .zip(logs.chunks_exact(width))
        .map(|(reciprocals, log)| {
            let u = array_sum(reciprocals, block) / width as f64;
            let v = 1. + array_sum(log, block) / width as f64;
            u * v - 1.
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trend_and_eviction() {
        let mut state = Peaks::new(4, 2, 0.5, 4, 1).unwrap();
        for x in [1., 2., 3., 5., 8., 12.] {
            state.push(x).unwrap();
        }
        assert_eq!(state.state.ordered, [1.5, 2.5, 4., 5.5]);
        assert_eq!(state.excesses(0.1), Some((4., 4, vec![1.5])));
        assert_eq!(state.predict(0.25, Some(3.)).unwrap(), 13.);
        let saved = state.state().clone();
        state.push(13.).unwrap();
        state.restore(saved).unwrap();
        assert_eq!(state.state.window.len(), 4);
    }
    #[test]
    fn no_change_before_moving_mean_is_ready() {
        let mut state = Peaks::new(1, 1, 0.98, 50, 10).unwrap();
        assert_eq!(state.push(1.7e308), Ok(Some(false)));
        assert_eq!(state.push(-1.7e308), Ok(None));
        assert_eq!(state.state.recent.len(), 1);
    }
}
