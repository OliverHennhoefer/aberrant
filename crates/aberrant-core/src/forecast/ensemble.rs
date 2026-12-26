//! ML-Poly updates for a forecast ensemble. Each lead has independent
//! regrets. Missing members retain a place in the history with a NaN.

use crate::NumericError;
use crate::reduction::array_sum;

/// One row per lead, one column per member.
#[derive(Clone, Debug)]
pub struct Regrets {
    /// Faded linearized loss differences.
    pub total: Vec<f64>,
    /// Faded squared loss differences.
    pub squares: Vec<f64>,
    /// Number of members.
    pub width: usize,
}

impl Regrets {
    fn horizon(&self) -> Result<usize, &'static str> {
        if self.width < 2
            || self.total.is_empty()
            || self.total.len() % self.width != 0
            || self.total.len() != self.squares.len()
        {
            return Err("invalid forecast regret dimensions");
        }
        Ok(self.total.len() / self.width)
    }

    /// Update the leads whose forecasts are due for an observed target.
    /// The absolute-loss subgradient at equality is positive.
    ///
    /// # Errors
    /// Require one prediction per lead and member. Lead numbers start at one.
    pub fn learn(
        &mut self,
        leads: &[usize],
        combined: &[f64],
        members: &[f64],
        target: f64,
        forgetting: f64,
    ) -> Result<(), &'static str> {
        let horizon = self.horizon()?;
        if leads.len() != combined.len()
            || leads.len().checked_mul(self.width) != Some(members.len())
            || leads.iter().any(|&v| v == 0 || v > horizon)
        {
            return Err("incompatible forecast history");
        }
        for ((lead, &prediction), row) in leads
            .iter()
            .zip(combined)
            .zip(members.chunks_exact(self.width))
        {
            let offset = (lead - 1) * self.width;
            let sign = if prediction < target { -1. } else { 1. };
            for (j, &mean) in row.iter().enumerate() {
                let instant = if mean.is_nan() {
                    0.
                } else {
                    sign * (prediction - mean)
                };
                let k = offset + j;
                self.total[k] = forgetting * self.total[k] + instant;
                self.squares[k] = forgetting * self.squares[k] + instant * instant;
            }
        }
        Ok(())
    }

    /// Normalize positive regret over squared regret at each lead.
    ///
    /// # Errors
    /// Return an error if the accumulator shapes are incompatible.
    pub fn weights(&self, block: usize) -> Result<Vec<f64>, &'static str> {
        self.horizon()?;
        let mut weights: Vec<_> = self
            .total
            .iter()
            .zip(&self.squares)
            .map(|(&regret, &square)| {
                if square > 0. {
                    regret.max(0.) / square
                } else {
                    0.
                }
            })
            .collect();
        for row in weights.chunks_exact_mut(self.width) {
            let sum = array_sum(row, block);
            if sum > 0. {
                for weight in row {
                    *weight /= sum;
                }
            } else {
                row.fill(1. / self.width as f64);
            }
        }
        Ok(weights)
    }

    /// Combine member-major predictions with the weights for the current
    /// age. Retain the two normalizations of the reference implementation.
    ///
    /// # Errors
    /// Require the full member matrix with at least one member present, and
    /// finite combined forecasts.
    pub fn combine(
        &self,
        members: &[f64],
        stale: usize,
        block: usize,
    ) -> Result<Vec<f64>, NumericError> {
        let horizon = self.horizon().map_err(NumericError::Invalid)?;
        if members.len() != self.total.len() {
            return Err(NumericError::Invalid("invalid forecast dimensions"));
        }
        let available: Vec<_> = members
            .chunks_exact(horizon)
            .map(|row| !row[0].is_nan())
            .collect();
        let count = available.iter().filter(|&&flag| flag).count();
        if count == 0 {
            return Err(NumericError::Invalid("no available forecast"));
        }
        let weights = self.weights(block).map_err(NumericError::Invalid)?;
        let mut means = Vec::with_capacity(horizon);
        let mut row = vec![0.; self.width];
        for lead in 0..horizon {
            let offset = stale.saturating_add(lead).min(horizon - 1) * self.width;
            for (j, v) in row.iter_mut().enumerate() {
                *v = if available[j] {
                    weights[offset + j]
                } else {
                    0.
                };
            }
            let total = array_sum(&row, block);
            for (j, v) in row.iter_mut().enumerate() {
                if available[j] {
                    let weight = if total > 0. {
                        *v / total
                    } else {
                        1. / count as f64
                    };
                    *v = weight * members[j * horizon + lead];
                }
            }
            means.push(array_sum(&row, block));
        }
        if means.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::Overflow(
                "Forecast arithmetic exceeds the float range",
            ));
        }
        Ok(means)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn regret_and_missing_members() {
        let mut state = Regrets {
            total: vec![0.; 6],
            squares: vec![0.; 6],
            width: 3,
        };
        state
            .learn(&[1], &[3.], &[1., 5., f64::NAN], 3., 0.9)
            .unwrap();
        assert_eq!(state.total, [2., -2., 0., 0., 0., 0.]);
        assert_eq!(state.squares, [4., 4., 0., 0., 0., 0.]);
        let members = [1., 3., 5., 7., f64::NAN, f64::NAN];
        assert_eq!(state.combine(&members, 0, 0).unwrap(), [1., 5.]);
        assert_eq!(state.combine(&members, usize::MAX, 0).unwrap(), [3., 5.]);
        assert!(state.combine(&[f64::NAN; 6], 0, 0).is_err());
    }
    #[test]
    fn reject_invalid_dimensions_before_mutating() {
        let mut state = Regrets {
            total: vec![0.; 2],
            squares: vec![0.; 2],
            width: 2,
        };
        assert!(state.learn(&[1, 2], &[3., 4.], &[2.; 4], 1., 1.).is_err());
        assert_eq!(state.total, [0.; 2]);
        state.width = 0;
        assert!(state.weights(0).is_err());
    }
}
