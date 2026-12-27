//! Weighted leaf histograms for online tree regression.
//!
//! Candidate features appear in their sampled order and bins run from
//! left to right. Preserve both orders when breaking merit ties.

use crate::NumericError;

/// A bin update stages the moment and out-of-grid counters together.
///
/// # Errors
/// Return an error for inconsistent shapes, an undefined bin or overflow.
pub fn record(
    stats: &mut [f64],
    outside: &mut [f64],
    positions: (&[f64], &[f64], &[f64]),
    bins: usize,
    weight: f64,
    target: f64,
) -> Result<(), NumericError> {
    let (x, low, width) = positions;
    let rows = x.len();
    let stride = rows
        .checked_mul(bins)
        .ok_or(NumericError::Invalid("invalid histogram"))?;
    if rows == 0
        || bins < 2
        || [low.len(), width.len(), outside.len()] != [rows; 3]
        || stats.len() % stride != 0
        || !matches!(stats.len() / stride, 3 | 6)
    {
        return Err(NumericError::Invalid("invalid histogram"));
    }
    let mass = weight * target;
    let bins_f = bins as f64;
    for i in 0..rows {
        let v = x[i];
        let position = (v - low[i]) / width[i] * bins_f;
        if position.is_nan() {
            return Err(NumericError::Invalid("invalid bin position"));
        }
        if (position < 0. || position > bins_f) && !(outside[i] + weight).is_finite() {
            return Err(NumericError::Overflow(
                "Regression arithmetic exceeds the float range",
            ));
        }
        let bin = (position.floor() as usize).min(bins - 1);
        let increments = [
            weight,
            mass,
            mass * target,
            weight * v,
            weight * v * v,
            mass * v,
        ];
        for (plane, increment) in stats.chunks_exact(stride).zip(increments) {
            if !(plane[i * bins + bin] + increment).is_finite() {
                return Err(NumericError::Overflow(
                    "Regression arithmetic exceeds the float range",
                ));
            }
        }
    }
    for i in 0..rows {
        let v = x[i];
        let position = (v - low[i]) / width[i] * bins_f;
        if position < 0. || position > bins_f {
            outside[i] += weight;
        }
        let bin = (position.floor() as usize).min(bins - 1);
        let increments = [
            weight,
            mass,
            mass * target,
            weight * v,
            weight * v * v,
            mass * v,
        ];
        for (plane, increment) in stats.chunks_exact_mut(stride).zip(increments) {
            plane[i * bins + bin] += increment;
        }
    }
    Ok(())
}

fn remaining(s: &[f64; 6], linear: bool) -> f64 {
    let [n, sy, syy, sx, sxx, sxy] = *s;
    let mut error = syy - sy * sy / n;
    if linear {
        let spread = sxx - sx * sx / n;
        let covariance = sxy - sx * sy / n;
        if spread > 0.0 {
            error -= covariance * covariance / spread;
        }
    }
    if error < 0.0 { 0.0 } else { error }
}

/// Candidate covariate index, bin and child moments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    /// Row in the feature subset.
    pub row: usize,
    /// Last bin of the left child.
    pub bin: usize,
    /// Mass, weighted target sum and square sum in the left child.
    pub left: [f64; 3],
    /// Corresponding moments of the right child.
    pub right: [f64; 3],
}

/// Choose a threshold if the gain clears the bound or tie threshold.
/// Totals are supplied by the same axis-wise reduction as the reference.
/// Prefixes run left to right like `numpy.cumsum`.
///
/// # Errors
/// Reject inconsistent dimensions before reading any cells.
pub fn split(
    stats: &[f64],
    totals: &[f64],
    shape: (usize, usize, usize),
    total: f64,
    minimum: f64,
    epsilon: f64,
    tau: f64,
) -> Result<Option<Choice>, &'static str> {
    let (planes, rows, bins) = shape;
    if !matches!(planes, 3 | 6)
        || rows == 0
        || bins < 2
        || planes.checked_mul(rows) != Some(totals.len())
        || totals.len().checked_mul(bins) != Some(stats.len())
    {
        return Err("invalid histogram");
    }
    let linear = planes == 6;
    let mut choice = None;
    let (mut best, mut second) = (f64::NEG_INFINITY, 0.0_f64);
    for row in 0..rows {
        let mut parent = [0.; 6];
        for i in 0..planes {
            parent[i] = totals[i * rows + row];
        }
        let loss = remaining(&parent, linear);
        let mut left = [0.; 6];
        let mut right = [0.; 6];
        let mut row_best = f64::NEG_INFINITY;
        let mut candidate = None;
        for bin in 0..bins - 1 {
            for i in 0..planes {
                left[i] += stats[(i * rows + row) * bins + bin];
                right[i] = parent[i] - left[i];
            }
            if left[0] < minimum || right[0] < minimum {
                continue;
            }
            let gain = (loss - remaining(&left, linear) - remaining(&right, linear)) / total;
            if gain.is_nan() {
                return Ok(None);
            }
            if gain > row_best {
                row_best = gain;
                candidate = Some(Choice {
                    row,
                    bin,
                    left: [left[0], left[1], left[2]],
                    right: [right[0], right[1], right[2]],
                });
            }
        }
        // Only the best threshold of a different feature is a rival.
        if row_best > best {
            second = second.max(best);
            best = row_best;
            choice = candidate;
        } else {
            second = second.max(row_best);
        }
    }
    Ok(if best > 0. && (best - second > epsilon || epsilon < tau) {
        choice
    } else {
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_identical_features_need_the_tie_rule() {
        let mut stats = vec![0.; 12];
        let mut outside = [0.; 2];
        for target in [0., 1.] {
            record(
                &mut stats,
                &mut outside,
                (&[target; 2], &[0.; 2], &[1.; 2]),
                2,
                1.,
                target,
            )
            .unwrap();
        }
        let totals = [2., 2., 1., 1., 1., 1.];
        assert_eq!(
            split(&stats, &totals, (3, 2, 2), 0.5, 0.1, 0.01, 0.).unwrap(),
            None
        );
        let selected = split(&stats, &totals, (3, 2, 2), 0.5, 0.1, 0.01, 0.1)
            .unwrap()
            .unwrap();
        assert_eq!((selected.row, selected.bin), (0, 0));
        assert_eq!(selected.right, [1., 1., 1.]);
    }

    #[test]
    fn record_rejects_invalid_position_or_overflow_without_partial_mutation() {
        // Row 0 is valid and outside the grid; row 1 has a NaN bin position.
        let mut stats = vec![1.0; 12];
        let mut outside = [2.0, 3.0];
        let err = record(
            &mut stats,
            &mut outside,
            (&[-1.0, 0.0], &[0.0, 0.0], &[1.0, 0.0]),
            2,
            1.0,
            2.0,
        );
        assert_eq!(err, Err(NumericError::Invalid("invalid bin position")));
        assert_eq!(stats, vec![1.0; 12]);
        assert_eq!(outside, [2.0, 3.0]);

        // Row 0 is valid and outside the grid; row 1 overflows stats.
        let mut stats = vec![0.0; 12];
        stats[2] = f64::MAX; // plane 0, row 1, bin 0
        let mut outside = [2.0, 3.0];
        let before_stats = stats.clone();
        let err = record(
            &mut stats,
            &mut outside,
            (&[-1.0, 0.1], &[0.0, 0.0], &[1.0, 1.0]),
            2,
            f64::MAX,
            0.0,
        );
        assert!(matches!(err, Err(NumericError::Overflow(_))));
        assert_eq!(stats, before_stats);
        assert_eq!(outside, [2.0, 3.0]);

        // Row 0 is valid and outside the grid; row 1 overflows outside counter.
        let mut stats = vec![0.0; 12];
        let mut outside = [2.0, f64::MAX];
        let err = record(
            &mut stats,
            &mut outside,
            (&[-1.0, -1.0], &[0.0, 0.0], &[1.0, 1.0]),
            2,
            f64::MAX,
            0.0,
        );
        assert!(matches!(err, Err(NumericError::Overflow(_))));
        assert_eq!(stats, vec![0.0; 12]);
        assert_eq!(outside, [2.0, f64::MAX]);
    }
}
