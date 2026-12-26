//! Pure transitions for scalar histories used by sequence transformers.
//! A failed transition leaves the caller's snapshot untouched.

#![allow(clippy::float_cmp, reason = "exact constant windows have zero spread")]

use crate::stats::precise_sum;

const MAD_SCALE: f64 = 1.4826;

/// Push a new observation, updating the sorted companion if present.
pub fn push(values: &mut Vec<f64>, sorted: Option<&mut Vec<f64>>, size: usize, value: f64) -> bool {
    if size == 0 || values.len() > size || !value.is_finite() {
        return false;
    }
    if let Some(ordered) = sorted {
        if ordered.len() != values.len() {
            return false;
        }
        if values.len() == size {
            let i = ordered.partition_point(|&v| v < values[0]);
            if ordered.get(i) != Some(&values[0]) {
                return false;
            }
            ordered.remove(i);
        }
        let i = ordered.partition_point(|&v| v <= value);
        ordered.insert(i, value);
    }
    if values.len() == size {
        values.remove(0);
    }
    values.push(value);
    true
}

/// All lagged values, repeating the oldest available value during warm-up.
#[must_use]
pub fn lagged(values: &[f64], lags: &[usize], cold: f64) -> Option<Vec<f64>> {
    if lags.contains(&0) {
        return None;
    }
    Some(
        lags.iter()
            .map(|&lag| {
                values
                    .get(values.len().saturating_sub(lag))
                    .copied()
                    .unwrap_or(cold)
            })
            .collect(),
    )
}

/// Difference or percent change before inserting the current value.
#[must_use]
pub fn difference(values: &[f64], value: f64, lag: usize, percent: bool) -> Option<f64> {
    if values.len() < lag {
        return Some(0.0);
    }
    let old = *values.first()?;
    if !percent {
        return Some(value - old);
    }
    (old != 0.).then(|| 100.0 * (value - old) / old.abs())
}

/// Smooth one value using a precomputed `2 / (span + 1)`.
#[must_use]
pub fn smooth(previous: Option<f64>, value: f64, alpha: f64) -> f64 {
    previous.map_or(value, |level| level + alpha * (value - level))
}

/// Output, location and spread at one seasonal position.
#[must_use]
pub fn seasonal(value: f64, level: f64, spread: f64, seen: u128, memory: u128) -> (f64, f64, f64) {
    if seen == 0 {
        return (0., value, 0.);
    }
    let output = value - level;
    let limit = if seen >= 5 && spread > 0.0 {
        4.0 * spread
    } else {
        f64::INFINITY
    };
    let diff = output.clamp(-limit, limit);
    let weight = 1.0 / seen.saturating_add(1).min(memory) as f64;
    (
        output,
        level + weight * diff,
        spread + weight * (diff.abs() - spread),
    )
}

// Unlike the robust scaler, sequence features interpolate by adding the
// weighted endpoints. Using their difference would change existing traces.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let pos = (sorted.len() - 1) as f64 * p;
    let i = pos as usize;
    let part = pos - i as f64;
    if part == 0. {
        sorted[i]
    } else {
        (1. - part) * sorted[i] + part * sorted[i + 1]
    }
}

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

fn mad(sorted: &[f64], center: f64) -> f64 {
    let middle = deviation(sorted, center, sorted.len() / 2 + 1);
    if sorted.len() % 2 == 1 {
        middle
    } else {
        0.5 * deviation(sorted, center, sorted.len() / 2) + 0.5 * middle
    }
}

/// Replace a spike by the window median when there is enough history.
#[must_use]
pub fn despike(sorted: &[f64], value: f64, threshold: f64) -> f64 {
    if sorted.len() < 3 {
        return value;
    }
    let center = quantile(sorted, 0.5);
    let spread = mad(sorted, center);
    if spread > 0.0 && (value - center).abs() > threshold * MAD_SCALE * spread {
        center
    } else {
        value
    }
}

fn deviations(values: &[f64]) -> Option<Vec<f64>> {
    let (lo, hi) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        });
    if lo == hi {
        return Some(vec![0.; values.len()]);
    }
    let start = if lo > 0. || hi < 0. { lo } else { 0.0 };
    let mut offsets: Vec<_> = values.iter().map(|v| v - start).collect();
    let mean = precise_sum(offsets.iter().copied())? / values.len() as f64;
    for x in &mut offsets {
        *x -= mean;
    }
    Some(offsets)
}

fn maximum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn squares(values: &[f64]) -> Option<f64> {
    precise_sum(values.iter().map(|v| v * v))
}

fn rms(values: &[f64], divisor: f64) -> Option<f64> {
    let scale = maximum(values);
    if scale == 0.0 {
        return Some(0.0);
    }
    let total = precise_sum(values.iter().map(|x| {
        let v = x / scale;
        v * v
    }))?;
    Some(scale * (total / divisor).sqrt())
}

fn moment(name: &str, values: &[f64]) -> Option<f64> {
    let n = values.len() as f64;
    let mut unit = deviations(values)?;
    let scale = maximum(&unit);
    if scale == 0. {
        return Some(0.0);
    }
    if !scale.is_finite() {
        return None;
    }
    for x in &mut unit {
        *x /= scale;
    }
    let second = squares(&unit)? / n;
    let score = match name {
        "zscore" => {
            let z = unit.last()? / (second * n / (n - 1.)).sqrt();
            let limit = (n - 1.) / n.sqrt();
            z.clamp(-limit, limit)
        }
        "skewness" => {
            let third = precise_sum(unit.into_iter().map(|v| v * v * v))? / n;
            let limit = (n - 2.) / (n - 1.).sqrt();
            (third / second.powf(std::hint::black_box(1.5))).clamp(-limit, limit)
        }
        _ => {
            let fourth = precise_sum(unit.into_iter().map(|v| {
                let square = v * v;
                square * square
            }))? / n;
            let high = (n - 5. + 1. / (n - 1.)).max(0.);
            (fourth / (second * second) - 3.).clamp(-2., high)
        }
    };
    Some(score)
}

/// Evaluate one of the public statistics in reference order. Return `None`
/// on invalid dimensions or overflow in a compensated sum.
#[must_use]
pub fn statistic(name: &str, values: &[f64], ordered: Option<&[f64]>, p: f64) -> Option<f64> {
    let size = values.len();
    let n = size as f64;
    let last = *values.last()?;
    if ordered.is_some_and(|s| s.len() != size) || !(0.0..=1.0).contains(&p) {
        return None;
    }
    let score = match name {
        "sum" => precise_sum(values.iter().copied())?,
        "mean" => precise_sum(values.iter().copied())? / n,
        "min" => ordered?[0],
        "max" => ordered?[size - 1],
        "range" => ordered?[size - 1] - ordered?[0],
        "median" => quantile(ordered?, 0.5),
        "quantile" => quantile(ordered?, p),
        "iqr" => quantile(ordered?, 0.75) - quantile(ordered?, 0.25),
        "mad" => mad(ordered?, quantile(ordered?, 0.5)),
        "rank" => {
            if size == 1 {
                return Some(0.5);
            }
            let below = ordered?.partition_point(|&v| v < last);
            let above = ordered?.partition_point(|&v| v <= last);
            (below as f64 + (above as f64 - below as f64 - 1.) / 2.) / (n - 1.)
        }
        "robust_zscore" => {
            let median = quantile(ordered?, 0.5);
            let mut spread = MAD_SCALE * mad(ordered?, median);
            if spread == 0. {
                let total = precise_sum(values.iter().map(|x| (x - median).abs()))?;
                spread = (std::f64::consts::PI / 2.).sqrt() * total / n;
            }
            if spread == 0. {
                0.
            } else {
                (last - median) / spread
            }
        }
        "std" => {
            if size < 2 {
                return Some(0.);
            }
            rms(&deviations(values)?, n - 1.)?
        }
        "rms" => rms(values, n)?.max(values.iter().fold(f64::INFINITY, |m, v| m.min(v.abs()))),
        "slope" => {
            if size < 2 {
                return Some(0.);
            }
            let center = (n - 1.) / 2.;
            // The denominator in the reference starts as an integer.
            let k = size as u128;
            let spread = k.checked_mul(k * k - 1)? as f64 / 12.;
            precise_sum(
                deviations(values)?
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (i as f64 - center) * x),
            )? / spread
        }
        "zscore" | "skewness" | "kurtosis" => moment(name, values)?,
        _ => return None,
    };
    score.is_finite().then_some(score)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_updates_include_ties() {
        let mut v = vec![];
        let mut sorted = vec![];
        for x in [9., 3., 1., 3.] {
            assert!(push(&mut v, Some(&mut sorted), 3, x));
        }
        assert_eq!(v, [3., 1., 3.]);
        assert_eq!(sorted, [1., 3., 3.]);
        assert_eq!(statistic("rank", &v, Some(&sorted), 0.5), Some(0.75));
        assert_eq!(statistic("mad", &v, Some(&sorted), 0.5), Some(0.));
    }
    #[test]
    fn median_deviation_keeps_the_first_zero() {
        let sorted = [-1., 0., -0.];
        assert!(!mad(&sorted, 0.).is_sign_negative());
    }

    #[test]
    fn sum_and_lag_contract() {
        assert_eq!(statistic("sum", &[1e200, 1., -1e200], None, 0.5), Some(1.));
        assert_eq!(
            lagged(&[1., 2., 3.], &[1, 2, 5], 4.),
            Some(vec![3., 2., 1.])
        );
        assert_eq!(difference(&[0.], 1., 1, true), None);
    }
}
