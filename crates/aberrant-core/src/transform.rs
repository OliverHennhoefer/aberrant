//! Online scaling and projection kernels.

/// Map one observation using previously learned extrema.
#[allow(clippy::float_cmp, reason = "a constant range has its own output")]
#[must_use]
pub fn min_max(value: f64, min: f64, max: f64, range: (f64, f64), clip: bool) -> f64 {
    let (left, right) = range;
    if min == max {
        return left;
    }
    let unit = (value - min) / (max - min);
    let scaled = unit * (right - left) + left;
    if !clip {
        scaled
    } else if scaled > left {
        if scaled < right { scaled } else { right }
    } else {
        left
    }
}

/// Welford's update for one feature, with optional squared deviations.
#[must_use]
pub fn moments(value: f64, old: f64, count: u64, squares: Option<f64>) -> (f64, Option<f64>) {
    let mean = old + (value - old) / count as f64;
    (mean, squares.map(|m2| m2 + (value - old) * (value - mean)))
}

/// Population scaling with Python float power rounding. Missing variance
/// denotes centering only. A negative moment requires Python complex power.
#[must_use]
pub fn standard(value: f64, mean: f64, variance: Option<f64>) -> Option<f64> {
    let Some(variance) = variance else {
        return Some(value - mean);
    };
    if variance < 0.0 {
        return None;
    }
    let deviation = variance.powf(std::hint::black_box(0.5));
    Some(if deviation == 0.0 {
        0.0
    } else {
        (value - mean) / deviation
    })
}

/// Linear interpolation at `(n-1)*p` with the nearer endpoint first.
/// Scale tiny gaps before interpolation so subnormal ties round only once.
#[allow(clippy::float_cmp, reason = "exact ties include both signs of zero")]
#[must_use]
pub fn quantile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() || !(0.0..=1.0).contains(&p) {
        return None;
    }
    let position = (sorted.len() - 1) as f64 * p;
    let index = position as usize;
    let part = position - index as f64;
    let mut lo = *sorted.get(index)?;
    if part == 0. {
        return Some(lo);
    }
    let mut hi = *sorted.get(index + 1)?;
    if lo == hi {
        return Some(lo);
    }
    let mut gap = hi - lo;
    if !gap.is_finite() {
        return Some((1.0 - part) * lo + part * hi);
    }
    let tiny =
        gap < f64::MIN_POSITIVE || (lo.abs() < f64::MIN_POSITIVE && hi.abs() < f64::MIN_POSITIVE);
    let scale = (1_u64 << 52) as f64;
    if tiny {
        lo *= scale;
        hi *= scale;
        gap = hi - lo;
    }
    let value = if part <= 0.5 {
        lo + part * gap
    } else {
        hi - (1. - part) * gap
    };
    Some(if tiny { value / scale } else { value })
}

/// Center and scale of a nonempty sorted feature window.
#[must_use]
pub fn robust(sorted: &[f64], fallback: f64) -> Option<(f64, f64)> {
    let center = quantile(sorted, 0.5)?;
    let spread = quantile(sorted, 0.75)? - quantile(sorted, 0.25)?;
    if !center.is_finite() || !spread.is_finite() {
        return None;
    }
    Some((center, if spread > 0.0 { spread } else { fallback }))
}

/// Form the symmetric diagonal plus rank-one update for incremental PCA.
/// An appended residual expands the basis by one column for this update.
///
/// # Errors
/// Return an error for inconsistent dimensions or an oversized result.
pub fn rank_one(
    values: &[f64],
    mut projected: Vec<f64>,
    decay: f64,
    residual: Option<f64>,
) -> Result<Vec<f64>, &'static str> {
    if values.len() != projected.len() {
        return Err("incompatible projected dimensions");
    }
    if let Some(extra) = residual {
        projected.push(extra);
    }
    let width = projected.len();
    let mut output = Vec::new();
    output
        .try_reserve_exact(width.checked_mul(width).ok_or("matrix size overflow")?)
        .map_err(|_| "matrix size overflow")?;
    for (i, &x) in projected.iter().enumerate() {
        for (j, &y) in projected.iter().enumerate() {
            let diagonal = if i == j && i < values.len() {
                decay * values[i]
            } else {
                0.0
            };
            output.push(diagonal + x * y);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_interpolation_across_the_float_range() {
        let tiny = f64::from_bits(1);
        assert_eq!(quantile(&[-f64::MAX, f64::MAX], 0.5), Some(0.0));
        assert_eq!(quantile(&[tiny, 2. * tiny], 0.5), Some(2. * tiny));
        assert_eq!(quantile(&[], 0.5), None);
        assert_eq!(robust(&[1., 2., 3., 5.], 1.), Some((2.5, 1.75)));
    }
    #[test]
    fn rank_update_including_residual() {
        assert_eq!(
            rank_one(&[2.], vec![3.], 0.5, Some(4.)).unwrap(),
            [10., 12., 12., 16.]
        );
        assert!(rank_one(&[], vec![3.], 0.5, None).is_err());
    }
}
