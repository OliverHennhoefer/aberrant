//! Adaptive one-class SVM. Raw support vectors stay portable. Their
//! coordinates change every time a new sample updates the running moments.

use crate::reduction::map_sum;
use crate::stats::median;

/// Population scale with the model's unit scale for constant coordinates.
#[must_use]
pub fn scales(m2: &[f64], count: f64) -> Vec<f64> {
    m2.iter()
        .map(|&v| {
            let scale = (v / count).sqrt();
            if count > 1.0 && scale > 0.0 {
                scale
            } else {
                1.0
            }
        })
        .collect()
}

/// Apply Welford's update and return scales in the updated coordinates.
///
/// # Errors
/// A sample must have the same dimension as both moment vectors.
pub fn update_moments(
    x: &[f64],
    mean: &mut [f64],
    m2: &mut [f64],
    count: f64,
) -> Result<Vec<f64>, &'static str> {
    if mean.len() != x.len() || m2.len() != x.len() || count < 1.0 {
        return Err("invalid feature statistics");
    }
    for ((&value, center), s) in x.iter().zip(mean).zip(m2.iter_mut()) {
        let delta = value - *center;
        *center += delta / count;
        *s += delta * (value - *center);
    }
    Ok(scales(m2, count))
}

/// Change coordinates for a row-major matrix, including a single row.
///
/// # Errors
/// The row width must be positive and match both moment vectors.
pub fn standardize(data: &mut [f64], mean: &[f64], std: &[f64]) -> Result<(), &'static str> {
    if mean.is_empty() || mean.len() != std.len() || data.len() % mean.len() != 0 {
        return Err("invalid feature dimensions");
    }
    for row in data.chunks_exact_mut(mean.len()) {
        for ((value, &center), &scale) in row.iter_mut().zip(mean).zip(std) {
            *value = (*value - center) / scale;
        }
    }
    Ok(())
}

/// Subtract standardized support coordinates from a standardized query.
/// Do not simplify this to `(x - y) / std`. The earlier rounding matters
/// when a decision approaches the support-vector insertion threshold.
///
/// # Errors
/// Every row must match the query and moment vectors.
pub fn differences(
    data: &mut [f64],
    mut query: Vec<f64>,
    mean: &[f64],
    std: &[f64],
) -> Result<(), &'static str> {
    if query.len() != mean.len() {
        return Err("invalid query width");
    }
    standardize(&mut query, mean, std)?;
    if data.len() % mean.len() != 0 {
        return Err("invalid feature dimensions");
    }
    for row in data.chunks_exact_mut(mean.len()) {
        for (((v, &q), &center), &scale) in row.iter_mut().zip(&query).zip(mean).zip(std) {
            *v = q - (*v - center) / scale;
        }
    }
    Ok(())
}

/// Standardize support vectors and compute their squared norms with the
/// pairwise reduction used by `numpy.sum(axis=1)`.
///
/// # Errors
/// The row width must match the moment vectors.
pub fn support_norms(
    data: &mut [f64],
    mean: &[f64],
    std: &[f64],
    block: usize,
) -> Result<Vec<f64>, &'static str> {
    standardize(data, mean, std)?;
    Ok(data
        .chunks_exact(mean.len())
        .map(|row| map_sum(row, block, |x| x * x))
        .collect())
}

/// Subtract twice the Gram products from the sum of each vector pair's
/// squared norms. Negative round-off at the diagonal is clamped to zero.
///
/// # Errors
/// Products must be square with the given number of rows.
pub fn kernel_exponents(
    products: &mut [f64],
    norms: &[f64],
    gamma: f64,
) -> Result<(), &'static str> {
    if norms.is_empty() || norms.len().checked_mul(norms.len()) != Some(products.len()) {
        return Err("invalid kernel dimensions");
    }
    for (row, &left) in products.chunks_exact_mut(norms.len()).zip(norms) {
        for (v, &right) in row.iter_mut().zip(norms) {
            let d = left + right - *v;
            *v = -gamma * if d < 0.0 { 0.0 } else { d };
        }
    }
    Ok(())
}

/// Gamma estimation pairs each standardized sample with up to the next
/// nine. Generate only this band, in upper-triangle order.
///
/// # Errors
/// Samples must have the width of the moment vectors. The complete band
/// must fit in one allocation.
pub fn near_pairs(
    samples: &mut [f64],
    mean: &[f64],
    std: &[f64],
) -> Result<Vec<f64>, &'static str> {
    const NEIGHBORS: usize = 9;
    standardize(samples, mean, std)?;
    let width = mean.len();
    let mut rows = samples.chunks_exact(width);
    let pairs = (1..=NEIGHBORS)
        .map(|lag| rows.len().saturating_sub(lag))
        .sum::<usize>();
    let mut output = Vec::new();
    output
        .try_reserve_exact(pairs.saturating_mul(width))
        .map_err(|_| "too many sample pairs")?;
    while let Some(row) = rows.next() {
        for other in rows.clone().take(NEIGHBORS) {
            output.extend(row.iter().zip(other).map(|(&x, &y)| x - y));
        }
    }
    Ok(output)
}

/// Partition decision values in place to compute rho, propagating NaN like `np.median`.
#[must_use]
pub fn rho(values: &mut [f64]) -> Option<f64> {
    if values.iter().any(|v| v.is_nan()) {
        return Some(f64::NAN);
    }
    // On short inputs sorting costs less than selecting and rescanning.
    let n = values.len();
    if n <= 16 {
        values.sort_unstable_by(f64::total_cmp);
        return median(values);
    }
    let (left, high, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        return Some(*high);
    }
    // The lower middle value is the maximum of the lower partition.
    let low = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    median(&[low, *high])
}

/// The oldest, least influential vector according to the heuristic.
/// The first maximum wins a tie, as with `np.argmax`.
///
/// # Errors
/// Expect nonempty, equally long alpha and age vectors.
pub fn eviction(alpha: &[f64], ages: &[f64]) -> Result<usize, &'static str> {
    if alpha.is_empty() || alpha.len() != ages.len() {
        return Err("invalid support vectors");
    }
    let max_alpha = alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 1e-8;
    let max_age = ages.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 1e-8;
    let mut best = f64::NEG_INFINITY;
    let mut index = 0;
    for (i, (&a, &age)) in alpha.iter().zip(ages).enumerate() {
        let score = 0.4 * (1.0 - a / max_alpha) + 0.6 * (age / max_age);
        if score.is_nan() {
            return Ok(i);
        }
        if score > best {
            best = score;
            index = i;
        }
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_band_keeps_upper_triangle_order() {
        let mut data: Vec<_> = (0..11).map(f64::from).collect();
        let pairs = near_pairs(&mut data, &[0.0], &[1.0]).unwrap();
        assert_eq!(pairs.len(), 54);
        assert_eq!(&pairs[7..11], &[-8.0, -9.0, -1.0, -2.0]);
    }

    #[test]
    fn gamma_band_handles_short_and_multicolumn_samples() {
        for n in 0..=50 {
            let mut rows: Vec<_> = (0..n * 2).map(f64::from).collect();
            let pairs = near_pairs(&mut rows, &[1., 2.], &[2., 4.]).unwrap();
            let mut expected = Vec::new();
            for i in 0..n {
                for j in i + 1..n.min(i + 10) {
                    let delta = f64::from(i - j);
                    expected.extend([delta, delta * 0.5]);
                }
            }
            assert_eq!(pairs, expected);
        }
    }

    #[test]
    fn tied_scores_evict_first_maximum() {
        assert_eq!(eviction(&[1., 2., 1.], &[3., 2., 3.]), Ok(0));
        assert!(eviction(&[1.], &[]).is_err());
    }

    #[test]
    fn median_keeps_ties_signed_zeros_and_nonfinite_results() {
        assert_eq!(rho(&mut []), None);
        assert_eq!(rho(&mut [3., 1., 3., -2., 5.]), Some(3.));
        assert_eq!(rho(&mut [5., -4., 1., -3.]), Some(-1.));
        assert!(rho(&mut [1., -0., -0., -1.]).unwrap().is_sign_negative());
        assert_eq!(rho(&mut [f64::MAX; 2]), Some(f64::INFINITY));
        assert!(rho(&mut [1., f64::NAN, 2.]).unwrap().is_nan());
    }

    #[test]
    fn selected_medians_match_sorted_values() {
        let pattern = [
            -0.,
            0.,
            1.,
            -2.,
            -0.,
            0.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.,
        ];
        for n in 17..=128 {
            let mut values: Vec<_> = pattern.into_iter().cycle().take(n).collect();
            let selected = rho(&mut values).unwrap();
            values.sort_unstable_by(f64::total_cmp);
            assert_eq!(selected.to_bits(), median(&values).unwrap().to_bits());
        }
        assert!(rho(&mut [-0.; 32]).unwrap().is_sign_negative());
        assert_eq!(rho(&mut [f64::MAX; 32]), Some(f64::INFINITY));
    }

    #[test]
    fn moments_and_distances() {
        let (mut center, mut m2) = ([0.; 2], [0.; 2]);
        update_moments(&[2., 1.], &mut center, &mut m2, 1.).unwrap();
        let std = update_moments(&[6., 1.], &mut center, &mut m2, 2.).unwrap();
        assert_eq!(std, vec![2., 1.]);
        let mut data = [2., 1., 6., 1.];
        assert_eq!(
            support_norms(&mut data, &center, &std, 0).unwrap(),
            vec![1., 1.]
        );
        let mut products = vec![2.1, -2., -2., 2.];
        kernel_exponents(&mut products, &[1., 1.], 0.5).unwrap();
        assert_eq!(products, vec![0., -2., -2., 0.]);
        assert!(support_norms(&mut data, &center, &[1.], 0).is_err());
    }
}
