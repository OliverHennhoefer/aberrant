//! MASS distance profiles for DAMP. The reference FFT stays in Python.
//! An ill-conditioned profile asks the caller for direct refinement.

use super::{array_sum, max_abs};
use crate::reduction::map_sum;

/// The centered series, reversed padded query, window and query deviations.
pub struct Mass {
    /// Centered history for the FFT.
    pub series: Vec<f64>,
    /// Centered, reversed query padded to the history length.
    pub query: Vec<f64>,
    /// One population deviation per candidate start.
    pub deviations: Vec<f64>,
    /// Population deviation of the centered query.
    pub query_std: f64,
}

fn subtract_mean(data: &mut [f64], block: usize) {
    let mean = array_sum(data, block) / data.len() as f64;
    for value in data {
        *value -= mean;
    }
}

/// Compute centered inputs and rolling deviations using the same sequential
/// prefix sums as `np.cumsum` and pairwise sums as `np.mean`. Returns `None`
/// when the direct, power-of-two-scaled path is required.
///
/// # Errors
/// The query must have at least two samples and fit inside the series.
pub fn prepare(
    mut series: Vec<f64>,
    mut query: Vec<f64>,
    eps: f64,
    block: usize,
) -> Result<Option<Mass>, &'static str> {
    let (n, m) = (series.len(), query.len());
    if m < 2 || n < m {
        return Err("invalid MASS window");
    }
    let magnitude = max_abs(&series).max(max_abs(&query));
    if magnitude > (f64::MAX / (4.0 * n as f64)).sqrt()
        || (magnitude > 0.0 && magnitude < f64::MIN_POSITIVE.sqrt())
    {
        return Ok(None);
    }
    subtract_mean(&mut query, block);
    // np.std centers the query a second time before squaring.
    let residual = array_sum(&query, block) / m as f64;
    let squares = map_sum(&query, block, |x| {
        let delta = x - residual;
        delta * delta
    });
    let query_std = (squares / m as f64).sqrt();
    if query_std <= eps {
        return Ok(None);
    }
    subtract_mean(&mut series, block);
    // Advance the two prefix sums m samples apart. Each sees the same
    // additions in the same order as cumsum, without storing n pairs.
    let (mut sum, mut energy) = (0.0, 0.0);
    let (mut prior, mut prior_energy) = (0.0, 0.0);
    let mut deviations = Vec::with_capacity(n - m + 1);
    for &value in &series[..m - 1] {
        sum += value;
        energy += value * value;
    }
    for (&value, &leaving) in series[m - 1..].iter().zip(&series) {
        sum += value;
        energy += value * value;
        let mean = (sum - prior) / m as f64;
        let variance = (energy - prior_energy) / m as f64 - mean * mean;
        let deviation = variance.max(0.0).sqrt();
        if deviation <= eps {
            return Ok(None);
        }
        deviations.push(deviation);
        prior += leaving;
        prior_energy += leaving * leaving;
    }
    query.reverse();
    query.resize(n, 0.0);
    Ok(Some(Mass {
        series,
        query,
        deviations,
        query_std,
    }))
}

/// Minimum distance from a valid convolution. Non-finite ratios require
/// direct refinement even when a previous value was already zero.
///
/// # Errors
/// Products and deviations must have one entry per candidate.
pub fn minimum(
    products: &[f64],
    deviations: &[f64],
    query_std: f64,
    length: usize,
) -> Result<Option<f64>, &'static str> {
    if products.is_empty() || products.len() != deviations.len() || length < 2 {
        return Err("invalid MASS products");
    }
    // Maximize the normalized product before computing the distance. Four
    // independent maxima let the compiler vectorize the divisions and checks.
    let mut peaks = [f64::NEG_INFINITY; 4];
    let mut dots = products.chunks_exact(peaks.len());
    let mut devs = deviations.chunks_exact(peaks.len());
    for (xs, ys) in dots.by_ref().zip(devs.by_ref()) {
        let ratios = [0, 1, 2, 3].map(|i| xs[i] / (ys[i] * query_std));
        if !ratios.into_iter().all(f64::is_finite) {
            return Ok(None);
        }
        for (best, ratio) in peaks.iter_mut().zip(ratios) {
            if ratio > *best {
                *best = ratio;
            }
        }
    }
    let mut best = peaks.into_iter().fold(f64::NEG_INFINITY, f64::max);
    for (&dot, &std) in dots.remainder().iter().zip(devs.remainder()) {
        let ratio = dot / (std * query_std);
        if !ratio.is_finite() {
            return Ok(None);
        }
        best = best.max(ratio);
    }
    Ok(Some((2.0 * (length as f64 - best)).max(0.0).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_deviations_use_sequential_prefixes() {
        let series = vec![0.2, 1.3, -0.7, 0.1, 0.3, -2.0, 0.5];
        for m in 2..=series.len() {
            let mass = prepare(series.clone(), series[..m].to_vec(), 0., 0)
                .unwrap()
                .unwrap();
            let mut sums = vec![(0., 0.)];
            for x in mass.series {
                let (s, e) = sums[sums.len() - 1];
                sums.push((s + x, e + x * x));
            }
            let expected: Vec<_> = sums
                .windows(m + 1)
                .map(|p| {
                    let mean = (p[m].0 - p[0].0) / m as f64;
                    ((p[m].1 - p[0].1) / m as f64 - mean * mean).sqrt()
                })
                .collect();
            assert_eq!(mass.deviations, expected);
        }
    }

    #[test]
    fn minimum_checks_every_ratio_even_after_finding_zero() {
        for i in 0..19 {
            let mut products = [1.; 19];
            products[i] = 3.;
            assert_eq!(minimum(&products, &[1.; 19], 1., 5), Ok(Some(2.)));
            products[0] = 5.;
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                products[i] = invalid;
                assert_eq!(minimum(&products, &[1.; 19], 1., 5), Ok(None));
            }
        }
    }

    #[test]
    fn mass_detects_unreliable_windows() {
        let x = vec![1., 2., 3., 4.];
        assert!(
            prepare(x.clone(), vec![1., 1.], 1e-12, 0)
                .unwrap()
                .is_none()
        );
        let mass = prepare(x, vec![2., 4.], 1e-12, 0).unwrap().unwrap();
        assert_eq!(mass.deviations, vec![0.5; 3]);
        assert_eq!(mass.query, vec![1., -1., 0., 0.]);
        assert_eq!(minimum(&[1., f64::NAN], &[0.5, 0.5], 1., 2), Ok(None));
        assert_eq!(minimum(&[1., -1.], &[0.5, 0.5], 1., 2), Ok(Some(0.)));
    }
}
