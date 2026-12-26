//! MASS distance profiles for DAMP. The reference FFT stays in Python.
//! An ill-conditioned profile asks the caller for direct refinement.

use super::{array_sum, max_abs};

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
    let squares: Vec<f64> = query
        .iter()
        .map(|&x| {
            let v = x - residual;
            v * v
        })
        .collect();
    let query_std = (array_sum(&squares, block) / m as f64).sqrt();
    if query_std <= eps {
        return Ok(None);
    }
    subtract_mean(&mut series, block);
    let mut prefix = Vec::with_capacity(n + 1);
    let (mut sum, mut energy) = (0.0, 0.0);
    prefix.push((sum, energy));
    let mut deviations = Vec::with_capacity(n - m + 1);
    for (i, &value) in series.iter().enumerate() {
        sum += value;
        energy += value * value;
        prefix.push((sum, energy));
        if i + 1 >= m {
            let (prior, squares) = prefix[i + 1 - m];
            let mean = (sum - prior) / m as f64;
            let variance = (energy - squares) / m as f64 - mean * mean;
            let deviation = variance.max(0.0).sqrt();
            if deviation <= eps {
                return Ok(None);
            }
            deviations.push(deviation);
        }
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
    let mut best = f64::INFINITY;
    for (&dot, &std) in products.iter().zip(deviations) {
        let normalized = dot / (std * query_std);
        if !normalized.is_finite() {
            return Ok(None);
        }
        best = best.min((2.0 * (length as f64 - normalized)).max(0.0));
    }
    Ok(Some(best.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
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
