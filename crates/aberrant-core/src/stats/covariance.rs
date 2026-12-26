//! Window centering for covariance, correlation and Mahalanobis distance.
//! The caller computes the final Gram matrix with the same BLAS as `NumPy`.

use crate::reduction::array_sum;

/// Two row-major paired windows, centered before and after the candidate.
/// The longer preview includes the oldest event even when the window is full.
///
/// # Errors
/// Both features must contain the same positive number of observations.
pub fn centered_preview(
    mut x: Vec<f64>,
    mut y: Vec<f64>,
    next: (f64, f64),
    block: usize,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let n = x.len();
    if n == 0 || y.len() != n {
        return Err("Both windows must have the same length.");
    }
    let mut before = Vec::with_capacity(n * 2);
    let mut after = Vec::with_capacity((n + 1) * 2);
    for (row, value) in [(&mut x, next.0), (&mut y, next.1)] {
        let mean = array_sum(row, block) / n as f64;
        before.extend(row.iter().map(|v| v - mean));
        row.push(value);
        let mean = array_sum(row, block) / (n + 1) as f64;
        after.extend(row.iter().map(|v| v - mean));
    }
    Ok((before, after))
}

/// Scale all coordinates relative to the first point and center the rows.
/// Return the multiplier, common range and scaled column means. Zero range
/// identifies a constant window, which uses an absolute covariance floor.
///
/// # Errors
/// Reject empty, partial or nonfinite rows.
pub fn center_window(
    points: &mut [f64],
    width: usize,
    block: usize,
) -> Result<(f64, f64, Vec<f64>), &'static str> {
    if width == 0
        || points.is_empty()
        || points.len() % width != 0
        || !points.iter().all(|v| v.is_finite())
    {
        return Err("invalid covariance window");
    }
    let n = points.len() / width;
    let origin = points[..width].to_vec();
    let mut factor = 1.0;
    let mut scale = 0.0_f64;
    for row in points.chunks_exact(width) {
        for (&v, &o) in row.iter().zip(&origin) {
            scale = scale.max((v - o).abs());
        }
    }
    if scale == 0.0 {
        return Ok((1.0, 0.0, origin));
    }
    if scale.is_infinite() {
        factor = 0.5;
        scale = 0.0;
        for row in points.chunks_exact(width) {
            for (&v, &o) in row.iter().zip(&origin) {
                scale = scale.max((v * factor - o * factor).abs());
            }
        }
    }
    let mut means = vec![0.0; width];
    for row in points.chunks_exact_mut(width) {
        for ((value, &o), mean) in row.iter_mut().zip(&origin).zip(&mut means) {
            *value = (*value * factor - o * factor) / scale;
            *mean += *value;
        }
    }
    // A one-column matrix is contiguous along the reduction axis.
    if width == 1 {
        means[0] = array_sum(points, block);
    }
    for m in &mut means {
        *m /= n as f64;
    }
    for row in points.chunks_exact_mut(width) {
        for (v, &mean) in row.iter_mut().zip(&means) {
            *v -= mean;
        }
    }
    Ok((factor, scale, means))
}

/// Center one query with the learned scale, avoiding overflow when two
/// large finite coordinates have opposite signs.
///
/// # Errors
/// Reject mismatched query, origin or mean dimensions.
pub fn query_difference(
    values: &mut [f64],
    origin: &[f64],
    factor: f64,
    scale: f64,
    means: &[f64],
) -> Result<(), &'static str> {
    if values.len() != origin.len() || values.len() != means.len() || scale <= 0.0 {
        return Err("incompatible Mahalanobis query");
    }
    for ((value, &first), &mean) in values.iter_mut().zip(origin).zip(means) {
        let offset = *value * factor - first * factor;
        let scaled = if offset.is_infinite() {
            *value * factor / scale - first * factor / scale
        } else {
            offset / scale
        };
        *value = scaled - mean;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extreme_values_are_scaled_before_subtraction() {
        let mut points = [f64::MAX, 2.0, -f64::MAX, 2.0, 0.0, 2.0];
        let (factor, scale, mean) = center_window(&mut points, 2, 0).unwrap();
        assert_eq!((factor, scale), (0.5, f64::MAX));
        assert_eq!(mean, vec![-0.5, 0.0]);
        assert_eq!(points.as_slice(), &[0.5, 0.0, -0.5, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn preview_centers_both_windows() {
        let (before, after) = centered_preview(vec![1., 2.], vec![8., 4.], (3., 0.), 0).unwrap();
        assert_eq!(before, vec![-0.5, 0.5, 2., -2.]);
        assert_eq!(after, vec![-1., 0., 1., 4., 0., -4.]);
    }
}
