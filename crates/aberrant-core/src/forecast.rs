//! Arithmetic shared by residual detectors, forecasting and calibration.

pub mod ensemble;
pub mod kalman;
pub mod recursive;
pub mod regression;
pub mod seasonal;
pub mod trees;

use crate::NumericError;

// Validate once before the first write. Iterator zip would otherwise
// accept a partial row when these kernels are called directly from Rust.
fn same_width<const N: usize>(row: &[f64], columns: [&[f64]; N]) -> Result<(), NumericError> {
    if columns.iter().any(|column| column.len() != row.len()) {
        return Err(NumericError::Invalid("incompatible array shapes"));
    }
    Ok(())
}

/// Symmetrize one square covariance matrix after its shape has been checked.
fn symmetrize(matrix: &mut [f64], d: usize) {
    for i in 0..d {
        for j in 0..=i {
            #[allow(
                clippy::manual_midpoint,
                reason = "NumPy adds before scaling, so overflow must reject the update"
            )]
            let value = (matrix[i * d + j] + matrix[j * d + i]) * 0.5;
            matrix[i * d + j] = value;
            matrix[j * d + i] = value;
        }
    }
}

/// Absolute or scale-normalized error and the corresponding signed residual.
#[must_use]
pub fn residual(value: f64, expected: f64, spread: Option<f64>) -> (f64, f64) {
    let signed = value - expected;
    let score = spread.map_or_else(|| signed.abs(), |s| signed.abs() / s);
    (score, signed)
}

/// Conformalized quantile regression score. A point between the bounds
/// can have a negative score. Keep the left term on ties.
#[must_use]
pub fn quantile_score(value: f64, low: f64, high: f64) -> f64 {
    let (a, b) = (low - value, value - high);
    if b > a { b } else { a }
}

/// Invert an absolute or scaled threshold.
#[must_use]
pub fn interval(mean: f64, spread: Option<f64>, threshold: f64) -> (f64, f64) {
    let mut width = if threshold < 0.0 { 0.0 } else { threshold };
    if let Some(scale) = spread {
        width *= scale;
    }
    (mean - width, mean + width)
}

/// Expand a quantile interval. Match the reference rounding when a
/// negative threshold reverses the endpoints.
#[must_use]
#[allow(
    clippy::manual_midpoint,
    reason = "match reference midpoint rounding and overflow"
)]
pub fn quantile_interval(low: f64, high: f64, threshold: f64) -> (f64, f64) {
    let (lo, hi) = (low - threshold, high + threshold);
    if lo > hi {
        let middle = (lo + hi) / 2.0;
        (middle, middle)
    } else {
        (lo, hi)
    }
}

/// Faded absolute error for each forecast whose target has just arrived.
/// The caller provides only the diagonal of the issued forecast history.
/// Missing origins leave those errors unchanged. A failure leaves the
/// published error history untouched.
///
/// # Errors
/// Inconsistent dimensions or intermediate overflow reject the update.
pub fn update_errors(
    mut mae: Vec<f64>,
    y: f64,
    predictions: &[Option<f64>],
    alpha: f64,
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, NumericError> {
    if predictions.len() > mae.len() || weights.is_some_and(|w| w.len() != predictions.len()) {
        return Err(NumericError::Invalid("invalid forecast error dimensions"));
    }
    for (i, (average, forecast)) in mae.iter_mut().zip(predictions).enumerate() {
        let Some(expected) = forecast else { continue };
        let error = add(y, -expected).map_err(NumericError::Overflow)?.abs();
        let weight = weights.map_or(alpha, |w| w[i].max(alpha));
        *average =
            add((1.0 - weight) * *average, weight * error).map_err(NumericError::Overflow)?;
    }
    Ok(mae)
}

// For two finite terms, correct rounding is one addition. math.fsum
// additionally turns exact cancellation (including signed zeros) into +0.
fn add(a: f64, b: f64) -> Result<f64, &'static str> {
    let value = a + b;
    if !value.is_finite() {
        return Err("Forecast arithmetic exceeds the float range");
    }
    Ok(if value == 0.0 { 0.0 } else { value })
}

/// Per-lead forecast spreads following a gap of `stale` missing events.
#[must_use]
pub fn scales(mae: &[f64], floor: f64, stale: usize) -> Vec<f64> {
    (0..mae.len())
        .map(|i| mae[i.saturating_add(stale).min(mae.len() - 1)].max(floor))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forecast_errors_skip_missing_origins_and_shift_after_gaps() {
        let mae =
            update_errors(vec![0., 2., 4.], 3., &[Some(1.), None, Some(3.)], 0.5, None).unwrap();
        assert_eq!(mae, [1., 2., 2.]);
        assert_eq!(scales(&mae, 0.5, usize::MAX), [2., 2., 2.]);
        assert!(update_errors(vec![0.], f64::MAX, &[Some(-f64::MAX)], 0.5, None).is_err());
    }
    #[test]
    fn signed_and_interval_semantics() {
        assert_eq!(residual(0., 2., Some(4.)), (0.5, -2.));
        assert_eq!(interval(2., Some(4.), 0.5), (0., 4.));
        assert_eq!(quantile_interval(-1., 3., -4.), (1., 1.));
        assert_eq!(quantile_score(1., -1., 3.).to_bits(), (-2.0_f64).to_bits());
    }
}
