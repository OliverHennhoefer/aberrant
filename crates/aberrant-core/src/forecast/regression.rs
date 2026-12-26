//! Coefficient updates shared by regressors and recursive forecasts.
//!
//! The caller keeps all dot products in the same BLAS implementation as
//! Python. In particular, the two stages of the Joseph update are separated
//! by one matrix-vector product.

/// Subtract the center and divide by the fixed warm-up spread.
pub fn standardize(values: &mut [f64], center: &[f64], spread: &[f64]) {
    for ((x, m), d) in values.iter_mut().zip(center).zip(spread) {
        *x = (*x - m) / d;
    }
}

/// First rank-one subtraction in a Joseph update.
///
/// # Errors
/// Return an error if the covariance matrix is not square or has the wrong size.
pub fn reduce(matrix: &mut [f64], gain: &[f64], projected: &[f64]) -> Result<(), &'static str> {
    let d = gain.len();
    if d == 0 || projected.len() != d || d.checked_mul(d) != Some(matrix.len()) {
        return Err("invalid RLS dimensions");
    }
    for (row, &k) in matrix.chunks_exact_mut(d).zip(gain) {
        for (element, &p) in row.iter_mut().zip(projected) {
            *element -= k * p;
        }
    }
    Ok(())
}

/// Complete the Joseph update, divide by the forgetting factor, then
/// symmetrize with the exact reference addition and scaling order.
///
/// # Errors
/// Return an error for inconsistent sizes.
pub fn finish(
    matrix: &mut [f64],
    reduced: &[f64],
    gain: &[f64],
    forgetting: f64,
) -> Result<(), &'static str> {
    let d = gain.len();
    if d == 0 || reduced.len() != d || d.checked_mul(d) != Some(matrix.len()) {
        return Err("invalid RLS dimensions");
    }
    for ((row, &r), &k) in matrix.chunks_exact_mut(d).zip(reduced).zip(gain) {
        for (element, &v) in row.iter_mut().zip(gain) {
            *element -= r * v;
            *element += (k * v) * forgetting;
            *element /= forgetting;
        }
    }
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
    Ok(())
}

/// Passive-aggressive II update including the intercept.
pub fn passive(
    weights: &mut [f64],
    design: &[f64],
    error: f64,
    norm_squared: f64,
    epsilon: f64,
    cap: f64,
) {
    let loss = (error.abs() - epsilon).max(0.0);
    let step = (loss / (norm_squared + 1.0 / (2.0 * cap))).copysign(error);
    for (w, x) in weights.iter_mut().zip(design) {
        *w += step * x;
    }
}

/// One adaptive Huber gradient step. The final parameter is the intercept
/// and is exempt from the squared-weight penalty.
pub fn sgd(
    weights: &mut [f64],
    squares: &mut [f64],
    design: &[f64],
    error: f64,
    rate: f64,
    huber: f64,
    l2: f64,
) {
    let slope = huber.min(error).max(-huber);
    let n = weights.len();
    for (i, ((w, s), &x)) in weights.iter_mut().zip(squares).zip(design).enumerate() {
        let mut gradient = slope * x;
        if i + 1 < n {
            gradient += l2 * *w;
        }
        *s += gradient * gradient;
        let step = rate / (if *s > 0.0 { *s } else { 1.0 }).sqrt();
        *w -= step * gradient;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joseph_update_restores_small_positive_term() {
        let mut matrix = [1e20];
        reduce(&mut matrix, &[1.], &[1e20]).unwrap();
        finish(&mut matrix, &[0.], &[1.], 1.).unwrap();
        assert_eq!(matrix, [1.]);
        assert!(finish(&mut matrix, &[1.], &[], 1.).is_err());
    }
    #[test]
    fn l2_does_not_change_intercept() {
        let mut w = [2., 4.];
        let mut s = [0., 0.];
        sgd(&mut w, &mut s, &[2., 1.], 0., 0.25, 1.35, 1.);
        assert_eq!(w, [1.75, 4.]);
        assert_eq!(s, [4., 0.]);
    }
}
