//! Scalar innovations and directional derivatives in a Kalman filter.
//! Matrix products stay with the caller so the BLAS summation order is
//! identical in both implementations.

use crate::reduction::array_sum;

/// Log variance ratios and their faded squared gradients.
#[derive(Clone, Debug)]
pub struct Ratios {
    /// Log ratios, one per component group.
    pub logs: Vec<f64>,
    /// Second moments of their gradients.
    pub squares: Vec<f64>,
}

impl Ratios {
    /// Update the log ratios after a scored observation.
    ///
    /// # Errors
    /// Require one directional derivative per ratio.
    pub fn step(
        &mut self,
        derivatives: (&[f64], &[f64]),
        innovation: (f64, f64, f64),
        options: (f64, f64, f64, f64),
    ) -> Result<(), &'static str> {
        let (d_error, d_f) = derivatives;
        let (error, f, variance) = innovation;
        let (rate, fading, floor, ceiling) = options;
        let n = self.logs.len();
        if self.squares.len() != n
            || d_error.len() != n
            || d_f.len() != n
            || floor.is_nan()
            || ceiling.is_nan()
            || floor > ceiling
        {
            return Err("invalid Kalman ratio parameters");
        }
        if variance * f == 0.0 {
            return Err("float division by zero");
        }
        let fading_enabled = self.squares.iter().any(|&v| v != 0.);
        if fading_enabled
            && self
                .squares
                .iter()
                .any(|&old| !old.is_finite() || old < 0.0)
        {
            return Err("invalid squared gradient");
        }
        let standardized = error * error / (variance * f);
        for i in 0..n {
            let mut gradient = -0.5
                * (d_f[i] / f * (1. - standardized) + 2. * error * d_error[i] / (variance * f));
            let old = self.squares[i];
            let next = if fading_enabled {
                let bound = 10. * old.sqrt();
                gradient = gradient.clamp(-bound, bound);
                fading * old + (1. - fading) * (gradient * gradient)
            } else {
                gradient * gradient
            };
            let step = if next > 0. {
                gradient / next.sqrt()
            } else {
                0.
            };
            self.squares[i] = next;
            self.logs[i] = (self.logs[i] + rate * step).clamp(floor, ceiling);
        }
        Ok(())
    }
}

/// Tangents of the forecast state and covariance for each variance ratio.
#[derive(Clone, Debug)]
pub struct Tangents {
    /// Group-major state derivatives.
    pub state: Vec<f64>,
    /// Group-major covariance derivatives, each in row-major order.
    pub covariance: Vec<f64>,
}

impl Tangents {
    /// Apply derivatives of the innovation, its gain and its variance.
    /// The scalar `f²` uses Python's power rounding.
    ///
    /// # Errors
    /// Require consistent group and state dimensions.
    pub fn correct(
        &mut self,
        m: &[f64],
        derivatives: (&[f64], &[f64], &[f64]),
        innovation: (f64, f64, f64),
    ) -> Result<(), &'static str> {
        let (d_m, d_f, d_error) = derivatives;
        let (error, f, square) = innovation;
        let d = m.len();
        if d_f.len() != d_error.len()
            || d_f.len().checked_mul(d) != Some(d_m.len())
            || self.state.len() != d_m.len()
            || self.state.len().checked_mul(d) != Some(self.covariance.len())
        {
            return Err("invalid tangent dimensions");
        }
        for p in 0..d_f.len() {
            let row = p * d;
            let coefficient = d_f[p] / square;
            for i in 0..d {
                let index = row + i;
                let gain = m[i] / f;
                let d_gain = d_m[index] / f - d_f[p] * m[i] / square;
                self.state[index] = self.state[index] + d_gain * error + d_error[p] * gain;
                for j in 0..d {
                    let outer = d_m[index] * m[j] + d_m[row + j] * m[i];
                    let position = index * d + j;
                    self.covariance[position] =
                        self.covariance[position] - outer / f + coefficient * m[i] * m[j];
                }
            }
        }
        Ok(())
    }
}

/// Apply a rank-one innovation to a finite state and covariance estimate.
///
/// # Errors
/// Return an error for inconsistent dimensions.
pub fn correct(
    state: &mut [f64],
    matrix: &mut [f64],
    m: &[f64],
    error: f64,
    f: f64,
) -> Result<(), &'static str> {
    let d = m.len();
    if state.len() != d || d.checked_mul(d) != Some(matrix.len()) {
        return Err("invalid correction dimensions");
    }
    for i in 0..d {
        state[i] += m[i] * (error / f);
        for j in 0..d {
            matrix[i * d + j] -= m[i] * m[j] / f;
        }
    }
    Ok(())
}

/// Add per-component step noise to the diagonal and restore symmetry.
/// For tangents, each diagonal increment belongs only to its own group.
///
/// # Errors
/// Return an error for inconsistent shapes or an invalid group index.
pub fn predict(
    matrix: &mut [f64],
    noise: &[f64],
    groups: Option<&[usize]>,
) -> Result<(), &'static str> {
    let d = noise.len();
    let stride = d.checked_mul(d).ok_or("state dimension overflow")?;
    if stride == 0
        || matrix.len() % stride != 0
        || groups.is_none() && matrix.len() != stride
        || groups.is_some_and(|g| g.len() != d || g.iter().any(|&v| v >= matrix.len() / stride))
    {
        return Err("invalid Kalman group dimensions");
    }
    for i in 0..d {
        let start = groups.map_or(0, |g| g[i] * stride);
        matrix[start + i * d + i] += noise[i];
    }
    for plane in matrix.chunks_exact_mut(stride) {
        super::symmetrize(plane, d);
    }
    Ok(())
}

/// Reduce projected variances, then apply residual variance and the scale floor.
///
/// # Errors
/// Return an error for inconsistent lead dimensions.
pub fn scales(
    mut projected: Vec<f64>,
    leads: &[f64],
    paths: &[f64],
    variance: f64,
    floor: f64,
    block: usize,
) -> Result<Vec<f64>, &'static str> {
    if paths.is_empty()
        || leads.len() != projected.len()
        || leads.is_empty()
        || leads.len() % paths.len() != 0
    {
        return Err("incompatible forecast shapes");
    }
    let width = leads.len() / paths.len();
    for (x, y) in projected.iter_mut().zip(leads) {
        *x *= y;
    }
    Ok(projected
        .chunks_exact(width)
        .zip(paths)
        .map(|(row, noise)| {
            let scale = (variance * (array_sum(row, block) + noise + 1.)).sqrt();
            if scale < floor { floor } else { scale }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_noise_and_symmetric_tangent() {
        let mut matrix = vec![0., 3., 1., 0., 0., 0., 0., 0.];
        predict(&mut matrix, &[1., 2.], Some(&[1, 0])).unwrap();
        assert_eq!(matrix, [0., 2., 2., 2., 1., 0., 0., 0.]);
        assert!(predict(&mut matrix, &[1., 2.], Some(&[2, 0])).is_err());
    }
    #[test]
    fn spread_floor() {
        assert_eq!(
            scales(vec![2., 3.], &[1., 0.], &[1.], 4., 0.1, 0).unwrap(),
            [4.]
        );
        assert_eq!(scales(vec![0.], &[1.], &[1.], 0., 0.1, 0).unwrap(), [0.1]);
    }
    #[test]
    fn ratios_step_rejects_errors_without_partial_mutation() {
        for (variance, f) in [(0.0, 1.0), (1.0, 0.0), (1e-200, 1e-200)] {
            let mut ratios = Ratios {
                logs: vec![0.25, -0.5],
                squares: vec![1.0, 2.0],
            };
            let before = (ratios.logs.clone(), ratios.squares.clone());
            assert_eq!(
                ratios.step(
                    (&[1.0, 1.0], &[1.0, 1.0]),
                    (0.5, f, variance),
                    (0.1, 0.9, -5.0, 5.0)
                ),
                Err("float division by zero")
            );
            assert_eq!((ratios.logs, ratios.squares), before);
        }
        for bad_square in [-1.0, f64::NAN, f64::INFINITY] {
            let mut ratios = Ratios {
                logs: vec![0.25, -0.5],
                squares: vec![1.0, bad_square],
            };
            let before_logs = ratios.logs.clone();
            let before_squares: Vec<u64> = ratios.squares.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                ratios.step(
                    (&[1.0, 1.0], &[1.0, 1.0]),
                    (0.5, 2.0, 1.0),
                    (0.1, 0.9, -5.0, 5.0)
                ),
                Err("invalid squared gradient")
            );
            assert_eq!(ratios.logs, before_logs);
            let after_squares: Vec<u64> = ratios.squares.iter().map(|v| v.to_bits()).collect();
            assert_eq!(after_squares, before_squares);
        }
    }
}
