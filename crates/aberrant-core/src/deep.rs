//! Feature grouping, scaled reconstruction errors and staged `KitNET` updates.
//! The caller keeps all weights and the BLAS products in reference order.

use crate::NumericError;
use crate::reduction::{array_sum, map_sum};

const INCOMPATIBLE_DIMENSIONS: &str = "incompatible autoencoder dimensions";

fn finite(values: &[f64], message: &'static str) -> Result<(), NumericError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(NumericError::Overflow(message))
    }
}

/// Accumulated first, second and cross moments of the feature-map samples.
pub struct Moments {
    /// Component sums.
    pub total: Vec<f64>,
    /// Component sums of squares.
    pub squared: Vec<f64>,
    /// Row-major sums of outer products.
    pub cross: Vec<f64>,
}

impl Moments {
    fn check(&self, n: usize) -> Result<(), NumericError> {
        if n == 0
            || self.total.len() != n
            || self.squared.len() != n
            || n.checked_mul(n) != Some(self.cross.len())
        {
            return Err(NumericError::Invalid(INCOMPATIBLE_DIMENSIONS));
        }
        Ok(())
    }

    /// Preview one feature-map update in an unpublished copy.
    ///
    /// # Errors
    /// Invalid dimensions and non-finite updates reject the entire step.
    pub fn preview(&mut self, values: &[f64]) -> Result<(), NumericError> {
        let n = values.len();
        self.check(n)?;
        for ((sum, energy), &v) in self.total.iter_mut().zip(&mut self.squared).zip(values) {
            *sum += v;
            *energy += v * v;
        }
        finite(
            &self.total,
            "Autoencoder feature sum exceeds the float64 range",
        )?;
        finite(
            &self.squared,
            "Autoencoder feature moment exceeds the float64 range",
        )?;
        for (row, &x) in self.cross.chunks_exact_mut(n).zip(values) {
            for (slot, &y) in row.iter_mut().zip(values) {
                *slot += x * y;
            }
        }
        finite(
            &self.cross,
            "Autoencoder feature cross moment exceeds the float64 range",
        )
    }

    /// Greedy groups by absolute Pearson correlation. The smallest index
    /// breaks ties for both the seed strength and the mean affinity.
    ///
    /// # Errors
    /// Dimensions, count and maximum group size must be valid.
    pub fn groups(
        mut self,
        count: f64,
        limit: usize,
        block: usize,
    ) -> Result<Vec<Vec<usize>>, NumericError> {
        let n = self.total.len();
        self.check(n)?;
        if count <= 0.0 || limit == 0 {
            return Err(NumericError::Invalid(INCOMPATIBLE_DIMENSIONS));
        }
        if n <= limit {
            return Ok(vec![(0..n).collect()]);
        }
        for (mean, std) in self.total.iter_mut().zip(&mut self.squared) {
            *mean /= count;
            let variance = *std / count - *mean * *mean;
            *std = if variance.is_nan() {
                variance
            } else {
                variance.max(1e-12).sqrt()
            };
        }
        let mut strengths = Vec::with_capacity(n);
        for (i, row) in self.cross.chunks_exact_mut(n).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let covariance = *slot / count - self.total[i] * self.total[j];
                let correlation = covariance / (self.squared[i] * self.squared[j]);
                *slot = if i == j {
                    1.0
                } else if correlation.is_finite() {
                    correlation.abs()
                } else {
                    0.0
                };
            }
            strengths.push(array_sum(row, block));
        }
        let mut remaining: Vec<usize> = (0..n).collect();
        let mut groups = Vec::new();
        while !remaining.is_empty() {
            let mut group = Vec::new();
            while group.len() < limit && !remaining.is_empty() {
                let mut best = 0;
                let mut high = f64::NEG_INFINITY;
                for (pos, &i) in remaining.iter().enumerate() {
                    let value = if group.is_empty() {
                        strengths[i]
                    } else {
                        map_sum(&group, block, |j| self.cross[i * n + j]) / group.len() as f64
                    };
                    if value > high {
                        best = pos;
                        high = value;
                    }
                }
                group.push(remaining.remove(best));
            }
            group.sort_unstable();
            groups.push(group);
        }
        Ok(groups)
    }
}

/// Scale residuals before applying the reference norm. Optionally populate
/// the gradient of half the mean squared error for training.
///
/// # Errors
/// Residuals must be nonempty and finite. The gradient must match the input.
pub fn residual(error: &mut [f64], gradient: Option<&mut [f64]>) -> Result<f64, NumericError> {
    if error.is_empty() {
        return Err(NumericError::Invalid(INCOMPATIBLE_DIMENSIONS));
    }
    finite(error, "Autoencoder residual exceeds the float64 range")?;
    let scale = error.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if let Some(grad) = gradient {
        if grad.len() != error.len() {
            return Err(NumericError::Invalid(INCOMPATIBLE_DIMENSIONS));
        }
        for (slot, &value) in grad.iter_mut().zip(error.iter()) {
            *slot = value / error.len() as f64;
        }
    }
    if scale != 0.0 {
        for value in error {
            *value /= scale;
        }
    }
    Ok(scale)
}

/// Trainable arrays of a single-hidden-layer autoencoder.
pub struct Weights {
    /// Input to hidden, row major.
    pub w1: Vec<f64>,
    /// Hidden bias.
    pub b1: Vec<f64>,
    /// Hidden to output, row major.
    pub w2: Vec<f64>,
    /// Output bias.
    pub b2: Vec<f64>,
}

fn step(
    w: &mut [f64],
    b: &mut [f64],
    grad: &[f64],
    inputs: &[f64],
    rate: f64,
) -> Result<(), NumericError> {
    for ((row, bias), &g) in w.chunks_exact_mut(inputs.len()).zip(b.iter_mut()).zip(grad) {
        for (value, &x) in row.iter_mut().zip(inputs) {
            *value -= rate * (g * x);
        }
        *bias -= rate * g;
    }
    finite(w, "Autoencoder weights exceeds the float64 range")?;
    finite(b, "Autoencoder bias exceeds the float64 range")
}

impl Weights {
    /// Stage both layers. The caller publishes this copy only if all
    /// subnetworks and the output autoencoder have completed successfully.
    ///
    /// # Errors
    /// Reject mismatched shapes and numerical overflow before publication.
    pub fn propose(
        &mut self,
        x: &[f64],
        hidden: &[f64],
        output_grad: &[f64],
        mut hidden_grad: Vec<f64>,
        rate: f64,
    ) -> Result<(), NumericError> {
        let width = x.len();
        let height = hidden.len();
        if width == 0
            || height == 0
            || self.b1.len() != height
            || self.b2.len() != width
            || width.checked_mul(height) != Some(self.w1.len())
            || self.w2.len() != self.w1.len()
            || output_grad.len() != width
            || hidden_grad.len() != height
        {
            return Err(NumericError::Invalid(INCOMPATIBLE_DIMENSIONS));
        }
        for (g, &h) in hidden_grad.iter_mut().zip(hidden) {
            *g *= 1.0 - h * h;
        }
        step(&mut self.w2, &mut self.b2, output_grad, hidden, rate)?;
        step(&mut self.w1, &mut self.b1, &hidden_grad, x, rate)
    }
}

/// Downcast a prepared float64 sample for a float32 model. Reject overflow
/// before copying the typed result into a framework-owned tensor.
///
/// # Errors
/// A non-finite conversion cannot be used as network input.
#[allow(
    clippy::cast_possible_truncation,
    reason = "match the framework's float32 rounding"
)]
pub fn float_input(values: &[f64]) -> Result<Vec<f32>, NumericError> {
    values
        .iter()
        .map(|&v| {
            let result = v as f32;
            if result.is_finite() {
                Ok(result)
            } else {
                Err(NumericError::Overflow(
                    "Input exceeds the autoencoder tensor's numeric range",
                ))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_correlations_break_ties_by_index() {
        let m = Moments {
            total: vec![0.; 5],
            squared: vec![0.; 5],
            cross: vec![0.; 25],
        };
        assert_eq!(
            m.groups(4., 2, 0),
            Ok(vec![vec![0, 1], vec![2, 3], vec![4]])
        );
    }
    #[test]
    fn errors_are_scaled_after_forming_the_gradient() {
        let mut error = vec![-10., 5.];
        let mut gradient = vec![0.; 2];
        assert_eq!(residual(&mut error, Some(&mut gradient)), Ok(10.));
        assert_eq!(gradient, vec![-5., 2.5]);
        assert_eq!(error, vec![-1., 0.5]);
        assert_eq!(
            float_input(&[f64::MAX]),
            Err(NumericError::Overflow(
                "Input exceeds the autoencoder tensor's numeric range"
            ))
        );
    }
    #[test]
    fn gradients_are_formed_before_the_learning_rate_is_applied() {
        let mut p = Weights {
            w1: vec![1.],
            b1: vec![0.],
            w2: vec![1.],
            b2: vec![0.],
        };
        assert_eq!(
            p.propose(&[f64::MAX], &[0.], &[1.], vec![2.], 0.1),
            Err(NumericError::Overflow(
                "Autoencoder weights exceeds the float64 range"
            ))
        );
    }
}
