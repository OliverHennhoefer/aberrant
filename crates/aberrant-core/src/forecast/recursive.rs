//! Recursive design vectors and inversion of ordinary and seasonal differences.

use crate::NumericError;
use crate::stats::precise_sum;

/// A temporary forward path for one origin. It contains previous observations
/// and forecasts, but never changes the fitted histories.
#[derive(Clone, Debug)]
pub struct Path {
    lags: Vec<usize>,
    coefficients: Vec<(usize, f64)>,
    values: Vec<f64>,
    lagged: Vec<f64>,
    design: Vec<f64>,
}

impl Path {
    /// Start a forward path once each requested lag is available.
    ///
    /// # Errors
    /// Return an error if a design or differencing lag lies outside the history.
    pub fn new(
        lags: Vec<usize>,
        coefficients: Vec<(usize, f64)>,
        values: Vec<f64>,
        lagged: Vec<f64>,
    ) -> Result<Self, &'static str> {
        if lags.iter().any(|&lag| lag == 0 || lag > lagged.len())
            || coefficients
                .iter()
                .any(|&(lag, _)| lag == 0 || lag > values.len())
        {
            return Err("unavailable forecast lag");
        }
        let design = vec![1.; lags.len() + 1];
        Ok(Self {
            lags,
            coefficients,
            values,
            lagged,
            design,
        })
    }

    /// The design uses the most recent differenced values and a final one.
    pub fn design(&mut self) -> &[f64] {
        for (v, &lag) in self.design.iter_mut().zip(&self.lags) {
            *v = self.lagged[self.lagged.len() - lag];
        }
        &self.design
    }

    /// Undo all difference factors in one accurately rounded sum.
    #[must_use]
    pub fn advance(&mut self, step: f64) -> Option<f64> {
        let terms = self
            .coefficients
            .iter()
            .map(|&(lag, k)| -k * self.values[self.values.len() - lag]);
        let mean = precise_sum(std::iter::once(step).chain(terms))?;
        if !self.coefficients.is_empty() {
            self.values.push(mean);
        }
        if !self.lags.is_empty() {
            self.lagged.push(step);
        }
        Some(mean)
    }
}

/// Add the drive and bias before the shared hyperbolic tangent.
///
/// # Errors
/// Reject unequal vector lengths.
pub fn drive(
    projected: &mut [f64],
    inputs: &[f64],
    biases: &[f64],
    u: f64,
) -> Result<(), NumericError> {
    super::same_width(projected, [inputs, biases])?;
    for ((x, w), b) in projected.iter_mut().zip(inputs).zip(biases) {
        *x = (*x + w * u) + b;
    }
    Ok(())
}

/// Blend old and driven state and append the current input and intercept.
///
/// # Errors
/// Reject unequal vector lengths.
pub fn readout(
    mut state: Vec<f64>,
    driven: &[f64],
    leak: f64,
    u: f64,
) -> Result<Vec<f64>, NumericError> {
    super::same_width(&state, [driven])?;
    for (x, d) in state.iter_mut().zip(driven) {
        *x = (1. - leak) * *x + leak * d;
    }
    state.extend([u, 1.0]);
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn echo_state_needs_a_complete_row() {
        let mut row = [2., 4.];
        assert!(drive(&mut row, &[3.], &[2., 3.], 4.).is_err());
        assert_eq!(row, [2., 4.]);
        assert!(readout(row.to_vec(), &[1.], 0.5, 2.).is_err());
    }

    #[test]
    fn second_difference_and_recursive_lags() {
        let mut path = Path::new(
            vec![1, 3],
            vec![(1, -2.), (2, 1.)],
            vec![2., 4.],
            vec![6., 7., 8.],
        )
        .unwrap();
        assert_eq!(path.design(), [8., 6., 1.]);
        assert_eq!(path.advance(1.), Some(7.));
        assert_eq!(path.design(), [1., 7., 1.]);
        assert_eq!(path.advance(0.), Some(10.));
        assert!(Path::new(vec![0], vec![], vec![], vec![]).is_err());
    }
    #[test]
    fn nonfinite_advance_keeps_design() {
        let mut path = Path::new(vec![1], vec![(1, -1.)], vec![1.7e308], vec![1.]).unwrap();
        assert!(path.advance(1.7e308).is_none());
        assert_eq!(path.design(), [1., 1.]);
    }
}
