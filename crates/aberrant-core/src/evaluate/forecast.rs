//! Per-lead forecast errors, staged separately from learning.

/// Error and optional predicted spread of a due forecast.
pub type Error = Option<(f64, Option<f64>)>;

/// Accumulated errors since the latest checkpoint. The Python evaluator
/// holds earlier sample counts as arbitrary-precision integers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Totals {
    /// Number of scored leads.
    pub samples: u128,
    /// Sum of absolute errors.
    pub absolute: f64,
    /// Sum of squared errors.
    pub squared: f64,
    /// Sum of signed errors.
    pub signed: f64,
    /// Number of forecasts with a measured spread.
    pub with_spread: u128,
    /// Sum of available spreads.
    pub spread: f64,
}

impl Totals {
    /// Commit one due error after a successful training step.
    pub fn add(&mut self, error: Error) {
        if let Some((value, spread)) = error {
            self.samples += 1;
            self.absolute += value.abs();
            self.squared += value * value;
            self.signed += value;
            if let Some(width) = spread {
                self.with_spread += 1;
                self.spread += width;
            }
        }
    }
}

/// Compute a signed residual before learning. Missing observations or
/// unavailable leads contribute neither a sample nor a predicted spread.
#[must_use]
pub fn residual(value: Option<f64>, prediction: Error) -> Error {
    let (mean, spread) = prediction?;
    Some((value? - mean, spread))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_targets_and_unavailable_spreads() {
        let mut totals = Totals::default();
        for (observation, forecast) in [
            (None, Some((4., Some(5.)))),
            (Some(7.), None),
            (Some(4.), Some((6., None))),
            (Some(7.), Some((4., Some(1.)))),
        ] {
            totals.add(residual(observation, forecast));
        }
        assert_eq!(totals.samples, 2);
        assert_eq!(totals.with_spread, 1);
        assert_eq!(totals.absolute, 5.);
        assert_eq!(totals.squared, 13.);
        assert_eq!(totals.signed, 1.);
        assert_eq!(totals.spread, 1.);
    }
}
