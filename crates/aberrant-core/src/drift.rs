//! Drift tests for scalar event streams.

pub mod adwin;

/// Which side of a cumulative statistic can signal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Detect increasing observations.
    Up,
    /// Detect decreasing observations.
    Down,
    /// Detect either direction.
    Both,
}

/// Compute the two-sided KS statistic and exact equal-sample probability.
/// Both scans advance over all ties before comparing the two CDFs.
///
/// # Errors
/// Samples must be finite, nonempty and have the same size.
#[allow(clippy::float_cmp, reason = "exact ties occupy one CDF step")]
pub fn ks(mut first: Vec<f64>, mut second: Vec<f64>) -> Result<(f64, f64), &'static str> {
    let n = first.len();
    if n == 0 || second.len() != n || !first.iter().chain(&second).all(|x| x.is_finite()) {
        return Err("KS samples must be finite, non-empty and of equal size");
    }
    first.sort_unstable_by(f64::total_cmp);
    second.sort_unstable_by(f64::total_cmp);
    let (mut h, mut i, mut j) = (0, 0, 0);
    while i < n && j < n {
        let value = first[i].min(second[j]);
        while i < n && first[i] == value {
            i += 1;
        }
        while j < n && second[j] == value {
            j += 1;
        }
        h = h.max(i.abs_diff(j));
    }
    if h == 0 {
        return Ok((0., 1.));
    }
    let mut probability = 0.0;
    for k in (0..=n / h).rev() {
        let mut term = 1.0;
        for j in 0..h {
            // The first product can cross zero, then change sign.
            let factor = (n - k * h) as f64 - j as f64;
            term = factor * term / (n + k * h + j + 1) as f64;
        }
        probability = term * (1.0 - probability);
    }
    Ok((h as f64 / n as f64, (2.0_f64 * probability).clamp(0.0, 1.0)))
}

/// Accumulated one-sided standardized deviations.
#[derive(Default, Clone, Copy, Debug)]
pub struct Cusum {
    /// Positive cumulative statistic.
    pub upper: f64,
    /// Negative cumulative statistic.
    pub lower: f64,
}

impl Cusum {
    /// Apply one observation after warmup. Half-scaled reference values
    /// preserve the difference of observations near the float limits.
    pub fn update(&mut self, value: f64, reference: f64, deviation: f64, allowance: f64) {
        let diff = value / 2.0 - reference;
        let z = if deviation > 0.0 {
            diff / deviation
        } else if diff == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(diff)
        };
        let upper = self.upper + z - allowance;
        let lower = self.lower - z - allowance;
        self.upper = if upper > 0.0 { upper } else { 0.0 };
        self.lower = if lower > 0.0 { lower } else { 0.0 };
    }
}

/// Center and discounted sums of a Page-Hinkley stream.
#[derive(Clone, Copy, Debug)]
pub struct Page {
    /// Running mean.
    pub mean: f64,
    /// Upward deviations.
    pub up: f64,
    /// Downward deviations.
    pub down: f64,
    /// Running minimum of upward deviations.
    pub smallest: f64,
    /// Running maximum of downward deviations.
    pub largest: f64,
}

impl Page {
    /// Advance the mean and discounted deviations, with a weighted update
    /// when the difference of opposite extreme observations overflows.
    pub fn update(&mut self, value: f64, n: f64, alpha: f64, delta: f64) {
        let diff = value - self.mean;
        if diff.is_infinite() {
            self.mean = self.mean * ((n - 1.0) / n) + value / n;
        } else {
            self.mean += diff / n;
        }
        self.up = alpha * self.up + (value - self.mean - delta);
        self.down = alpha * self.down + (value - self.mean + delta);
        if self.up < self.smallest {
            self.smallest = self.up;
        }
        if self.down > self.largest {
            self.largest = self.down;
        }
    }

    /// Check the enabled sides only, with strict threshold crossings.
    #[must_use]
    pub fn detected(self, mode: Mode, threshold: f64) -> bool {
        (mode != Mode::Down && self.up - self.smallest > threshold)
            || (mode != Mode::Up && self.largest - self.down > threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ks_resolves_ties_before_comparing() {
        assert_eq!(ks(vec![0., 1., 1.], vec![1., -0., 1.]), Ok((0., 1.)));
        assert_eq!(ks(vec![0., 0.], vec![1., 1.]), Ok((1., 1. / 3.)));
        assert!(ks(vec![f64::NAN], vec![0.]).is_err());
    }
    #[test]
    fn cusum_constant_reference() {
        let mut state = Cusum::default();
        state.update(1., 0.5, 0., 0.5);
        assert_eq!((state.upper, state.lower), (0., 0.));
        state.update(-1., 0.5, 0., 0.5);
        assert_eq!((state.upper, state.lower), (0., f64::INFINITY));
    }
}
