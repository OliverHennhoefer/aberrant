//! Student-t mixtures for predictive calibration. Keep the same Lanczos
//! series and the same three CDF branches as Python's calibration module.

use std::f64::consts::PI;

/// A location and scale Student-t component.
#[derive(Clone, Copy, Debug)]
pub struct Student {
    /// Degrees of freedom.
    pub nu: f64,
    /// Location.
    pub mu: f64,
    /// Scale.
    pub sigma: f64,
}

fn log_gamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (PI / (PI * x).sin()).ln() - log_gamma(1. - x);
    }
    let base = x - 1.;
    let mut acc = COEFFICIENTS[0];
    for (i, &term) in COEFFICIENTS.iter().enumerate().skip(1) {
        acc += term / (base + i as f64);
    }
    let shifted = base + 7.5;
    0.5 * (2. * PI).ln() + (base + 0.5) * shifted.ln() - shifted + acc.ln()
}

fn nonzero(x: f64) -> f64 {
    if x.abs() < 1e-300 { 1e-300 } else { x }
}

fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let sum = a + b;
    let mut numerator = 1.;
    let mut denominator = 1. / nonzero(1. - sum * x / (a + 1.));
    let mut result = denominator;
    for m in 1..=200 {
        let k = f64::from(m);
        let twice = 2. * k;
        let first = k * (b - k) * x / ((a - 1. + twice) * (a + twice));
        denominator = 1. / nonzero(1. + first * denominator);
        numerator = nonzero(1. + first / numerator);
        result *= denominator * numerator;
        let second = -(a + k) * (sum + k) * x / ((a + twice) * (a + 1. + twice));
        denominator = 1. / nonzero(1. + second * denominator);
        numerator = nonzero(1. + second / numerator);
        let delta = denominator * numerator;
        result *= delta;
        if (delta - 1.).abs() < 1e-12 {
            break;
        }
    }
    result
}

fn regularized_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0. {
        return 0.;
    }
    if x >= 1. {
        return 1.;
    }
    let mass =
        (log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * x.ln() + b * (1. - x).ln()).exp();
    if x < (a + 1.) / (a + b + 2.) {
        mass * beta_fraction(a, b, x) / a
    } else {
        1. - mass * beta_fraction(b, a, 1. - x) / b
    }
}

fn normal_cdf(z: f64) -> f64 {
    let x = z.abs() / 2_f64.sqrt();
    let t = 1. / (1. + 0.327_591_1 * x);
    let y = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erfc = y * (-x * x).exp();
    if z >= 0. { 1. - erfc / 2. } else { erfc / 2. }
}

fn integer_area(z: f64, nu: f64) -> f64 {
    let theta = (z.abs() / nu.sqrt()).atan();
    let cosine = theta.cos();
    let square = cosine.powf(std::hint::black_box(2.));
    let sine = theta.sin();
    let odd = (nu as u32) % 2 == 1;
    let mut term = if odd { cosine } else { 1. };
    let mut total = if nu > 1. { term } else { 0. };
    let mut k = if odd { 3. } else { 2. };
    while k < nu - 1. {
        term *= square * (k - 1.) / k;
        total += term;
        k += 2.;
    }
    if odd {
        2. / PI * (theta + sine * total)
    } else {
        sine * total
    }
}

fn cdf(z: f64, nu: f64) -> f64 {
    if nu > 60. {
        normal_cdf(z * (1. - 1. / (4. * nu)) / (1. + z * z / (2. * nu)).sqrt())
    } else if nu.fract() == 0. {
        let area = integer_area(z, nu);
        if z >= 0. {
            0.5 + area / 2.
        } else {
            0.5 - area / 2.
        }
    } else {
        let x = nu / (nu + z * z);
        let tail = 0.5 * regularized_beta(nu / 2., 0.5, x);
        if z >= 0. { 1. - tail } else { tail }
    }
}

impl Student {
    fn log_norm(self) -> f64 {
        log_gamma((self.nu + 1.) / 2.)
            - log_gamma(self.nu / 2.)
            - 0.5 * (self.nu * PI).ln()
            - self.sigma.ln()
    }

    fn log_kernel(self, z: f64) -> f64 {
        (self.nu + 1.) / 2. * (z * z / self.nu).ln_1p()
    }

    /// Density on the log scale at a single observation.
    #[must_use]
    pub fn log_pdf(self, x: f64) -> f64 {
        self.log_norm() - self.log_kernel((x - self.mu) / self.sigma)
    }

    pub(super) fn valid(self) -> bool {
        self.nu > 0.
            && self.nu.is_finite()
            && self.sigma > 0.
            && self.sigma.is_finite()
            && self.mu.is_finite()
    }
}

/// Solve the weighted CDF with the reference's safeguarded Newton steps.
/// Nonpositive weights do not participate. Invalid components and overflows
/// return `None` so the caller can retain Python's exception semantics.
#[must_use]
pub fn quantile(
    components: impl IntoIterator<Item = (Student, f64)>,
    p: f64,
    guess: Option<f64>,
) -> Option<f64> {
    if p.is_nan() {
        return Some(f64::NAN);
    }
    if p <= 0. {
        return Some(f64::NEG_INFINITY);
    }
    if p >= 1. {
        return Some(f64::INFINITY);
    }
    let components = components.into_iter();
    let mut active = Vec::new();
    active.try_reserve_exact(components.size_hint().0).ok()?;
    let mut mean = 0.;
    let mut scale = 0_f64;
    let mut weight_sum = 0.;
    for (component, weight) in components {
        if weight > 0. {
            if !component.valid() {
                return None;
            }
            active.push((component, weight, component.log_norm()));
            mean += weight * component.mu;
            scale = scale.max(component.sigma);
            weight_sum += weight;
        }
    }
    if active.is_empty() {
        return Some(f64::NAN);
    }
    mean /= weight_sum;
    if !weight_sum.is_finite() || !mean.is_finite() {
        return None;
    }
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut x = guess.filter(|v| v.is_finite()).unwrap_or(mean);
    let mut step = scale;
    for _ in 0..100 {
        let (mut probability, mut density) = (0., 0.);
        for &(component, weight, log_norm) in &active {
            let z = (x - component.mu) / component.sigma;
            probability += weight * cdf(z, component.nu);
            density += weight * (log_norm - component.log_kernel(z)).exp();
        }
        probability /= weight_sum;
        density /= weight_sum;
        if !probability.is_finite() || !density.is_finite() {
            return None;
        }
        if (probability - p).abs() < 1e-7 {
            break;
        }
        if probability < p {
            low = x;
        } else {
            high = x;
        }
        if high - low < 1e-10 * scale {
            break;
        }
        let candidate = if density > 0. {
            x - (probability - p) / density
        } else {
            f64::NAN
        };
        x = if low < candidate && candidate < high {
            candidate
        } else if low.is_finite() && high.is_finite() {
            // The order of operations matches the Python bisection fallback.
            #[allow(clippy::manual_midpoint)]
            let mid = 0.5 * (low + high);
            mid
        } else {
            let next = if probability < p { x + step } else { x - step };
            step *= 2.;
            next
        };
    }
    x.is_finite().then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invert_each_cdf_branch() {
        for nu in [1., 2., 3., 5.5, 60., 61.] {
            let model = Student {
                nu,
                mu: 0.,
                sigma: 1.,
            };
            assert!(quantile(std::iter::repeat_n((model, 1.), usize::MAX), 0.5, None).is_none());
            for p in [0.05, 0.5, 0.95] {
                let x = quantile([(model, 1.)], p, None).unwrap();
                assert!((cdf(x, nu) - p).abs() < 1e-7);
            }
        }
        assert!(quantile([], 0.5, None).unwrap().is_nan());
    }
}
