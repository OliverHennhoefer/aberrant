//! Predictive calibration, run-length updates and age-weighted priors.
//! Python retains feedback keys and arbitrary-precision lifetime counters.

pub mod student;

use super::calibration::Weighted;
use student::Student;

/// Normal-inverse-gamma prior of a single run.
#[derive(Clone, Copy, Debug)]
pub struct Prior {
    /// Prior mean.
    pub mean: f64,
    /// Relative precision.
    pub k: f64,
    /// Shape.
    pub a: f64,
    /// Scale.
    pub b: f64,
}

/// Sufficient statistics of observed scores in a run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Observations {
    /// Effective sample size.
    pub count: f64,
    /// Running mean.
    pub mean: f64,
    /// Sum of squared deviations.
    pub squares: f64,
}

impl Observations {
    fn with(self, x: f64) -> Self {
        let n = self.count + 1.;
        let delta = x - self.mean;
        Self {
            count: n,
            mean: self.mean + delta / n,
            squares: self.squares + self.count * delta * delta / n,
        }
    }
    fn predictive(self, prior: Prior) -> Student {
        let k = prior.k + self.count;
        let mu = (prior.k * prior.mean + self.count * self.mean) / k;
        let a = prior.a + self.count / 2.;
        let square = (self.mean - prior.mean).powf(std::hint::black_box(2.));
        let b = prior.b + 0.5 * self.squares + prior.k * self.count * square / (2. * k);
        Student {
            nu: 2. * a,
            mu,
            sigma: (b * (k + 1.) / (a * k)).sqrt(),
        }
    }
}

/// Arrival-order Welford moments for the empirical prior. The Python
/// caller handles empty windows and singletons using their original rule.
#[must_use]
pub fn moments_iter(scores: impl ExactSizeIterator<Item = f64>) -> Option<(f64, f64)> {
    let count = scores.len();
    if count < 2 {
        return None;
    }
    let mut mean = 0.;
    let mut sum = 0.;
    for (i, score) in scores.enumerate() {
        let delta = score - mean;
        mean += delta / (i + 1) as f64;
        sum += delta * (score - mean);
    }
    let variance = sum / (count - 1) as f64;
    (mean.is_finite() && variance.is_finite()).then_some((mean, variance.max(1e-12)))
}

/// Arrival-order Welford moments for the empirical prior. The Python
/// caller handles empty windows and singletons using their original rule.
#[must_use]
pub fn moments(scores: &[f64]) -> Option<(f64, f64)> {
    moments_iter(scores.iter().copied())
}

/// One candidate run, identified by its position in the previous list.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    /// `None` marks a new run at the current observation.
    pub source: Option<usize>,
    /// Posterior probability of this run.
    pub weight: f64,
    /// Current sufficient statistics.
    pub observations: Observations,
    /// Fixed prior from the start of this run.
    pub prior: Prior,
    /// Next predictive distribution.
    pub prediction: Student,
}

/// Update in log space, normalize, prune negligible runs, and discard
/// the first smallest weight on ties. Exceptional arithmetic returns
/// `None` before any Python state changes.
#[must_use]
pub fn observe(
    previous: impl IntoIterator<Item = Run>,
    prior: Prior,
    x: f64,
    hazard: f64,
    limit: usize,
    minimum: f64,
) -> Option<Vec<Run>> {
    if !(0.0..=1.0).contains(&hazard) || hazard == 0. {
        return None;
    }
    let base = Observations::default();
    let initial = base.predictive(prior);
    if !initial.valid() {
        return None;
    }
    let log_new = hazard.ln() + initial.log_pdf(x);
    let stay = if hazard < 1. {
        (-hazard).ln_1p()
    } else {
        f64::NEG_INFINITY
    };
    let previous = previous.into_iter();
    let mut runs = Vec::new();
    runs.try_reserve_exact(previous.size_hint().0.checked_add(1)?)
        .ok()?;
    runs.push(Run {
        source: None,
        weight: log_new,
        prior,
        observations: base,
        prediction: initial,
    });
    let mut top = log_new;
    for mut run in previous {
        if run.weight <= 0. || !run.prediction.valid() {
            return None;
        }
        run.weight = run.weight.ln() + stay + run.prediction.log_pdf(x);
        top = top.max(run.weight);
        runs.push(run);
    }
    if runs.len() == 1 || !top.is_finite() {
        return None;
    }
    // The new run comes first for pruning ties, but last in the Python sum.
    let (fresh, continuing) = runs.split_first_mut()?;
    let mut total = 0.;
    for run in continuing.iter_mut().chain([fresh]) {
        run.weight = (run.weight - top).exp();
        total += run.weight;
        run.observations = run.observations.with(x);
        run.prediction = run.observations.predictive(run.prior);
        if !run.prediction.valid() {
            return None;
        }
    }
    if !total.is_finite() || total <= 0. {
        return None;
    }
    let mut kept = 0.;
    runs.retain_mut(|run| {
        run.weight /= total;
        if run.weight < minimum {
            return false;
        }
        kept += run.weight;
        true
    });
    while runs.len() > limit {
        let mut smallest = 0;
        for i in 1..runs.len() {
            if runs[i].weight < runs[smallest].weight {
                smallest = i;
            }
        }
        kept -= runs.remove(smallest).weight;
    }
    if !runs.is_empty() && kept <= 0. {
        return None;
    }
    for run in &mut runs {
        run.weight /= kept;
    }
    Some(runs)
}

impl Weighted {
    /// Combine posterior survival at each age with a decaying weight floor.
    ///
    /// # Errors
    /// Require one floor per live score.
    pub fn changepoint(
        &self,
        runs: &[(usize, f64)],
        floor: &[f64],
        alpha: f64,
    ) -> Result<f64, &'static str> {
        let n = self.items().count();
        if n == 0 {
            return Ok(f64::INFINITY);
        }
        if floor.len() < n {
            return Err("missing age weights");
        }
        let mut weights = vec![0.; n];
        for &(length, weight) in runs {
            if length > 0 {
                weights[length.min(n) - 1] += weight;
            }
        }
        for i in (0..n - 1).rev() {
            weights[i] += weights[i + 1];
        }
        for (v, &minimum) in weights.iter_mut().zip(floor) {
            *v = v.max(minimum);
        }
        self.quantile(&weights, alpha)
    }

    /// Quantile of discounted ranks mixed with a uniform prior over the
    /// lifetime range. Preserve the compensated Python `sum` for the mass.
    ///
    /// # Errors
    /// All ages must have a decay value.
    pub fn belief(
        &self,
        decay: &[f64],
        coefficient: f64,
        low: f64,
        high: f64,
        target: f64,
    ) -> Result<f64, &'static str> {
        if self.items().next().is_none() {
            return Ok(f64::INFINITY);
        }
        let mut mass = 0_f64;
        let mut correction = 0.;
        for (_, age) in self.items() {
            let value = coefficient * decay.get(age).ok_or("missing decay value")?;
            let next = mass + value;
            if next.is_finite() {
                correction += if mass.abs() >= value.abs() {
                    (mass - next) + value
                } else {
                    (value - next) + mass
                };
            } else {
                correction = 0.0;
            }
            mass = next;
        }
        let prior = (1. - (mass + correction)).max(0.);
        let span = high - low;
        let mut cumulative = 0.;
        for (score, age) in self.items() {
            // max then min also handles inf / inf as in the Python path.
            #[allow(
                clippy::manual_clamp,
                reason = "a NaN uniform fraction must become zero"
            )]
            let uniform = if span > 0. {
                ((score - low) / span).max(0.).min(1.)
            } else if score >= low {
                1.
            } else {
                0.
            };
            let term = prior * uniform;
            if cumulative + term >= target {
                return Ok(if span > 0. && prior > 0. {
                    low + span * ((target - cumulative) / prior).min(1.)
                } else {
                    score
                });
            }
            cumulative += coefficient * decay[age];
            if cumulative + term >= target {
                return Ok(score);
            }
        }
        Ok(if span > 0. && prior > 0. {
            #[allow(
                clippy::manual_clamp,
                reason = "a NaN residual fraction must become zero"
            )]
            let fraction = ((target - cumulative) / prior).max(0.).min(1.);
            low + span * fraction
        } else {
            high
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unit_hazard_forgets_old_runs() {
        let prior = Prior {
            mean: 0.,
            k: 0.5,
            a: 1.,
            b: 1.,
        };
        let observations = Observations::default().with(1.);
        let run = Run {
            source: Some(0),
            weight: 1.,
            prior,
            observations,
            prediction: observations.predictive(prior),
        };
        let oversized = std::iter::repeat_n(run, usize::MAX);
        assert!(observe(oversized, prior, 1., 1., 32, 0.0001).is_none());
        let next = observe([run], prior, 1., 1., 32, 0.0001).unwrap();
        assert_eq!(next.len(), 1);
        assert!(next[0].source.is_none());
        assert_eq!(next[0].weight, 1.);
    }

    #[test]
    fn tail_moments_and_uniform_prior() {
        assert_eq!(moments(&[0., 2., 4.]), Some((2., 4.)));
        assert_eq!(moments_iter([0., 2., 4.].into_iter()), Some((2., 4.)));
        let mut history = Weighted::new(4).unwrap();
        history.push(1.).unwrap();
        history.push(3.).unwrap();
        assert_eq!(history.belief(&[1., 0.5], 0., 1., 3., 0.5).unwrap(), 2.);
        assert!(history.belief(&[1.], 0., 1., 3., 0.5).is_err());
    }

    #[test]
    fn belief_overflow_and_nan_fallback_match_python() {
        let mut history = Weighted::new(2).unwrap();
        history.push(1.).unwrap();
        history.push(3.).unwrap();
        // Negative overflow resets Neumaier correction to 0.0 instead of NaN,
        // keeping prior = +inf (without the guard prior would be 0.0 and return 3.0).
        assert_eq!(history.belief(&[1., 1.], -1e308, 1., 3., 0.5).unwrap(), 1.);
        // Positive overflow keeps mass = +inf (not NaN) and prior = 0.0.
        assert_eq!(history.belief(&[1., 1.], 1e308, 1., 3., 0.5).unwrap(), 1.);
        // A NaN residual fraction maps to 0.0 (returning `low`), not NaN.
        assert_eq!(history.belief(&[1., 1.], 0., 1., 3., f64::NAN).unwrap(), 1.);
        // Negative overflow gives prior = +inf; at score=3.0, cumulative + term = +inf >= +inf,
        // and ((inf - (-1e308)) / inf).min(1.) = NaN.min(1.) = 1.0 -> `high` (matching Python).
        assert_eq!(
            history
                .belief(&[1., 1.], -1e308, 1., 3., f64::INFINITY)
                .unwrap(),
            3.
        );
        // Positive infinity coefficient gives prior = 0.0 and cumulative = +inf at
        // the first score, so cumulative + term >= +inf returns 1.0 (matching Python).
        assert_eq!(
            history
                .belief(&[1., 1.], f64::INFINITY, 1., 3., f64::INFINITY)
                .unwrap(),
            1.
        );
    }
}
