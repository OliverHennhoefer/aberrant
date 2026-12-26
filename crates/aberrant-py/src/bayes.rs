//! Student-t mixtures and bounded Bayesian changepoint updates.
#![allow(clippy::needless_pass_by_value, reason = "PyO3 argument conversion")]

use aberrant_core::stats::bayes::{
    self, Observations, Prior, Run,
    student::{self, Student},
};
use pyo3::prelude::*;

type Parameters = (f64, f64, f64, f64);
type Three = (f64, f64, f64);
type Previous = (f64, Three, Parameters, Three);
type Next = (Option<usize>, f64, Three, Three);
type Stored = (usize, f64, Three, Parameters, Three);

fn prior((mean, k, a, b): Parameters) -> Prior {
    Prior { mean, k, a, b }
}

#[pyclass(module = "aberrant_rs")]
struct BayesTracker {
    runs: Vec<Run>,
    lengths: Vec<usize>,
}

#[pymethods]
impl BayesTracker {
    #[new]
    fn new(runs: Vec<Stored>) -> Self {
        let mut lengths = Vec::with_capacity(runs.len());
        let mut stored = Vec::with_capacity(runs.len());
        for (index, (length, weight, (count, mean, squares), initial, (nu, mu, sigma))) in
            runs.into_iter().enumerate()
        {
            lengths.push(length);
            stored.push(Run {
                source: Some(index),
                weight,
                observations: Observations {
                    count,
                    mean,
                    squares,
                },
                prior: prior(initial),
                prediction: Student { nu, mu, sigma },
            });
        }
        Self {
            runs: stored,
            lengths,
        }
    }

    fn __len__(&self) -> usize {
        self.runs.len()
    }

    fn observe(
        &mut self,
        base: Parameters,
        x: f64,
        hazard: f64,
        limit: usize,
        minimum: f64,
    ) -> bool {
        let Some(mut next) = bayes::observe(
            self.runs.iter().copied(),
            prior(base),
            x,
            hazard,
            limit,
            minimum,
        ) else {
            return false;
        };
        let mut lengths = Vec::with_capacity(next.len());
        for (index, run) in next.iter_mut().enumerate() {
            let length = match run.source {
                None => 1,
                Some(source) => {
                    let Some(updated) = self
                        .lengths
                        .get(source)
                        .and_then(|value| value.checked_add(1))
                    else {
                        return false;
                    };
                    updated
                }
            };
            run.source = Some(index);
            lengths.push(length);
        }
        self.runs = next;
        self.lengths = lengths;
        true
    }

    #[pyo3(signature=(p, guess=None))]
    fn quantile(&self, p: f64, guess: Option<f64>) -> Option<f64> {
        let mixture = self.runs.iter().map(|run| (run.prediction, run.weight));
        student::quantile(mixture, p, guess)
    }

    fn survival(&self, max_age: usize) -> Vec<f64> {
        if max_age == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0; max_age];
        for (&length, run) in self.lengths.iter().zip(&self.runs) {
            if length > 0 {
                out[length.min(max_age) - 1] += run.weight;
            }
        }
        for a in (0..max_age - 1).rev() {
            out[a] += out[a + 1];
        }
        out
    }

    fn weights_by_length(&self, cap: usize) -> Vec<(usize, f64)> {
        self.lengths
            .iter()
            .zip(&self.runs)
            .map(|(&length, run)| (length.min(cap), run.weight))
            .collect()
    }

    fn export(&self) -> Vec<Stored> {
        self.lengths
            .iter()
            .zip(&self.runs)
            .map(|(&length, run)| {
                let stats = run.observations;
                let initial = run.prior;
                let pred = run.prediction;
                (
                    length,
                    run.weight,
                    (stats.count, stats.mean, stats.squares),
                    (initial.mean, initial.k, initial.a, initial.b),
                    (pred.nu, pred.mu, pred.sigma),
                )
            })
            .collect()
    }
}

#[pyfunction]
#[pyo3(signature=(components, p, guess=None))]
fn bayes_quantile(components: Vec<Parameters>, p: f64, guess: Option<f64>) -> Option<f64> {
    let mixture = components
        .into_iter()
        .map(|(nu, mu, sigma, w)| (Student { nu, mu, sigma }, w));
    student::quantile(mixture, p, guess)
}

#[pyfunction]
fn bayes_update(
    previous: Vec<Previous>,
    base: Parameters,
    x: f64,
    hazard: f64,
    limit: usize,
    minimum: f64,
) -> Option<Vec<Next>> {
    let runs = previous.into_iter().enumerate().map(
        |(index, (weight, (count, mean, squares), initial, (nu, mu, sigma)))| Run {
            source: Some(index),
            weight,
            observations: Observations {
                count,
                mean,
                squares,
            },
            prior: prior(initial),
            prediction: Student { nu, mu, sigma },
        },
    );
    let result = bayes::observe(runs, prior(base), x, hazard, limit, minimum)?;
    Some(
        result
            .into_iter()
            .map(|run| {
                let stats = run.observations;
                let pred = run.prediction;
                (
                    run.source,
                    run.weight,
                    (stats.count, stats.mean, stats.squares),
                    (pred.nu, pred.mu, pred.sigma),
                )
            })
            .collect(),
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BayesTracker>()?;
    module.add_function(wrap_pyfunction!(bayes_quantile, module)?)?;
    module.add_function(wrap_pyfunction!(bayes_update, module)?)?;
    Ok(())
}
