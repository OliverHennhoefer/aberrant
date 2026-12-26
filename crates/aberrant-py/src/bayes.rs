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

fn prior((mean, k, a, b): Parameters) -> Prior {
    Prior { mean, k, a, b }
}

#[pyfunction]
#[pyo3(signature=(components, p, guess=None))]
fn bayes_quantile(components: Vec<Parameters>, p: f64, guess: Option<f64>) -> Option<f64> {
    let mixture: Vec<_> = components
        .into_iter()
        .map(|(nu, mu, sigma, w)| (Student { nu, mu, sigma }, w))
        .collect();
    student::quantile(&mixture, p, guess)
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
    let runs = previous
        .into_iter()
        .enumerate()
        .map(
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
        )
        .collect();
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
    module.add_function(wrap_pyfunction!(bayes_quantile, module)?)?;
    module.add_function(wrap_pyfunction!(bayes_update, module)?)?;
    Ok(())
}
