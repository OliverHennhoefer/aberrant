"""Prediction and posterior parity for all Bayesian calibration methods."""

import math
import random

import pytest

from aberrant.calibration import ScoreCalibrator, ScoreHistory
from aberrant.calibration._bayesian import BOCPD
from aberrant.calibration._stats import StudentT, t_mixture_quantile
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0, 5.0, 8.5, 35.0, 60.0, 61.0, 300.0])
def test_native_student_quantiles_follow_all_cdf_branches(nu):
    rs = pytest.importorskip("aberrant_rs")
    components = [
        StudentT(nu, 0.0, 0.35),
        StudentT(7.5, -1.0, 2.5),
        StudentT(105.0, 1.0, 0.75),
    ]
    for weights in ([1.0, 0.0, 0.0], [0.2, 0.3, 0.5]):
        mixture = [
            (c.nu, c.mu, c.sigma, w) for c, w in zip(components, weights, strict=True)
        ]
        for p in (0.0, 0.001, 0.07, 0.25, 0.5, 0.9, 0.999, 1.0):
            for guess in (None, 1.5, -35.0, math.nan):
                expected = t_mixture_quantile(components, weights, p, guess)
                assert rs.bayes_quantile(mixture, p, guess) == expected
    assert math.isnan(rs.bayes_quantile([], 0.5))
    assert rs.bayes_quantile([(nu, 0.0, 0.0, 1.0)], 0.5) is None


def test_pruning_breaks_ties_by_dropping_the_fresh_run_first():
    rs = pytest.importorskip("aberrant_rs")
    prior = (0.0, 0.5, 1.0, 1.0)
    run = (1.0, (0.0, 0.0, 0.0), prior, (2.0, 0.0, math.sqrt(3.0)))
    [(source, weight, _, _)] = rs.bayes_update([run], prior, 0.0, 0.5, 1, 0.0)
    assert source == 0
    assert weight == 1.0


def test_native_mixture_defers_to_python_on_accumulation_overflow():
    rs = pytest.importorskip("aberrant_rs")
    assert rs.bayes_quantile([(5.0, 0.0, 1.0, 1e308)] * 2, 0.5) is None
    assert rs.bayes_quantile([(5.0, 1e308, 1.0, 2.0)], 0.5) is None
    assert rs.bayes_quantile([(5.0, 0.0, 0.1, 1e308)], 0.5) is None


@pytest.mark.parametrize(
    ("lam", "limit"), [(1.0, 32), (5.0, 1), (30.0, 4), (250.0, 32)]
)
def test_run_length_posterior_survives_pruning_changes_and_restarts(lam, limit):
    pytest.importorskip("aberrant_rs")
    reference = BOCPD(ScoreHistory(40, backend="python"), lam, max_runs=limit)
    model = BOCPD(ScoreHistory(40, backend="rust"), lam, max_runs=limit)
    rng = random.Random(44)
    for i in range(250):
        value = rng.gauss(3.0 * (i // 60), 0.4) if i % 7 else 0.0
        assert model.quantile(0.91) == reference.quantile(0.91)
        assert model._last_q == reference._last_q
        for current in (model, reference):
            current.observe(value)
            current.history.push(value)
        assert model.runs == reference.runs
        assert model.survival(35) == reference.survival(35)
        assert len(model.runs) <= limit


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("belief", {"beta": 0.8}),
        ("belief", {"beta": 0.9999}),
        ("bocpd", {"lambda": 1}),
        ("bocpd_aci", {"gamma": 0.02}),
        ("cpcp", {"lambda": 100}),
        ("nig", {"delta": 0.89}),
    ],
)
def test_bayesian_restart_after_ages_wrap(method, params, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator(method, alpha=0.1, window_size=31, **params)
    reference = ScoreCalibrator(
        method, alpha=0.1, window_size=31, backend="python", **params
    )
    rng = random.Random(44)
    for i in range(714):
        if i in (0, 15, 507, 540):
            model = switch_backend(model, monkeypatch)
        x = rng.gauss(0.5, 1.0) if i % 5 and i >= 10 else 1.0
        assert reference.predict(i) == model.predict(i)
        if i > 2:
            model.update(i - 3, x)
            reference.update(i - 3, x)
    assert model.active_backend == "rust"
