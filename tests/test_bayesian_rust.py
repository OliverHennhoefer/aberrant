"""Prediction and posterior parity for all Bayesian calibration methods."""

import math
import pickle
import random
import sys

import pytest

from aberrant.calibration import ScoreCalibrator, ScoreHistory
from aberrant.calibration._bayesian import BOCPD, _Prior, _Run, _Suff
from aberrant.calibration._stats import StudentT, t_mixture_quantile
from aberrant.exceptions import ValidationError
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
    assert model._native is not None
    assert reference._native is None
    assert model.survival(0) == reference.survival(0) == []
    assert model.survival(10) == reference.survival(10)
    rng = random.Random(44)
    for i in range(250):
        value = rng.gauss(3.0 * (i // 60), 0.4) if i % 7 else 0.0
        assert model.quantile(0.91).hex() == reference.quantile(0.91).hex()
        assert model._last_q == reference._last_q
        for current in (model, reference):
            current.observe(value)
            current.history.push(value)
        assert model._native is not None
        assert model.runs == reference.runs
        assert [x.hex() for x in model.survival(35)] == [
            x.hex() for x in reference.survival(35)
        ]
        assert model._native.weights_by_length(12) == [
            (min(r.length, 12), r.w) for r in reference.runs
        ]
        assert len(model.runs) <= limit
    with pytest.raises(IndexError):
        model.survival(0)
    assert model._native.survival(0) == []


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
            if method in {"bocpd", "bocpd_aci", "cpcp"}:
                assert (model.method.model._native is not None) == (
                    model.active_backend == "rust"
                )
        x = rng.gauss(0.5, 1.0) if i % 5 and i >= 10 else 1.0
        assert reference.predict(i).hex() == model.predict(i).hex()
        if i > 2:
            model.update(i - 3, x)
            reference.update(i - 3, x)
    assert model.active_backend == "rust"


def test_cpcp_weights_by_length_and_survival_parity():
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator("cpcp", alpha=0.1, window_size=25, **{"lambda": 40})
    reference = ScoreCalibrator(
        "cpcp", alpha=0.1, window_size=25, backend="python", **{"lambda": 40}
    )
    rng = random.Random(99)
    for i in range(180):
        x = rng.gauss(2.0 if i > 90 else 0.0, 0.5)
        assert model.predict(i).hex() == reference.predict(i).hex()
        model.update(i, x)
        reference.update(i, x)
        bocpd_rs = model.method.model
        bocpd_py = reference.method.model
        assert bocpd_rs._native is not None
        cap = model.method.scores.max_len
        assert bocpd_rs._native.weights_by_length(cap) == [
            (min(r.length, cap), r.w) for r in bocpd_py.runs
        ]
        for horizon in (1, 5, 25, 100):
            assert [v.hex() for v in bocpd_rs.survival(horizon)] == [
                v.hex() for v in bocpd_py.survival(horizon)
            ]


def test_bocpd_rejects_nan_without_mutating_state():
    rs = pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator("bocpd", alpha=0.1, window_size=20)
    for i, x in enumerate((0.2, 0.5, 0.1, 0.9, 0.4)):
        model.predict(i)
        model.update(i, x)
    before = pickle.dumps(model)
    with pytest.raises(ValidationError):
        model.update("invalid", math.nan)
    assert pickle.dumps(model) == before

    tracker = model.method.model._native
    assert isinstance(tracker, rs.BayesTracker)
    exported = tracker.export()
    assert not tracker.observe((0.0, 0.5, 1.0, 1.0), math.nan, 0.05, 32, 1e-4)
    assert tracker.export() == exported


def test_bocpd_overflow_falls_back_to_python_without_corrupting_state():
    rs = pytest.importorskip("aberrant_rs")
    prior = _Prior(0.0, 0.5, 1.0, 1.0)
    pred = StudentT(2.0, 0.0, math.sqrt(3.0))
    usize_max = (1 << 64) - 1

    model = BOCPD(ScoreHistory(10, backend="rust"), 20.0)
    reference = BOCPD(ScoreHistory(10, backend="python"), 20.0)
    model.history.push(0.5)
    model.history.push(1.5)
    reference.history.push(0.5)
    reference.history.push(1.5)

    reference.runs = [
        _Run(usize_max, 1.0, _Suff(0.0, 0.0, 0.0), prior, pred),
    ]
    tracker = rs.BayesTracker(
        [
            (
                usize_max,
                1.0,
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 1.0, 1.0),
                (pred.nu, pred.mu, pred.sigma),
            )
        ]
    )
    before = tracker.export()
    assert not tracker.observe((1.0, 0.5, 1.0, 0.5), 0.7, model.hazard, 32, 1e-4)
    assert tracker.export() == before

    model._native = tracker
    model._runs = []
    model.observe(0.7)
    reference.observe(0.7)
    assert model._native is None
    assert model.runs == reference.runs
    assert max(r.length for r in model.runs) == usize_max + 1

    # Floating-point overflow defers to Python's OverflowError semantics and state.
    fp_model = BOCPD(ScoreHistory(10, backend="rust"), 20.0)
    fp_ref = BOCPD(ScoreHistory(10, backend="python"), 20.0)
    for x in (0.1, 0.2, 0.3):
        fp_model.observe(x)
        fp_ref.observe(x)
        fp_model.history.push(x)
        fp_ref.history.push(x)
    with pytest.raises(OverflowError):
        fp_model.observe(1e200)
    with pytest.raises(OverflowError):
        fp_ref.observe(1e200)
    assert fp_model._native is None
    assert [
        (
            r.length,
            r.w.hex(),
            (r.st.n.hex(), r.st.mean.hex(), r.st.ss.hex()),
            (r.prior.m.hex(), r.prior.k.hex(), r.prior.a.hex(), r.prior.b.hex()),
            (r.pred.nu.hex(), r.pred.mu.hex(), r.pred.sigma.hex()),
        )
        for r in fp_model.runs
    ] == [
        (
            r.length,
            r.w.hex(),
            (r.st.n.hex(), r.st.mean.hex(), r.st.ss.hex()),
            (r.prior.m.hex(), r.prior.k.hex(), r.prior.a.hex(), r.prior.b.hex()),
            (r.pred.nu.hex(), r.pred.mu.hex(), r.pred.sigma.hex()),
        )
        for r in fp_ref.runs
    ]


def test_huge_run_length_stays_on_python_when_rebuilding_state():
    pytest.importorskip("aberrant_rs")
    huge = sys.maxsize + 1
    prior = _Prior(0.0, 0.5, 1.0, 1.0)
    pred = StudentT(3.0, 0.5, 1.0)
    model = BOCPD(ScoreHistory(10, backend="rust"), 20.0)
    reference = BOCPD(ScoreHistory(10, backend="python"), 20.0)
    for current in (model, reference):
        current.history.push(0.2)
        current.history.push(0.8)
        current.runs = [_Run(huge, 1.0, _Suff(1.0, 0.5, 0.0), prior, pred)]
    assert model._native is None

    restored = pickle.loads(pickle.dumps(model))
    assert restored.history.active_backend == "rust"
    assert restored._native is None
    assert restored.runs == reference.runs

    restored.observe(0.6)
    reference.observe(0.6)
    assert restored._native is None
    assert restored.runs == reference.runs
    assert max(r.length for r in restored.runs) == huge + 1

    # Legacy state dict carrying only "runs" rebuilds the native tracker.
    normal = BOCPD(ScoreHistory(10, backend="rust"), 20.0)
    normal.history.push(0.2)
    normal.history.push(0.8)
    state = {
        "history": normal.history,
        "hazard": normal.hazard,
        "max_runs": normal.max_runs,
        "min_weight": normal.min_weight,
        "runs": [_Run(3, 1.0, _Suff(1.0, 0.5, 0.0), prior, pred)],
        "_last_q": None,
    }
    legacy = BOCPD.__new__(BOCPD)
    legacy.__setstate__(state)
    assert legacy._native is not None
    assert legacy.runs == [_Run(3, 1.0, _Suff(1.0, 0.5, 0.0), prior, pred)]
