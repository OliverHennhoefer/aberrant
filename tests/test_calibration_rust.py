"""Streaming calibration, with exact comparisons across backend switches."""

import math
import pickle
import random
from collections import deque

import pytest

from aberrant._utils import backend
from aberrant.calibration import CALIBRATORS, ScoreCalibrator, ScoreHistory
from aberrant.calibration._conformal import SortedScores
from aberrant.exceptions import ValidationError
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize(
    ("size", "lookback"), [(1, 1), (3, 7), (8, 2), (27, 27), (1025, 128)]
)
def test_calibration_window_ties_ranges_and_portable_order(size, lookback, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = ScoreHistory(size, lookback)
    reference = ScoreHistory(size, lookback, backend="python")
    assert model.active_backend == "rust"
    values = [0.0, -0.0, 1.0, -0.0, 2.0, -3.0, 3.0, 1.0, 0.0, 0.0, -0.0, -0.0]
    for i in range(2 * model.lookback + 52):
        if i in (0, 1, size + 1, 2 * size + 2):
            model = switch_backend(model, monkeypatch)
        x = values[i % len(values)]
        model.push(x)
        reference.push(x)
        assert reference.count == model.count
        assert reference.max_abs_score == model.max_abs_score
        assert [x.hex() for x in reference.window_sorted] == [
            x.hex() for x in model.window_sorted
        ]
        for n in {0, 1, model.lookback, size}:
            assert reference.recent(n) == model.recent(n)
            assert reference.recent_range(n) == model.recent_range(n)
            assert reference.spread(n) == model.spread(n)
        assert reference._beta(x) == model._beta(x)
        for beta in (-0.1, 0.0, 1e-20, 1 / (size + 1), 0.5, 0.9, 1.0, 1.1):
            assert (
                reference.conformal_quantile(beta).hex()
                == model.conformal_quantile(beta).hex()
            )
        for q in (-math.inf, 0.0, math.nan, math.inf):
            assert reference.cap(q).hex() == model.cap(q).hex()
    for operation in (model.recent, model.recent_range, model.spread):
        with pytest.raises(ValueError):
            operation(model.lookback + 1)
        with pytest.raises(ValueError):
            operation(-1)


@pytest.mark.parametrize("method", sorted(CALIBRATORS))
def test_every_calibrator_issues_the_same_delayed_thresholds(method, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator(method, alpha=0.1, window_size=25)
    reference = ScoreCalibrator(method, alpha=0.1, window_size=25, backend="python")
    assert model.active_backend == model.history.active_backend == "rust"
    rng = random.Random(44)
    n = 1210 if method in {"nexcp", "belief", "dtaci", "agaci"} else 130
    values = [rng.gauss(0.5, 1.0) if i % 5 else 0.0 for i in range(n)]
    for i, x in enumerate(values):
        if i in (0, 3, 33, 66, 543, 700):
            model = switch_backend(model, monkeypatch)
        key = (i, "score")
        assert reference.predict(key).hex() == model.predict(key).hex()
        if i >= 3:
            model.update((i - 3, "score"), x)
            reference.update((i - 3, "score"), x)
        assert reference.history.window_sorted == model.history.window_sorted
        assert reference.history.count == model.history.count
    assert model.active_backend == "rust"
    before = pickle.dumps(model)
    with pytest.raises(ValidationError):
        model.update("invalid", math.nan)
    assert pickle.dumps(model) == before
    model.reset()
    assert model.history.count == 0
    assert reference.clone().active_backend == "python"
    assert reference.get_params()["backend"] == "python"
    assert "backend='python'" in repr(reference)


def test_native_calibration_rejects_bad_windows():
    rs = pytest.importorskip("aberrant_rs")
    window = rs.CalibrationWindow(2, 5)
    with pytest.raises(ValueError):
        window.restore([1.0, 2.0], [2.0, 1.0])
    with pytest.raises(ValueError):
        window.restore([1.0, 2.0], [1.0, 3.0])
    with pytest.raises(ValueError):
        window.push(math.nan, 0.0)
    assert window.ordered == []
    weighted = rs.WeightedWindow(2, [1.0])
    weighted.push(1.0)
    weighted.push(2.0)
    with pytest.raises(ValueError):
        weighted.quantile(0.1)


def test_standalone_history_preserves_large_integers():
    pytest.importorskip("aberrant_rs")
    history = ScoreHistory(4)
    for value in (0.0, 1.0, 2**100 + 1, 2**100):
        history.push(value)
    assert history.window_sorted == [0.0, 1.0, 2**100, 2**100 + 1]
    assert history.active_backend == "python"
    assert pickle.loads(pickle.dumps(history)).window_sorted == history.window_sorted


def test_native_history_preserves_unbounded_python_counters():
    pytest.importorskip("aberrant_rs")
    history = ScoreHistory(5, backend="rust")
    history._count = 2**120
    history.push(1.0)
    assert history.count == 2**120 + 1
    assert pickle.loads(pickle.dumps(history)).count == history.count


def test_optional_calibrator_selection(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert ScoreCalibrator("split", alpha=0.1).active_backend == "python"
    with pytest.raises(ImportError):
        ScoreCalibrator("split", alpha=0.1, backend="rust")
    with pytest.raises(ValueError, match="backend"):
        ScoreHistory(3, backend="unsupported")


@pytest.mark.parametrize("alpha,g", [(0.01, 1), (0.25, 8), (0.9, 2**80)])
def test_saocp_expert_state_survives_expiry_and_backend_switches(alpha, g, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator("saocp", alpha=alpha, g=g)
    reference = ScoreCalibrator("saocp", alpha=alpha, g=g, backend="python")
    rng = random.Random(37)
    for i in range(270):
        if i in (0, 4, 17, 128, 180, 214):
            model = switch_backend(model, monkeypatch)
        x = rng.uniform(-5.0, 6.0) if i % 11 > 3 else -0.0
        assert model.predict(i).hex() == reference.predict(i).hex()
        model.update(i, x)
        reference.update(i, x)
        assert model.method.t == reference.method.t
        assert pickle.dumps(model.method.experts) == pickle.dumps(
            reference.method.experts
        )


def test_tiny_miscoverage_retains_scalar_error_and_state():
    pytest.importorskip("aberrant_rs")
    models = [
        ScoreCalibrator("saocp", alpha=1e-20, backend=b) for b in ("python", "rust")
    ]
    for model in models:
        with pytest.raises(ZeroDivisionError):
            model.update(0, -1.0)
        assert model.history.count == 0
    assert pickle.dumps(models[0].method.experts) == pickle.dumps(
        models[1].method.experts
    )


def test_direct_history_keeps_integer_range_and_types():
    pytest.importorskip("aberrant_rs")
    history = ScoreHistory(2)
    history.push(-1)
    history.push(2**53)
    assert history.spread(2) == 2**53 + 1
    assert all(type(x) is int for x in history.recent(2))


def test_conformal_quantile_beta_above_one_skips_window_copy(monkeypatch):
    pytest.importorskip("aberrant_rs")
    empty_rs = ScoreHistory(10, backend="rust")
    empty_py = ScoreHistory(10, backend="python")
    for beta in (1.0 + 1e-15, 1.5, 2, math.inf, 1e308, math.nan):
        assert (
            empty_rs.conformal_quantile(beta).hex()
            == empty_py.conformal_quantile(beta).hex()
        )

    history = ScoreHistory(10, backend="rust")
    reference = ScoreHistory(10, backend="python")
    for value in (1.0, 2.0, 3.0):
        history.push(value)
        reference.push(value)

    for bad_beta, exc in (
        (math.nan, ValueError),
        (math.inf, OverflowError),
        (1e308, OverflowError),
    ):
        with pytest.raises(exc):
            reference.conformal_quantile(bad_beta)
        with pytest.raises(exc):
            history.conformal_quantile(bad_beta)

    def fail_copy(self):
        raise AssertionError("window_sorted should not be copied for beta > 1.0")

    monkeypatch.setattr(ScoreHistory, "window_sorted", property(fail_copy))
    for beta in (1.0 + 1e-15, 1.5, 2, math.inf):
        assert empty_rs.conformal_quantile(beta) == math.inf
    for beta in (1.0 + 1e-15, 1.5, 2):
        assert history.conformal_quantile(beta) == math.inf


def test_native_thresholds_edge_cases():
    rs = pytest.importorskip("aberrant_rs")
    empty = rs.CalibrationWindow(3, 5)
    assert [
        x.hex() for x in empty.thresholds([0.1, 1.0, -0.5, -math.inf], 0.0, False)
    ] == [
        math.inf.hex(),
        (-math.inf).hex(),
        math.inf.hex(),
        math.inf.hex(),
    ]
    assert [
        x.hex() for x in empty.thresholds([0.1, 1.0, -0.5, -math.inf], 0.0, True)
    ] == [
        (0.0).hex(),
        (-0.0).hex(),
        (0.0).hex(),
        (0.0).hex(),
    ]

    zero = rs.CalibrationWindow(3, 5)
    zero.push(0.0, 0.0)
    alphas = [0.1, 0.5, 1.0, -0.5, math.inf]
    py_zero = ScoreHistory(3, backend="python")
    py_zero.push(0.0)

    def aggregate_expected(history, cap):
        out = []
        for alpha in alphas:
            q = history.conformal_quantile(1 - alpha)
            out.append((q if math.isfinite(q) else (cap if q > 0 else -cap)).hex())
        return out

    assert [x.hex() for x in zero.thresholds(alphas, 0.0, False)] == [
        py_zero.cap(py_zero.conformal_quantile(1 - a)).hex() for a in alphas
    ]
    assert [x.hex() for x in zero.thresholds(alphas, 0.0, True)] == aggregate_expected(
        py_zero, 0.0
    )

    window = rs.CalibrationWindow(3, 5)
    py_window = ScoreHistory(3, backend="python")
    for score in (1.0, 2.0, 3.0):
        window.push(score, 3.0)
        py_window.push(score)
    assert [x.hex() for x in window.thresholds(alphas, 3.0, False)] == [
        py_window.cap(py_window.conformal_quantile(1 - a)).hex() for a in alphas
    ]
    assert [
        x.hex() for x in window.thresholds(alphas, 3.0, True)
    ] == aggregate_expected(py_window, 3.0)
    for aggregate in (False, True):
        with pytest.raises(ValueError):
            window.thresholds([math.nan], 3.0, aggregate)
        for bad_alpha in (-math.inf, -1e308):
            with pytest.raises(OverflowError):
                window.thresholds([bad_alpha], 3.0, aggregate)


@pytest.mark.parametrize("method", ["nexcp", "belief", "cpcp"])
def test_active_backend_checks_method_scores_native(method):
    pytest.importorskip("aberrant_rs")
    calibrator = ScoreCalibrator(method, alpha=0.1, window_size=25)
    assert calibrator.active_backend == "rust"
    calibrator.method.scores._native = None
    assert calibrator.active_backend == "python"


def test_sorted_scores_legacy_unpickling_and_atomic_replay(monkeypatch):
    pytest.importorskip("aberrant_rs")

    for extra in ({}, {"_weights": []}):
        legacy = SortedScores.__new__(SortedScores)
        legacy.__setstate__(
            {
                "max_len": 4,
                "items": [(1.0, 0)],
                "_recent": deque([1.0]),
                "n": 1,
                **extra,
            }
        )
        assert legacy.backend == "auto"
        assert legacy._native is None
        assert legacy._weights == []
        assert legacy.items == [(1.0, 0)]
        assert list(legacy._recent) == [1.0]

        round_tripped = pickle.loads(pickle.dumps(legacy))
        assert round_tripped.backend == "auto"
        assert round_tripped._native is None
        assert round_tripped._weights == []
        assert round_tripped.items == [(1.0, 0)]
        assert list(round_tripped._recent) == [1.0]

    weighted = SortedScores.__new__(SortedScores)
    weighted.__setstate__(
        {
            "max_len": 4,
            "_weights": [1.0, 0.5, 0.25, 0.125],
            "items": [(1.0, 0), (2.0, 1)],
            "_recent": deque([1.0, 2.0]),
            "n": 2,
        }
    )
    assert weighted.backend == "auto"
    assert weighted._native is not None
    assert weighted._native.recent() == [1.0, 2.0]
    assert weighted.items == []
    assert list(weighted._recent) == []

    nonfinite = SortedScores.__new__(SortedScores)
    nonfinite.__setstate__(
        {
            "backend": "auto",
            "max_len": 4,
            "_weights": [1.0, 0.5, 0.25, 0.125],
            "items": [(1.0, 0)],
            "_recent": deque([1.0, math.nan]),
            "n": 2,
        }
    )
    assert nonfinite._native is None
    assert nonfinite.items == [(1.0, 0)]
    assert math.isnan(list(nonfinite._recent)[1])

    class FailingWindow:
        def __init__(self, size, weights):
            self.calls = 0

        def push(self, score):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("boom")

    class FakeModule:
        WeightedWindow = FailingWindow

    monkeypatch.setattr(backend, "rust_module", lambda: FakeModule)
    failing = SortedScores.__new__(SortedScores)
    with pytest.raises(ValueError, match="boom"):
        failing.__setstate__(
            {
                "backend": "auto",
                "max_len": 4,
                "_weights": [1.0, 0.5],
                "items": [(1.0, 0), (2.0, 1)],
                "_recent": deque([1.0, 2.0]),
                "n": 2,
            }
        )
    assert failing._native is None
    assert failing.items == [(1.0, 0), (2.0, 1)]
    assert list(failing._recent) == [1.0, 2.0]
