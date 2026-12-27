"""Event order, optional ranking metrics and range curves in both backends."""

import math
import pickle
from collections import UserDict

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.evaluate import PrequentialEvaluator, vus
from aberrant.exceptions import MissingOptionalDependencyError
from aberrant.model import NullModel, RandomModel
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize("window", [None, 1, 7, 128])
def test_prequential_trace_omits_warmup_and_missing_labels(window, monkeypatch):
    pytest.importorskip("aberrant_rs")
    pytest.importorskip("sklearn.metrics")

    def make(impl):
        return PrequentialEvaluator(
            RandomModel(seed=44, backend="python"),
            warm_up=3,
            metrics=True,
            metric_window_size=window,
            measure_time=False,
            backend=impl,
        )

    reference = make("python")
    native = make("auto")
    assert native.active_backend == "rust"
    assert native.model.active_backend == "python"
    for i in range(260):
        if i in (0, 10, 35, 142):
            native = switch_backend(native, monkeypatch)
        x = {"a": float(i), "b": -0.0}
        if i % 7 == 0:
            x = UserDict(x)
        if i % 11 == 0:
            x["a"] = np.int32(i)
        y = None if i % 5 == 1 else i % 2
        assert reference.update(x, y) == native.update(x, y)
        if i % 17 == 0:
            assert reference.result() == native.result()
    assert reference.result() == native.result()


@pytest.mark.parametrize("n", [1, 2, 7, 8, 17, 125, 129, 257, 4101, 9409])
@pytest.mark.parametrize("ties", [True, False])
def test_average_precision_and_roc_match_sklearn_bit_for_bit(n, ties):
    rs = pytest.importorskip("aberrant_rs")
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(n)
    for k in range(4):
        labels = rng.integers(0, 2, n).tolist()
        scores = rng.standard_normal(n)
        if ties:
            scores = np.round(scores, k - 1)
        if k == 1:
            scores[:] = 0.0
            scores[::2] = -0.0
        pairs = list(zip(labels, scores.tolist(), strict=True))
        ap, auc, rate = rs.ranking_metrics(pairs, backend.reduction_block())
        assert rate == sum(labels) / n
        assert ap == (
            float(metrics.average_precision_score(labels, scores))
            if sum(labels)
            else None
        )
        assert auc == (
            float(metrics.roc_auc_score(labels, scores))
            if 0 < sum(labels) < n
            else None
        )


@pytest.mark.parametrize(
    ("n", "margin", "thresholds"),
    [
        (2, 0, 2),
        (4, 7, 25),
        (29, 27, 17),
        (80, 1, 300),
        (119, 50, 5),
        (1001, 45, 250),
        (10012, 12, 1000),
    ],
)
@pytest.mark.parametrize("ties", [True, False])
def test_range_curves_overlap_and_series_boundaries(n, margin, thresholds, ties):
    pytest.importorskip("aberrant_rs")
    rng = np.random.default_rng(n)
    labels = (rng.random(n) < 0.11).astype(float)
    labels[0] = 1.0
    labels[1] = 0.0
    scores = rng.standard_normal(n)
    if ties:
        scores = np.round(scores, 1)
    for direction in (1, -1):
        params = {"window_size": margin, "thresholds": thresholds}
        expected = vus(
            labels[::direction], scores[::direction], backend="python", **params
        )
        assert (
            vus(labels[::direction], scores[::direction], backend="rust", **params)
            == expected
        )


def test_range_curves_sparse_max_margin_fallback_and_frozen():
    rs = pytest.importorskip("aberrant_rs")
    n = 2000
    rng = np.random.default_rng(314)
    labels = np.zeros(n, dtype=float)
    labels[100:115] = 1.0
    labels[900:910] = 1.0
    labels[1700:1720] = 1.0
    scores = np.round(rng.standard_normal(n), 2)
    scores[50:60] = -0.0
    scores[102:106] = 0.0
    scores[905:908] = -0.0
    assert vus(labels, scores, window_size=60, thresholds=100, backend="rust") == vus(
        labels, scores, window_size=60, thresholds=100, backend="python"
    )

    grid = np.sort(scores)[::-1][np.linspace(0, n - 1, 100).astype(int)]
    full = rs.RangeCurves(labels, scores, grid, max_margin=None)
    compact = rs.RangeCurves(labels, scores, grid, max_margin=8)
    zero = rs.RangeCurves(labels, scores, grid, max_margin=0)
    dense = rs.RangeCurves(labels, scores, grid, max_margin=n * 2)
    with pytest.raises(AttributeError):
        compact.extra = 1  # type: ignore[attr-defined]

    def fetch(curves, margin):
        tpr = np.empty(len(grid) + 2)
        fpr = np.empty_like(tpr)
        precision = np.empty(len(grid) + 1)
        curves.curve(margin, tpr, fpr, precision)
        return tpr, fpr, precision

    for margin in (0, 1, 4, 8, 9, 25):
        expected = fetch(full, margin)
        for curves in (compact, zero, dense):
            actual = fetch(curves, margin)
            for got, want in zip(actual, expected, strict=True):
                assert np.array_equal(got, want)


def test_native_event_validation_and_callback_isolation():
    pytest.importorskip("aberrant_rs")

    def policy(event, score):
        event.clear()
        return score is not None

    evaluator = PrequentialEvaluator(
        NullModel(backend="python"),
        backend="rust",
        learn_filter=policy,
        learn_policy_name="clear",
        measure_time=False,
    )
    sample = {"x": 1.0}
    assert evaluator.update(sample, 1).learned
    assert sample == {"x": 1.0}
    before = evaluator.result()
    for x in ({}, {"": 1.0}, {3: 2.0}, {"x": math.inf}, {"x": object()}):
        with pytest.raises(ValueError):
            evaluator.update(x)
        assert evaluator.result() == before


def test_evaluation_backend_is_optional(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert PrequentialEvaluator(NullModel()).active_backend == "python"
    with pytest.raises(ImportError):
        PrequentialEvaluator(NullModel(), backend="rust")
    with pytest.raises(ImportError):
        vus([0, 1], [0.0, 1.0], window_size=1, backend="rust")
    with pytest.raises(ValueError, match="backend"):
        vus([0, 1], [0.0, 1.0], window_size=1, backend="invalid")


def test_evaluation_helpers_reject_invalid_shapes_and_thresholds():
    rs = pytest.importorskip("aberrant_rs")
    with pytest.raises(ValueError):
        rs.ranking_metrics([(0, math.nan)], 0)
    with pytest.raises(ValueError):
        rs.ranking_metrics([(2, 1.0)], 0)
    labels = np.array([0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        rs.RangeCurves(labels, labels, np.array([1.0, 0.0, 1.0]))
    curves = rs.RangeCurves(labels, labels, np.array([1.0, 0.0]))
    out = np.ones(4)
    with pytest.raises(ValueError):
        curves.curve(1, out, out, np.empty(2))
    precision = np.empty(3)
    precision.flags.writeable = False
    with pytest.raises(ValueError):
        curves.curve(1, out, out, precision)
    np.testing.assert_array_equal(out, np.ones(4))


def test_rust_evaluator_computes_metrics_and_pickles_without_sklearn(monkeypatch):
    rs = pytest.importorskip("aberrant_rs")

    def missing(_name):
        raise ModuleNotFoundError("sklearn")

    monkeypatch.setattr("aberrant.evaluate._metrics.import_module", missing)
    evaluator = PrequentialEvaluator(
        RandomModel(seed=7, backend="python"),
        metrics=True,
        backend="rust",
        measure_time=False,
    )
    events = [({"x": float(i)}, i % 2) for i in range(12)]
    records = list(evaluator.iter_evaluate(events))
    pairs = [(r.label, r.score) for r in records if r.label is not None]
    expected_ap, expected_auc, expected_rate = rs.ranking_metrics(
        pairs, backend.reduction_block()
    )
    result = evaluator.result()
    assert result.average_precision == expected_ap
    assert result.roc_auc == expected_auc
    assert result.metric_prevalence == expected_rate

    payload = pickle.dumps(evaluator)
    assert b"sklearn" not in payload
    restored = pickle.loads(payload)
    assert restored._ranking._ap is None
    assert restored._ranking._auc is None
    assert restored.result() == result

    extra = restored.update({"x": 12.0}, 1)
    pairs.append((extra.label, extra.score))
    updated_ap, updated_auc, updated_rate = rs.ranking_metrics(
        pairs, backend.reduction_block()
    )
    updated = restored.result()
    assert updated.average_precision == updated_ap
    assert updated.roc_auc == updated_auc
    assert updated.metric_prevalence == updated_rate


def test_unpickled_python_evaluator_raises_when_sklearn_missing(monkeypatch):
    pytest.importorskip("aberrant_rs")

    def missing(_name):
        raise ModuleNotFoundError("sklearn")

    monkeypatch.setattr("aberrant.evaluate._metrics.import_module", missing)
    evaluator = PrequentialEvaluator(
        RandomModel(seed=7, backend="python"),
        metrics=True,
        backend="auto",
        measure_time=False,
    )
    assert evaluator.active_backend == "rust"
    evaluator.update({"x": 0.0}, 0)
    evaluator.update({"x": 1.0}, 1)
    payload = pickle.dumps(evaluator)
    assert b"sklearn" not in payload

    monkeypatch.setattr(backend, "rust_module", lambda: None)
    restored = pickle.loads(payload)
    assert restored.active_backend == "python"
    with pytest.raises(MissingOptionalDependencyError, match="eval"):
        restored.result()
    with pytest.raises(MissingOptionalDependencyError, match="eval"):
        restored._ranking.snapshot(None)
