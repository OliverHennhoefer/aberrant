"""Cross-backend replay of online ranks, decayed digests and SVM adaptation."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.model.stat import OnlineCOPOD, OnlineECOD
from aberrant.model.stat._tail_reference import _SketchReference
from aberrant.model.svm import AdaptiveOneClassSVM


def _events(width, size):
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(size, width))
    # Equal ranks, zero skew, synchronized and staggered digest merges.
    rows[:, 0] = np.round(rows[:, 0])
    rows[:9] = 4.0
    rows[40:80] = np.round(rows[40:80])
    rows[120:155] += 1e6
    rows[210:245] = rows[0]
    for i, row in enumerate(rows):
        event = {str(j): x for j, x in enumerate(row.tolist())}
        yield dict(reversed(event.items())) if i % 2 else event


def _switch(model, monkeypatch):
    state = pickle.dumps(model)
    if model.active_backend == "python":
        restored = pickle.loads(state)
        assert restored.active_backend == "rust"
    else:
        with monkeypatch.context() as patch:
            patch.setattr(backend, "rust_module", lambda: None)
            restored = pickle.loads(state)
            assert restored.active_backend == "python"
    return restored


@pytest.mark.parametrize("cls", [OnlineECOD, OnlineCOPOD, AdaptiveOneClassSVM])
def test_explicit_and_unavailable_backend(cls, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    model = cls()
    model.learn_one({"x": 1.0})
    assert model.active_backend == "python"
    assert cls(backend="python").active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust")
    with pytest.raises(ValueError, match="backend"):
        cls(backend="unsupported")


@pytest.mark.parametrize("cls", [OnlineECOD, OnlineCOPOD])
@pytest.mark.parametrize("aggregation", ["paper", "pyod"])
@pytest.mark.parametrize("memory", ["window", "sketch", "hybrid"])
@pytest.mark.parametrize("tail", ["empirical", "pareto"])
def test_tail_scores_and_attributions(cls, aggregation, memory, tail, monkeypatch):
    pytest.importorskip("aberrant_rs")
    params = {
        "memory": memory,
        "aggregation": aggregation,
        "warm_up": 3,
        "tail": tail,
        "time_key": "t",
        "window_size": 13 if memory != "sketch" else None,
        "compression": 12.0 if memory != "window" else None,
        "half_life": 29.0 if memory != "window" else None,
        "tail_quantile": 0.82 if tail == "pareto" else None,
    }
    reference = cls(**params, backend="python")
    native = cls(**params)
    assert native.active_backend == "rust"
    for i, event in enumerate(_events(3, 312)):
        event["t"] = float(i)
        if i in (8, 13, 156, 162):
            native = _switch(native, monkeypatch)
        assert reference.readiness == native.readiness
        assert reference.score_one(event) == native.score_one(event)
        assert reference.attribute_one(event) == native.attribute_one(event)
        reference.learn_one(event)
        native.learn_one(event)
    with pytest.raises(ValidationError):
        native.learn_one({**event, "t": -1.0})
    assert native.attribute_one({**event, "t": 400.0}) == reference.attribute_one(
        {**event, "t": 400.0}
    )
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize("half_life", [None, 0.125, 19.0])
def test_digest_columns_and_queries_after_alternating_merges(half_life):
    pytest.importorskip("aberrant_rs")
    params = {
        "n_features": 9,
        "compression": 10.0,
        "half_life": half_life,
        "buffer_size": 16,
    }
    reference = _SketchReference(**params, backend="python")
    native = _SketchReference(**params, backend="rust")
    for event in _events(9, 320):
        row = np.array([event[str(j)] for j in range(9)])
        for a, b in zip(reference._masses(row), native._masses(row), strict=True):
            np.testing.assert_array_equal(a, b)
        reference.learn(row)
        native.learn(row)
        if not reference._buffered:
            for a, b in zip(reference._centroids, native._centroids, strict=True):
                for left, right in zip(a.arrays(), b.arrays(), strict=True):
                    np.testing.assert_array_equal(left, right)
        for key in ("_mean", "_m2", "_m3"):
            np.testing.assert_array_equal(getattr(reference, key), getattr(native, key))


@pytest.mark.parametrize("width", [1, 8, 19, 129])
@pytest.mark.parametrize("buffer_size", [10, 73])
def test_svm_adapts_with_identical_draws_and_evictions(width, buffer_size, monkeypatch):
    pytest.importorskip("aberrant_rs")
    params = {"seed": 2**64 - 1, "sv_budget": 7, "buffer_size": buffer_size}
    reference = AdaptiveOneClassSVM(**params, backend="python")
    native = AdaptiveOneClassSVM(**params)
    assert native.active_backend == "rust"
    for i, event in enumerate(_events(width, 261)):
        if i in (37, 61):
            native = _switch(native, monkeypatch)
        assert native.rng.active_backend == native.active_backend
        assert reference.score_one(event) == native.score_one(event)
        reference.learn_one(event)
        native.learn_one(event)
        assert reference.rng.key == native.rng.key
        assert reference.rng.state == native.rng.state
        assert reference.feature_stats == native.feature_stats
        assert reference.gamma == native.gamma
        assert reference.rho == native.rho
        assert reference.alpha == native.alpha
        assert reference.birth_sample == native.birth_sample
        np.testing.assert_array_equal(reference.K_sv, native.K_sv)
        np.testing.assert_array_equal(reference._support_matrix, native._support_matrix)
    with pytest.raises(ValidationError):
        native.learn_one({"bad": np.nan})
    native.reset()
    assert native.rng.state == reference.clone().rng.state


def test_native_shape_checks_and_expiration_are_atomic():
    rs = pytest.importorskip("aberrant_rs")
    window = rs.TailWindow([[1.0], [2.0]])
    with pytest.raises(ValueError):
        window.learn([3.0, 4.0], [1.0, 1.0])
    assert window.row(0) == [1.0]
    assert window.row(1) == [2.0]
    values = np.arange(4.0)
    with pytest.raises(ValueError):
        rs.svm_update(values, values, values, 2, values[:3])
    np.testing.assert_array_equal(values, np.arange(4.0))
