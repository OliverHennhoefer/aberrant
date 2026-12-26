"""Exact splits, leaf updates and online bagging across both backends."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.forecast import AdaptiveRandomForestRegressor, HoeffdingTreeRegressor
from tests.backend_helpers import switch_backend

_MODELS = [
    (HoeffdingTreeRegressor, {}),
    (
        AdaptiveRandomForestRegressor,
        {"seed": 7, "n_models": 3, "max_features": 2, "lambda_value": 2.5},
    ),
]


def _check_nodes(candidate, reference):
    if reference is None:
        assert candidate is None
        return
    for actual, expected in zip(candidate, reference, strict=True):
        assert type(actual) is type(expected)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(left, right, strict=True)


@pytest.mark.parametrize(("cls", "params"), _MODELS)
@pytest.mark.parametrize("mode", ["mean", "linear", "adaptive"])
@pytest.mark.parametrize("bins", [3, 16])
def test_exact_tree_growth_and_feature_draws(cls, params, mode, bins, monkeypatch):
    pytest.importorskip("aberrant_rs")
    config = {
        **params,
        "warm_up": 12,
        "grace_period": 11,
        "delta": 0.1,
        "tau": 0.3,
        "max_depth": 4,
        "n_bins": bins,
        "leaf_prediction": mode,
    }
    reference = cls(**config, backend="python")
    native = cls(**config)
    assert native.active_backend == "rust"
    stream = np.random.default_rng(42).standard_normal((390, 5))
    stream[102:126] += 4.0
    for i, (a, b, c, d, noise) in enumerate(stream.tolist()):
        if i in (0, 7, 92, 116):
            native = switch_backend(native, monkeypatch)
        row = {"a": a, "b": b, "c": c, "d": d}
        y = (1.0 if a > 0 else -1.0) * (1 if i < 240 else -1) + noise * 0.05
        assert native.predict_one(row) == reference.predict_one(row)
        native.learn_one(row, y)
        reference.learn_one(row, y)
        assert reference.readiness == native.readiness
        if cls is AdaptiveRandomForestRegressor:
            if reference._rng is not None:
                assert reference._rng.state == native._rng.state
                assert native.active_backend == native._rng.active_backend
            assert reference.n_drifts == native.n_drifts
            assert all(
                d.active_backend == native.active_backend
                for d in native._drifts + native._warnings
            )
            if i in (14, 52, 174, 389):
                for left, right in zip(
                    native._trees + native._backgrounds,
                    reference._trees + reference._backgrounds,
                    strict=True,
                ):
                    _check_nodes(left, right)
        else:
            assert native.n_leaves == reference.n_leaves
            if i in (14, 52, 174, 389):
                _check_nodes(native._nodes, reference._nodes)
    before = pickle.dumps(native)
    with pytest.raises(OverflowError):
        native.learn_one(row, 1e305)
    assert pickle.dumps(native) == before
    native.reset()
    assert native.n_samples_seen == 0


def test_replacement_and_warning_windows_follow_same_sequence():
    pytest.importorskip("aberrant_rs")
    options = {
        "leaf_prediction": "mean",
        "seed": 0,
        "n_models": 3,
        "max_features": 2,
        "warning_delta": 0.1,
        "drift_delta": 0.05,
        "grace_period": 30,
    }
    native = AdaptiveRandomForestRegressor(**options, backend="rust")
    reference = AdaptiveRandomForestRegressor(**options, backend="python")
    for i, (a, b) in enumerate(
        np.random.default_rng(1).uniform(-1, 1, size=(1650, 2)).tolist()
    ):
        row = {"a": a, "b": b}
        target = (1.0 if a > 0 else -1.0) * (1 if i < 800 else -1)
        native.learn_one(row, target)
        reference.learn_one(row, target)
        assert native.n_drifts == reference.n_drifts
        assert native.predict_one(row) == reference.predict_one(row)
        if reference._rng is not None:
            assert native._rng.state == reference._rng.state
            assert [(d.width, d.estimation, d.variance) for d in native._drifts] == [
                (d.width, d.estimation, d.variance) for d in reference._drifts
            ]
    assert native.n_drifts > 0


@pytest.mark.parametrize(("cls", "params"), _MODELS)
def test_tree_regression_optional_dependency(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="other", **params)


def test_legacy_forest_preserves_the_draw_position_without_an_explicit_seed():
    pytest.importorskip("aberrant_rs")
    model = AdaptiveRandomForestRegressor(
        n_models=2, seed=None, warm_up=3, backend="python"
    )
    for i in range(10):
        model.learn_one({"x": float(i), "y": -float(i)}, i / 2)
    state = model.__getstate__()
    del state["backend"]
    resumed = AdaptiveRandomForestRegressor.__new__(AdaptiveRandomForestRegressor)
    resumed.__setstate__(pickle.loads(pickle.dumps(state)))
    assert resumed.active_backend == resumed._rng.active_backend == "rust"
    assert resumed._rng.key == model._rng.key
    assert resumed._rng.state == model._rng.state
    for i in range(10, 40):
        event = {"x": float(i), "y": -float(i)}
        assert resumed.predict_one(event) == model.predict_one(event)
        model.learn_one(event, i / 2)
        resumed.learn_one(event, i / 2)
        assert resumed._rng.state == model._rng.state
