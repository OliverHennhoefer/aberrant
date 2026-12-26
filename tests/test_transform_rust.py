"""Streaming transforms and rollback with both numerical backends."""

import math
import pickle
from collections import UserDict

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.transform import (
    IncrementalPCA,
    MinMaxScaler,
    RandomProjection,
    RollingRobustScaler,
    StandardScaler,
)


def _switch(model, monkeypatch):
    state = pickle.dumps(model)
    if model.active_backend == "rust":
        with monkeypatch.context() as patch:
            patch.setattr(backend, "rust_module", lambda: None)
            result = pickle.loads(state)
            assert result.active_backend == "python"
            return result
    result = pickle.loads(state)
    assert result.active_backend == "rust"
    return result


_SCALERS = [
    (StandardScaler, {}),
    (StandardScaler, {"with_std": False}),
    (MinMaxScaler, {}),
    (MinMaxScaler, {"feature_range": (-2.2, 0.12), "clip": True}),
    (RollingRobustScaler, {"window_size": 7, "warm_up": 3}),
    (RollingRobustScaler, {"window_size": 64, "fallback_scale": 0.2}),
]
_PROJECTIONS = [
    (RandomProjection, {"seed": 13}),
    (IncrementalPCA, {"warm_up": 11}),
    (IncrementalPCA, {"warm_up": 11, "forgetting_factor": 0.15, "tol": 3.0}),
]


@pytest.mark.parametrize(("cls", "params"), _SCALERS)
def test_scaler_values_transaction_and_replay(cls, params, monkeypatch):
    pytest.importorskip("aberrant_rs")
    native = cls(**params)
    reference = cls(**params, backend="python")
    assert native.active_backend == "rust"
    events = np.random.default_rng(42).standard_normal((370, 7)).tolist()
    for i, raw in enumerate(events):
        if i in (0, 7, 82, 141):
            native = _switch(native, monkeypatch)
        event = {str(j): v for j, v in enumerate(raw) if i == 0 or (i + j) % 3}
        if i % 7 == 1:
            event = UserDict(event)
        if i % 9 == 2:
            event = {k: str(v) for k, v in event.items()}
        if i % 11 == 5:
            event = {k: np.float32(v) for k, v in event.items()}
        assert native.transform_one(event) == reference.transform_one(event)
        assert reference.readiness == native.readiness
        if i % 43 == 0:
            previous = pickle.dumps(native)
            with (
                pytest.raises(RuntimeError, match="downstream"),
                native.learning_transaction(event),
            ):
                native.learn_one(event)
                raise RuntimeError("downstream")
            assert pickle.dumps(native) == previous
        reference.learn_one(event)
        native.learn_one(event)
        assert native.__getstate__() == reference.__getstate__() | {"backend": "auto"}
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize(("cls", "params"), _SCALERS)
def test_scaler_fallback_validates_before_writes_and_does_not_change_order(cls, params):
    pytest.importorskip("aberrant_rs")
    native = cls(backend="rust", **params)
    native.learn_one({"x": 0.2, "y": 1.0})
    before = pickle.dumps(native)
    for invalid in (math.inf, math.nan, object()):
        with pytest.raises(ValidationError):
            native.learn_one({"x": 100.0, "y": invalid})
        with pytest.raises(ValidationError):
            native.transform_one({"x": 100.0, "y": invalid})
    with pytest.raises(ValidationError, match="not been seen"):
        native.transform_one({"x": 2.5, "unseen": 1.0})
    assert list(native.transform_one({"y": -4.0, "x": 1.0})) == ["y", "x"]
    assert pickle.dumps(native) == before


@pytest.mark.parametrize("with_std", [False, True])
def test_standard_counts_remain_python_integers(with_std):
    pytest.importorskip("aberrant_rs")
    scaler = StandardScaler(with_std=with_std)
    scaler.learn_one({"x": 0.0, "y": 0.0})
    scaler.counts["y"] = 2**80
    scaler.learn_one({"x": 1.0, "y": 1.0})
    assert scaler.counts == {"x": 2, "y": 2**80 + 1}
    assert scaler.means == {"x": 0.5, "y": 1.0 / (2**80 + 1)}


@pytest.mark.parametrize("width", [4, 13, 51])
@pytest.mark.parametrize(("cls", "params"), _PROJECTIONS)
def test_projection_schema_and_components(cls, params, width, monkeypatch):
    pytest.importorskip("aberrant_rs")
    native = cls(n_components=4, **params)
    reference = cls(backend="python", n_components=4, **params)
    assert native.active_backend == "rust"
    stream = np.random.default_rng(123).standard_normal((219, width))
    for i, values in enumerate(stream):
        if i in (3, 7, 80, 134):
            native = _switch(native, monkeypatch)
        event = {
            str(j): v for j, v in enumerate(values if i % 5 == 1 else values.tolist())
        }
        if i % 3 == 2:
            event = dict(reversed(event.items()))
        reference.learn_one(event)
        native.learn_one(event)
        assert native.feature_names == reference.feature_names
        assert native.readiness == reference.readiness
        assert native.transform_one(event) == reference.transform_one(event)
        if cls is RandomProjection:
            np.testing.assert_array_equal(native.random_matrix, reference.random_matrix)
        else:
            np.testing.assert_array_equal(native.vectors, reference.vectors)
            np.testing.assert_array_equal(native.values, reference.values)
    before = pickle.dumps(native)
    with pytest.raises(ValidationError, match="missing"):
        native.transform_one({"other": 2.0})
    with pytest.raises(ValidationError, match="finite"):
        native.learn_one({**event, "1": float("inf")})
    assert before == pickle.dumps(native)


@pytest.mark.parametrize(
    ("cls", "params"),
    _SCALERS + [(cls, {"n_components": 2, **kw}) for cls, kw in _PROJECTIONS],
)
def test_unavailable_numeric_transform_backend(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="unavailable", **params)


def test_native_rank_update_rejects_bad_buffers():
    rs = pytest.importorskip("aberrant_rs")
    out = np.ones((3, 3))
    with pytest.raises(ValueError):
        rs.pca_matrix(np.ones(3), np.ones(2), 0.5, None, out)
    with pytest.raises(ValueError):
        rs.pca_matrix(np.ones(3), np.ones(3), 0.5, 2.0, out)
    np.testing.assert_array_equal(out, np.ones((3, 3)))
