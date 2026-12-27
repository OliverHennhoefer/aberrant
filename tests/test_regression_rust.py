"""Online regression, RNG setup and covariance parity across checkpoints."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.forecast import (
    KNNRegressor,
    PassiveAggressiveRegressor,
    RandomFourierRegressor,
    RLSRegressor,
    SGDRegressor,
)
from aberrant.forecast import _regression as reg_mod
from aberrant.forecast.linear import rls_update
from tests.backend_helpers import switch_backend

_MODELS = [
    (RLSRegressor, {}),
    (RLSRegressor, {"fit_intercept": False, "forgetting": 0.93}),
    (SGDRegressor, {"warm_up": 7, "l2": 0.12}),
    (PassiveAggressiveRegressor, {"warm_up": 7, "epsilon": 0.25}),
    (RandomFourierRegressor, {"n_components": 13, "seed": 2**64 - 1, "warm_up": 8}),
    (KNNRegressor, {"k": 7, "window_size": 20, "warm_up": 6}),
    (KNNRegressor, {"k": 4, "window_size": 11, "weighted": True}),
]


@pytest.mark.parametrize(("cls", "params"), _MODELS)
@pytest.mark.parametrize("width", [1, 7, 13, 38])
def test_regressor_predictions_coefficients_and_checkpoints(
    cls, params, width, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    native = cls(**params)
    reference = cls(**params, backend="python")
    assert native.active_backend == "rust"
    stream = np.random.default_rng(42).standard_normal((233, width + 1))
    stream[76:112] = stream[48]
    for i, raw in enumerate(stream.tolist()):
        if i in (0, 5, 11, 15, 51, 67):
            native = switch_backend(native, monkeypatch)
        event = {str(j): v for j, v in enumerate(raw[:-1])}
        if i % 2:
            event = dict(reversed(event.items()))
        target = raw[0] * 2 + raw[-1]
        assert native.predict_one(event) == reference.predict_one(event)
        assert reference.readiness == native.readiness
        native.learn_one(event, target)
        reference.learn_one(event, target)
        assert native.feature_names == reference.feature_names
        assert native.n_samples_seen == reference.n_samples_seen
        assert native._mae == reference._mae
        if not i % 9:
            left = native.__getstate__()
            right = reference.__getstate__()
            for key, expected in right.items():
                if isinstance(expected, np.ndarray):
                    np.testing.assert_array_equal(left[key], expected, strict=True)
    before = pickle.dumps(native)
    with pytest.raises(ValidationError):
        native.learn_one(event, math.nan)
    with pytest.raises(ValidationError):
        native.learn_one({**event, "0": math.inf}, 1.0)
    assert pickle.dumps(native) == before
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize(("cls", "params"), _MODELS)
def test_regressors_import_without_rust(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="unsupported", **params)


@pytest.mark.parametrize("size", [1, 5, 17, 75])
def test_rls_joseph_covariance_preserves_every_entry(size):
    rs = pytest.importorskip("aberrant_rs")
    rng = np.random.default_rng(3)
    weights = np.zeros(size)
    covariance = np.eye(size) * 1e6
    for _ in range(130):
        z = rng.standard_normal(size)
        args = (weights, covariance, z, rng.normal(), 0.975)
        reference = rls_update(*args)
        native = rls_update(*args, rust=rs)
        for actual, expected in zip(native, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
        _, weights, covariance = reference
    with pytest.raises(ValueError):
        rs.rls_reduce(covariance, z, z, np.ones((size, size + 1)))


def test_native_regression_overflow_does_not_commit_any_arrays():
    rs = pytest.importorskip("aberrant_rs")
    weights = np.ones(4)
    squares = np.zeros(4)
    out = np.ones(4)
    accum = np.ones(4)
    with pytest.raises(OverflowError, match="Regression arithmetic"):
        rs.sgd_step(
            weights, squares, np.full(4, 1e305), 2.0, (0.1, 1.35, 0.0), (out, accum)
        )
    np.testing.assert_array_equal(out, weights)
    np.testing.assert_array_equal(accum, weights)


def test_rls_overflow_during_symmetrization_rejects_the_update():
    rs = pytest.importorskip("aberrant_rs")
    covariance = np.array([[1.0e308]])
    for module in (None, rs):
        with pytest.raises(OverflowError, match="Regression arithmetic"):
            rls_update(np.zeros(1), covariance, np.zeros(1), 0.0, 1.0, rust=module)
        assert covariance[0, 0] == 1.0e308


def test_knn_regressor_does_not_mutate_before_commit(monkeypatch):
    pytest.importorskip("aberrant_rs")

    model = KNNRegressor(k=2, window_size=4, warm_up=3, backend="rust")
    for i in range(4):
        model.learn_one({"x": float(i)}, float(i))

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected blend failure")

    monkeypatch.setattr(reg_mod, "blend", boom)
    with pytest.raises(RuntimeError, match="injected blend failure"):
        model.learn_one({"x": 10.0}, 10.0)
    assert model._size == 4
    assert model.predict_one({"x": 1.0}) is not None


def test_vector_shape_errors_precede_readonly_checks():
    rs = pytest.importorskip("aberrant_rs")
    values = np.arange(6.0)
    out = values[::-2]
    out.flags.writeable = False
    x = values[::2]
    with pytest.raises(ValueError, match="shapes"):
        rs.regression_scale(x, x[:, None], x, out)
    with pytest.raises(BufferError, match="read-only"):
        rs.regression_scale(x, x, x, out)
    np.testing.assert_array_equal(values, np.arange(6.0))


def test_vector_outputs_can_overlap_their_inputs():
    rs = pytest.importorskip("aberrant_rs")
    values = np.arange(8.0)
    view = values[::2]
    expected = (view - 1.0) / 2.0
    rs.regression_scale(view, np.ones(4), np.full(4, 2.0), view[::-1])
    np.testing.assert_array_equal(view[::-1], expected)
    np.testing.assert_array_equal(values[1::2], [1.0, 3.0, 5.0, 7.0])
