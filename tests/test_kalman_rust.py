"""Cross-backend Kalman forecasts and their intermediate innovations."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.forecast import KalmanForecaster
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize("learn_ratios", [True, False])
@pytest.mark.parametrize(
    "spec",
    [
        {"horizon": 1},
        {"horizon": 3, "level_ratio": 0.0, "slope_ratio": 0.0},
        {"horizon": 24, "season_length": 7, "season_ratio": 0.05},
        {"horizon": 12, "season_length": 12, "slope_ratio": 0.002, "ratio_rate": 0.25},
        {"horizon": 64, "season_length": 24, "harmonics": 4, "slope_ratio": 0.01},
        {"horizon": 3, "season_length": 2, "min_scale": 2.0, "season_ratio": 0.0},
    ],
)
def test_kalman_innovations_and_forecasts(spec, learn_ratios, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = KalmanForecaster(**spec, learn_ratios=learn_ratios)
    reference = KalmanForecaster(**spec, learn_ratios=learn_ratios, backend="python")
    assert model.active_backend == "rust"
    for i, noise in enumerate(np.random.default_rng(42).standard_normal(240).tolist()):
        if i in (0, 5, 45, 91):
            model = switch_backend(model, monkeypatch)
        value = None
        observed = i % 29 >= 2 and not 99 < i < 145
        if spec.get("harmonics") == 4 and i < 24:
            # Spread early observations across the full seasonal cycle.
            observed = i % 2 == 0
        if observed:
            value = 0.0 if i < 32 else math.sin(2 * i * math.pi / 7) + noise / 4
            if i == 71:
                value = 1e7
        model.learn_one(value)
        reference.learn_one(value)
        assert reference.readiness == model.readiness
        assert reference.forecast_one() == model.forecast_one()
        assert reference.ratios == model.ratios
        assert reference._variance == model._variance
        for name in (
            "_state",
            "_diffuse",
            "_covariance",
            "_log_ratios",
            "_squares",
            "_tangent_state",
            "_tangent_covariance",
        ):
            np.testing.assert_array_equal(
                getattr(model, name), getattr(reference, name), err_msg=f"{name} at {i}"
            )
    assert model.active_backend == "rust"
    assert model.forecast_one() is not None
    before = pickle.dumps(model)
    with pytest.raises(ValidationError):
        model.learn_one(math.inf)
    with pytest.raises(OverflowError):
        model.learn_one(-1e200)
    assert pickle.dumps(model) == before
    model.reset()
    assert model.readiness == reference.clone().readiness
    assert model.ratios == reference.clone().ratios


def test_kalman_backend_is_optional(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert KalmanForecaster().active_backend == "python"
    with pytest.raises(ImportError):
        KalmanForecaster(backend="rust")
    with pytest.raises(ValueError, match="backend"):
        KalmanForecaster(backend="unknown")


def test_kalman_native_shape_validation():
    rs = pytest.importorskip("aberrant_rs")
    matrix = np.eye(2)
    with pytest.raises(ValueError):
        rs.kalman_predict(matrix, np.ones(3), None)
    with pytest.raises(ValueError):
        rs.kalman_predict(matrix[np.newaxis, :, :], np.ones(2), [0, 1])
    np.testing.assert_array_equal(matrix, np.eye(2))
    assert rs.finite_arrays((np.empty((0, 2)), matrix))
    assert not rs.finite_arrays((matrix, np.array([1.0, np.inf])))


def test_early_gaps_keep_the_same_diffuse_initialization():
    pytest.importorskip("aberrant_rs")
    options = {"horizon": 24, "season_length": 24, "harmonics": 4, "slope_ratio": 0.001}
    python = KalmanForecaster(**options, backend="python")
    native = KalmanForecaster(**options, backend="rust")
    # Two early gaps can delay identification. Preserve the reference decision
    # even on BLAS builds where a diffuse component persists beyond warm-up.
    for i in range(120):
        value = None if i % 43 in (1, 2) else math.sin(i / 2)
        python.learn_one(value)
        native.learn_one(value)
        assert native.readiness == python.readiness
        assert native.forecast_one() == python.forecast_one()
        np.testing.assert_array_equal(native._diffuse, python._diffuse)
        np.testing.assert_array_equal(native._state, python._state)
