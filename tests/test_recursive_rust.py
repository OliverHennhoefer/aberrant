"""Recursive forecasts, fitted histories and seeded reservoir replay."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.forecast import AutoRegressive, EchoStateForecaster
from tests.backend_helpers import switch_backend

_MODELS = [
    (AutoRegressive, {"order": 0}),
    (AutoRegressive, {"order": 2, "difference": 2}),
    (
        AutoRegressive,
        {
            "order": 4,
            "season_length": 7,
            "seasonal_order": 2,
            "difference": 1,
            "seasonal_difference": 1,
        },
    ),
    (EchoStateForecaster, {"n_reservoir": 17, "seed": 0, "leak_rate": 0.55}),
    (
        EchoStateForecaster,
        {
            "n_reservoir": 8,
            "seed": 2**64 - 1,
            "season_length": 5,
            "difference": 1,
            "seasonal_difference": 1,
        },
    ),
]


@pytest.mark.parametrize(("cls", "params"), _MODELS)
@pytest.mark.parametrize("horizon", [1, 6, 24])
def test_recursive_forecasts_and_missing_values_match(
    cls, params, horizon, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    native = cls(**params, horizon=horizon)
    reference = cls(**params, horizon=horizon, backend="python")
    assert native.active_backend == "rust"
    if cls is EchoStateForecaster:
        for name in ("_recurrent", "_inputs", "_biases"):
            np.testing.assert_array_equal(
                getattr(native, name), getattr(reference, name)
            )
    for i, raw in enumerate(np.random.default_rng(42).standard_normal(250).tolist()):
        if i in (0, 7, 90, 105, 126, 150):
            native = switch_backend(native, monkeypatch)
        value = (
            None
            if i % 29 < 2 or 117 < i < 158
            else 2.0 + raw / 20 + math.sin(2 * i * math.pi / 7)
        )
        native.learn_one(value)
        reference.learn_one(value)
        assert reference.readiness == native.readiness
        assert reference.forecast_one() == native.forecast_one()
        assert reference._errors.mae == native._errors.mae
        assert reference._errors.counts == native._errors.counts
        assert reference._errors.issued == native._errors.issued
        np.testing.assert_array_equal(native._weights, reference._weights)
        np.testing.assert_array_equal(native._covariance, reference._covariance)
        if cls is EchoStateForecaster:
            np.testing.assert_array_equal(native._state, reference._state)
            np.testing.assert_array_equal(native._design, reference._design)
    before = pickle.dumps(native)
    with pytest.raises(ValidationError):
        native.learn_one(math.nan)
    assert pickle.dumps(native) == before
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize(("cls", "params"), _MODELS)
def test_recursive_forecasting_optional_backend(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="unavailable", **params)


def test_native_forecast_path_rejects_bad_lags_and_extremes():
    rs = pytest.importorskip("aberrant_rs")
    with pytest.raises(ValueError):
        rs.ForecastPath((0,), (), [], [1.0])
    with pytest.raises(ValueError):
        rs.ForecastPath((), ((2, 1.0),), [2.0], [])
    path = rs.ForecastPath((1,), ((1, -1.0),), [1.7e308], [1.0])
    with pytest.raises(OverflowError):
        path.advance(1.7e308)
    design = np.zeros(2)
    path.design(design)
    np.testing.assert_array_equal(design, [1.0, 1.0])
