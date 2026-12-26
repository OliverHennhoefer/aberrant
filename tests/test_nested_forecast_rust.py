"""Cross-backend lag features, ensemble weights and nested backend choices."""

import math

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.forecast import (
    EnsembleForecaster,
    HoltWinters,
    LagForecaster,
    RandomFourierRegressor,
    RLSRegressor,
    SeasonalNaive,
)
from benchmarks import compare_forecasters
from tests.backend_helpers import switch_backend


def _lag(spec, impl):
    return LagForecaster(RLSRegressor(backend=impl), **spec, backend=impl)


def _members(horizon, impl):
    return EnsembleForecaster(
        [
            SeasonalNaive(season_length=5, horizon=horizon, backend=impl),
            HoltWinters(season_length=5, horizon=horizon, backend=impl),
            LagForecaster(
                RandomFourierRegressor(seed=13, backend=impl),
                horizon=horizon,
                backend=impl,
            ),
        ],
        backend=impl,
    )


@pytest.mark.parametrize(
    ("factory", "options"),
    [
        (_lag, {"horizon": 1}),
        (_lag, {"horizon": 6, "season_length": 5, "order": 0, "harmonics": 3}),
        (
            _lag,
            {
                "horizon": 6,
                "season_length": 7,
                "seasonal_order": 2,
                "order": 3,
                "harmonics": 1,
                "difference": 2,
                "seasonal_difference": 1,
            },
        ),
        (
            _lag,
            {"horizon": 24, "season_length": 7, "difference": 1, "seasonal_order": 1},
        ),
        (_members, 1),
        (_members, 6),
        (_members, 24),
    ],
)
def test_nested_forecast_replay(factory, options, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = factory(options, "auto")
    reference = factory(options, "python")
    assert model.active_backend == "rust"
    for i, noise in enumerate(np.random.default_rng(42).standard_normal(185).tolist()):
        if i in (0, 2, 11, 45, 91, 131):
            model = switch_backend(model, monkeypatch)
        value = (
            None
            if i % 31 < 3 or 94 <= i < 130
            else 0.1 * noise + math.sin(2 * i * math.pi / 7)
        )
        model.learn_one(value)
        reference.learn_one(value)
        assert reference.readiness == model.readiness
        assert reference.forecast_one() == model.forecast_one()
        assert reference._errors.counts == model._errors.counts
        assert reference._errors.mae == model._errors.mae
        if factory is _members:
            assert reference.weights == model.weights
            np.testing.assert_array_equal(reference._regret, model._regret)
            np.testing.assert_array_equal(reference._squares, model._squares)
        else:
            assert reference._values == model._values
            assert reference._differenced == model._differenced
    assert model.forecast_one() is not None
    model.reset()
    assert model.readiness == reference.clone().readiness


@pytest.mark.parametrize("width", [2, 3, 9, 65, 257])
def test_ensemble_lead_weights_matches_pairwise_reduction(width):
    rs = pytest.importorskip("aberrant_rs")
    rng = np.random.default_rng(width)
    horizon = 5
    totals = rng.standard_normal((horizon, width))
    squares = rng.uniform(size=totals.shape)
    squares[0] = 0.0
    totals[-1] = -1.0
    members = rng.standard_normal((width, horizon))
    members[1::4, :] = np.nan
    model = EnsembleForecaster(
        [SeasonalNaive(horizon=horizon, backend="python") for _ in range(width)],
        backend="python",
    )
    expected = model._weights(totals, squares)
    actual = np.empty_like(expected)
    rs.ensemble_weights((totals, squares), backend.reduction_block(), actual)
    np.testing.assert_array_equal(expected, actual)
    available = ~np.isnan(members[:, 0])
    for stale in (0, 1, 7):
        weights = (
            expected[np.minimum(np.arange(horizon) + stale, horizon - 1)] * available
        )
        sums = weights.sum(axis=1, keepdims=True)
        weights = np.where(
            sums > 0,
            weights / np.where(sums > 0, sums, 1.0),
            available / available.sum(),
        )
        combined = (weights * np.where(available[:, None], members, 0.0).T).sum(axis=1)
        np.testing.assert_array_equal(
            rs.ensemble_combine(
                (totals, squares), members, stale, backend.reduction_block()
            ),
            combined,
        )


def test_nested_components_keep_their_own_selection():
    pytest.importorskip("aberrant_rs")
    regressor = RLSRegressor(backend="python")
    lag = LagForecaster(regressor, backend="rust")
    ensemble = EnsembleForecaster(
        [lag, SeasonalNaive(backend="python")], backend="rust"
    )
    assert lag.regressor is regressor
    for model in (ensemble, ensemble.clone()):
        left, right = model.forecasters
        assert left.active_backend == model.active_backend == "rust"
        assert left.regressor.active_backend == right.active_backend == "python"


@pytest.mark.parametrize("impl", ["python", "rust"])
def test_forecast_comparison_selects_every_component(impl, monkeypatch):
    if impl == "rust":
        pytest.importorskip("aberrant_rs")
    else:

        def reject():
            raise AssertionError("an explicit Python comparison probed Rust")

        monkeypatch.setattr(backend, "rust_module", reject)

    def check(component):
        assert component.active_backend == impl
        if isinstance(component, LagForecaster):
            check(component.regressor)
        if isinstance(component, EnsembleForecaster):
            for member in component.forecasters:
                check(member)

    for create in compare_forecasters.forecasters(2, impl).values():
        model = create()
        check(model)
        for i in range(5):
            model.learn_one(float(i))


def test_native_forecast_helpers_reject_bad_inputs():
    rs = pytest.importorskip("aberrant_rs")
    path = rs.ForecastPath((1,), (), [], [1.0])
    with pytest.raises(ValueError):
        path.features(())
    assert path.features(("lag_1",)) == {"lag_1": 1.0}
    state = (np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        rs.ensemble_update(state, [0], [1.0], np.ones((1, 3)), 1.0, 0.9)
    with pytest.raises(ValueError):
        rs.ensemble_combine(state, np.full((3, 2), np.nan), 0, 0)
    np.testing.assert_array_equal(state, np.zeros((2, 2, 3)))
