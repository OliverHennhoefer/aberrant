"""Exact forecasts and lead-aligned residuals with and without the extension."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.forecast import (
    Forecast,
    HoltWinters,
    ResidualDetector,
    SeasonalNaive,
    interval,
    nonconformity,
)
from aberrant.forecast._arithmetic import LeadErrors


def _restore(model, monkeypatch):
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


@pytest.mark.parametrize("cls", [SeasonalNaive, HoltWinters])
@pytest.mark.parametrize(("season", "horizon"), [(2, 1), (3, 12), (24, 17)])
def test_seasonal_forecasts_match_after_gaps_and_restores(
    cls, season, horizon, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    params = {"season_length": season, "horizon": horizon, "residual_alpha": 0.08}
    reference = cls(**params, backend="python")
    native = cls(**params)
    assert native.active_backend == "rust"
    for i, value in enumerate(np.random.default_rng(42).normal(size=319).tolist()):
        if i in (3, 5, 71, 109):
            native = _restore(native, monkeypatch)
        assert reference.forecast_one() == native.forecast_one()
        assert reference.readiness == native.readiness
        y = None if i % 19 < 4 or 120 < i < 225 else value
        reference.learn_one(y)
        native.learn_one(y)
        assert reference._errors.mae == native._errors.mae
    assert native.forecast_one() == reference.forecast_one()
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize("lead", [1, 6])
@pytest.mark.parametrize("score", ["absolute", "scaled"])
def test_scoring_backend_respects_supplied_forecaster(lead, score, monkeypatch):
    pytest.importorskip("aberrant_rs")

    def create(impl):
        model = HoltWinters(season_length=5, horizon=6, backend="python")
        return ResidualDetector(model, target="y", lead=lead, score=score, backend=impl)

    reference = create("python")
    candidate = create("auto")
    for i, value in enumerate(np.random.default_rng(42).normal(size=140).tolist()):
        event = {"y": value}
        if i in (51, 63):
            candidate = _restore(candidate, monkeypatch)
        assert candidate.model.active_backend == "python"
        assert candidate.readiness == reference.readiness
        assert candidate.forecast_for(event) == reference.forecast_for(event)
        assert candidate.explain_one(event) == reference.explain_one(event)
        reference.learn_one(event)
        candidate.learn_one(event)


@pytest.mark.parametrize("mode", ["absolute", "scaled", "cqr"])
def test_forecast_scores_and_inverted_intervals(mode):
    pytest.importorskip("aberrant_rs")
    issued = Forecast(
        10,
        (1, 4),
        (1.2, -4.0),
        (3.0, 1e-14),
        (0.025, 0.5, 0.975),
        ((-1.0, 1.0, 3.0), (-6.0, -4.0, 0.0)),
    )
    for lead in issued.leads:
        for value in (0.0, -50.0, 2.5, 1.2, 1e280):
            options = {"alpha": 0.1}
            expected = nonconformity(
                issued, lead, value, mode, **options, backend="python"
            )
            assert (
                nonconformity(issued, lead, value, mode, **options, backend="rust")
                == expected
            )
            for threshold in (expected, math.inf, -7.0, -0.0, 1.5):
                args = (issued, lead, threshold, mode)
                assert interval(*args, **options, backend="python") == interval(
                    *args, **options, backend="rust"
                )


@pytest.mark.parametrize("mode", ["absolute", "scaled"])
def test_forecast_interval_keeps_signed_zero(mode):
    pytest.importorskip("aberrant_rs")
    issued = Forecast(0, (1,), (-0.0,), (1.0,))
    for implementation in ("python", "rust"):
        for threshold, expected in (
            (-0.0, (0.0, -0.0)),
            (0.0, (-0.0, 0.0)),
            (-1.0, (-0.0, 0.0)),
        ):
            bounds = interval(issued, 1, threshold, mode, backend=implementation)
            assert tuple(map(float.hex, bounds)) == tuple(map(float.hex, expected))


def test_forecasting_without_extension(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    naive = SeasonalNaive()
    assert naive.active_backend == "python"
    assert HoltWinters(season_length=7).active_backend == "python"
    assert ResidualDetector(naive, target="y").active_backend == "python"
    with pytest.raises(ImportError):
        SeasonalNaive(backend="rust")
    with pytest.raises(ImportError):
        interval(Forecast(0, (0,), (1.0,)), 0, 1.0, backend="rust")


def test_seasonal_forecast_overflow_is_atomic():
    pytest.importorskip("aberrant_rs")
    model = SeasonalNaive(season_length=1, backend="rust")
    for _ in range(2):
        model.learn_one(1e308)
    state = pickle.dumps(model)
    with pytest.raises(OverflowError):
        model.learn_one(-1e308)
    assert state == pickle.dumps(model)


@pytest.mark.parametrize("size", [2, 3, 7, 128, 1023])
def test_native_interpolation_matches_grid_points_and_gaps(size):
    pytest.importorskip("aberrant_rs")
    levels = tuple(np.linspace(1 / 1024, 1023 / 1024, size).tolist())
    row = tuple(np.linspace(-10.0, 10.0, size).tolist())
    issued = Forecast(0, (0, 2**90), (0.0, 1.0), levels=levels, quantiles=(row, row))
    for alpha in (1 / 512, 0.02, 0.125, 0.9, math.nextafter(1.0, 0.0)):
        for f in (nonconformity, interval):
            for value in (1.0, -0.0, -13.0, 1e250):
                options = {"alpha": alpha}
                args = (issued, 2**90, value, "cqr")
                reference = f(*args, backend="python", **options)
                assert f(*args, backend="rust", **options) == reference
    for f in (nonconformity, interval):
        with pytest.raises(KeyError, match="No forecast"):
            f(issued, 42, 1.0, "cqr", alpha=0.1, backend="rust")
        with pytest.raises(ValueError, match="grid"):
            f(issued, 0, 1.0, "cqr", alpha=0.0001, backend="rust")


def test_exact_grid_hit_preserves_interpolation_rounding():
    pytest.importorskip("aberrant_rs")
    issued = Forecast(
        0, (0,), (1.0,), levels=(0.1, 0.2, 0.8), quantiles=((-1e30, 1.0, 2.0),)
    )
    # On a grid point Python still interpolates from the preceding level.
    assert issued.quantile(0, 0.2) == 0.0
    assert interval(issued, 0, 0.0, "cqr", alpha=0.4, backend="rust") == (0.0, 2.0)


def test_custom_forecast_methods_and_unavailable_leads():
    pytest.importorskip("aberrant_rs")

    class AdjustedForecast(Forecast):
        def point(self, lead):
            return 10 * super().point(lead)

        def spread(self, lead):
            return 2.0

    custom = AdjustedForecast(0, (1,), (1.0,))
    basic = Forecast(0, (1,), (1.0,))
    for implementation in ("python", "rust"):
        options = {"backend": implementation, "score": "scaled"}
        assert nonconformity(custom, 1, 16.0, **options) == 3.0
        assert interval(custom, 1, 3.0, **options) == (4.0, 16.0)
        # Preserve Python's order of checking the lead and spread.
        with pytest.raises(KeyError, match="No forecast"):
            nonconformity(basic, 2, 1.0, **options)
        with pytest.raises(ValueError, match="with a spread"):
            interval(basic, 2, 1.0, **options)


def test_native_kernel_validation_and_readonly_atomicity():
    rs = pytest.importorskip("aberrant_rs")

    assert rs.quantile_score(1.0, (0.1, 0.9), (0.0, 2.0), float("nan")) is None
    assert rs.quantile_interval(0.5, (0.1, 0.9), (0.0, 2.0), float("nan")) is None
    with pytest.raises(ValueError, match="dimensions"):
        rs.update_errors([0.5], 1.0, [1.0, 2.0], 0.1, None)
    with pytest.raises(OverflowError, match="Forecast arithmetic"):
        rs.update_errors([0.5], 1e308, [-1e308], 0.1, None)

    hist = np.zeros((3, 1, 1), dtype=np.float64)
    outside = np.zeros(1, dtype=np.float64)
    grid = (
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        np.ones(1, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="invalid histogram"):
        rs.regression_histogram(
            (hist, outside), grid, 1.0, 1.0, (hist.copy(), outside.copy())
        )

    before = np.full((2, 2), -1.0, dtype=np.float64)
    after = np.zeros((2, 3), dtype=np.float64)
    after.setflags(write=False)
    with pytest.raises(ValueError):
        rs.centered_preview([1.0, 2.0], [3.0, 4.0], (5.0, 6.0), before, after, 8)
    np.testing.assert_array_equal(before, np.full((2, 2), -1.0))


def test_lead_errors_legacy_unpickling_defaults_to_auto(monkeypatch):
    pytest.importorskip("aberrant_rs")
    errors = LeadErrors(3, 0.1, 1e-6, backend="rust")
    state = errors.__getstate__()
    del state["_backend"]

    restored = LeadErrors.__new__(LeadErrors)
    restored.__setstate__(state)
    assert restored._backend == "auto"
    assert restored._rust is not None

    monkeypatch.setattr(backend, "rust_module", lambda: None)
    fallback = LeadErrors.__new__(LeadErrors)
    fallback.__setstate__(state)
    assert fallback._backend == "auto"
    assert fallback._rust is None


def test_ensemble_readonly_state_and_combine_overflow():
    rs = pytest.importorskip("aberrant_rs")
    total = np.zeros((2, 2), dtype=np.float64)
    squares = np.zeros((2, 2), dtype=np.float64)
    total.setflags(write=False)
    with pytest.raises(ValueError, match="incompatible array shapes"):
        rs.ensemble_update((total, squares), [1], [1.0], np.ones((1, 2)), 1.0, 0.9)
    np.testing.assert_array_equal(squares, np.zeros((2, 2)))

    writable_total = np.zeros((2, 2), dtype=np.float64)
    overflow_members = np.full((2, 2), np.inf, dtype=np.float64)
    with pytest.raises(OverflowError, match="Forecast arithmetic"):
        rs.ensemble_combine((writable_total, squares), overflow_members, 0, 0)
