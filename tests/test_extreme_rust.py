"""Exact generalized Pareto fits and moving threshold refits."""

import math
import random

import numpy as np
import pytest

from aberrant.calibration import ScoreCalibrator
from aberrant.calibration._extreme import _grimshaw, fit_gpd
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize("width", [1, 7, 8, 17, 128, 129, 170, 171, 257, 9143])
def test_native_grimshaw_means_follow_numpy_reductions(width):
    rs = pytest.importorskip("aberrant_rs")
    rng = np.random.default_rng(width)
    peaks = rng.exponential(size=width)
    grid = np.linspace(-0.99 / peaks.max(), 1.0, 96)
    np.testing.assert_array_equal(_grimshaw(peaks, grid, rs), _grimshaw(peaks, grid))
    if 8 < width < 512:
        assert fit_gpd(peaks, backend="rust") == fit_gpd(peaks)


@pytest.mark.parametrize(
    ("method", "params"),
    [("spot", {}), ("dspot", {"depth": 1}), ("dspot", {"depth": 17})],
)
@pytest.mark.parametrize(("window", "alpha"), [(35, 0.2), (100, 0.001), (257, 0.01)])
def test_extreme_refits_match_at_each_change(
    method, params, window, alpha, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator(method, alpha=alpha, window_size=window, **params)
    reference = ScoreCalibrator(
        method, alpha=alpha, window_size=window, backend="python", **params
    )
    rng = random.Random(44)
    fitted = 0
    for i in range(2 * window + 180):
        if i in (0, 10, 49, 61, window + 85, window + 97):
            model = switch_backend(model, monkeypatch)
            assert (model.method._native is not None) == (
                model.active_backend == "rust"
            )
        value = rng.expovariate(1.0) + i / 50 if i % 7 else 0.0
        assert model.predict(i) == reference.predict(i)
        if i > 2:
            model.update(i - 3, value)
            reference.update(i - 3, value)
        actual = model.method.__getstate__()
        expected = reference.method.__getstate__()
        for name in (
            "_tail",
            "_initial",
            "_since_initial",
            "_recent",
            "_sorted",
            "window",
        ):
            assert actual[name] == expected[name]
        fitted += actual["_tail"] is not None
    assert bool(fitted) == (window >= 50)


def test_native_moving_mean_overflow_does_not_mutate():
    rs = pytest.importorskip("aberrant_rs")
    peaks = rs.PeakWindow(100, 2, 0.98, 50, 10)
    peaks.push(1.7e308)
    peaks.push(1.7e308)
    before = peaks.snapshot()
    with pytest.raises(OverflowError):
        peaks.push(0.0)
    assert peaks.snapshot() == before
    with pytest.raises(ValueError):
        peaks.restore(([1.0], [2.0], [], None, 0))
    assert peaks.snapshot() == before


def test_overflowing_deviation_can_continue_on_python():
    pytest.importorskip("aberrant_rs")
    model = ScoreCalibrator("dspot", alpha=0.01, depth=1)
    reference = ScoreCalibrator("dspot", alpha=0.01, depth=1, backend="python")
    for value in (1.7e308, -1.7e308, 1.0, 2.0, 3.0):
        model.update(0, value)
        reference.update(0, value)
        assert reference.predict(1) == model.predict(1)
    assert model.method._native is None
    assert model.active_backend == "python"
    assert any(math.isinf(v) for v in model.method.window)


def test_grimshaw_grid_rejects_readonly_output_with_buffer_error():
    rs = pytest.importorskip("aberrant_rs")
    shifted = np.ones((2, 3), dtype=np.float64)
    logs = np.zeros((2, 3), dtype=np.float64)
    out = np.zeros(2, dtype=np.float64)
    out.setflags(write=False)
    with pytest.raises(BufferError):
        rs.grimshaw_grid(shifted, logs, 0, out)
    np.testing.assert_array_equal(out, [0.0, 0.0])
