"""Cross-backend distance bounds, exact matches and backward-search replay."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.model.timeseries import (
    DAMP,
    MultivariateRollingMatrixProfile,
    RollingMatrixProfile,
)
from aberrant.model.timeseries._matrix_profile import _screen, _window_statistics

_PROFILES = [RollingMatrixProfile, MultivariateRollingMatrixProfile]


def _switch(model, monkeypatch):
    state = pickle.dumps(model)
    if model.active_backend == "python":
        restored = pickle.loads(state)
        assert restored.active_backend == "rust"
        return restored
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        restored = pickle.loads(state)
        assert restored.active_backend == "python"
        return restored


@pytest.mark.parametrize("cls", [*_PROFILES, DAMP])
def test_unavailable_backend(cls, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(subsequence_length=4).active_backend == "python"
    with pytest.raises(ImportError):
        cls(subsequence_length=4, backend="rust")
    with pytest.raises(ValueError, match="backend"):
        cls(subsequence_length=4, backend="other")


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize(
    ("cls", "width"),
    [
        (RollingMatrixProfile, 1),
        (MultivariateRollingMatrixProfile, 1),
        (MultivariateRollingMatrixProfile, 3),
    ],
)
@pytest.mark.parametrize(("length", "zone"), [(2, 0), (7, 6), (26, 4)])
def test_exact_nearest_neighbor_and_earliest_start(
    cls, width, length, zone, normalize, *, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    params = {
        "subsequence_length": length,
        "window_size": length * 3 + zone,
        "normalize": normalize,
        "exclusion_zone": zone,
    }
    reference = cls(**params, backend="python")
    native = cls(**params)
    assert native.active_backend == "rust"
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(223, width))
    rows[0:42] = np.arange(42)[:, None] % 3
    rows[53:105, 0] = 4.0
    rows[111:155] += 1e14
    rows[155:195] *= 1e-300
    for i, row in enumerate(rows):
        if i in (1, 5, 109, 128):
            native = _switch(native, monkeypatch)
        event = {str(j): v for j, v in enumerate(row.tolist())}
        if i % 2:
            event = dict(reversed(event.items()))
        assert native.readiness == reference.readiness
        assert native.match_one(event) == reference.match_one(event)
        if cls is MultivariateRollingMatrixProfile:
            assert native.explain_one(event) == reference.explain_one(event)
        native.learn_one(event)
        reference.learn_one(event)
        assert native.n_history == reference.n_history
        if not i % 20:
            np.testing.assert_array_equal(native._history, reference._history)
            np.testing.assert_array_equal(native._statistics, reference._statistics)
    state = pickle.dumps(native)
    with pytest.raises(ValidationError):
        native.learn_one({"other": math.nan})
    assert pickle.dumps(native) == state
    native.reset()
    assert native.n_history == 0
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_conservative_distance_bounds_match_each_channel(normalize, joint):
    rs = pytest.importorskip("aberrant_rs")
    rng = np.random.default_rng(0)
    for shift in (-1070, -1024, -811, 0, 412, 1014):
        for length in (3, 17, 129):
            series = np.ldexp(rng.normal(size=length + 31), shift)
            query = np.ldexp(rng.normal(size=length), shift)
            summary = _window_statistics(query)
            assert _window_statistics(query, rs) == summary
            stats = np.asarray(
                [_window_statistics(series[i : i + length]) for i in range(32)]
            )
            params = {"normalize": normalize, "joint": joint}
            expected = _screen(series, query, stats, summary, **params, rust=None)
            actual = _screen(series, query, stats, summary, **params, rust=rs)
            for x, y in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(("length", "lag"), [(3, 9), (6, 253), (17, 272), (63, 1000)])
def test_damp_preserves_abandonment_and_scores_across_restore(length, lag, monkeypatch):
    pytest.importorskip("aberrant_rs")
    params = {"subsequence_length": length, "x_lag": lag, "start_index": length}
    reference = DAMP(**params, backend="python")
    native = DAMP(**params)
    assert native.active_backend == "rust"
    values = np.random.default_rng(2).normal(size=lag + length + 170)
    for i, value in enumerate(values.tolist()):
        if i in (length * 2, length * 2 + 37):
            native = _switch(native, monkeypatch)
        event = {"x": value}
        if i % 4:
            assert native.score_one(event) == reference.score_one(event)
        if i % 9 == 0:
            native.score_one({"x": -value})
        native.learn_one(event)
        reference.learn_one(event)
        assert native.best_score == reference.best_score
        assert native.last_score == reference.last_score
        assert native.n_subsequences_processed == reference.n_subsequences_processed
    state = pickle.dumps(native)
    native.score_one({"x": 1.0})
    assert pickle.dumps(native) == state


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1.0])
def test_damp_direct_fallback_and_constant_rejection(scale):
    pytest.importorskip("aberrant_rs")
    models = [
        DAMP(subsequence_length=4, min_std=1e-300, backend=impl)
        for impl in ("python", "rust")
    ]
    series = np.array([1.0, 2.0, 4.0, 3.0, 0.0, 1.0, 5.0, 2.0]) * scale
    query = np.array([4.0, 2.0, 0.0, 1.0]) * scale
    assert models[0]._minimum_mass_distance(series, query) == models[
        1
    ]._minimum_mass_distance(series, query)
    for model in models:
        with pytest.raises(ValueError, match="constant query"):
            model._minimum_mass_distance(series, np.full(4, scale))


def test_history_rejects_malformed_rows_and_slices():
    rs = pytest.importorskip("aberrant_rs")
    rows = rs.ProfileRows(2, 2)
    for start in range(4):
        rows.append([start, start + 1])
    with pytest.raises(ValueError):
        rows.append([2.0])
    out = np.empty((2, 2))
    with pytest.raises(ValueError):
        rows.read(1, out)
    rows.read(0, out)
    np.testing.assert_array_equal(out, [[2.0, 3.0], [3.0, 4.0]])
