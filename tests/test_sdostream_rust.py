"""Parity and pickle portability between Python and Rust SDOStream."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.distance.sdostream import SDOStream

aberrant_rs = pytest.importorskip("aberrant_rs")


def test_replacement_at_an_activity_tie_survives_backend_change(monkeypatch):
    model = SDOStream(max_observers=3, n_neighbors=1, time_scale=7, seed=6)
    for x in (2, 2, 2, 1, 4, 1, 3):
        model.learn_one({"x": x})
    assert model.active_backend == "rust"
    checkpoint = pickle.dumps(model)
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    restored = pickle.loads(checkpoint)
    assert restored.active_backend == "python"
    for detector in (model, restored):
        detector.learn_one({"x": 1})
    assert restored.score_one({"x": 2}) == model.score_one({"x": 2})
    assert restored._export_state()["observers"] == model._export_state()["observers"]


def _events(
    seed: int,
    n_events: int,
    n_features: int,
    *,
    time_key: str | None = None,
    ties: bool = False,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    if ties:
        rows = rng.integers(0, 4, size=(n_events, n_features)).astype(float)
    else:
        rows = rng.normal(size=(n_events, n_features))
    out: list[dict[str, float]] = []
    for idx, row in enumerate(rows):
        event = dict(zip(names, row.tolist(), strict=True))
        if time_key is not None:
            event[time_key] = float(idx) * 0.5
        out.append(event)
    return out


@pytest.mark.parametrize(
    ("metric", "n_features", "time_key", "ties"),
    [
        ("euclidean", 2, None, False),
        ("euclidean", 10, "t", False),
        ("manhattan", 8, "t", False),
        ("chebyshev", 4, None, False),
        ("minkowski", 6, "t", False),
        ("euclidean", 3, None, True),
        ("manhattan", 2, "t", True),
    ],
)
def test_all_metrics_match_python_bit_for_bit(
    metric: str, n_features: int, time_key: str | None, ties: bool
) -> None:
    events = _events(
        seed=71 + n_features,
        n_events=180,
        n_features=n_features,
        time_key=time_key,
        ties=ties,
    )
    params: dict[str, Any] = {
        "max_observers": 16,
        "time_scale": 24.0,
        "inactive_quantile": 0.3,
        "n_neighbors": 4,
        "distance": metric,
        "minkowski_p": 3.0,
        "time_key": time_key,
        "warm_up": 4,
        "seed": 42,
    }
    py_model = SDOStream(**params, backend="python")
    rs_model = SDOStream(**params, backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    for event in events:
        py_score = py_model.score_one(event)
        rs_score = rs_model.score_one(event)
        np.testing.assert_allclose(rs_score, py_score, rtol=1e-14, atol=0)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.n_observers == py_model.n_observers
        assert rs_model.readiness == py_model.readiness

    py_model.reset()
    rs_model.reset()
    assert rs_model.n_observers == py_model.n_observers == 0
    assert rs_model.readiness == py_model.readiness
    assert rs_model.score_one(events[0]) == py_model.score_one(events[0]) == 0.0


@pytest.mark.parametrize("stop", [0, 1, 8, 40, 120])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("time_key", [None, "t"])
def test_cross_backend_pickles_continue_identically(
    stop: int,
    source_backend: str,
    time_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(seed=83, n_events=160, n_features=4, time_key=time_key)
    params: dict[str, Any] = {
        "max_observers": 16,
        "time_scale": 20.0,
        "inactive_quantile": 0.25,
        "n_neighbors": 4,
        "distance": "euclidean",
        "time_key": time_key,
        "warm_up": 4,
        "seed": 19,
    }

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = SDOStream(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = SDOStream(**params, backend="auto")
        assert orig.active_backend == "rust"
        for event in events[:stop]:
            orig.learn_one(event)
        blob = pickle.dumps(orig)
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            restored = pickle.loads(blob)
            assert restored.active_backend == "python"

    if time_key is not None and stop > 0:
        stale = dict(events[stop - 1])
        stale[time_key] = -1.0
        with pytest.raises(ValueError, match="Non-monotonic timestamp"):
            restored.score_one(stale)

    for event in events[stop:]:
        np.testing.assert_allclose(
            restored.score_one(event), orig.score_one(event), rtol=1e-14, atol=0
        )
        orig.learn_one(event)
        restored.learn_one(event)
        assert restored.n_observers == orig.n_observers


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        SDOStream(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = SDOStream(
        max_observers=6,
        time_scale=10.0,
        n_neighbors=2,
        warm_up=2,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=15, n_events=25, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["observers"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_count = dict(good)
    bad_count["n_observers"] = 7
    with pytest.raises(ValueError):
        model._import_state(bad_count)

    bad_len = dict(good)
    bad_len["observations"] = good["observations"][:-8]
    with pytest.raises(ValueError):
        model._import_state(bad_len)

    bad_neg_obs = dict(good)
    bad_neg_obs["observations"] = np.full(
        good["n_observers"], -1.0, dtype="<f8"
    ).tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_neg_obs)
