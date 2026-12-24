"""Parity and pickle portability between Python and Rust CellNeighborhoodDetector."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.distance.nets import CellNeighborhoodDetector
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("dim", [8, 16])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_small_coordinates_cross_the_radius_in_both_cache_paths(dim, backend):
    model = CellNeighborhoodDetector(
        k=1, radius=1.0, window_size=2, slide_size=1, backend=backend
    )
    names = [f"x{i}" for i in range(dim)]
    model.learn_one(dict.fromkeys(names, 0.0))
    # Keep a distant point in the query cell to exercise the cached path.
    model.learn_one({**dict.fromkeys(names, 0.9), "x0": 1.99})
    query = {**dict.fromkeys(names, 2.0**-27), "x0": (1.0 + 1e-9) ** 0.5}
    for _ in range(2):
        assert model.score_one(query) == 1.0


def _events(
    seed: int, n_events: int, n_features: int, *, time_key: str | None = None
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    rows = rng.normal(size=(n_events, n_features))
    out: list[dict[str, float]] = []
    for idx, row in enumerate(rows):
        event = dict(zip(names, row.tolist(), strict=True))
        if time_key is not None:
            event[time_key] = float(idx // 2)
        out.append(event)
    return out


@pytest.mark.parametrize(
    "case",
    score_sequences.load("cell_neighborhood_detector"),
    ids=lambda c: c["name"],
)
def test_recorded_cases_match_python_bit_for_bit(case: dict[str, Any]) -> None:
    py_model = CellNeighborhoodDetector(**case["params"], backend="python")
    rs_model = CellNeighborhoodDetector(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.replay(py_model, case)
    rs_scores = score_sequences.replay(rs_model, case)
    np.testing.assert_array_equal(rs_scores, py_scores)
    assert rs_model.n_samples_seen == py_model.n_samples_seen
    assert rs_model.readiness == py_model.readiness
    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize(
    ("params", "n_features"),
    [
        ({"k": 4, "radius": 1.0, "window_size": 20, "slide_size": 2, "warm_up": 2}, 2),
        (
            {
                "k": 5,
                "radius": 2.5,
                "window_size": 25,
                "slide_size": 3,
                "warm_up": 2,
                "time_key": "t",
            },
            8,
        ),
        ({"k": 2, "radius": 1e-320, "window_size": 8, "slide_size": 1}, 1),
    ],
)
def test_diverse_streams_match_python(params: dict[str, Any], n_features: int) -> None:
    events = _events(
        seed=31 + n_features,
        n_events=60,
        n_features=n_features,
        time_key=params.get("time_key"),
    )
    py_model = CellNeighborhoodDetector(**params, backend="python")
    rs_model = CellNeighborhoodDetector(**params, backend="rust")

    for event in events:
        assert rs_model.score_one(event) == py_model.score_one(event)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.n_samples_seen == py_model.n_samples_seen
        assert rs_model.readiness == py_model.readiness

    py_model.reset()
    rs_model.reset()
    assert rs_model.n_samples_seen == py_model.n_samples_seen == 0
    assert rs_model.readiness == py_model.readiness
    assert rs_model.score_one(events[0]) == py_model.score_one(events[0]) == 0.0


@pytest.mark.parametrize("stop", [0, 1, 5, 16, 35])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("time_key", [None, "t"])
def test_cross_backend_pickles_continue_identically(
    stop: int,
    source_backend: str,
    time_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(seed=53, n_events=60, n_features=3, time_key=time_key)
    params: dict[str, Any] = {
        "k": 4,
        "radius": 1.25,
        "window_size": 16,
        "slide_size": 2,
        "warm_up": 2,
        "time_key": time_key,
    }

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = CellNeighborhoodDetector(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = CellNeighborhoodDetector(**params, backend="auto")
        assert orig.active_backend == "rust"
        for event in events[:stop]:
            orig.learn_one(event)
        blob = pickle.dumps(orig)
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            restored = pickle.loads(blob)
            assert restored.active_backend == "python"

    # Monotonic clock must be preserved across cross-backend pickles.
    if time_key is not None and stop > 0:
        stale = dict(events[stop - 1])
        stale[time_key] = -1.0
        with pytest.raises(ValueError, match="Non-monotonic timestamp"):
            restored.score_one(stale)

    for event in events[stop:]:
        assert restored.score_one(event) == orig.score_one(event)
        orig.learn_one(event)
        restored.learn_one(event)
        assert restored.n_samples_seen == orig.n_samples_seen


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        CellNeighborhoodDetector(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = CellNeighborhoodDetector(
        k=2,
        radius=1.0,
        window_size=4,
        slide_size=1,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=11, n_events=6, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["window"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_overflow = dict(good)
    bad_overflow["window"] = np.zeros((5, 2), dtype="<f8").tobytes()
    bad_overflow["samples_seen"] = 10
    with pytest.raises(ValueError):
        model._import_state(bad_overflow)

    bad_samples = dict(good)
    bad_samples["samples_seen"] = 1
    with pytest.raises(ValueError):
        model._import_state(bad_samples)

    bad_uninit = {
        "dim": None,
        "samples_seen": 2,
        "window": b"",
    }
    with pytest.raises(ValueError):
        model._import_state(bad_uninit)
