"""Parity and pickle portability between Python and Rust MStream."""

from __future__ import annotations

import math
import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.sketch.mstream import MStream
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def test_numeric_bin_boundary_survives_backend_change(monkeypatch):
    model = MStream(seed=1)
    # log10(11) / log10(1331) is exactly one third before rounding.
    for x in (0, 1330, 10):
        model.learn_one({"x": x})
    assert model.active_backend == "rust"
    checkpoint = pickle.dumps(model)
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    restored = pickle.loads(checkpoint)
    assert restored.active_backend == "python"
    for _ in range(2):
        assert restored.score_one({"x": 10}) == pytest.approx(
            model.score_one({"x": 10}), rel=1e-14
        )
        restored.learn_one({"x": 10})
        model.learn_one({"x": 10})


def _events(
    seed: int,
    n_events: int,
    *,
    n_numeric: int = 3,
    n_categorical: int = 1,
    time_key: str | None = "t",
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    out: list[dict[str, float]] = []
    for idx in range(n_events):
        event: dict[str, float] = {}
        for j in range(n_numeric):
            event[f"x{j}"] = float(rng.normal())
        for c in range(n_categorical):
            event[f"c{c}"] = float(rng.integers(0, 12))
        if time_key is not None:
            event[time_key] = float(idx // 3)
        out.append(event)
    return out


@pytest.mark.parametrize(
    "case",
    score_sequences.load("mstream"),
    ids=lambda c: c["name"],
)
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    py_model = MStream(**case["params"], backend="python")
    rs_model = MStream(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.replay(py_model, case)
    rs_scores = score_sequences.replay(rs_model, case)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-13, atol=0)
    assert rs_model.n_samples_seen == py_model.n_samples_seen
    assert rs_model.readiness == py_model.readiness


@pytest.mark.parametrize(
    ("n_numeric", "n_categorical", "time_key", "warm_up"),
    [
        (4, 0, None, 0),
        (3, 2, "t", 0),
        (0, 2, "t", 2),
        (2, 1, "t", 3),
    ],
)
def test_diverse_streams_match_python(
    n_numeric: int, n_categorical: int, time_key: str | None, warm_up: int
) -> None:
    cats = tuple(f"c{c}" for c in range(n_categorical))
    events = _events(
        seed=61 + n_numeric + n_categorical,
        n_events=60,
        n_numeric=n_numeric,
        n_categorical=n_categorical,
        time_key=time_key,
    )
    params: dict[str, Any] = {
        "n_hashes": 3,
        "sketch_width": 64,
        "alpha": 0.65,
        "time_key": time_key,
        "categorical_features": cats,
        "warm_up": warm_up,
        "seed": 21,
    }
    py_model = MStream(**params, backend="python")
    rs_model = MStream(**params, backend="rust")

    for event in events:
        np.testing.assert_allclose(
            rs_model.score_one(event), py_model.score_one(event), rtol=1e-13, atol=0
        )
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.n_samples_seen == py_model.n_samples_seen
        assert rs_model.readiness == py_model.readiness

    py_model.reset()
    rs_model.reset()
    assert rs_model.n_samples_seen == py_model.n_samples_seen == 0
    assert rs_model.readiness == py_model.readiness
    assert rs_model.score_one(events[0]) == py_model.score_one(events[0]) == 0.0


def test_huge_buckets_and_large_categorical_ids_match_python() -> None:
    params: dict[str, Any] = {
        "n_hashes": 2,
        "sketch_width": 31,
        "alpha": 0.6,
        "time_key": "t",
        "categorical_features": ("cat",),
        "seed": 5,
    }
    py_model = MStream(**params, backend="python")
    rs_model = MStream(**params, backend="rust")

    base = {"t": 0, "x": 1.0, "cat": 1e100}
    py_model.learn_one(base)
    rs_model.learn_one(base)

    huge = {"t": 10**400, "x": 1.0, "cat": -1e100}
    py_score = py_model.score_one(huge)
    rs_score = rs_model.score_one(huge)
    assert math.isfinite(rs_score)
    np.testing.assert_allclose(rs_score, py_score, rtol=1e-13, atol=0)


@pytest.mark.parametrize("stop", [0, 1, 6, 20])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("time_key", [None, "t"])
def test_cross_backend_pickles_continue_identically(
    stop: int,
    source_backend: str,
    time_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(
        seed=73, n_events=45, n_numeric=3, n_categorical=1, time_key=time_key
    )
    params: dict[str, Any] = {
        "n_hashes": 2,
        "sketch_width": 64,
        "alpha": 0.7,
        "time_key": time_key,
        "categorical_features": ("c0",),
        "warm_up": 1,
        "seed": 19,
    }

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = MStream(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = MStream(**params, backend="auto")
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
            restored.score_one(event), orig.score_one(event), rtol=1e-13, atol=0
        )
        orig.learn_one(event)
        restored.learn_one(event)
        assert restored.n_samples_seen == orig.n_samples_seen
        assert restored.readiness == orig.readiness


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        MStream(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = MStream(
        n_hashes=2,
        sketch_width=16,
        categorical_features=("c0",),
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(
        seed=9, n_events=5, n_numeric=2, n_categorical=1, time_key=None
    ):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["rec_current"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_len = dict(good)
    bad_len["numeric_min"] = good["numeric_min"][:-8]
    with pytest.raises(ValueError):
        model._import_state(bad_len)

    bad_neg = dict(good)
    bad_neg["rec_total"] = np.full((2, 16), -1.0, dtype="<f8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_neg)

    bad_uninit = dict(good)
    bad_uninit["initialized"] = False
    with pytest.raises(ValueError):
        model._import_state(bad_uninit)
