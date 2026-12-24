"""Parity and pickle portability between Python and Rust ASDIsolationForest."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.forest.asd import ASDIsolationForest
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_finite_extremes_produce_a_restorable_split(backend_name):
    model = ASDIsolationForest(n_trees=1, max_samples=2, seed=42, backend=backend_name)
    for x in (-1e308, 1e308):
        model.learn_one({"x": x})
    restored = pickle.loads(pickle.dumps(model))
    assert restored.score_one({"x": 0.0}) == model.score_one({"x": 0.0})
    assert restored.readiness == model.readiness


def _events(
    seed: int, n_events: int, n_features: int, kind: str = "normal"
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    if kind == "constant":
        return [dict.fromkeys(names, 5.0) for _ in range(n_events)]
    if kind == "ties":
        rows = np.round(rng.normal(size=(n_events, n_features)) * 2.0) / 2.0
    elif kind == "wide":
        scales = 10.0 ** rng.integers(-4, 4, size=n_features)
        rows = rng.normal(size=(n_events, n_features)) * scales
    else:
        rows = rng.normal(size=(n_events, n_features))
    return [dict(zip(names, row.tolist(), strict=True)) for row in rows]


@pytest.mark.parametrize(
    "case", score_sequences.load("asd_isolation_forest"), ids=lambda c: c["name"]
)
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    py_model = ASDIsolationForest(**case["params"], backend="python")
    rs_model = ASDIsolationForest(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.replay(py_model, case)
    rs_scores = score_sequences.replay(rs_model, case)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)
    assert rs_model.readiness == py_model.readiness

    py_state = py_model._export_state()
    rs_state = rs_model._export_state()
    assert rs_state["rng"] == py_state["rng"]
    assert rs_state["node_feature"] == py_state["node_feature"]
    assert rs_state["window"] == py_state["window"]


@pytest.mark.parametrize(
    ("params", "kind", "n_features"),
    [
        (
            {
                "n_trees": 12,
                "max_samples": 16,
                "window_size": 24,
                "retrain_interval": 7,
                "seed": 1,
            },
            "normal",
            4,
        ),
        (
            {
                "n_trees": 8,
                "max_samples": 20,
                "window_size": 20,
                "retrain_interval": 5,
                "seed": 2,
            },
            "ties",
            3,
        ),
        (
            {
                "n_trees": 6,
                "max_samples": 12,
                "window_size": 12,
                "retrain_interval": 6,
                "seed": 3,
            },
            "constant",
            2,
        ),
        (
            {
                "n_trees": 10,
                "max_samples": 32,
                "window_size": 40,
                "retrain_interval": 11,
                "seed": 4,
            },
            "wide",
            12,
        ),
    ],
)
def test_diverse_streams_match_python(
    params: dict[str, Any], kind: str, n_features: int
) -> None:
    events = _events(
        seed=params["seed"] + 100, n_events=90, n_features=n_features, kind=kind
    )
    py_model = ASDIsolationForest(**params, backend="python")
    rs_model = ASDIsolationForest(**params, backend="rust")

    for event in events:
        py_score = py_model.score_one(event)
        rs_score = rs_model.score_one(event)
        np.testing.assert_allclose(rs_score, py_score, rtol=1e-14, atol=0)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.readiness == py_model.readiness

    py_state = py_model._export_state()
    rs_state = rs_model._export_state()
    assert rs_state["rng"] == py_state["rng"]
    assert rs_state["node_feature"] == py_state["node_feature"]
    assert rs_state["fits_completed"] == py_state["fits_completed"]


@pytest.mark.parametrize("stop", [0, 1, 7, 16, 28])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
def test_cross_backend_pickles_continue_identically(
    stop: int, source_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _events(seed=19, n_events=60, n_features=3)
    params: dict[str, Any] = {
        "n_trees": 8,
        "max_samples": 12,
        "window_size": 16,
        "retrain_interval": 6,
        "seed": 42,
    }
    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = ASDIsolationForest(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = ASDIsolationForest(**params, backend="auto")
        assert orig.active_backend == "rust"
        for event in events[:stop]:
            orig.learn_one(event)
        blob = pickle.dumps(orig)
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            restored = pickle.loads(blob)
            assert restored.active_backend == "python"

    for event in events[stop:]:
        np.testing.assert_allclose(
            restored.score_one(event), orig.score_one(event), rtol=1e-14, atol=0
        )
        orig.learn_one(event)
        restored.learn_one(event)


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        ASDIsolationForest(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = ASDIsolationForest(
        n_trees=3,
        max_samples=4,
        window_size=4,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=8, n_events=6, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["window"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_trunc = dict(good)
    bad_trunc["node_feature"] = good["node_feature"][:-8]
    with pytest.raises(ValueError):
        model._import_state(bad_trunc)

    bad_feat = dict(good)
    arr = np.frombuffer(good["node_feature"], dtype="<i8").copy()
    arr[0] = 99
    bad_feat["node_feature"] = arr.tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_feat)
