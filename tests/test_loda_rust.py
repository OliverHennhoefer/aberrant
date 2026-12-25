"""Parity and pickle portability between Python and Rust LODA."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.sketch.loda import LODA
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def test_projection_on_histogram_edge_survives_backend_change(monkeypatch):
    model = LODA(n_projections=4, n_bins=2, sparsity=1.0, warm_up=2, seed=1)
    for x in (0, 2, 1):
        model.learn_one(dict.fromkeys("abcde", x))
    assert model.active_backend == "rust"
    checkpoint = pickle.dumps(model)
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    restored = pickle.loads(checkpoint)
    assert restored.active_backend == "python"
    query = dict.fromkeys("abcde", 1)
    for _ in range(2):
        score_sequences.assert_scores_close(
            restored.score_one(query), model.score_one(query)
        )
        restored.learn_one(query)
        model.learn_one(query)
        assert restored._export_state() == model._export_state()


def _events(
    seed: int,
    n_events: int,
    n_features: int,
    *,
    time_key: str | None = None,
    constant: bool = False,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    rows = (
        np.full((n_events, n_features), 3.0)
        if constant
        else rng.normal(size=(n_events, n_features))
    )
    out: list[dict[str, float]] = []
    for idx, row in enumerate(rows):
        event = dict(zip(names, row.tolist(), strict=True))
        if time_key is not None:
            event[time_key] = float(idx)
        out.append(event)
    return out


@pytest.mark.parametrize(
    "case",
    score_sequences.load("loda"),
    ids=lambda c: c["name"],
)
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    events = score_sequences.make_stream(**case["stream"])
    py_model = LODA(**case["params"], backend="python")
    rs_model = LODA(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.score_then_learn(py_model, events)
    rs_scores = score_sequences.score_then_learn(rs_model, events)
    score_sequences.assert_scores_close(rs_scores, py_scores)
    assert rs_model.n_samples_seen == py_model.n_samples_seen
    assert rs_model.readiness == py_model.readiness
    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize(
    ("params", "n_features", "constant"),
    [
        (
            {
                "n_projections": 24,
                "n_bins": 16,
                "warm_up": 20,
                "decay": 1.0,
                "seed": 11,
            },
            6,
            False,
        ),
        (
            {
                "n_projections": 32,
                "n_bins": 20,
                "sparsity": 0.4,
                "warm_up": 24,
                "decay": 0.98,
                "time_key": "t",
                "pseudocount": 0.5,
                "seed": 12,
            },
            10,
            False,
        ),
        (
            {
                "n_projections": 12,
                "n_bins": 8,
                "warm_up": 10,
                "decay": 0.99,
                "seed": 13,
            },
            3,
            True,
        ),
    ],
)
def test_diverse_streams_and_attribution_match_python(
    params: dict[str, Any], n_features: int, constant: bool
) -> None:
    events = _events(
        seed=params["seed"] + 30,
        n_events=60,
        n_features=n_features,
        time_key=params.get("time_key"),
        constant=constant,
    )
    py_model = LODA(**params, backend="python")
    rs_model = LODA(**params, backend="rust")

    for event in events:
        score_sequences.assert_scores_close(
            rs_model.score_one(event), py_model.score_one(event)
        )
        py_attr = py_model.attribute_one(event)
        rs_attr = rs_model.attribute_one(event)
        assert list(rs_attr) == list(py_attr)
        score_sequences.assert_scores_close(
            list(rs_attr.values()), list(py_attr.values())
        )
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.n_samples_seen == py_model.n_samples_seen
        assert rs_model.readiness == py_model.readiness
        assert rs_model._export_state() == py_model._export_state()

    py_model.reset()
    rs_model.reset()
    assert rs_model.n_samples_seen == py_model.n_samples_seen == 0
    assert rs_model.score_one(events[0]) == py_model.score_one(events[0]) == 0.0


@pytest.mark.parametrize("stop", [0, 1, 10, 20, 40])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("time_key", [None, "t"])
def test_cross_backend_pickles_preserve_state(
    stop: int,
    source_backend: str,
    time_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(seed=43, n_events=65, n_features=5, time_key=time_key)
    params: dict[str, Any] = {
        "n_projections": 20,
        "n_bins": 16,
        "warm_up": 20,
        "decay": 0.99,
        "time_key": time_key,
        "seed": 17,
    }

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = LODA(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = LODA(**params, backend="auto")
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

    assert restored._export_state() == orig._export_state()
    for event in events[stop:]:
        score_sequences.assert_scores_close(
            restored.score_one(event), orig.score_one(event)
        )
        orig.learn_one(event)
        restored.learn_one(event)
        assert restored._export_state() == orig._export_state()
        assert restored.n_samples_seen == orig.n_samples_seen


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        LODA(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = LODA(
        n_projections=6,
        n_bins=8,
        warm_up=5,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=8, n_events=8, n_features=3):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["bin_counts"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_edges = dict(good)
    bad_edges["bin_edges"] = good["bin_edges"][:-8]
    with pytest.raises(ValueError):
        model._import_state(bad_edges)

    bad_neg = dict(good)
    bad_neg["bin_counts"] = np.full((6, 8), -1.0, dtype="<f8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_neg)

    bad_uninit = dict(good)
    bad_uninit["dim"] = None
    with pytest.raises(ValueError):
        model._import_state(bad_uninit)


def test_numpy_buffer_size_preserves_scores_and_state():
    params = {"n_projections": 137, "n_bins": 19, "seed": 89, "warm_up": 12}
    native = LODA(backend="rust", **params)
    reference = LODA(backend="python", **params)
    score_sequences.assert_reduction_parity(native, reference)
