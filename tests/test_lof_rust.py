"""Parity and pickle portability between Python and Rust LocalOutlierFactor."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.distance.lof import LocalOutlierFactor
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("source", ["python", "auto"])
def test_restored_single_feature_window_can_evict(source, monkeypatch):
    model = LocalOutlierFactor(k=1, window_size=2, backend=source)
    for x in (0.0, 1.0):
        model.learn_one({"x": x})
    checkpoint = pickle.dumps(model)
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    restored = pickle.loads(checkpoint)
    assert restored.active_backend == "python"
    for x in (2.0, 4.0, 8.0):
        restored.learn_one({"x": x})
        model.learn_one({"x": x})
        assert restored._export_state() == model._export_state()
        score_sequences.assert_scores_close(
            restored.score_one({"x": 3.0}), model.score_one({"x": 3.0})
        )


def _events(
    seed: int, n_events: int, n_features: int, kind: str = "normal"
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    if kind == "constant":
        return [dict.fromkeys(names, 5.0) for _ in range(n_events)]
    if kind == "ties":
        rows = rng.integers(0, 4, size=(n_events, n_features)).astype(float)
    else:
        rows = rng.normal(size=(n_events, n_features))
    return [dict(zip(names, row.tolist(), strict=True)) for row in rows]


@pytest.mark.parametrize(
    "case",
    score_sequences.load("local_outlier_factor"),
    ids=lambda c: c["name"],
)
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    events = score_sequences.make_stream(**case["stream"])
    py_model = LocalOutlierFactor(**case["params"], backend="python")
    rs_model = LocalOutlierFactor(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.score_then_learn(py_model, events)
    rs_scores = score_sequences.score_then_learn(rs_model, events)
    score_sequences.assert_scores_close(rs_scores, py_scores)
    assert rs_model.n_points == py_model.n_points
    assert rs_model.readiness == py_model.readiness
    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize(
    ("params", "kind", "n_features"),
    [
        ({"k": 4, "window_size": 24, "distance": "euclidean"}, "normal", 2),
        ({"k": 5, "window_size": 30, "distance": "euclidean"}, "normal", 10),
        ({"k": 4, "window_size": 24, "distance": "manhattan"}, "normal", 8),
        ({"k": 3, "window_size": 20, "distance": "euclidean"}, "ties", 3),
        ({"k": 3, "window_size": 20, "distance": "manhattan"}, "ties", 2),
        ({"k": 3, "window_size": 12, "distance": "euclidean"}, "constant", 2),
    ],
)
def test_diverse_streams_match_python(
    params: dict[str, Any], kind: str, n_features: int
) -> None:
    events = _events(
        seed=17 + n_features, n_events=80, n_features=n_features, kind=kind
    )
    py_model = LocalOutlierFactor(**params, backend="python")
    rs_model = LocalOutlierFactor(**params, backend="rust")

    for event in events:
        py_score = py_model.score_one(event)
        rs_score = rs_model.score_one(event)
        score_sequences.assert_scores_close(rs_score, py_score)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.n_points == py_model.n_points
        assert rs_model.readiness == py_model.readiness
        assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize("stop", [0, 1, 5, 16, 35])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("distance", ["euclidean", "manhattan"])
def test_cross_backend_pickles_preserve_state(
    stop: int,
    source_backend: str,
    distance: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(seed=41, n_events=65, n_features=4)
    params: dict[str, Any] = {"k": 4, "window_size": 16, "distance": distance}

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = LocalOutlierFactor(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = LocalOutlierFactor(**params, backend="auto")
        assert orig.active_backend == "rust"
        for event in events[:stop]:
            orig.learn_one(event)
        blob = pickle.dumps(orig)
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            restored = pickle.loads(blob)
            assert restored.active_backend == "python"

    assert restored._export_state() == orig._export_state()
    for event in events[stop:]:
        score_sequences.assert_scores_close(
            restored.score_one(event), orig.score_one(event)
        )
        orig.learn_one(event)
        restored.learn_one(event)
        assert restored._export_state() == orig._export_state()
        assert restored.n_points == orig.n_points


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        LocalOutlierFactor(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = LocalOutlierFactor(
        k=2,
        window_size=4,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=9, n_events=6, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["window"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_overflow = dict(good)
    bad_overflow["window"] = np.zeros((5, 2), dtype="<f8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_overflow)

    bad_nan = dict(good)
    bad_nan["window"] = np.array([[1.0, float("nan")]], dtype="<f8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_nan)

    bad_uninit = {"dim": None, "window": np.zeros(2, dtype="<f8").tobytes()}
    with pytest.raises(ValueError):
        model._import_state(bad_uninit)


@pytest.mark.parametrize("k", [1, 3, 10])
@pytest.mark.parametrize("distance", ["manhattan", "euclidean"])
def test_tied_neighbors_match_exactly_when_reused_as_state(k, distance):
    # Cover both truncated and complete lists and rebuild them after wraparound.
    def make(backend):
        return LocalOutlierFactor(
            k=k, window_size=11, distance=distance, backend=backend
        )

    python, rust = make("python"), make("rust")
    token = backend_mod.SCORE_IS_STATE.set(True)
    try:
        for i, x in enumerate(_events(42, 100, 2, kind="ties")):
            if i % 17 == 0:
                rust = pickle.loads(pickle.dumps(rust))
            assert rust.score_one(x) == python.score_one(x)
            python.learn_one(x)
            rust.learn_one(x)
            assert rust._export_state() == python._export_state()
    finally:
        backend_mod.SCORE_IS_STATE.reset(token)


def test_tied_distances_preserve_window_across_eviction():
    # Sorting just the ties, sorting the whole window and using arrival
    # order can give different sums for these non-uniform neighborhoods.
    python = LocalOutlierFactor(k=3, window_size=31, backend="python")
    rust = LocalOutlierFactor(k=3, window_size=31, backend="rust")
    for i in range(120):
        x = {"a": i % 7 + 0.1, "b": i % 3 + 0.2}
        score_sequences.assert_scores_close(rust.score_one(x), python.score_one(x))
        python.learn_one(x)
        rust.learn_one(x)
        if i == 64:
            rust = pickle.loads(pickle.dumps(rust))
        assert rust._export_state() == python._export_state()


def test_native_window_preserves_signed_zero_and_rejects_partial_words():
    model = aberrant_rs.LocalOutlierFactor(k=1, window_size=2)
    raw = np.array([-0.0, 1.5], dtype="<f8").tobytes()
    data = bytearray(raw)
    model.import_state({"dim": 1, "window": data})
    data.clear()
    saved = model.export_state()
    assert type(saved["window"]) is bytes
    assert saved["window"] == raw
    with pytest.raises(ValueError, match="whole 8-byte values"):
        model.import_state({"dim": 1, "window": raw[:-1]})
    assert model.export_state() == saved
