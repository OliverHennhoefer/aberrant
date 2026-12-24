"""Parity and pickle portability between Python and Rust RHF (STREamRHF)."""

from __future__ import annotations

import pickle
import warnings
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.forest.rand_hist import RHF
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def _events(
    seed: int, n_events: int, n_features: int, kind: str = "normal"
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    if kind == "constant":
        return [dict.fromkeys(names, 5.0) for _ in range(n_events)]
    if kind == "ties":
        rows = np.round(rng.normal(size=(n_events, n_features)) * 2.0) / 2.0
    elif kind == "cauchy":
        rows = rng.standard_cauchy(size=(n_events, n_features))
    else:
        rows = rng.normal(size=(n_events, n_features))
    return [dict(zip(names, row.tolist(), strict=True)) for row in rows]


@pytest.mark.parametrize("case", score_sequences.load("rhf"), ids=lambda c: c["name"])
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    py_model = RHF(**case["params"], backend="python")
    rs_model = RHF(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        py_scores = score_sequences.replay(py_model, case)
        rs_scores = score_sequences.replay(rs_model, case)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)
    assert rs_model.readiness == py_model.readiness

    py_state = py_model._export_state()
    rs_state = rs_model._export_state()
    assert rs_state["forest_size"] == py_state["forest_size"]
    assert len(rs_state["trees"]) == len(py_state["trees"])
    for rs_tree, py_tree in zip(rs_state["trees"], py_state["trees"], strict=True):
        assert rs_tree["is_branch"] == py_tree["is_branch"]
        assert rs_tree["node_ids"] == py_tree["node_ids"]
        assert rs_tree["split_feature"] == py_tree["split_feature"]
        assert rs_tree["leaf_sizes"] == py_tree["leaf_sizes"]


@pytest.mark.parametrize(
    ("params", "kind", "n_features"),
    [
        ({"n_trees": 6, "max_depth": 5, "window_size": 16, "seed": 1}, "normal", 4),
        ({"n_trees": 4, "max_depth": 6, "window_size": 12, "seed": 2}, "ties", 3),
        ({"n_trees": 3, "max_depth": 4, "window_size": 10, "seed": 3}, "constant", 2),
        ({"n_trees": 4, "max_depth": 8, "window_size": 20, "seed": 4}, "cauchy", 5),
        ({"n_trees": 2, "max_depth": 70, "window_size": 8, "seed": 5}, "normal", 2),
    ],
)
def test_diverse_streams_match_python(
    params: dict[str, Any], kind: str, n_features: int
) -> None:
    events = _events(
        seed=params["seed"] + 70, n_events=65, n_features=n_features, kind=kind
    )
    py_model = RHF(**params, backend="python")
    rs_model = RHF(**params, backend="rust")

    for event in events:
        py_score = py_model.score_one(event)
        rs_score = rs_model.score_one(event)
        np.testing.assert_allclose(rs_score, py_score, rtol=1e-14, atol=0)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.readiness == py_model.readiness


def test_rust_preview_is_omitted_from_pickles_and_matches_direct_learn() -> None:
    events = _events(seed=11, n_events=60, n_features=3)
    params: dict[str, Any] = {
        "n_trees": 4,
        "max_depth": 6,
        "window_size": 16,
        "seed": 12,
    }
    scored = RHF(**params, backend="rust")
    direct = RHF(**params, backend="rust")
    for event in events[:30]:
        scored.score_one(event)
        scored.learn_one(event)
        direct.learn_one(event)

    assert scored._export_state() == direct._export_state()

    before = pickle.dumps(scored)
    score = scored.score_one(events[30])
    assert pickle.dumps(scored) == before
    restored = pickle.loads(before)
    assert restored.score_one(events[30]) == score


@pytest.mark.parametrize("stop", [0, 1, 7, 16, 28])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
def test_cross_backend_pickles_continue_identically(
    stop: int, source_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _events(seed=23, n_events=60, n_features=3)
    params: dict[str, Any] = {
        "n_trees": 5,
        "max_depth": 6,
        "window_size": 16,
        "seed": 42,
    }
    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = RHF(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = RHF(**params, backend="auto")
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
        RHF(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = RHF(
        n_trees=2,
        max_depth=4,
        window_size=6,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=8, n_events=8, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["trees"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_tree = dict(good)
    t0 = dict(good["trees"][0])
    t0["is_branch"] = t0["is_branch"][:-1]
    bad_tree["trees"] = [t0, good["trees"][1]]
    with pytest.raises(ValueError):
        model._import_state(bad_tree)

    bad_nr = dict(good)
    t0_nr = dict(good["trees"][0])
    t0_nr["node_random"] = []
    bad_nr["trees"] = [t0_nr, good["trees"][1]]
    with pytest.raises(ValueError):
        model._import_state(bad_nr)
