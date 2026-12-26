"""Bit-exact parity and pickle portability for Python and Rust HalfSpaceTrees."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.forest.halfspace import HalfSpaceTrees
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def _events(seed: int, n_events: int, n_features: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    rows = rng.uniform(0.0, 1.0, size=(n_events, n_features))
    return [dict(zip(names, row.tolist(), strict=True)) for row in rows]


@pytest.mark.parametrize(
    "case", score_sequences.load("half_space_trees"), ids=lambda c: c["name"]
)
def test_recorded_cases_match_python_bit_for_bit(case: dict[str, Any]) -> None:
    py_model = HalfSpaceTrees(**case["params"], backend="python")
    rs_model = HalfSpaceTrees(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    events = score_sequences.make_stream(**case["stream"])
    py_scores = score_sequences.score_then_learn(py_model, events)
    rs_scores = score_sequences.score_then_learn(rs_model, events)
    assert rs_scores == py_scores
    assert rs_model.readiness == py_model.readiness
    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize(
    ("params", "n_features"),
    [
        ({"n_trees": 10, "height": 6, "window_size": 25, "seed": 1}, 4),
        ({"n_trees": 5, "height": 1, "window_size": 10, "seed": 2}, 1),
        ({"n_trees": 8, "height": 8, "window_size": 30, "seed": 3}, 10),
    ],
)
def test_scores_and_attributions_match_bit_for_bit(
    params: dict[str, Any], n_features: int
) -> None:
    events = _events(seed=params["seed"] + 50, n_events=80, n_features=n_features)
    py_model = HalfSpaceTrees(**params, backend="python")
    rs_model = HalfSpaceTrees(**params, backend="rust")

    for event in events:
        assert rs_model.score_one(event) == py_model.score_one(event)
        assert rs_model.attribute_one(event) == py_model.attribute_one(event)
        py_model.learn_one(event)
        rs_model.learn_one(event)
        assert rs_model.readiness == py_model.readiness

    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize("stop", [0, 1, 10, 20, 45])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
def test_cross_backend_pickles_continue_identically(
    stop: int, source_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _events(seed=17, n_events=70, n_features=3)
    params: dict[str, Any] = {
        "n_trees": 6,
        "height": 5,
        "window_size": 20,
        "seed": 42,
    }
    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = HalfSpaceTrees(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = HalfSpaceTrees(**params, backend="auto")
        assert orig.active_backend == "rust"
        for event in events[:stop]:
            orig.learn_one(event)
        blob = pickle.dumps(orig)
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            restored = pickle.loads(blob)
            assert restored.active_backend == "python"

    for event in events[stop:]:
        assert restored.score_one(event) == orig.score_one(event)
        assert restored.attribute_one(event) == orig.attribute_one(event)
        orig.learn_one(event)
        restored.learn_one(event)


def test_explicit_rust_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        HalfSpaceTrees(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = HalfSpaceTrees(
        n_trees=2,
        height=3,
        window_size=4,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=8, n_events=5, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["l_mass"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_len = dict(good)
    bad_len["l_mass"] = good["l_mass"][:-8]
    with pytest.raises(ValueError):
        model._import_state(bad_len)

    bad_feat = dict(good)
    arr = np.frombuffer(good["features"], dtype="<i8").copy()
    arr[0] = 99
    bad_feat["features"] = arr.tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_feat)


def test_rust_import_state_rejects_hardened_invariants() -> None:
    model = HalfSpaceTrees(n_trees=2, height=3, window_size=4, seed=7, backend="rust")
    uninit = dict(model._export_state())
    uninit["dim"] = 2
    with pytest.raises(ValueError):
        model._import_state(uninit)

    for event in _events(seed=8, n_events=5, n_features=2):
        model.learn_one(event)
    good = model._export_state()

    bad_ref = dict(good, reference_window_size=2)
    ws_lo = np.frombuffer(good["workspaces_lower"], dtype="<f8").copy()
    ws_hi = np.frombuffer(good["workspaces_upper"], dtype="<f8")
    ws_lo[0] = ws_hi[0] + 1.0
    bad_ws = dict(good, workspaces_lower=ws_lo.tobytes())
    l_mass = np.frombuffer(good["l_mass"], dtype="<u8").copy()
    l_mass[0] = 5
    bad_lmass = dict(good, l_mass=l_mass.tobytes())
    r_mass = np.frombuffer(good["r_mass"], dtype="<u8").copy()
    r_mass[0] = 5
    bad_rmass = dict(good, r_mass=r_mass.tobytes())

    for broken in (bad_ref, bad_ws, bad_lmass, bad_rmass):
        with pytest.raises(ValueError):
            model._import_state(broken)
