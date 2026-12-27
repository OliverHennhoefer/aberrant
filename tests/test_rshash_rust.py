"""Parity and pickle portability between Python and Rust RSHash."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.model.sketch.rshash import RSHash
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("x", [1e20, -1e20, 2.0**63, -(2.0**63)])
def test_out_of_range_coordinates_share_the_same_hash_bucket(x):
    params = {
        "n_members": 1,
        "n_hashes": 1,
        "sketch_width": 8,
        "warm_up": 1,
        "decay": 0,
        "seed": 4,
    }
    python = RSHash(**params, backend="python")
    rust = RSHash(**params, backend="rust")
    with np.errstate(invalid="raise"):
        for model in (python, rust):
            model.learn_one({"x": x})
        assert rust.score_one({"x": x}) == python.score_one({"x": x}) == 0.0


def _events(
    seed: int,
    n_events: int,
    n_features: int,
    *,
    time_key: str | None = None,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_features)]
    rows = rng.normal(size=(n_events, n_features))
    out: list[dict[str, float]] = []
    for idx, row in enumerate(rows):
        event = dict(zip(names, row.tolist(), strict=True))
        if time_key is not None:
            event[time_key] = float(idx) * 0.5
        out.append(event)
    return out


@pytest.mark.parametrize(
    "case",
    score_sequences.load("rshash"),
    ids=lambda c: c["name"],
)
def test_recorded_cases_match_python(case: dict[str, Any]) -> None:
    py_model = RSHash(**case["params"], backend="python")
    rs_model = RSHash(**case["params"], backend="rust")
    assert py_model.active_backend == "python"
    assert rs_model.active_backend == "rust"

    py_scores = score_sequences.replay(py_model, case)
    rs_scores = score_sequences.replay(rs_model, case)
    score_sequences.assert_scores_close(rs_scores, py_scores)
    assert rs_model.n_samples_seen == py_model.n_samples_seen
    assert rs_model.readiness == py_model.readiness
    assert rs_model._export_state() == py_model._export_state()


@pytest.mark.parametrize(
    ("params", "n_features"),
    [
        (
            {
                "n_members": 16,
                "n_hashes": 4,
                "sketch_width": 128,
                "warm_up": 12,
                "decay": 0.01,
                "seed": 11,
            },
            5,
        ),
        (
            {
                "n_members": 12,
                "n_hashes": 3,
                "sketch_width": 64,
                "subspace_size": 3,
                "bin_width": 0.5,
                "decay": 0.0,
                "warm_up": 8,
                "time_key": "t",
                "seed": 12,
            },
            8,
        ),
        (
            {
                "n_members": 8,
                "n_hashes": 2,
                "sketch_width": 32,
                "decay": 0.5,
                "warm_up": 4,
                "time_key": "t",
                "seed": 13,
            },
            3,
        ),
    ],
)
def test_diverse_streams_match_python(params: dict[str, Any], n_features: int) -> None:
    events = _events(
        seed=params["seed"] + 40,
        n_events=80,
        n_features=n_features,
        time_key=params.get("time_key"),
    )
    py_model = RSHash(**params, backend="python")
    rs_model = RSHash(**params, backend="rust")

    for event in events:
        score_sequences.assert_scores_close(
            rs_model.score_one(event), py_model.score_one(event)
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


def test_bucket_cache_and_extreme_timestamps_match_python() -> None:
    params: dict[str, Any] = {
        "n_members": 8,
        "n_hashes": 3,
        "sketch_width": 32,
        "warm_up": 1,
        "time_key": "t",
        "decay": 0.01,
        "seed": 9,
    }
    py_model = RSHash(**params, backend="python")
    rs_model = RSHash(**params, backend="rust")
    rs_direct = RSHash(**params, backend="rust")

    stream = [
        {"x": 1.0, "y": 2.0, "t": 0},
        {"x": 1.5, "y": 2.5, "t": 1},
        {"x": 1.0, "y": 2.0, "t": 10**400},
        {"x": 2.0, "y": 3.0, "t": 10**400 + 2},
    ]
    for event in stream:
        score_sequences.assert_scores_close(
            rs_model.score_one(event), py_model.score_one(event)
        )
        py_model.learn_one(event)
        rs_model.learn_one(event)
        rs_direct.learn_one(event)

    assert (
        rs_model._export_state()
        == rs_direct._export_state()
        == py_model._export_state()
    )
    probe = {"x": 1.2, "y": 2.1, "t": 10**400 + 3}
    before = pickle.dumps(rs_model)
    score = rs_model.score_one(probe)
    assert pickle.dumps(rs_model) == before
    score_sequences.assert_scores_close(score, py_model.score_one(probe))


@pytest.mark.parametrize("stop", [0, 1, 8, 25, 50])
@pytest.mark.parametrize("source_backend", ["python", "rust"])
@pytest.mark.parametrize("time_key", [None, "t"])
def test_cross_backend_pickles_preserve_state(
    stop: int,
    source_backend: str,
    time_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(seed=89, n_events=75, n_features=4, time_key=time_key)
    params: dict[str, Any] = {
        "n_members": 12,
        "n_hashes": 3,
        "sketch_width": 64,
        "decay": 0.05,
        "warm_up": 10,
        "time_key": time_key,
        "seed": 23,
    }

    if source_backend == "python":
        with monkeypatch.context() as mp:
            mp.setattr(backend_mod, "rust_module", lambda: None)
            orig = RSHash(**params, backend="auto")
            assert orig.active_backend == "python"
            for event in events[:stop]:
                orig.learn_one(event)
            blob = pickle.dumps(orig)
        restored = pickle.loads(blob)
        assert restored.active_backend == "rust"
    else:
        orig = RSHash(**params, backend="auto")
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
        RSHash(backend="rust")


@pytest.mark.parametrize("target_backend", ["python", "rust"])
def test_import_state_rejects_corrupted_state(target_backend: str) -> None:
    model = RSHash(
        n_members=4,
        n_hashes=2,
        sketch_width=16,
        subspace_size=2,
        warm_up=4,
        seed=7,
        backend=target_backend,  # type: ignore[arg-type]
    )
    for event in _events(seed=10, n_events=8, n_features=3):
        model.learn_one(event)
    good = model._export_state()

    bad_missing = dict(good)
    del bad_missing["counts"]
    with pytest.raises((ValueError, KeyError)):
        model._import_state(bad_missing)

    bad_scale = dict(good)
    bad_scale["scale"] = 0.0
    with pytest.raises(ValueError):
        model._import_state(bad_scale)

    bad_counts = dict(good)
    bad_counts["counts"] = np.full((4, 2, 16), -1.0, dtype="<f8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_counts)

    bad_sub = dict(good)
    bad_sub["subspace_indices"] = np.full((4, 2), 99, dtype="<i8").tobytes()
    with pytest.raises(ValueError):
        model._import_state(bad_sub)


def test_native_index_conversion_fails_before_replacing_state():
    model = RSHash(n_members=2, subspace_size=1, sketch_width=8, seed=7, backend="rust")
    model.learn_one({"x": 1.0})
    before = model._export_state()
    indices = before["subspace_indices"]
    assert indices == bytes(16)  # Two little-endian int64 zeros.
    # Dropping the high bits would turn 2**32 into a valid column index.
    malformed = (2**32).to_bytes(8, "little") + indices[8:]
    with pytest.raises(ValueError, match="subspace index out of range"):
        model._import_state({**before, "subspace_indices": malformed})
    assert model._export_state() == before


def test_numpy_buffer_size_preserves_scores_and_state():
    params = {"n_members": 137, "sketch_width": 17, "seed": 89, "warm_up": 12}
    native = RSHash(backend="rust", **params)
    reference = RSHash(backend="python", **params)
    score_sequences.assert_reduction_parity(native, reference)


def test_rust_import_state_rejects_hardened_invariants() -> None:
    model = RSHash(
        n_members=4,
        n_hashes=2,
        sketch_width=16,
        subspace_size=2,
        warm_up=4,
        seed=7,
        backend="rust",
    )
    uninit = model._export_state()
    for key, payload in (
        ("subspace_shifts", np.array([0.0], dtype="<f8").tobytes()),
        ("hash_a", np.array([1], dtype="<i8").tobytes()),
        ("hash_b", np.array([0], dtype="<i8").tobytes()),
    ):
        with pytest.raises(ValueError):
            model._import_state({**uninit, key: payload})

    for event in _events(seed=10, n_events=8, n_features=3):
        model.learn_one(event)
    good = model._export_state()

    with pytest.raises(ValueError):
        model._import_state({**good, "resolved_subspace_size": 1})

    hash_a = np.frombuffer(good["hash_a"], dtype="<i8").copy()
    for bad_val in (0, -1, 2_147_483_647):
        hash_a[0] = bad_val
        with pytest.raises(ValueError):
            model._import_state({**good, "hash_a": hash_a.tobytes()})

    hash_b = np.frombuffer(good["hash_b"], dtype="<i8").copy()
    for bad_val in (-1, 2_147_483_647):
        hash_b[0] = bad_val
        with pytest.raises(ValueError):
            model._import_state({**good, "hash_b": hash_b.tobytes()})
