"""The Rust port of OnlineIsolationForest must match Python's trees and scores."""

from __future__ import annotations

import copy
import pickle
from unittest import mock

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.model.forest import OnlineIsolationForest
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def _compare(params: dict, events: list[dict[str, float]]) -> tuple[list, list]:
    python = OnlineIsolationForest(**params, backend="python")
    rust = OnlineIsolationForest(**params, backend="rust")
    assert python.active_backend == "python"
    assert rust.active_backend == "rust"
    py_scores, rs_scores = [], []
    for event in events:
        py_scores.append(python.score_one(event))
        rs_scores.append(rust.score_one(event))
        python.learn_one(event)
        rust.learn_one(event)
        assert rust.readiness == python.readiness
        assert rust.data_size == python.data_size
        assert python._export_state() == rust._export_state()
    return py_scores, rs_scores


@pytest.mark.parametrize(
    "case",
    score_sequences.load("online_isolation_forest"),
    ids=lambda case: case["name"],
)
def test_recorded_cases_match_python(case):
    events = score_sequences.make_stream(**case["stream"])
    py_scores, rs_scores = _compare(case["params"], events)
    score_sequences.assert_scores_close(rs_scores, py_scores)


STREAMS = [
    (
        {
            "n_trees": 12,
            "max_leaf_samples": 4,
            "tree_type": "adaptive",
            "window_size": 40,
            "branching_factor": 2,
            "seed": 1,
        },
        {"n_features": 8},
    ),
    (
        {
            "n_trees": 8,
            "max_leaf_samples": 3,
            "tree_type": "fixed",
            "subsample": 0.6,
            "window_size": 32,
            "branching_factor": 3,
            "seed": 2,
        },
        {"n_features": 5},
    ),
    (
        {
            "n_trees": 6,
            "max_leaf_samples": 4,
            "tree_type": "adaptive",
            "subsample": 0.8,
            "window_size": 30,
            "branching_factor": 4,
            "seed": 3,
        },
        {"n_features": 4, "kind": "grid"},
    ),
    (
        {
            "n_trees": 10,
            "max_leaf_samples": 4,
            "tree_type": "fixed",
            "window_size": 36,
            "seed": 4,
        },
        {"n_features": 6, "kind": "unit"},
    ),
    (
        {
            "n_trees": 6,
            "max_leaf_samples": 3,
            "tree_type": "adaptive",
            "window_size": 24,
            "seed": 5,
        },
        {"n_features": 4, "kind": "steps"},
    ),
]


@pytest.mark.parametrize(("params", "stream"), STREAMS)
def test_random_streams_match_python(params, stream):
    events = score_sequences.make_stream(seed=301, n_events=200, **stream)
    py_scores, rs_scores = _compare(params, events)
    score_sequences.assert_scores_close(rs_scores, py_scores)
    assert any(score > 0.0 for score in rs_scores)


def test_auto_backend_uses_rust():
    model = OnlineIsolationForest(n_trees=4, max_leaf_samples=4, window_size=16, seed=1)
    assert model.active_backend == "rust"


@pytest.mark.parametrize(
    ("tree_type", "branching_factor", "subsample"),
    [("adaptive", 2, 1.0), ("fixed", 3, 0.7)],
)
@pytest.mark.parametrize("stop", [0, 1, 15, 65])
def test_cross_backend_pickles_preserve_state(
    tree_type, branching_factor, subsample, stop
):
    events = score_sequences.make_stream(seed=302, n_events=140, n_features=4)
    params = {
        "n_trees": 6,
        "max_leaf_samples": 4,
        "tree_type": tree_type,
        "subsample": subsample,
        "window_size": 40,
        "branching_factor": branching_factor,
        "seed": 303,
    }
    reference = OnlineIsolationForest(**params, backend="python")
    rust_model = OnlineIsolationForest(**params, backend="auto")
    assert rust_model.active_backend == "rust"
    with mock.patch.object(backend, "rust_module", return_value=None):
        py_model = OnlineIsolationForest(**params, backend="auto")
    assert py_model.active_backend == "python"

    for event in events[:stop]:
        reference.learn_one(event)
        rust_model.learn_one(event)
        py_model.learn_one(event)

    rust_blob = pickle.dumps(rust_model)
    py_blob = pickle.dumps(py_model)

    with mock.patch.object(backend, "rust_module", return_value=None):
        rust_to_py = pickle.loads(rust_blob)
    assert rust_to_py.active_backend == "python"

    py_to_rust = pickle.loads(py_blob)
    assert py_to_rust.active_backend == "rust"

    for event in events[stop:]:
        expected = reference.score_one(event)
        score_sequences.assert_scores_close(rust_to_py.score_one(event), expected)
        score_sequences.assert_scores_close(py_to_rust.score_one(event), expected)
        assert rust_to_py.readiness == reference.readiness
        assert py_to_rust.readiness == reference.readiness
        reference.learn_one(event)
        rust_to_py.learn_one(event)
        py_to_rust.learn_one(event)
    assert (
        rust_to_py._export_state()
        == py_to_rust._export_state()
        == reference._export_state()
    )


def test_portable_state_round_trip_between_backends():
    events = score_sequences.make_stream(seed=304, n_events=90, n_features=4)
    params = {
        "n_trees": 5,
        "max_leaf_samples": 4,
        "tree_type": "fixed",
        "subsample": 0.8,
        "window_size": 30,
        "branching_factor": 3,
        "seed": 305,
    }
    python = OnlineIsolationForest(**params, backend="python")
    rust = OnlineIsolationForest(**params, backend="rust")
    for event in events:
        python.learn_one(event)
        rust.learn_one(event)

    py_state = python._export_state()
    rs_state = rust._export_state()
    assert py_state == rs_state

    into_rust = OnlineIsolationForest(**params, backend="rust")
    into_rust._schema = copy.deepcopy(python._schema)
    into_rust._import_state(py_state)
    assert into_rust._export_state() == py_state

    into_py = OnlineIsolationForest(**params, backend="python")
    into_py._schema = copy.deepcopy(rust._schema)
    into_py._import_state(rs_state)
    assert into_py._export_state() == rs_state


def test_rust_pickle_loaded_without_rust_raises():
    model = OnlineIsolationForest(
        n_trees=2, max_leaf_samples=4, window_size=16, seed=1, backend="rust"
    )
    blob = pickle.dumps(model)
    with (
        mock.patch.object(backend, "rust_module", return_value=None),
        pytest.raises(ImportError, match=r"aberrant\[rust\]"),
    ):
        pickle.loads(blob)


def test_import_state_rejects_corrupted_state():
    events = score_sequences.make_stream(seed=306, n_events=45, n_features=3)
    params = {"n_trees": 3, "max_leaf_samples": 4, "window_size": 20, "seed": 307}
    model = OnlineIsolationForest(**params, backend="rust")
    for event in events:
        model.learn_one(event)
    state = model._export_state()

    def mutate(fn):
        broken = copy.deepcopy(state)
        fn(broken)
        return broken

    cases = [
        mutate(lambda s: s.pop("trees")),
        mutate(lambda s: s["trees"].pop()),
        mutate(lambda s: s.update(data_size=21)),
        mutate(lambda s: s.update(window=b"\x00\x01\x02")),
        mutate(lambda s: s["trees"][0].update(kind=b"\x09")),
        mutate(lambda s: s["trees"][0].update(sample_membership=b"\x02" * 20)),
    ]
    for broken in cases:
        for b in ("rust", "python"):
            target = OnlineIsolationForest(**params, backend=b)
            with pytest.raises(ValueError):
                target._import_state(broken)


def test_rust_import_state_rejects_hardened_invariants():
    events = score_sequences.make_stream(seed=308, n_events=60, n_features=3)
    params = {
        "n_trees": 2,
        "max_leaf_samples": 3,
        "tree_type": "fixed",
        "window_size": 30,
        "branching_factor": 3,
        "seed": 309,
    }
    model = OnlineIsolationForest(**params, backend="rust")
    for event in events:
        model.learn_one(event)
    state = model._export_state()

    def mutate(fn):
        broken = copy.deepcopy(state)
        fn(broken)
        return broken

    # Mismatched sample_membership ones count.
    bad_member = mutate(
        lambda s: s["trees"][0].update(
            sample_membership=b"\x00" + s["trees"][0]["sample_membership"][1:]
        )
    )
    # Unsorted split_values.
    splits = np.frombuffer(state["trees"][0]["split_values"], dtype="<f8").copy()
    pair = next(i for i in range(0, splits.size - 1, 2) if splits[i] < splits[i + 1])
    splits[pair], splits[pair + 1] = splits[pair + 1], splits[pair]
    bad_splits = mutate(lambda s: s["trees"][0].update(split_values=splits.tobytes()))
    # Inverted bounds.
    bmin = np.frombuffer(state["trees"][0]["bounds_min"], dtype="<f8").copy()
    bmax = np.frombuffer(state["trees"][0]["bounds_max"], dtype="<f8")
    bmin[0] = bmax[0] + 1.0
    bad_bounds = mutate(lambda s: s["trees"][0].update(bounds_min=bmin.tobytes()))
    # Branch size larger than sum of children is rejected.
    bad_branch_sum = {
        "dim": 1,
        "data_size": 2,
        "normalization_factor": 0.0,
        "window": np.array([0.0, 1.0], dtype="<f8").tobytes(),
        "trees": [
            {
                "rng": (1, 1),
                "data_size": 2,
                "depth_limit_population": 2.0,
                "next_node_index": 3,
                "sample_membership": b"\x01\x01",
                "kind": b"\x02\x01\x00",
                "node_size": np.array([2, 1, 0], dtype="<i8").tobytes(),
                "depth": np.array([0, 1, 1], dtype="<i8").tobytes(),
                "node_index": np.array([0, 1, 2], dtype="<i8").tobytes(),
                "feature": np.array([0, -1, -1], dtype="<i8").tobytes(),
                "split_values": np.array([0.5], dtype="<f8").tobytes(),
                "has_bounds": b"\x00\x01\x00",
                "bounds_min": np.array([0.0], dtype="<f8").tobytes(),
                "bounds_max": np.array([0.0], dtype="<f8").tobytes(),
            }
        ],
    }
    # Legitimate unlearning gap (branch.data_size < sum(children.data_size)).
    gap_branch = copy.deepcopy(bad_branch_sum)
    gap_branch["data_size"] = 1
    gap_branch["window"] = np.array([0.0], dtype="<f8").tobytes()
    gap_branch["trees"][0].update(
        data_size=1,
        sample_membership=b"\x01",
        kind=b"\x02\x01\x01",
        node_size=np.array([1, 1, 1], dtype="<i8").tobytes(),
        has_bounds=b"\x00\x01\x01",
        bounds_min=np.array([0.0, 0.5], dtype="<f8").tobytes(),
        bounds_max=np.array([0.0, 0.5], dtype="<f8").tobytes(),
    )
    # Leaf with data_size == 0.
    zero_leaf = {
        "dim": 1,
        "data_size": 1,
        "normalization_factor": 0.0,
        "window": np.array([0.0], dtype="<f8").tobytes(),
        "trees": [
            {
                "rng": (1, 1),
                "data_size": 1,
                "depth_limit_population": 1.0,
                "next_node_index": 1,
                "sample_membership": b"\x01",
                "kind": b"\x01",
                "node_size": np.array([0], dtype="<i8").tobytes(),
                "depth": np.array([0], dtype="<i8").tobytes(),
                "node_index": np.array([0], dtype="<i8").tobytes(),
                "feature": np.array([-1], dtype="<i8").tobytes(),
                "split_values": b"",
                "has_bounds": b"\x01",
                "bounds_min": np.array([0.0], dtype="<f8").tobytes(),
                "bounds_max": np.array([0.0], dtype="<f8").tobytes(),
            }
        ],
    }

    for broken in (bad_member, bad_splits, bad_bounds):
        target = OnlineIsolationForest(**params, backend="rust")
        with pytest.raises(ValueError):
            target._import_state(broken)

    tiny = OnlineIsolationForest(
        n_trees=1, max_leaf_samples=2, tree_type="fixed", window_size=4, backend="rust"
    )
    with pytest.raises(ValueError):
        tiny._import_state(bad_branch_sum)
    tiny._import_state(gap_branch)
    with pytest.raises(ValueError):
        tiny._import_state(zero_leaf)
