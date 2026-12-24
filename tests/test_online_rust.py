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


def _assert_states_equal(left: dict, right: dict) -> None:
    assert left["dim"] == right["dim"]
    assert left["data_size"] == right["data_size"]
    np.testing.assert_allclose(
        left["normalization_factor"], right["normalization_factor"], rtol=1e-14, atol=0
    )
    assert np.array_equal(
        np.frombuffer(left["window"], dtype="<f8"),
        np.frombuffer(right["window"], dtype="<f8"),
    )
    assert len(left["trees"]) == len(right["trees"])
    for lt, rt in zip(left["trees"], right["trees"], strict=True):
        assert tuple(lt["rng"]) == tuple(rt["rng"])
        assert lt["data_size"] == rt["data_size"]
        assert lt["depth_limit_population"] == rt["depth_limit_population"]
        assert lt["next_node_index"] == rt["next_node_index"]
        for key in (
            "sample_membership",
            "kind",
            "node_size",
            "depth",
            "node_index",
            "feature",
            "has_bounds",
        ):
            assert lt[key] == rt[key], key
        for key in ("split_values", "bounds_min", "bounds_max"):
            assert np.array_equal(
                np.frombuffer(lt[key], dtype="<f8"),
                np.frombuffer(rt[key], dtype="<f8"),
            ), key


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
    _assert_states_equal(python._export_state(), rust._export_state())
    return py_scores, rs_scores


@pytest.mark.parametrize(
    "case",
    score_sequences.load("online_isolation_forest"),
    ids=lambda case: case["name"],
)
def test_recorded_cases_match_python(case):
    events = score_sequences.make_stream(**case["stream"])
    py_scores, rs_scores = _compare(case["params"], events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)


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
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)
    assert any(score > 0.0 for score in rs_scores)


def test_auto_backend_uses_rust():
    model = OnlineIsolationForest(n_trees=4, max_leaf_samples=4, window_size=16, seed=1)
    assert model.active_backend == "rust"


@pytest.mark.parametrize(
    ("tree_type", "branching_factor", "subsample"),
    [("adaptive", 2, 1.0), ("fixed", 3, 0.7)],
)
@pytest.mark.parametrize("stop", [0, 1, 15, 65])
def test_cross_backend_pickles_continue_exactly(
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
        np.testing.assert_allclose(
            rust_to_py.score_one(event), expected, rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            py_to_rust.score_one(event), expected, rtol=1e-14, atol=0
        )
        assert rust_to_py.readiness == reference.readiness
        assert py_to_rust.readiness == reference.readiness
        reference.learn_one(event)
        rust_to_py.learn_one(event)
        py_to_rust.learn_one(event)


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
    _assert_states_equal(py_state, rs_state)

    into_rust = OnlineIsolationForest(**params, backend="rust")
    into_rust._schema = copy.deepcopy(python._schema)
    into_rust._import_state(py_state)
    _assert_states_equal(into_rust._export_state(), py_state)

    into_py = OnlineIsolationForest(**params, backend="python")
    into_py._schema = copy.deepcopy(rust._schema)
    into_py._import_state(rs_state)
    _assert_states_equal(into_py._export_state(), rs_state)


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
