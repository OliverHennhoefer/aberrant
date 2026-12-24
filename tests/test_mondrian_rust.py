"""The Rust port of MondrianIsolationForest must reproduce Python bit for bit."""

from __future__ import annotations

import copy
import math
import pickle
from unittest import mock

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.model.forest import MondrianIsolationForest
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_finite_extremes_produce_a_restorable_split(backend_name):
    model = MondrianIsolationForest(n_trees=1, seed=42, backend=backend_name)
    for x in (-1e308, 1e308):
        model.learn_one({"x": x})
    restored = pickle.loads(pickle.dumps(model))
    assert restored.score_one({"x": 0.0}) == model.score_one({"x": 0.0})


def _compare(params: dict, events: list[dict[str, float]]) -> tuple[list, list]:
    python = MondrianIsolationForest(**params, backend="python")
    rust = MondrianIsolationForest(**params, backend="rust")
    assert python.active_backend == "python"
    assert rust.active_backend == "rust"
    py_scores, rs_scores = [], []
    for event in events:
        py_scores.append(python.score_one(event))
        rs_scores.append(rust.score_one(event))
        python.learn_one(event)
        rust.learn_one(event)
        assert rust.readiness == python.readiness
        assert rust.n_samples == python.n_samples
    _assert_states_equal(python._export_state(), rust._export_state())
    return py_scores, rs_scores


@pytest.mark.parametrize(
    "case",
    score_sequences.load("mondrian_isolation_forest"),
    ids=lambda case: case["name"],
)
def test_recorded_cases_match_python(case):
    events = score_sequences.make_stream(**case["stream"])
    py_scores, rs_scores = _compare(case["params"], events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)


STREAMS = [
    ({"n_trees": 10, "subspace_size": 8, "seed": 1}, {"n_features": 10}),
    (
        {"n_trees": 8, "subspace_size": 13, "lifetime": 3.0, "seed": 2},
        {"n_features": 13},
    ),
    (
        {"n_trees": 6, "subspace_size": 4, "window_size": 24, "seed": 3},
        {"n_features": 6},
    ),
    (
        {"n_trees": 8, "subspace_size": 9, "lifetime": 25.0, "seed": 4},
        {"n_features": 9, "kind": "grid"},
    ),
    (
        {"n_trees": 8, "subspace_size": 10, "lifetime": math.inf, "seed": 5},
        {"n_features": 10, "kind": "unit"},
    ),
    (
        {"n_trees": 6, "subspace_size": 4, "window_size": 16, "seed": 6},
        {"n_features": 4, "kind": "steps"},
    ),
]


@pytest.mark.parametrize(("params", "stream"), STREAMS)
def test_random_streams_match_python(params, stream):
    events = score_sequences.make_stream(seed=101, n_events=260, **stream)
    py_scores, rs_scores = _compare(params, events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)
    assert any(score > 0.0 for score in rs_scores)


def test_auto_backend_uses_rust():
    model = MondrianIsolationForest(n_trees=4, subspace_size=2, seed=1)
    assert model.active_backend == "rust"


def _assert_states_equal(left: dict, right: dict, *, exact_times: bool = False) -> None:
    assert left["dim"] == right["dim"]
    assert tuple(left["rng"]) == tuple(right["rng"])
    assert left["n_samples"] == right["n_samples"]
    assert np.array_equal(
        np.frombuffer(left["window"], dtype="<f8"),
        np.frombuffer(right["window"], dtype="<f8"),
    )
    assert len(left["trees"]) == len(right["trees"])
    for lt, rt in zip(left["trees"], right["trees"], strict=True):
        assert tuple(lt["rng"]) == tuple(rt["rng"])
        assert lt["n_samples"] == rt["n_samples"]
        for key in ("selected_indices", "split_feature", "count"):
            assert lt[key] == rt[key]
        for key in ("split_threshold", "min", "max"):
            assert np.array_equal(
                np.frombuffer(lt[key], dtype="<f8"),
                np.frombuffer(rt[key], dtype="<f8"),
            )
        left_times = np.frombuffer(lt["split_time"], dtype="<f8")
        right_times = np.frombuffer(rt["split_time"], dtype="<f8")
        if exact_times:
            assert np.array_equal(left_times, right_times)
        else:
            np.testing.assert_allclose(left_times, right_times, rtol=1e-14, atol=0)


@pytest.mark.parametrize("window_size", [None, 16])
@pytest.mark.parametrize("stop", [0, 1, 2, 10, 40])
def test_cross_backend_pickles_continue_exactly(window_size, stop):
    events = score_sequences.make_stream(seed=201, n_events=120, n_features=4)
    params = {
        "n_trees": 6,
        "subspace_size": 3,
        "lifetime": 2.5,
        "window_size": window_size,
        "seed": 202,
    }
    reference = MondrianIsolationForest(**params, backend="python")
    rust_model = MondrianIsolationForest(**params, backend="auto")
    assert rust_model.active_backend == "rust"
    with mock.patch.object(backend, "rust_module", return_value=None):
        py_model = MondrianIsolationForest(**params, backend="auto")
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
    events = score_sequences.make_stream(seed=203, n_events=80, n_features=5)
    params = {
        "n_trees": 5,
        "subspace_size": 3,
        "lifetime": 3.0,
        "window_size": 20,
        "seed": 204,
    }
    python = MondrianIsolationForest(**params, backend="python")
    rust = MondrianIsolationForest(**params, backend="rust")
    for event in events:
        python.learn_one(event)
        rust.learn_one(event)

    py_state = python._export_state()
    rs_state = rust._export_state()
    _assert_states_equal(py_state, rs_state)

    into_rust = MondrianIsolationForest(**params, backend="rust")
    into_rust._schema = copy.deepcopy(python._schema)
    into_rust._import_state(py_state)
    _assert_states_equal(into_rust._export_state(), py_state, exact_times=True)

    into_py = MondrianIsolationForest(**params, backend="python")
    into_py._schema = copy.deepcopy(rust._schema)
    into_py._import_state(rs_state)
    _assert_states_equal(into_py._export_state(), rs_state, exact_times=True)


def test_rust_pickle_loaded_without_rust_raises():
    model = MondrianIsolationForest(n_trees=2, subspace_size=2, seed=1, backend="rust")
    blob = pickle.dumps(model)
    with (
        mock.patch.object(backend, "rust_module", return_value=None),
        pytest.raises(ImportError, match=r"aberrant\[rust\]"),
    ):
        pickle.loads(blob)


def test_rust_import_state_rejects_corrupted_state():
    events = score_sequences.make_stream(seed=205, n_events=30, n_features=3)
    params = {"n_trees": 3, "subspace_size": 2, "window_size": 10, "seed": 206}
    model = MondrianIsolationForest(**params, backend="rust")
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
        mutate(lambda s: s.update(window=b"\x00\x01\x02")),
        mutate(lambda s: s["trees"][0].update(n_samples=999)),
        mutate(
            lambda s: s["trees"][0].update(
                selected_indices=np.array([99, 0], dtype="<i8").tobytes()
            )
        ),
    ]
    for broken in cases:
        for b in ("rust", "python"):
            target = MondrianIsolationForest(**params, backend=b)
            with pytest.raises(ValueError):
                target._import_state(broken)
