"""The Rust port of RandomCutForest must reproduce the Python model exactly.

``aberrant_rs`` is the extension built from ``crates/aberrant-py`` by
``uv sync --extra rust``; without it these tests are skipped. Both models get
the same seed and stream, score and then learn every event, and must return
the same scores bit for bit: the port draws the same uniforms and adds in the
same order, so no tolerance applies.
"""

from __future__ import annotations

import copy
import math
import pickle
from unittest import mock

import numpy as np
import pytest

import aberrant
from aberrant._utils import backend
from aberrant.model.forest import RandomCutForest
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_overflow_does_not_change_checkpoint_or_evict_points(backend_name):
    model = RandomCutForest(
        n_trees=3, sample_size=2, warm_up=1, seed=1, backend=backend_name
    )
    for _ in range(2):
        model.learn_one({"x": -1e308})
        before = model._export_state()
        with pytest.raises(ValueError, match="overflow"):
            model.learn_one({"x": 1e308})
        assert model._export_state() == before
        model = pickle.loads(pickle.dumps(model))

    # Now the point that would cause overflow is the one being evicted.
    model.learn_one({"x": 0.0})
    model.learn_one({"x": 1e308})
    assert pickle.loads(pickle.dumps(model)).readiness == model.readiness


def _both(params: dict, events: list[dict[str, float]]) -> tuple[list, list]:
    """Score then learn ``events`` with both models; return both score lists."""
    python = RandomCutForest(**params, backend="python")
    rust = aberrant_rs.RandomCutForest(**params)
    python_scores, rust_scores = [], []
    for event in events:
        python_scores.append(python.score_one(event))
        rust_scores.append(rust.score_one(event))
        python.learn_one(event)
        rust.learn_one(event)
        readiness = python.readiness
        assert rust.readiness == (
            readiness.ready,
            readiness.observed,
            readiness.required,
        )
    return python_scores, rust_scores


@pytest.mark.parametrize(
    "case",
    score_sequences.load("random_cut_forest"),
    ids=lambda case: case["name"],
)
def test_recorded_cases_match_python(case):
    events = score_sequences.make_stream(**case["stream"])
    python_scores, rust_scores = _both(case["params"], events)
    assert rust_scores == python_scores
    if "squash" not in case:
        assert rust_scores == case["scores"]


# Wider points than the recorded cases, where NumPy's pairwise sums would
# differ from left-to-right ones, plus shingles, repeated and tied values,
# the smallest sample and a long run of replacements.
STREAMS = [
    ({"n_trees": 12, "sample_size": 32, "seed": 1}, {"n_features": 8}),
    ({"n_trees": 6, "sample_size": 24, "seed": 2}, {"n_features": 13}),
    (
        {"n_trees": 5, "sample_size": 16, "shingle_size": 4, "warm_up": 3, "seed": 3},
        {"n_features": 3},
    ),
    ({"n_trees": 8, "sample_size": 20, "seed": 4}, {"n_features": 9, "kind": "grid"}),
    ({"n_trees": 8, "sample_size": 20, "seed": 5}, {"n_features": 10, "kind": "unit"}),
    ({"n_trees": 7, "sample_size": 12, "seed": 6}, {"n_features": 4, "kind": "steps"}),
    ({"n_trees": 3, "sample_size": 2, "warm_up": 1, "seed": 7}, {"n_features": 9}),
    ({"n_trees": 40, "sample_size": 256, "seed": 8}, {"n_features": 8}),
]


@pytest.mark.parametrize(("params", "stream"), STREAMS)
def test_random_streams_match_python(params, stream):
    n_events = 600 if params["sample_size"] < 256 else 400
    events = score_sequences.make_stream(seed=100, n_events=n_events, **stream)
    python_scores, rust_scores = _both(params, events)
    assert rust_scores == python_scores
    assert any(score > 0.0 for score in rust_scores)


def test_mixed_magnitudes_match_python():
    rng = np.random.default_rng(9)
    scales = 10.0 ** rng.integers(-12, 12, size=(500, 6))
    data = rng.normal(size=(500, 6)) * scales
    data[::7, 2] = 0.0
    data[::11] = -data[::11]
    events = [{f"f{j}": value for j, value in enumerate(row)} for row in data.tolist()]
    params = {"n_trees": 10, "sample_size": 48, "warm_up": 5, "seed": 10}
    python_scores, rust_scores = _both(params, events)
    assert rust_scores == python_scores


def test_dict_handling_matches_python():
    params = {"n_trees": 4, "sample_size": 8, "warm_up": 2, "seed": 11}
    python = RandomCutForest(**params, backend="python")
    rust = aberrant_rs.RandomCutForest(**params)
    events = [
        {"b": i % 3, "a": float(i), "c": np.float64(-i), "d": i % 2 == 0}
        for i in range(30)
    ]
    for event in events:
        assert rust.score_one(event) == python.score_one(event)
        python.learn_one(event)
        rust.learn_one(event)
    assert rust.feature_names == list(python._schema.names)
    shuffled = {"d": 1.0, "c": 1.0, "a": 2.0, "b": 3.0}
    assert rust.score_one(shuffled) == python.score_one(shuffled)


def test_score_learn_many_matches_dicts():
    params = {"n_trees": 6, "sample_size": 16, "seed": 12}
    events = score_sequences.make_stream(seed=13, n_events=200, n_features=5)
    rows = [list(event.values()) for event in events]
    by_dict = aberrant_rs.RandomCutForest(**params)
    scores = []
    for event in events:
        scores.append(by_dict.score_one(event))
        by_dict.learn_one(event)
    assert aberrant_rs.RandomCutForest(**params).score_learn_many(rows) == scores


@pytest.mark.parametrize(
    "params",
    [
        {"n_trees": 0},
        {"sample_size": 1},
        {"shingle_size": 0},
        {"warm_up": 0},
    ],
)
def test_invalid_parameters_raise_value_error(params):
    with pytest.raises(ValueError):
        RandomCutForest(**params, backend="python")
    with pytest.raises(ValueError):
        aberrant_rs.RandomCutForest(**params)


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"a": math.nan, "b": 1.0},
        {"a": math.inf, "b": 1.0},
        {"a": "1", "b": 1.0},
        {"a": 1.0},
        {"a": 1.0, "c": 1.0},
        {"a": 1.0, "b": 1.0, "c": 1.0},
    ],
)
def test_invalid_events_raise_value_error(event):
    params = {"n_trees": 2, "sample_size": 4, "seed": 0}
    python = RandomCutForest(**params, backend="python")
    rust = aberrant_rs.RandomCutForest(**params)
    python.learn_one({"a": 0.0, "b": 0.0})
    rust.learn_one({"a": 0.0, "b": 0.0})
    for method in ("learn_one", "score_one"):
        with pytest.raises(ValueError):
            getattr(python, method)(event)
        with pytest.raises(ValueError):
            getattr(rust, method)(event)


def test_unseeded_forests_differ():
    events = score_sequences.make_stream(seed=14, n_events=80, n_features=3)
    rows = [list(event.values()) for event in events]
    params = {"n_trees": 3, "sample_size": 8}
    first = aberrant_rs.RandomCutForest(**params).score_learn_many(rows)
    second = aberrant_rs.RandomCutForest(**params).score_learn_many(rows)
    assert first != second


def test_version_matches_aberrant():
    assert aberrant_rs.__version__ == aberrant.__version__


def test_auto_backend_uses_rust_and_matches_python():
    events = score_sequences.make_stream(seed=15, n_events=220, n_features=4)
    params = {
        "n_trees": 8,
        "sample_size": 32,
        "shingle_size": 3,
        "warm_up": 5,
        "seed": 16,
    }
    auto = RandomCutForest(**params)
    rust = RandomCutForest(**params, backend="rust")
    python = RandomCutForest(**params, backend="python")
    assert auto.active_backend == "rust"
    assert rust.active_backend == "rust"
    assert python.active_backend == "python"
    for event in events:
        score = python.score_one(event)
        assert auto.score_one(event) == score
        assert rust.score_one(event) == score
        python.learn_one(event)
        auto.learn_one(event)
        rust.learn_one(event)
        assert auto.readiness == python.readiness
        assert rust.readiness == python.readiness


def _assert_states_equal(left: dict, right: dict) -> None:
    assert left["dim"] == right["dim"]
    assert left["inserted"] == right["inserted"]
    assert left["window"] == right["window"]
    assert np.array_equal(
        np.frombuffer(left["history"], dtype="<f8"),
        np.frombuffer(right["history"], dtype="<f8"),
    )
    assert len(left["trees"]) == len(right["trees"])
    for left_tree, right_tree in zip(left["trees"], right["trees"], strict=True):
        assert tuple(left_tree["rng"]) == tuple(right_tree["rng"])
        for key in ("cut_dim", "size", "leaves"):
            assert left_tree[key] == right_tree[key]
        for key in ("cut", "low", "high"):
            assert np.array_equal(
                np.frombuffer(left_tree[key], dtype="<f8"),
                np.frombuffer(right_tree[key], dtype="<f8"),
            )


@pytest.mark.parametrize("shingle_size", [1, 3])
@pytest.mark.parametrize("stop", [0, 1, 2, 12, 70])
def test_cross_backend_pickles_continue_exactly(shingle_size, stop):
    events = score_sequences.make_stream(seed=17, n_events=160, n_features=3)
    params = {
        "n_trees": 6,
        "sample_size": 24,
        "shingle_size": shingle_size,
        "warm_up": 4,
        "seed": 18,
    }
    reference = RandomCutForest(**params, backend="python")
    rust_model = RandomCutForest(**params, backend="auto")
    assert rust_model.active_backend == "rust"

    with mock.patch.object(backend, "rust_module", return_value=None):
        py_model = RandomCutForest(**params, backend="auto")
    assert py_model.active_backend == "python"

    for event in events[:stop]:
        reference.learn_one(event)
        rust_model.learn_one(event)
        py_model.learn_one(event)

    rust_blob = pickle.dumps(rust_model)
    py_blob = pickle.dumps(py_model)

    # Rust pickle loaded without aberrant_rs -> Python backend.
    with mock.patch.object(backend, "rust_module", return_value=None):
        rust_to_py = pickle.loads(rust_blob)
    assert rust_to_py.active_backend == "python"

    # Python pickle loaded with aberrant_rs -> Rust backend.
    py_to_rust = pickle.loads(py_blob)
    assert py_to_rust.active_backend == "rust"

    for event in events[stop:]:
        expected = reference.score_one(event)
        assert rust_to_py.score_one(event) == expected
        assert py_to_rust.score_one(event) == expected
        assert rust_to_py.readiness == reference.readiness
        assert py_to_rust.readiness == reference.readiness
        reference.learn_one(event)
        rust_to_py.learn_one(event)
        py_to_rust.learn_one(event)


def test_portable_state_round_trip_between_backends():
    events = score_sequences.make_stream(seed=19, n_events=90, n_features=3)
    params = {
        "n_trees": 5,
        "sample_size": 20,
        "shingle_size": 2,
        "warm_up": 4,
        "seed": 20,
    }
    python = RandomCutForest(**params, backend="python")
    rust = RandomCutForest(**params, backend="rust")
    for event in events:
        python.learn_one(event)
        rust.learn_one(event)

    py_state = python._export_state()
    rs_state = rust._export_state()
    _assert_states_equal(py_state, rs_state)

    into_rust = RandomCutForest(**params, backend="rust")
    into_rust._schema = copy.deepcopy(python._schema)
    into_rust._import_state(py_state)
    _assert_states_equal(into_rust._export_state(), py_state)

    into_py = RandomCutForest(**params, backend="python")
    into_py._schema = copy.deepcopy(rust._schema)
    into_py._import_state(rs_state)
    _assert_states_equal(into_py._export_state(), rs_state)


def test_rust_pickle_loaded_without_rust_raises():
    model = RandomCutForest(n_trees=2, sample_size=8, seed=1, backend="rust")
    blob = pickle.dumps(model)
    with (
        mock.patch.object(backend, "rust_module", return_value=None),
        pytest.raises(ImportError, match=r"aberrant\[rust\]"),
    ):
        pickle.loads(blob)


def test_rust_import_state_rejects_corrupted_state():
    events = score_sequences.make_stream(seed=21, n_events=30, n_features=2)
    params = {"n_trees": 3, "sample_size": 12, "warm_up": 3, "seed": 22}
    model = RandomCutForest(**params, backend="rust")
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
        mutate(lambda s: s.update(window=13)),
        mutate(lambda s: s.update(history=b"\x00\x01\x02")),
        mutate(
            lambda s: s["trees"][0].update(size=np.array([-1], dtype="<i8").tobytes())
        ),
        mutate(
            lambda s: s["trees"][0].update(leaves=np.zeros(12, dtype="<i8").tobytes())
        ),
    ]
    for broken in cases:
        target = RandomCutForest(**params, backend="rust")
        with pytest.raises(ValueError):
            target._import_state(broken)


def test_rust_import_state_rejects_hardened_invariants():
    events = score_sequences.make_stream(seed=23, n_events=30, n_features=2)
    params = {"n_trees": 3, "sample_size": 12, "warm_up": 3, "seed": 24}
    model = RandomCutForest(**params, backend="rust")
    for event in events:
        model.learn_one(event)
    state = model._export_state()

    def mutate(fn):
        broken = copy.deepcopy(state)
        fn(broken)
        return broken

    cut_nan = np.frombuffer(state["trees"][0]["cut"], dtype="<f8").copy()
    cut_nan[0] = math.nan
    low_inf = np.frombuffer(state["trees"][0]["low"], dtype="<f8").copy()
    low_inf[0] = -math.inf
    high_arr = np.frombuffer(state["trees"][0]["high"], dtype="<f8").copy()
    low_inv = np.frombuffer(state["trees"][0]["low"], dtype="<f8").copy()
    low_inv[0] = high_arr[0] + 1.0
    cut_dims = np.frombuffer(state["trees"][0]["cut_dim"], dtype="<i8").copy()
    leaf_idx = int(np.flatnonzero(cut_dims == -1)[0])
    cut_dims[leaf_idx] = -2

    cases = [
        mutate(lambda s: s["trees"][0].update(cut=cut_nan.tobytes())),
        mutate(lambda s: s["trees"][0].update(low=low_inf.tobytes())),
        mutate(lambda s: s["trees"][0].update(low=low_inv.tobytes())),
        mutate(lambda s: s["trees"][0].update(cut_dim=cut_dims.tobytes())),
        mutate(lambda s: s.update(inserted=5)),
    ]
    for broken in cases:
        target = RandomCutForest(**params, backend="rust")
        with pytest.raises(ValueError):
            target._import_state(broken)
