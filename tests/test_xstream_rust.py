"""The Rust port of XStream must reproduce Python's sketches and scores."""

from __future__ import annotations

import copy
import pickle
from unittest import mock

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.model.forest import XStream
from tests import score_sequences

aberrant_rs = pytest.importorskip("aberrant_rs")


def _assert_states_equal(left: dict, right: dict) -> None:
    assert tuple(left["rng"]) == tuple(right["rng"])
    assert np.array_equal(
        np.frombuffer(left["init_buffer"], dtype="<f8"),
        np.frombuffer(right["init_buffer"], dtype="<f8"),
    )
    if left["state"] is None:
        assert right["state"] is None
        return
    ls, rs = left["state"], right["state"]
    assert rs is not None
    assert ls["samples_seen"] == rs["samples_seen"]
    assert ls["samples_in_window"] == rs["samples_in_window"]
    assert ls["completed_windows"] == rs["completed_windows"]
    for key in ("chain_dims", "hash_coeffs_mod", "hash_offsets_mod"):
        assert ls[key] == rs[key], key
    for key in ("deltamax", "shift"):
        assert np.array_equal(
            np.frombuffer(ls[key], dtype="<f8"),
            np.frombuffer(rs[key], dtype="<f8"),
        ), key
    for key in ("current_points", "reference_points"):
        if ls[key] is None:
            assert rs[key] is None
        else:
            assert np.array_equal(
                np.frombuffer(ls[key], dtype="<f8"),
                np.frombuffer(rs[key], dtype="<f8"),
            ), key
    for key in ("cms_current", "cms_reference"):
        assert ls[key] == rs[key], key


def _compare(params: dict, events: list[dict[str, float]]) -> tuple[list, list]:
    python = XStream(**params, backend="python")
    rust = XStream(**params, backend="rust")
    assert python.active_backend == "python"
    assert rust.active_backend == "rust"
    py_scores, rs_scores = [], []
    for event in events:
        py_scores.append(python.score_one(event))
        rs_scores.append(rust.score_one(event))
        python.learn_one(event)
        rust.learn_one(event)
        assert rust.readiness == python.readiness
    _assert_states_equal(python._export_state(), rust._export_state())
    return py_scores, rs_scores


@pytest.mark.parametrize(
    "case",
    score_sequences.load("xstream"),
    ids=lambda case: case["name"],
)
def test_recorded_cases_match_python(case):
    events = score_sequences.make_stream(**case["stream"])
    py_scores, rs_scores = _compare(case["params"], events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)


STREAMS = [
    (
        {
            "k": 16,
            "n_chains": 12,
            "depth": 8,
            "sketch_width": 64,
            "n_hashes": 3,
            "window_size": 24,
            "warm_up": 20,
            "density": 0.25,
            "seed": 1,
        },
        {"n_features": 6},
    ),
    (
        {
            "k": 8,
            "n_chains": 6,
            "depth": 10,
            "sketch_width": 37,
            "n_hashes": 2,
            "window_size": 32,
            "warm_up": 16,
            "density": 1.0,
            "seed": 2,
        },
        {"n_features": 4, "kind": "grid"},
    ),
    (
        {
            "k": 16,
            "n_chains": 2,
            "depth": 3,
            "sketch_width": 8,
            "n_hashes": 1,
            "window_size": 64,
            "warm_up": 16,
            "seed": 3,
        },
        {"n_features": 3, "kind": "unit"},
    ),
]


@pytest.mark.parametrize(("params", "stream"), STREAMS)
def test_random_streams_match_python(params, stream):
    events = score_sequences.make_stream(seed=401, n_events=180, **stream)
    py_scores, rs_scores = _compare(params, events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)
    assert any(score > 0.0 for score in rs_scores)


def test_evolving_features_and_lru_cache_match_python():
    events = []
    for i in range(120):
        point = {"base": float(i % 7)}
        if i % 2 == 0:
            point[f"f_{i % 15}"] = float(i) * 0.1
        if i % 5 == 0:
            point[f"extra_{i}"] = -float(i)
        events.append(point)
    params = {
        "k": 12,
        "n_chains": 6,
        "depth": 5,
        "sketch_width": 32,
        "n_hashes": 2,
        "window_size": 16,
        "warm_up": 12,
        "max_feature_cache_size": 5,
        "seed": 9,
    }
    py_scores, rs_scores = _compare(params, events)
    np.testing.assert_allclose(rs_scores, py_scores, rtol=1e-14, atol=0)


def test_late_overflow_does_not_corrupt_the_previous_score():
    model = XStream(
        k=1,
        n_chains=2,
        depth=6,
        sketch_width=37,
        n_hashes=2,
        window_size=4,
        warm_up=2,
        density=1.0,
        seed=1,
        backend="rust",
    )
    for x in (0.0, 1.0, 0.2, 0.8):
        model.learn_one({"x": x})
    before = model.score_one({"x": 0.0})
    for operation in (model.score_one, model.learn_one):
        with pytest.raises(OverflowError):
            operation({"x": 2e307})
        assert model.score_one({"x": 0.0}) == before


def test_overflowing_bins_raise_without_counting_in_rust():
    model = XStream(
        k=2,
        n_chains=3,
        depth=4,
        sketch_width=16,
        n_hashes=2,
        window_size=4,
        warm_up=4,
        density=1.0,
        seed=1,
        backend="rust",
    )
    for i in range(6):
        model.learn_one({"x": 0.01 * i})
    before = model._export_state()
    with pytest.raises(OverflowError):
        model.score_one({"x": 1.7e308})
    with pytest.raises(OverflowError):
        model.learn_one({"x": 1.7e308})
    _assert_states_equal(model._export_state(), before)


@pytest.mark.parametrize(
    ("sketch_width", "window_size"),
    [(128, 16), (8, 64)],
)
@pytest.mark.parametrize("stop", [0, 5, 16, 40, 80])
def test_cross_backend_pickles_continue_exactly(sketch_width, window_size, stop):
    events = score_sequences.make_stream(seed=402, n_events=140, n_features=3)
    params = {
        "k": 12,
        "n_chains": 4,
        "depth": 4,
        "sketch_width": sketch_width,
        "n_hashes": 2,
        "window_size": window_size,
        "warm_up": 12,
        "seed": 403,
    }
    reference = XStream(**params, backend="python")
    rust_model = XStream(**params, backend="auto")
    assert rust_model.active_backend == "rust"
    with mock.patch.object(backend, "rust_module", return_value=None):
        py_model = XStream(**params, backend="auto")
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


def test_rust_pickle_is_compact():
    model = XStream(seed=3, backend="rust")
    rng = np.random.default_rng(6)
    for row in rng.normal(size=(600, 10)):
        model.learn_one({f"f{index}": float(v) for index, v in enumerate(row)})
    points = 2 * model.window_size * model.k * 8
    assert len(pickle.dumps(model)) < 2 * points


def test_rust_pickle_loaded_without_rust_raises():
    model = XStream(k=4, n_chains=2, depth=2, sketch_width=8, seed=1, backend="rust")
    blob = pickle.dumps(model)
    with (
        mock.patch.object(backend, "rust_module", return_value=None),
        pytest.raises(ImportError, match=r"aberrant\[rust\]"),
    ):
        pickle.loads(blob)


def test_import_state_rejects_corrupted_state():
    events = score_sequences.make_stream(seed=404, n_events=40, n_features=3)
    params = {
        "k": 6,
        "n_chains": 3,
        "depth": 3,
        "sketch_width": 16,
        "n_hashes": 2,
        "window_size": 12,
        "warm_up": 8,
        "seed": 405,
    }
    model = XStream(**params, backend="rust")
    for event in events:
        model.learn_one(event)
    state = model._export_state()

    def mutate(fn):
        broken = copy.deepcopy(state)
        fn(broken)
        return broken

    cases = [
        mutate(lambda s: s.pop("state")),
        mutate(lambda s: s.update(init_buffer=b"\x00" * 8)),
        mutate(lambda s: s["state"].update(samples_in_window=12)),
        mutate(
            lambda s: s["state"].update(deltamax=np.zeros(6, dtype="<f8").tobytes())
        ),
        mutate(
            lambda s: s["state"].update(
                current_points=None,
                reference_points=None,
                cms_current=None,
                cms_reference=None,
            )
        ),
    ]
    for broken in cases:
        for b in ("rust", "python"):
            target = XStream(**params, backend=b)
            with pytest.raises(ValueError):
                target._import_state(broken)


def _matching_sign_pair(model: XStream) -> tuple[str, str]:
    by_sign: dict[float, str] = {}
    for i in range(20):
        name = f"f{i}"
        _, signs = model._feature_projection(name)
        sign = float(signs[0])
        if sign in by_sign:
            return by_sign[sign], name
        by_sign[sign] = name
    raise AssertionError("expected two features with matching sign")


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_projection_overflow_raises_without_state_change(backend_name):
    model = XStream(
        k=1,
        n_chains=2,
        depth=3,
        sketch_width=8,
        n_hashes=2,
        window_size=2,
        warm_up=2,
        density=1.0,
        seed=1,
        backend=backend_name,
    )
    for v in (0.0, 1.0, 0.2, 0.8):
        model.learn_one({"f0": v})
    probe = XStream(
        k=1,
        n_chains=2,
        depth=3,
        sketch_width=8,
        n_hashes=2,
        window_size=2,
        warm_up=2,
        density=1.0,
        seed=1,
        backend="python",
    )
    first, second = _matching_sign_pair(probe)
    before = model._export_state()
    overflow_event = {first: 1e308, second: 1e308}
    with pytest.raises(OverflowError):
        model.learn_one(overflow_event)
    with pytest.raises(OverflowError):
        model.score_one(overflow_event)
    _assert_states_equal(model._export_state(), before)


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_warmup_overflow_leaves_rng_buffer_and_state_unchanged(backend_name):
    model = XStream(
        k=1,
        n_chains=1,
        depth=1025,
        sketch_width=8,
        n_hashes=1,
        window_size=2,
        warm_up=2,
        density=1.0,
        seed=7,
        backend=backend_name,
    )
    model.learn_one({"x": 0.0})
    before = model._export_state()
    with pytest.raises(OverflowError):
        model.learn_one({"x": 1.0})
    _assert_states_equal(model._export_state(), before)
    assert model._export_state()["state"] is None


def test_score_before_ready_validates_without_populating_cache():
    model = XStream(
        k=4,
        n_chains=2,
        depth=3,
        sketch_width=8,
        n_hashes=2,
        window_size=4,
        warm_up=2,
        density=0.5,
        seed=5,
        backend="python",
    )
    with pytest.raises(ValidationError, match="empty"):
        model.score_one({})
    with pytest.raises(ValidationError, match="finite"):
        model.score_one({"x": float("nan")})
    assert model.score_one({"x": 1.0}) == 0.0
    assert not model._feature_cache


def test_validate_items_fast_path_and_fallbacks():
    class StrSub(str):
        pass

    class DictSub(dict):
        pass

    assert XStream._validate_items({"a": 1.0, "b": -2.5}) == [("a", 1.0), ("b", -2.5)]
    assert XStream._validate_items({"a": True, "b": 3}) == [("a", 1.0), ("b", 3.0)]
    assert XStream._validate_items({"a": np.float64(1.5)}) == [("a", 1.5)]
    assert XStream._validate_items({StrSub("a"): 1.0}) == [("a", 1.0)]
    assert XStream._validate_items(DictSub({"a": 1.0})) == [("a", 1.0)]

    with pytest.raises(ValidationError, match="empty"):
        XStream._validate_items({})
    with pytest.raises(ValidationError, match="strings"):
        XStream._validate_items({1: 1.0})  # type: ignore[dict-item]
    with pytest.raises(ValidationError, match="Feature 'x' must be finite"):
        XStream._validate_items({"x": float("nan")})
    with pytest.raises(ValidationError, match="Feature 'x' must be finite"):
        XStream._validate_items({"x": float("inf")})
    with pytest.raises(ValidationError, match="Feature 'x' must be finite"):
        XStream._validate_items({"x": 10**400})
    with pytest.raises(ValidationError, match="Feature 'x' must be numeric"):
        XStream._validate_items({"x": "bad"})  # type: ignore[dict-item]
