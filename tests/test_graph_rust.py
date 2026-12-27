"""Graph detectors share scores, hash draws and learned state across backends."""

from __future__ import annotations

import hashlib
import math
import pickle
import struct
import sys

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant.exceptions import ValidationError
from aberrant.model.graph import ISCONNA, MIDAS, AnoEdgeL, StreamSpot
from aberrant.model.graph.isconna import _CELL_DTYPE
from tests import score_sequences
from tests.rng_reference import Reference

aberrant_rs = pytest.importorskip("aberrant_rs")

# Small sketches force collisions. Non-square planes, several submatrices
# and graph churn make hash order and tie-breaking observable.
EDGE_CASES = [
    pytest.param(MIDAS, {"sketch_width": 17, "n_hashes": 3}, id="midas-r"),
    pytest.param(MIDAS, {"sketch_width": 7, "use_relational": False}, id="midas"),
    pytest.param(ISCONNA, {"sketch_width": 13, "n_hashes": 4}, id="isconna"),
    pytest.param(
        ISCONNA,
        {"sketch_width": 1, "include_endpoints": False, "beta": 0.0, "gamma": 0.0},
        id="isconna-edge",
    ),
    pytest.param(
        AnoEdgeL,
        {
            "sketch_rows": 7,
            "sketch_cols": 11,
            "n_dense_submatrices": 3,
            "time_decay_factor": 0.91,
        },
        id="anoedge",
    ),
]
CASES = [
    *EDGE_CASES,
    pytest.param(
        StreamSpot,
        {
            "sketch_dim": 137,
            "shingle_size": 3,
            "edge_type_key": "kind",
            "n_clusters": 3,
            "max_graphs": 5,
        },
        id="streamspot-typed",
    ),
    pytest.param(
        StreamSpot,
        {"sketch_dim": 7, "shingle_size": 1, "n_clusters": 2, "max_graphs": 4},
        id="streamspot",
    ),
]


def _events(count: int, time_key: str | None = "t") -> list[dict[str, float]]:
    events = score_sequences.make_edge_stream(
        73, count, 10, bucket_size=4, time_key=time_key
    )
    for i, x in enumerate(events):
        x["src"] -= 5
        x["graph"] = float((i // 5 + i % 2) % 8) - 0.5
        x["kind"] = -0.0 if i % 2 else 1.25
    return events


def _check_stream(reference, rust, events):
    assert reference.active_backend == "python"
    assert rust.active_backend == "rust"
    assert reference._export_state() == rust._export_state()
    for i, x in enumerate(events):
        assert reference.readiness == rust.readiness
        # Some learns have no preceding score. Previewing a different edge
        # must not change bucket, shingle or eviction state either.
        if i % 9:
            if i % 13 == 0:
                before = pickle.dumps(rust)
                rust.score_one({**x, "src": 731, "graph": 999})
                assert pickle.dumps(rust) == before
            assert rust.score_one(x) == pytest.approx(
                reference.score_one(x), rel=1e-14, abs=0
            )
        reference.learn_one(x)
        rust.learn_one(x)
        assert reference.n_samples_seen == rust.n_samples_seen
        if i < 5 or i % 47 == 0:
            assert reference._export_state() == rust._export_state()
    assert reference.readiness == rust.readiness
    assert reference._export_state() == rust._export_state()


@pytest.mark.parametrize("seed", [0, 42, 2**64 - 1])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_hash_draws_follow_the_scalar_rng_specification(seed, backend):
    """Check the occupied buckets independently of both vectorized and Rust RNGs."""
    src, dst = -87, 173
    event = {"src": src, "dst": dst, "t": 1, "graph": 1}
    rows, width = 4, 101
    params = {"seed": seed, "backend": backend}

    def keyed(rng, payload, size):
        key = rng.integers(0, 2**64 - 1).to_bytes(16, "little")
        digest = hashlib.blake2b(payload, key=key, digest_size=size).digest()
        return int.from_bytes(digest, "little")

    # MIDAS-R draws separate keys for all rows of the edge, then each
    # endpoint. The current and cumulative counts share each draw.
    midas = MIDAS(**params, n_hashes=rows, sketch_width=width)
    midas.learn_one(event)
    rng = Reference((seed,))
    payloads = [
        struct.pack("<cqq", b"e", src, dst),
        struct.pack("<cq", b"s", src),
        struct.pack("<cq", b"d", dst),
    ]
    expected = [
        keyed(rng, payload, 8) % width for payload in payloads for _ in range(rows)
    ]
    for data in midas._export_state().values():
        table = np.frombuffer(data, dtype="<f8").reshape(3 * rows, width)
        assert table.argmax(axis=1).tolist() == expected

    # Each affine hash draws all its multipliers before all offsets.
    for model, modulus in ((AnoEdgeL, width), (ISCONNA, 2**32 - 1)):
        rng = Reference((seed,))
        a = [rng.integers(1, modulus) for _ in range(rows)]
        b = [rng.integers(0, modulus) for _ in range(rows)]
        if model is AnoEdgeL:
            detector = model(**params, n_hashes=rows, sketch_rows=width, sketch_cols=71)
            detector.learn_one(event)
            data = detector._export_state()["sketch"]
            planes = np.frombuffer(data, dtype="<f8").reshape(rows, width, 71)
            assert np.nonzero(planes)[1].tolist() == [
                (src * p + q) % width for p, q in zip(a, b, strict=True)
            ]
            assert np.nonzero(planes)[2].tolist() == [
                (dst * p + q) % 71 for p, q in zip(a, b, strict=True)
            ]
        else:
            detector = model(**params, n_hashes=rows, sketch_width=width)
            detector.learn_one(event)
            data = detector._export_state()["cells"]
            cells = np.frombuffer(data, dtype=_CELL_DTYPE).reshape(3 * rows, width)
            assert cells["busy_current"].argmax(axis=1).tolist() == [
                (value * p + q) % width
                for value in (src + 347 * dst, src, dst)
                for p, q in zip(a, b, strict=True)
            ]

    spot = StreamSpot(**params, sketch_dim=width, shingle_size=1)
    spot.learn_one(event)
    token = struct.pack("=cdcd", b"s", src, b"d", dst)
    rng = Reference((seed,))
    index = keyed(rng, token, 8) % width
    sign = 1.0 if keyed(rng, token, 1) % 2 == 0 else -1.0
    graph = spot._export_state()["graphs"][0]
    assert np.frombuffer(graph[2], dtype="<f8")[index] == sign


@pytest.mark.parametrize(("model", "params"), CASES)
@pytest.mark.parametrize("seed", [0, np.uint64(2**64 - 1)])
@pytest.mark.parametrize("time_key", ["t", None])
def test_seeded_sketches_match_after_reset(model, params, seed, time_key):
    kwargs = dict(params, warm_up=3, seed=seed, time_key=time_key)
    py = model(**kwargs, backend="python")
    rs = model(**kwargs, backend="rust")
    events = _events(180, time_key)
    _check_stream(py, rs, events)
    state = rs._export_state()
    rs.reset()
    assert rs.backend == rs.active_backend == "rust"
    assert rs.n_samples_seen == 0
    assert rs.get_params() == rs.clone().get_params()
    rs.learn_many(events)
    assert rs._export_state() == state


@pytest.mark.parametrize(("model", "params"), CASES)
@pytest.mark.parametrize("source", ["rust", "python"])
@pytest.mark.parametrize(
    ("stop", "seed", "time_key"), [(0, None, "t"), (2, 11, None), (43, None, "t")]
)
def test_portable_auto_pickle_replays_original_hashes(
    *, model, params, source, stop, seed, time_key, monkeypatch
):
    events = _events(75, time_key)
    with monkeypatch.context() as context:
        if source == "python":
            context.setattr(backend_mod, "rust_module", lambda: None)
        original = model(**params, seed=seed, time_key=time_key, warm_up=2)
        assert original.active_backend == source
        original.learn_many(events[:stop])
        blob = pickle.dumps(original)
        assert b"aberrant_rs" not in blob
    with monkeypatch.context() as context:
        if source == "rust":
            context.setattr(backend_mod, "rust_module", lambda: None)
        restored = pickle.loads(blob)
    assert restored.seed == seed
    assert restored.__getstate__() == original.__getstate__()
    py, rs = (original, restored) if source == "python" else (restored, original)
    _check_stream(py, rs, events[stop:])


@pytest.mark.parametrize(
    "case", score_sequences.load("isconna"), ids=lambda case: case["name"]
)
def test_isconna_recorded_scores(case):
    model = ISCONNA(**case["params"], backend="rust")
    np.testing.assert_allclose(
        score_sequences.replay(model, case), case["scores"], rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(
    ("model", "dimension"),
    [
        (MIDAS, "sketch_width"),
        (ISCONNA, "sketch_width"),
        (AnoEdgeL, "sketch_rows"),
        (StreamSpot, "sketch_dim"),
    ],
)
def test_impossible_native_dimensions_raise_value_error(model, dimension):
    with pytest.raises(ValueError, match="dimensions"):
        model(**{dimension: sys.maxsize}, backend="rust", seed=1)


@pytest.mark.parametrize(("model", "params"), CASES)
def test_explicit_rust_checkpoint_requires_the_extension(model, params, monkeypatch):
    detector = model(**params, backend="rust", seed=3, warm_up=1)
    detector.learn_many(_events(5))
    blob = pickle.dumps(detector)
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    with pytest.raises(ImportError, match="aberrant-rs"):
        pickle.loads(blob)


@pytest.mark.parametrize(("model", "params"), EDGE_CASES)
@pytest.mark.parametrize("factor", [np.float32(0.913), np.float64(0.913), 1e-300])
def test_decay_uses_the_same_precision_for_previews_and_learning(model, params, factor):
    kwargs = dict(params, time_decay_factor=factor, seed=1)
    py = model(**kwargs, backend="python")
    rs = model(**kwargs, backend="rust")
    assert type(py.time_decay_factor) is type(rs.time_decay_factor) is float
    _check_stream(py, rs, _events(150))


@pytest.mark.parametrize(("model", "params"), EDGE_CASES)
def test_integer_edges_and_buckets_beyond_machine_ranges(model, params):
    # Include multi-block keyed BLAKE2b payloads, bucket gaps that need
    # logarithms, and two contiguous timestamps that round to the same float.
    big = 10**400
    ids = [-big, 2**63 - 1, 2**63, 2**63 + 1, 2**1000, -(2**1000), 0]
    times = [
        -big + t
        for t in (
            0,
            0,
            1,
            2**53,
            2**53 + 1,
            2**64 + 1,
            10**150,
            10**200,
            big,
            big,
            big + 1,
        )
    ]
    events = [
        {"src": ids[i % len(ids)], "dst": -ids[-i % len(ids)], "t": t}
        for i, t in enumerate(times)
    ]
    # A mixed-width MIDAS edge uses a variable-length pair, but one
    # endpoint still hashes as a signed 64-bit integer.
    limit = -(2**63)
    events.extend(
        {"src": u, "dst": v, "t": times[-1]}
        for u, v in [(limit, limit - 1), (limit - 1, limit), (127, big), (-129, big)]
    )
    py = model(**params, seed=31, backend="python")
    rs = model(**params, seed=31, backend="rust")
    for x in events:
        actual = rs.score_one(x)
        assert math.isfinite(actual)
        assert actual == pytest.approx(py.score_one(x), rel=1e-14, abs=0)
        py.learn_one(x)
        rs.learn_one(x)
    assert py._export_state() == rs._export_state()


def test_midas_uses_power_rounding_for_the_scaled_residual():
    py = MIDAS(seed=123, backend="python", sketch_width=23)
    rs = MIDAS(seed=123, backend="rust", sketch_width=23)
    for i in range(812):
        x = {"src": i % 10, "dst": -i % 7, "t": i // 3}
        if i in (538, 811):
            assert rs.score_one(x) == py.score_one(x)
        py.learn_one(x)
        rs.learn_one(x)


def test_isconna_saturates_frequency_product_and_pattern_counters():
    params = {
        "n_hashes": 1,
        "sketch_width": 1,
        "include_endpoints": False,
        "alpha": 1024,
        "beta": 0,
        "gamma": 0,
        "seed": 1,
    }
    py = ISCONNA(**params, backend="python")
    rs = ISCONNA(**params, backend="rust")
    py._edge.width_time.fill(np.iinfo(np.int64).max)
    py._edge.gap_time.fill(np.iinfo(np.int64).max)
    py._edge.busy_previous.fill(True)
    rs._import_state(py._export_state())
    _check_stream(py, rs, _events(20))
    query = {"src": 1, "dst": 2, "t": 10**400}
    assert rs.score_one(query) == py.score_one(query) == np.finfo(float).max


def test_anoedge_single_cell_and_every_edge_rolls_over():
    params = {
        "sketch_rows": 1,
        "sketch_cols": 1,
        "n_hashes": 1,
        "time_decay_factor": 0.25,
        "seed": 4,
    }
    py = AnoEdgeL(**params, backend="python")
    rs = AnoEdgeL(**params, backend="rust")
    events = [{"src": 1, "dst": -1, "t": 7 * i} for i in range(40)]
    _check_stream(py, rs, events)


@pytest.mark.parametrize("dim", [1, 128, 1024, 8193])
def test_streamspot_signed_zero_long_shingles_and_centroid_ties(dim):
    params = {
        "sketch_dim": dim,
        "n_clusters": 3,
        "max_graphs": 3,
        "warm_up": 1,
        "shingle_size": 6,
        "edge_type_key": "kind",
        "seed": 75,
    }
    py = StreamSpot(**params, backend="python")
    rs = StreamSpot(**params, backend="rust")
    events = _events(95)
    for i, x in enumerate(events):
        x["graph"] = (-0.0, 0.0, -1.5, 2.5)[i % 4]
        x["src"] *= 0.25
    events.append({**events[-1], "graph": 7.5})
    _check_stream(py, rs, events)
    ids = [row[0] for row in rs._export_state()["graphs"]]
    assert ids == [0.0, -1.5, 7.5]
    assert math.copysign(1, ids[0]) == -1


@pytest.mark.parametrize("buffer_size", [16, 8192])
def test_streamspot_wide_sketch_preserves_nearest_centroid_tie(buffer_size):
    # Splitting after 8192 values rounds the second distance down by one
    # ulp. A single pairwise reduction gives a tie, choosing the first.
    dim = 8193
    row = (np.arange(dim) % 10 - 5) / 3.0
    centers = np.stack((row, np.roll(row, 2))).astype("<f8").tobytes()
    params = {"sketch_dim": dim, "shingle_size": 3, "n_clusters": 2, "seed": 10}
    py = StreamSpot(**params, backend="python")
    rs = StreamSpot(**params, backend="rust")
    for model in (py, rs):
        model.learn_many(_events(2))
        model._import_state({**model._export_state(), "centers": centers})
        with np.errstate():
            np.setbufsize(buffer_size)
            model.learn_one({"graph": 77, "src": 1, "dst": 2, "t": 100})
            assert np.getbufsize() == buffer_size
        counts = np.frombuffer(model._export_state()["counts"], dtype="<f8")
        assert counts.tolist() == [2.0, 1.0]
    assert py._export_state() == rs._export_state()


@pytest.mark.parametrize(("model", "params"), CASES)
def test_invalid_edge_leaves_clock_and_sketches_unchanged(model, params):
    detector = model(**params, seed=42, warm_up=2, backend="rust")
    x = {"src": 1, "dst": 1, "t": 2, "graph": 1, "kind": 7}
    detector.learn_one(x)
    saved = pickle.dumps(detector)
    for invalid in ({}, {**x, "t": 1}, {**x, "t": 2.5}, {**x, "src": math.inf}):
        for method in (detector.score_one, detector.learn_one):
            with pytest.raises(ValidationError):
                method(invalid)
            assert pickle.dumps(detector) == saved


@pytest.mark.parametrize(("model", "params"), CASES)
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_import_rejects_malformed_state_without_mutation(model, params, backend):
    detector = model(**params, seed=5, backend=backend, warm_up=1)
    detector.learn_many(_events(17))
    saved = detector._export_state()
    key = next(k for k, v in saved.items() if isinstance(v, bytes))
    for value in (saved[key][:-1], b"\xff" * len(saved[key])):
        with pytest.raises(ValueError):
            detector._import_state({**saved, key: value})
        assert detector._export_state() == saved
    if "graphs" in saved:
        with pytest.raises(ValueError):
            detector._import_state({**saved, "graphs": list(reversed(saved["graphs"]))})
    if "submatrices" in saved:
        bad = saved["submatrices"].copy()
        bad[0] = (1.0, [(0, 1.0), (0, 2.0)], [(1, 1.0)])
        with pytest.raises(ValueError):
            detector._import_state({**saved, "submatrices": bad})
    assert detector._export_state() == saved


def test_isconna_and_streamspot_import_accepts_bytearray():
    isconna = ISCONNA(sketch_width=13, n_hashes=4, seed=5, backend="rust")
    isconna.learn_many(_events(12))
    saved = isconna._export_state()
    restored_isconna = ISCONNA(sketch_width=13, n_hashes=4, seed=5, backend="rust")
    restored_isconna._import_state({**saved, "cells": bytearray(saved["cells"])})
    assert restored_isconna._export_state() == saved

    spot = StreamSpot(
        sketch_dim=7,
        shingle_size=2,
        n_clusters=2,
        max_graphs=4,
        warm_up=1,
        seed=5,
        backend="rust",
    )
    spot.learn_many(_events(12))
    spot_state = spot._export_state()
    graphs = [
        (graph_id, last_seen, bytearray(sketch), tail)
        for graph_id, last_seen, sketch, tail in spot_state["graphs"]
    ]
    restored_spot = StreamSpot(
        sketch_dim=7,
        shingle_size=2,
        n_clusters=2,
        max_graphs=4,
        warm_up=1,
        seed=5,
        backend="rust",
    )
    restored_spot._import_state(
        {
            "centers": bytearray(spot_state["centers"]),
            "counts": bytearray(spot_state["counts"]),
            "graphs": graphs,
        }
    )
    assert restored_spot._export_state() == spot_state
