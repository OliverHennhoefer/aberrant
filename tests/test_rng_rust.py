"""The Rust port of the random stream against the Python ``Rng``.

``aberrant_rs`` is built from ``crates/aberrant-py`` by
``uv sync --extra rust``; without it these tests are skipped. Both sides run
the same random sequence of draws and must agree on every value and on the
generator state after each draw.
"""

from __future__ import annotations

import copy
import pickle
import secrets
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aberrant._utils import backend
from aberrant._utils.rng import Rng

aberrant_rs = pytest.importorskip("aberrant_rs")

WORDS = st.integers(0, 2**64 - 1)
KEYS = st.tuples(WORDS, st.lists(WORDS, max_size=3))
FLOATS = st.floats(-1e6, 1e6, allow_nan=False)


def _int64_bounds() -> st.SearchStrategy[tuple[int, int]]:
    edge = st.sampled_from([-(2**63), -1, 0, 1, 2**32, 2**62, 2**63 - 1])
    value = st.one_of(edge, st.integers(-(2**63), 2**63 - 1))
    return st.tuples(value, value).filter(lambda b: b[0] < b[1])


OPERATIONS = st.one_of(
    st.tuples(st.just("raw")),
    st.tuples(st.just("random")),
    st.tuples(st.just("uniform"), FLOATS, FLOATS),
    st.tuples(st.just("integers"), _int64_bounds()),
    st.tuples(st.just("full_span")),
    st.tuples(st.just("sample"), st.integers(1, 2**40), st.integers(0, 12)),
    st.tuples(
        st.just("weighted"),
        st.lists(st.floats(0.0, 1e3), min_size=1, max_size=8).filter(
            lambda p: sum(p) > 0.0
        ),
    ),
    st.tuples(st.just("normal")),
    st.tuples(st.just("exponential")),
    st.tuples(st.just("poisson"), st.floats(0.0, 2000.0)),
    st.tuples(st.just("advance"), st.integers(-(10**6), 10**6)),
)


def _apply(op: tuple, py: Rng, rs: aberrant_rs.Rng) -> None:
    name = op[0]
    if name == "raw":
        assert rs.raw() == py.raw()
    elif name == "random":
        assert rs.random() == py.random()
    elif name == "uniform":
        assert rs.uniform(op[1], op[2]) == py.uniform(op[1], op[2])
    elif name == "integers":
        low, high = op[1]
        assert rs.integers(low, high) == int(py.integers(low, high))
    elif name == "full_span":
        assert rs.integers(0, 2**64) == int(py.integers(0, 2**64, dtype=np.uint64))
    elif name == "sample":
        n, size = op[1], min(op[2], op[1])
        assert rs.sample(n, size) == py.choice(n, size, replace=False).tolist()
    elif name == "weighted":
        assert rs.weighted(op[1]) == py.choice(len(op[1]), p=op[1])
    elif name == "normal":
        assert rs.standard_normal() == py.standard_normal()
    elif name == "exponential":
        assert rs.standard_exponential() == py.standard_exponential()
    elif name == "poisson":
        assert rs.poisson(op[1]) == py.poisson(op[1])
    else:
        rs.advance(op[1])
        py.advance(op[1])


@settings(max_examples=300, deadline=None)
@given(key=KEYS, operations=st.lists(OPERATIONS, min_size=1, max_size=20))
def test_rust_matches_python_draw_for_draw(key, operations):
    seed, path = key
    py, rs = Rng(seed, path=path), aberrant_rs.Rng(seed, path=path)
    assert rs.key == list(py.key)
    assert rs.state == py.state
    for op in operations:
        _apply(op, py, rs)
        assert rs.state == py.state, op


@settings(max_examples=50, deadline=None)
@given(key=KEYS, path=st.lists(WORDS, max_size=3))
def test_children_match(key, path):
    seed, root_path = key
    py = Rng(seed, path=root_path).child(*path)
    rs = aberrant_rs.Rng(seed, path=root_path).child(*path)
    assert rs.key == list(py.key)
    assert rs.state == py.state


def test_normal_calls_match_bitwise_and_consume_two_uniforms_each():
    python = Rng(42, backend="python")
    native = Rng(42, backend="rust")
    direct = aberrant_rs.Rng(42)
    for _ in range(2048):
        expected = python.standard_normal().hex()
        assert (
            native.standard_normal().hex() == direct.standard_normal().hex() == expected
        )
        expected = python.normal(1.5, 0.75).hex()
        assert (
            native.normal(1.5, 0.75).hex() == direct.normal(1.5, 0.75).hex() == expected
        )
        assert python.state == native.state == direct.state
    for shape in ((), (0,), (1,), (65, 17), (65_536,)):
        expected = python.standard_normal(shape)
        actual = native.standard_normal(shape)
        assert expected.shape == actual.shape == shape
        assert expected.dtype == actual.dtype == np.float64
        assert expected.tobytes() == actual.tobytes()
        direct.advance(2 * expected.size)
        assert python.state == native.state == direct.state


@pytest.mark.parametrize(
    "method, args",
    [
        ("raw_many", (sys.maxsize,)),
        ("random_many", (sys.maxsize,)),
        ("sample", (sys.maxsize, sys.maxsize)),
    ],
)
def test_impossible_output_sizes_fail_before_drawing(method, args):
    rng = aberrant_rs.Rng(3)
    before = rng.state
    with pytest.raises(MemoryError):
        getattr(rng, method)(*args)
    assert rng.state == before


@pytest.mark.parametrize("span", [37, 2**32 - 1, 2**32, 2**32 + 1, 2**63 + 1])
def test_bounded_draw_with_a_zero_first_word(span):
    py, rs = Rng(7, backend="python"), aberrant_rs.Rng(7)
    # Force the rare rejection path even at small bounds. A power of two
    # accepts zero immediately.
    py.state = rs.state = 0, py.state[1]
    assert rs.integers(span) == py.integers(span, dtype=np.uint64)
    assert rs.state == py.state
    assert rs.raw() == py.raw()


def test_bulk_draws_match():
    py, rs = Rng(3), aberrant_rs.Rng(3)
    assert rs.raw_many(1000) == py.raw(1000).tolist()
    assert rs.random_many(1000) == py.random(1000).tolist()
    assert rs.state == py.state


def test_state_round_trips_and_copies_are_independent():
    rs = aberrant_rs.Rng(5)
    saved = rs.state
    first = rs.random_many(4)
    rs.state = saved
    assert rs.random_many(4) == first
    clone = copy.deepcopy(rs)
    assert clone.random() == rs.random()
    clone.random()
    assert clone.state != rs.state
    assert repr(aberrant_rs.Rng(7, path=[1])) == "Rng(key=(7, 1))"


@pytest.mark.parametrize("name", ["SDOStream", "LODA", "MStream", "RSHash"])
def test_native_reset_seed_precedence(monkeypatch, name):
    draws = []

    def next_seed(bits):
        draws.append(bits)
        return len(draws)

    monkeypatch.setattr(secrets, "randbits", next_seed)
    detector = getattr(aberrant_rs, name)
    seeded = detector(seed=0)
    seeded.reset(seed=7)
    assert seeded.export_state()["rng"] == Rng(7, backend="python").state
    seeded.reset()
    assert seeded.export_state()["rng"] == Rng(0, backend="python").state
    assert not draws

    unseeded = detector()
    assert unseeded.export_state()["rng"] == Rng(1, backend="python").state
    unseeded.reset()
    assert unseeded.export_state()["rng"] == Rng(2, backend="python").state
    assert draws == [64, 64]


def test_xstream_random_stream_override_preserves_zero():
    seeded = aberrant_rs.XStream(seed=7)
    override = aberrant_rs.XStream(seed=7, rng_seed=0)
    assert seeded.export_state()["rng"] == Rng(7, backend="python").state
    assert override.export_state()["rng"] == Rng(0, backend="python").state


def test_unseeded_streams_differ():
    assert aberrant_rs.Rng().key != aberrant_rs.Rng().key


def test_invalid_arguments_raise_value_error():
    rs = aberrant_rs.Rng(1)
    for call in (
        lambda: rs.integers(5, 5),
        lambda: rs.integers(0, 2**64 + 1),
        lambda: rs.sample(3, 4),
        lambda: rs.sample(0, 0),
        lambda: rs.weighted([0.0, 0.0]),
        lambda: rs.weighted([1.0, float("nan")]),
        lambda: rs.weighted([1.7e308, 1.7e308]),
        lambda: rs.poisson(-1.0),
        lambda: rs.poisson(1e25),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("seed", [0, 42, 2**64 - 1])
def test_mixed_array_and_scalar_stream_survives_backend_switch(seed, monkeypatch):
    """Check actual NumPy arrays and position after every operation, not just scalars."""
    numpy = Rng(seed, backend="python").child(0, 2**64 - 1)
    rust = Rng(seed, backend="auto").child(0, 2**64 - 1)
    assert numpy.active_backend == "python"
    assert rust.active_backend == "rust"
    operations = [
        lambda r: r.raw((7, 9)),
        lambda r: r.random((3, 0)),
        lambda r: r.raw(()),
        lambda r: r.random((2, 11)),
        lambda r: r.uniform(-1e308, 1e308),
        lambda r: r.uniform(np.arange(3), np.arange(3) + 2, (9, 3)),
        lambda r: r.integers(-(2**63), 2**63, size=(2, 11)),
        lambda r: r.integers(2**63 + 1, size=513, dtype="uint64"),
        lambda r: r.integers(-(2**63), 1),
        lambda r: r.choice(101, size=(7, 11), replace=False),
        lambda r: r.choice(2**62 + 2**50, size=513, replace=False),
        lambda r: r.choice(["x", "y", "z"], size=7, p=[0.1, 0.6, 0.3]),
        lambda r: r.standard_normal(),
        lambda r: r.normal(2.0, 0.25),
        lambda r: r.standard_exponential(),
        lambda r: r.normal(-2.0, 1.5, (9, 7)),
        lambda r: r.standard_exponential(17),
        lambda r: r.poisson(1250.0, (5, 6)),
        lambda r: r.advance(2**148 + 7),
        lambda r: r.advance(-(2**130 + 1)),
        lambda r: r.raw(11),
    ]
    for index, operation in enumerate(operations):
        np.testing.assert_array_equal(operation(rust), operation(numpy), strict=True)
        assert rust.key == numpy.key
        assert rust.state == numpy.state
        if index == 8:
            with monkeypatch.context() as patch:
                patch.setattr(backend, "rust_module", lambda: None)
                restored = pickle.loads(pickle.dumps(rust))
                assert restored.active_backend == "python"
                assert restored.raw() == numpy.raw()
                checkpoint = pickle.dumps(restored)
            rust = pickle.loads(checkpoint)
            assert rust.active_backend == "rust"
            assert rust.state == numpy.state
    for clone in (copy.copy(rust), copy.deepcopy(rust)):
        assert clone.state == rust.state
        assert clone.active_backend == "rust"
        clone.raw()
        assert clone.state != rust.state


@pytest.mark.parametrize(
    "method, dtype",
    [("fill_raw", "uint64"), ("fill_random", "float64"), ("fill_bounded", "uint64")],
)
def test_array_draw_failure_preserves_state(method, dtype):
    rng = aberrant_rs.Rng(7)
    before = rng.state
    output = np.empty(10, dtype=dtype)
    output.flags.writeable = False
    extra = [137] if method == "fill_bounded" else []
    with pytest.raises(BufferError, match="read-only"):
        getattr(rng, method)(output, *extra)
    assert before == rng.state

    # A writable strided view must receive the original stream, in order.
    expected = Rng(7, backend="python")
    actual = np.zeros(20, dtype=dtype)
    getattr(rng, method)(actual[::-2], *extra)
    if method == "fill_bounded":
        values = expected.integers(137, size=10, dtype=np.uint64)
    elif method == "fill_random":
        values = expected.random(10)
    else:
        values = expected.raw(10)
    np.testing.assert_array_equal(actual[::-2], values, strict=True)
    assert not actual[::2].any()
    assert expected.state == rng.state
    assert expected.raw() == rng.raw()
