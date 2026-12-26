"""Tests of aberrant's seeded random stream against its specification."""

from __future__ import annotations

import copy
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aberrant._utils.rng import Rng, stream_state
from tests.rng_reference import Reference
from tests.rng_vectors import PATH, vectors

KEYS = [(0,), (1,), (42,), (2**64 - 1,), (7, 0), (7, 1), (7, 1, 2**63)]
words = st.integers(min_value=0, max_value=2**64 - 1)
keys = st.lists(words, min_size=1, max_size=4).map(tuple)


def _rng(key: tuple[int, ...]) -> Rng:
    return Rng(key[0], path=key[1:])


@pytest.mark.parametrize("key", KEYS)
def test_state_and_raw_outputs_follow_the_specification(key):
    reference = Reference(key)
    rng = _rng(key)
    assert rng.state == (reference.state, reference.increment)
    assert rng.raw(1000).tolist() == [reference.next() for _ in range(1000)]
    assert rng.raw() == reference.next()


@pytest.mark.parametrize("key", KEYS)
def test_uniforms_follow_the_specification(key):
    reference = Reference(key)
    rng = _rng(key)
    assert rng.random(500).tolist() == [reference.random() for _ in range(500)]
    assert rng.random() == reference.random()
    assert rng.uniform(-3.0, 5.0) == reference.uniform(-3.0, 5.0)
    lows = np.array([0.0, -1.0, 10.0])
    highs = np.array([1.0, 1.0, 20.0])
    expected = [reference.uniform(lo, hi) for lo, hi in zip(lows, highs, strict=True)]
    assert rng.uniform(lows, highs).tolist() == expected


SPANS = [1, 2, 3, 10, 1000, 2**31 - 1, 2**32, 2**53 + 1, 2**63, 2**63 + 1, 2**64 - 1]


@pytest.mark.parametrize("span", SPANS)
def test_bounded_integers_follow_the_specification(span):
    # A span just above 2**63 rejects about half of all outputs.
    reference = Reference((3, span % 2**64))
    rng = _rng((3, span % 2**64))
    dtype = np.uint64 if span > 2**63 else np.int64
    values = rng.integers(0, span, size=300, dtype=dtype).tolist()
    assert values == [reference.integers(0, span) for _ in range(300)]
    assert int(rng.integers(0, span, dtype=dtype)) == reference.integers(0, span)
    assert rng.state == (reference.state, reference.increment)


def test_uniform_overflowing_width_uses_one_draw_per_element():
    scalar, vector = Rng(42), Rng(42)
    lows = [-1e308, 0.0, -1e308]
    highs = [1e308, 1.0, 1e308]
    expected = [scalar.uniform(a, b) for a, b in zip(lows, highs, strict=True)]
    with np.errstate(all="raise"):
        actual = vector.uniform(np.array(lows), np.array(highs))
    assert np.isfinite(actual).all()
    assert actual.tolist() == expected
    assert scalar.state == vector.state


def test_full_range_and_negative_integers():
    reference = Reference((5,))
    rng = Rng(5)
    full = rng.integers(0, 2**64, size=10, dtype=np.uint64).tolist()
    assert full == [reference.next() for _ in range(10)]
    signed = rng.integers(-(2**63), 2**63, size=10).tolist()
    assert signed == [reference.integers(-(2**63), 2**63) for _ in range(10)]
    small = rng.integers(-5, 5, size=(4, 3), dtype=np.int32)
    assert small.dtype == np.int32 and small.shape == (4, 3)
    assert small.ravel().tolist() == [reference.integers(-5, 5) for _ in range(12)]


@pytest.mark.parametrize(
    ("n", "size"), [(1, 1), (5, 5), (10, 3), (1000, 50), (2**40, 20)]
)
def test_sampling_without_replacement_is_a_partial_fisher_yates(n, size):
    reference = Reference((11, n))
    rng = _rng((11, n))
    assert rng.choice(n, size=size, replace=False).tolist() == reference.sample(n, size)
    assert rng.state == (reference.state, reference.increment)


@pytest.mark.parametrize("seed", [0, 7, 42, 2**64 - 1])
def test_repeated_rejections_preserve_order_and_stream_position(seed):
    reference = Reference((seed,))
    rng = Rng(seed)
    bound = 2**63 + 1
    population = 2**62 + 2**50
    for size in (0, 1, 257, 4096):
        actual = rng.integers(bound, size=(size, 1), dtype=np.uint64)
        assert actual.ravel().tolist() == [
            reference.bounded(bound) for _ in range(size)
        ]
        assert rng.state == (reference.state, reference.increment)
        assert rng.choice(population, size, replace=False).tolist() == reference.sample(
            population, size
        )
        assert rng.state == (reference.state, reference.increment)
        assert rng.raw() == reference.next()


def test_choice_with_replacement_pool_and_probabilities():
    reference = Reference((13,))
    rng = Rng(13)
    pool = np.array([-1.0, 1.0])
    assert rng.choice(pool, size=20).tolist() == [
        pool[reference.integers(0, 2)] for _ in range(20)
    ]
    p = [0.1, 0.0, 0.5, 0.4, 0.0]
    assert [rng.choice(5, p=p) for _ in range(50)] == [
        reference.weighted(p) for _ in range(50)
    ]
    assert rng.choice(5, size=50, p=p).tolist() == [
        reference.weighted(p) for _ in range(50)
    ]


@pytest.mark.parametrize("key", KEYS)
def test_scalar_normals_match_the_reference(key):
    reference, rng = Reference(key), _rng(key)
    for _ in range(1024):
        assert rng.standard_normal().hex() == reference.standard_normal().hex()
    assert rng.state == (reference.state, reference.increment)


@pytest.mark.parametrize("key", KEYS)
def test_transcendental_draws_follow_the_specification(key):
    reference = Reference(key)
    rng = _rng(key)
    np.testing.assert_allclose(
        rng.standard_normal(200),
        [reference.standard_normal() for _ in range(200)],
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        rng.normal(2.0, 3.0, size=5),
        [2.0 + 3.0 * reference.standard_normal() for _ in range(5)],
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        rng.standard_exponential(200),
        [reference.standard_exponential() for _ in range(200)],
        rtol=1e-14,
    )
    # Whatever the math library, the same number of outputs was consumed.
    assert rng.state == (reference.state, reference.increment)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0, 6.0, 37.5, 499.0, 1234.5])
def test_poisson_follows_the_specification(lam):
    reference = Reference((17,))
    rng = Rng(17)
    assert rng.poisson(lam, size=100).tolist() == [
        reference.poisson(lam) for _ in range(100)
    ]
    assert rng.poisson(lam) == reference.poisson(lam)
    assert rng.state == (reference.state, reference.increment)


def test_poisson_has_the_right_moments():
    counts = Rng(19).poisson(6.0, size=20_000)
    assert abs(counts.mean() - 6.0) < 0.1
    assert abs(counts.var() - 6.0) < 0.3


def test_normal_preserves_broadcasting_and_zero_dimensional_inputs():
    rng, reference = Rng(42), Reference((42,))
    for loc, scale in [(1, 2), (1.0, 2.0), (np.array(1.0), np.float64(2.0))]:
        assert rng.normal(loc, scale) == 1.0 + 2.0 * reference.standard_normal()
    # Array inputs still use the same vector transform as an explicit size.
    checkpoint = copy.copy(rng)
    offsets = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        rng.normal(offsets, 2.0), offsets + 2.0 * checkpoint.standard_normal(3)
    )
    assert rng.state == checkpoint.state


def test_arrays_match_scalar_draws_in_order():
    a, b = Rng(23), Rng(23)
    assert a.integers(0, 7, size=(2, 3)).ravel().tolist() == [
        int(b.integers(0, 7)) for _ in range(6)
    ]
    assert a.random((2, 2)).ravel().tolist() == [b.random() for _ in range(4)]
    assert a.standard_normal(3).tolist() == [b.standard_normal() for _ in range(3)]
    assert a.state == b.state


def test_children_are_named_by_their_keys():
    root = Rng(99)
    assert root.child(3).key == (99, 3)
    assert root.child(3).child(4).key == (99, 3, 4)
    assert root.child(3).state == Rng(99, path=(3,)).state
    assert root.child(3).state != root.child(4).state != root.state
    unseeded = Rng()
    assert unseeded.child(1).key == (unseeded.key[0], 1)


@given(keys)
@settings(max_examples=200)
def test_distinct_keys_give_distinct_states(key):
    extended = (*key, 0)
    assert stream_state(key) != stream_state(extended)
    assert _rng(key).raw() == Reference(key).next()


def test_state_round_trips_through_copy_pickle_and_advance():
    rng = Rng(29)
    rng.random(10)
    for clone in (copy.copy(rng), copy.deepcopy(rng), pickle.loads(pickle.dumps(rng))):
        assert clone.key == rng.key
        assert clone.state == rng.state
    saved = rng.state
    expected = rng.raw(5).tolist()
    rng.advance(-5)
    assert rng.state == saved
    assert rng.raw(5).tolist() == expected


@pytest.mark.parametrize("seed", [-1, 2**64, 1.5, "1", True])
def test_invalid_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="seed"):
        Rng(seed)


def test_invalid_arguments_are_rejected():
    rng = Rng(31)
    with pytest.raises(ValueError):
        rng.integers(5, 5)
    with pytest.raises(ValueError):
        rng.integers(0, 2**31 + 1, dtype=np.int32)
    with pytest.raises(ValueError):
        rng.choice(3, size=4, replace=False)
    with pytest.raises(ValueError):
        rng.choice(0)
    with pytest.raises(ValueError):
        rng.poisson(-1.0)
    for p in ([0.0, 0.0], [1.0, -0.5], [1.0, np.nan], [1.7e308, 1.7e308]):
        with pytest.raises(ValueError, match="probabilities"):
            rng.choice(2, p=p)


def _ulp_distance(a: int, b: int) -> int:
    def _order(bits: int) -> int:
        magnitude = bits & 0x7FFF_FFFF_FFFF_FFFF
        return -magnitude if bits >> 63 else magnitude

    return abs(_order(a) - _order(b))


def test_vector_file_is_current():
    stored = json.loads(PATH.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(vectors()))
    assert stored.keys() == current.keys()
    for key in stored:
        if key != "normal":
            assert stored[key] == current[key], key
    assert stored["normal"].keys() == current["normal"].keys()
    assert stored["normal"]["key"] == current["normal"]["key"]
    for field in ("normal_bits", "exponential_bits"):
        expected = stored["normal"][field]
        actual = current["normal"][field]
        assert len(actual) == len(expected), field
        # Math libraries (e.g. glibc vs MSVC libm) may round log/cos/sqrt
        # differently in the last place.
        assert all(
            _ulp_distance(a, b) <= 1 for a, b in zip(actual, expected, strict=True)
        ), field


def test_library_draws_only_from_rng():
    root = Path(__file__).parents[1] / "aberrant"
    forbidden = re.compile(
        r"np\.random\.|^\s*import random\b|^\s*from random import", re.M
    )
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path.name != "rng.py" and forbidden.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
