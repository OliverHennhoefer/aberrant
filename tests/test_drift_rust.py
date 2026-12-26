"""Exercise change points, repeated resets and portable drift checkpoints."""

import math
import pickle
import sys

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.drift import ADWIN, CUSUM, KSWIN, PageHinkley
from aberrant.drift.kswin import _ks_two_sample
from aberrant.exceptions import ValidationError
from tests.backend_helpers import switch_backend


@pytest.mark.parametrize("cls", [ADWIN, CUSUM, KSWIN, PageHinkley])
def test_explicit_and_unavailable_drift_backends(cls, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls().active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust")
    with pytest.raises(ValueError, match="backend"):
        cls(backend="other")

    def unexpected():
        raise AssertionError("probing native module for explicit python")

    monkeypatch.setattr(backend, "rust_module", unexpected)
    assert not cls(backend="python").update(0.0)


@pytest.mark.parametrize("limit", [1, 2, 5, 11])
@pytest.mark.parametrize("capacity", [None, 29, 133])
def test_adwin_exact_histogram_expiry_and_detections(limit, capacity, monkeypatch):
    pytest.importorskip("aberrant_rs")
    params = {"clock": 3, "max_window_size": capacity, "max_buckets": limit}
    reference = ADWIN(backend="python", **params)
    native = ADWIN(**params)
    assert native.active_backend == "rust"
    changes = 0
    for i, noise in enumerate(np.random.default_rng(42).standard_normal(1251).tolist()):
        if i in (0, 5, 76, 80, 805, 897):
            native = switch_backend(native, monkeypatch)
        x = noise / 16 + (i // 150) % 3
        assert reference.update(x) == native.update(x)
        changes += int(native.drift_detected)
        assert reference.n_detections == native.n_detections == changes
        assert reference.width == native.width
        assert reference.estimation == native.estimation
        assert reference.variance == native.variance
        if not i % 19 or native.drift_detected:
            assert reference._bucket_count == native._bucket_count
            assert reference._bucket_sum == native._bucket_sum
            assert reference._bucket_variance == native._bucket_variance
    if capacity is None:
        assert changes > 0
    for model in (reference, native):
        model._remove_oldest(17)
    assert reference.__getstate__() | {"backend": "auto"} == native.__getstate__()
    native.reset()
    assert native.width == native.n_detections == 0


@pytest.mark.parametrize("mode", ["up", "down", "both"])
@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (CUSUM, {"warm_up": 12}),
        (CUSUM, {"target": 0.1, "scale": 1.0}),
        (CUSUM, {"target": 1.0, "warm_up": 15}),
        (PageHinkley, {"warm_up": 7, "threshold": 4, "alpha": 0.92}),
    ],
)
def test_direction_onset_and_restarts(cls, params, mode, monkeypatch):
    pytest.importorskip("aberrant_rs")
    reference = cls(mode=mode, backend="python", **params)
    native = cls(mode=mode, **params)
    assert native.active_backend == "rust"
    values = np.random.default_rng(33).standard_normal(880)
    values[0:48] = 1.25
    values[48:56] = -1.0
    values[192:512] += 4
    values[600:720] -= 4
    for i, x in enumerate(values.tolist()):
        if i in (4, 7, 130, 135):
            native = switch_backend(native, monkeypatch)
        assert reference.update(x) == native.update(x)
        assert reference.drift_detected == native.drift_detected
        assert reference.n_detections == native.n_detections
        if cls is CUSUM:
            assert reference.direction == native.direction
            assert reference.onset == native.onset
            assert reference.statistic == native.statistic
        else:
            assert native.mean == reference.mean
        assert reference.__getstate__() | {"backend": "auto"} == native.__getstate__()
    assert native.n_detections
    state = pickle.dumps(native)
    with pytest.raises(ValidationError):
        native.update(math.nan)
    assert state == pickle.dumps(native)


@pytest.mark.parametrize(("width", "sample"), [(7, 1), (57, 21), (100, 30), (331, 153)])
def test_kswin_exact_ties_p_values_and_subsampling(width, sample, monkeypatch):
    pytest.importorskip("aberrant_rs")
    params = {"seed": 42, "window_size": width, "stat_size": sample}
    reference = KSWIN(**params, backend="python")
    native = KSWIN(**params)
    assert native._rng.active_backend == "rust"
    values = np.random.default_rng(1).integers(5, size=1351).tolist()
    for i, observation in enumerate(values):
        if i in (1, 19, 559, 656):
            native = switch_backend(native, monkeypatch)
        x = observation + 10 * (i // 443 % 2)
        assert native.update(x) == reference.update(x)
        assert native.n_detections == reference.n_detections
        assert native.p_value == reference.p_value
        assert native.statistic == reference.statistic
        assert native._window == reference._window
        assert native._rng.state == reference._rng.state
        assert native._rng.active_backend == native.active_backend
    if sample > 1:
        assert native.n_detections
    native.reset()
    assert native._rng.state == reference.clone()._rng.state


def test_ks_equal_sample_probability_handles_ties_and_rejects_bad_samples():
    rs = pytest.importorskip("aberrant_rs")
    for n in (1, 2, 5, 13, 39, 127):
        for h in range(n + 1):
            first = [0.0] * h + [1.0] * (n - h)
            second = [1.0] * n
            assert rs.ks_two_sample(first, second) == _ks_two_sample(first, second)
    for invalid in ([], [1, 2], [math.nan], [math.inf]):
        with pytest.raises(ValueError):
            rs.ks_two_sample(invalid, [0.0])


def test_large_counters_and_extreme_opposite_means():
    pytest.importorskip("aberrant_rs")
    observed = []
    for impl in ("python", "rust"):
        detector = ADWIN(
            backend=impl,
            max_window_size=10**30,
            max_buckets=10**30,
            min_window_length=10**25,
        )
        detector._samples_since_reset = 10**50
        assert not detector.update(0.0)
        assert detector._samples_since_reset == 10**50 + 1
        page = PageHinkley(backend=impl)
        page.update(sys.float_info.max)
        page.update(-sys.float_info.max)
        values = [page.mean]
        page._n = 10**35
        page.update(-sys.float_info.max)
        page.update(sys.float_info.max)
        observed.append([*values, page.mean, page._n])
    assert observed[0] == observed[1]


def test_adwin_rejects_nonfinite_observations_before_expiry():
    rs = pytest.importorskip("aberrant_rs")
    window = rs.AdwinBuckets(2, 2)
    for x in (1.0, 2.0):
        window.update(x, False, 1, 0.1)
    before = window.buckets(), window.moments()
    for x in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="observation must be finite"):
            window.update(x, False, 1, 0.1)
        assert before == (window.buckets(), window.moments())


def test_adwin_rejects_inconsistent_restore_without_mutating_previous_state():
    rs = pytest.importorskip("aberrant_rs")
    window = rs.AdwinBuckets(3, 14)
    window.update(1.0, False, 4, 0.1)
    old = window.buckets()
    with pytest.raises(ValueError):
        window.restore(old, (5, 1.0, 0.0))
    assert old == window.buckets()
    with pytest.raises(ValueError):
        window.restore([[(0.0, 0.0)]] * 200, (1, 1.0, 0.0))
    assert old == window.buckets()
    for rows in ([[(1.0, 0.0)] * 4], [old[0], []]):
        with pytest.raises(ValueError):
            window.restore(rows, (len(rows[0]), 1.0, 0.0))
        assert window.buckets() == old

    with pytest.raises(ValueError):
        window.restore(old, (1, 1.0, 0.0), samples=0)
    assert window.buckets() == old

    for level, bucket in ((0, (math.inf, 0.0)), (0, (1.0, 1.0)), (1, (2.0, -1.0))):
        with pytest.raises(ValueError, match="invalid ADWIN bucket"):
            window.restore([[]] * level + [[bucket]], (2**level, 1.0, 0.0))
        assert window.buckets() == old


def test_adwin_restores_remaining_buckets_after_the_failed_pair_expires():
    pytest.importorskip("aberrant_rs")
    model = ADWIN(max_buckets=1, max_window_size=4, min_window_length=1, backend="rust")
    model.update(-6.8e153)
    for x in (6.8e153, 0.0, 0.0):
        with pytest.raises(OverflowError):
            model.update(x)
    model.update(0.0)
    assert model._bucket_count == [2, 1]
    restored = pickle.loads(pickle.dumps(model))
    assert restored.__getstate__() == model.__getstate__()
    for x in range(8):
        assert restored.update(x) == model.update(x)
        assert restored.__getstate__() == model.__getstate__()


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("level", [0, 1, 3])
def test_adwin_restores_an_interrupted_merge(backend, level):
    pytest.importorskip("aberrant_rs")
    model = ADWIN(max_buckets=1, backend=backend)
    with pytest.raises(OverflowError):
        for x in (1e200, -1e200):
            for _ in range(2**level):
                model.update(x)
    state = model.__getstate__() | {"backend": "rust"}
    restored = ADWIN.__new__(ADWIN)
    restored.__setstate__(state)
    assert restored.__getstate__() == state
    assert pickle.loads(pickle.dumps(restored)).__getstate__() == state
    for instance in (model, restored):
        with pytest.raises(OverflowError):
            for _ in range(2**level):
                instance.update(1.0)
    assert restored.__getstate__() == model.__getstate__() | {"backend": "rust"}


@pytest.mark.parametrize(
    ("params", "prefix", "value", "error"),
    [
        ({"delta": 5e-324, "clock": 1}, [0.0] * 10, 0.0, ZeroDivisionError),
        ({"max_buckets": 1}, [1e200], -1e200, OverflowError),
    ],
)
def test_adwin_moments_stay_in_sync_on_arithmetic_error(params, prefix, value, error):
    pytest.importorskip("aberrant_rs")
    moments = []
    for impl in ("python", "rust"):
        detector = ADWIN(**params, backend=impl)
        for x in prefix:
            detector.update(x)
        with pytest.raises(error):
            detector.update(value)
        moments.append((detector.width, detector.estimation, detector.variance))
    assert moments[0] == moments[1]


@pytest.mark.parametrize("cls", [ADWIN, CUSUM, KSWIN, PageHinkley])
def test_pre_backend_checkpoints_resume_on_auto(cls):
    # Old checkpoints have no backend selector. KSWIN must keep the actual
    # key, even though its default seed parameter is None.
    python = cls(backend="python")
    for i in range(123):
        python.update(float(i % 5))
    state = pickle.loads(pickle.dumps(python.__getstate__()))
    del state["backend"]
    resumed = cls.__new__(cls)
    resumed.__setstate__(state)
    assert resumed.backend == "auto"
    if cls is KSWIN:
        assert resumed._rng.key == python._rng.key
        assert resumed._rng.active_backend == resumed.active_backend
    for i in range(256):
        x = float(i % 5 + i // 128 * 10)
        assert resumed.update(x) == python.update(x)
    if cls is KSWIN:
        assert resumed._rng.state == python._rng.state
        assert resumed.p_value == python.p_value
    else:
        assert resumed.__getstate__() == python.__getstate__() | {"backend": "auto"}


def test_adwin_rejects_conflicting_portable_bucket_counts():
    pytest.importorskip("aberrant_rs")
    model = ADWIN(backend="rust")
    model.update(1.0)
    state = model.__getstate__()
    state["_bucket_count"][0] += 1
    with pytest.raises(ValueError, match="invalid ADWIN bucket counts"):
        ADWIN.__new__(ADWIN).__setstate__(state)
