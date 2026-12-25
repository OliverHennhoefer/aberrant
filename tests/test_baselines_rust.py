"""Cross-backend contract for the baselines and float64 KNN."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.model import NullModel, RandomModel, ThresholdModel
from aberrant.model.distance import KNN

CASES = [
    (NullModel, {}),
    (RandomModel, {"seed": 2**64 - 1}),
    (ThresholdModel, {"floor": {"x": -1.0}, "ceiling": 3.0}),
    (KNN, {"window_size": 5, "k": 3}),
]


@pytest.mark.parametrize("model, params", CASES)
def test_baseline_selection_without_extension(model, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    automatic = model(**params)
    assert automatic.active_backend == "python"
    with pytest.raises(ImportError, match=r"aberrant\[rust\]"):
        model(**params, backend="rust")
    with pytest.raises(ValueError, match="backend"):
        model(**params, backend="missing")

    def unexpected():
        raise AssertionError("explicit python probed for the extension")

    monkeypatch.setattr(backend, "rust_module", unexpected)
    python = model(**params, backend="python")
    assert python.clone().active_backend == "python"
    assert python.score_one({"x": 1.0}) == automatic.score_one({"x": 1.0})


@pytest.mark.parametrize("model, params", CASES)
@pytest.mark.parametrize("split", [0, 3, 10, 13])
def test_baseline_portable_checkpoints(model, params, split, monkeypatch):
    pytest.importorskip("aberrant_rs")
    reference = model(**params, backend="python")
    automatic = model(**params)
    assert automatic.active_backend == "rust"
    events = [{"x": float(i % 9 - 4), "y": i / 2} for i in range(40)]

    def replay(target, rows):
        for event in rows:
            assert reference.readiness == target.readiness
            assert reference.score_one(event) == target.score_one(event)
            target.learn_one(event)
            reference.learn_one(event)

    explicit = model(**params, backend="rust")
    replay(automatic, events[:split])
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        pure = pickle.loads(pickle.dumps(automatic))
        assert pure.active_backend == "python"
        replay(pure, events[split : split + 10])
        checkpoint = pickle.dumps(pure)
        with pytest.raises(ImportError):
            pickle.loads(pickle.dumps(explicit))
    resumed = pickle.loads(checkpoint)
    assert resumed.active_backend == "rust"
    replay(resumed, events[split + 10 :])
    resumed.reset()
    assert resumed.get_params() == automatic.get_params()
    assert resumed.score_many(events) == automatic.clone().score_many(events)


@pytest.mark.parametrize("width", [1, 3, 7, 8, 9, 127, 128, 129, 256, 511, 8193])
def test_knn_distances_and_partition_are_bit_exact(width):
    pytest.importorskip("aberrant_rs")
    params = {"k": 7, "window_size": 11}
    numpy = KNN(**params, backend="numpy")
    rust = KNN(**params, backend="rust")
    rng = np.random.default_rng(width)
    for i, row in enumerate(rng.normal(size=(28, width))):
        event = {str(j): float(x) for j, x in enumerate(row)}
        if i % 2:
            event = dict(reversed(event.items()))
        assert numpy.score_one(event) == rust.score_one(event)
        for model in (numpy, rust):
            model.learn_one(event)
            with pytest.raises(ValidationError):
                model.learn_one({"0": float("inf")})
            with pytest.raises(ValidationError):
                model.score_one({"unknown": 2.0})
        assert numpy.n_samples_seen == rust.n_samples_seen


def test_threshold_checks_late_features_and_uses_python_bound_comparisons():
    pytest.importorskip("aberrant_rs")
    model = ThresholdModel(floor={"x": 2**53 + 1}, ceiling={"y": 2.0}, backend="rust")
    assert model.score_one({"x": float(2**53)}) == 1.0
    assert model.score_one({"z": 4.0, "y": 2.0}) == 0.0
    with pytest.raises(ValidationError):
        model.score_one({"y": 3.0, "x": np.nan})


def test_null_batch_consumes_iterators_and_preserves_failures():
    pytest.importorskip("aberrant_rs")
    model = NullModel(backend="rust")
    assert model.score_many([{}] * 100) == [0.0] * 100
    assert model.score_many(iter([{}, {}])) == [0.0, 0.0]

    def stream():
        yield {}
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        model.score_many(stream())
