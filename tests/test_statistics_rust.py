"""Bit-exact reference replay for windows, covariance and score ensembles."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.model import RandomModel, ScoreEnsemble
from aberrant.model.stat import (
    MovingCorrelationCoefficient,
    MovingCovariance,
    MovingMAD,
    MovingMahalanobisDistance,
    MovingZScore,
)

MODELS = [
    MovingMAD,
    MovingZScore,
    MovingCovariance,
    MovingCorrelationCoefficient,
    MovingMahalanobisDistance,
]


def _events(width, size):
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(size, width))
    # Repeats, large translations, constant windows and exact ties.
    rows[:12] = 4.0
    rows[40:80] = np.round(rows[40:80])
    rows[120:155] += 1e6
    for i, row in enumerate(rows):
        event = {str(j): x for j, x in enumerate(row.tolist())}
        yield dict(reversed(event.items())) if i % 2 else event


def _replay(reference, native, events):
    for event in events:
        assert reference.readiness == native.readiness
        score = reference.score_one(event)
        assert score == native.score_one(event)
        assert native.score_one(event) == score
        if hasattr(reference, "attribute_one"):
            assert reference.attribute_one(event) == native.attribute_one(event)
        reference.learn_one(event)
        native.learn_one(event)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("size", [3, 10, 129])
def test_statistics_portable_mid_window_and_after_eviction(model, size, monkeypatch):
    pytest.importorskip("aberrant_rs")
    width = 1 if model in (MovingMAD, MovingZScore) else 2
    params = {"window_size": size}
    if width == 1:
        params["warm_up"] = 2
    else:
        params["bias"] = size % 2 == 0
    reference = model(**params, backend="python")
    native = model(**params)
    assert native.active_backend == "rust"
    events = list(_events(width, 319))
    _replay(reference, native, events[:7])
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        pure = pickle.loads(pickle.dumps(native))
        assert pure.active_backend == "python"
        _replay(reference, pure, events[7:180])
        state = pickle.dumps(pure)
    resumed = pickle.loads(state)
    assert resumed.active_backend == "rust"
    _replay(reference, resumed, events[180:])
    with pytest.raises(ValidationError):
        resumed.learn_one({"bad": np.nan})
    _replay(reference, resumed, events[:20])
    resumed.reset()
    assert resumed.readiness == reference.clone().readiness


@pytest.mark.parametrize("model", MODELS)
def test_python_install_does_not_require_rust(model, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert model().active_backend == "python"
    with pytest.raises(ImportError):
        model(backend="rust")
    with pytest.raises(ValueError, match="backend"):
        model(backend="invalid")


@pytest.mark.parametrize("width", [1, 3, 8, 17])
@pytest.mark.parametrize("bias", [True, False])
def test_mahalanobis_singular_and_regular_exact(width, bias):
    pytest.importorskip("aberrant_rs")
    model = MovingMahalanobisDistance
    _replay(
        model(window_size=35, backend="python", bias=bias),
        model(window_size=35, backend="rust", bias=bias),
        _events(width, 237),
    )


@pytest.mark.parametrize("mode", ["rank", "zscore"])
@pytest.mark.parametrize("combine", ["max", "mean", "median"])
def test_score_history_matches_across_transactions_and_checkpoints(
    mode, combine, monkeypatch
):
    pytest.importorskip("aberrant_rs")

    def build(implementation):
        members = [RandomModel(seed=seed, backend="python") for seed in range(3)]
        return ScoreEnsemble(
            members,
            normalize=mode,
            combine=combine,
            window_size=19,
            warm_up=2,
            backend=implementation,
        )

    reference = build("python")
    native = build("auto")
    assert native.active_backend == "rust"
    assert all(member.active_backend == "python" for member in native.models)
    events = list(_events(3, 270))
    _replay(reference, native, events[:30])
    assert reference.score_one(events[30]) == native.score_one(events[30])
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        pure = pickle.loads(pickle.dumps(native))
        assert pure.active_backend == "python"
        _replay(reference, pure, events[30:57])
        checkpoint = pickle.dumps(pure)
    restored = pickle.loads(checkpoint)
    assert restored.active_backend == "rust"
    _replay(reference, restored, events[57:])
    histories = [list(h.recent) for h in restored._histories]
    with pytest.raises(RuntimeError), restored.learning_transaction(events[1]):
        restored.learn_one(events[1])
        raise RuntimeError("roll back")
    assert histories == [list(h.recent) for h in restored._histories]
