"""Graph model backend selection and portable state, with or without Rust."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend as backend_mod
from aberrant._utils.rng import Rng
from aberrant.base._parameters import versioned_state
from aberrant.model.graph import ISCONNA, MIDAS, AnoEdgeL, StreamSpot

MODELS = (AnoEdgeL, ISCONNA, MIDAS, StreamSpot)


@pytest.mark.parametrize("model", MODELS)
def test_unavailable_rust_falls_back_only_for_auto(model, monkeypatch):
    monkeypatch.setattr(backend_mod, "rust_module", lambda: None)
    automatic = model(seed=1)
    assert automatic.backend == "auto"
    assert automatic.active_backend == "python"
    with pytest.raises(ImportError, match="aberrant-rs"):
        model(backend="rust")
    with pytest.raises(ValueError, match="backend"):
        model(backend="numpy")


@pytest.mark.parametrize("model", MODELS)
def test_python_backend_does_not_import_extension(model, monkeypatch):
    def unexpected_import():
        pytest.fail("explicit Python backend tried to load Rust")

    monkeypatch.setattr(backend_mod, "rust_module", unexpected_import)
    detector = model(backend="python", warm_up=1, seed=3)
    x = {"src": 1, "dst": 2, "graph": 3, "t": 1}
    detector.learn_one(x)
    copy = pickle.loads(pickle.dumps(detector))
    assert copy.get_params() == detector.get_params()
    assert copy.active_backend == "python"
    assert copy._export_state() == detector._export_state()
    copy.learn_one(x)
    assert copy.n_samples_seen == 2
    assert detector.n_samples_seen == 1
    assert detector.clone().n_samples_seen == 0
    copy.reset()
    assert copy.__getstate__() == detector.clone().__getstate__()


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("seed", [-1, 2**64, 1.5])
def test_seed_validation_precedes_native_conversion(model, seed):
    with pytest.raises(ValueError, match="seed"):
        model(seed=seed)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("shared_rng", [False, True])
def test_same_version_instance_pickle_before_graph_port(model, shared_rng):
    events = [
        {"src": i % 3, "dst": i % 7, "graph": i % 2, "t": i // 4} for i in range(64)
    ]
    original = model(backend="python", warm_up=1, seed=3)
    # Earlier graph models stored their generated keys and entire instance.
    # Before Rng was introduced, the seed alone could not recreate those keys.
    rng = Rng(3) if shared_rng else np.random.default_rng(3)
    original._init_sketches(rng, None)
    original.learn_many(events[:23])
    state = vars(original).copy()
    for key in ("backend", "_rust", "_hash_seed"):
        state.pop(key)
    state["_rng"] = rng
    if model is not StreamSpot:
        state["_current_bucket"] = state.pop("_clock").max_time
    if model in (AnoEdgeL, StreamSpot):
        state.pop("_first_bucket")
    restored = model.__new__(model)
    restored.__setstate__(versioned_state(state))
    restored = pickle.loads(pickle.dumps(restored))
    assert restored.backend == ("auto" if shared_rng else "python")
    for event in events[23:]:
        assert restored.score_one(event) == pytest.approx(
            original.score_one(event), rel=1e-14
        )
        original.learn_one(event)
        restored.learn_one(event)
    assert restored._export_state() == original._export_state()
