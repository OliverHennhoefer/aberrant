"""Checkpoint checks shared by optional backend tests."""

import pickle

from aberrant._utils import backend


def switch_backend(component, monkeypatch):
    """Resume an auto-selected component with the other implementation."""
    state = pickle.dumps(component)
    if component.active_backend == "rust":
        with monkeypatch.context() as patch:
            patch.setattr(backend, "rust_module", lambda: None)
            restored = pickle.loads(state)
        assert restored.active_backend == "python"
    else:
        restored = pickle.loads(state)
        assert restored.active_backend == "rust"
    return restored
