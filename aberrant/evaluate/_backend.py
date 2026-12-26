"""Backend selection for evaluators that wrap independent model objects."""

from typing import Any

from aberrant.base._backend import BackendSelection


class EvaluationBackend(BackendSelection):
    """Evaluators predate versioned model state. Preserve their plain dictionary."""

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        state.pop("_rust", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self._init_backend(state.get("backend", "auto"))
