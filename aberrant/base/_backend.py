"""Optional native kernels for components that keep their state in Python."""

from types import ModuleType
from typing import Any, Literal

from aberrant._utils.backend import Backend, resolve_backend
from aberrant.base._parameters import Parameterized


class BackendSelection:
    """Choose one optional implementation per component or evaluator."""

    backend: Backend
    _rust: ModuleType | None

    def _init_backend(self, backend: Backend) -> None:
        self._rust = resolve_backend(backend)
        self.backend = backend

    @property
    def active_backend(self) -> Literal["python", "rust"]:
        """The implementation selected for this component."""
        return "rust" if self._rust is not None else "python"


class BackendSupport(BackendSelection, Parameterized):
    """Select kernels once and reselect them when restoring portable state.

    The extension itself is never part of a pickle. Components with native
    storage also translate it to their Python representation in __getstate__.
    """

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_rust", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._init_backend(getattr(self, "backend", "auto"))
