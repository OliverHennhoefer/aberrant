"""The optional Rust backend: ``aberrant_rs``, from the ``aberrant-rs`` package.

Models with a Rust port take a ``backend`` parameter. ``"auto"`` uses Rust
when ``aberrant_rs`` is installed in this aberrant's version and Python
otherwise, ``"python"`` always uses Python and ``"rust"`` requires Rust. Both
implementations preserve the random stream and learned state. Floating-point
scores and attribution values can differ by rounding.
"""

from __future__ import annotations

import functools
import importlib
import warnings
from contextvars import ContextVar
from types import ModuleType
from typing import Literal

import numpy as np

from aberrant import __version__

Backend = Literal["auto", "python", "rust"]
BACKENDS: tuple[Backend, ...] = ("auto", "python", "rust")

# A score can become an ensemble history entry, a learning decision or a
# retained ranking value. Propagate that requirement through nested models.
SCORE_IS_STATE = ContextVar("score_is_state", default=False)


def reduction_block() -> int:
    """Return NumPy's contiguous sum block size, or zero for one full row.

    NumPy 2.2 reduces one iterator buffer at a time. Since 2.3 a contiguous
    axis uses a single pairwise sum. The buffer size is thread-local.
    """
    return np.getbufsize() if _BUFFERED_SUM else 0


_BUFFERED_SUM = np.lib.NumpyVersion(np.__version__) < "2.3.0"


@functools.cache
def rust_module() -> ModuleType | None:
    """Return ``aberrant_rs`` if it is installed in this aberrant's version.

    Only matching releases share a checkpoint layout and backend API.
    Warn once and fall back to Python for other versions.
    """
    try:
        module = importlib.import_module("aberrant_rs")
    except ImportError:
        return None
    version = getattr(module, "__version__", None)
    if version != __version__:
        warnings.warn(
            f"aberrant-rs {version} does not match aberrant {__version__}, so "
            "models use their Python implementation; install "
            "'aberrant[rust]' to get the matching version.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return module


def resolve_backend(backend: object) -> ModuleType | None:
    """Return the Rust module a model with ``backend`` uses, or ``None``.

    Raises:
        ValueError: ``backend`` is not ``"auto"``, ``"python"`` or ``"rust"``.
        ImportError: ``backend`` is ``"rust"`` and no matching
            ``aberrant_rs`` is installed.
    """
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValueError(f"backend must be 'auto', 'python' or 'rust', got {backend!r}")
    if backend == "python":
        return None
    module = rust_module()
    if module is None and backend == "rust":
        raise ImportError(
            "backend='rust' needs aberrant-rs in the version of aberrant: "
            "pip install 'aberrant[rust]'"
        )
    return module
