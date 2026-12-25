"""Shared graph event clocks and portable state for the optional Rust backend."""

from __future__ import annotations

import abc
from types import ModuleType
from typing import Any

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    EdgeEventBoundary,
    MonotonicClock,
    coerce_finite_number,
)
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel


class GraphModel(BaseModel):
    """Keep the clock in Python and allocate learned state on just one backend."""

    backend: Backend
    seed: int | None
    time_key: str | None
    _clock: MonotonicClock

    def _reset_state(self, seed: int | None) -> None:
        rng = Rng(seed)
        self._hash_seed: int | None = rng.key[0]
        self._samples_seen = 0
        self._first_bucket: int | None = None
        self._rust: Any = None
        self._init_sketches(rng, resolve_backend(self.backend))

    @abc.abstractmethod
    def _init_sketches(self, rng: Rng, rust: ModuleType | None) -> None: ...

    @property
    def n_samples_seen(self) -> int:
        """Number of observed samples processed via `learn_one`."""
        return self._samples_seen

    @property
    def active_backend(self) -> str:
        """Return `"rust"` or `"python"`, whichever `backend` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Save the actual seed even when the constructor received `None`.

        All random draws happen at construction. Replaying just those draws
        recreates the hash functions without storing a second copy of them.
        """
        if self._hash_seed is None:
            # A pre-Rng checkpoint has its original Python hash functions.
            return super().__getstate__()
        return versioned_state(
            {
                "params": self.get_params(),
                "hash_seed": self._hash_seed,
                "samples_seen": self._samples_seen,
                "first_bucket": self._first_bucket,
                "clock": (self._clock.arrival_index, self._clock.max_time),
                "sketches": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Resolve the requested backend again and restore the learned state."""
        state = checked_state(self, state)
        if "params" not in state:
            # Before the port, the same version saved the entire Python
            # instance. Only the shared Rng can regenerate its hash keys.
            self.__dict__.update(state)
            self._rust = None
            self._first_bucket = state.get("_first_bucket")
            if "_boundary" in state:
                self._clock = state["_boundary"].clock
            rng = state["_rng"]
            if not isinstance(rng, Rng):
                self.backend = "python"
                self._hash_seed = None
                return
            self.backend = "auto"
            self._hash_seed = rng.key[0]
            state = self.__getstate__()
            self.__dict__.clear()
        self.__dict__.update(state["params"])
        self._reset_state(state["hash_seed"])
        self._samples_seen = state["samples_seen"]
        self._first_bucket = state["first_bucket"]
        self._clock._arrival_index, self._clock._max_time = state["clock"]
        self._clock._revision = self._samples_seen
        self._import_state(state["sketches"])

    def _export_state(self) -> dict[str, Any]:
        if self._rust is not None:
            return dict(self._rust.export_state())
        return self._export_python()

    def _import_state(self, state: dict[str, Any]) -> None:
        if self._rust is not None:
            self._rust.import_state(state)
        else:
            self._import_python(state)

    @abc.abstractmethod
    def _export_python(self) -> dict[str, Any]: ...

    @abc.abstractmethod
    def _import_python(self, state: dict[str, Any]) -> None: ...


class EdgeModel(GraphModel):
    """One clock for integer edge streams, including arbitrarily large buckets."""

    source_key: str
    destination_key: str
    time_decay_factor: float

    def _reset_state(self, seed: int | None) -> None:
        # NumPy scalar factors can silently promote the preview arithmetic
        # to a different precision from the float64 sketch update.
        self.time_decay_factor = coerce_finite_number(
            self.time_decay_factor, label="time_decay_factor"
        )
        if not (0.0 < self.time_decay_factor <= 1.0):
            raise ValueError("time_decay_factor must be in (0, 1]")
        self._boundary = EdgeEventBoundary(
            source_key=self.source_key,
            destination_key=self.destination_key,
            time_key=self.time_key,
        )
        self._clock = self._boundary.clock
        super()._reset_state(seed)

    @property
    def _current_bucket(self) -> int | None:
        return int(self._clock.max_time) if self._samples_seen else None

    def _rollover(self, bucket: int) -> bool:
        return self._samples_seen > 0 and bucket > self._clock.max_time

    def _time_index(self, bucket: int) -> int:
        if self._first_bucket is None:
            return 1
        return bucket - self._first_bucket + 1

    def learn_one(self, x: dict[str, float]) -> None:
        """Insert one edge, advancing the clock only after a successful update."""
        event = self._boundary.preview(x)
        bucket = event.bucket
        self._learn_edge(event.source, event.destination, self._rollover(bucket))
        self._boundary.commit(event)
        if self._first_bucket is None:
            self._first_bucket = bucket
        self._samples_seen += 1

    @abc.abstractmethod
    def _learn_edge(self, src: int, dst: int, rollover: bool) -> None: ...
