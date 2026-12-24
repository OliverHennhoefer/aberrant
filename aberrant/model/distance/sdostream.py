"""SDOstream distance-based detector for streaming anomaly detection."""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    NumericEventBoundary,
    coerce_finite_number,
    coerce_integer_count,
)
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness, ReadinessUnit


class SDOStream(BaseModel):
    """
    Streaming Density Observer detector.

    SDOStream maintains a fixed-size set of observers and an exponentially
    decayed activity score per observer. A sample is scored by the median
    distance to its nearest active observers, where active observers are
    selected via activity quantile filtering.

    Observers are sampled at a rate proportional to the time elapsed since the
    last sampled point, so ``time_scale`` is in the units of the event times. When the
    observer set is full, a sampled point replaces the observer with the lowest
    ``observations / (1 - exp(-age / time_scale))``: its decayed activity relative to the
    most it could have gathered since it was added, as in the authors'
    reference implementation.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that returns the exact same scores bit for
    bit, many times faster. ``backend`` picks the implementation; pickles
    restore under either one.

    Notes:
    - Scores are continuous, non-negative distances.
    - State is bounded by ``max_observers`` and independent of stream length.
    - Feature schema is fixed after the first ``learn_one`` call.

    Args:
        max_observers: Maximum number of observers retained.
        time_scale: Positive fading time scale and observer-sampling time scale.
        inactive_quantile: Activity quantile below which observers are excluded, in
            ``[0, 1)``.
        n_neighbors: Number of nearest active observers whose distances enter
            the median score. It cannot exceed ``max_observers``.
        distance: Distance metric: ``"euclidean"``, ``"manhattan"``,
            ``"chebyshev"``, or ``"minkowski"``.
        minkowski_p: Positive order used only for Minkowski distance.
        time_key: Event-time field to exclude from the feature vector. ``None``
            uses one-based arrival order; explicit times must be finite and
            non-decreasing.
        warm_up: Observer count required before scoring. ``None``
            resolves to at least ``n_neighbors`` and at least two, capped at
            ``max_observers``.
        seed: Seed for the model-local observer-sampling generator.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Hartl, A., Iglesias Vazquez, F., & Zseby, T. (2020). SDOstream:
        Low-Density Models for Streaming Outlier Detection.
        https://www.esann.org/sites/default/files/proceedings/2020/ES2020-143.pdf
    """

    def __init__(
        self,
        *,
        max_observers: int = 256,
        time_scale: float = 512.0,
        inactive_quantile: float = 0.3,
        n_neighbors: int = 6,
        distance: Literal["euclidean", "manhattan", "chebyshev", "minkowski"] = (
            "euclidean"
        ),
        minkowski_p: float = 2.0,
        time_key: str | None = None,
        warm_up: int | None = None,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        max_observers = coerce_integer_count(
            max_observers, label="max_observers", minimum=1
        )
        n_neighbors = coerce_integer_count(n_neighbors, label="n_neighbors", minimum=1)
        if time_scale <= 0.0:
            raise ValueError("time_scale must be positive")
        if not (0.0 <= inactive_quantile < 1.0):
            raise ValueError("inactive_quantile must be in [0, 1)")
        if n_neighbors > max_observers:
            raise ValueError("n_neighbors must be less than or equal to max_observers")
        if distance not in ("euclidean", "manhattan", "chebyshev", "minkowski"):
            raise ValueError(
                "distance must be one of: euclidean, manhattan, chebyshev, minkowski"
            )
        if distance == "minkowski" and minkowski_p <= 0.0:
            raise ValueError("minkowski_p must be positive when distance='minkowski'")
        if time_key is not None and (not isinstance(time_key, str) or not time_key):
            raise ValueError("time_key must be a non-empty string or None")
        if warm_up is not None:
            if warm_up <= 0:
                raise ValueError("warm_up must be positive")
            if warm_up > max_observers:
                raise ValueError("warm_up must be less than or equal to max_observers")

        self.max_observers = max_observers
        self.time_scale = time_scale
        self.inactive_quantile = inactive_quantile
        self.n_neighbors = n_neighbors
        self.distance = distance
        self.minkowski_p = minkowski_p
        self.time_key = time_key
        warm_up_default = (
            max(2, self.n_neighbors) if warm_up is None else max(2, warm_up)
        )
        self.warm_up = min(self.max_observers, warm_up_default)
        self.seed = seed
        self.backend = backend

        self._init_constants()
        self._reset_state()

    def _init_constants(self) -> None:
        self._fading = math.exp(-1.0 / self.time_scale)
        self._sampling_prefactor = (self.max_observers * self.max_observers) / (
            self.n_neighbors * self.time_scale
        )

    def _reset_state(self) -> None:
        self._rng = Rng(self.seed)

        self._boundary = NumericEventBoundary(time_key=self.time_key)
        self._observers: np.ndarray | None = None
        self._observations: np.ndarray | None = None
        self._time_added: np.ndarray | None = None
        self._time_touched: np.ndarray | None = None

        self._n_observers = 0
        self._sample_index = 0
        self._last_added_index = -1
        self._last_added_time = 0.0

        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.SDOStream(
                max_observers=self.max_observers,
                time_scale=self.time_scale,
                inactive_quantile=self.inactive_quantile,
                n_neighbors=self.n_neighbors,
                distance=self.distance,
                minkowski_p=self.minkowski_p,
                warm_up=self.warm_up,
                seed=self._rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state usable by either backend."""
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._boundary.schema.names,
                "clock": {
                    "arrival_index": self._boundary.clock.arrival_index,
                    "max_time": self._boundary.clock.max_time,
                },
                "sdostream": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle from either backend into this one's ``backend``."""
        state = checked_state(self, state)
        self.__dict__.update(state["params"])
        self._init_constants()
        self._reset_state()
        schema = state["schema"]
        if schema is not None:
            self._boundary.schema._names = tuple(schema)
        clock = state["clock"]
        self._boundary.clock._arrival_index = clock["arrival_index"]
        self._boundary.clock._max_time = clock["max_time"]
        self._import_state(state["sdostream"])

    def _set_rng_state(self, rng_state: tuple[int, int]) -> None:
        rng = copy.copy(self._rng)
        gen_state, inc = rng_state
        rng.state = (int(gen_state), int(inc))
        self._rng = rng

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        if self._observers is None:
            return {
                "dim": None,
                "rng": self._rng.state,
                "n_observers": 0,
                "sample_index": self._sample_index,
                "last_added_index": self._last_added_index,
                "last_added_time": self._last_added_time,
                "observers": b"",
                "observations": b"",
                "time_added": b"",
                "time_touched": b"",
            }
        assert self._observations is not None
        assert self._time_added is not None
        assert self._time_touched is not None
        n = self._n_observers
        dim = int(self._observers.shape[1])
        return {
            "dim": dim,
            "rng": self._rng.state,
            "n_observers": n,
            "sample_index": self._sample_index,
            "last_added_index": self._last_added_index,
            "last_added_time": self._last_added_time,
            "observers": np.ascontiguousarray(
                self._observers[:n], dtype="<f8"
            ).tobytes(),
            "observations": np.ascontiguousarray(
                self._observations[:n], dtype="<f8"
            ).tobytes(),
            "time_added": np.ascontiguousarray(
                self._time_added[:n], dtype="<f8"
            ).tobytes(),
            "time_touched": np.ascontiguousarray(
                self._time_touched[:n], dtype="<f8"
            ).tobytes(),
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            return
        required = (
            "dim",
            "rng",
            "n_observers",
            "sample_index",
            "last_added_index",
            "last_added_time",
            "observers",
            "observations",
            "time_added",
            "time_touched",
        )
        for key in required:
            if key not in state:
                raise ValueError(f"Invalid SDOStream state: missing '{key}'")
        n_observers = int(state["n_observers"])
        sample_index = int(state["sample_index"])
        last_added_index = int(state["last_added_index"])
        last_added_time = float(state["last_added_time"])
        if not 0 <= n_observers <= self.max_observers:
            raise ValueError(
                "Invalid SDOStream state: n_observers exceeds max_observers"
            )
        if (
            sample_index < 0
            or last_added_index < -1
            or not np.isfinite(last_added_time)
        ):
            raise ValueError("Invalid SDOStream state: scalar metadata out of range")

        self._import_arrays(state, n_observers)
        self._set_rng_state(state["rng"])
        self._sample_index = sample_index
        self._last_added_index = last_added_index
        self._last_added_time = last_added_time

    def _import_arrays(self, state: dict[str, Any], n_observers: int) -> None:
        observers = np.frombuffer(state["observers"], dtype="<f8")
        observations = np.frombuffer(state["observations"], dtype="<f8")
        time_added = np.frombuffer(state["time_added"], dtype="<f8")
        time_touched = np.frombuffer(state["time_touched"], dtype="<f8")
        dim = state["dim"]
        if dim is None:
            if (
                n_observers != 0
                or observers.size
                or observations.size
                or time_added.size
                or time_touched.size
            ):
                raise ValueError(
                    "Invalid SDOStream state: uninitialized SDOStream cannot hold observers"
                )
            self._observers = self._observations = None
            self._time_added = self._time_touched = None
            self._n_observers = 0
            return
        d = int(dim)
        if (
            d <= 0
            or observers.size != n_observers * d
            or observations.size != n_observers
            or time_added.size != n_observers
            or time_touched.size != n_observers
        ):
            raise ValueError("Invalid SDOStream state: observer array lengths mismatch")
        if (
            not np.isfinite(observers).all()
            or not np.isfinite(observations).all()
            or bool((observations < 0.0).any())
            or not np.isfinite(time_added).all()
            or not np.isfinite(time_touched).all()
        ):
            raise ValueError(
                "Invalid SDOStream state: observer arrays must hold finite valid values"
            )
        self._observers = np.zeros((self.max_observers, d), dtype=np.float64)
        self._observations = np.zeros(self.max_observers, dtype=np.float64)
        self._time_added = np.zeros(self.max_observers, dtype=np.float64)
        self._time_touched = np.zeros(self.max_observers, dtype=np.float64)
        if n_observers:
            self._observers[:n_observers] = observers.reshape(n_observers, d)
            self._observations[:n_observers] = observations
            self._time_added[:n_observers] = time_added
            self._time_touched[:n_observers] = time_touched
        self._n_observers = n_observers

    @property
    def n_observers(self) -> int:
        """Number of observers currently maintained by the model."""
        if self._rust is not None:
            return int(self._rust.n_observers)
        return self._n_observers

    def _ensure_state_arrays(self, n_features: int) -> None:
        if self._observers is not None:
            return

        self._observers = np.zeros((self.max_observers, n_features), dtype=np.float64)
        self._observations = np.zeros(self.max_observers, dtype=np.float64)
        self._time_added = np.zeros(self.max_observers, dtype=np.float64)
        self._time_touched = np.zeros(self.max_observers, dtype=np.float64)

    def _decay_factor(self, delta: np.ndarray | float) -> np.ndarray | float:
        # Use the same double-precision pow as Rust. Even one bit can
        # decide which observer survives a normalized-activity tie.
        return np.float_power(self._fading, delta)

    def _decayed_observations(self, current_time: float) -> np.ndarray:
        if self._observations is None or self._time_touched is None:
            raise RuntimeError("Model state arrays are not initialized")
        if self._n_observers == 0:
            return np.zeros(0, dtype=np.float64)

        idx = slice(0, self._n_observers)
        deltas = current_time - self._time_touched[idx]
        decayed: np.ndarray = self._observations[idx] * self._decay_factor(deltas)
        return decayed

    def _pairwise_distances(
        self, vector: np.ndarray, observer_matrix: np.ndarray
    ) -> np.ndarray:
        if observer_matrix.size == 0:
            return np.zeros(0, dtype=np.float64)

        diff = observer_matrix - vector

        if self.distance == "euclidean":
            np.square(diff, out=diff)
            return np.asarray(np.sqrt(np.sum(diff, axis=1)), dtype=np.float64)

        np.abs(diff, out=diff)
        if self.distance == "manhattan":
            return np.asarray(np.sum(diff, axis=1), dtype=np.float64)
        if self.distance == "chebyshev":
            return np.asarray(np.max(diff, axis=1), dtype=np.float64)

        # Minkowski distance.
        return np.asarray(
            np.sum(diff**self.minkowski_p, axis=1) ** (1.0 / self.minkowski_p),
            dtype=np.float64,
        )

    def _insert_observer(self, vector: np.ndarray, current_time: float) -> None:
        self._replace_observer(self._n_observers, vector, current_time)
        self._n_observers += 1

    def _replace_observer(
        self, index: int, vector: np.ndarray, current_time: float
    ) -> None:
        if (
            self._observers is None
            or self._observations is None
            or self._time_added is None
            or self._time_touched is None
        ):
            raise RuntimeError("Model state arrays are not initialized")

        self._observers[index] = vector
        self._observations[index] = 1.0
        self._time_added[index] = current_time
        self._time_touched[index] = current_time

    def _nearest_indices(self, values: np.ndarray, count: int) -> np.ndarray:
        if values.size == 0:
            return np.zeros(0, dtype=np.intp)
        if count >= values.size:
            return np.arange(values.size, dtype=np.intp)

        return np.argsort(values, kind="stable")[:count]

    def _active_indices(self, current_time: float) -> np.ndarray:
        if self._n_observers == 0:
            return np.zeros(0, dtype=np.intp)

        decayed = self._decayed_observations(current_time)
        active_count = max(
            self.n_neighbors,
            int((1.0 - self.inactive_quantile) * self._n_observers),
        )
        active_count = min(active_count, self._n_observers)

        if active_count >= self._n_observers:
            return np.arange(self._n_observers, dtype=np.intp)

        threshold = self._n_observers - active_count
        return np.argsort(decayed, kind="stable")[threshold:]

    def _choose_replacement_index(
        self, current_time: float, decayed: np.ndarray | None = None
    ) -> int:
        if (
            self._time_added is None
            or self._time_touched is None
            or self._observations is None
        ):
            raise RuntimeError("Model state arrays are not initialized")

        idx = slice(0, self._n_observers)
        if decayed is None:
            decayed = self._observations[idx] * self._decay_factor(
                current_time - self._time_touched[idx]
            )
        # The activity an observer can have gathered since it was added
        # decays like its observations; one added at this instant is kept.
        reachable = 1.0 - self._decay_factor(current_time - self._time_added[idx])
        normalized = np.full(decayed.shape, np.inf)
        np.divide(decayed, reachable, out=normalized, where=reachable > 0.0)
        return int(np.argmin(normalized))

    def _advance(self) -> None:
        self._sample_index += 1

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` and ``n_neighbors`` observers exist."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required, ReadinessUnit.OBSERVERS)
        return Readiness.after(
            self._n_observers,
            max(self.warm_up, self.n_neighbors),
            ReadinessUnit.OBSERVERS,
        )

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update model state with one sample.

        Args:
            x: Input feature dictionary.
        """
        if self._rust is not None:
            if self._boundary.schema.is_established:
                timestamp, values = self._boundary.preview_values(x)
                current_time = coerce_finite_number(
                    timestamp.value, label="Timestamp value"
                )
                self._rust.learn_values(values, current_time)
                self._boundary.clock.commit(timestamp)
                return
            event = self._boundary.preview(x)
            current_time = coerce_finite_number(
                event.timestamp.value, label="Timestamp value"
            )
            self._rust.learn_values(event.features.values.tolist(), current_time)
            self._boundary.commit(event)
            return

        event = self._boundary.preview(x)
        current_time = coerce_finite_number(
            event.timestamp.value, label="Timestamp value"
        )
        vector = event.features.values
        self._ensure_state_arrays(n_features=vector.shape[0])

        if self._n_observers == 0:
            self._insert_observer(vector, current_time)
            self._last_added_index = self._sample_index
            self._last_added_time = current_time
            self._advance()
            self._boundary.commit(event)
            return

        if (
            self._observers is None
            or self._observations is None
            or self._time_touched is None
        ):
            raise RuntimeError("Model state arrays are not initialized")

        current_index = self._sample_index
        all_observers = self._observers[: self._n_observers]
        distances = self._pairwise_distances(vector, all_observers)

        nn_count = min(self.n_neighbors, self._n_observers)
        nn_idx = self._nearest_indices(distances, nn_count)

        # Lazy decay update for touched observers only.
        deltas = current_time - self._time_touched[nn_idx]
        self._observations[nn_idx] = (
            self._observations[nn_idx] * self._decay_factor(deltas) + 1.0
        )
        self._time_touched[nn_idx] = current_time

        decayed = self._decayed_observations(current_time)
        obs_sum = float(np.sum(decayed))
        nn_obs_sum = float(np.sum(self._observations[nn_idx]))

        lhs = (
            float(self._rng.uniform())
            * obs_sum
            * (current_index - self._last_added_index)
        )
        rhs = (
            self._sampling_prefactor
            * nn_obs_sum
            * (current_time - self._last_added_time)
        )

        if lhs < rhs:
            if self._n_observers < self.max_observers:
                self._insert_observer(vector, current_time)
            else:
                replace_idx = self._choose_replacement_index(current_time, decayed)
                self._replace_observer(replace_idx, vector, current_time)

            self._last_added_index = current_index
            self._last_added_time = current_time

        self._advance()
        self._boundary.commit(event)

    def score_one(self, x: dict[str, float]) -> float:
        """
        Compute anomaly score for one sample.

        Args:
            x: Input feature dictionary.

        Returns:
            Continuous non-negative anomaly score.
        """
        if self._rust is not None:
            timestamp, values = self._boundary.preview_values(x)
            current_time = coerce_finite_number(
                timestamp.value, label="Timestamp value"
            )
            return float(self._rust.score_values(values, current_time))

        event = self._boundary.preview(x)
        current_time = coerce_finite_number(
            event.timestamp.value, label="Timestamp value"
        )
        vector = event.features.values

        if self._n_observers < self.warm_up:
            return 0.0
        if self._observers is None:
            return 0.0

        active_idx = self._active_indices(current_time)
        if active_idx.size < self.n_neighbors:
            return 0.0

        active_observers = self._observers[active_idx]
        distances = self._pairwise_distances(vector, active_observers)
        nn_dist_idx = self._nearest_indices(distances, self.n_neighbors)
        nearest = distances[nn_dist_idx]

        score = float(np.median(nearest))
        return float(max(score, 0.0))
