"""Bounded streaming RS-Hash adaptation for anomaly detection."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from aberrant._utils.backend import SCORE_IS_STATE, Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import NumericEventBoundary, coerce_integer_count
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness

_HASH_MODULUS = np.int64(2_147_483_647)  # Large Mersenne prime.


def _time_difference_ratio(
    current: int | float, previous: int | float
) -> tuple[int, int]:
    """Subtract exact timestamp representations before any float conversion."""
    current_numerator, current_denominator = current.as_integer_ratio()
    previous_numerator, previous_denominator = previous.as_integer_ratio()
    numerator = (
        current_numerator * previous_denominator
        - previous_numerator * current_denominator
    )
    return numerator, current_denominator * previous_denominator


def _time_difference(current: int | float, previous: int | float) -> int | float:
    """Preserve mixed timestamp precision while retaining same-type arithmetic."""
    if isinstance(current, int) == isinstance(previous, int):
        return current - previous
    numerator, denominator = _time_difference_ratio(current, previous)
    return numerator if denominator == 1 else numerator / denominator


def _log_time_difference(current: int | float, previous: int | float) -> float:
    """Take the log of a positive elapsed time without float conversion."""
    numerator, denominator = _time_difference_ratio(current, previous)
    return math.log(numerator) - math.log(denominator)


class RSHash(BaseModel):
    """
    Bounded-memory streaming adaptation of RS-Hash.

    RS-Hash keeps an ensemble of randomized feature subspaces and hashes each
    sample into fixed-size count tables with exponential fading. Low hashed
    occupancy indicates potentially anomalous behavior. Online z-score
    normalization and exponential fading are streaming adaptations in this
    implementation and do not reproduce the paper's exact window procedure.

    Each subspace scores ``1 - log(1 + c) / log(1 + max(m, 1))``, where ``c`` is
    the faded count of the sample's least occupied bucket and ``m`` the faded
    number of learned samples, the most any bucket can hold. The score is the
    mean over subspaces.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that runs many times faster and reproduces
    the Python reference. ``backend`` picks the implementation; pickles restore
    under either one.

    Notes:
    - Scores are continuous, non-negative, and bounded in ``[0, 1]``.
    - Memory usage is bounded by ``n_members * n_hashes * sketch_width``.
    - Feature schema is fixed after the first ``learn_one`` call.

    Args:
        n_members: Number of independently sampled feature subspaces.
        n_hashes: Number of independent hash tables per subspace.
        sketch_width: Number of counters in every hash table.
        subspace_size: Features sampled without replacement per component.
            ``None`` uses ``ceil(sqrt(n_features))``; an explicit value cannot
            exceed the established feature count.
        bin_width: Positive quantization width in online-standardized feature
            coordinates.
        decay: Non-negative exponential fading rate. Counts are scaled by
            ``exp(-decay * elapsed_time)``.
        warm_up: Number of learned samples required before scoring.
        time_key: Event-time field to exclude from the feature vector. ``None``
            uses one-based arrival order; explicit times must be finite and
            non-decreasing.
        seed: Seed for model-local subspace, shift, and hash generation.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Sathe, S., & Aggarwal, C. C. (2016). Subspace Outlier Detection in
        Linear Time with Randomized Hashing. IEEE ICDM.
        https://www.charuaggarwal.net/linearout.pdf
    """

    _transient = ("_scored",)

    def __init__(
        self,
        *,
        n_members: int = 24,
        n_hashes: int = 4,
        sketch_width: int = 256,
        subspace_size: int | None = None,
        bin_width: float = 1.0,
        decay: float = 0.01,
        warm_up: int = 64,
        time_key: str | None = None,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        n_members = coerce_integer_count(n_members, label="n_members", minimum=1)
        n_hashes = coerce_integer_count(n_hashes, label="n_hashes", minimum=1)
        sketch_width = coerce_integer_count(
            sketch_width, label="sketch_width", minimum=1
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=1)
        if subspace_size is not None and subspace_size <= 0:
            raise ValueError("subspace_size must be positive or None")
        if bin_width <= 0.0:
            raise ValueError("bin_width must be positive")
        if decay < 0.0:
            raise ValueError("decay must be non-negative")
        if time_key is not None and (not isinstance(time_key, str) or not time_key):
            raise ValueError("time_key must be a non-empty string or None")

        self.n_members = n_members
        self.n_hashes = n_hashes
        self.sketch_width = sketch_width
        self.subspace_size = subspace_size
        self.bin_width = bin_width
        self.decay = decay
        self.warm_up = warm_up
        self.time_key = time_key
        self.seed = seed
        self.backend = backend

        self._init_constants()
        self._reset_state()

    def _init_constants(self) -> None:
        self._scale_renorm_threshold = 1e-12
        self._std_floor = 1e-6
        self._unit_decay = math.exp(-self.decay)
        # With an array of buckets, these select one counter in every table.
        self._components = np.arange(self.n_members)[:, None]
        self._tables = np.arange(self.n_hashes)

    def _reset_state(self) -> None:
        self._rng = Rng(self.seed)

        self._boundary = NumericEventBoundary(time_key=self.time_key)
        self._subspace_indices: np.ndarray | None = None
        self._subspace_shifts: np.ndarray | None = None
        self._hash_a: np.ndarray | None = None
        self._hash_b: np.ndarray | None = None
        self._counts: np.ndarray | None = None

        self._mean: np.ndarray | None = None
        self._m2: np.ndarray | None = None
        self._n_stats: int = 0

        self._samples_seen: int = 0
        self._n_samples_seen: int = 0
        self._ready: bool = False
        # The faded number of learned samples, in the units of ``_counts``.
        self._mass: float = 0.0
        self._scale: float = 1.0
        # The value bytes and buckets of the last scored point. Only learning
        # changes the buckets of a point, so learning that point reuses them.
        self._scored: tuple[bytes, np.ndarray] | None = None

        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.RSHash(
                n_members=self.n_members,
                n_hashes=self.n_hashes,
                sketch_width=self.sketch_width,
                subspace_size=self.subspace_size,
                bin_width=self.bin_width,
                decay=self.decay,
                warm_up=self.warm_up,
                seed=self._rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state usable by either backend."""
        if self._rust is not None and self.time_key is None:
            clock = {
                "arrival_index": self._n_samples_seen,
                "max_time": self._n_samples_seen
                if self._n_samples_seen
                else float("-inf"),
            }
        else:
            clock = {
                "arrival_index": self._boundary.clock.arrival_index,
                "max_time": self._boundary.clock.max_time,
            }
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._boundary.schema.names,
                "clock": clock,
                "_scored": None,
                "rshash": self._export_state(),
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
        self._import_state(state["rshash"])

    def _set_rng_state(self, rng_state: tuple[int, int]) -> None:
        rng = copy.copy(self._rng)
        gen_state, inc = rng_state
        rng.state = (int(gen_state), int(inc))
        self._rng = rng

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        if self._counts is None:
            return {
                "dim": None,
                "resolved_subspace_size": None,
                "rng": self._rng.state,
                "subspace_indices": b"",
                "subspace_shifts": b"",
                "hash_a": b"",
                "hash_b": b"",
                "counts": b"",
                "mean": b"",
                "m2": b"",
                "n_stats": 0,
                "samples_seen": 0,
                "mass": self._mass,
                "scale": self._scale,
            }
        assert self._subspace_indices is not None
        assert self._subspace_shifts is not None
        assert self._hash_a is not None
        assert self._hash_b is not None
        dim = (
            len(self._boundary.schema.names)
            if self._boundary.schema.names is not None
            else (0 if self._mean is None else int(self._mean.size))
        )
        return {
            "dim": dim,
            "resolved_subspace_size": int(self._subspace_indices.shape[1]),
            "rng": self._rng.state,
            "subspace_indices": np.ascontiguousarray(
                self._subspace_indices, dtype="<i8"
            ).tobytes(),
            "subspace_shifts": np.ascontiguousarray(
                self._subspace_shifts, dtype="<f8"
            ).tobytes(),
            "hash_a": np.ascontiguousarray(self._hash_a, dtype="<i8").tobytes(),
            "hash_b": np.ascontiguousarray(self._hash_b, dtype="<i8").tobytes(),
            "counts": np.ascontiguousarray(self._counts, dtype="<f8").tobytes(),
            "mean": b""
            if self._mean is None
            else np.ascontiguousarray(self._mean, dtype="<f8").tobytes(),
            "m2": b""
            if self._m2 is None
            else np.ascontiguousarray(self._m2, dtype="<f8").tobytes(),
            "n_stats": self._n_stats,
            "samples_seen": self._samples_seen,
            "mass": self._mass,
            "scale": self._scale,
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            self._n_samples_seen = int(state["samples_seen"])
            self._ready = self._n_samples_seen >= max(self.warm_up, 1)
            return
        required = (
            "dim",
            "resolved_subspace_size",
            "rng",
            "subspace_indices",
            "subspace_shifts",
            "hash_a",
            "hash_b",
            "counts",
            "mean",
            "m2",
            "n_stats",
            "samples_seen",
            "mass",
            "scale",
        )
        for key in required:
            if key not in state:
                raise ValueError(f"Invalid RSHash state: missing '{key}'")
        mass = float(state["mass"])
        scale = float(state["scale"])
        if (
            not math.isfinite(mass)
            or mass < 0.0
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError("Invalid RSHash state: mass or scale out of valid range")

        dim = state["dim"]
        sub_size = state["resolved_subspace_size"]
        if dim is None and sub_size is None:
            if (
                int(state["samples_seen"]) != 0
                or int(state["n_stats"]) != 0
                or len(state["counts"]) > 0
                or len(state["subspace_indices"]) > 0
            ):
                raise ValueError(
                    "Invalid RSHash state: uninitialized RSHash cannot hold data"
                )
            self._subspace_indices = self._subspace_shifts = None
            self._hash_a = self._hash_b = self._counts = None
            self._mean = self._m2 = None
            self._n_stats = self._samples_seen = 0
            self._mass, self._scale = mass, scale
            self._scored = None
            self._set_rng_state(state["rng"])
            return
        if dim is None or sub_size is None:
            raise ValueError(
                "Invalid RSHash state: dim and resolved_subspace_size must both be set or None"
            )
        self._import_initialized(state, int(dim), int(sub_size), mass, scale)

    def _import_initialized(
        self,
        state: dict[str, Any],
        d: int,
        s: int,
        mass: float,
        scale: float,
    ) -> None:
        m, h, w = self.n_members, self.n_hashes, self.sketch_width
        if d <= 0 or s <= 0 or s > d:
            raise ValueError(
                "Invalid RSHash state: dim or resolved_subspace_size out of range"
            )
        sub_idx = np.frombuffer(state["subspace_indices"], dtype="<i8")
        sub_shifts = np.frombuffer(state["subspace_shifts"], dtype="<f8")
        hash_a = np.frombuffer(state["hash_a"], dtype="<i8")
        hash_b = np.frombuffer(state["hash_b"], dtype="<i8")
        counts = np.frombuffer(state["counts"], dtype="<f8")
        mean = np.frombuffer(state["mean"], dtype="<f8")
        m2 = np.frombuffer(state["m2"], dtype="<f8")
        n_stats = int(state["n_stats"])
        if (
            sub_idx.size != m * s
            or sub_shifts.size != m * s
            or hash_a.size != m * h * s
            or hash_b.size != m * h
            or counts.size != m * h * w
            or bool(((sub_idx < 0) | (sub_idx >= d)).any())
            or not np.isfinite(sub_shifts).all()
            or not np.isfinite(counts).all()
            or bool((counts < 0.0).any())
        ):
            raise ValueError("Invalid RSHash state: hash or count arrays invalid")
        if n_stats == 0:
            if mean.size or m2.size:
                raise ValueError("Invalid RSHash state: running stats mismatch")
            self._mean = self._m2 = None
        else:
            if (
                mean.size != d
                or m2.size != d
                or not np.isfinite(mean).all()
                or not np.isfinite(m2).all()
                or bool((m2 < 0.0).any())
            ):
                raise ValueError("Invalid RSHash state: running stats mismatch")
            self._mean = mean.astype(np.float64, copy=True)
            self._m2 = m2.astype(np.float64, copy=True)

        self._subspace_indices = sub_idx.reshape(m, s).astype(np.int32, copy=True)
        self._subspace_shifts = sub_shifts.reshape(m, s).astype(np.float64, copy=True)
        self._hash_a = hash_a.reshape(m, h, s).astype(np.int64, copy=True)
        self._hash_b = hash_b.reshape(m, h).astype(np.int64, copy=True)
        self._counts = counts.reshape(m, h, w).astype(np.float64, copy=True)
        self._n_stats = n_stats
        self._samples_seen = int(state["samples_seen"])
        self._mass, self._scale = mass, scale
        self._scored = None
        self._set_rng_state(state["rng"])

    @property
    def n_samples_seen(self) -> int:
        """Number of samples processed with learn_one."""
        if self._rust is not None:
            return self._n_samples_seen
        return self._samples_seen

    def _initialize_hash_state(self, n_features: int) -> None:
        if self._counts is not None:
            return

        if self.subspace_size is None:
            resolved_subspace_size = max(1, int(math.ceil(math.sqrt(n_features))))
        else:
            resolved_subspace_size = self.subspace_size
        if resolved_subspace_size > n_features:
            raise ValueError(
                "subspace_size cannot exceed the number of input features "
                f"({n_features})"
            )

        subspace_indices = np.empty(
            (self.n_members, resolved_subspace_size),
            dtype=np.int32,
        )
        for index in range(self.n_members):
            chosen = self._rng.choice(
                n_features,
                size=resolved_subspace_size,
                replace=False,
            )
            subspace_indices[index] = chosen.astype(np.int32)

        self._subspace_indices = subspace_indices
        self._subspace_shifts = self._rng.uniform(
            low=0.0,
            high=self.bin_width,
            size=(self.n_members, resolved_subspace_size),
        )
        self._hash_a = self._rng.integers(
            low=1,
            high=_HASH_MODULUS,
            size=(self.n_members, self.n_hashes, resolved_subspace_size),
            dtype=np.int64,
        )
        self._hash_b = self._rng.integers(
            low=0,
            high=_HASH_MODULUS,
            size=(self.n_members, self.n_hashes),
            dtype=np.int64,
        )
        self._counts = np.zeros(
            (self.n_members, self.n_hashes, self.sketch_width),
            dtype=np.float64,
        )

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        if self._mean is None:
            return np.asarray(vector.copy(), dtype=np.float64)
        if self._n_stats < 2 or self._m2 is None:
            return np.asarray(vector - self._mean, dtype=np.float64)

        variance = self._m2 / float(self._n_stats - 1)
        std = np.sqrt(np.clip(variance, self._std_floor**2, None))
        return np.asarray((vector - self._mean) / std, dtype=np.float64)

    def _update_running_stats(self, vector: np.ndarray) -> None:
        if self._mean is None or self._m2 is None:
            self._mean = vector.copy()
            self._m2 = np.zeros_like(vector)
            self._n_stats = 1
            return

        self._n_stats += 1
        delta = vector - self._mean
        self._mean += delta / float(self._n_stats)
        delta2 = vector - self._mean
        self._m2 += delta * delta2

    def _decay_factor_for(self, current_time: int | float) -> float:
        """Compute ``exp(-decay * elapsed_time)`` relative to the last timestamp."""
        if self.n_samples_seen == 0 or self.decay == 0.0:
            return 1.0
        previous_time = self._boundary.clock.max_time
        try:
            delta = _time_difference(current_time, previous_time)
        except OverflowError:
            log_delta = _log_time_difference(current_time, previous_time)
        else:
            if delta <= 745.0:
                return math.exp(-self.decay * delta)
            log_delta = (
                _log_time_difference(current_time, previous_time)
                if isinstance(delta, float) and math.isinf(delta)
                else math.log(delta)
            )
        # Comparing logs handles huge elapsed times and tiny fading rates
        # without converting an unrepresentable difference or product first.
        log_elapsed_decay = log_delta + math.log(self.decay)
        if log_elapsed_decay > math.log(745.0):
            return 0.0
        return math.exp(-math.exp(log_elapsed_decay))

    def _preview_scale(self, current_time: int | float) -> float:
        """Preview fading relative to the boundary's last committed timestamp."""
        scale = float(self._rust.scale) if self._rust is not None else self._scale
        if self.n_samples_seen == 0 or self.decay == 0.0:
            return scale
        factor = self._decay_factor_for(current_time)
        if factor == 0.0:
            return 0.0
        return scale * factor

    def _bucket_indices(self, normalized: np.ndarray) -> np.ndarray:
        if (
            self._subspace_indices is None
            or self._subspace_shifts is None
            or self._hash_a is None
            or self._hash_b is None
        ):
            raise RuntimeError("Hash state is not initialized")

        sub_values = normalized[self._subspace_indices]
        with np.errstate(over="ignore"):
            quantized = np.floor((sub_values + self._subspace_shifts) / self.bin_width)
        # Make the historical int64 overflow sentinel explicit on every
        # platform. The upper endpoint itself cannot be cast to int64.
        valid = (quantized >= -(2.0**63)) & (quantized < 2.0**63)
        quantized[~valid] = -(2.0**63)
        residues = np.remainder(quantized.astype(np.int64), _HASH_MODULUS)
        # Every coefficient and residue lies below the modulus 2**31 - 1, so
        # each product, and the sum of the reduced products, fits in int64.
        # Reducing each product first leaves (b + sum(a * q)) mod p unchanged.
        terms = np.remainder(self._hash_a * residues[:, None, :], _HASH_MODULUS)
        hashes = np.remainder(self._hash_b + terms.sum(axis=2), _HASH_MODULUS)
        buckets: np.ndarray = hashes % self.sketch_width
        return buckets

    def _score_buckets(self, buckets: np.ndarray, query_scale: float) -> float:
        if self._counts is None:
            return 0.0

        # No bucket can hold more than the faded mass of all learned samples,
        # so the score keeps its scale on an endless fading stream.
        mass = max(self._mass * query_scale, 1.0)
        occupancy = self._counts[self._components, self._tables, buckets] * query_scale
        occupancy_min = np.maximum(occupancy.min(axis=1), 0.0)
        return self._normalized_score(mass, occupancy_min)

    @staticmethod
    def _normalized_score(mass: float, occupancy_min: np.ndarray) -> float:
        normalizer = math.log(1.0 + mass)
        # A bucket holding the whole mass scores exactly 0. Its count and the
        # mass take the same float steps, but NumPy's log1p and math.log can
        # round one ulp apart, so the ratio of the two logs is not reliably 1.
        # Occupancy is nonnegative, so the upper bound is already one.
        scores = 1.0 - np.log1p(occupancy_min) / normalizer
        scores[occupancy_min >= mass] = 0.0
        np.maximum(scores, 0.0, out=scores)
        return float(np.add.reduce(scores)) / scores.size

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` events, and at least one, have been learned."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        return Readiness.after(self._samples_seen, max(self.warm_up, 1))

    def learn_one(self, x: dict[str, float]) -> None:
        """Update detector state with one sample."""
        if self._rust is not None:
            if self._boundary.schema.is_established:
                if self.time_key is None:
                    values = self._boundary.schema.preview_values(x)
                    factor = (
                        1.0
                        if self._n_samples_seen == 0 or self.decay == 0.0
                        else self._unit_decay
                    )
                    self._rust.learn_values(values, factor)
                else:
                    timestamp, values = self._boundary.preview_values(x)
                    factor = self._decay_factor_for(timestamp.value)
                    self._rust.learn_values(values, factor)
                    self._boundary.clock.commit(timestamp)
                self._n_samples_seen += 1
                self._ready = self._n_samples_seen >= max(self.warm_up, 1)
                return
            event = self._boundary.preview(x)
            factor = self._decay_factor_for(event.timestamp.value)
            self._rust.learn_values(event.features.values.tolist(), factor)
            self._n_samples_seen += 1
            self._ready = self._n_samples_seen >= max(self.warm_up, 1)
            self._boundary.commit(event)
            return

        event = self._boundary.preview(x)
        current_time = event.timestamp.value
        vector = event.features.values
        scored, self._scored = self._scored, None

        self._initialize_hash_state(n_features=vector.shape[0])
        if scored is not None and scored[0] == vector.tobytes():
            buckets = scored[1]
        else:
            buckets = self._bucket_indices(self._normalize(vector))
        scale = self._preview_scale(current_time)

        if self._counts is None:
            raise RuntimeError("Count sketch is not initialized")

        # Materialize small scales before insertion. Underflow means complete
        # forgetting, so zero the old counts and start again at unit scale.
        if scale < self._scale_renorm_threshold:
            self._counts *= scale
            self._mass *= scale
            scale = 1.0
        self._scale = scale

        increment = 1.0 / self._scale
        self._counts[self._components, self._tables, buckets] += increment
        self._mass += increment

        self._update_running_stats(vector)

        self._samples_seen += 1
        self._boundary.commit(event)

    def score_one(self, x: dict[str, float]) -> float:
        """Compute anomaly score for one sample."""
        if self._rust is not None:
            if self.time_key is None:
                values = self._boundary.schema.preview_values(x)
                timestamp = None
            else:
                timestamp, values = self._boundary.preview_values(x)
            if not self._boundary.schema.is_established or not self._ready:
                return 0.0
            factor = (
                (1.0 if self.decay == 0.0 else self._unit_decay)
                if timestamp is None
                else self._decay_factor_for(timestamp.value)
            )
            if SCORE_IS_STATE.get():
                mass, minima = self._rust.occupancies(values, factor)
                return self._normalized_score(mass, np.frombuffer(minima, dtype="<f8"))
            return float(self._rust.score_values(values, factor))

        event = self._boundary.preview(x)
        if not self._boundary.schema.is_established or self._counts is None:
            return 0.0
        if self._samples_seen < self.warm_up:
            return 0.0

        current_time = event.timestamp.value
        vector = event.features.values
        buckets = self._bucket_indices(self._normalize(vector))
        self._scored = (vector.tobytes(), buckets)
        query_scale = self._preview_scale(current_time)
        return float(max(0.0, self._score_buckets(buckets, query_scale)))
