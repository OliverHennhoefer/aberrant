"""MStream sketch-based detector for streaming anomaly detection."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    NumericEventBoundary,
    PreparedFeatures,
    coerce_integer_count,
)
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness, ReadinessUnit

# Categorical hashes of an event without categorical features.
_NO_CATEGORIES = np.empty(0, dtype=np.int64)
_NO_CATEGORIES.flags.writeable = False


@dataclass(slots=True)
class _CountState:
    """Current-bucket and cumulative count arrays."""

    current: np.ndarray
    total: np.ndarray


@dataclass(slots=True)
class _NumericState:
    """Initialized state for numeric attributes."""

    indices: np.ndarray
    feature_index: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    counts: _CountState


@dataclass(slots=True)
class _CategoricalState:
    """Initialized state for categorical attributes."""

    indices: np.ndarray
    feature_index: np.ndarray
    hash_a: np.ndarray
    hash_b: np.ndarray
    counts: _CountState


@dataclass(slots=True)
class _RecordState:
    """Initialized state for complete-record hashing."""

    numeric_planes: np.ndarray
    categorical_weights: np.ndarray
    counts: _CountState


@dataclass(slots=True)
class _MStreamState:
    """Complete learned state; every field is valid once constructed."""

    numeric: _NumericState
    categorical: _CategoricalState
    record: _RecordState
    current_bucket: int
    first_bucket: int


class MStream(BaseModel):
    """Bounded multi-aspect stream anomaly detector.

    Numeric attributes use ``sign(x) * log10(1 + |x|)`` and online min-max
    normalization. For non-negative values this is the paper's ``log10(1 + x)``;
    the sign keeps centred or standardized features usable.
    Names in ``categorical_features`` must contain integer-like values. Scoring
    previews rollover, normalization, and insertion without mutating state.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that runs many times faster and reproduces
    the Python reference. ``backend`` picks the implementation; pickles restore
    under either one.

    Args:
        n_hashes: Number of independent hash rows for categorical attributes and
            complete-record counts.
        sketch_width: Number of counters per numeric histogram or hash row.
        alpha: Factor in ``(0, 1]`` applied once to current-bucket counts when
            an observed time bucket advances.
        time_key: Input field containing a non-decreasing integer-like time
            bucket. ``None`` assigns a new one-based bucket to every learned
            arrival. The field is excluded from modeled features.
        categorical_features: Feature names treated as integer-like categorical
            identifiers. Every other feature is numeric.
        warm_up: Buckets that learned events must span past the first
            learned bucket before scoring begins. With explicit time, skipped
            bucket numbers count towards this span.
        seed: Seed for model-local categorical and record hash generation.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Bhatia, S., Jain, A., Li, P., Kumar, R., & Hooi, B. (2021). MStream:
        Fast Anomaly Detection in Multi-Aspect Streams.
        https://doi.org/10.1145/3442381.3450023
    """

    def __init__(
        self,
        *,
        n_hashes: int = 2,
        sketch_width: int = 1024,
        alpha: float = 0.6,
        time_key: str | None = None,
        categorical_features: tuple[str, ...] = (),
        warm_up: int = 0,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        n_hashes = coerce_integer_count(n_hashes, label="n_hashes", minimum=1)
        sketch_width = coerce_integer_count(
            sketch_width, label="sketch_width", minimum=1
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=0)
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        if any(not isinstance(name, str) or not name for name in categorical_features):
            raise ValueError("categorical_features must contain non-empty strings")
        if len(set(categorical_features)) != len(categorical_features):
            raise ValueError("categorical_features must not contain duplicates")
        if time_key is not None and time_key in categorical_features:
            raise ValueError("time_key cannot also be a categorical feature")

        self.n_hashes = n_hashes
        self.sketch_width = sketch_width
        self.alpha = alpha
        self.time_key = time_key
        self.categorical_features = tuple(categorical_features)
        self.warm_up = warm_up
        self.seed = seed
        self.backend = backend

        self._reset_state()

    def _reset_state(self) -> None:
        self._rng = Rng(self.seed, backend=self.backend)
        self._row_index = np.arange(self.n_hashes, dtype=np.intp)
        n_record_bits = math.ceil(math.log2(self.sketch_width))
        self._bit_weights = np.left_shift(
            np.int64(1),
            np.arange(n_record_bits, dtype=np.int64),
        )
        self._boundary = NumericEventBoundary(
            time_key=self.time_key,
            integer_time=True,
        )
        self._state: _MStreamState | None = None
        self._samples_seen = 0
        self._first_bucket: int | None = None
        self._current_bucket: int | None = None
        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.MStream(
                n_hashes=self.n_hashes,
                sketch_width=self.sketch_width,
                alpha=self.alpha,
                seed=self._rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state usable by either backend."""
        first_bucket = (
            self._first_bucket
            if self._rust is not None
            else (None if self._state is None else self._state.first_bucket)
        )
        current_bucket = (
            self._current_bucket
            if self._rust is not None
            else (None if self._state is None else self._state.current_bucket)
        )
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._boundary.schema.names,
                "clock": {
                    "arrival_index": self._boundary.clock.arrival_index,
                    "max_time": self._boundary.clock.max_time,
                },
                "first_bucket": first_bucket,
                "current_bucket": current_bucket,
                "mstream": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle from either backend into this one's ``backend``."""
        state = checked_state(self, state)
        self.__dict__.update(state["params"])
        self._reset_state()
        schema = state["schema"]
        if schema is not None:
            self._boundary.schema._names = tuple(schema)
        clock = state["clock"]
        self._boundary.clock._arrival_index = clock["arrival_index"]
        self._boundary.clock._max_time = clock["max_time"]
        self._first_bucket = state["first_bucket"]
        self._current_bucket = state["current_bucket"]
        self._import_state(state["mstream"])

    def _set_rng_state(self, rng_state: tuple[int, int]) -> None:
        rng = copy.copy(self._rng)
        gen_state, inc = rng_state
        rng.state = (int(gen_state), int(inc))
        self._rng = rng

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        st = self._state
        if st is None:
            return {
                "initialized": False,
                "dim": None,
                "rng": self._rng.state,
                "samples_seen": 0,
                "numeric_indices": b"",
                "categorical_indices": b"",
                "numeric_min": b"",
                "numeric_max": b"",
                "numeric_current": b"",
                "numeric_total": b"",
                "cat_hash_a": b"",
                "cat_hash_b": b"",
                "cat_current": b"",
                "cat_total": b"",
                "rec_planes": b"",
                "rec_cat_weights": b"",
                "rec_current": b"",
                "rec_total": b"",
            }
        dim = int(st.numeric.indices.size + st.categorical.indices.size)
        return {
            "initialized": True,
            "dim": dim,
            "rng": self._rng.state,
            "samples_seen": self._samples_seen,
            "numeric_indices": np.ascontiguousarray(
                st.numeric.indices, dtype="<i8"
            ).tobytes(),
            "categorical_indices": np.ascontiguousarray(
                st.categorical.indices, dtype="<i8"
            ).tobytes(),
            "numeric_min": np.ascontiguousarray(
                st.numeric.minimum, dtype="<f8"
            ).tobytes(),
            "numeric_max": np.ascontiguousarray(
                st.numeric.maximum, dtype="<f8"
            ).tobytes(),
            "numeric_current": np.ascontiguousarray(
                st.numeric.counts.current, dtype="<f8"
            ).tobytes(),
            "numeric_total": np.ascontiguousarray(
                st.numeric.counts.total, dtype="<f8"
            ).tobytes(),
            "cat_hash_a": np.ascontiguousarray(
                st.categorical.hash_a, dtype="<i8"
            ).tobytes(),
            "cat_hash_b": np.ascontiguousarray(
                st.categorical.hash_b, dtype="<i8"
            ).tobytes(),
            "cat_current": np.ascontiguousarray(
                st.categorical.counts.current, dtype="<f8"
            ).tobytes(),
            "cat_total": np.ascontiguousarray(
                st.categorical.counts.total, dtype="<f8"
            ).tobytes(),
            "rec_planes": np.ascontiguousarray(
                st.record.numeric_planes, dtype="<f8"
            ).tobytes(),
            "rec_cat_weights": np.ascontiguousarray(
                st.record.categorical_weights, dtype="<i8"
            ).tobytes(),
            "rec_current": np.ascontiguousarray(
                st.record.counts.current, dtype="<f8"
            ).tobytes(),
            "rec_total": np.ascontiguousarray(
                st.record.counts.total, dtype="<f8"
            ).tobytes(),
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            if not state["initialized"]:
                self._first_bucket = None
                self._current_bucket = None
                self._set_rng_state(state["rng"])
            elif self._first_bucket is None:
                self._first_bucket = 1
                self._current_bucket = 1
            return
        required = (
            "initialized",
            "dim",
            "rng",
            "samples_seen",
            "numeric_indices",
            "categorical_indices",
            "numeric_min",
            "numeric_max",
            "numeric_current",
            "numeric_total",
            "cat_hash_a",
            "cat_hash_b",
            "cat_current",
            "cat_total",
            "rec_planes",
            "rec_cat_weights",
            "rec_current",
            "rec_total",
        )
        for key in required:
            if key not in state:
                raise ValueError(f"Invalid MStream state: missing '{key}'")
        if not bool(state["initialized"]):
            if state["dim"] is not None or int(state["samples_seen"]) != 0:
                raise ValueError(
                    "Invalid MStream state: uninitialized MStream cannot hold sketch data"
                )
            self._state = None
            self._samples_seen = 0
            self._set_rng_state(state["rng"])
            return
        self._import_initialized_state(state)

    def _import_initialized_state(self, state: dict[str, Any]) -> None:
        dim = state["dim"]
        if dim is None or int(dim) <= 0:
            raise ValueError("Invalid MStream state: initialized MStream requires dim")
        d = int(dim)
        num_idx = np.frombuffer(state["numeric_indices"], dtype="<i8").astype(
            np.intp, copy=True
        )
        cat_idx = np.frombuffer(state["categorical_indices"], dtype="<i8").astype(
            np.intp, copy=True
        )
        n_num, n_cat = num_idx.size, cat_idx.size
        if (
            n_num + n_cat != d
            or bool(((num_idx < 0) | (num_idx >= d)).any())
            or bool(((cat_idx < 0) | (cat_idx >= d)).any())
        ):
            raise ValueError("Invalid MStream state: invalid feature index partition")
        w, h = self.sketch_width, self.n_hashes
        bits = math.ceil(math.log2(w))
        num_min = np.frombuffer(state["numeric_min"], dtype="<f8")
        num_max = np.frombuffer(state["numeric_max"], dtype="<f8")
        num_cur = np.frombuffer(state["numeric_current"], dtype="<f8")
        num_tot = np.frombuffer(state["numeric_total"], dtype="<f8")
        cat_a = np.frombuffer(state["cat_hash_a"], dtype="<i8")
        cat_b = np.frombuffer(state["cat_hash_b"], dtype="<i8")
        cat_cur = np.frombuffer(state["cat_current"], dtype="<f8")
        cat_tot = np.frombuffer(state["cat_total"], dtype="<f8")
        rec_p = np.frombuffer(state["rec_planes"], dtype="<f8")
        rec_w = np.frombuffer(state["rec_cat_weights"], dtype="<i8")
        rec_cur = np.frombuffer(state["rec_current"], dtype="<f8")
        rec_tot = np.frombuffer(state["rec_total"], dtype="<f8")
        if (
            num_min.size != n_num
            or num_max.size != n_num
            or num_cur.size != n_num * w
            or num_tot.size != n_num * w
            or cat_a.size != n_cat * h
            or cat_b.size != n_cat * h
            or cat_cur.size != n_cat * h * w
            or cat_tot.size != n_cat * h * w
            or rec_p.size != h * bits * n_num
            or rec_w.size != h * n_cat
            or rec_cur.size != h * w
            or rec_tot.size != h * w
        ):
            raise ValueError("Invalid MStream state: sketch array lengths mismatch")
        if (
            np.isnan(num_min).any()
            or np.isnan(num_max).any()
            or not np.isfinite(rec_p).all()
            or any(
                not np.isfinite(a).all() or bool((a < 0.0).any())
                for a in (num_cur, num_tot, cat_cur, cat_tot, rec_cur, rec_tot)
            )
        ):
            raise ValueError(
                "Invalid MStream state: sketch arrays contain non-finite or negative values"
            )
        first_b = 1 if self._first_bucket is None else int(self._first_bucket)
        curr_b = first_b if self._current_bucket is None else int(self._current_bucket)
        self._state = _MStreamState(
            numeric=_NumericState(
                indices=num_idx,
                feature_index=np.arange(n_num, dtype=np.intp),
                minimum=num_min.astype(np.float64, copy=True),
                maximum=num_max.astype(np.float64, copy=True),
                counts=_CountState(
                    current=num_cur.reshape(n_num, w).astype(np.float64, copy=True),
                    total=num_tot.reshape(n_num, w).astype(np.float64, copy=True),
                ),
            ),
            categorical=_CategoricalState(
                indices=cat_idx,
                feature_index=np.arange(n_cat, dtype=np.intp)[:, np.newaxis],
                hash_a=cat_a.reshape(n_cat, h).astype(np.int64, copy=True),
                hash_b=cat_b.reshape(n_cat, h).astype(np.int64, copy=True),
                counts=_CountState(
                    current=cat_cur.reshape(n_cat, h, w).astype(np.float64, copy=True),
                    total=cat_tot.reshape(n_cat, h, w).astype(np.float64, copy=True),
                ),
            ),
            record=_RecordState(
                numeric_planes=rec_p.reshape(h, bits, n_num).astype(
                    np.float64, copy=True
                ),
                categorical_weights=rec_w.reshape(h, n_cat).astype(np.int64, copy=True),
                counts=_CountState(
                    current=rec_cur.reshape(h, w).astype(np.float64, copy=True),
                    total=rec_tot.reshape(h, w).astype(np.float64, copy=True),
                ),
            ),
            current_bucket=curr_b,
            first_bucket=first_b,
        )
        self._samples_seen = int(state["samples_seen"])
        self._set_rng_state(state["rng"])

    @property
    def n_samples_seen(self) -> int:
        """Number of observed samples processed via learn_one."""
        if self._rust is not None:
            return int(self._rust.n_samples_seen)
        return self._samples_seen

    def _schema_indices(
        self,
        prepared: PreparedFeatures,
    ) -> tuple[np.ndarray, np.ndarray]:
        categorical_names = set(self.categorical_features)
        missing = categorical_names.difference(prepared.names)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Missing configured categorical features: [{names}]")

        numeric_indices = np.asarray(
            [
                index
                for index, name in enumerate(prepared.names)
                if name not in categorical_names
            ],
            dtype=np.intp,
        )
        categorical_indices = np.asarray(
            [
                index
                for index, name in enumerate(prepared.names)
                if name in categorical_names
            ],
            dtype=np.intp,
        )
        return numeric_indices, categorical_indices

    def _split_values(
        self,
        values: np.ndarray,
        numeric_indices: np.ndarray,
        categorical_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if categorical_indices.size == 0:
            return values, _NO_CATEGORIES

        numeric = values[numeric_indices]
        categorical_values = values[categorical_indices]
        rounded = np.rint(categorical_values)
        # Values are finite, so this is np.allclose with rtol=0 and atol=1e-9.
        if not np.all(np.abs(categorical_values - rounded) <= 1e-9):
            raise ValueError("Configured categorical features must be integer-like")
        # All categorical hashes are modulo the sketch width. Reduce before converting
        # to int64, allowing long-lived streams to keep introducing large IDs.
        categorical = np.remainder(rounded, self.sketch_width).astype(np.int64)
        return numeric, categorical

    def _categorical_hashes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        shape = (n, self.n_hashes)
        return (
            self._rng.integers(
                1, max(self.sketch_width, 2), size=shape, dtype=np.int64
            ),
            self._rng.integers(0, self.sketch_width, size=shape, dtype=np.int64),
        )

    def _planes(self, n: int) -> np.ndarray:
        shape = (self.n_hashes, self._bit_weights.size, n)
        return np.asarray(self._rng.normal(size=shape))

    def _initial_planes(self, n_numeric: int, n_categorical: int) -> np.ndarray | None:
        if not n_numeric or not self._bit_weights.size:
            return None
        # The projection signs determine future buckets. Use the same NumPy
        # transform on both backends. Replay the bounded hash draws instead
        # of guessing how many raw words rejection sampling consumed.
        state = self._rng.state
        try:
            if n_categorical:
                self._categorical_hashes(n_categorical)
            return self._planes(n_numeric)
        finally:
            self._rng.state = state

    def _create_state(
        self,
        *,
        numeric_indices: np.ndarray,
        categorical_indices: np.ndarray,
        bucket: int,
    ) -> _MStreamState:
        n_numeric = len(numeric_indices)
        n_categorical = len(categorical_indices)

        numeric_current = np.zeros(
            (n_numeric, self.sketch_width),
            dtype=np.float64,
        )
        numeric = _NumericState(
            indices=numeric_indices,
            feature_index=np.arange(n_numeric, dtype=np.intp),
            minimum=np.full(n_numeric, np.inf, dtype=np.float64),
            maximum=np.full(n_numeric, -np.inf, dtype=np.float64),
            counts=_CountState(
                current=numeric_current,
                total=np.zeros_like(numeric_current),
            ),
        )

        hash_a, hash_b = self._categorical_hashes(n_categorical)
        categorical_current = np.zeros(
            (n_categorical, self.n_hashes, self.sketch_width),
            dtype=np.float64,
        )
        categorical = _CategoricalState(
            indices=categorical_indices,
            feature_index=np.arange(n_categorical, dtype=np.intp)[:, np.newaxis],
            hash_a=hash_a,
            hash_b=hash_b,
            counts=_CountState(
                current=categorical_current,
                total=np.zeros_like(categorical_current),
            ),
        )

        record_current = np.zeros((self.n_hashes, self.sketch_width), dtype=np.float64)
        record = _RecordState(
            numeric_planes=self._planes(n_numeric),
            categorical_weights=self._rng.integers(
                0,
                self.sketch_width,
                size=(self.n_hashes, n_categorical),
                dtype=np.int64,
            ),
            counts=_CountState(
                current=record_current,
                total=np.zeros_like(record_current),
            ),
        )
        return _MStreamState(
            numeric=numeric,
            categorical=categorical,
            record=record,
            current_bucket=bucket,
            first_bucket=bucket,
        )

    def _rollover_for_learning(self, state: _MStreamState, bucket: int) -> None:
        if bucket == state.current_bucket:
            return
        state.numeric.counts.current *= self.alpha
        state.categorical.counts.current *= self.alpha
        state.record.counts.current *= self.alpha
        state.current_bucket = bucket

    @staticmethod
    def _time_index(state: _MStreamState, bucket: int) -> int:
        return bucket - state.first_bucket + 1

    @staticmethod
    def _is_rollover(state: _MStreamState, bucket: int) -> bool:
        return bucket > state.current_bucket

    @staticmethod
    def _normalize_numeric(
        state: _NumericState,
        numeric: np.ndarray,
        *,
        update: bool,
    ) -> np.ndarray:
        # Use the same scalar log10 as Rust. A vector log can round to
        # the opposite side of an integer before the histogram floor.
        transformed = np.fromiter(
            (math.copysign(math.log10(1.0 + abs(x)), x) for x in numeric.tolist()),
            dtype=np.float64,
            count=numeric.size,
        )
        minimum = np.minimum(state.minimum, transformed)
        maximum = np.maximum(state.maximum, transformed)
        ranges = maximum - minimum
        normalized = np.divide(
            transformed - minimum,
            ranges,
            out=np.zeros_like(transformed),
            where=ranges > 0.0,
        )
        if update:
            state.minimum[:] = minimum
            state.maximum[:] = maximum
        return np.asarray(normalized, dtype=np.float64)

    def _numeric_bins(self, normalized: np.ndarray) -> np.ndarray:
        bins: np.ndarray = np.floor(normalized * float(self.sketch_width - 1)).astype(
            np.intp
        )
        return bins

    def _numeric_cells(
        self, state: _NumericState, normalized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Index the histogram cell of every numeric feature."""
        return state.feature_index, self._numeric_bins(normalized)

    def _categorical_cells(
        self, state: _CategoricalState, categorical: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Index the hashed cell of every categorical feature in every row."""
        bins = self._categorical_bins(state, categorical)
        return state.feature_index, self._row_index, bins

    def _categorical_bins(
        self,
        state: _CategoricalState,
        categorical: np.ndarray,
    ) -> np.ndarray:
        if categorical.size == 0:
            return np.empty((0, self.n_hashes), dtype=np.intp)
        return np.asarray(
            (categorical[:, np.newaxis] * state.hash_a + state.hash_b)
            % self.sketch_width,
            dtype=np.intp,
        )

    def _record_bins(
        self,
        state: _RecordState,
        normalized: np.ndarray,
        categorical: np.ndarray,
    ) -> np.ndarray:
        if state.numeric_planes.shape[1] == 0:
            numeric_hash = np.zeros(self.n_hashes, dtype=np.int64)
        else:
            signs = np.einsum("rbn,n->rb", state.numeric_planes, normalized) >= 0.0
            numeric_hash = signs.astype(np.int64) @ self._bit_weights

        categorical_hash = (
            state.categorical_weights @ categorical
            if categorical.size
            else np.zeros(self.n_hashes, dtype=np.int64)
        )
        return np.asarray(
            (numeric_hash + categorical_hash) % self.sketch_width,
            dtype=np.intp,
        )

    @staticmethod
    def _counts_to_log_anomaly(total: float, current: float, time_index: int) -> float:
        """Logarithm of the statistic without time-scaled intermediates."""
        residual = max(0.0, current - total * (1 / time_index))
        if residual == 0.0:
            return -math.inf
        return (
            2.0 * math.log(residual)
            - math.log(total)
            + math.log(time_index)
            + math.log1p(1 / max(1, time_index - 1))
        )

    @staticmethod
    def _log_anomaly_with_terms(
        total: float,
        current: float,
        inv_time: float,
        log_time: float,
        log1p_term: float,
    ) -> float:
        residual = max(0.0, current - total * inv_time)
        if residual == 0.0:
            return -math.inf
        return 2.0 * math.log(residual) - math.log(total) + log_time + log1p_term

    def _candidate_counts(
        self,
        counts: _CountState,
        indices: np.ndarray,
        *,
        rollover: bool,
    ) -> tuple[float, float]:
        current_values = counts.current[self._row_index, indices]
        total_values = counts.total[self._row_index, indices]
        decay = self.alpha if rollover else 1.0
        return (
            float(np.min(current_values)) * decay + 1.0,
            float(np.min(total_values)) + 1.0,
        )

    def _score_prepared(
        self,
        state: _MStreamState,
        bucket: int,
        normalized: np.ndarray,
        categorical: np.ndarray,
    ) -> float:
        rollover = self._is_rollover(state, bucket)
        time_index = self._time_index(state, bucket)
        inv_time = 1 / time_index
        log_time = math.log(time_index)
        log1p_term = math.log1p(1 / max(1, time_index - 1))
        log_statistics: list[float] = []

        decay = self.alpha if rollover else 1.0
        numeric_cells = self._numeric_cells(state.numeric, normalized)
        numeric_currents = state.numeric.counts.current[numeric_cells] * decay + 1.0
        numeric_totals = state.numeric.counts.total[numeric_cells] + 1.0
        for total, current in zip(
            numeric_totals.tolist(), numeric_currents.tolist(), strict=True
        ):
            log_statistics.append(
                self._log_anomaly_with_terms(
                    total, current, inv_time, log_time, log1p_term
                )
            )

        if categorical.size:
            # Each feature takes its smallest count over the hash rows.
            categorical_cells = self._categorical_cells(state.categorical, categorical)
            counts = state.categorical.counts
            categorical_currents = counts.current[categorical_cells].min(axis=1)
            categorical_totals = counts.total[categorical_cells].min(axis=1)
            for total, current in zip(
                (categorical_totals + 1.0).tolist(),
                (categorical_currents * decay + 1.0).tolist(),
                strict=True,
            ):
                log_statistics.append(
                    self._log_anomaly_with_terms(
                        total, current, inv_time, log_time, log1p_term
                    )
                )

        record_bins = self._record_bins(state.record, normalized, categorical)
        current, total = self._candidate_counts(
            state.record.counts,
            record_bins,
            rollover=rollover,
        )
        log_statistics.append(
            self._log_anomaly_with_terms(total, current, inv_time, log_time, log1p_term)
        )
        # Initial log(1) preserves log(1 + sum(statistics)), including all zeros.
        return float(np.logaddexp.reduce(log_statistics, initial=0.0))

    @property
    def readiness(self) -> Readiness:
        """Ready once learned events span ``warm_up`` buckets past the first."""
        if self._rust is not None:
            if self._first_bucket is None or self._current_bucket is None:
                return Readiness(False, 0, self.warm_up, ReadinessUnit.BUCKETS)
            span = self._current_bucket - self._first_bucket
            return Readiness(
                span >= self.warm_up,
                span,
                self.warm_up,
                ReadinessUnit.BUCKETS,
            )
        state = self._state
        span = 0 if state is None else state.current_bucket - state.first_bucket
        return Readiness(
            state is not None and span >= self.warm_up,
            span,
            self.warm_up,
            ReadinessUnit.BUCKETS,
        )

    def learn_one(self, x: dict[str, float]) -> None:
        """Update model state with a single sample."""
        if self._rust is not None:
            if self._first_bucket is not None:
                timestamp, values = self._boundary.preview_values(x)
                bucket = int(timestamp.value)
                assert self._current_bucket is not None
                rollover = bucket > self._current_bucket
                self._rust.learn_values(values, rollover)
                if rollover:
                    self._current_bucket = bucket
                self._boundary.clock.commit(timestamp)
                return
            event = self._boundary.preview(x)
            bucket = int(event.timestamp.value)
            numeric_indices, categorical_indices = self._schema_indices(event.features)
            self._rust.learn_values(
                event.features.values.tolist(),
                False,
                numeric_indices.tolist(),
                categorical_indices.tolist(),
                self._initial_planes(len(numeric_indices), len(categorical_indices)),
            )
            self._first_bucket = bucket
            self._current_bucket = bucket
            self._boundary.commit(event)
            return

        event = self._boundary.preview(x)
        bucket = int(event.timestamp.value)

        state = self._state
        if state is None:
            numeric_indices, categorical_indices = self._schema_indices(event.features)
        else:
            numeric_indices = state.numeric.indices
            categorical_indices = state.categorical.indices
        numeric, categorical = self._split_values(
            event.features.values,
            numeric_indices,
            categorical_indices,
        )

        if state is None:
            state = self._create_state(
                numeric_indices=numeric_indices,
                categorical_indices=categorical_indices,
                bucket=bucket,
            )
        else:
            self._rollover_for_learning(state, bucket)

        normalized = self._normalize_numeric(state.numeric, numeric, update=True)
        # Every cell below is distinct, so each is incremented exactly once.
        numeric_cells = self._numeric_cells(state.numeric, normalized)
        state.numeric.counts.current[numeric_cells] += 1.0
        state.numeric.counts.total[numeric_cells] += 1.0

        if categorical.size:
            categorical_cells = self._categorical_cells(state.categorical, categorical)
            state.categorical.counts.current[categorical_cells] += 1.0
            state.categorical.counts.total[categorical_cells] += 1.0

        record_bins = self._record_bins(state.record, normalized, categorical)
        state.record.counts.current[self._row_index, record_bins] += 1.0
        state.record.counts.total[self._row_index, record_bins] += 1.0

        self._state = state
        self._samples_seen += 1
        self._boundary.commit(event)

    def score_one(self, x: dict[str, float]) -> float:
        """Compute the candidate-inclusive anomaly score without mutation."""
        if self._rust is not None:
            if self._first_bucket is None:
                event = self._boundary.preview(x)
                numeric_indices, categorical_indices = self._schema_indices(
                    event.features
                )
                self._split_values(
                    event.features.values,
                    numeric_indices,
                    categorical_indices,
                )
                return 0.0
            timestamp, values = self._boundary.preview_values(x)
            bucket = int(timestamp.value)
            assert self._current_bucket is not None
            rollover = bucket > self._current_bucket
            time_index = bucket - self._first_bucket + 1
            inv_time = 1 / time_index
            log_time = math.log(time_index)
            log1p_term = math.log1p(1 / max(1, time_index - 1))
            score = float(
                self._rust.score_values(
                    values, rollover, inv_time, log_time, log1p_term
                )
            )
            if self._current_bucket - self._first_bucket < self.warm_up:
                return 0.0
            return score

        event = self._boundary.preview(x)
        state = self._state
        if state is None:
            numeric_indices, categorical_indices = self._schema_indices(event.features)
            self._split_values(
                event.features.values,
                numeric_indices,
                categorical_indices,
            )
            return 0.0

        bucket = int(event.timestamp.value)
        numeric, categorical = self._split_values(
            event.features.values,
            state.numeric.indices,
            state.categorical.indices,
        )
        if not self.readiness.ready:
            return 0.0

        normalized = self._normalize_numeric(state.numeric, numeric, update=False)
        return self._score_prepared(state, bucket, normalized, categorical)
