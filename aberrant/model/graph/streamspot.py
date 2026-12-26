"""Signed-sketch structural anomaly detection for graph edge streams."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from collections import OrderedDict, deque
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    MonotonicClock,
    PreparedTimestamp,
    coerce_event_number,
    coerce_integer_count,
)
from aberrant.base.readiness import Readiness, ReadinessUnit
from aberrant.exceptions import ValidationError
from aberrant.model.graph._base import GraphModel

_EDGE_TOKEN_STRUCT = struct.Struct("=cdcd")
_TYPED_EDGE_TOKEN_STRUCT = struct.Struct("=cdcdcd")


def _row_sums(squares: np.ndarray) -> np.ndarray:
    """Keep NumPy's pairwise reduction order even for very wide sketches."""
    width = squares.shape[1]
    buffer_size = np.getbufsize()
    if width <= buffer_size:
        return np.sum(squares, axis=1)
    if buffer_size < 128:
        # NumPy's pairwise base case needs up to 128 values. Restore the
        # caller's smaller ufunc buffer automatically on leaving errstate.
        with np.errstate():
            np.setbufsize(128)
            return _row_sums(squares)
    # NumPy 2.2 reduces each iterator buffer separately. Split as in
    # NumPy's pairwise sum so that rounding cannot break a centroid tie
    # differently from newer NumPy releases or the Rust implementation.
    half = (width // 2) // 8 * 8
    totals = _row_sums(squares[:, :half])
    totals += _row_sums(squares[:, half:])
    return totals


@dataclass(slots=True)
class _GraphState:
    """Mutable per-graph state."""

    sketch: np.ndarray
    tail: deque[bytes]


@dataclass(frozen=True, slots=True)
class _PreparedGraphEvent:
    """Validated graph event awaiting a clock commit."""

    timestamp: PreparedTimestamp
    graph_id: float
    source: float
    destination: float
    edge_type: float | None


class StreamSpot(GraphModel):
    """
    Signed-sketch detector for graph-level structural anomalies.

    The detector maintains bounded per-graph sketches over edge shingles and an
    online set of cluster centers over graph sketches. Incoming edges are scored
    by the distance between their host graph's candidate sketch and the nearest
    cluster center. This implementation uses signed count sketches and online
    Euclidean centroids; the original StreamSpot uses Hamming-distance sketches
    and a different clustering procedure.

    Notes:
    - Scores are continuous and non-negative.
    - State is bounded by ``max_graphs``, ``sketch_dim``, and ``n_clusters``.

    Args:
        graph_key: Input field identifying the graph to which an edge belongs.
        source_key: Input field containing the finite numeric source identifier.
        destination_key: Input field containing the finite numeric destination
            identifier.
        edge_type_key: Optional input field included in edge-shingle identity.
        time_key: Input field containing a non-decreasing integer-like time
            bucket. ``None`` uses one-based arrival order.
        sketch_dim: Number of signed-count coordinates per graph sketch.
        shingle_size: Number of consecutive per-graph edge tokens in a shingle.
        n_clusters: Maximum number of online Euclidean cluster centers.
        max_graphs: Maximum number of active per-graph sketches. Least-recently
            learned graph state is evicted when the limit is exceeded.
        warm_up: Number of active graph sketches required before
            scoring. It cannot exceed ``max_graphs``.
        seed: Seed for model-local shingle hashing.
        backend: ``"auto"`` uses Rust when the matching ``aberrant-rs`` is
            installed and Python otherwise. ``"python"`` always uses Python.
            ``"rust"`` requires ``aberrant[rust]`` and raises ``ImportError``
            if it is unavailable.

    References:
        Manzoor, E., Milajerdi, S. M., & Akoglu, L. (2016). Fast Memory-efficient
        Anomaly Detection in Streaming Heterogeneous Graphs.
        https://doi.org/10.1145/2939672.2939783
        Preprint: https://arxiv.org/abs/1602.04844
        Original implementation: https://github.com/sbustreamspot/sbustreamspot-core
    """

    @staticmethod
    def _validate_required_name(value: str, label: str) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} must be a non-empty string")
        return value

    @staticmethod
    def _validate_optional_name(value: str | None, label: str) -> str | None:
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{label} must be a non-empty string or None")
        return value

    @staticmethod
    def _validate_key_uniqueness(
        graph_key: str,
        source_key: str,
        destination_key: str,
        edge_type_key: str | None,
        time_key: str | None,
    ) -> None:
        required_keys = [graph_key, source_key, destination_key]
        if edge_type_key is not None:
            required_keys.append(edge_type_key)
        if time_key is not None:
            required_keys.append(time_key)
        if len(set(required_keys)) != len(required_keys):
            raise ValueError(
                "graph_key, source_key, destination_key, edge_type_key, "
                "and time_key must be distinct"
            )

    @staticmethod
    def _validate_hyperparameters(
        *,
        sketch_dim: int,
        shingle_size: int,
        n_clusters: int,
        max_graphs: int,
        warm_up: int,
    ) -> None:
        if n_clusters > max_graphs:
            raise ValueError("n_clusters must be less than or equal to max_graphs")
        if warm_up > max_graphs:
            raise ValueError("warm_up must be less than or equal to max_graphs")

    def __init__(
        self,
        *,
        graph_key: str = "graph",
        source_key: str = "src",
        destination_key: str = "dst",
        edge_type_key: str | None = None,
        time_key: str | None = "t",
        sketch_dim: int = 1024,
        shingle_size: int = 2,
        n_clusters: int = 8,
        max_graphs: int = 4096,
        warm_up: int = 32,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        sketch_dim = coerce_integer_count(sketch_dim, label="sketch_dim", minimum=1)
        n_clusters = coerce_integer_count(n_clusters, label="n_clusters", minimum=1)
        shingle_size = coerce_integer_count(
            shingle_size, label="shingle_size", minimum=1
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=1)
        self.graph_key = self._validate_required_name(graph_key, "graph_key")
        self.source_key = self._validate_required_name(source_key, "source_key")
        self.destination_key = self._validate_required_name(
            destination_key, "destination_key"
        )
        self.edge_type_key = self._validate_optional_name(
            edge_type_key, "edge_type_key"
        )
        self.time_key = self._validate_optional_name(time_key, "time_key")

        self._validate_key_uniqueness(
            graph_key=self.graph_key,
            source_key=self.source_key,
            destination_key=self.destination_key,
            edge_type_key=self.edge_type_key,
            time_key=self.time_key,
        )
        max_graphs = coerce_integer_count(max_graphs, label="max_graphs")
        self._validate_hyperparameters(
            sketch_dim=sketch_dim,
            shingle_size=shingle_size,
            n_clusters=n_clusters,
            max_graphs=max_graphs,
            warm_up=warm_up,
        )
        self.sketch_dim = sketch_dim
        self.shingle_size = shingle_size
        self.n_clusters = n_clusters
        self.max_graphs = max_graphs
        self.warm_up = warm_up
        self.seed = seed
        self.backend = backend

        self._reset_state(seed)

    def _init_sketches(self, rng: Rng, rust: ModuleType | None) -> None:
        self._clock = MonotonicClock(integer_like=True)
        if rust is not None:
            self._rust = rust.StreamSpot(
                sketch_dim=self.sketch_dim,
                shingle_size=self.shingle_size,
                n_clusters=self.n_clusters,
                max_graphs=min(self.max_graphs, sys.maxsize),
                token_size=self._token_size,
                seed=rng.key[0],
            )
            return
        max_uint64 = int(np.iinfo(np.uint64).max)
        index_salt = int(
            rng.integers(low=0, high=max_uint64, dtype=np.uint64)
        ).to_bytes(16, byteorder="little", signed=False)
        sign_salt = int(rng.integers(low=0, high=max_uint64, dtype=np.uint64)).to_bytes(
            16, byteorder="little", signed=False
        )
        self._index_key = index_salt
        self._sign_key = sign_salt

        self._graph_states: dict[float, _GraphState] = {}
        # Least recently seen first: a touch moves a graph to the end.
        self._graph_last_seen: OrderedDict[float, int] = OrderedDict()

        self._cluster_centers = np.zeros(
            (self.n_clusters, self.sketch_dim), dtype=np.float64
        )
        self._cluster_counts = np.zeros(self.n_clusters, dtype=np.float64)
        self._initialized_clusters = 0

    @property
    def _token_size(self) -> int:
        if self.edge_type_key is None:
            return _EDGE_TOKEN_STRUCT.size
        return _TYPED_EDGE_TOKEN_STRUCT.size

    def _export_python(self) -> dict[str, Any]:
        graphs = []
        for graph_id, seen in self._graph_last_seen.items():
            state = self._graph_states[graph_id]
            sketch = state.sketch.astype("<f8", copy=False).tobytes()
            graphs.append((graph_id, seen, sketch, list(state.tail)))
        n = self._initialized_clusters
        return {
            "centers": self._cluster_centers[:n].astype("<f8", copy=False).tobytes(),
            "counts": self._cluster_counts[:n].astype("<f8", copy=False).tobytes(),
            "graphs": graphs,
        }

    def _import_python(self, state: dict[str, Any]) -> None:
        counts = np.frombuffer(state["counts"], dtype="<f8")
        centers = np.frombuffer(state["centers"], dtype="<f8").reshape(
            len(counts), self.sketch_dim
        )
        graphs = state["graphs"]
        if (
            len(graphs) > self.max_graphs
            or bool(graphs) != bool(len(counts))
            or len(counts) > self.n_clusters
            or not np.isfinite(centers).all()
            or not np.isfinite(counts).all()
            or np.any(counts < 1)
        ):
            raise ValueError("Invalid StreamSpot state: inconsistent clusters")
        states: dict[float, _GraphState] = {}
        order: OrderedDict[float, int] = OrderedDict()
        previous = -1
        for graph_id, seen, data, tokens in graphs:
            sketch = np.frombuffer(data, dtype="<f8")
            if (
                not math.isfinite(graph_id)
                or graph_id in states
                or seen <= previous
                or len(sketch) != self.sketch_dim
                or not np.isfinite(sketch).all()
                or len(tokens) >= self.shingle_size
                or any(len(token) != self._token_size for token in tokens)
            ):
                raise ValueError("Invalid StreamSpot state: inconsistent graph or tail")
            tail = deque(tokens, maxlen=self.shingle_size - 1 or None)
            states[graph_id] = _GraphState(sketch.astype(np.float64), tail)
            order[graph_id] = previous = seen
        self._graph_states = states
        self._graph_last_seen = order
        self._initialized_clusters = len(counts)
        self._cluster_centers[: len(counts)] = centers
        self._cluster_counts[: len(counts)] = counts

    def _prepare_sample(
        self,
        x: dict[str, float],
    ) -> _PreparedGraphEvent:
        if not x:
            raise ValidationError("Input dictionary cannot be empty")

        if self.graph_key not in x:
            raise ValidationError(
                f"Missing graph_key '{self.graph_key}' in input sample"
            )
        if self.source_key not in x:
            raise ValidationError(
                f"Missing source_key '{self.source_key}' in input sample"
            )
        if self.destination_key not in x:
            raise ValidationError(
                f"Missing destination_key '{self.destination_key}' in input sample"
            )
        if self.edge_type_key is not None and self.edge_type_key not in x:
            raise ValidationError(
                f"Missing edge_type_key '{self.edge_type_key}' in input sample"
            )

        graph_id = coerce_event_number(
            x[self.graph_key],
            label=f"Feature '{self.graph_key}'",
        )
        source = coerce_event_number(
            x[self.source_key],
            label=f"Feature '{self.source_key}'",
        )
        destination = coerce_event_number(
            x[self.destination_key],
            label=f"Feature '{self.destination_key}'",
        )
        edge_type: float | None = None
        if self.edge_type_key is not None:
            edge_type = coerce_event_number(
                x[self.edge_type_key],
                label=f"Feature '{self.edge_type_key}'",
            )

        if self.time_key is None:
            timestamp = self._clock.preview(implicit=True)
        else:
            if self.time_key not in x:
                raise ValidationError(
                    f"Missing time_key '{self.time_key}' in input sample"
                )
            timestamp = self._clock.preview(
                x[self.time_key],
                implicit=False,
            )
        return _PreparedGraphEvent(
            timestamp=timestamp,
            graph_id=graph_id,
            source=source,
            destination=destination,
            edge_type=edge_type,
        )

    def _edge_token(self, src: float, dst: float, edge_type: float | None) -> bytes:
        if edge_type is None:
            return _EDGE_TOKEN_STRUCT.pack(b"s", src, b"d", dst)
        return _TYPED_EDGE_TOKEN_STRUCT.pack(b"s", src, b"d", dst, b"y", edge_type)

    def _candidate_shingle(self, tail: deque[bytes], token: bytes) -> bytes | None:
        if self.shingle_size == 1:
            return token

        expected_tail = self.shingle_size - 1
        if len(tail) < expected_tail:
            return None

        payload = bytearray()
        for part in tail:
            payload.extend(part)
            payload.append(0x1F)
        payload.extend(token)
        return bytes(payload)

    def _hash_shingle(self, shingle: bytes) -> tuple[int, float]:
        index_digest = hashlib.blake2b(
            shingle,
            digest_size=8,
            key=self._index_key,
        ).digest()
        index = int.from_bytes(index_digest, byteorder="little", signed=False) % (
            self.sketch_dim
        )

        sign_digest = hashlib.blake2b(
            shingle,
            digest_size=1,
            key=self._sign_key,
        ).digest()
        sign = 1.0 if (sign_digest[0] % 2) == 0 else -1.0
        return index, sign

    def _novelty_score(
        self,
        state: _GraphState | None,
        index: int,
        sign: float,
    ) -> float:
        if state is None:
            return 1.0
        signed_count = state.sketch[index] * sign
        return float(1.0 / (max(signed_count, 0.0) + 1.0))

    def _apply_shingle_update(self, sketch: np.ndarray, shingle: bytes | None) -> None:
        if shingle is None:
            return
        index, sign = self._hash_shingle(shingle)
        sketch[index] += sign

    def _get_graph_state(self, graph_id: float, *, create: bool) -> _GraphState | None:
        existing = self._graph_states.get(graph_id)
        if existing is not None or not create:
            return existing

        if self.shingle_size > 1:
            tail: deque[bytes] = deque(maxlen=self.shingle_size - 1)
        else:
            tail = deque()

        state = _GraphState(
            sketch=np.zeros(self.sketch_dim, dtype=np.float64),
            tail=tail,
        )
        self._graph_states[graph_id] = state
        self._touch_graph(graph_id)
        return state

    def _touch_graph(self, graph_id: float) -> None:
        self._graph_last_seen[graph_id] = self._samples_seen
        self._graph_last_seen.move_to_end(graph_id)

    def _evict_graphs_if_needed(self) -> None:
        while len(self._graph_states) > self.max_graphs:
            # The front holds the oldest time; among graphs sharing it, the
            # smallest identifier goes first.
            entries = iter(self._graph_last_seen.items())
            oldest_graph, oldest_time = next(entries)
            for graph_id, last_seen in entries:
                if last_seen != oldest_time:
                    break
                oldest_graph = min(oldest_graph, graph_id)
            self._graph_last_seen.pop(oldest_graph, None)
            self._graph_states.pop(oldest_graph, None)

    def _nearest_cluster_index_and_distance_sq(
        self,
        sketch: np.ndarray,
    ) -> tuple[int | None, float]:
        if self._initialized_clusters == 0:
            return None, 0.0

        active_centers = self._cluster_centers[: self._initialized_clusters]
        diff = active_centers - sketch
        distances_sq = _row_sums(diff * diff)
        nearest_index = int(np.argmin(distances_sq))
        nearest_dist_sq = float(distances_sq[nearest_index])
        if not np.isfinite(nearest_dist_sq):
            return nearest_index, 0.0
        return nearest_index, max(nearest_dist_sq, 0.0)

    def _update_clusters(self, sketch: np.ndarray) -> None:
        if self._initialized_clusters < self.n_clusters:
            idx = self._initialized_clusters
            self._cluster_centers[idx] = sketch
            self._cluster_counts[idx] = 1.0
            self._initialized_clusters += 1
            return

        nearest_index, _distance_sq = self._nearest_cluster_index_and_distance_sq(
            sketch
        )
        if nearest_index is None:
            return

        count = self._cluster_counts[nearest_index] + 1.0
        eta = 1.0 / count
        self._cluster_centers[nearest_index] += eta * (
            sketch - self._cluster_centers[nearest_index]
        )
        self._cluster_counts[nearest_index] = count

    def _active_graphs(self) -> int:
        if self._rust is not None:
            return int(self._rust.active_graphs)
        return len(self._graph_states)

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` graphs are active and clustered."""
        active = self._active_graphs()
        return Readiness(
            active >= self.warm_up,
            active,
            self.warm_up,
            ReadinessUnit.ACTIVE_GRAPHS,
        )

    def learn_one(self, x: dict[str, float]) -> None:
        """Update detector state with one edge event."""
        event = self._prepare_sample(x)
        token = self._edge_token(event.source, event.destination, event.edge_type)
        if self._rust is not None:
            self._rust.learn_edge(event.graph_id, token)
        else:
            self._learn_token(event.graph_id, token)
        self._samples_seen += 1
        self._clock.commit(event.timestamp)

    def _learn_token(self, graph_id: float, token: bytes) -> None:
        state = self._get_graph_state(graph_id, create=True)
        if state is None:
            raise RuntimeError("Graph state creation failed")

        shingle = self._candidate_shingle(state.tail, token)
        self._apply_shingle_update(state.sketch, shingle)
        if self.shingle_size > 1:
            state.tail.append(token)

        self._update_clusters(state.sketch)
        self._touch_graph(graph_id)
        self._evict_graphs_if_needed()

    def score_one(self, x: dict[str, float]) -> float:
        """Compute anomaly score for one edge event without mutating state."""
        event = self._prepare_sample(x)

        if self._active_graphs() < self.warm_up:
            return 0.0

        token = self._edge_token(event.source, event.destination, event.edge_type)
        if self._rust is not None:
            return float(self._rust.score_edge(event.graph_id, token))

        state = self._get_graph_state(event.graph_id, create=False)
        if state is None:
            candidate_sketch = np.zeros(self.sketch_dim, dtype=np.float64)
            tail: deque[bytes] = deque()
        else:
            candidate_sketch = state.sketch.copy()
            tail = state.tail

        shingle = self._candidate_shingle(tail, token)
        novelty = 0.0
        if shingle is not None:
            index, sign = self._hash_shingle(shingle)
            novelty = self._novelty_score(state, index, sign)
            candidate_sketch[index] += sign

        _nearest_index, distance_sq = self._nearest_cluster_index_and_distance_sq(
            candidate_sketch
        )
        distance = float(np.sqrt(max(distance_sq, 0.0)))
        distance_component = distance / (1.0 + distance)
        raw_score = float(distance_component + novelty)
        if not np.isfinite(raw_score):
            raw_score = 0.0
        return raw_score
