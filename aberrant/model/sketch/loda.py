"""Bounded streaming LODA adaptation for anomaly detection."""

from __future__ import annotations

import copy
from typing import Any, cast

import numpy as np

from aberrant._utils.backend import SCORE_IS_STATE, Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import NumericEventBoundary, coerce_integer_count
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness

# Bound on the comparisons of warm-up rows with interior bin edges held at
# once, so fitting the histograms needs about 1 MiB of temporaries.
_WARM_UP_COMPARISONS = 1 << 20
# A warm-up range at most this wide counts as constant and is widened to one unit.
_CONSTANT_RANGE = 1e-12


class LODA(BaseModel):
    """
    Bounded streaming adaptation of LODA.

    LODA projects each sample to multiple random one-dimensional views and
    maintains per-view streaming histograms. The anomaly score is the mean
    negative log bin probability across projections. The bins of a projection
    share one width, so this ranks events exactly as the paper's mean negative
    log-density does, but stays non-negative and does not depend on the scale
    of the features. It uses a fixed number of projections and fixed warm-up
    bin edges, so it is a bounded streaming adaptation rather than an exact
    reproduction of the paper's model-selection procedure.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that runs many times faster and reproduces
    the Python reference for both ``score_one`` and ``attribute_one``.
    ``backend`` picks the implementation; pickles restore under either one.

    Notes:
    - Scores are continuous and non-negative.
    - Scores are ``0.0`` until warm-up is complete.
    - Memory is bounded by fixed-size projection and histogram state.
    - Feature schema is fixed after the first ``learn_one`` call.
    - Each projection weights its active features by ``-1`` or ``1`` times
      ``1 / sqrt(active features)``; the paper draws normal weights.

    Args:
        n_projections: Number of random one-dimensional projections and
            histograms.
        n_bins: Fixed number of equal-width bins fitted per projection.
        sparsity: Fraction of input features active in each projection, in
            ``(0, 1]``. ``None`` uses ``min(1, 1 / sqrt(n_features))``.
        warm_up: Number of projected learned samples used to fit the
            fixed histogram edges and initial counts.
        decay: Factor in ``(0, 1]`` applied to all histogram counts before each
            post-warm-up learned insertion.
        time_key: Event-time field to exclude from the feature vector. ``None``
            uses one-based arrival order; explicit times must be finite and
            non-decreasing. Time deltas do not alter ``decay``.
        pseudocount: Positive additive smoothing count for each bin.
        seed: Seed for model-local sparse projection generation.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Pevny, T. (2016). Loda: Lightweight on-line detector of anomalies.
        Machine Learning, 102, 275-304.
        https://doi.org/10.1007/s10994-015-5521-0
    """

    def __init__(
        self,
        *,
        n_projections: int = 100,
        n_bins: int = 32,
        sparsity: float | None = None,
        warm_up: int = 256,
        decay: float = 1.0,
        time_key: str | None = None,
        pseudocount: float = 1.0,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        n_projections = coerce_integer_count(
            n_projections, label="n_projections", minimum=1
        )
        n_bins = coerce_integer_count(n_bins, label="n_bins", minimum=2)
        if sparsity is not None and not (0.0 < sparsity <= 1.0):
            raise ValueError("sparsity must be in (0, 1] or None")
        warm_up = coerce_integer_count(warm_up, label="warm_up")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        if time_key is not None and (not isinstance(time_key, str) or not time_key):
            raise ValueError("time_key must be a non-empty string or None")
        if pseudocount <= 0.0:
            raise ValueError("pseudocount must be positive")

        self.n_projections = n_projections
        self.n_bins = n_bins
        self.sparsity = sparsity
        self.warm_up = warm_up
        self.decay = decay
        self.time_key = time_key
        self.pseudocount = pseudocount
        self.seed = seed
        self.backend = backend

        self._reset_state()

    def _reset_state(self) -> None:
        self._rng = Rng(self.seed)

        self._boundary = NumericEventBoundary(time_key=self.time_key)
        self._projection_matrix: np.ndarray | None = None
        self._bin_edges: np.ndarray | None = None
        self._bin_counts: np.ndarray | None = None
        self._bin_totals: np.ndarray | None = None
        # Fixed with the edges after warm-up: the interior edges transposed to
        # (n_bins - 1, n_projections), each bin's floored width, and the index
        # of each projection's last bin in the flattened (C-order) histograms.
        self._inner_edges: np.ndarray | None = None
        self._last_bins: np.ndarray = (
            np.arange(self.n_projections, dtype=np.intp) * self.n_bins + self.n_bins - 1
        )
        self._warmup_buffer: list[np.ndarray] = []
        self._ready = False

        self._samples_seen = 0
        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.LODA(
                n_projections=self.n_projections,
                n_bins=self.n_bins,
                sparsity=self.sparsity,
                warm_up=self.warm_up,
                decay=self.decay,
                pseudocount=self.pseudocount,
                seed=self._rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state usable by either backend."""
        if self._rust is not None and self.time_key is None:
            seen = int(self._rust.n_samples_seen)
            clock = {
                "arrival_index": seen,
                "max_time": seen if seen else float("-inf"),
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
                "loda": self._export_state(),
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
        self._import_state(state["loda"])

    def _set_rng_state(self, rng_state: tuple[int, int]) -> None:
        rng = copy.copy(self._rng)
        gen_state, inc = rng_state
        rng.state = (int(gen_state), int(inc))
        self._rng = rng

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        if self._projection_matrix is None:
            return {
                "dim": None,
                "rng": self._rng.state,
                "ready": False,
                "samples_seen": 0,
                "projection_matrix": b"",
                "warmup_buffer": b"",
                "bin_edges": b"",
                "bin_counts": b"",
                "bin_totals": b"",
            }
        warmup_bytes = (
            np.ascontiguousarray(np.vstack(self._warmup_buffer), dtype="<f8").tobytes()
            if self._warmup_buffer
            else b""
        )
        return {
            "dim": int(self._projection_matrix.shape[1]),
            "rng": self._rng.state,
            "ready": self._ready,
            "samples_seen": self._samples_seen,
            "projection_matrix": np.ascontiguousarray(
                self._projection_matrix, dtype="<f8"
            ).tobytes(),
            "warmup_buffer": warmup_bytes,
            "bin_edges": b""
            if self._bin_edges is None
            else np.ascontiguousarray(self._bin_edges, dtype="<f8").tobytes(),
            "bin_counts": b""
            if self._bin_counts is None
            else np.ascontiguousarray(self._bin_counts, dtype="<f8").tobytes(),
            "bin_totals": b""
            if self._bin_totals is None
            else np.ascontiguousarray(self._bin_totals, dtype="<f8").tobytes(),
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            return
        required = (
            "dim",
            "rng",
            "ready",
            "samples_seen",
            "projection_matrix",
            "warmup_buffer",
            "bin_edges",
            "bin_counts",
            "bin_totals",
        )
        for key in required:
            if key not in state:
                raise ValueError(f"Invalid LODA state: missing '{key}'")
        dim = state["dim"]
        ready = bool(state["ready"])
        samples_seen = int(state["samples_seen"])
        if samples_seen < 0:
            raise ValueError("Invalid LODA state: samples_seen must be non-negative")
        proj = np.frombuffer(state["projection_matrix"], dtype="<f8")
        warmup = np.frombuffer(state["warmup_buffer"], dtype="<f8")
        edges = np.frombuffer(state["bin_edges"], dtype="<f8")
        counts = np.frombuffer(state["bin_counts"], dtype="<f8")
        totals = np.frombuffer(state["bin_totals"], dtype="<f8")
        if dim is None:
            if (
                ready
                or samples_seen != 0
                or any(a.size for a in (proj, warmup, edges, counts, totals))
            ):
                raise ValueError(
                    "Invalid LODA state: uninitialized LODA cannot hold learned data"
                )
            self._projection_matrix = self._bin_edges = self._inner_edges = None
            self._bin_counts = self._bin_totals = None
            self._warmup_buffer = []
            self._ready = False
            self._samples_seen = 0
            self._set_rng_state(state["rng"])
            return
        self._import_initialized(state, int(dim), ready, samples_seen)

    def _import_initialized(
        self,
        state: dict[str, Any],
        d: int,
        ready: bool,
        samples_seen: int,
    ) -> None:
        proj = np.frombuffer(state["projection_matrix"], dtype="<f8")
        warmup = np.frombuffer(state["warmup_buffer"], dtype="<f8")
        edges = np.frombuffer(state["bin_edges"], dtype="<f8")
        counts = np.frombuffer(state["bin_counts"], dtype="<f8")
        totals = np.frombuffer(state["bin_totals"], dtype="<f8")
        np_cnt, nb = self.n_projections, self.n_bins
        if d <= 0 or proj.size != np_cnt * d or not np.isfinite(proj).all():
            raise ValueError(
                "Invalid LODA state: projection_matrix shape or values invalid"
            )
        if ready:
            if (
                warmup.size
                or edges.size != np_cnt * (nb + 1)
                or counts.size != np_cnt * nb
                or totals.size != np_cnt
                or not np.isfinite(edges).all()
                or not np.isfinite(counts).all()
                or bool((counts < 0.0).any())
                or not np.isfinite(totals).all()
                or bool((totals < 0.0).any())
            ):
                raise ValueError("Invalid LODA state: ready histogram arrays invalid")
            self._bin_edges = edges.reshape(np_cnt, nb + 1).astype(
                np.float64, copy=True
            )
            self._inner_edges = np.ascontiguousarray(self._bin_edges[:, 1:-1].T)
            self._bin_counts = counts.reshape(np_cnt, nb).astype(np.float64, copy=True)
            self._bin_totals = totals.astype(np.float64, copy=True)
            self._warmup_buffer = []
        else:
            if (
                warmup.size % np_cnt != 0
                or not np.isfinite(warmup).all()
                or any(a.size for a in (edges, counts, totals))
                or warmup.size // np_cnt >= self.warm_up
            ):
                raise ValueError("Invalid LODA state: unready LODA state inconsistent")
            rows = warmup.size // np_cnt
            mat = warmup.reshape(rows, np_cnt).astype(np.float64, copy=True)
            self._warmup_buffer = [mat[i].copy() for i in range(rows)]
            self._bin_edges = self._inner_edges = None
            self._bin_counts = self._bin_totals = None
        self._projection_matrix = proj.reshape(np_cnt, d).astype(np.float64, copy=True)
        self._ready = ready
        self._samples_seen = samples_seen
        self._set_rng_state(state["rng"])

    @property
    def n_samples_seen(self) -> int:
        """Number of samples processed with ``learn_one``."""
        if self._rust is not None:
            return int(self._rust.n_samples_seen)
        return self._samples_seen

    def _initialize_projection_matrix(self, n_features: int) -> None:
        if self._projection_matrix is not None:
            return

        if self.sparsity is None:
            density = min(1.0, 1.0 / float(np.sqrt(float(n_features))))
        else:
            density = self.sparsity
        active_features = max(1, int(round(density * n_features)))

        projection_matrix = np.zeros(
            (self.n_projections, n_features),
            dtype=np.float64,
        )
        scale = 1.0 / float(np.sqrt(float(active_features)))
        for projection in range(self.n_projections):
            indices = self._rng.choice(
                n_features,
                size=active_features,
                replace=False,
            )
            signs = self._rng.choice(
                np.array([-1.0, 1.0], dtype=np.float64),
                size=active_features,
                replace=True,
            )
            projection_matrix[projection, indices] = signs * scale
        self._projection_matrix = projection_matrix

    def _project(self, vector: np.ndarray) -> np.ndarray:
        if self._projection_matrix is None:
            raise RuntimeError("Projection matrix is not initialized")
        # Rust visits nonzero weights in feature order. A BLAS dot can
        # reassociate the sum and move a point across an exact bin edge.
        products = self._projection_matrix * vector
        np.add.accumulate(products, axis=1, out=products)
        return cast(np.ndarray, products[:, -1].copy())

    def _flat_bins(self, projected: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
        """Return each projection's bin as an index into the flattened histograms.

        Bin ``j`` covers ``[edges[j], edges[j + 1])`` and the outer bins also take
        values outside the fitted range. A value therefore lands in its
        projection's last bin, minus one bin for every interior edge above it.
        That is the bin ``np.searchsorted(edges, value, side="right") - 1`` finds
        after clipping, here for all projections at once. ``projected`` has
        shape ``(n_projections,)``, or ``(rows, 1, n_projections)`` for a batch.
        """
        above = np.add.reduce(projected < inner_edges, axis=-2)
        return cast(np.ndarray, self._last_bins - above)

    def _fit_histograms_from_buffer(self) -> None:
        if len(self._warmup_buffer) < self.warm_up:
            return

        warmup = np.vstack(self._warmup_buffer)
        mins = np.min(warmup, axis=0)
        maxs = np.max(warmup, axis=0)

        lows = mins.copy()
        highs = maxs.copy()
        degenerate = np.abs(highs - lows) <= _CONSTANT_RANGE
        lows[degenerate] -= 0.5
        highs[degenerate] += 0.5

        edges = np.empty((self.n_projections, self.n_bins + 1), dtype=np.float64)
        for projection in range(self.n_projections):
            edges[projection] = np.linspace(
                float(lows[projection]),
                float(highs[projection]),
                num=self.n_bins + 1,
                dtype=np.float64,
            )
        inner_edges = np.ascontiguousarray(edges[:, 1:-1].T)

        counts = np.zeros(self.n_projections * self.n_bins, dtype=np.int64)
        rows = max(1, _WARM_UP_COMPARISONS // inner_edges.size)
        for start in range(0, len(warmup), rows):
            batch = warmup[start : start + rows, np.newaxis, :]
            bins = self._flat_bins(batch, inner_edges)
            counts += np.bincount(bins.ravel(), minlength=counts.size)

        self._bin_edges = edges
        self._inner_edges = inner_edges
        self._bin_counts = counts.astype(np.float64).reshape(
            self.n_projections, self.n_bins
        )
        self._bin_totals = np.full(
            self.n_projections, float(len(warmup)), dtype=np.float64
        )
        self._warmup_buffer.clear()
        self._ready = True

    def _update_histograms(self, projected: np.ndarray) -> None:
        if (
            self._inner_edges is None
            or self._bin_counts is None
            or self._bin_totals is None
        ):
            raise RuntimeError("Histogram state is not initialized")

        if self.decay < 1.0:
            self._bin_counts *= self.decay
            self._bin_totals *= self.decay

        bins = self._flat_bins(projected, self._inner_edges)
        # The counts are allocated C-contiguous and only updated in place, so
        # the flat reshape is a view. Each projection owns distinct bins.
        self._bin_counts.reshape(-1)[bins] += 1.0
        self._bin_totals += 1.0

    def _masses(self) -> np.ndarray:
        """Every bin's smoothed probability, one row per projection."""
        assert self._bin_counts is not None and self._bin_totals is not None
        masses: np.ndarray = (self._bin_counts + self.pseudocount) / (
            self._bin_totals[:, np.newaxis] + self.pseudocount * float(self.n_bins)
        )
        return masses

    def _terms(self, projected: np.ndarray) -> np.ndarray:
        """Each projection's negative log bin probability."""
        assert self._inner_edges is not None
        assert self._bin_counts is not None and self._bin_totals is not None
        bins = self._flat_bins(projected, self._inner_edges)
        counts = self._bin_counts.take(bins)
        mass = (counts + self.pseudocount) / (
            self._bin_totals + self.pseudocount * float(self.n_bins)
        )
        terms: np.ndarray = -np.log(mass)
        return terms

    def _score_projected(self, projected: np.ndarray) -> float:
        if not self._ready:
            return 0.0
        # The mean of the negative log bin probabilities; np.add.reduce is the
        # sum that np.mean takes, without its Python-level overhead.
        return float(np.add.reduce(self._terms(projected))) / self.n_projections

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` events have fitted the histograms."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        return Readiness(self._ready, self._samples_seen, self.warm_up)

    def learn_one(self, x: dict[str, float]) -> None:
        """Update detector state with one sample."""
        if self._rust is not None:
            if self._boundary.schema.is_established:
                if self.time_key is None:
                    self._rust.learn_values(self._boundary.schema.preview_values(x))
                    return
                timestamp, values = self._boundary.preview_values(x)
                self._rust.learn_values(values)
                self._boundary.clock.commit(timestamp)
                return
            event = self._boundary.preview(x)
            self._rust.learn_values(event.features.values.tolist())
            self._boundary.commit(event)
            return

        event = self._boundary.preview(x)
        vector = event.features.values

        self._initialize_projection_matrix(n_features=vector.shape[0])
        projected = self._project(vector)

        if self._ready:
            self._update_histograms(projected)
        else:
            self._warmup_buffer.append(projected)
            if len(self._warmup_buffer) >= self.warm_up:
                self._fit_histograms_from_buffer()

        self._samples_seen += 1
        self._boundary.commit(event)

    def score_one(self, x: dict[str, float]) -> float:
        """Compute anomaly score for one sample."""
        if self._rust is not None:
            if self.time_key is None:
                values = self._boundary.schema.preview_values(x)
            else:
                _, values = self._boundary.preview_values(x)
            if not self._boundary.schema.is_established:
                return 0.0
            if SCORE_IS_STATE.get():
                probabilities = np.frombuffer(
                    self._rust.bin_probabilities(values), dtype="<f8"
                )
                return float(np.add.reduce(-np.log(probabilities))) / self.n_projections
            return float(self._rust.score_values(values))

        event = self._boundary.preview(x)
        if not self._boundary.schema.is_established or not self._ready:
            return 0.0

        projected = self._project(event.features.values)
        return self._score_projected(projected)

    def attribute_one(self, x: dict[str, float]) -> dict[str, float]:
        """Return each feature's share of ``score_one(x)`` above its baseline.

        A projection's term exceeds what a typical event scores there, the
        entropy of its histogram, by some amount; that excess is shared
        equally among the features the projection uses. A feature's share is
        therefore high when the projections through it find the event less
        probable than usual, which is the comparison behind Pevny's feature
        explanations made additive. The shares sum to ``score_one(x)`` minus
        the baseline, the mean entropy of the histograms: the score a typical
        event gets. All shares are 0 during warm-up.
        """
        if self._rust is not None:
            if self._boundary.schema.is_established:
                if self.time_key is None:
                    values = self._boundary.schema.preview_values(x)
                else:
                    _, values = self._boundary.preview_values(x)
                names = self._boundary.schema.names
                assert names is not None
                shares_list = self._rust.attribute_values(values)
                return dict(zip(names, shares_list, strict=True))
            event = self._boundary.preview(x)
            return dict.fromkeys(event.features.names, 0.0)

        event = self._boundary.preview(x)
        names = event.features.names
        if not self._boundary.schema.is_established or not self._ready:
            return dict.fromkeys(names, 0.0)
        assert self._projection_matrix is not None
        masses = self._masses()
        entropies = np.add.reduce(-masses * np.log(masses), axis=1)
        excess = self._terms(self._project(event.features.values)) - entropies
        active = self._projection_matrix != 0.0
        shares = (excess / active.sum(axis=1)) @ active / self.n_projections
        return dict(zip(names, shares.tolist(), strict=True))
