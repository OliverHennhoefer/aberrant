"""xStream anomaly detection for feature-evolving data streams."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import coerce_event_number, coerce_integer_count
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness
from aberrant.exceptions import ValidationError


@dataclass(slots=True)
class _ChainLevels:
    """Chain parameters per split, flattened as ``level * n_chains + chain``."""

    dims: np.ndarray
    shift: np.ndarray
    deltamax: np.ndarray
    # The shift in units of the dimension's scale, subtracted on a revisit.
    scaled_shift: np.ndarray
    # Splits that revisit a dimension and the chain's previous split on it,
    # one pair per visit count, so each round reads only finished splits.
    revisits: list[tuple[np.ndarray, np.ndarray]]
    # The previous split on the same dimension, or the number of splits for a
    # first visit.
    previous: np.ndarray
    # Hash coefficients of each split's dimension, ``(n_hashes, splits)``.
    hash_coeffs: np.ndarray
    # Whether bin steps and their hash terms are reduced modulo the width
    # before summing, as int64 sums of unreduced terms could overflow.
    reduce_terms: bool
    # The integer type of bins and hash sums: int32 where unreduced sums fit.
    hash_dtype: type[np.signedinteger[Any]]
    # Hash offsets and the flat sketch index of each row's first counter,
    # shaped ``(n_hashes, depth, n_chains)``.
    hash_offsets: np.ndarray
    row_starts: np.ndarray
    # ``width - 1`` for a power-of-two width, where masking the low bits
    # reduces modulo the width as ``%`` does, also for negative values.
    width_mask: int | None
    # Each level's depth-scaled log count, ``(depth, 1)``, the chain score of
    # every level and count, ``(depth, window_size + 1)``, or ``None`` where
    # that table would be large, and chain indexes.
    level_offsets: np.ndarray
    chain_scores: np.ndarray | None
    chains: np.ndarray


@dataclass(slots=True)
class _XStreamState:
    """Complete initialized chain and sketch state."""

    deltamax: np.ndarray
    chain_dims: np.ndarray
    shift: np.ndarray
    cms_current: np.ndarray
    cms_reference: np.ndarray
    hash_coeffs_mod: np.ndarray
    hash_offsets_mod: np.ndarray
    levels: _ChainLevels
    # The projected points of the current window, in its first
    # ``samples_in_window`` rows, and of the last complete window, or
    # ``None`` where they would take more memory than a sketch. Each sketch
    # is the count of its window's points, so a pickle stores the points and
    # the sketches are counted again on loading.
    current_points: np.ndarray | None
    reference_points: np.ndarray | None
    # The last projected point and its sketch cells, so that learning a point
    # right after scoring it descends the chains once.
    last_point: bytes = b""
    last_cells: np.ndarray | None = None
    samples_seen: int = 0
    samples_in_window: int = 0
    completed_windows: int = 0

    @property
    def reference_ready(self) -> bool:
        """Return whether a complete reference window exists."""
        return self.completed_windows > 0


class XStream(BaseModel):
    """StreamHash and half-space-chain detector for evolving feature streams.

    Scores remain zero until ``warm_up`` projected points initialize
    the chains and one complete reference window has been observed.

    Each chain takes its smallest depth-scaled reference count, the minimum
    over levels ``1..depth`` of ``(count + 1) * 2**level``, and scores
    ``2 / minimum``, in ``(0, 1]``. The score is the mean over chains. The
    authors' implementation averages ``log2(minimum)`` over chains instead,
    so the two can rank points differently when chains disagree.

    State holds ``2 * n_chains * depth * n_hashes * sketch_width`` counters.
    While ``window_size * k`` floats take no more memory than one sketch, it
    also keeps the projected points of both windows; a pickle then stores the
    points instead of the counters and counts the sketches again on loading.
    With the defaults that is 0.4 MB instead of 25 MB.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that produces the same sketches and scores
    (up to last-bit ``log2`` and ``pow`` rounding) faster.
    ``backend`` picks the implementation; pickles restore under either one.

    Args:
        k: Dimension of the StreamHash feature projection.
        n_chains: Number of independently sampled half-space chains.
        depth: Number of levels and count sketches in each chain.
        sketch_width: Number of counters in every count-min sketch row.
        n_hashes: Number of independently hashed rows per count-min
            sketch.
        window_size: Number of learned projected points per current/reference
            window swap.
        warm_up: Number of projected points used to establish chain
            scales. These points also populate the reference-window counters.
        density: Fraction of projected coordinates updated by each input
            feature's deterministic signed projection, in ``(0, 1]``.
        max_feature_cache_size: Maximum cached feature-name projections, with
            least-recently-used eviction. ``None`` disables this bound.
        seed: Seed for chain, shift, and sketch-hash generation. Feature-name
            projections are also derived deterministically from this seed.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Manzoor, E., Lamba, H., & Akoglu, L. (2018). xStream: Outlier
        Detection in Feature-Evolving Data Streams. KDD '18.
        https://doi.org/10.1145/3219819.3220107
    """

    def __init__(
        self,
        *,
        k: int = 100,
        n_chains: int = 100,
        depth: int = 15,
        sketch_width: int = 1024,
        n_hashes: int = 4,
        window_size: int = 256,
        warm_up: int = 256,
        density: float = 1.0 / 3.0,
        max_feature_cache_size: int | None = 10_000,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        k = coerce_integer_count(k, label="k", minimum=1)
        n_chains = coerce_integer_count(n_chains, label="n_chains", minimum=1)
        depth = coerce_integer_count(depth, label="depth", minimum=1)
        sketch_width = coerce_integer_count(
            sketch_width, label="sketch_width", minimum=1
        )
        n_hashes = coerce_integer_count(n_hashes, label="n_hashes", minimum=1)
        window_size = coerce_integer_count(window_size, label="window_size")
        warm_up = coerce_integer_count(warm_up, label="warm_up")
        if not (0.0 < density <= 1.0):
            raise ValueError("density must be in (0, 1]")
        if max_feature_cache_size is not None:
            max_feature_cache_size = coerce_integer_count(
                max_feature_cache_size, label="max_feature_cache_size"
            )

        self.k = k
        self.n_chains = n_chains
        self.depth = depth
        self.sketch_width = sketch_width
        self.n_hashes = n_hashes
        self.window_size = window_size
        self.warm_up = warm_up
        self.density = density
        self.max_feature_cache_size = max_feature_cache_size
        self.seed = seed
        self.backend = backend

        self._reset_state()

    _transient = ("_feature_cache",)

    def _reset_state(self) -> None:
        self.rng = Rng(self.seed)
        self._state: _XStreamState | None = None
        self._init_buffer: deque[np.ndarray] = deque(maxlen=self.warm_up)
        self._feature_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.XStream(
                k=self.k,
                n_chains=self.n_chains,
                depth=self.depth,
                sketch_width=self.sketch_width,
                n_hashes=self.n_hashes,
                window_size=self.window_size,
                warm_up=self.warm_up,
                density=float(self.density),
                max_feature_cache_size=self.max_feature_cache_size,
                seed=self.seed,
                rng_seed=self.rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state without redundant sketches."""
        return versioned_state(
            {
                "params": self.get_params(),
                "xstream": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle from either backend into this one's ``backend``."""
        state = checked_state(self, state)
        self.__dict__.update(state["params"])
        self._reset_state()
        self._import_state(state["xstream"])

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        init_buffer = b"".join(row.astype("<f8").tobytes() for row in self._init_buffer)
        inner: dict[str, Any] | None = None
        if self._state is not None:
            s = self._state
            if s.current_points is not None and s.reference_points is not None:
                cur_pts: bytes | None = (
                    s.current_points[: s.samples_in_window].astype("<f8").tobytes()
                )
                ref_pts: bytes | None = (
                    s.reference_points.astype("<f8").tobytes()
                    if s.completed_windows > 0
                    else b""
                )
                cms_cur: bytes | None = None
                cms_ref: bytes | None = None
            else:
                cur_pts = None
                ref_pts = None
                cms_cur = s.cms_current.astype("<i8").tobytes()
                cms_ref = s.cms_reference.astype("<i8").tobytes()
            inner = {
                "deltamax": s.deltamax.astype("<f8").tobytes(),
                "chain_dims": s.chain_dims.astype("<i8").tobytes(),
                "shift": s.shift.astype("<f8").tobytes(),
                "hash_coeffs_mod": s.hash_coeffs_mod.astype("<i8").tobytes(),
                "hash_offsets_mod": s.hash_offsets_mod.astype("<i8").tobytes(),
                "current_points": cur_pts,
                "reference_points": ref_pts,
                "cms_current": cms_cur,
                "cms_reference": cms_ref,
                "samples_seen": s.samples_seen,
                "samples_in_window": s.samples_in_window,
                "completed_windows": s.completed_windows,
            }
        return {
            "rng": self.rng.state,
            "init_buffer": init_buffer,
            "state": inner,
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            return
        for key in ("rng", "init_buffer", "state"):
            if key not in state:
                raise ValueError(f"Invalid forest state: missing '{key}'")
        init_values = np.frombuffer(state["init_buffer"], dtype="<f8")
        if init_values.size % self.k != 0 or not np.isfinite(init_values).all():
            raise ValueError("Invalid forest state: invalid init_buffer")
        init_rows = init_values.size // self.k
        if init_rows > self.warm_up:
            raise ValueError("Invalid forest state: init_buffer exceeds warm_up")
        inner = state["state"]
        restored: _XStreamState | None = None
        if inner is not None:
            if init_rows != 0:
                raise ValueError("Invalid forest state: non-empty init_buffer")
            restored = self._import_chain_state(inner)
        rng = copy.copy(self.rng)
        gen_state, inc = state["rng"]
        rng.state = (int(gen_state), int(inc))
        self.rng = rng
        self._init_buffer = deque(
            init_values.reshape(init_rows, self.k).astype(np.float64),
            maxlen=self.warm_up,
        )
        self._state = restored
        self._feature_cache = OrderedDict()

    def _import_chain_state(self, inner: dict[str, Any]) -> _XStreamState:
        for key in (
            "deltamax",
            "chain_dims",
            "shift",
            "hash_coeffs_mod",
            "hash_offsets_mod",
            "current_points",
            "reference_points",
            "cms_current",
            "cms_reference",
            "samples_seen",
            "samples_in_window",
            "completed_windows",
        ):
            if key not in inner:
                raise ValueError(f"Invalid forest state: missing '{key}'")
        deltamax = np.frombuffer(inner["deltamax"], dtype="<f8").astype(np.float64)
        chain_dims = np.frombuffer(inner["chain_dims"], dtype="<i8").astype(np.int32)
        shift = np.frombuffer(inner["shift"], dtype="<f8").astype(np.float64)
        hash_coeffs_mod = np.frombuffer(inner["hash_coeffs_mod"], dtype="<i8").astype(
            np.int64
        )
        hash_offsets_mod = np.frombuffer(inner["hash_offsets_mod"], dtype="<i8").astype(
            np.int64
        )
        samples_seen = int(inner["samples_seen"])
        samples_in_window = int(inner["samples_in_window"])
        completed_windows = int(inner["completed_windows"])
        if (
            deltamax.size != self.k
            or not np.isfinite(deltamax).all()
            or (deltamax <= 0.0).any()
            or chain_dims.size != self.n_chains * self.depth
            or (chain_dims < 0).any()
            or (chain_dims >= self.k).any()
            or shift.size != self.n_chains * self.k
            or not np.isfinite(shift).all()
            or hash_coeffs_mod.size != self.n_hashes * self.k
            or (hash_coeffs_mod < 0).any()
            or (hash_coeffs_mod >= self.sketch_width).any()
            or hash_offsets_mod.size != self.n_chains * self.depth * self.n_hashes
            or (hash_offsets_mod < 0).any()
            or (hash_offsets_mod >= self.sketch_width).any()
            or not 0 <= samples_in_window < self.window_size
        ):
            raise ValueError("Invalid forest state: initialized parameters mismatch")
        chain_dims_2d = chain_dims.reshape(self.n_chains, self.depth)
        shift_2d = shift.reshape(self.n_chains, self.k)
        hash_coeffs_2d = hash_coeffs_mod.reshape(self.n_hashes, self.k)
        hash_offsets_3d = hash_offsets_mod.reshape(
            self.n_chains, self.depth, self.n_hashes
        )
        levels = self._chain_levels(
            chain_dims_2d, shift_2d, deltamax, hash_coeffs_2d, hash_offsets_3d
        )
        cms_current = self._sketch()
        cms_reference = self._sketch()
        if (
            inner["current_points"] is not None
            and inner["reference_points"] is not None
        ):
            cur_vals = np.frombuffer(inner["current_points"], dtype="<f8")
            ref_vals = np.frombuffer(inner["reference_points"], dtype="<f8")
            expected_ref = self.window_size * self.k if completed_windows > 0 else 0
            if (
                cur_vals.size != samples_in_window * self.k
                or ref_vals.size != expected_ref
                or not np.isfinite(cur_vals).all()
                or not np.isfinite(ref_vals).all()
            ):
                raise ValueError("Invalid forest state: window points mismatch")
            keeps = self.window_size * self.k * 8 <= cms_current.nbytes
            cur_pts = np.zeros((self.window_size, self.k)) if keeps else None
            ref_pts = np.zeros((self.window_size, self.k)) if keeps else None
            cur_rows = cur_vals.reshape(samples_in_window, self.k).astype(np.float64)
            ref_rows = (
                ref_vals.reshape(self.window_size, self.k).astype(np.float64)
                if completed_windows > 0
                else np.empty((0, self.k))
            )
            if cur_pts is not None and ref_pts is not None:
                cur_pts[:samples_in_window] = cur_rows
                if completed_windows > 0:
                    ref_pts[:] = ref_rows
            restored = _XStreamState(
                deltamax=deltamax,
                chain_dims=chain_dims_2d,
                shift=shift_2d,
                cms_current=cms_current,
                cms_reference=cms_reference,
                hash_coeffs_mod=hash_coeffs_2d,
                hash_offsets_mod=hash_offsets_3d,
                levels=levels,
                current_points=cur_pts,
                reference_points=ref_pts,
                samples_seen=samples_seen,
                samples_in_window=samples_in_window,
                completed_windows=completed_windows,
            )
            for sketch, rows in (
                (restored.cms_current, cur_rows),
                (restored.cms_reference, ref_rows),
            ):
                flat = sketch.reshape(-1)
                for point in rows:
                    flat[self._sketch_cells(restored, point)] += 1
            restored.last_cells = None
            return restored
        if inner["cms_current"] is not None and inner["cms_reference"] is not None:
            cc = np.frombuffer(inner["cms_current"], dtype="<i8")
            cr = np.frombuffer(inner["cms_reference"], dtype="<i8")
            if (
                cc.size != cms_current.size
                or cr.size != cms_reference.size
                or (cc < 0).any()
                or (cc > self.window_size).any()
                or (cr < 0).any()
                or (cr > self.window_size).any()
            ):
                raise ValueError("Invalid forest state: invalid sketch counters")
            dtype = _counter_dtype(self.window_size)
            return _XStreamState(
                deltamax=deltamax,
                chain_dims=chain_dims_2d,
                shift=shift_2d,
                cms_current=cc.astype(dtype).reshape(cms_current.shape),
                cms_reference=cr.astype(dtype).reshape(cms_reference.shape),
                hash_coeffs_mod=hash_coeffs_2d,
                hash_offsets_mod=hash_offsets_3d,
                levels=levels,
                current_points=None,
                reference_points=None,
                samples_seen=samples_seen,
                samples_in_window=samples_in_window,
                completed_windows=completed_windows,
            )
        raise ValueError("Invalid forest state: lacks both window points and sketches")

    def _sketch(self) -> np.ndarray:
        """Empty counters for one window."""
        return np.zeros(
            (self.n_chains, self.depth, self.n_hashes, self.sketch_width),
            dtype=_counter_dtype(self.window_size),
        )

    @staticmethod
    def _validate_input(x: dict[str, float]) -> None:
        if not x:
            raise ValidationError("Input dictionary cannot be empty")
        for key, value in x.items():
            if not isinstance(key, str):
                raise ValidationError("All feature keys must be strings")
            coerce_event_number(value, label=f"Feature '{key}'")

    @staticmethod
    def _validate_items(x: dict[str, float]) -> list[tuple[str, float]]:
        if type(x) is dict and x:
            items = list(x.items())
            for key, value in items:
                if (
                    type(key) is not str
                    or type(value) is not float
                    or not math.isfinite(value)
                ):
                    break
            else:
                return items
        if not x:
            raise ValidationError("Input dictionary cannot be empty")
        items = []
        for key, value in x.items():
            if not isinstance(key, str):
                raise ValidationError("All feature keys must be strings")
            items.append((key, coerce_event_number(value, label=f"Feature '{key}'")))
        return items

    def _feature_seed(self, feature: str) -> int:
        seed_prefix = "none" if self.seed is None else str(self.seed)
        payload = f"{seed_prefix}|{feature}".encode()
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False)

    def _feature_projection(self, feature: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._feature_cache.get(feature)
        if cached is not None:
            self._feature_cache.move_to_end(feature)
            return cached

        nnz = max(1, int(round(self.k * self.density)))
        local_rng = Rng(self._feature_seed(feature))
        indices = local_rng.choice(self.k, size=nnz, replace=False).astype(np.int32)
        signs = local_rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64),
            size=nnz,
            replace=True,
        )
        mapping = (indices, signs)
        self._feature_cache[feature] = mapping
        if (
            self.max_feature_cache_size is not None
            and len(self._feature_cache) > self.max_feature_cache_size
        ):
            self._feature_cache.popitem(last=False)
        return mapping

    def _project_one(self, x: dict[str, float]) -> np.ndarray:
        projections = [self._feature_projection(feature) for feature in x]
        indices = np.concatenate([indices for indices, _ in projections])
        signs = np.concatenate([signs for _, signs in projections])
        values = np.array([float(value) for value in x.values()])
        # Every feature updates the same number of coordinates, and bincount
        # adds the weights in order, as adding each feature's terms in turn does.
        weights = np.repeat(values, len(projections[0][0])) * signs
        projected = np.bincount(indices, weights=weights, minlength=self.k)
        if not np.all(np.isfinite(projected)):
            raise OverflowError("Projected feature sum overflowed")
        return projected

    def _create_state(
        self, projected: tuple[np.ndarray, ...] | None = None
    ) -> _XStreamState:
        rows = self._init_buffer if projected is None else projected
        stacked = np.vstack(rows)
        deltamax = np.ptp(stacked, axis=0) / 2.0
        deltamax[deltamax <= 0.0] = 1.0

        chain_dims = self.rng.integers(
            0,
            self.k,
            size=(self.n_chains, self.depth),
            dtype=np.int32,
        )
        shift = (
            self.rng.uniform(low=0.0, high=1.0, size=(self.n_chains, self.k)) * deltamax
        )
        cms_current = self._sketch()
        keeps_points = self.window_size * self.k * 8 <= cms_current.nbytes
        hash_coeffs = self.rng.integers(
            1,
            np.iinfo(np.int32).max,
            size=(self.n_hashes, self.k),
            dtype=np.int64,
        )
        hash_offsets = self.rng.integers(
            0,
            np.iinfo(np.int32).max,
            size=(self.n_chains, self.depth, self.n_hashes),
            dtype=np.int64,
        )
        hash_coeffs_mod = hash_coeffs % self.sketch_width
        hash_offsets_mod = hash_offsets % self.sketch_width
        return _XStreamState(
            deltamax=deltamax,
            chain_dims=chain_dims,
            shift=shift,
            cms_current=cms_current,
            cms_reference=np.zeros_like(cms_current),
            hash_coeffs_mod=hash_coeffs_mod,
            hash_offsets_mod=hash_offsets_mod,
            levels=self._chain_levels(
                chain_dims, shift, deltamax, hash_coeffs_mod, hash_offsets_mod
            ),
            current_points=(
                np.zeros((self.window_size, self.k)) if keeps_points else None
            ),
            reference_points=(
                np.zeros((self.window_size, self.k)) if keeps_points else None
            ),
        )

    def _chain_levels(
        self,
        chain_dims: np.ndarray,
        shift: np.ndarray,
        deltamax: np.ndarray,
        hash_coeffs_mod: np.ndarray,
        hash_offsets_mod: np.ndarray,
    ) -> _ChainLevels:
        n_chains, depth = chain_dims.shape
        n_splits = n_chains * depth
        previous = np.full(n_splits, n_splits, dtype=np.intp)
        revisits: list[tuple[list[int], list[int]]] = []
        for chain in range(n_chains):
            last_split: dict[int, int] = {}
            visits: dict[int, int] = {}
            for level, dim in enumerate(chain_dims[chain].tolist()):
                split = level * n_chains + chain
                count = visits.get(dim, 0)
                if count:
                    previous[split] = last_split[dim]
                    if len(revisits) < count:
                        revisits.append(([], []))
                    revisits[count - 1][0].append(split)
                    revisits[count - 1][1].append(last_split[dim])
                visits[dim] = count + 1
                last_split[dim] = split

        dims = chain_dims.T.ravel()
        level_shift = shift[np.tile(np.arange(n_chains), depth), dims]
        level_deltamax = deltamax[dims]
        width = self.sketch_width
        # Unreduced terms lie within (-2 * width**2, 2 * width**2).
        reduce_terms = 2 * depth * width * width + width > np.iinfo(np.int64).max
        fits_int32 = 2 * depth * width * width + width <= np.iinfo(np.int32).max
        hash_dtype = np.int32 if fits_int32 else np.int64
        rows = np.arange(n_splits * self.n_hashes, dtype=np.intp) * width
        level_offsets = np.arange(1.0, depth + 1.0).reshape(-1, 1)
        chain_scores = None
        if depth * (self.window_size + 1) <= _MAX_SCORE_TABLE:
            counts = np.arange(self.window_size + 1)
            level_scores = np.log2(1.0 + np.broadcast_to(counts, (depth, counts.size)))
            chain_scores = _chain_scores(level_scores + level_offsets)
        return _ChainLevels(
            dims=dims,
            shift=level_shift,
            deltamax=level_deltamax,
            scaled_shift=level_shift / level_deltamax,
            revisits=[
                (np.array(splits, dtype=np.intp), np.array(earlier, dtype=np.intp))
                for splits, earlier in revisits
            ],
            previous=previous,
            hash_coeffs=hash_coeffs_mod[:, dims].astype(hash_dtype),
            reduce_terms=reduce_terms,
            hash_dtype=hash_dtype,
            hash_offsets=np.ascontiguousarray(
                hash_offsets_mod.transpose(2, 1, 0), dtype=hash_dtype
            ),
            row_starts=np.ascontiguousarray(
                rows.reshape(n_chains, depth, self.n_hashes).transpose(2, 1, 0)
            ),
            width_mask=width - 1 if width & (width - 1) == 0 else None,
            level_offsets=level_offsets,
            chain_scores=chain_scores,
            chains=np.arange(n_chains),
        )

    def _initialize_model(self, candidate: np.ndarray | None = None) -> None:
        if candidate is None:
            if len(self._init_buffer) < self.warm_up:
                return
            projected = tuple(self._init_buffer)
        else:
            if len(self._init_buffer) < self.warm_up - 1:
                self._init_buffer.append(candidate)
                return
            start = 1 if len(self._init_buffer) == self.warm_up else 0
            projected = (*tuple(self._init_buffer)[start:], candidate)
        saved_rng = self.rng.state
        try:
            state = self._create_state(projected)
            for point in projected:
                self._learn_projected(state, point)
        except BaseException:
            self.rng.state = saved_rng
            raise
        self._state = state
        self._init_buffer.clear()

    def _sketch_cells(self, state: _XStreamState, y: np.ndarray) -> np.ndarray:
        """Return the flat sketch index of every counter that ``y`` reaches.

        All chains descend together. The result is shaped
        ``(n_hashes, depth, n_chains)``.
        """
        point = y.tobytes()
        if state.last_cells is not None and point == state.last_point:
            return state.last_cells
        levels = state.levels
        width = self.sketch_width
        z = (y[levels.dims] + levels.shift) / levels.deltamax
        for splits, previous in levels.revisits:
            z[splits] = 2.0 * z[previous] - levels.scaled_shift[splits]
        bins = np.floor(z)
        finite = np.isfinite(bins)
        if not finite.all():
            # Raise what converting a chain's first such bin to int raises.
            by_chain = bins.reshape(self.depth, -1).T
            int(by_chain[~finite.reshape(self.depth, -1).T][0])
        # The hashes are linear modulo the width, so each bin only matters
        # modulo the width. ``fmod`` of an integral float is exact.
        bins_mod = np.zeros(bins.size + 1, dtype=levels.hash_dtype)
        bins_mod[:-1] = np.fmod(bins, width)
        steps = bins_mod[:-1] - bins_mod[levels.previous]
        if levels.reduce_terms:
            steps %= width
            terms = steps * levels.hash_coeffs % width
        else:
            terms = steps * levels.hash_coeffs
        dots = np.cumsum(
            terms.reshape(levels.hash_offsets.shape), axis=1, dtype=levels.hash_dtype
        )
        dots += levels.hash_offsets
        if levels.width_mask is None:
            dots %= width
        else:
            dots &= levels.width_mask
        cells: np.ndarray = levels.row_starts + dots
        state.last_point = point
        state.last_cells = cells
        return cells

    def _learn_projected(self, state: _XStreamState, y: np.ndarray) -> None:
        state.cms_current.reshape(-1)[self._sketch_cells(state, y)] += 1
        if state.current_points is not None:
            state.current_points[state.samples_in_window] = y
        state.samples_seen += 1
        state.samples_in_window += 1
        if state.samples_in_window >= self.window_size:
            state.cms_reference, state.cms_current = (
                state.cms_current,
                state.cms_reference,
            )
            state.reference_points, state.current_points = (
                state.current_points,
                state.reference_points,
            )
            state.cms_current.fill(0)
            state.samples_in_window = 0
            state.completed_windows += 1

    @property
    def readiness(self) -> Readiness:
        """Ready once a complete reference window exists."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        state = self._state
        if state is None:
            return Readiness(
                False, len(self._init_buffer), max(self.warm_up, self.window_size)
            )
        return Readiness(
            state.reference_ready,
            state.samples_seen,
            max(self.warm_up, self.window_size),
        )

    def learn_one(self, x: dict[str, float]) -> None:
        """Update model state with one sample."""
        if self._rust is not None:
            self._rust.learn_items(self._validate_items(x))
            return
        self._validate_input(x)
        y = self._project_one(x)
        state = self._state
        if state is None:
            self._initialize_model(y)
            return
        self._learn_projected(state, y)

    def _score_projected(self, state: _XStreamState, y: np.ndarray) -> float:
        levels = state.levels
        counts = state.cms_reference.reshape(-1)[self._sketch_cells(state, y)]
        minimum = counts.min(axis=0)
        level_scores = np.log2(1.0 + minimum) + levels.level_offsets
        if levels.chain_scores is None:
            chain_scores = _chain_scores(level_scores.min(axis=0))
        else:
            best = level_scores.argmin(axis=0)
            chain_scores = levels.chain_scores[best, minimum[best, levels.chains]]
        # Sum left to right so the Rust port adds in the same order.
        total = 0.0
        for value in chain_scores.tolist():
            total += value
        score = total / len(chain_scores)
        return min(max(score, 0.0), 1.0)

    def score_one(self, x: dict[str, float]) -> float:
        """Return an anomaly score in ``[0, 1]`` without learning."""
        if self._rust is not None:
            return float(self._rust.score_items(self._validate_items(x)))
        self._validate_input(x)
        state = self._state
        if state is None or not state.reference_ready:
            return 0.0
        return self._score_projected(state, self._project_one(x))


# The most entries of a precomputed chain-score table.
_MAX_SCORE_TABLE = 1 << 16


def _chain_scores(best: np.ndarray) -> np.ndarray:
    """``2 ** (1 - best)`` elementwise, with Python's power.

    NumPy's vectorized power can differ from Python's in the last bit.
    """
    return np.array([2.0 ** (1.0 - value) for value in best.ravel().tolist()]).reshape(
        best.shape
    )


def _counter_dtype(window_size: int) -> type[np.signedinteger[Any]]:
    """The smallest counter that holds a full window.

    A bucket can receive every observation in a window, and every learned
    point updates counters spread across both sketches.
    """
    for dtype in (np.int8, np.int16, np.int32):
        if window_size <= np.iinfo(dtype).max:
            return dtype
    return np.int64
