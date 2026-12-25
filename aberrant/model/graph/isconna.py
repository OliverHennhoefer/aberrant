"""ISCONNA detector for online anomaly detection in dynamic edge streams."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import coerce_integer_count
from aberrant.base.readiness import Readiness
from aberrant.model.graph._base import EdgeModel

# Width and gap occurrence counters stop growing at the signed int64 maximum.
_COUNTER_LIMIT = int(np.iinfo(np.int64).max) - 1
_LOG_FLOAT_MAX = math.log(sys.float_info.max)

# Packed cells in the same order as Rust's Cell::encode.
_CELL_FIELDS = [
    ("busy_current", "u1"),
    ("busy_previous", "u1"),
    ("width_time", "<i8"),
    ("gap_time", "<i8"),
    ("frequency_current", "<f8"),
    ("frequency_accumulated", "<f8"),
    ("width_current", "<f8"),
    ("width_accumulated", "<f8"),
    ("gap_current", "<f8"),
    ("gap_accumulated", "<f8"),
]
_CELL_DTYPE = np.dtype(_CELL_FIELDS)


def _weighted_product(terms: tuple[tuple[float, float], ...]) -> float:
    """Return the product of ``value**exponent``, saturating at the float maximum.

    Values are non-negative and exponents finite and non-negative. Products
    beyond the float range are recomputed in log space, so an overflowing
    component reads as the largest score instead of an error or NaN, and a
    zero component still zeroes the product.
    """
    try:
        product = 1.0
        for value, exponent in terms:
            product *= value**exponent
        if math.isfinite(product):
            return product
    except OverflowError:
        pass
    log_product = 0.0
    for value, exponent in terms:
        if exponent == 0.0:
            continue
        if value == 0.0:
            return 0.0
        log_product += exponent * math.log(value)
    if log_product >= _LOG_FLOAT_MAX:
        return sys.float_info.max
    return math.exp(log_product)


@dataclass
class _CMSGroup:
    """The frequency, width, and gap sketches used by the author implementation."""

    busy_current: np.ndarray
    busy_previous: np.ndarray
    width_time: np.ndarray
    gap_time: np.ndarray
    frequency_current: np.ndarray
    frequency_accumulated: np.ndarray
    width_current: np.ndarray
    width_accumulated: np.ndarray
    gap_current: np.ndarray
    gap_accumulated: np.ndarray

    @classmethod
    def create(cls, rows: int, cols: int) -> _CMSGroup:
        shape = (rows, cols)
        return cls(
            busy_current=np.zeros(shape, dtype=np.bool_),
            busy_previous=np.zeros(shape, dtype=np.bool_),
            width_time=np.ones(shape, dtype=np.int64),
            gap_time=np.ones(shape, dtype=np.int64),
            frequency_current=np.zeros(shape, dtype=np.float64),
            frequency_accumulated=np.zeros(shape, dtype=np.float64),
            width_current=np.zeros(shape, dtype=np.float64),
            width_accumulated=np.zeros(shape, dtype=np.float64),
            gap_current=np.zeros(shape, dtype=np.float64),
            gap_accumulated=np.zeros(shape, dtype=np.float64),
        )

    def cells(self, indices: list[int]) -> list[_Cell]:
        """Copy the queried cell of every row as plain Python numbers."""
        return [_Cell(self, row, column) for row, column in enumerate(indices)]


class _Cell:
    """
    One sketch cell as plain Python numbers.

    A query touches one cell per sketch row, so its transitions run on plain
    numbers, which round exactly like the arrays they are read from.
    """

    __slots__ = (
        "busy_current",
        "busy_previous",
        "frequency_accumulated",
        "frequency_current",
        "gap_accumulated",
        "gap_current",
        "gap_time",
        "width_accumulated",
        "width_current",
        "width_time",
    )

    def __init__(self, group: _CMSGroup, row: int, column: int) -> None:
        self.busy_current: bool = group.busy_current.item(row, column)
        self.busy_previous: bool = group.busy_previous.item(row, column)
        self.width_time: int = group.width_time.item(row, column)
        self.gap_time: int = group.gap_time.item(row, column)
        self.frequency_current: float = group.frequency_current.item(row, column)
        self.frequency_accumulated: float = group.frequency_accumulated.item(
            row, column
        )
        self.width_current: float = group.width_current.item(row, column)
        self.width_accumulated: float = group.width_accumulated.item(row, column)
        self.gap_current: float = group.gap_current.item(row, column)
        self.gap_accumulated: float = group.gap_accumulated.item(row, column)

    def roll_over(self, decay: float) -> None:
        """Move the cell to a new time bucket, as ``ISCONNA._reset_group`` does."""
        self.frequency_current *= decay
        if not self.busy_current:
            if self.busy_previous:
                self.gap_accumulated += self.gap_current
                self.gap_current *= decay
                self.gap_time = min(self.gap_time, _COUNTER_LIMIT) + 1
            self.gap_current += 1.0
        self.busy_previous = self.busy_current
        self.busy_current = False

    def observe(self, decay: float) -> None:
        """Count one occurrence of the cell's pattern in the current bucket."""
        self.frequency_current += 1.0
        self.frequency_accumulated += 1.0
        if not self.busy_current:
            if not self.busy_previous:
                self.width_accumulated += self.width_current
                self.width_current *= decay
                self.width_time = min(self.width_time, _COUNTER_LIMIT) + 1
            self.width_current += 1.0
        self.busy_current = True


class ISCONNA(EdgeModel):
    """
    ISCONNA frequency-and-pattern detector for dynamic graph edge streams.

    This implementation follows the authors' ``ACore``, ``EdgeOnlyCore``, and
    ``EdgeNodeCore`` implementations. Each sketch tracks three signals:

    - frequency within the current timestamp against accumulated frequency,
    - width of consecutive timestamps in which an edge or node is present,
    - gap length of consecutive timestamps in which it is absent.

    Their G-test scores are combined as
    ``frequency**alpha * width**beta * gap**gamma``. With
    ``include_endpoints=True``, the maximum edge/source/destination score is
    used for each component, matching ``EdgeNodeCore``.

    ``score_one`` previews the candidate-inclusive author update without
    mutating state. Calling ``score_one(x)`` followed by ``learn_one(x)``
    therefore produces the same score as the authors' combined update-and-score
    call while preserving the library's score-before-learn convention.

    Notes:
    - Source and destination identifiers must be integer-like numbers.
    - Scores are continuous and non-negative. A score beyond the float range
      saturates at the largest float.
    - State is bounded by a fixed sketch size.
    - Width and gap occurrence counters saturate at the signed int64 maximum.

    Args:
        source_key: Input field containing the integer-like source identifier.
        destination_key: Input field containing the integer-like destination
            identifier.
        time_key: Input field containing a non-decreasing integer-like time
            bucket. ``None`` assigns a new one-based bucket to every learned
            arrival.
        n_hashes: Number of independently hashed rows in each sketch.
        sketch_width: Number of counters per sketch row.
        time_decay_factor: Factor in ``(0, 1]`` applied to current pattern
            counts during bucket transitions.
        alpha: Non-negative exponent of the frequency G-test component.
        beta: Non-negative exponent of the consecutive-width G-test component.
        gamma: Non-negative exponent of the absence-gap G-test component.
        include_endpoints: Combine edge, source, and destination components by
            component-wise maxima. ``False`` scores only edge patterns.
        warm_up: Number of learned edges before scoring begins.
        seed: Seed for model-local sketch hash generation.
        backend: ``"auto"`` uses Rust when the matching ``aberrant-rs`` is
            installed and Python otherwise. ``"python"`` always uses Python.
            ``"rust"`` requires ``aberrant[rust]`` and raises ``ImportError``
            if it is unavailable.

    References:
        Liu, R., Bhatia, S., & Hooi, B. (2021). Isconna: Streaming Anomaly
        Detection with Frequency and Patterns.
        https://arxiv.org/abs/2104.01632
        Original implementation: https://github.com/liurui39660/Isconna
    """

    def __init__(
        self,
        *,
        source_key: str = "src",
        destination_key: str = "dst",
        time_key: str | None = "t",
        n_hashes: int = 2,
        sketch_width: int = 3000,
        time_decay_factor: float = 0.7,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.5,
        include_endpoints: bool = True,
        warm_up: int = 0,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        n_hashes = coerce_integer_count(n_hashes, label="n_hashes", minimum=1)
        sketch_width = coerce_integer_count(
            sketch_width, label="sketch_width", minimum=1
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=0)
        if alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative")

        self.source_key = source_key
        self.destination_key = destination_key
        self.time_key = time_key
        self.n_hashes = n_hashes
        self.sketch_width = sketch_width
        self.time_decay_factor = time_decay_factor
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.include_endpoints = include_endpoints
        self.warm_up = warm_up
        self.seed = seed
        self.backend = backend

        self._reset_state(seed)

    def _init_sketches(self, rng: Rng, rust: ModuleType | None) -> None:
        if rust is not None:
            self._rust = rust.ISCONNA(
                n_hashes=self.n_hashes,
                sketch_width=self.sketch_width,
                time_decay_factor=self.time_decay_factor,
                include_endpoints=bool(self.include_endpoints),
                seed=rng.key[0],
            )
            return
        max_uint32 = np.iinfo(np.uint32).max
        self._hash_multipliers = rng.integers(
            1,
            max_uint32,
            size=self.n_hashes,
            dtype=np.uint64,
        )
        self._hash_offsets = rng.integers(
            0,
            max_uint32,
            size=self.n_hashes,
            dtype=np.uint64,
        )
        self._hash_parameters = list(
            zip(
                self._hash_multipliers.tolist(),
                self._hash_offsets.tolist(),
                strict=True,
            )
        )

        self._edge = _CMSGroup.create(self.n_hashes, self.sketch_width)
        self._source = (
            _CMSGroup.create(self.n_hashes, self.sketch_width)
            if self.include_endpoints
            else None
        )
        self._destination = (
            _CMSGroup.create(self.n_hashes, self.sketch_width)
            if self.include_endpoints
            else None
        )

    def _groups(self) -> tuple[_CMSGroup, ...]:
        if self._source is not None and self._destination is not None:
            return self._edge, self._source, self._destination
        return (self._edge,)

    def _export_python(self) -> dict[str, Any]:
        groups = self._groups()
        cells = np.empty(
            (len(groups), self.n_hashes, self.sketch_width), dtype=_CELL_DTYPE
        )
        for i, group in enumerate(groups):
            for name, _ in _CELL_FIELDS:
                cells[name][i] = getattr(group, name)
        return {"cells": cells.tobytes()}

    def _import_python(self, state: dict[str, Any]) -> None:
        groups = self._groups()
        cells = np.frombuffer(state["cells"], dtype=_CELL_DTYPE).reshape(
            len(groups), self.n_hashes, self.sketch_width
        )
        for name, dtype in _CELL_FIELDS:
            values = cells[name]
            if (
                (dtype == "u1" and np.any(values > 1))
                or (dtype == "<i8" and np.any(values < 1))
                or (
                    dtype == "<f8"
                    and (np.any(values < 0) or not np.isfinite(values).all())
                )
            ):
                raise ValueError("Invalid ISCONNA state: invalid cell")
        for i, group in enumerate(groups):
            for name, _ in _CELL_FIELDS:
                getattr(group, name)[:] = cells[name][i]

    def _indices(self, a: int, b: int) -> list[int]:
        # The upstream implementation uses ((a + 347*b) * p + q) % cols.
        combined = int(a) + 347 * int(b)
        width = self.sketch_width
        return [
            (combined * multiplier + offset) % width
            for multiplier, offset in self._hash_parameters
        ]

    @staticmethod
    def _g_test(current: float, accumulated: float, time: int) -> float:
        """Return the G-test statistic used by the original implementation."""
        if current == 0.0 or accumulated == 0.0 or time <= 1:
            return 0.0
        if time > 1e150:
            # Work in log space so a large elapsed-time ratio cannot overflow.
            log_ratio = math.log(current) + math.log(time - 1) - math.log(accumulated)
            return 2.0 * current * abs(log_ratio)
        return 2.0 * current * abs(math.log(current * float(time - 1) / accumulated))

    def _reset_group(self, group: _CMSGroup) -> None:
        group.frequency_current *= self.time_decay_factor

        absent = ~group.busy_current
        gap_continues = absent & group.busy_previous
        group.gap_accumulated[gap_continues] += group.gap_current[gap_continues]
        group.gap_current[gap_continues] *= self.time_decay_factor
        group.gap_time[gap_continues] = (
            np.minimum(group.gap_time[gap_continues], _COUNTER_LIMIT) + 1
        )
        group.gap_current[absent] += 1.0

        group.busy_previous[:] = group.busy_current
        group.busy_current.fill(False)

    def _rollover_sketches(self) -> None:
        self._reset_group(self._edge)
        if self._source is not None and self._destination is not None:
            self._reset_group(self._source)
            self._reset_group(self._destination)

    def _preview_group(
        self,
        group: _CMSGroup,
        indices: list[int],
        *,
        rollover: bool,
        time_index: int,
    ) -> tuple[float, float, float]:
        decay = self.time_decay_factor
        cells = group.cells(indices)
        for cell in cells:
            if rollover:
                cell.roll_over(decay)
            cell.observe(decay)
        return self._group_scores(cells, time_index)

    def _group_scores(
        self, cells: list[_Cell], time_index: int
    ) -> tuple[float, float, float]:
        # min with a key returns the first minimal cell, as np.argmin does.
        width_cell = min(cells, key=lambda cell: cell.width_time)
        gap_cell = min(cells, key=lambda cell: cell.gap_time)
        return (
            self._g_test(
                min(cell.frequency_current for cell in cells),
                min(cell.frequency_accumulated for cell in cells),
                time_index,
            ),
            self._g_test(
                width_cell.width_current,
                width_cell.width_accumulated,
                width_cell.width_time,
            ),
            self._g_test(
                gap_cell.gap_current,
                gap_cell.gap_accumulated,
                gap_cell.gap_time,
            ),
        )

    def _update_group(self, group: _CMSGroup, indices: list[int]) -> None:
        decay = self.time_decay_factor
        freq_cur = group.frequency_current
        freq_acc = group.frequency_accumulated
        busy_cur = group.busy_current
        busy_prev = group.busy_previous
        width_cur = group.width_current
        width_acc = group.width_accumulated
        width_time = group.width_time
        for row, column in enumerate(indices):
            freq_cur[row, column] = freq_cur.item(row, column) + 1.0
            freq_acc[row, column] = freq_acc.item(row, column) + 1.0
            if not busy_cur.item(row, column):
                w_cur = width_cur.item(row, column)
                if not busy_prev.item(row, column):
                    width_acc[row, column] = width_acc.item(row, column) + w_cur
                    w_cur *= decay
                    width_time[row, column] = (
                        min(width_time.item(row, column), _COUNTER_LIMIT) + 1
                    )
                width_cur[row, column] = w_cur + 1.0
                busy_cur[row, column] = True

    def _component_scores(
        self, bucket: int, src: int, dst: int
    ) -> tuple[float, float, float]:
        rollover = self._rollover(bucket)
        time_index = self._time_index(bucket)
        if self._rust is not None:
            # Reduce before crossing the boundary. This preserves Python's
            # modulo semantics for negative IDs and arbitrarily large ints.
            elapsed = time_index - 1
            large = time_index > 1e150
            frequency, width, gap = self._rust.components(
                src % self.sketch_width,
                dst % self.sketch_width,
                rollover,
                math.inf if large else elapsed,
                math.log(elapsed) if large else None,
            )
            return frequency, width, gap
        scores = [
            self._preview_group(
                self._edge,
                self._indices(src, dst),
                rollover=rollover,
                time_index=time_index,
            )
        ]
        if self._source is not None and self._destination is not None:
            scores.append(
                self._preview_group(
                    self._source,
                    self._indices(src, 0),
                    rollover=rollover,
                    time_index=time_index,
                )
            )
            scores.append(
                self._preview_group(
                    self._destination,
                    self._indices(dst, 0),
                    rollover=rollover,
                    time_index=time_index,
                )
            )

        # Each component is the maximum over the edge and its endpoints.
        frequency, width, gap = (
            max(component) for component in zip(*scores, strict=True)
        )
        return frequency, width, gap

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` edges have been learned."""
        return Readiness.after(self._samples_seen, self.warm_up)

    def _learn_edge(self, src: int, dst: int, rollover: bool) -> None:
        if self._rust is not None:
            self._rust.learn_edge(
                src % self.sketch_width, dst % self.sketch_width, rollover
            )
            return
        if rollover:
            self._rollover_sketches()

        self._update_group(self._edge, self._indices(src, dst))
        if self._source is not None and self._destination is not None:
            self._update_group(self._source, self._indices(src, 0))
            self._update_group(self._destination, self._indices(dst, 0))

    def score_one(self, x: dict[str, float]) -> float:
        """Compute the candidate-inclusive anomaly score without mutating state."""
        event = self._boundary.preview(x)
        bucket, src, dst = event.bucket, event.source, event.destination
        if self._samples_seen < self.warm_up:
            return 0.0

        frequency, width, gap = self._component_scores(bucket, src, dst)
        score = _weighted_product(
            (
                (float(frequency), self.alpha),
                (float(width), self.beta),
                (float(gap), self.gamma),
            )
        )
        return score
