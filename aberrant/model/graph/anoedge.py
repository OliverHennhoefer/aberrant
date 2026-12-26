"""AnoEdge-L detector for online anomaly detection in dynamic edge streams."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import coerce_integer_count
from aberrant.base.readiness import Readiness
from aberrant.model.graph._base import EdgeModel

_MatrixValue = Callable[[int, int], float]


class _DenseSubmatrix:
    """Local dense-submatrix state ported from the authors' ``Submatrix``."""

    def __init__(self, row: int, col: int, value: float = 0.0) -> None:
        self.total = float(value)
        self.row_sums = {row: float(value)}
        self.col_sums = {col: float(value)}

    def copy(self) -> _DenseSubmatrix:
        """Return an independent copy for non-mutating score previews."""
        result = object.__new__(_DenseSubmatrix)
        result.total = self.total
        result.row_sums = self.row_sums.copy()
        result.col_sums = self.col_sums.copy()
        return result

    @property
    def density(self) -> float:
        """Return sum divided by the geometric mean of selected dimensions."""
        return self.total / math.sqrt(len(self.row_sums) * len(self.col_sums))

    def decay(self, factor: float) -> None:
        """Decay the submatrix statistics in place."""
        self.total *= factor
        for row in self.row_sums:
            self.row_sums[row] *= factor
        for col in self.col_sums:
            self.col_sums[col] *= factor

    def _add_row(self, row: int, value: float, matrix: _MatrixValue) -> None:
        self.row_sums[row] = value
        for col in self.col_sums:
            self.col_sums[col] += matrix(row, col)

    def _add_col(self, col: int, value: float, matrix: _MatrixValue) -> None:
        self.col_sums[col] = value
        for row in self.row_sums:
            self.row_sums[row] += matrix(row, col)

    def _del_row(self, row: int, matrix: _MatrixValue) -> None:
        del self.row_sums[row]
        for col in self.col_sums:
            self.col_sums[col] -= matrix(row, col)

    def _del_col(self, col: int, matrix: _MatrixValue) -> None:
        del self.col_sums[col]
        for row in self.row_sums:
            self.row_sums[row] -= matrix(row, col)

    def check_and_add(self, row: int, col: int, matrix: _MatrixValue) -> bool:
        """Add candidate dimensions only when they increase density."""
        row_present = row in self.row_sums
        col_present = col in self.col_sums

        if row_present and col_present:
            self.total += 1.0
            self.row_sums[row] += 1.0
            self.col_sums[col] += 1.0
            return False

        row_sum = (
            0.0
            if row_present
            else sum(matrix(row, selected_col) for selected_col in self.col_sums)
        )
        col_sum = (
            0.0
            if col_present
            else sum(matrix(selected_row, col) for selected_row in self.row_sums)
        )
        n_rows = len(self.row_sums) + int(not row_present)
        n_cols = len(self.col_sums) + int(not col_present)
        candidate_total = self.total + row_sum + col_sum
        if not row_present and not col_present:
            candidate_total += matrix(row, col)

        candidate_density = candidate_total / math.sqrt(n_rows * n_cols)
        if self.density >= candidate_density:
            return False

        if not row_present and not col_present:
            self._add_row(row, row_sum, matrix)
            self._add_col(col, col_sum + matrix(row, col), matrix)
        elif not row_present:
            self._add_row(row, row_sum, matrix)
        elif not col_present:
            self._add_col(col, col_sum, matrix)
        self.total = candidate_total
        return True

    def check_and_delete(self, matrix: _MatrixValue) -> bool:
        """Delete the weakest row or column when doing so increases density."""
        min_row: tuple[int, float] | None = None
        if len(self.row_sums) > 1:
            min_row = min(self.row_sums.items(), key=lambda item: (item[1], item[0]))

        min_col: tuple[int, float] | None = None
        if len(self.col_sums) > 1:
            min_col = min(self.col_sums.items(), key=lambda item: (item[1], item[0]))

        row_density = 0.0
        if min_row is not None:
            row_density = (self.total - min_row[1]) / math.sqrt(
                (len(self.row_sums) - 1) * len(self.col_sums)
            )

        col_density = 0.0
        if min_col is not None:
            col_density = (self.total - min_col[1]) / math.sqrt(
                len(self.row_sums) * (len(self.col_sums) - 1)
            )

        if self.density < row_density and col_density < row_density:
            if min_row is None:
                return False
            self._del_row(min_row[0], matrix)
            self.total -= min_row[1]
            return True
        if self.density < col_density and row_density < col_density:
            if min_col is None:
                return False
            self._del_col(min_col[0], matrix)
            self.total -= min_col[1]
            return True
        return False

    def likelihood(self, row: int, col: int, matrix: _MatrixValue) -> float:
        """Return the local edge likelihood used by AnoEdge-L."""
        score = sum(matrix(selected_row, col) for selected_row in self.row_sums)
        score += sum(matrix(row, selected_col) for selected_col in self.col_sums)
        count = len(self.row_sums) + len(self.col_sums)

        if row in self.row_sums and col in self.col_sums:
            score -= matrix(row, col)
            count -= 1
        return score / float(count)


class AnoEdgeL(EdgeModel):
    """
    AnoEdge-L local dense-submatrix detector for dynamic graph edge streams.

    Source and destination identifiers are hashed into higher-order count-min
    sketch matrices. For every sketch plane, one or more local dense
    submatrices are maintained with the authors' greedy add/delete updates. The
    edge score is the minimum across planes of the summed local-submatrix
    likelihoods.

    The authors' implementation inserts an edge before updating submatrices and
    scoring it. ``score_one`` reproduces that candidate-inclusive operation on
    copies of the small submatrix states, without mutating the sketch or
    advancing time. ``learn_one`` applies the same operation to learned state.

    Notes:
    - Source and destination identifiers must be integer-like numbers.
    - Scores are continuous and non-negative; denser anomalous edges score
      higher.
    - State is bounded by the configured higher-order sketch dimensions.

    Args:
        source_key: Input field containing the integer-like source identifier.
        destination_key: Input field containing the integer-like destination
            identifier.
        time_key: Input field containing a non-decreasing integer-like time
            bucket. ``None`` assigns a new one-based bucket to every learned
            arrival.
        sketch_rows: Row dimension of every higher-order sketch plane.
        sketch_cols: Column dimension of every higher-order sketch plane.
        n_hashes: Number of independently hashed sketch planes.
        n_dense_submatrices: Local dense submatrices maintained per plane. It
            cannot exceed either sketch dimension.
        time_decay_factor: Factor in ``(0, 1]`` applied to sketches and local
            submatrices when the time bucket advances.
        warm_up: Number of learned edges before scoring begins.
        seed: Seed for model-local sketch hash generation.
        backend: ``"auto"`` uses Rust when the matching ``aberrant-rs`` is
            installed and Python otherwise. ``"python"`` always uses Python.
            ``"rust"`` requires ``aberrant[rust]`` and raises ``ImportError``
            if it is unavailable.

    References:
        Bhatia, S., Wadhwa, M., Kawaguchi, K., Shah, N., Yu, P. S., &
        Hooi, B. (2023). Sketch-Based Anomaly Detection in Streaming Graphs.
        https://doi.org/10.1145/3580305.3599273
        Original implementation: https://github.com/Stream-AD/AnoGraph
    """

    def __init__(
        self,
        *,
        source_key: str = "src",
        destination_key: str = "dst",
        time_key: str | None = "t",
        sketch_rows: int = 256,
        sketch_cols: int = 256,
        n_hashes: int = 4,
        n_dense_submatrices: int = 1,
        time_decay_factor: float = 1.0,
        warm_up: int = 0,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        sketch_rows = coerce_integer_count(sketch_rows, label="sketch_rows", minimum=1)
        sketch_cols = coerce_integer_count(sketch_cols, label="sketch_cols", minimum=1)
        n_hashes = coerce_integer_count(n_hashes, label="n_hashes", minimum=1)
        n_dense_submatrices = coerce_integer_count(
            n_dense_submatrices, label="n_dense_submatrices", minimum=1
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=0)
        if n_dense_submatrices > min(sketch_rows, sketch_cols):
            raise ValueError(
                "n_dense_submatrices cannot exceed either sketch dimension"
            )

        self.source_key = source_key
        self.destination_key = destination_key
        self.time_key = time_key
        self.sketch_rows = sketch_rows
        self.sketch_cols = sketch_cols
        self.n_hashes = n_hashes
        self.n_dense_submatrices = n_dense_submatrices
        self.time_decay_factor = time_decay_factor
        self.warm_up = warm_up
        self.seed = seed
        self.backend = backend

        self._reset_state(seed)

    def _init_sketches(self, rng: Rng, rust: ModuleType | None) -> None:
        if rust is not None:
            self._rust = rust.AnoEdgeL(
                sketch_rows=self.sketch_rows,
                sketch_cols=self.sketch_cols,
                n_hashes=self.n_hashes,
                n_dense_submatrices=self.n_dense_submatrices,
                time_decay_factor=self.time_decay_factor,
                seed=rng.key[0],
            )
            return
        hash_modulus = max(self.sketch_rows, self.sketch_cols)
        self._hash_a = rng.integers(
            1,
            max(hash_modulus, 2),
            size=self.n_hashes,
            dtype=np.int64,
        )
        self._hash_b = rng.integers(
            0,
            hash_modulus,
            size=self.n_hashes,
            dtype=np.int64,
        )
        self._sketch = np.zeros(
            (self.n_hashes, self.sketch_rows, self.sketch_cols),
            dtype=np.float64,
        )
        self._dense_submatrices = [
            [_DenseSubmatrix(index, index) for index in range(self.n_dense_submatrices)]
            for _ in range(self.n_hashes)
        ]

    def _export_python(self) -> dict[str, Any]:
        return {
            "sketch": self._sketch.astype("<f8", copy=False).tobytes(),
            "submatrices": [
                (m.total, list(m.row_sums.items()), list(m.col_sums.items()))
                for plane in self._dense_submatrices
                for m in plane
            ],
        }

    @staticmethod
    def _restore_axis(entries: list[tuple[int, float]], size: int) -> dict[int, float]:
        axis = dict(entries)
        if (
            not axis
            or len(axis) != len(entries)
            or any(
                not 0 <= i < size or not math.isfinite(value) for i, value in entries
            )
        ):
            raise ValueError("Invalid AnoEdgeL state: inconsistent submatrix")
        return axis

    def _import_python(self, state: dict[str, Any]) -> None:
        sketch = np.frombuffer(state["sketch"], dtype="<f8").reshape(self._sketch.shape)
        selections = state["submatrices"]
        if (
            len(selections) != self.n_hashes * self.n_dense_submatrices
            or not np.isfinite(sketch).all()
            or np.any(sketch < 0)
        ):
            raise ValueError("Invalid AnoEdgeL state: inconsistent sketch")
        matrices = []
        for total, rows, cols in selections:
            if not math.isfinite(total) or total < 0:
                raise ValueError("Invalid AnoEdgeL state: invalid total")
            matrix = _DenseSubmatrix(0, 0, total)
            matrix.row_sums = self._restore_axis(rows, self.sketch_rows)
            matrix.col_sums = self._restore_axis(cols, self.sketch_cols)
            matrices.append(matrix)
        self._sketch[:] = sketch
        dense = self.n_dense_submatrices
        self._dense_submatrices = [
            matrices[i : i + dense] for i in range(0, len(matrices), dense)
        ]

    def _hash(self, value: int, plane: int, size: int) -> int:
        return (value * int(self._hash_a[plane]) + int(self._hash_b[plane])) % size

    def _hashed_cells(self, src: int, dst: int) -> list[tuple[int, int, int]]:
        return [
            (
                plane,
                self._hash(src, plane, self.sketch_rows),
                self._hash(dst, plane, self.sketch_cols),
            )
            for plane in range(self.n_hashes)
        ]

    def _rollover_sketches(self) -> None:
        self._sketch *= self.time_decay_factor
        for plane_submatrices in self._dense_submatrices:
            for submatrix in plane_submatrices:
                submatrix.decay(self.time_decay_factor)

    def _preview_plane(
        self,
        plane: int,
        row: int,
        col: int,
        *,
        rollover: bool,
    ) -> float:
        factor = self.time_decay_factor if rollover else 1.0
        sketch = self._sketch[plane]

        def matrix_value(query_row: int, query_col: int) -> float:
            candidate = 1.0 if query_row == row and query_col == col else 0.0
            value: float = sketch.item(query_row, query_col)
            return value * factor + candidate

        score = 0.0
        for learned in self._dense_submatrices[plane]:
            submatrix = learned.copy()
            if rollover:
                submatrix.decay(factor)
            if submatrix.check_and_add(row, col, matrix_value):
                while submatrix.check_and_delete(matrix_value):
                    pass
            score += submatrix.likelihood(row, col, matrix_value)
        return score

    def _update_plane(self, plane: int, row: int, col: int) -> None:
        sketch = self._sketch[plane]
        sketch[row, col] += 1.0

        def matrix_value(query_row: int, query_col: int) -> float:
            value: float = sketch.item(query_row, query_col)
            return value

        for submatrix in self._dense_submatrices[plane]:
            if submatrix.check_and_add(row, col, matrix_value):
                while submatrix.check_and_delete(matrix_value):
                    pass

    @property
    def readiness(self) -> Readiness:
        """Ready once ``warm_up`` edges have been learned."""
        return Readiness.after(self._samples_seen, max(self.warm_up, 1))

    def _learn_edge(self, src: int, dst: int, rollover: bool) -> None:
        if self._rust is not None:
            self._rust.learn_edge(
                src % self.sketch_rows, dst % self.sketch_cols, rollover
            )
            return
        if rollover:
            self._rollover_sketches()
        for plane, row, col in self._hashed_cells(src, dst):
            self._update_plane(plane, row, col)

    def score_one(self, x: dict[str, float]) -> float:
        """Preview the candidate-inclusive AnoEdge-L score without mutation."""
        event = self._boundary.preview(x)
        bucket, src, dst = event.bucket, event.source, event.destination
        if self._samples_seen < max(self.warm_up, 1):
            return 0.0

        rollover = self._rollover(bucket)
        if self._rust is not None:
            return float(
                self._rust.score_edge(
                    src % self.sketch_rows, dst % self.sketch_cols, rollover
                )
            )
        score = min(
            self._preview_plane(plane, row, col, rollover=rollover)
            for plane, row, col in self._hashed_cells(src, dst)
        )
        score = float(max(score, 0.0))
        return score
