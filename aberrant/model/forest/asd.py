"""Sliding-window iForestASD anomaly detector."""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import FeatureSchema, coerce_integer_count
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness
from aberrant.model.forest.mondrian import _average_path_length


@dataclass(frozen=True, slots=True)
class _ASDLeaf:
    """Terminal isolation-tree node."""

    correction: float


@dataclass(frozen=True, slots=True)
class _ASDBranch:
    """Binary isolation-tree split."""

    feature: int
    threshold: float
    left: _ASDNode
    right: _ASDNode


type _ASDNode = _ASDLeaf | _ASDBranch


@dataclass(frozen=True, slots=True)
class _FlatForest:
    """
    Every tree of a forest in flat arrays, to walk all trees at once.

    Node ``i`` splits on ``features[i]`` at ``thresholds[i]``. Its child for a
    value below the threshold is ``children[2 * i + 1]`` and otherwise
    ``children[2 * i]``. A leaf is its own child, so ``height`` steps take
    every walk to its leaf, where ``path_lengths`` holds the leaf's depth plus
    its correction.
    """

    roots: np.ndarray
    features: np.ndarray
    thresholds: np.ndarray
    children: np.ndarray
    path_lengths: np.ndarray
    height: int

    def path_lengths_of(self, values: np.ndarray) -> np.ndarray:
        """Return the path length of ``values`` through every tree."""
        nodes = self.roots
        for _ in range(self.height):
            below = values[self.features[nodes]] < self.thresholds[nodes]
            nodes = self.children[2 * nodes + below]
        path_lengths: np.ndarray = self.path_lengths[nodes]
        return path_lengths


class _FlatNodes:
    """Collect the nodes of growing trees in preorder for a ``_FlatForest``."""

    __slots__ = ("children", "features", "height", "path_lengths", "thresholds")

    def __init__(self) -> None:
        self.features: list[int] = []
        self.thresholds: list[float] = []
        self.children: list[int] = []
        self.path_lengths: list[float] = []
        self.height = 0

    def add_leaf(self, depth: int, correction: float) -> None:
        """Append a leaf at ``depth`` that points to itself."""
        index = len(self.features)
        self.features.append(0)
        self.thresholds.append(0.0)
        self.children += (index, index)
        self.path_lengths.append(float(depth + correction))
        self.height = max(self.height, depth)

    def add_branch(self, feature: int, threshold: float) -> int:
        """Append a branch whose children ``link`` sets later; return its index."""
        index = len(self.features)
        self.features.append(feature)
        self.thresholds.append(threshold)
        self.children += (index, index)
        self.path_lengths.append(0.0)
        return index

    def link(self, index: int, left: int, right: int) -> None:
        """Set the children of the branch at ``index``."""
        self.children[2 * index] = right
        self.children[2 * index + 1] = left

    def freeze(self, roots: list[int]) -> _FlatForest:
        """Return the collected trees, rooted at ``roots``, as arrays."""
        return _FlatForest(
            roots=np.array(roots, dtype=np.intp),
            features=np.array(self.features, dtype=np.intp),
            thresholds=np.array(self.thresholds, dtype=np.float64),
            children=np.array(self.children, dtype=np.intp),
            path_lengths=np.array(self.path_lengths, dtype=np.float64),
            height=self.height,
        )


def _export_asd_trees(trees: list[_ASDNode]) -> tuple[bytes, bytes]:
    """Serialize ASD trees in preorder as little-endian ``(feature, value)`` bytes."""
    features: list[int] = []
    values: list[float] = []
    for root in trees:
        stack: list[_ASDNode] = [root]
        while stack:
            node = stack.pop()
            if isinstance(node, _ASDLeaf):
                features.append(-1)
                values.append(node.correction)
            else:
                features.append(node.feature)
                values.append(node.threshold)
                stack.append(node.right)
                stack.append(node.left)
    return (
        np.asarray(features, dtype="<i8").tobytes(),
        np.asarray(values, dtype="<f8").tobytes(),
    )


def _import_asd_trees(
    n_trees: int,
    dim: int,
    node_feature: np.ndarray,
    node_value: np.ndarray,
) -> tuple[list[_ASDNode], _FlatForest]:
    """Decode preorder ``(feature, value)`` arrays into trees and a ``_FlatForest``."""
    trees: list[_ASDNode] = []
    flat_nodes = _FlatNodes()
    roots: list[int] = []
    cursor = 0
    total = int(node_feature.size)

    for _ in range(n_trees):
        roots.append(len(flat_nodes.features))
        # Post-order reconstruction frames: either ("visit", depth) or
        # ("build_branch", flat_idx, feature, threshold, right_start_marker).
        work: list[tuple[str, int]] = [("visit", 0)]
        built: list[tuple[_ASDNode, int]] = []
        branch_meta: list[tuple[int, int, float]] = []
        while work:
            tag, arg = work.pop()
            if tag == "branch":
                flat_idx, feat, thresh = branch_meta.pop()
                right_node, right_flat = built.pop()
                left_node, left_flat = built.pop()
                flat_nodes.link(flat_idx, left=left_flat, right=right_flat)
                built.append(
                    (
                        _ASDBranch(
                            feature=feat,
                            threshold=thresh,
                            left=left_node,
                            right=right_node,
                        ),
                        flat_idx,
                    )
                )
                continue
            if cursor >= total:
                raise ValueError("Invalid forest state: truncated preorder tree")
            feat = int(node_feature[cursor])
            val = float(node_value[cursor])
            cursor += 1
            if not math.isfinite(val):
                raise ValueError("Invalid forest state: non-finite node value")
            depth = arg
            if feat == -1:
                if val < 0.0:
                    raise ValueError("Invalid forest state: negative leaf correction")
                leaf_flat = len(flat_nodes.features)
                flat_nodes.add_leaf(depth, val)
                built.append((_ASDLeaf(correction=val), leaf_flat))
            elif 0 <= feat < dim:
                flat_idx = flat_nodes.add_branch(feat, val)
                branch_meta.append((flat_idx, feat, val))
                work.append(("branch", 0))
                work.append(("visit", depth + 1))
                work.append(("visit", depth + 1))
            else:
                raise ValueError("Invalid forest state: split feature out of range")
        trees.append(built[0][0])

    if cursor != total:
        raise ValueError("Invalid forest state: trailing nodes after n_trees")
    return trees, flat_nodes.freeze(roots)


class ASDIsolationForest(BaseModel):
    """
    Isolation Forest for streaming data using a sliding reference window.

    iForestASD periodically discards the current batch Isolation Forest and
    trains a complete replacement forest on a recent reference window. This
    implementation keeps that window bounded, samples each isolation tree from
    it, and retrains after ``retrain_interval`` new observations.

    The original paper does not provide an author-maintained public repository.
    The window/retraining structure is cross-checked against the open-source
    PySAD ``IForestASD`` reference implementation, which implements Algorithm 2
    from the paper without its simulation-specific concept-drift step.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that builds the same trees and returns the
    same scores (up to last-bit ``log`` and ``pow`` rounding) many times
    faster. ``backend`` picks the implementation; pickles restore under either
    one.

    Args:
        n_trees: Number of isolation trees in each replacement forest.
        max_samples: Maximum reference-window samples used to build each tree.
        window_size: Number of recent samples retained for retraining. If
            ``None``, defaults to ``max_samples``.
        retrain_interval: New samples between forest replacements. If ``None``,
            defaults to ``window_size``.
        seed: Random seed for reproducibility.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Ding, Z., & Fei, M. (2013). An Anomaly Detection Approach Based on
        Isolation Forest Algorithm for Streaming Data using Sliding Window.
        https://doi.org/10.3182/20130902-3-CN-3020.00044
        Reference implementation: https://github.com/selimfirat/pysad
        Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest.
        https://doi.org/10.1109/ICDM.2008.17
    """

    EULER_MASCHERONI = 0.5772156649015329

    def __init__(
        self,
        *,
        n_trees: int = 100,
        max_samples: int = 256,
        window_size: int | None = None,
        retrain_interval: int | None = None,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        max_samples = coerce_integer_count(max_samples, label="max_samples", minimum=2)
        n_trees = coerce_integer_count(n_trees, label="n_trees", minimum=1)

        resolved_window_size = max_samples if window_size is None else window_size
        if resolved_window_size <= 1:
            raise ValueError(
                f"window_size must be greater than 1, got {resolved_window_size}"
            )
        resolved_interval = (
            resolved_window_size if retrain_interval is None else retrain_interval
        )
        if resolved_interval <= 0:
            raise ValueError(
                f"retrain_interval must be positive, got {resolved_interval}"
            )

        self.n_trees = n_trees
        self.max_samples = max_samples
        self.window_size = resolved_window_size
        self.retrain_interval = resolved_interval
        self.seed = seed
        self.backend = backend

        self._reset_state()

    def _reset_state(self) -> None:
        self._schema = FeatureSchema()
        self.window: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.trees: list[_ASDNode] = []
        self._flat: _FlatForest | None = None
        self._c_n = self._compute_c(min(self.max_samples, self.window_size))
        self._samples_since_retrain = 0
        self._fits_completed = 0
        self._last_fit_window: np.ndarray | None = None
        self.rng = Rng(self.seed)
        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.ASDIsolationForest(
                n_trees=self.n_trees,
                max_samples=self.max_samples,
                window_size=self.window_size,
                retrain_interval=self.retrain_interval,
                seed=self.rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    @property
    def c_n(self) -> float:
        """Current average unsuccessful-search path length ``c(n)``."""
        if self._rust is not None:
            return float(self._rust.c_n)
        return self._c_n

    @c_n.setter
    def c_n(self, value: float) -> None:
        self._c_n = value

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state usable by either backend."""
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._schema.names,
                "asd": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle from either backend into this one's ``backend``."""
        state = checked_state(self, state)
        self.__dict__.update(state["params"])
        self._reset_state()
        schema = state["schema"]
        if schema is not None:
            self._schema._names = tuple(schema)
        self._import_state(state["asd"])

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        dim = None if self._schema.names is None else len(self._schema.names)
        window_bytes = b"".join(row.astype("<f8").tobytes() for row in self.window)
        node_feature, node_value = _export_asd_trees(self.trees)
        return {
            "dim": dim,
            "rng": self.rng.state,
            "c_n": self._c_n,
            "samples_since_retrain": self._samples_since_retrain,
            "fits_completed": self._fits_completed,
            "window": window_bytes,
            "node_feature": node_feature,
            "node_value": node_value,
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            return
        for key in (
            "dim",
            "rng",
            "c_n",
            "samples_since_retrain",
            "fits_completed",
            "window",
            "node_feature",
            "node_value",
        ):
            if key not in state:
                raise ValueError(f"Invalid forest state: missing '{key}'")
        dim = state["dim"]
        c_n = float(state["c_n"])
        if not math.isfinite(c_n) or c_n < 0.0:
            raise ValueError(
                "Invalid forest state: c_n must be finite and non-negative"
            )
        window_vals = np.frombuffer(state["window"], dtype="<f8")
        node_feature = np.frombuffer(state["node_feature"], dtype="<i8")
        node_value = np.frombuffer(state["node_value"], dtype="<f8")
        if node_feature.size != node_value.size:
            raise ValueError("Invalid forest state: node arrays length mismatch")

        if dim is None:
            if window_vals.size != 0 or node_feature.size != 0:
                raise ValueError("Invalid forest state: uninitialized forest has data")
            restored_window: deque[np.ndarray] = deque(maxlen=self.window_size)
            restored_trees: list[_ASDNode] = []
            restored_flat: _FlatForest | None = None
        else:
            d = int(dim)
            if (
                d <= 0
                or window_vals.size % d != 0
                or not np.isfinite(window_vals).all()
            ):
                raise ValueError("Invalid forest state: invalid window data")
            rows = window_vals.size // d
            if rows > self.window_size:
                raise ValueError("Invalid forest state: window exceeds window_size")
            restored_window = deque(
                (row.copy() for row in window_vals.reshape(rows, d).astype(np.float64)),
                maxlen=self.window_size,
            )
            if node_feature.size == 0:
                restored_trees = []
                restored_flat = None
            else:
                restored_trees, restored_flat = _import_asd_trees(
                    self.n_trees, d, node_feature, node_value
                )

        rng = copy.copy(self.rng)
        gen_state, inc = state["rng"]
        rng.state = (int(gen_state), int(inc))
        self.rng = rng
        self._c_n = c_n
        self._samples_since_retrain = int(state["samples_since_retrain"])
        self._fits_completed = int(state["fits_completed"])
        self.window = restored_window
        self.trees = restored_trees
        self._flat = restored_flat
        self._last_fit_window = None

    @staticmethod
    def _compute_c(n: int) -> float:
        """Compute the average unsuccessful-search path length ``c(n)``."""
        return _average_path_length(n)

    @property
    def readiness(self) -> Readiness:
        """Ready once the first full window has been fitted."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        ready = self._flat is not None and self._c_n > 0.0
        return Readiness(ready, len(self.window), self.window_size)

    def learn_one(self, x: dict[str, float]) -> None:
        """Add one sample to the sliding window and retrain when due."""
        if self._rust is not None:
            if self._schema.is_established:
                self._rust.learn_values(self._schema.preview_values(x))
                return
            prepared = self._schema.preview(x)
            self._rust.learn_values(prepared.values.tolist())
            self._schema.commit(prepared)
            return

        prepared = self._schema.preview(x)
        self.window.append(prepared.values.copy())
        self._samples_since_retrain += 1

        initial_fit_due = not self.trees and len(self.window) == self.window_size
        replacement_due = bool(self.trees) and (
            self._samples_since_retrain >= self.retrain_interval
        )
        if initial_fit_due or replacement_due:
            self._fit_forest()
        self._schema.commit(prepared)

    def _fit_forest(self) -> None:
        """Replace the complete forest using the current reference window."""
        data = np.asarray(self.window, dtype=np.float64)
        if len(data) <= 1:
            return

        sample_size = min(self.max_samples, len(data))
        max_height = math.ceil(math.log2(max(sample_size, 2)))
        columns = np.ascontiguousarray(data.T)
        trees: list[_ASDNode] = []
        nodes = _FlatNodes()
        roots: list[int] = []
        for _ in range(self.n_trees):
            indices = self.rng.choice(len(data), size=sample_size, replace=False)
            roots.append(len(nodes.features))
            trees.append(
                self._build_tree_recursive(
                    columns.take(indices, axis=1), max_height, 0, nodes
                )
            )

        self.trees = trees
        self._flat = nodes.freeze(roots)
        self._c_n = self._compute_c(sample_size)
        self._samples_since_retrain = 0
        self._fits_completed += 1
        self._last_fit_window = data

    def _build_tree(
        self, data_arr: np.ndarray, nodes: _FlatNodes | None = None
    ) -> _ASDNode:
        """Build one isolation tree from a sampled window, also into ``nodes``."""
        max_height = math.ceil(math.log2(max(data_arr.shape[0], 2)))
        # One row per feature, so that per-feature reductions run along rows.
        return self._build_tree_recursive(
            np.ascontiguousarray(data_arr.T),
            max_height,
            0,
            _FlatNodes() if nodes is None else nodes,
        )

    def _build_tree_recursive(
        self,
        columns: np.ndarray,
        max_height: int,
        current_height: int,
        nodes: _FlatNodes,
    ) -> _ASDNode:
        """Recursively build an isolation tree from a node's feature columns."""
        n_samples = columns.shape[1]
        if n_samples <= 1 or current_height >= max_height:
            return self._leaf(n_samples, current_height, nodes)

        # A feature varies exactly when its peak-to-peak range is positive.
        lows = np.minimum.reduce(columns, axis=1)
        highs = np.maximum.reduce(columns, axis=1)
        variable_features = (highs > lows).nonzero()[0]
        if len(variable_features) == 0:
            return self._leaf(n_samples, current_height, nodes)

        # As choice(variable_features): one bounded index into the array.
        feature_index = int(
            variable_features[self.rng.integers(0, len(variable_features))]
        )
        split_value = float(self.rng.uniform(lows[feature_index], highs[feature_index]))
        left_mask = columns[feature_index] < split_value
        index = nodes.add_branch(feature_index, split_value)
        left = self._build_tree_recursive(
            columns.compress(left_mask, axis=1), max_height, current_height + 1, nodes
        )
        right_index = len(nodes.features)
        right = self._build_tree_recursive(
            columns.compress(~left_mask, axis=1), max_height, current_height + 1, nodes
        )
        nodes.link(index, left=index + 1, right=right_index)
        return _ASDBranch(
            feature=feature_index, threshold=split_value, left=left, right=right
        )

    def _leaf(self, n_samples: int, depth: int, nodes: _FlatNodes) -> _ASDLeaf:
        """Build a leaf for ``n_samples`` samples at ``depth``."""
        correction = self._compute_c(n_samples)
        nodes.add_leaf(depth, correction)
        return _ASDLeaf(correction=correction)

    def score_one(self, x: dict[str, float]) -> float:
        """Compute the current replacement forest's anomaly score."""
        if self._rust is not None:
            values = self._schema.preview_values(x)
            return float(self._rust.score_values(values))
        prepared = self._schema.preview(x)
        if self._flat is None or self._c_n <= 0.0:
            return 0.0

        lengths = self._flat.path_lengths_of(prepared.values).tolist()
        # Sum left to right so the Rust port adds in the same order.
        total = 0.0
        for length in lengths:
            total += length
        average_path = total / len(lengths)
        return float(2.0 ** (-average_path / self._c_n))
