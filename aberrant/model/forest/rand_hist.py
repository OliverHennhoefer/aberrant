"""STREamRHF tree-based streaming anomaly detector."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import FeatureSchema, coerce_integer_count
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness

_OPEN_UNIT_LOW = float(np.nextafter(0.0, 1.0))


def _fold_moments(values: Iterable[float]) -> list[float]:
    """Return one feature's ``mean, M2, M3, M4, n`` with the author code's formulas.

    Plain floats round exactly like NumPy scalars, operation by operation, and
    are much faster to update one value at a time.
    """
    mean = m2 = m3 = m4 = n = 0.0
    for value in values:
        previous_n = n
        n += 1.0
        delta = value - mean
        delta_n = delta / n
        delta_n_sq = delta_n * delta_n
        term = delta * delta_n * previous_n
        mean += delta_n
        m4 += (
            term * delta_n_sq * (n * n - 3.0 * n + 3.0)
            + 6.0 * delta_n_sq * m2
            - 4.0 * delta_n * m3
        )
        m3 += term * delta_n * (n - 2.0) - 3.0 * delta_n * m2
        m2 += term
    return [mean, m2, m3, m4, n]


def _moments_with(moments: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Return moments of shape ``(..., n_features, 5)`` updated with ``point``.

    The formulas of ``_fold_moments`` apply elementwise, so every entry
    rounds exactly as updating one value at a time does.
    """
    mean, m2, m3, m4, n = np.moveaxis(moments, -1, 0)
    previous_n = n
    n = n + 1.0
    delta = point - mean
    delta_n = delta / n
    delta_n_sq = delta_n * delta_n
    term = delta * delta_n * previous_n
    updated: np.ndarray = np.stack(
        (
            mean + delta_n,
            m2 + term,
            m3 + (term * delta_n * (n - 2.0) - 3.0 * delta_n * m2),
            m4
            + (
                term * delta_n_sq * (n * n - 3.0 * n + 3.0)
                + 6.0 * delta_n_sq * m2
                - 4.0 * delta_n * m3
            ),
            n,
        ),
        axis=-1,
    )
    return updated


def _kurtosis_weights(moments: np.ndarray) -> np.ndarray:
    """Return ``log(kurtosis + 1)`` weights from STREamRHF for each feature."""
    m2 = moments[..., 1]
    m4 = moments[..., 3]
    n = moments[..., 4]
    kurtosis = np.divide(
        n * m4,
        m2 * m2,
        out=np.zeros_like(m2),
        where=(m2 != 0.0) & (m4 != 0.0),
    )
    return np.asarray(np.log1p(np.maximum(kurtosis, 0.0)), dtype=np.float64)


def _selected_feature(weights: np.ndarray, total: float, feature_random: float) -> int:
    """Select the first feature whose cumulative weight reaches the target.

    The target is ``feature_random * total``, where ``total`` is the sum of
    the weights and is not zero.
    """
    target = feature_random * total
    feature = int(np.searchsorted(np.cumsum(weights), target, side="left"))
    return min(feature, len(weights) - 1)


def _selected_features(weights: np.ndarray, randoms: np.ndarray) -> np.ndarray:
    """Apply ``_selected_feature`` to each row of weights, or give ``-1``.

    Rows whose weights sum to zero select ``-1``. Weights are not negative,
    so counting the cumulative weights below the target finds what
    ``np.searchsorted`` finds; rows with infinite or NaN weights still use
    ``np.searchsorted`` for its ordering of NaN.
    """
    cumulative = np.cumsum(weights, axis=1)
    totals = cumulative[:, -1]
    targets = randoms * totals
    counts = np.count_nonzero(cumulative < targets[:, np.newaxis], axis=1)
    for row in np.flatnonzero(~np.isfinite(totals)).tolist():
        counts[row] = np.searchsorted(cumulative[row], targets[row], side="left")
    features: np.ndarray = np.minimum(counts, weights.shape[1] - 1)
    features[totals <= 0.0] = -1
    return features


@dataclass(slots=True)
class _RHFLeaf:
    """A terminal bucket owns its observations.

    A leaf keeps no moments: inserting into it rebuilds it from its points.
    """

    depth: int
    node_id: int
    points: list[np.ndarray]

    @property
    def size(self) -> int:
        return len(self.points)

    def collect_points(self) -> list[np.ndarray]:
        return list(self.points)


@dataclass(slots=True)
class _RHFBranch:
    """An internal histogram split owns two complete subtrees."""

    depth: int
    node_id: int
    moments: np.ndarray
    split_feature: int
    split_value: float
    left: _RHFNode
    right: _RHFNode

    @property
    def size(self) -> int:
        return self.left.size + self.right.size

    def collect_points(self) -> list[np.ndarray]:
        return self.left.collect_points() + self.right.collect_points()

    def child(self, point: np.ndarray | list[float]) -> _RHFNode:
        if point[self.split_feature] <= self.split_value:
            return self.left
        return self.right


_RHFNode = _RHFLeaf | _RHFBranch


@dataclass(slots=True)
class _Insertion:
    """The changes that inserting one point makes to a tree.

    Branches on the point's path keep their split and take updated moments,
    and the node below the last of them is rebuilt with the point. ``draws``
    holds the node random values that the rebuild drew.
    """

    path: list[tuple[_RHFBranch, np.ndarray]]
    subtree: _RHFNode
    draws: dict[int, tuple[float, float]]


def _plan_insertions(
    trees: list[_RandomHistogramTree],
    point: np.ndarray,
    *,
    preview: bool,
) -> list[_Insertion]:
    """Plan inserting ``point`` into every tree without changing any of them.

    Each branch on the point's path takes the point's moments. The first
    branch whose selected attribute changes is rebuilt with the point, or else
    the leaf the point reaches is. The branches of all trees are updated and
    tested together. A preview collects new node random values apart from
    the tree's cache.
    """
    values = point.tolist()
    paths: list[list[_RHFBranch]] = []
    leaves: list[_RHFLeaf] = []
    for tree in trees:
        if tree.root is None:
            raise RuntimeError("Tree is not built")
        path = []
        node = tree.root
        while isinstance(node, _RHFBranch):
            path.append(node)
            node = node.child(values)
        paths.append(path)
        leaves.append(node)
    branches = [branch for path in paths for branch in path]
    moments = np.empty((0, 0, 5))
    features: list[int] = []
    if branches:
        moments = _moments_with(np.array([b.moments for b in branches]), point)
        # Existing branches drew their random values when they were built.
        randoms = np.array(
            [
                tree._node_random[branch.node_id][0]
                for tree, path in zip(trees, paths, strict=True)
                for branch in path
            ]
        )
        features = _selected_features(_kurtosis_weights(moments), randoms).tolist()

    insertions = []
    offset = 0
    for tree, path, leaf in zip(trees, paths, leaves, strict=True):
        kept = 0
        while kept < len(path) and features[offset + kept] == path[kept].split_feature:
            kept += 1
        rebuilt = path[kept] if kept < len(path) else leaf
        draws: dict[int, tuple[float, float]] = {} if preview else tree._node_random
        points = rebuilt.collect_points()
        points.append(point)
        insertions.append(
            _Insertion(
                path=[
                    (branch, moments[offset + index].copy())
                    for index, branch in enumerate(path[:kept])
                ],
                subtree=tree._build_node(points, rebuilt.depth, rebuilt.node_id, draws),
                draws=draws,
            )
        )
        offset += len(path)
    return insertions


class _RandomHistogramTree:
    """Kurtosis-weighted random histogram tree."""

    def __init__(
        self,
        max_depth: int,
        n_features: int,
        rng: Rng,
    ) -> None:
        self.max_depth = max_depth
        self.n_features = n_features
        self.rng = rng
        self._node_random: dict[int, tuple[float, float]] = {}
        self.root: _RHFNode | None = None

    def build(
        self,
        points: list[np.ndarray],
        root_stats: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,
    ) -> None:
        """Build a complete tree from one reference window."""
        self.root = self._build_node(
            points, 0, 0, self._node_random, precomputed=root_stats
        )

    def _random_values(
        self,
        node_id: int,
        draws: dict[int, tuple[float, float]] | None = None,
    ) -> tuple[float, float]:
        """Return fixed feature/split quantiles for one visited node.

        Values that are not cached yet are stored in ``draws``, which is the
        cache itself unless a preview collects them separately.
        """
        cached = self._node_random.get(node_id)
        if cached is None and draws is not None:
            cached = draws.get(node_id)
        if cached is None:
            words: list[int] = []
            remaining = node_id
            while remaining:
                words.append(remaining & 0xFFFFFFFFFFFFFFFF)
                remaining >>= 64
            if not words:
                words.append(0)
            values = self.rng.child(len(words), *words).uniform(
                _OPEN_UNIT_LOW,
                1.0,
                size=2,
            )
            cached = (float(values[0]), float(values[1]))
            (self._node_random if draws is None else draws)[node_id] = cached
        return cached

    def _build_node(
        self,
        points: list[np.ndarray],
        depth: int,
        node_id: int,
        draws: dict[int, tuple[float, float]],
        precomputed: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,
    ) -> _RHFNode:
        if len(points) <= 1 or depth >= self.max_depth:
            return _RHFLeaf(depth=depth, node_id=node_id, points=list(points))

        if precomputed is not None:
            matrix, moments, weights, total = precomputed
        else:
            matrix = np.array(points)
            moments = np.array([_fold_moments(column) for column in matrix.T.tolist()])
            weights = _kurtosis_weights(moments)
            total = float(np.cumsum(weights)[-1])
        if total <= 0.0:
            return _RHFLeaf(depth=depth, node_id=node_id, points=list(points))
        feature_random, split_random = self._random_values(node_id, draws)
        feature = _selected_feature(weights, total, feature_random)

        values = matrix[:, feature]
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if minimum == maximum:
            return _RHFLeaf(depth=depth, node_id=node_id, points=list(points))
        split_value = minimum + split_random * (maximum - minimum)
        # Values are finite and the split value is not NaN, so every point
        # goes to exactly one side.
        left_points: list[np.ndarray] = []
        right_points: list[np.ndarray] = []
        for point, go_left in zip(
            points, (values <= split_value).tolist(), strict=True
        ):
            if go_left:
                left_points.append(point)
            else:
                right_points.append(point)
        if not left_points or not right_points:
            return _RHFLeaf(depth=depth, node_id=node_id, points=list(points))

        return _RHFBranch(
            depth=depth,
            node_id=node_id,
            moments=moments,
            split_feature=feature,
            split_value=split_value,
            left=self._build_node(left_points, depth + 1, 2 * node_id + 1, draws),
            right=self._build_node(right_points, depth + 1, 2 * node_id + 2, draws),
        )

    def apply(self, insertion: _Insertion, point: np.ndarray) -> None:
        """Apply a planned insertion of ``point``."""
        if insertion.draws is not self._node_random:
            self._node_random.update(insertion.draws)
        for branch, moments in insertion.path:
            branch.moments = moments
        if not insertion.path:
            self.root = insertion.subtree
            return
        parent = insertion.path[-1][0]
        if point[parent.split_feature] <= parent.split_value:
            parent.left = insertion.subtree
        else:
            parent.right = insertion.subtree

    def insert(self, point: np.ndarray) -> int:
        """Insert one point, rebuilding a subtree if its split feature changes."""
        if self.root is None:
            self.build([point])
        else:
            self.apply(_plan_insertions([self], point, preview=False)[0], point)
        return self.leaf_size(point)

    @staticmethod
    def _leaf_size_from(node: _RHFNode, point: np.ndarray | list[float]) -> int:
        """Return the leaf size reached by a point from a supplied subtree."""
        while isinstance(node, _RHFBranch):
            node = node.child(point)
        return node.size

    def leaf_size(self, point: np.ndarray) -> int:
        """Return the size of the leaf reached by point."""
        node = self.root
        if node is None:
            return 0
        return self._leaf_size_from(node, point)


def _int_to_words(value: int) -> list[int]:
    """Encode a non-negative Python int into canonical little-endian 64-bit limbs."""
    words: list[int] = []
    remaining = value
    while remaining:
        words.append(remaining & 0xFFFFFFFFFFFFFFFF)
        remaining >>= 64
    return words if words else [0]


def _words_to_int(words: list[int]) -> int:
    """Decode little-endian 64-bit limbs into a non-negative Python int."""
    value = 0
    for shift, word in enumerate(words):
        if word < 0 or word >= (1 << 64):
            raise ValueError("Invalid forest state: node_id word out of u64 range")
        value |= word << (64 * shift)
    return value


def _export_rhf_tree(tree: _RandomHistogramTree) -> dict[str, Any]:
    """Serialize one ``_RandomHistogramTree`` into the backend-neutral dict."""
    node_random = [
        (_int_to_words(nid), float(a), float(b))
        for nid, (a, b) in tree._node_random.items()
    ]
    node_random.sort(key=lambda item: (len(item[0]), item[0]))

    is_branch: list[int] = []
    depth: list[int] = []
    node_ids: list[list[int]] = []
    split_feature: list[int] = []
    split_value: list[float] = []
    moments_parts: list[bytes] = []
    leaf_sizes: list[int] = []
    leaf_point_parts: list[bytes] = []

    if tree.root is not None:
        stack: list[_RHFNode] = [tree.root]
        while stack:
            node = stack.pop()
            depth.append(node.depth)
            node_ids.append(_int_to_words(node.node_id))
            if isinstance(node, _RHFLeaf):
                is_branch.append(0)
                leaf_sizes.append(len(node.points))
                for point in node.points:
                    leaf_point_parts.append(point.astype("<f8").tobytes())
            else:
                is_branch.append(1)
                split_feature.append(node.split_feature)
                split_value.append(node.split_value)
                moments_parts.append(node.moments.astype("<f8").tobytes())
                stack.append(node.right)
                stack.append(node.left)

    return {
        "node_random": node_random,
        "is_branch": bytes(is_branch),
        "depth": np.asarray(depth, dtype="<i8").tobytes(),
        "node_ids": node_ids,
        "split_feature": np.asarray(split_feature, dtype="<i8").tobytes(),
        "split_value": np.asarray(split_value, dtype="<f8").tobytes(),
        "moments": b"".join(moments_parts),
        "leaf_sizes": np.asarray(leaf_sizes, dtype="<i8").tobytes(),
        "leaf_points": b"".join(leaf_point_parts),
    }


def _decode_rhf_leaf(
    *,
    depth: int,
    node_id: int,
    dim: int,
    leaf_sizes: np.ndarray,
    leaf_points: np.ndarray,
    leaf_cursor: int,
    point_cursor: int,
) -> tuple[_RHFLeaf, int, int]:
    if leaf_cursor >= leaf_sizes.size:
        raise ValueError("Invalid forest state: truncated leaf_sizes")
    sz = int(leaf_sizes[leaf_cursor])
    needed = sz * dim
    if sz < 0 or point_cursor + needed > leaf_points.size:
        raise ValueError("Invalid forest state: truncated leaf_points")
    pts_slice = leaf_points[point_cursor : point_cursor + needed]
    if not np.isfinite(pts_slice).all():
        raise ValueError("Invalid forest state: non-finite leaf point")
    points = [row.copy() for row in pts_slice.reshape(sz, dim).astype(np.float64)]
    return (
        _RHFLeaf(depth=depth, node_id=node_id, points=points),
        leaf_cursor + 1,
        point_cursor + needed,
    )


def _decode_rhf_branch_meta(
    *,
    depth: int,
    node_id: int,
    dim: int,
    node_random: dict[int, tuple[float, float]],
    split_features: np.ndarray,
    split_values: np.ndarray,
    moments_arr: np.ndarray,
    branch_cursor: int,
) -> tuple[tuple[int, int, np.ndarray, int, float], int]:
    if branch_cursor >= split_features.size or branch_cursor >= split_values.size:
        raise ValueError("Invalid forest state: truncated branch metadata")
    sf = int(split_features[branch_cursor])
    sv = float(split_values[branch_cursor])
    if not (0 <= sf < dim) or not math.isfinite(sv):
        raise ValueError("Invalid forest state: invalid branch split")
    m_start = branch_cursor * dim * 5
    m_end = m_start + dim * 5
    if m_end > moments_arr.size:
        raise ValueError("Invalid forest state: truncated branch moments")
    if node_id not in node_random:
        raise ValueError("Invalid forest state: branch missing node_random")
    moments_2d = moments_arr[m_start:m_end].reshape(dim, 5).astype(np.float64).copy()
    return (depth, node_id, moments_2d, sf, sv), branch_cursor + 1


def _import_rhf_tree(
    data: dict[str, Any], max_depth: int, dim: int, rng: Rng
) -> _RandomHistogramTree:
    """Reconstruct one ``_RandomHistogramTree`` from ``_export_rhf_tree``."""
    required = (
        "node_random",
        "is_branch",
        "depth",
        "node_ids",
        "split_feature",
        "split_value",
        "moments",
        "leaf_sizes",
        "leaf_points",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"Invalid forest state: missing tree key '{key}'")

    is_branch = data["is_branch"]
    depths = np.frombuffer(data["depth"], dtype="<i8")
    node_ids = data["node_ids"]
    n_nodes = len(is_branch)
    if n_nodes == 0 or depths.size != n_nodes or len(node_ids) != n_nodes:
        raise ValueError("Invalid forest state: tree preorder metadata mismatch")

    node_random: dict[int, tuple[float, float]] = {}
    for words, a, b in data["node_random"]:
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ValueError("Invalid forest state: non-finite node_random value")
        node_random[_words_to_int(list(words))] = (fa, fb)

    split_features = np.frombuffer(data["split_feature"], dtype="<i8")
    split_values = np.frombuffer(data["split_value"], dtype="<f8")
    moments_arr = np.frombuffer(data["moments"], dtype="<f8")
    leaf_sizes = np.frombuffer(data["leaf_sizes"], dtype="<i8")
    leaf_points = np.frombuffer(data["leaf_points"], dtype="<f8")

    cursor = branch_cursor = leaf_cursor = point_cursor = 0
    work: list[tuple[str, Any]] = [("visit", None)]
    built: list[_RHFNode] = []

    while work:
        tag, payload = work.pop()
        if tag == "branch":
            d, nid, moments_2d, sf, sv = payload
            right, left = built.pop(), built.pop()
            built.append(
                _RHFBranch(
                    depth=d,
                    node_id=nid,
                    moments=moments_2d,
                    split_feature=sf,
                    split_value=sv,
                    left=left,
                    right=right,
                )
            )
            continue

        if cursor >= n_nodes:
            raise ValueError("Invalid forest state: truncated preorder RHF tree")
        kind = is_branch[cursor]
        d = int(depths[cursor])
        nid = _words_to_int(list(node_ids[cursor]))
        cursor += 1
        if kind == 0:
            leaf, leaf_cursor, point_cursor = _decode_rhf_leaf(
                depth=d,
                node_id=nid,
                dim=dim,
                leaf_sizes=leaf_sizes,
                leaf_points=leaf_points,
                leaf_cursor=leaf_cursor,
                point_cursor=point_cursor,
            )
            built.append(leaf)
        elif kind == 1:
            meta, branch_cursor = _decode_rhf_branch_meta(
                depth=d,
                node_id=nid,
                dim=dim,
                node_random=node_random,
                split_features=split_features,
                split_values=split_values,
                moments_arr=moments_arr,
                branch_cursor=branch_cursor,
            )
            work.extend((("branch", meta), ("visit", None), ("visit", None)))
        else:
            raise ValueError("Invalid forest state: invalid node kind")

    if (
        cursor != n_nodes
        or branch_cursor != split_features.size
        or branch_cursor != split_values.size
        or branch_cursor * dim * 5 != moments_arr.size
        or leaf_cursor != leaf_sizes.size
        or point_cursor != leaf_points.size
        or len(built) != 1
    ):
        raise ValueError("Invalid forest state: trailing data in RHF tree state")

    tree = _RandomHistogramTree(max_depth, dim, rng)
    tree._node_random = node_random
    tree.root = built[0]
    return tree


class RHF(BaseModel):
    """
    STREamRHF tree-based unsupervised anomaly detector.

    The forest follows the authors' implementation structure:

    - split attributes are sampled proportionally to ``log(kurtosis + 1)``,
    - every node keeps fixed random quantiles for attribute and split selection,
    - an insertion rebuilds a subtree when its selected attribute changes,
    - each completed current window replaces the reference forest,
    - anomaly score is the sum of ``log(n / leaf_size)`` across trees after
      candidate insertion.

    ``score_one`` previews insertion along the affected tree paths so it
    reproduces the candidate-inclusive score without mutating learned state.
    The preview is kept, so learning the same point next applies it instead
    of planning the insertion again.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that builds the same trees and returns the
    same scores (up to last-bit ``log`` and ``log1p`` rounding) many times
    faster. ``backend`` picks the implementation; pickles restore under either
    one.

    Args:
        n_trees: Number of independently seeded random histogram trees.
        max_depth: Maximum tree depth.
        window_size: Number of samples in the initial reference window and in
            each subsequent replacement window. It must exceed one.
        seed: Root seed from which independent per-tree random streams are
            derived.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Nesic, S., et al. (2022). STREamRHF: Tree-Based Unsupervised Anomaly
        Detection for Data Streams.
        https://doi.org/10.1109/AICCSA56895.2022.10017876
        Original implementation: https://github.com/stefannesic/streamRHF
    """

    _transient = ("_previewed",)

    def __init__(
        self,
        *,
        n_trees: int = 25,
        max_depth: int = 5,
        window_size: int = 256,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        n_trees = coerce_integer_count(n_trees, label="n_trees", minimum=1)
        max_depth = coerce_integer_count(max_depth, label="max_depth", minimum=1)
        window_size = coerce_integer_count(window_size, label="window_size", minimum=2)

        self.n_trees = n_trees
        self.max_depth = max_depth
        self.window_size = window_size
        self.seed = seed
        self.backend = backend

        self._reset_state()

    def _reset_state(self) -> None:
        self._schema = FeatureSchema()
        self._root_rng = Rng(self.seed)
        self._initial_window: list[np.ndarray] = []
        self._current_window: list[np.ndarray] = []
        self._trees: list[_RandomHistogramTree] = []
        self._forest_size = 0
        # The point that was scored last and the insertions planned for it,
        # applied if the same point is learned next.
        self._previewed: tuple[np.ndarray, list[_Insertion]] | None = None
        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.RHF(
                n_trees=self.n_trees,
                max_depth=self.max_depth,
                window_size=self.window_size,
                seed=self._root_rng.key[0],
            )

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters and portable state without transient previews."""
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._schema.names,
                "rhf": self._export_state(),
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
        self._import_state(state["rhf"])

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the portable layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        dim = None if self._schema.names is None else len(self._schema.names)
        init_bytes = b"".join(p.astype("<f8").tobytes() for p in self._initial_window)
        cur_bytes = b"".join(p.astype("<f8").tobytes() for p in self._current_window)
        return {
            "dim": dim,
            "root_seed": self._root_rng.key[0],
            "forest_size": self._forest_size,
            "initial_window": init_bytes,
            "current_window": cur_bytes,
            "trees": [_export_rhf_tree(tree) for tree in self._trees],
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            return
        for key in (
            "dim",
            "root_seed",
            "forest_size",
            "initial_window",
            "current_window",
            "trees",
        ):
            if key not in state:
                raise ValueError(f"Invalid forest state: missing '{key}'")
        dim = state["dim"]
        root_seed = int(state["root_seed"])
        forest_size = int(state["forest_size"])
        init_vals = np.frombuffer(state["initial_window"], dtype="<f8")
        cur_vals = np.frombuffer(state["current_window"], dtype="<f8")
        raw_trees = state["trees"]
        root_rng = Rng(root_seed)

        if dim is None:
            if init_vals.size or cur_vals.size or raw_trees or forest_size != 0:
                raise ValueError("Invalid forest state: uninitialized RHF has data")
            restored_init: list[np.ndarray] = []
            restored_cur: list[np.ndarray] = []
            restored_trees: list[_RandomHistogramTree] = []
        else:
            d = int(dim)
            if (
                d <= 0
                or init_vals.size % d != 0
                or cur_vals.size % d != 0
                or not np.isfinite(init_vals).all()
                or not np.isfinite(cur_vals).all()
            ):
                raise ValueError("Invalid forest state: invalid window buffers")
            init_rows = init_vals.size // d
            cur_rows = cur_vals.size // d
            if init_rows >= self.window_size or cur_rows >= self.window_size:
                raise ValueError("Invalid forest state: window exceeds window_size")
            if not raw_trees:
                if cur_rows != 0 or forest_size != 0:
                    raise ValueError(
                        "Invalid forest state: unfitted RHF has forest data"
                    )
                restored_trees = []
            else:
                if len(raw_trees) != self.n_trees or init_rows != 0:
                    raise ValueError("Invalid forest state: tree count mismatch")
                restored_trees = [
                    _import_rhf_tree(ts, self.max_depth, d, root_rng.child(idx))
                    for idx, ts in enumerate(raw_trees)
                ]
            restored_init = [
                row.copy() for row in init_vals.reshape(init_rows, d).astype(np.float64)
            ]
            restored_cur = [
                row.copy() for row in cur_vals.reshape(cur_rows, d).astype(np.float64)
            ]

        self._root_rng = root_rng
        self._forest_size = forest_size
        self._initial_window = restored_init
        self._current_window = restored_cur
        self._trees = restored_trees
        self._previewed = None

    def _build_forest(self, points: list[np.ndarray]) -> None:
        names = self._schema.names
        if names is None:
            raise RuntimeError("Forest schema is not initialized")
        root_stats: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        if len(points) > 1 and self.max_depth > 0:
            matrix = np.array(points)
            moments = np.array([_fold_moments(column) for column in matrix.T.tolist()])
            weights = _kurtosis_weights(moments)
            total = float(np.cumsum(weights)[-1])
            root_stats = (matrix, moments, weights, total)
        self._trees = []
        for tree_index in range(self.n_trees):
            tree = _RandomHistogramTree(
                self.max_depth,
                len(names),
                self._root_rng.child(tree_index),
            )
            tree.build(points, root_stats=root_stats)
            self._trees.append(tree)
        self._forest_size = len(points)

    @property
    def readiness(self) -> Readiness:
        """Ready once the first window has built the forest."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        observed = self._forest_size if self._trees else len(self._initial_window)
        return Readiness(bool(self._trees), observed, self.window_size)

    def learn_one(self, x: dict[str, float]) -> None:
        """Insert one sample and replace the forest at window boundaries."""
        if self._rust is not None:
            if self._schema.is_established:
                self._rust.learn_values(self._schema.preview_values(x))
                return
            prepared = self._schema.preview(x)
            self._rust.learn_values(prepared.values.tolist())
            self._schema.commit(prepared)
            return

        prepared = self._schema.preview(x)
        point = prepared.values.copy()

        if not self._trees:
            self._initial_window.append(point)
            if len(self._initial_window) == self.window_size:
                self._build_forest(self._initial_window)
                self._initial_window = []
            self._schema.commit(prepared)
            return

        previewed, self._previewed = self._previewed, None
        if previewed is not None and previewed[0].tobytes() == point.tobytes():
            point, insertions = previewed
        else:
            insertions = _plan_insertions(self._trees, point, preview=False)
        for tree, insertion in zip(self._trees, insertions, strict=True):
            tree.apply(insertion, point)
        self._forest_size += 1
        self._current_window.append(point)
        if len(self._current_window) == self.window_size:
            self._build_forest(self._current_window)
            self._current_window = []
        self._schema.commit(prepared)

    def score_one(self, x: dict[str, float]) -> float:
        """Return the candidate-inclusive STREamRHF leaf-mass score."""
        if self._rust is not None:
            values = self._schema.preview_values(x)
            return float(self._rust.score_values(values))

        prepared = self._schema.preview(x)
        if not self._trees:
            return 0.0
        point = prepared.values
        candidate_size = self._forest_size + 1

        insertions = _plan_insertions(self._trees, point, preview=True)
        self._previewed = (point, insertions)
        values = point.tolist()
        score = 0.0
        for insertion in insertions:
            leaf_size = _RandomHistogramTree._leaf_size_from(insertion.subtree, values)
            if leaf_size > 0:
                score += math.log(float(candidate_size) / float(leaf_size))
        return float(score)
