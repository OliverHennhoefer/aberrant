"""Public Online Isolation Forest model."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Literal

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import (
    FeatureSchema,
    PreparedFeatures,
    coerce_integer_count,
)
from aberrant.base._parameters import checked_state, versioned_state
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness
from aberrant.model.forest._online_tree import (
    OnlineIsolationTree,
    _Bounds,
    _EmptyLeaf,
    _OnlineBranch,
    _OnlineLeaf,
    _OnlineNode,
)


def _events_to_normalize(max_leaf_samples: int, subsample: float) -> int:
    """Fewest retained events whose subsampled count exceeds a leaf's capacity."""
    count = math.floor(max_leaf_samples / subsample) + 1
    while count * subsample <= max_leaf_samples:
        count += 1
    while count > 1 and (count - 1) * subsample > max_leaf_samples:
        count -= 1
    return count


# Portable state ---------------------------------------------------------------


def _int_bytes(values: list[int]) -> bytes:
    return np.array(values, dtype="<i8").tobytes()


def _export_tree(tree: OnlineIsolationTree) -> dict[str, Any]:
    """Return ``tree`` in the portable preorder layout."""
    kinds: list[int] = []
    node_sizes: list[int] = []
    depths: list[int] = []
    node_indices: list[int] = []
    features: list[int] = []
    split_values: list[float] = []
    has_bounds: list[int] = []
    bounds_min: list[np.ndarray] = []
    bounds_max: list[np.ndarray] = []

    stack: list[_OnlineNode] = [] if tree.root is None else [tree.root]
    while stack:
        node = stack.pop()
        if isinstance(node, _EmptyLeaf):
            kinds.append(0)
            node_sizes.append(0)
            depths.append(node.depth)
            node_indices.append(node.node_index)
            features.append(-1)
            has_bounds.append(0)
        elif isinstance(node, _OnlineLeaf):
            kinds.append(1)
            node_sizes.append(node.data_size)
            depths.append(node.depth)
            node_indices.append(node.node_index)
            features.append(-1)
            has_bounds.append(1)
            bounds_min.append(node.bounds.minimum.astype("<f8"))
            bounds_max.append(node.bounds.maximum.astype("<f8"))
        else:
            kinds.append(2)
            node_sizes.append(node.data_size)
            depths.append(node.depth)
            node_indices.append(node.node_index)
            features.append(node.feature)
            split_values.extend(node.split_values)
            if node.split_bounds is not None:
                has_bounds.append(1)
                bounds_min.append(node.split_bounds.minimum.astype("<f8"))
                bounds_max.append(node.split_bounds.maximum.astype("<f8"))
            else:
                has_bounds.append(0)
            stack.extend(reversed(node.children))

    return {
        "rng": tree.rng.state,
        "data_size": tree.data_size,
        "depth_limit_population": float(tree._depth_limit_population),
        "next_node_index": tree.next_node_index,
        "sample_membership": bytes(
            1 if flag else 0 for flag in tree._sample_membership
        ),
        "kind": bytes(kinds),
        "node_size": _int_bytes(node_sizes),
        "depth": _int_bytes(depths),
        "node_index": _int_bytes(node_indices),
        "feature": _int_bytes(features),
        "split_values": np.array(split_values, dtype="<f8").tobytes(),
        "has_bounds": bytes(has_bounds),
        "bounds_min": b"".join(arr.tobytes() for arr in bounds_min),
        "bounds_max": b"".join(arr.tobytes() for arr in bounds_max),
    }


def _import_tree(
    state: dict[str, Any],
    *,
    max_leaf_samples: int,
    tree_type: str,
    subsample: float,
    branching_factor: int,
    metric: str,
    dim: int | None,
    window_len: int,
) -> OnlineIsolationTree:
    """Build an ``OnlineIsolationTree`` from a portable state dict."""
    membership = bytes(state["sample_membership"])
    if len(membership) != window_len or any(b not in (0, 1) for b in membership):
        raise ValueError("Invalid forest state: invalid sample_membership")
    pop = float(state["depth_limit_population"])
    if not math.isfinite(pop) or pop < 0.0:
        raise ValueError("Invalid forest state: invalid depth_limit_population")
    rng = Rng(0)
    gen_state, inc = state["rng"]
    rng.state = (int(gen_state), int(inc))
    tree = OnlineIsolationTree(
        max_leaf_samples=max_leaf_samples,
        tree_type=tree_type,
        subsample=subsample,
        branching_factor=branching_factor,
        data_size=int(state["data_size"]),
        metric=metric,
        rng=rng,
    )
    tree._depth_limit_population = pop
    tree._depth_limit_memo = None
    tree.next_node_index = int(state["next_node_index"])
    tree._sample_membership = deque(bool(b) for b in membership)
    tree.root = _rebuild_online_nodes(state, dim, branching_factor, tree.data_size)
    return tree


def _take_bounds(
    bounds_min: np.ndarray, bounds_max: np.ndarray, pos: int, dim: int
) -> tuple[_Bounds, int]:
    if pos + dim > bounds_min.size or pos + dim > bounds_max.size:
        raise ValueError("Invalid forest state: bounds array too short")
    lo = np.array(bounds_min[pos : pos + dim], dtype=np.float64)
    hi = np.array(bounds_max[pos : pos + dim], dtype=np.float64)
    return _Bounds(np.stack((lo, np.negative(hi)))), pos + dim


def _decode_online_node(
    *,
    kind: int,
    node_size: int,
    depth: int,
    node_index: int,
    feature: int,
    has_bounds: int,
    dim: int,
    n_splits: int,
    split_values: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    split_pos: int,
    bounds_pos: int,
) -> tuple[_OnlineNode, int, int]:
    if kind == 0:
        if has_bounds != 0 or node_size != 0:
            raise ValueError("Invalid forest state: malformed empty leaf")
        return _EmptyLeaf(depth=depth, node_index=node_index), split_pos, bounds_pos
    if kind == 1:
        if has_bounds != 1:
            raise ValueError("Invalid forest state: leaf missing bounds")
        bounds, bounds_pos = _take_bounds(bounds_min, bounds_max, bounds_pos, dim)
        return (
            _OnlineLeaf(
                data_size=node_size,
                depth=depth,
                node_index=node_index,
                bounds=bounds,
            ),
            split_pos,
            bounds_pos,
        )
    if kind == 2:
        if not 0 <= feature < dim or split_pos + n_splits > split_values.size:
            raise ValueError("Invalid forest state: malformed branch")
        sv = tuple(split_values[split_pos : split_pos + n_splits].tolist())
        split_pos += n_splits
        if has_bounds == 0:
            sb = None
        elif has_bounds == 1:
            sb, bounds_pos = _take_bounds(bounds_min, bounds_max, bounds_pos, dim)
        else:
            raise ValueError("Invalid forest state: invalid has_bounds flag")
        return (
            _OnlineBranch(
                data_size=node_size,
                depth=depth,
                node_index=node_index,
                children=[],
                feature=feature,
                split_values=sv,
                split_bounds=sb,
            ),
            split_pos,
            bounds_pos,
        )
    raise ValueError("Invalid forest state: unknown node kind")


def _rebuild_online_nodes(
    state: dict[str, Any],
    dim: int | None,
    branching_factor: int,
    expected_data_size: int,
) -> _OnlineNode | None:
    kinds = bytes(state["kind"])
    node_sizes = np.frombuffer(state["node_size"], dtype="<i8").tolist()
    depths = np.frombuffer(state["depth"], dtype="<i8").tolist()
    node_indices = np.frombuffer(state["node_index"], dtype="<i8").tolist()
    features = np.frombuffer(state["feature"], dtype="<i8").tolist()
    has_bounds = bytes(state["has_bounds"])
    split_values = np.frombuffer(state["split_values"], dtype="<f8")
    bounds_min = np.frombuffer(state["bounds_min"], dtype="<f8")
    bounds_max = np.frombuffer(state["bounds_max"], dtype="<f8")

    n = len(kinds)
    if (
        len(node_sizes) != n
        or len(depths) != n
        or len(node_indices) != n
        or len(features) != n
        or len(has_bounds) != n
    ):
        raise ValueError("Invalid forest state: tree arrays differ in length")
    if n == 0:
        if (
            expected_data_size != 0
            or split_values.size
            or bounds_min.size
            or bounds_max.size
        ):
            raise ValueError("Invalid forest state: empty tree with non-empty data")
        return None
    if dim is None or not (
        np.isfinite(split_values).all()
        and np.isfinite(bounds_min).all()
        and np.isfinite(bounds_max).all()
    ):
        raise ValueError("Invalid forest state: missing dim or non-finite floats")

    n_splits = branching_factor - 1
    nodes: list[_OnlineNode] = []
    open_branches: list[tuple[_OnlineBranch, int]] = []
    split_pos = 0
    bounds_pos = 0
    for i in range(n):
        if i > 0 and not open_branches:
            raise ValueError("Invalid forest state: extra nodes after root finished")
        node, split_pos, bounds_pos = _decode_online_node(
            kind=kinds[i],
            node_size=node_sizes[i],
            depth=depths[i],
            node_index=node_indices[i],
            feature=features[i],
            has_bounds=has_bounds[i],
            dim=dim,
            n_splits=n_splits,
            split_values=split_values,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            split_pos=split_pos,
            bounds_pos=bounds_pos,
        )
        if open_branches:
            parent, remaining = open_branches[-1]
            parent.children.append(node)
            if remaining == 1:
                open_branches.pop()
            else:
                open_branches[-1] = (parent, remaining - 1)
        nodes.append(node)
        if isinstance(node, _OnlineBranch):
            open_branches.append((node, branching_factor))

    if (
        open_branches
        or split_pos != split_values.size
        or bounds_pos != bounds_min.size
        or bounds_pos != bounds_max.size
        or nodes[0].data_size != expected_data_size
    ):
        raise ValueError("Invalid forest state: inconsistent tree arrays")
    return nodes[0]


class OnlineIsolationForest(BaseModel):
    """Incremental isolation forest with sliding-window unlearning.

    Scores are path-length isolation scores in ``[0, 1]``, and 0.0 until the
    forest has learned enough points to normalize path lengths. Learned points
    are retained until ``window_size`` is exceeded, then the oldest points are
    unlearned from the trees. The depth limit and the path-length
    normalization take logarithms to base ``2 * branching_factor``, as the
    authors' implementation does; the paper writes base 2.

    The optional ``aberrant-rs`` package, installed by ``aberrant[rust]``,
    holds a Rust port of this model that builds the same trees and scores
    (up to last-bit ``log`` and ``pow`` rounding) many times faster.
    ``backend`` picks the implementation; pickles restore under either one.

    Args:
        n_trees: Number of independently seeded online isolation trees.
        max_leaf_samples: Base leaf population at which splitting becomes
            eligible.
        tree_type: ``"fixed"`` uses the base split threshold at every depth;
            ``"adaptive"`` multiplies it by ``2**depth``.
        subsample: Independent per-tree probability of selecting a point for a
            tree update, in ``(0, 1]``.
        window_size: Maximum number of learned points retained for sliding-window
            unlearning.
        branching_factor: Number of children created at each split. It must be
            greater than one.
        metric: Split geometry. Only ``"axisparallel"`` is implemented.
        seed: Root seed from which independent per-tree generators are spawned.
        backend: ``"auto"`` uses the Rust port when the matching
            ``aberrant-rs`` is installed and Python otherwise, ``"python"``
            always uses Python, and ``"rust"`` requires the Rust port.

    Raises:
        ImportError: ``backend`` is ``"rust"`` and the matching
            ``aberrant-rs`` is not installed.

    References:
        Leveni, F., Weigert Cassales, G., Pfahringer, B., Bifet, A., &
        Boracchi, G. (2024). Online Isolation Forest.
        https://proceedings.mlr.press/v235/leveni24a.html
    """

    def __init__(
        self,
        *,
        n_trees: int = 100,
        max_leaf_samples: int = 32,
        tree_type: Literal["fixed", "adaptive"] = "adaptive",
        subsample: float = 1.0,
        window_size: int = 2048,
        branching_factor: int = 2,
        metric: Literal["axisparallel"] = "axisparallel",
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        """Initialize an Online Isolation Forest."""
        n_trees = coerce_integer_count(n_trees, label="n_trees", minimum=1)
        max_leaf_samples = coerce_integer_count(
            max_leaf_samples, label="max_leaf_samples", minimum=1
        )
        window_size = coerce_integer_count(window_size, label="window_size", minimum=1)
        branching_factor = coerce_integer_count(
            branching_factor, label="branching_factor", minimum=2
        )
        if tree_type not in {"fixed", "adaptive"}:
            raise ValueError("tree_type must be 'fixed' or 'adaptive'")
        if not (0.0 < subsample <= 1.0):
            raise ValueError("subsample must be in (0.0, 1.0]")
        if metric != "axisparallel":
            raise ValueError("metric must be 'axisparallel'")
        required = _events_to_normalize(max_leaf_samples, subsample)
        if window_size < required:
            raise ValueError(
                "window_size must be at least max_leaf_samples / subsample + 1, "
                f"{required}, or the forest never scores"
            )

        self.n_trees = n_trees
        self.max_leaf_samples = max_leaf_samples
        self.tree_type = tree_type
        self.subsample = subsample
        self.window_size = window_size
        self.branching_factor = branching_factor
        self.metric = metric
        self.seed = seed
        self.backend = backend

        self._reset_state()

    def _reset_state(self) -> None:
        """Initialize or clear learned state."""
        root = Rng(self.seed)
        self.data_window: deque[np.ndarray] = deque()
        self._data_size = 0
        self._normalization_factor = 0.0
        self._schema = FeatureSchema()
        self._n_features: int | None = None

        rust = resolve_backend(self.backend)
        self._rust: Any = None
        if rust is not None:
            self._rust = rust.OnlineIsolationForest(
                n_trees=self.n_trees,
                max_leaf_samples=self.max_leaf_samples,
                tree_type=self.tree_type,
                subsample=float(self.subsample),
                window_size=self.window_size,
                branching_factor=self.branching_factor,
                seed=root.key[0],
            )
            self.trees: list[OnlineIsolationTree] = []
        else:
            self.trees = [
                OnlineIsolationTree(
                    max_leaf_samples=self.max_leaf_samples,
                    tree_type=self.tree_type,
                    subsample=self.subsample,
                    branching_factor=self.branching_factor,
                    data_size=0,
                    metric=self.metric,
                    rng=root.child(index),
                )
                for index in range(self.n_trees)
            ]

    @property
    def active_backend(self) -> str:
        """Return ``"rust"`` or ``"python"``, whichever ``backend`` resolved to."""
        return "python" if self._rust is None else "rust"

    def _point(self, prepared: PreparedFeatures) -> tuple[np.ndarray, list[float]]:
        """Return validated features as a float32 row and as its values."""
        if self._n_features is not None and len(prepared.names) != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, received {len(prepared.names)}"
            )
        point = prepared.values.astype(np.float32)
        values: list[float] = point.tolist()
        # Finite float64 features can still overflow float32.
        if not all(map(math.isfinite, values)):
            raise ValueError("data must contain only finite values")
        return point, values

    @property
    def data_size(self) -> int:
        """Current retained window count."""
        if self._rust is not None:
            return int(self._rust.data_size)
        return self._data_size

    @property
    def normalization_factor(self) -> float:
        """Current path-length normalization factor."""
        if self._rust is not None:
            return float(self._rust.normalization_factor)
        return self._normalization_factor

    @property
    def readiness(self) -> Readiness:
        """Ready once the window holds more events than a leaf, after subsampling."""
        if self._rust is not None:
            ready, observed, required = self._rust.readiness
            return Readiness(ready, observed, required)
        required = _events_to_normalize(self.max_leaf_samples, self.subsample)
        return Readiness(self._normalization_factor > 0.0, self._data_size, required)

    def __getstate__(self) -> dict[str, Any]:
        """Return parameters, schema and forest in the portable layout."""
        return versioned_state(
            {
                "params": self.get_params(),
                "schema": self._schema,
                "forest": self._export_state(),
            }
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle from either backend into this one's ``backend``."""
        state = checked_state(self, state)
        self.__dict__.update(state["params"])
        self._reset_state()
        self._schema = state["schema"]
        self._import_state(state["forest"])

    def _export_state(self) -> dict[str, Any]:
        """Return learned state in the layout both backends read."""
        if self._rust is not None:
            return dict(self._rust.export_state())
        window = [row.astype("<f8").tobytes() for row in self.data_window]
        return {
            "dim": self._n_features,
            "data_size": self._data_size,
            "normalization_factor": float(self._normalization_factor),
            "window": b"".join(window),
            "trees": [_export_tree(tree) for tree in self.trees],
        }

    def _import_state(self, state: dict[str, Any]) -> None:
        """Replace learned state with one from ``_export_state``."""
        if self._rust is not None:
            self._rust.import_state(state)
            self._n_features = state["dim"]
            return
        for key in ("dim", "data_size", "normalization_factor", "window", "trees"):
            if key not in state:
                raise ValueError(f"Invalid forest state: missing '{key}'")
        dim = state["dim"]
        data_size = int(state["data_size"])
        norm = float(state["normalization_factor"])
        if len(state["trees"]) != self.n_trees:
            raise ValueError("Invalid forest state: tree count differs from n_trees")
        if not 0 <= data_size <= self.window_size:
            raise ValueError("Invalid forest state: data_size out of range")
        if not math.isfinite(norm) or norm < 0.0:
            raise ValueError("Invalid forest state: invalid normalization_factor")
        window_values = np.frombuffer(state["window"], dtype="<f8")
        if dim is None:
            if data_size != 0 or window_values.size:
                raise ValueError("Invalid forest state: window data without dim")
            window: deque[np.ndarray] = deque()
        else:
            dim = int(dim)
            if (
                dim <= 0
                or window_values.size != data_size * dim
                or not np.isfinite(window_values).all()
            ):
                raise ValueError("Invalid forest state: invalid window points")
            window = deque(window_values.reshape(data_size, dim).astype(np.float32))
        trees = [
            _import_tree(
                tree_state,
                max_leaf_samples=self.max_leaf_samples,
                tree_type=self.tree_type,
                subsample=self.subsample,
                branching_factor=self.branching_factor,
                metric=self.metric,
                dim=dim,
                window_len=data_size,
            )
            for tree_state in state["trees"]
        ]
        self._n_features = dim
        self._data_size = data_size
        self._normalization_factor = norm
        self.data_window = window
        self.trees = trees

    def learn_one(self, x: dict[str, float]) -> None:
        """Learn one validated feature mapping."""
        if self._rust is not None:
            if self._schema.is_established:
                self._rust.learn_values(self._schema.preview_values(x))
                return
            prepared = self._schema.preview(x)
            self._rust.learn_values(prepared.values.tolist())
            if self._n_features is None:
                self._n_features = len(prepared.names)
            self._schema.commit(prepared)
            return
        prepared = self._schema.preview(x)
        point, values = self._point(prepared)
        if self._n_features is None:
            self._n_features = point.shape[0]

        # The trees do not read the normalization, so it is refreshed once at
        # the end.
        point_bounds = _Bounds.from_point(point)
        for tree in self.trees:
            tree.learn_point(point_bounds, values)
        self._data_size += 1
        self.data_window.append(point)
        if self._data_size > self.window_size:
            oldest_values = self.data_window.popleft().tolist()
            for tree in self.trees:
                tree.unlearn_point(oldest_values)
            self._data_size -= 1
        else:
            self._refresh_normalization()
        self._schema.commit(prepared)

    def score_one(self, x: dict[str, float]) -> float:
        """Score one validated feature mapping without mutating its schema."""
        if self._rust is not None:
            return float(self._rust.score_values(self._schema.preview_values(x)))
        prepared = self._schema.preview(x)
        _, values = self._point(prepared)
        if self._normalization_factor <= 0.0:
            return 0.0
        # Sum left to right so the Rust port adds in the same order.
        total = 0.0
        for tree in self.trees:
            depth, leaf_size = tree.leaf_path(values)
            total += depth + OnlineIsolationTree.get_random_path_length(
                self.branching_factor,
                self.max_leaf_samples,
                leaf_size,
            )
        mean_depth = total / len(self.trees)
        return float(2.0 ** (-mean_depth / self._normalization_factor))

    def _refresh_normalization(self) -> None:
        self._normalization_factor = OnlineIsolationTree.get_random_path_length(
            self.branching_factor,
            self.max_leaf_samples,
            self._data_size * self.subsample,
        )
