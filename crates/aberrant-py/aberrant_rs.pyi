"""Type stubs of the Rust extension module ``aberrant_rs``."""

from collections.abc import Buffer, Callable, Sequence
from typing import Any, Self, final

__all__ = [
    "pipeline_forward",
    "merge_branches",
    "SampleRows",
    "synthetic_walk",
    "ForecastLedger",
    "RangeCurves",
    "evaluation_event",
    "ranking_metrics",
    "PeakWindow",
    "grimshaw_grid",
    "BayesTracker",
    "bayes_quantile",
    "bayes_update",
    "CalibrationWindow",
    "WeightedWindow",
    "ensemble_update",
    "ensemble_weights",
    "ensemble_combine",
    "kalman_ratios",
    "kalman_tangents",
    "kalman_correct",
    "kalman_predict",
    "kalman_scales",
    "finite_arrays",
    "ForecastPath",
    "echo_drive",
    "echo_readout",
    "regression_histogram",
    "regression_split",
    "regression_scale",
    "rls_reduce",
    "rls_finish",
    "pa_step",
    "sgd_step",
    "copy_features",
    "select_features",
    "rename_features",
    "signed_features",
    "calendar_features",
    "observed_values",
    "imputer_learn",
    "imputer_fill",
    "one_hot",
    "observed_categories",
    "frequencies",
    "SequenceKernel",
    "minmax_learn",
    "minmax_transform",
    "standard_learn",
    "standard_transform",
    "projection_values",
    "projection_result",
    "pca_matrix",
    "AdwinBuckets",
    "ks_two_sample",
    "cusum_step",
    "page_step",
    "residual_score",
    "score_error",
    "quantile_score",
    "score_interval",
    "quantile_interval",
    "update_errors",
    "lead_scales",
    "seasonal_forecast",
    "holt_update",
    "kitnet_preview",
    "kitnet_groups",
    "kitnet_residual",
    "kitnet_propose",
    "tensor_input_f32",
    "tensor_finite_f32",
    "tensor_finite_f64",
    "ProfileRows",
    "profile_center",
    "profile_transform",
    "profile_bounds",
    "mass_prepare",
    "mass_minimum",
    "svm_update",
    "svm_scales",
    "svm_support",
    "svm_exponents",
    "svm_differences",
    "svm_pairs",
    "svm_rho",
    "svm_eviction",
    "TailWindow",
    "DigestIndex",
    "compress_tail",
    "tail_moments",
    "aggregate_tails",
    "centered_preview",
    "center_window",
    "query_difference",
    "ScoreWindow",
    "RollingMoments",
    "KnnWindow",
    "null_scores",
    "threshold_score",
    "ASDIsolationForest",
    "AnoEdgeL",
    "CellNeighborhoodDetector",
    "HalfSpaceTrees",
    "ISCONNA",
    "LODA",
    "LocalOutlierFactor",
    "MIDAS",
    "MStream",
    "MondrianIsolationForest",
    "OnlineIsolationForest",
    "RHF",
    "RSHash",
    "RandomCutForest",
    "Rng",
    "SDOStream",
    "StreamSpot",
    "XStream",
    "__version__",
]

__version__: str

@final
class Rng:
    """A seeded PCG64-DXSM stream, the Rust port of ``aberrant``'s ``Rng``."""

    def __new__(cls, seed: int | None = None, *, path: Sequence[int] = ...) -> Self: ...
    def child(self, *path: int) -> Rng: ...
    @property
    def key(self) -> list[int]: ...
    @property
    def state(self) -> tuple[int, int]: ...
    @state.setter
    def state(self, value: tuple[int, int]) -> None: ...
    def advance(self, delta: int) -> None: ...
    def raw(self) -> int: ...
    def raw_many(self, n: int) -> list[int]: ...
    def fill_raw(self, output: Buffer) -> None: ...
    def fill_bounded(self, output: Buffer, span: int) -> None: ...
    def random(self) -> float: ...
    def random_many(self, n: int) -> list[float]: ...
    def fill_random(self, output: Buffer) -> None: ...
    def uniform(self, low: float = 0.0, high: float = 1.0) -> float: ...
    def integers(self, low: int, high: int | None = None) -> int: ...
    def sample(self, n: int, size: int) -> list[int]: ...
    def weighted(self, p: Sequence[float]) -> int: ...
    def standard_normal(self) -> float: ...
    def normal(self, loc: float = 0.0, scale: float = 1.0) -> float: ...
    def standard_exponential(self) -> float: ...
    def poisson(self, lam: float) -> int: ...
    def __copy__(self) -> Rng: ...
    def __deepcopy__(self, memo: Any) -> Rng: ...

@final
class RandomCutForest:
    """The Rust port of ``aberrant``'s ``RandomCutForest``."""

    def __new__(
        cls,
        *,
        n_trees: int = 40,
        sample_size: int = 256,
        shingle_size: int = 1,
        warm_up: int | None = None,
        seed: int | None = None,
    ) -> Self: ...
    def learn_one(self, x: dict[str, float]) -> None: ...
    def score_one(self, x: dict[str, float]) -> float: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    def score_learn_many(self, rows: list[list[float]]) -> list[float]: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...
    @property
    def feature_names(self) -> list[str] | None: ...

@final
class MondrianIsolationForest:
    """The Rust port of ``aberrant``'s ``MondrianIsolationForest``."""

    def __new__(
        cls,
        *,
        n_trees: int = 100,
        subspace_size: int = 256,
        lifetime: float = 1.0,
        seed: int | None = None,
        window_size: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...
    @property
    def n_samples(self) -> int: ...

@final
class OnlineIsolationForest:
    """The Rust port of ``aberrant``'s ``OnlineIsolationForest``."""

    def __new__(
        cls,
        *,
        n_trees: int = 100,
        max_leaf_samples: int = 32,
        tree_type: str = "adaptive",
        subsample: float = 1.0,
        window_size: int = 2048,
        branching_factor: int = 2,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...
    @property
    def data_size(self) -> int: ...
    @property
    def normalization_factor(self) -> float: ...

@final
class XStream:
    """The Rust port of ``aberrant``'s ``XStream``."""

    def __new__(
        cls,
        *,
        k: int = 100,
        n_chains: int = 100,
        depth: int = 15,
        sketch_width: int = 1024,
        n_hashes: int = 4,
        window_size: int = 256,
        warm_up: int = 256,
        density: float = ...,
        max_feature_cache_size: int | None = ...,
        seed: int | None = None,
        rng_seed: int | None = None,
    ) -> Self: ...
    def learn_items(self, items: list[tuple[str, float]]) -> None: ...
    def score_items(self, items: list[tuple[str, float]]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class ASDIsolationForest:
    """The Rust port of ``aberrant``'s ``ASDIsolationForest``."""

    def __new__(
        cls,
        *,
        n_trees: int = 100,
        max_samples: int = 256,
        window_size: int | None = None,
        retrain_interval: int | None = None,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...
    @property
    def c_n(self) -> float: ...

@final
class HalfSpaceTrees:
    """The Rust port of ``aberrant``'s ``HalfSpaceTrees``."""

    def __new__(
        cls,
        *,
        n_trees: int = 10,
        height: int = 8,
        window_size: int = 250,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def attribute_values(self, values: Sequence[float]) -> list[float]: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class RHF:
    """The Rust port of ``aberrant``'s ``RHF`` (STREamRHF)."""

    def __new__(
        cls,
        *,
        n_trees: int = 25,
        max_depth: int = 5,
        window_size: int = 256,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class LocalOutlierFactor:
    """The Rust port of ``aberrant``'s ``LocalOutlierFactor``."""

    def __new__(
        cls,
        *,
        k: int = 10,
        window_size: int = 1000,
        distance: str = "euclidean",
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_with_ties(
        self, values: Sequence[float], argsort: Callable[[bytes], Any]
    ) -> float: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class CellNeighborhoodDetector:
    """The Rust port of ``aberrant``'s ``CellNeighborhoodDetector`` (NETS)."""

    def __new__(
        cls,
        *,
        k: int = 50,
        radius: float = 1.5,
        window_size: int = 10_000,
        slide_size: int = 500,
        warm_up: int = 1,
        distance_tolerance: float = 1e-9,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def reset(self) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def n_samples_seen(self) -> int: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class SDOStream:
    """The Rust port of ``aberrant``'s ``SDOStream``."""

    def __new__(
        cls,
        *,
        max_observers: int = 256,
        time_scale: float = 512.0,
        inactive_quantile: float = 0.3,
        n_neighbors: int = 6,
        distance: str = "euclidean",
        minkowski_p: float = 2.0,
        warm_up: int | None = None,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float], current_time: float) -> None: ...
    def score_values(self, values: Sequence[float], current_time: float) -> float: ...
    def reset(self, seed: int | None = None) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def n_observers(self) -> int: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class LODA:
    """The Rust port of ``aberrant``'s ``LODA``."""

    def __new__(
        cls,
        *,
        n_projections: int = 100,
        n_bins: int = 32,
        sparsity: float | None = None,
        warm_up: int = 256,
        decay: float = 1.0,
        pseudocount: float = 1.0,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float]) -> None: ...
    def bin_probabilities(self, values: Sequence[float]) -> bytes: ...
    def score_values(self, values: Sequence[float]) -> float: ...
    def attribute_values(self, values: Sequence[float]) -> list[float]: ...
    def reset(self, seed: int | None = None) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def n_samples_seen(self) -> int: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class MStream:
    """The Rust port of ``aberrant``'s ``MStream``."""

    def __new__(
        cls,
        *,
        n_hashes: int = 2,
        sketch_width: int = 1024,
        alpha: float = 0.6,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(
        self,
        values: Sequence[float],
        rollover: bool,
        numeric_indices: Sequence[int] | None = None,
        categorical_indices: Sequence[int] | None = None,
        planes: Buffer | None = None,
    ) -> None: ...
    def score_values(
        self,
        values: Sequence[float],
        rollover: bool,
        inv_time: float,
        log_time: float,
        log1p_term: float,
    ) -> float: ...
    def reset(self, seed: int | None = None) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def initialized(self) -> bool: ...
    @property
    def n_samples_seen(self) -> int: ...

@final
class RSHash:
    """The Rust port of ``aberrant``'s ``RSHash``."""

    def __new__(
        cls,
        *,
        n_members: int = 24,
        n_hashes: int = 4,
        sketch_width: int = 256,
        subspace_size: int | None = None,
        bin_width: float = 1.0,
        decay: float = 0.01,
        warm_up: int = 64,
        seed: int | None = None,
    ) -> Self: ...
    def learn_values(self, values: Sequence[float], decay_factor: float) -> None: ...
    def occupancies(
        self, values: Sequence[float], decay_factor: float
    ) -> tuple[float, bytes]: ...
    def score_values(self, values: Sequence[float], decay_factor: float) -> float: ...
    def reset(self, seed: int | None = None) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    @property
    def n_samples_seen(self) -> int: ...
    @property
    def scale(self) -> float: ...
    @property
    def ready(self) -> bool: ...
    @property
    def readiness(self) -> tuple[bool, int, int]: ...

@final
class MIDAS:
    """Fixed-size edge and optional endpoint sketches for MIDAS and MIDAS-R."""

    def __new__(
        cls,
        *,
        n_hashes: int,
        sketch_width: int,
        time_decay_factor: float,
        use_relational: bool,
        seed: int,
    ) -> Self: ...
    def learn_edge(self, src: int, dst: int, rollover: bool) -> None: ...
    def score_edge(
        self,
        src: int,
        dst: int,
        rollover: bool,
        index: float,
        elapsed: float,
    ) -> float: ...
    def score_long_gap(
        self,
        src: int,
        dst: int,
        rollover: bool,
        inverse: float,
        log_index: float,
    ) -> float: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...

@final
class ISCONNA:
    """Frequency, width and gap components of the ISCONNA statistic."""

    def __new__(
        cls,
        *,
        n_hashes: int,
        sketch_width: int,
        time_decay_factor: float,
        include_endpoints: bool,
        seed: int,
    ) -> Self: ...
    def learn_edge(self, src: int, dst: int, rollover: bool) -> None: ...
    def components(
        self,
        src: int,
        dst: int,
        rollover: bool,
        elapsed: float,
        log_elapsed: float | None,
    ) -> tuple[float, float, float]: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...

@final
class AnoEdgeL:
    """AnoEdge-L sketches and local dense submatrices."""

    def __new__(
        cls,
        *,
        sketch_rows: int,
        sketch_cols: int,
        n_hashes: int,
        n_dense_submatrices: int,
        time_decay_factor: float,
        seed: int,
    ) -> Self: ...
    def score_edge(self, src: int, dst: int, rollover: bool) -> float: ...
    def learn_edge(self, src: int, dst: int, rollover: bool) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...

@final
class StreamSpot:
    """Signed shingle sketches and online Euclidean centroids."""

    def __new__(
        cls,
        *,
        sketch_dim: int,
        shingle_size: int,
        n_clusters: int,
        max_graphs: int,
        token_size: int,
        seed: int,
    ) -> Self: ...
    @property
    def active_graphs(self) -> int: ...
    def score_edge(self, graph_id: float, token: bytes) -> float: ...
    def learn_edge(self, graph_id: float, token: bytes) -> None: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...

def null_scores(xs: Any) -> list[float]: ...
def threshold_score(
    values: dict[str, float],
    ceiling: float | dict[str, float] | None,
    floor: float | dict[str, float] | None,
) -> float: ...

@final
class KnnWindow:
    def __new__(cls, window_size: int) -> Self: ...
    def learn(self, values: Sequence[float]) -> None: ...
    def squared_distances(
        self, query: Sequence[float], output: Buffer, block: int
    ) -> None: ...
    def export_rows(self, output: Buffer) -> None: ...
    def import_rows(self, rows: Buffer, next: int) -> None: ...

@final
class ScoreWindow:
    def __new__(cls, size: int, ordered: bool, lookback: int = 0) -> Self: ...
    def __len__(self) -> int: ...
    @property
    def recent(self) -> list[float]: ...
    @property
    def ordered(self) -> list[float]: ...
    def copy(self) -> ScoreWindow: ...
    def add(self, value: float) -> None: ...
    def extend(self, values: Sequence[float]) -> None: ...
    def robust_preview(
        self, x: float, fallback: float
    ) -> tuple[ScoreWindow, tuple[float, float]] | None: ...
    def rank(self, score: float) -> float: ...
    def zscore(self, score: float) -> float | None: ...
    def mad_score(self, x: float, floor: float) -> float: ...

@final
class RollingMoments:
    def __new__(cls, size: int) -> Self: ...
    def __len__(self) -> int: ...
    @property
    def recent(self) -> list[float]: ...
    @property
    def moments(self) -> tuple[float, float, int]: ...
    def restore(
        self, values: Sequence[float], mean: float, m2: float, updates: int
    ) -> None: ...
    def add(self, value: float, block: int) -> None: ...
    def score(self, x: float, floor: float) -> float: ...

def centered_preview(
    x: Sequence[float],
    y: Sequence[float],
    next: tuple[float, float],
    before: Buffer,
    after: Buffer,
    block: int,
) -> None: ...
def center_window(points: Buffer, block: int) -> tuple[float, float, list[float]]: ...
def query_difference(
    values: Buffer, origin: Buffer, factor: float, scale: float, means: Buffer
) -> None: ...

@final
class TailWindow:
    def __new__(cls, rows: list[list[float]]) -> Self: ...
    def learn(self, values: Buffer, old: Buffer | None) -> None: ...
    def row(self, feature: int) -> list[float]: ...
    def masses(self, x: Buffer, left_out: Buffer, right_out: Buffer) -> None: ...

@final
class DigestIndex:
    def __new__(cls, features: list[tuple[Buffer, ...]]) -> Self: ...
    def masses(
        self, x: Buffer, left_out: Buffer, right_out: Buffer, block: int
    ) -> None: ...

def compress_tail(
    columns: tuple[Buffer, ...], total: float, growth: float, output: Buffer
) -> int: ...
def tail_moments(
    weight: float,
    state: tuple[Buffer, Buffer, Buffer],
    delta: Buffer,
    cubes: Buffer,
    preview: bool,
    signs: Buffer | None = None,
) -> list[float] | None: ...
def aggregate_tails(
    left: Buffer,
    right: Buffer,
    signs: Buffer,
    mode: str,
    block: int,
    terms: Buffer | None = None,
) -> float: ...
def svm_update(
    x: Buffer, mean: Buffer, m2: Buffer, count: float, std: Buffer
) -> None: ...
def svm_scales(m2: Buffer, count: float, std: Buffer) -> None: ...
def svm_support(
    raw: Buffer,
    mean: Buffer,
    std: Buffer,
    standardized: Buffer,
    norms: Buffer,
    block: int,
) -> None: ...
def svm_exponents(products: Buffer, norms: Buffer, gamma: float) -> None: ...
def svm_differences(
    raw: Buffer, query: Buffer, mean: Buffer, std: Buffer, out: Buffer
) -> None: ...
def svm_pairs(raw: Buffer, mean: Buffer, std: Buffer, out: Buffer) -> None: ...
def svm_rho(values: Buffer) -> float: ...
def svm_eviction(alpha: Sequence[float], ages: Sequence[float]) -> int: ...

@final
class ProfileRows:
    def __new__(cls, width: int, capacity: int) -> Self: ...
    def __len__(self) -> int: ...
    def append(self, values: Sequence[float]) -> None: ...
    def read(self, start: int, out: Buffer) -> None: ...

def profile_center(values: Buffer, out: Buffer, block: int) -> tuple[int, float]: ...
def profile_transform(
    series: Buffer,
    query: Buffer,
    stats: tuple[int, float, float],
    normalize: bool,
    out: tuple[Buffer, Buffer],
) -> tuple[int, int, float, float]: ...
def profile_bounds(
    inputs: tuple[Buffer, Buffer, Buffer],
    params: tuple[int, int, float, float],
    reduction: float,
    normalize: bool,
    joint: bool,
    out: tuple[Buffer, Buffer],
) -> None: ...
def mass_prepare(
    series: Buffer,
    query: Buffer,
    eps: float,
    block: int,
    out: tuple[Buffer, Buffer, Buffer],
) -> float | None: ...
def mass_minimum(
    products: Buffer, std: Buffer, query_std: float, length: int
) -> float | None: ...
def kitnet_preview(
    x: Buffer, state: tuple[Buffer, Buffer, Buffer], out: tuple[Buffer, Buffer, Buffer]
) -> None: ...
def kitnet_groups(
    state: tuple[Buffer, Buffer, Buffer], count: float, limit: int, block: int
) -> list[list[int]]: ...
def kitnet_residual(error: Buffer, gradient: Buffer | None) -> float: ...
def kitnet_propose(
    state: tuple[Buffer, Buffer, Buffer, Buffer],
    step: tuple[Buffer, Buffer, Buffer, Buffer],
    rate: float,
    out: tuple[Buffer, Buffer, Buffer, Buffer],
) -> None: ...
def tensor_input_f32(sample: Buffer, out: Buffer) -> None: ...
def tensor_finite_f32(values: Buffer) -> bool: ...
def tensor_finite_f64(values: Buffer) -> bool: ...
def score_error(value: float, expected: float, spread: float | None) -> float: ...
def residual_score(
    value: float, expected: float, spread: float | None
) -> tuple[float, float]: ...
def quantile_score(
    value: float, levels: tuple[float, ...], row: tuple[float, ...], alpha: float
) -> float | None: ...
def score_interval(
    mean: float, spread: float | None, threshold: float
) -> tuple[float, float]: ...
def quantile_interval(
    threshold: float, levels: tuple[float, ...], row: tuple[float, ...], alpha: float
) -> tuple[float, float] | None: ...
def update_errors(
    mae: Sequence[float],
    y: float,
    predictions: list[float | None],
    alpha: float,
    weights: Sequence[float] | None,
) -> list[float]: ...
def lead_scales(
    mae: Sequence[float], floor: float, stale: int
) -> tuple[float, ...]: ...
def seasonal_forecast(
    values: list[float],
    start: int,
    horizon: int,
    replacement: tuple[int, float] | None,
    components: tuple[float, float] | None,
) -> tuple[float, ...]: ...
def holt_update(
    state: tuple[float, float, float],
    value: float | None,
    rates: tuple[float, float, float],
) -> tuple[float, float, float]: ...

@final
class AdwinBuckets:
    def __new__(cls, limit: int, capacity: int | None) -> Self: ...
    def buckets(self) -> list[list[tuple[float, float]]]: ...
    def moments(self) -> tuple[int, float, float]: ...
    def counts(self) -> list[int]: ...
    def restore(
        self,
        rows: list[list[tuple[float, float]]],
        state: tuple[int, float, float],
        *,
        samples: int | None = None,
    ) -> None: ...
    def remove(self, count: int) -> tuple[int, float, float]: ...
    def update(
        self, x: float, check: bool, minimum: int, delta: float
    ) -> tuple[tuple[int, float, float], bool]: ...

def ks_two_sample(
    first: Sequence[float], second: Sequence[float]
) -> tuple[float, float]: ...
def cusum_step(
    x: float,
    reference: float,
    deviation: float,
    allowance: float,
    upper: float,
    lower: float,
) -> tuple[float, float]: ...
def page_step(
    state: tuple[float, float, float, float, float],
    x: float,
    n: float,
    alpha: float,
    delta: float,
    threshold: float,
    mode: str,
) -> tuple[tuple[float, float, float, float, float], bool]: ...
def minmax_learn(x: Any, mins: dict[str, float], maxes: dict[str, float]) -> bool: ...
def minmax_transform(
    x: Any,
    mins: dict[str, float],
    maxes: dict[str, float],
    range: tuple[float, float],
    clip: bool,
) -> dict[str, float] | None: ...
def standard_learn(
    x: Any,
    counts: dict[str, int],
    means: dict[str, float],
    m2: dict[str, float],
    with_std: bool,
) -> bool: ...
def standard_transform(
    x: Any,
    counts: dict[str, int],
    means: dict[str, float],
    m2: dict[str, float],
    with_std: bool,
) -> dict[str, float] | None: ...
def projection_values(x: Any, names: tuple[str, ...], out: Buffer) -> bool: ...
def projection_result(data: Buffer) -> dict[str, float]: ...
def pca_matrix(
    values: Buffer, projected: Buffer, decay: float, residual: float | None, out: Buffer
) -> None: ...

@final
class SequenceKernel:
    def __new__(
        cls, name: str, size: int, parameter: float, lags: Sequence[int], memory: int
    ) -> Self: ...
    def step(
        self, state: tuple[Any, ...], value: float
    ) -> tuple[tuple[Any, ...], tuple[float, ...]] | None: ...
    def outputs(
        self,
        values: dict[str, float],
        previous: dict[str, tuple[Any, ...]],
        initial: tuple[Any, ...],
        selected: frozenset[str] | None,
    ) -> tuple[dict[str, float], dict[str, tuple[Any, ...]]] | None: ...

def copy_features(x: Any) -> dict[str, float] | None: ...
def select_features(
    x: Any, names: tuple[str, ...], exact: bool
) -> dict[str, float] | None: ...
def rename_features(x: Any, mapping: dict[str, str]) -> dict[str, float] | None: ...
def signed_features(
    x: Any, selected: frozenset[str] | None
) -> dict[str, float] | None: ...
def calendar_features(
    x: Any,
    time_key: str,
    date: tuple[int, int, int, int],
    seconds: float,
    cycles: list[str],
) -> dict[str, float] | None: ...
def observed_values(
    x: Any, names: tuple[str, ...], known: frozenset[str]
) -> dict[str, float] | None: ...
def imputer_learn(
    observed: dict[str, float],
    counts: dict[str, int],
    means: dict[str, float],
    last: dict[str, float],
) -> bool: ...
def imputer_fill(
    names: tuple[str, ...],
    observed: dict[str, float],
    replacements: dict[str, float] | None,
    default: float,
    indicators: tuple[tuple[str, str], ...] | None,
) -> dict[str, float]: ...
def one_hot(
    x: Any, maps: Any, other: Any, zeros: Any, missing: Any
) -> dict[str, float] | None: ...
def observed_categories(x: Any, names: Any) -> dict[str, str] | None: ...
def frequencies(
    x: Any, counts: Any, totals: dict[str, int]
) -> dict[str, float] | None: ...
def regression_scale(
    values: Buffer, center: Buffer, spread: Buffer, out: Buffer
) -> None: ...
def rls_reduce(
    matrix: Buffer, gain: Buffer, projected: Buffer, out: Buffer
) -> None: ...
def rls_finish(
    matrix: Buffer, reduced: Buffer, gain: Buffer, forgetting: float, weights: Buffer
) -> None: ...
def pa_step(
    weights: Buffer,
    design: Buffer,
    error: float,
    norm_squared: float,
    options: tuple[float, float],
    out: Buffer,
) -> None: ...
def sgd_step(
    weights: Buffer,
    squares: Buffer,
    design: Buffer,
    error: float,
    options: tuple[float, float, float],
    out: tuple[Buffer, Buffer],
) -> None: ...
def regression_histogram(
    state: tuple[Buffer, Buffer],
    grid: tuple[Buffer, Buffer, Buffer],
    weight: float,
    target: float,
    out: tuple[Buffer, Buffer],
) -> None: ...
def regression_split(
    stats: Buffer,
    totals: Buffer,
    total: float,
    minimum: float,
    epsilon: float,
    tau: float,
) -> tuple[int, int, list[float], list[float]] | None: ...

@final
class ForecastPath:
    def __new__(
        cls,
        lags: tuple[int, ...],
        coefficients: tuple[tuple[int, float], ...],
        values: Sequence[float],
        lagged: Sequence[float],
    ) -> Self: ...
    def design(self, out: Buffer) -> None: ...
    def features(self, names: tuple[str, ...]) -> dict[str, float]: ...
    def advance(self, step: float) -> float: ...

def echo_drive(projected: Buffer, inputs: Buffer, biases: Buffer, u: float) -> None: ...
def echo_readout(
    state: Buffer, driven: Buffer, leak: float, u: float, out: Buffer
) -> None: ...
def kalman_ratios(
    params: tuple[Buffer, Buffer],
    derivatives: tuple[Buffer, Buffer],
    innovation: tuple[float, float, float],
    options: tuple[float, float, float, float],
    out: tuple[Buffer, Buffer],
) -> None: ...
def kalman_tangents(
    tangents: tuple[Buffer, Buffer],
    derivatives: tuple[Buffer, Buffer, Buffer],
    m: Buffer,
    innovation: tuple[float, float, float],
    out: tuple[Buffer, Buffer],
) -> None: ...
def kalman_correct(
    prior: tuple[Buffer, Buffer],
    m: Buffer,
    error: float,
    f: float,
    out: tuple[Buffer, Buffer],
) -> None: ...
def kalman_predict(
    matrix: Buffer, noise: Buffer, groups: Sequence[int] | None
) -> None: ...
def kalman_scales(
    projected: Buffer,
    leads: Buffer,
    paths: Buffer,
    options: tuple[float, float],
    block: int,
    out: Buffer,
) -> None: ...
def finite_arrays(arrays: tuple[Buffer, ...]) -> bool: ...
def ensemble_update(
    state: tuple[Buffer, Buffer],
    leads: Sequence[int],
    combined: Sequence[float],
    members: Buffer,
    target: float,
    forgetting: float,
) -> None: ...
def ensemble_weights(state: tuple[Buffer, Buffer], block: int, out: Buffer) -> None: ...
def ensemble_combine(
    state: tuple[Buffer, Buffer], members: Buffer, age: int, block: int
) -> list[float]: ...

@final
class CalibrationWindow:
    def __new__(cls, size: int, lookback: int) -> Self: ...
    def restore(self, values: Sequence[float], ordered: Sequence[float]) -> None: ...
    def push(self, score: float, maximum: float) -> float: ...
    @property
    def ordered(self) -> list[float]: ...
    def recent(self, n: int) -> list[float]: ...
    def range(self, n: int, spread: bool) -> float: ...
    def moments(self, n: int) -> tuple[float, float] | None: ...
    def beta(self, score: float) -> float: ...
    def quantile(self, beta: float) -> float: ...
    @staticmethod
    def learn_experts(
        experts: list[tuple[float, float, float, float, float, float]],
        score: float,
        spread: float,
        tau: float,
        norm: float,
    ) -> tuple[float, list[tuple[float, float, float, float]]]: ...
    def thresholds(
        self, alphas: Sequence[float], maximum: float, aggregate: bool
    ) -> list[float]: ...

@final
class WeightedWindow:
    def __new__(cls, size: int, weights: Sequence[float]) -> Self: ...
    def push(self, score: float) -> None: ...
    def recent(self) -> list[float]: ...
    def belief(
        self, coefficient: float, low: float, high: float, target: float
    ) -> float: ...
    def changepoint(self, runs: list[tuple[int, float]], alpha: float) -> float: ...
    def items(self) -> list[tuple[float, int]]: ...
    def quantile(self, alpha: float) -> float: ...

def bayes_quantile(
    components: list[tuple[float, float, float, float]],
    p: float,
    guess: float | None = None,
) -> float | None: ...
def bayes_update(
    previous: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
        ]
    ],
    base: tuple[float, float, float, float],
    x: float,
    hazard: float,
    limit: int,
    minimum: float,
) -> (
    list[
        tuple[int | None, float, tuple[float, float, float], tuple[float, float, float]]
    ]
    | None
): ...

@final
class BayesTracker:
    def __new__(
        cls,
        runs: list[
            tuple[
                int,
                float,
                tuple[float, float, float],
                tuple[float, float, float, float],
                tuple[float, float, float],
            ]
        ],
    ) -> Self: ...
    def __len__(self) -> int: ...
    def observe(
        self,
        base: tuple[float, float, float, float],
        x: float,
        hazard: float,
        limit: int,
        minimum: float,
    ) -> bool: ...
    def quantile(self, p: float, guess: float | None = None) -> float | None: ...
    def survival(self, max_age: int) -> list[float]: ...
    def weights_by_length(self, cap: int) -> list[tuple[int, float]]: ...
    def export(
        self,
    ) -> list[
        tuple[
            int,
            float,
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
        ]
    ]: ...

@final
class PeakWindow:
    def __new__(
        cls, size: int, depth: int, level: float, min_scores: int, min_peaks: int
    ) -> Self: ...
    def snapshot(
        self,
    ) -> tuple[list[float], list[float], list[float], float | None, int]: ...
    def restore(
        self, state: tuple[list[float], list[float], list[float], float | None, int]
    ) -> None: ...
    def push(self, score: float) -> bool | None: ...
    def predict(self, alpha: float, tail: float | None = None) -> float: ...
    def excesses(self, alpha: float) -> tuple[float, int, list[float]] | None: ...

def grimshaw_grid(shifted: Buffer, logs: Buffer, block: int, out: Buffer) -> None: ...
def evaluation_event(x: object) -> dict[str, float] | None: ...
def ranking_metrics(
    pairs: list[tuple[int, float]], block: int
) -> tuple[float | None, float | None, float | None]: ...

@final
class RangeCurves:
    def __new__(
        cls,
        labels: Buffer,
        scores: Buffer,
        grid: Buffer,
        max_margin: int | None = None,
    ) -> Self: ...
    def curve(
        self, margin: int, tpr: Buffer, fpr: Buffer, precision: Buffer
    ) -> None: ...

@final
class ForecastLedger:
    def __new__(cls, initial: list[tuple[float, float, float, float]]) -> Self: ...
    def totals(self) -> list[tuple[int, float, float, float, int, float]]: ...
    def restore(
        self,
        forecast: tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...] | None]
        | None,
    ) -> None: ...
    def prepare(
        self,
        value: float | None,
        forecast: tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...] | None]
        | None,
    ) -> Any: ...
    def publish(self, step: Any) -> tuple[float | None, ...]: ...

def synthetic_walk(steps: Buffer) -> None: ...

@final
class SampleRows:
    def __new__(cls, names: list[str], rows: list[list[Any]]) -> Self: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> dict[str, Any]: ...

def pipeline_forward(
    stages: tuple[Any, ...],
    x: Any,
    learn: bool,
    transactional: tuple[bool, ...],
    stack: Any,
) -> dict[str, float] | None: ...
def merge_branches(
    available: dict[str, dict[str, float]], inputs: tuple[str, ...]
) -> dict[str, float] | None: ...
