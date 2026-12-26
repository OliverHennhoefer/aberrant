"""Seeded score sequences recorded from reference implementations.

Each JSON file under ``tests/data/score_sequences`` holds, per case, the model
parameters, the seeded stream that was fed to it and the scores it produced
when scoring and then learning every event. The files were recorded with
aberrant 1.4.0, before the detectors were optimised for speed, so tests can
check that faster implementations still produce the same score sequences.
The files of randomized detectors were recorded again when aberrant moved
from NumPy's samplers to its own random stream (``aberrant/_utils/rng.py``),
after the optimised implementations had matched the 1.4.0 recordings; each
file's ``recorded_with`` names the release. The streams fed to the models
still come from NumPy, as test inputs only.

To re-record a file with the importable aberrant, run for example::

    python tests/score_sequences.py loda
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import aberrant
from aberrant.model.distance import CellNeighborhoodDetector, LocalOutlierFactor
from aberrant.model.forest import (
    RHF,
    ASDIsolationForest,
    HalfSpaceTrees,
    MondrianIsolationForest,
    OnlineIsolationForest,
    RandomCutForest,
    XStream,
)
from aberrant.model.graph import ISCONNA
from aberrant.model.sketch import LODA, MStream, RSHash
from aberrant.model.stat import (
    MovingCorrelationCoefficient,
    MovingCovariance,
    MovingMahalanobisDistance,
)
from aberrant.model.svm import AdaptiveOneClassSVM
from aberrant.model.timeseries import (
    DAMP,
    MultivariateRollingMatrixProfile,
    RollingMatrixProfile,
)

FIXTURE_DIR = Path(__file__).parent / "data" / "score_sequences"


def make_stream(
    seed: int,
    n_events: int,
    n_features: int,
    *,
    kind: str = "gaussian",
    time_key: str | None = None,
    outlier_scale: float = 8.0,
) -> list[dict[str, float]]:
    """Build a seeded stream of plain-float feature dictionaries.

    ``gaussian`` draws standard normal features and scales every 17th event by
    ``outlier_scale`` to create outliers. ``unit`` draws two clusters inside ``[0, 1]`` and
    replaces every 23rd event with a uniform draw. ``grid`` rounds standard
    normal features to multiples of one half, so that events repeat.
    ``steps`` holds rounded standard normal levels for one to eight events at
    a time, so that short windows are often constant.
    """
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        data = rng.normal(size=(n_events, n_features))
        data[::17] *= outlier_scale
    elif kind == "unit":
        centers = rng.uniform(0.2, 0.8, size=(2, n_features))
        labels = rng.integers(0, 2, size=n_events)
        noise = rng.normal(0.0, 0.05, size=(n_events, n_features))
        data = np.clip(centers[labels] + noise, 0.0, 1.0)
        data[::23] = rng.uniform(0.0, 1.0, size=data[::23].shape)
    elif kind == "grid":
        data = np.round(rng.normal(size=(n_events, n_features)) * 2.0) / 2.0
    elif kind == "steps":
        levels = np.round(rng.normal(size=(n_events, n_features)))
        starts = np.cumsum(rng.integers(1, 9, size=n_events))
        data = levels[np.searchsorted(starts, np.arange(n_events), side="right")]
    else:
        raise ValueError(f"Unknown stream kind: {kind}")

    names = [f"x{index}" for index in range(n_features)]
    events = [dict(zip(names, row, strict=True)) for row in data.tolist()]
    if time_key is not None:
        for index, event in enumerate(events):
            event[time_key] = float(index)
    return events


def make_edge_stream(
    seed: int,
    n_events: int,
    n_nodes: int,
    *,
    bucket_size: int = 10,
    time_key: str | None = "t",
) -> list[dict[str, float]]:
    """Build a seeded stream of edges between integer-valued node identifiers.

    Most edges join a node to one of its next three nodes, so edges repeat.
    Every 37th edge joins two random nodes, every 13th time bucket repeats one
    edge as a burst, and every 7th bucket number is followed by a gap of three.
    With ``time_key=None`` the events carry no time field.
    """
    rng = np.random.default_rng(seed)
    sources = rng.integers(0, n_nodes, size=n_events)
    destinations = (sources + rng.integers(1, 4, size=n_events)) % n_nodes
    random_pairs = rng.integers(0, n_nodes, size=(n_events, 2))
    sources[::37] = random_pairs[::37, 0]
    destinations[::37] = random_pairs[::37, 1]
    buckets = np.arange(n_events) // bucket_size
    burst = buckets % 13 == 12
    sources[burst] = 0
    destinations[burst] = n_nodes - 1
    buckets += 3 * (buckets // 7)

    events = []
    for source, destination, bucket in zip(
        sources.tolist(), destinations.tolist(), buckets.tolist(), strict=True
    ):
        event = {"src": float(source), "dst": float(destination)}
        if time_key is not None:
            event[time_key] = float(bucket)
        events.append(event)
    return events


def make_multi_aspect_stream(
    seed: int,
    n_events: int,
    n_numeric: int,
    n_categorical: int,
    *,
    bucket_size: int = 1,
    time_key: str | None = None,
) -> list[dict[str, float]]:
    """Build a seeded stream of non-negative numbers and integer categories.

    Numeric features ``x0, x1, ...`` are log-normal, and every 19th event
    multiplies them by 1,000. Categorical features ``c0, c1, ...`` draw one of
    six identifiers, and every 29th event uses a new identifier near ``1e12``.
    With a ``time_key``, events carry the integer bucket ``index //
    bucket_size``.
    """
    rng = np.random.default_rng(seed)
    numeric = rng.lognormal(size=(n_events, n_numeric))
    numeric[::19] *= 1000.0
    categories = rng.integers(0, 6, size=(n_events, n_categorical)).astype(float)
    categories[::29] = rng.integers(10**12, 10**12 + 10**6, size=categories[::29].shape)
    events = []
    for index in range(n_events):
        event = {f"x{j}": float(numeric[index, j]) for j in range(n_numeric)}
        event.update(
            {f"c{j}": float(categories[index, j]) for j in range(n_categorical)}
        )
        if time_key is not None:
            event[time_key] = float(index // bucket_size)
        events.append(event)
    return events


def make_series(
    seed: int,
    n_events: int,
    n_channels: int,
    *,
    kind: str = "seasonal",
    scale: float = 1.0,
    offset: float = 0.0,
) -> list[dict[str, float]]:
    """Build a seeded multichannel time series as ``x0, x1, ...`` dictionaries.

    ``seasonal`` adds noise to sines with a period of 24 events and a phase per
    channel, and every 97th event jumps by three. ``plateaus`` holds rounded
    normal levels for one to twelve events, so windows are often constant.
    Every value is then multiplied by ``scale`` and shifted by ``offset``.
    """
    rng = np.random.default_rng(seed)
    if kind == "seasonal":
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_channels)
        steps = np.arange(n_events)[:, np.newaxis]
        data = np.sin(2.0 * np.pi * steps / 24.0 + phases)
        data = data + rng.normal(0.0, 0.1, size=(n_events, n_channels))
        data[::97] += 3.0
    elif kind == "plateaus":
        levels = np.round(rng.normal(size=(n_events, n_channels)))
        starts = np.cumsum(rng.integers(1, 13, size=n_events))
        data = levels[np.searchsorted(starts, np.arange(n_events), side="right")]
    else:
        raise ValueError(f"Unknown series kind: {kind}")
    data = data * scale + offset
    names = [f"x{index}" for index in range(n_channels)]
    return [dict(zip(names, row, strict=True)) for row in data.tolist()]


def assert_scores_close(actual: Any, expected: Any) -> None:
    """Allow rounding in final scores only, never in RNG or learned state."""
    # Identical signed infinities are valid for LOF with duplicate points.
    np.testing.assert_allclose(
        actual, expected, rtol=1e-14, atol=1e-15, equal_nan=False, strict=True
    )


def score_then_learn(model: Any, events: list[dict[str, float]]) -> list[float]:
    """Score each event before learning it and return the scores."""
    scores = []
    for event in events:
        scores.append(float(model.score_one(event)))
        model.learn_one(event)
    return scores


def assert_reduction_parity(rust: Any, python: Any) -> None:
    """Check scores and exact state across a change in NumPy's sum block size."""
    events = make_stream(seed=93, n_events=250, n_features=7, outlier_scale=1.0)
    old_size = np.getbufsize()
    try:
        for size, chunk in ((64, events[:130]), (old_size, events[130:])):
            np.setbufsize(size)
            assert_scores_close(
                score_then_learn(rust, chunk), score_then_learn(python, chunk)
            )
            assert rust._export_state() == python._export_state()
    finally:
        np.setbufsize(old_size)


_MOVING_STATISTICS: dict[str, Callable[..., Any]] = {
    "correlation_coefficient": MovingCorrelationCoefficient,
    "covariance": MovingCovariance,
    "mahalanobis_distance": MovingMahalanobisDistance,
}


def moving_statistic(statistic: str, **params: Any) -> Any:
    """Build the moving-window detector that a fixture case names."""
    return _MOVING_STATISTICS[statistic](**params)


def replay(model: Any, case: dict[str, Any]) -> list[float]:
    """Feed a case's stream to ``model`` and return the scores."""
    if "edges" in case:
        events = make_edge_stream(**case["edges"])
    elif "multi_aspect" in case:
        events = make_multi_aspect_stream(**case["multi_aspect"])
    elif "series" in case:
        events = make_series(**case["series"])
    else:
        events = make_stream(**case["stream"])
    return squash(score_then_learn(model, events), case.get("squash"))


def squash(scores: list[float], spec: dict[str, Any] | None) -> list[float]:
    """Map raw scores onto [0, 1] the way the 1.4.0 normalized cases did."""
    if spec is None:
        return scores
    if spec["kind"] == "ratio":
        return [score / (1.0 + score) for score in scores]
    return [
        float(np.clip(1.0 - np.exp(-score / spec["scale"]), 0.0, 1.0))
        for score in scores
    ]


def load(name: str) -> list[dict[str, Any]]:
    """Return the recorded cases of one fixture file."""
    with (FIXTURE_DIR / f"{name}.json").open(encoding="utf-8") as handle:
        return list(json.load(handle)["cases"])


# Fixture name -> (model factory, cases). Cases name the model parameters and
# the ``make_stream`` arguments; recording adds the scores.
CASES: dict[str, tuple[Callable[..., Any], list[dict[str, Any]]]] = {
    "asd_isolation_forest": (
        ASDIsolationForest,
        [
            {
                "name": "defaults",
                "params": {"seed": 111},
                "stream": {"seed": 112, "n_events": 700, "n_features": 4},
            },
            {
                "name": "small_window_fast_retrain",
                "params": {
                    "n_trees": 20,
                    "max_samples": 32,
                    "window_size": 48,
                    "retrain_interval": 16,
                    "seed": 113,
                },
                "stream": {"seed": 114, "n_events": 400, "n_features": 3},
            },
            {
                "name": "unit_clusters",
                "params": {"n_trees": 30, "max_samples": 64, "seed": 115},
                "stream": {
                    "seed": 116,
                    "n_events": 400,
                    "n_features": 5,
                    "kind": "unit",
                },
            },
            {
                # Repeated values leave nodes whose features are all constant.
                "name": "repeated_points",
                "params": {
                    "n_trees": 25,
                    "max_samples": 40,
                    "window_size": 60,
                    "retrain_interval": 20,
                    "seed": 117,
                },
                "stream": {
                    "seed": 118,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "grid",
                },
            },
            {
                "name": "two_point_samples",
                "params": {
                    "n_trees": 10,
                    "max_samples": 2,
                    "window_size": 5,
                    "retrain_interval": 3,
                    "seed": 119,
                },
                "stream": {"seed": 120, "n_events": 150, "n_features": 1},
            },
            {
                "name": "many_features",
                "params": {
                    "n_trees": 15,
                    "max_samples": 50,
                    "window_size": 80,
                    "retrain_interval": 30,
                    "seed": 121,
                },
                "stream": {"seed": 122, "n_events": 300, "n_features": 12},
            },
        ],
    ),
    "half_space_trees": (
        HalfSpaceTrees,
        [
            {
                "name": "defaults_short_window",
                "params": {"window_size": 50, "seed": 7},
                "stream": {
                    "seed": 21,
                    "n_events": 600,
                    "n_features": 8,
                    "kind": "unit",
                },
            },
            {
                "name": "small_trees",
                "params": {"n_trees": 3, "height": 3, "window_size": 7, "seed": 8},
                "stream": {
                    "seed": 22,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "unit",
                },
            },
        ],
    ),
    # The streams are continuous, so no two distances tie and the neighbor
    # order does not depend on the platform's sorting algorithm.
    "adaptive_one_class_svm": (
        AdaptiveOneClassSVM,
        [
            {
                "name": "defaults",
                "params": {"seed": 91},
                "stream": {"seed": 92, "n_events": 400, "n_features": 4},
            },
            {
                "name": "small_budget_fast_adaptation",
                "params": {
                    "sv_budget": 12,
                    "buffer_size": 30,
                    "adaptation_rate": 0.5,
                    "seed": 93,
                },
                "stream": {"seed": 94, "n_events": 400, "n_features": 3},
            },
            {
                "name": "unit_clusters",
                "params": {
                    "nu": 0.5,
                    "initial_gamma": 0.1,
                    "gamma_bounds": [0.01, 10.0],
                    "seed": 95,
                },
                "stream": {
                    "seed": 96,
                    "n_events": 300,
                    "n_features": 5,
                    "kind": "unit",
                },
            },
            {
                "name": "repeated_points",
                "params": {"sv_budget": 40, "seed": 97},
                "stream": {
                    "seed": 98,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "grid",
                },
            },
            {
                "name": "loose_tolerance",
                "params": {"nu": 0.8, "tolerance": 0.05, "seed": 99},
                "stream": {"seed": 100, "n_events": 300, "n_features": 6},
            },
            {
                # Only the first event ever becomes a support vector.
                "name": "single_support_vector",
                "params": {"nu": 1.0, "tolerance": 0.1, "seed": 101},
                "stream": {"seed": 102, "n_events": 200, "n_features": 6},
            },
            {
                "name": "full_budget",
                "params": {"nu": 1.0, "tolerance": 0.01, "seed": 103},
                "stream": {"seed": 104, "n_events": 500, "n_features": 6},
            },
        ],
    ),
    "isconna": (
        ISCONNA,
        [
            {
                "name": "defaults",
                "params": {"seed": 41},
                "edges": {"seed": 42, "n_events": 600, "n_nodes": 40},
            },
            {
                # Three rows of seven columns collide often.
                "name": "edges_only_small_sketch",
                "params": {
                    "n_hashes": 3,
                    "sketch_width": 7,
                    "time_decay_factor": 1.0,
                    "alpha": 0.5,
                    "beta": 2.0,
                    "gamma": 1.0,
                    "include_endpoints": False,
                    "warm_up": 20,
                    "seed": 43,
                },
                "edges": {"seed": 44, "n_events": 400, "n_nodes": 12},
                "squash": {"kind": "ratio"},
            },
            {
                # Every learned arrival opens a new time bucket.
                "name": "internal_clock",
                "params": {"time_key": None, "sketch_width": 64, "seed": 45},
                "edges": {
                    "seed": 46,
                    "n_events": 300,
                    "n_nodes": 20,
                    "time_key": None,
                },
            },
            {
                # The shared cell is busy in every bucket, so its width and gap
                # tests are zero and only the frequency test is scored.
                "name": "single_cell",
                "params": {
                    "n_hashes": 1,
                    "sketch_width": 1,
                    "time_decay_factor": 0.3,
                    "beta": 0.0,
                    "gamma": 0.0,
                    "seed": 47,
                },
                "edges": {
                    "seed": 48,
                    "n_events": 200,
                    "n_nodes": 5,
                    "bucket_size": 3,
                },
            },
            {
                "name": "long_buckets_many_rows",
                "params": {
                    "n_hashes": 6,
                    "sketch_width": 101,
                    "time_decay_factor": 0.9,
                    "seed": 49,
                },
                "edges": {
                    "seed": 50,
                    "n_events": 500,
                    "n_nodes": 300,
                    "bucket_size": 40,
                },
            },
        ],
    ),
    "cell_neighborhood_detector": (
        CellNeighborhoodDetector,
        [
            {
                "name": "defaults",
                "params": {},
                "stream": {"seed": 51, "n_events": 1500, "n_features": 4},
            },
            {
                "name": "evicting_window",
                "params": {
                    "k": 5,
                    "radius": 0.8,
                    "window_size": 60,
                    "slide_size": 20,
                    "warm_up": 2,
                },
                "stream": {"seed": 52, "n_events": 500, "n_features": 3},
            },
            {
                "name": "unit_small_radius",
                "params": {
                    "k": 10,
                    "radius": 0.15,
                    "window_size": 300,
                    "slide_size": 50,
                },
                "stream": {
                    "seed": 53,
                    "n_events": 900,
                    "n_features": 4,
                    "kind": "unit",
                },
            },
            {
                "name": "grid_ties_on_the_radius",
                "params": {"k": 4, "radius": 0.5, "window_size": 80, "slide_size": 10},
                "stream": {
                    "seed": 54,
                    "n_events": 400,
                    "n_features": 2,
                    "kind": "grid",
                },
            },
            {
                "name": "time_key",
                "params": {
                    "k": 3,
                    "radius": 1.0,
                    "window_size": 40,
                    "slide_size": 8,
                    "time_key": "t",
                },
                "stream": {
                    "seed": 55,
                    "n_events": 300,
                    "n_features": 2,
                    "time_key": "t",
                },
            },
        ],
    ),
    "local_outlier_factor": (
        LocalOutlierFactor,
        [
            {
                "name": "euclidean_k10",
                "params": {"k": 10, "window_size": 150},
                "stream": {"seed": 41, "n_events": 400, "n_features": 4},
            },
            {
                "name": "manhattan_k3",
                "params": {"k": 3, "window_size": 40, "distance": "manhattan"},
                "stream": {"seed": 42, "n_events": 300, "n_features": 3},
            },
            {
                "name": "window_one_above_k",
                "params": {"k": 2, "window_size": 3},
                "stream": {"seed": 43, "n_events": 100, "n_features": 2},
            },
        ],
    ),
    "moving_multivariate_statistics": (
        moving_statistic,
        [
            {
                "name": "covariance",
                "params": {"statistic": "covariance", "window_size": 50},
                "stream": {"seed": 212, "n_events": 300, "n_features": 2},
            },
            {
                "name": "covariance_sample_signed",
                "params": {
                    "statistic": "covariance",
                    "window_size": 30,
                    "bias": False,
                },
                "stream": {"seed": 213, "n_events": 300, "n_features": 2},
            },
            {
                "name": "covariance_held_values",
                "params": {"statistic": "covariance", "window_size": 5},
                "stream": {
                    "seed": 214,
                    "n_events": 200,
                    "n_features": 2,
                    "kind": "steps",
                },
            },
            {
                "name": "correlation_coefficient",
                "params": {"statistic": "correlation_coefficient", "window_size": 50},
                "stream": {"seed": 215, "n_events": 300, "n_features": 2},
            },
            {
                "name": "correlation_coefficient_sample_signed",
                "params": {
                    "statistic": "correlation_coefficient",
                    "window_size": 120,
                    "bias": False,
                },
                "stream": {
                    "seed": 216,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "unit",
                },
            },
            {
                # Constant windows have zero deviation and score zero.
                "name": "correlation_coefficient_constant_windows",
                "params": {"statistic": "correlation_coefficient", "window_size": 3},
                "stream": {
                    "seed": 217,
                    "n_events": 200,
                    "n_features": 2,
                    "kind": "steps",
                },
            },
            {
                "name": "mahalanobis_distance",
                "params": {"statistic": "mahalanobis_distance", "window_size": 60},
                "stream": {"seed": 218, "n_events": 300, "n_features": 3},
            },
            {
                "name": "mahalanobis_distance_sample_two_features",
                "params": {
                    "statistic": "mahalanobis_distance",
                    "window_size": 25,
                    "bias": False,
                },
                "stream": {"seed": 219, "n_events": 300, "n_features": 2},
            },
            {
                # Held values leave constant or singular windows.
                "name": "mahalanobis_distance_singular_windows",
                "params": {"statistic": "mahalanobis_distance", "window_size": 6},
                "stream": {
                    "seed": 220,
                    "n_events": 250,
                    "n_features": 3,
                    "kind": "steps",
                },
            },
            {
                # Outliers near 1e308 overflow when opposite extremes are subtracted.
                "name": "mahalanobis_distance_overflowing_offsets",
                "params": {"statistic": "mahalanobis_distance", "window_size": 40},
                "stream": {
                    "seed": 221,
                    "n_events": 300,
                    "n_features": 4,
                    "outlier_scale": 4e307,
                },
            },
        ],
    ),
    "multivariate_rolling_matrix_profile": (
        MultivariateRollingMatrixProfile,
        [
            {
                "name": "three_channels",
                "params": {"subsequence_length": 10, "window_size": 120},
                "series": {"seed": 261, "n_events": 500, "n_channels": 3},
            },
            {
                "name": "raw_two_channels",
                "params": {
                    "subsequence_length": 6,
                    "window_size": 50,
                    "normalize": False,
                },
                "series": {"seed": 262, "n_events": 400, "n_channels": 2},
            },
            {
                # Held levels leave constant channels.
                "name": "plateaus",
                "params": {"subsequence_length": 5, "window_size": 30},
                "series": {
                    "seed": 263,
                    "n_events": 300,
                    "n_channels": 3,
                    "kind": "plateaus",
                },
            },
            {
                "name": "large_offset",
                "params": {
                    "subsequence_length": 8,
                    "window_size": 60,
                    "exclusion_zone": 0,
                },
                "series": {
                    "seed": 264,
                    "n_events": 300,
                    "n_channels": 2,
                    "offset": 1000000000.0,
                },
            },
        ],
    ),
    # The windows stay below ``max_leaf_samples * (2 * branching_factor)**2``, so
    # the tree depth limit, a ratio of logarithms, never sits on an integer
    # where the last bit of a platform's ``log`` could change a split decision.
    "online_isolation_forest": (
        OnlineIsolationForest,
        [
            {
                "name": "adaptive_binary",
                "params": {
                    "n_trees": 10,
                    "max_leaf_samples": 8,
                    "window_size": 100,
                    "seed": 3,
                },
                "stream": {"seed": 31, "n_events": 400, "n_features": 4},
            },
            {
                "name": "fixed_ternary_subsampled",
                "params": {
                    "n_trees": 8,
                    "max_leaf_samples": 4,
                    "tree_type": "fixed",
                    "subsample": 0.7,
                    "window_size": 60,
                    "branching_factor": 3,
                    "seed": 4,
                },
                "stream": {"seed": 32, "n_events": 300, "n_features": 3},
            },
        ],
    ),
    "mstream": (
        MStream,
        [
            {
                "name": "defaults",
                "params": {"seed": 231},
                "multi_aspect": {
                    "seed": 232,
                    "n_events": 500,
                    "n_numeric": 6,
                    "n_categorical": 0,
                },
            },
            {
                "name": "time_buckets_with_categories",
                "params": {
                    "n_hashes": 3,
                    "sketch_width": 64,
                    "alpha": 0.8,
                    "time_key": "t",
                    "categorical_features": ["c0", "c1"],
                    "seed": 233,
                },
                "multi_aspect": {
                    "seed": 234,
                    "n_events": 500,
                    "n_numeric": 4,
                    "n_categorical": 2,
                    "bucket_size": 5,
                    "time_key": "t",
                },
            },
            {
                "name": "warm_up_one_row",
                "params": {
                    "n_hashes": 1,
                    "sketch_width": 16,
                    "time_key": "t",
                    "categorical_features": ["c0"],
                    "warm_up": 3,
                    "seed": 235,
                },
                "multi_aspect": {
                    "seed": 236,
                    "n_events": 300,
                    "n_numeric": 2,
                    "n_categorical": 1,
                    "bucket_size": 7,
                    "time_key": "t",
                },
            },
            {
                # Without numeric features the record hash uses categories only.
                "name": "categories_only",
                "params": {
                    "sketch_width": 32,
                    "categorical_features": ["c0", "c1", "c2"],
                    "seed": 237,
                },
                "multi_aspect": {
                    "seed": 238,
                    "n_events": 300,
                    "n_numeric": 0,
                    "n_categorical": 3,
                },
            },
            {
                # One bucket leaves the record hash without bits.
                "name": "single_bucket_no_decay",
                "params": {"n_hashes": 2, "sketch_width": 1, "alpha": 1.0, "seed": 239},
                "multi_aspect": {
                    "seed": 240,
                    "n_events": 200,
                    "n_numeric": 1,
                    "n_categorical": 0,
                },
            },
        ],
    ),
    "mondrian_isolation_forest": (
        MondrianIsolationForest,
        [
            {
                "name": "small_forest",
                "params": {
                    "n_trees": 10,
                    "subspace_size": 3,
                    "seed": 81,
                },
                "stream": {"seed": 82, "n_events": 300, "n_features": 4},
            },
            {
                # Rebuilds every tree from the latest 32 points every 32
                # events after the first 64.
                "name": "windowed",
                "params": {
                    "n_trees": 8,
                    "subspace_size": 2,
                    "lifetime": 2.0,
                    "window_size": 32,
                    "seed": 83,
                },
                "stream": {"seed": 84, "n_events": 300, "n_features": 3},
            },
            {
                # A long lifetime keeps splitting, so the trees grow deep.
                "name": "long_lifetime",
                "params": {"n_trees": 6, "lifetime": 50.0, "seed": 85},
                "stream": {"seed": 86, "n_events": 250, "n_features": 2},
            },
            {
                "name": "unit_clusters",
                "params": {"n_trees": 12, "seed": 87},
                "stream": {
                    "seed": 88,
                    "n_events": 300,
                    "n_features": 5,
                    "kind": "unit",
                },
            },
            {
                # Repeated points fall inside existing blocks and only add
                # to their counts.
                "name": "repeated_points",
                "params": {"n_trees": 8, "lifetime": 4.0, "seed": 89},
                "stream": {
                    "seed": 90,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "grid",
                },
            },
        ],
    ),
    "random_cut_forest": (
        RandomCutForest,
        [
            {
                "name": "small_forest",
                "params": {
                    "n_trees": 10,
                    "sample_size": 64,
                    "warm_up": 32,
                    "seed": 71,
                },
                "stream": {"seed": 72, "n_events": 300, "n_features": 4},
            },
            {
                "name": "shingled_normalized",
                "params": {
                    "n_trees": 6,
                    "sample_size": 32,
                    "shingle_size": 3,
                    "warm_up": 8,
                    "seed": 73,
                },
                "stream": {"seed": 74, "n_events": 250, "n_features": 2},
                "squash": {"kind": "exp", "scale": 4.0},
            },
            {
                "name": "unit_clusters",
                "params": {
                    "n_trees": 8,
                    "sample_size": 48,
                    "warm_up": 16,
                    "seed": 75,
                },
                "stream": {
                    "seed": 76,
                    "n_events": 300,
                    "n_features": 5,
                    "kind": "unit",
                },
            },
            {
                # Repeated points share leaves, and removing one of them
                # leaves its leaf in place.
                "name": "repeated_points",
                "params": {
                    "n_trees": 8,
                    "sample_size": 40,
                    "warm_up": 10,
                    "seed": 77,
                },
                "stream": {
                    "seed": 78,
                    "n_events": 300,
                    "n_features": 2,
                    "kind": "grid",
                },
            },
            {
                # Two stored points, so every removal replaces the root.
                "name": "two_point_sample",
                "params": {
                    "n_trees": 5,
                    "sample_size": 2,
                    "warm_up": 1,
                    "seed": 79,
                },
                "stream": {"seed": 80, "n_events": 150, "n_features": 1},
            },
        ],
    ),
    "rolling_matrix_profile": (
        RollingMatrixProfile,
        [
            {
                "name": "defaults_window",
                "params": {"subsequence_length": 16},
                "series": {"seed": 251, "n_events": 600, "n_channels": 1},
            },
            {
                "name": "raw_no_exclusion",
                "params": {
                    "subsequence_length": 8,
                    "window_size": 64,
                    "normalize": False,
                    "exclusion_zone": 0,
                },
                "series": {"seed": 252, "n_events": 400, "n_channels": 1},
            },
            {
                # Held levels leave constant windows, which match each other exactly.
                "name": "plateaus",
                "params": {"subsequence_length": 6, "window_size": 40},
                "series": {
                    "seed": 253,
                    "n_events": 300,
                    "n_channels": 1,
                    "kind": "plateaus",
                },
            },
            {
                "name": "raw_plateaus",
                "params": {
                    "subsequence_length": 4,
                    "window_size": 30,
                    "normalize": False,
                },
                "series": {
                    "seed": 254,
                    "n_events": 300,
                    "n_channels": 1,
                    "kind": "plateaus",
                },
            },
            {
                "name": "large_offset",
                "params": {"subsequence_length": 12, "window_size": 100},
                "series": {
                    "seed": 255,
                    "n_events": 400,
                    "n_channels": 1,
                    "offset": 1000000000.0,
                },
            },
            {
                "name": "raw_huge_values",
                "params": {
                    "subsequence_length": 5,
                    "window_size": 30,
                    "normalize": False,
                },
                "series": {
                    "seed": 256,
                    "n_events": 300,
                    "n_channels": 1,
                    "scale": 1e290,
                },
            },
        ],
    ),
    "rhf": (
        RHF,
        [
            {
                "name": "small_forest",
                "params": {
                    "n_trees": 6,
                    "max_depth": 5,
                    "window_size": 32,
                    "seed": 61,
                },
                "stream": {"seed": 62, "n_events": 250, "n_features": 4},
            },
            {
                "name": "deep_single_feature",
                "params": {
                    "n_trees": 3,
                    "max_depth": 8,
                    "window_size": 20,
                    "seed": 63,
                },
                "stream": {"seed": 64, "n_events": 150, "n_features": 1},
            },
            {
                "name": "unit_clusters",
                "params": {
                    "n_trees": 4,
                    "max_depth": 4,
                    "window_size": 50,
                    "seed": 65,
                },
                "stream": {
                    "seed": 66,
                    "n_events": 300,
                    "n_features": 6,
                    "kind": "unit",
                },
            },
            {
                # Outliers near 1e80 overflow the fourth moments, so some
                # kurtosis weights are NaN.
                "name": "overflowing_moments",
                "params": {
                    "n_trees": 4,
                    "max_depth": 5,
                    "window_size": 24,
                    "seed": 67,
                },
                "stream": {
                    "seed": 68,
                    "n_events": 200,
                    "n_features": 3,
                    "outlier_scale": 1e80,
                },
            },
        ],
    ),
    "loda": (
        LODA,
        [
            {
                "name": "defaults_short_warm_up",
                "params": {"warm_up": 64, "seed": 3},
                "stream": {"seed": 11, "n_events": 400, "n_features": 8},
            },
            {
                "name": "decay_time_key_ten_bins",
                "params": {
                    "n_projections": 40,
                    "n_bins": 10,
                    "sparsity": 0.4,
                    "warm_up": 32,
                    "decay": 0.99,
                    "time_key": "t",
                    "pseudocount": 0.5,
                    "seed": 5,
                },
                "stream": {
                    "seed": 12,
                    "n_events": 300,
                    "n_features": 5,
                    "time_key": "t",
                },
            },
        ],
    ),
    "rshash": (
        RSHash,
        [
            {
                "name": "defaults",
                "params": {"seed": 21},
                "stream": {"seed": 22, "n_events": 500, "n_features": 8},
            },
            {
                "name": "time_key_small_tables",
                "params": {
                    "n_members": 10,
                    "n_hashes": 3,
                    "sketch_width": 16,
                    "subspace_size": 3,
                    "bin_width": 0.5,
                    "decay": 0.05,
                    "warm_up": 8,
                    "time_key": "t",
                    "seed": 23,
                },
                "stream": {
                    "seed": 24,
                    "n_events": 300,
                    "n_features": 5,
                    "time_key": "t",
                },
            },
            {
                # Counts fade below the renormalization threshold every few
                # dozen events.
                "name": "fast_decay",
                "params": {"decay": 0.5, "warm_up": 4, "seed": 25},
                "stream": {"seed": 26, "n_events": 300, "n_features": 4},
            },
            {
                "name": "no_decay_repeated_points",
                "params": {
                    "n_members": 6,
                    "n_hashes": 2,
                    "sketch_width": 32,
                    "decay": 0.0,
                    "warm_up": 16,
                    "seed": 27,
                },
                "stream": {
                    "seed": 28,
                    "n_events": 300,
                    "n_features": 3,
                    "kind": "grid",
                },
            },
            {
                # Quantized values far beyond the hash modulus.
                "name": "huge_outliers",
                "params": {"bin_width": 0.25, "warm_up": 16, "seed": 29},
                "stream": {
                    "seed": 30,
                    "n_events": 300,
                    "n_features": 6,
                    "outlier_scale": 1e15,
                },
            },
            {
                "name": "single_table_single_bin",
                "params": {
                    "n_members": 3,
                    "n_hashes": 1,
                    "sketch_width": 1,
                    "subspace_size": 1,
                    "warm_up": 1,
                    "seed": 31,
                },
                "stream": {"seed": 32, "n_events": 120, "n_features": 2},
            },
            {
                "name": "unit_clusters_many_features",
                "params": {
                    "n_members": 40,
                    "n_hashes": 5,
                    "sketch_width": 64,
                    "bin_width": 0.05,
                    "warm_up": 32,
                    "seed": 33,
                },
                "stream": {
                    "seed": 34,
                    "n_events": 400,
                    "n_features": 20,
                    "kind": "unit",
                },
            },
        ],
    ),
    "xstream": (
        XStream,
        [
            {
                "name": "small_chains",
                "params": {
                    "k": 20,
                    "n_chains": 10,
                    "depth": 6,
                    "sketch_width": 64,
                    "n_hashes": 3,
                    "window_size": 32,
                    "warm_up": 32,
                    "seed": 6,
                },
                "stream": {"seed": 51, "n_events": 300, "n_features": 5},
            },
            {
                # Four projected dimensions over twelve levels, so chains
                # revisit dimensions and halve their intervals again.
                "name": "revisited_dimensions",
                "params": {
                    "k": 4,
                    "n_chains": 8,
                    "depth": 12,
                    "sketch_width": 128,
                    "n_hashes": 2,
                    "window_size": 25,
                    "warm_up": 20,
                    "density": 1.0,
                    "seed": 7,
                },
                "stream": {"seed": 52, "n_events": 300, "n_features": 3},
            },
            {
                "name": "defaults_short_windows",
                "params": {"window_size": 64, "warm_up": 64, "seed": 8},
                "stream": {"seed": 53, "n_events": 300, "n_features": 8},
            },
            {
                # One initial point leaves every chain scale at 1, so the
                # 1e30 outliers land in bins far beyond the int64 range.
                "name": "huge_bins",
                "params": {
                    "k": 8,
                    "n_chains": 6,
                    "depth": 10,
                    "sketch_width": 32,
                    "n_hashes": 2,
                    "window_size": 16,
                    "warm_up": 1,
                    "density": 0.5,
                    "seed": 9,
                },
                "stream": {
                    "seed": 54,
                    "n_events": 200,
                    "n_features": 4,
                    "outlier_scale": 1e30,
                },
            },
        ],
    ),
    "damp": (
        DAMP,
        [
            {
                "name": "defaults",
                "params": {"subsequence_length": 16},
                "series": {"seed": 271, "n_events": 700, "n_channels": 1},
            },
            {
                "name": "short_lag_late_start",
                "params": {"subsequence_length": 8, "x_lag": 64, "start_index": 40},
                "series": {"seed": 272, "n_events": 500, "n_channels": 1},
            },
            {
                "name": "smallest_lag",
                "params": {"subsequence_length": 4, "x_lag": 4, "start_index": 4},
                "series": {"seed": 273, "n_events": 300, "n_channels": 1},
            },
            {
                "name": "large_offset",
                "params": {"subsequence_length": 12, "x_lag": 100},
                "series": {
                    "seed": 274,
                    "n_events": 400,
                    "n_channels": 1,
                    "offset": 1e9,
                },
            },
            {
                # Values beyond the safe MASS range take the direct distances.
                "name": "huge_values",
                "params": {"subsequence_length": 6, "x_lag": 48},
                "series": {
                    "seed": 275,
                    "n_events": 300,
                    "n_channels": 1,
                    "scale": 1e200,
                },
            },
            {
                # Values below the safe MASS range take the direct distances;
                # min_std is absolute, so it must be smaller still.
                "name": "tiny_values",
                "params": {"subsequence_length": 6, "x_lag": 48, "min_std": 1e-300},
                "series": {
                    "seed": 276,
                    "n_events": 300,
                    "n_channels": 1,
                    "scale": 1e-160,
                },
            },
        ],
    ),
}


def record(name: str) -> None:
    """Re-record one fixture file with the importable aberrant."""
    factory, cases = CASES[name]
    recorded = []
    for case in cases:
        scores = replay(factory(**case["params"]), case)
        recorded.append({**case, "scores": scores})
    payload = {"recorded_with": f"aberrant {aberrant.__version__}", "cases": recorded}
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    with (FIXTURE_DIR / f"{name}.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    for fixture in sys.argv[1:]:
        record(fixture)
