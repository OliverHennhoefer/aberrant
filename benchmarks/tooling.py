"""Measure paired Python and Rust runs of online components.

    uv run --locked --extra rust python benchmarks/tooling.py --suites forecast
    uv run --locked --extra rust python benchmarks/tooling.py --against HEAD

Each case starts with a fresh component and the same deterministic inputs.
Time one step at a time. Compare all returned values after timing, including
every forecast lead and spread. Require exact repeats and forecast traces.
Detector scores and attribution values may differ by floating-point rounding.
The detector harness supplies fresh alternating workers, revision isolation,
confirmation rounds and sign-test intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import pickle
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aberrant import (
    calibration,
    catalog,
    compose,
    datasets,
    drift,
    evaluate,
    forecast,
    transform,
)
from aberrant.base import Pipeline
from aberrant.model import NullModel, RandomModel, ScoreEnsemble, ThresholdModel
from aberrant.model.distance import LocalOutlierFactor
from aberrant.model.sketch import LODA, RSHash

if __package__:
    from . import detectors
else:
    import detectors

type Step = Callable[[int], Any]


@dataclass(frozen=True)
class Case:
    """One deterministic sequence of component calls."""

    suite: str
    name: str
    build: Callable[[], Step]
    max_steps: int | None = None  # Batch metrics consume a full sample per call.
    score_with_state: bool = False


def _options(component: Callable[..., Any], backend: str) -> dict[str, Any]:
    if "backend" in inspect.signature(component).parameters:
        return {"backend": backend}
    if backend != "python":
        raise ValueError(f"{component.__name__} has no Rust implementation")
    # Earlier revisions predate the optional backend.
    return {}


def _component(cls: Callable[..., Any], backend: str, *args: Any, **kwargs: Any) -> Any:
    obj = cls(*args, **kwargs, **_options(cls, backend))
    if getattr(obj, "active_backend", "python") != backend:
        raise ValueError(f"{cls.__name__} did not select {backend}")
    return obj


def _forecast_step(model: Any, values: list[float], *, spaced_start: int = 0) -> Step:
    def step(i: int) -> Any:
        missing = i % 2 == 1 if i < spaced_start else i % 43 in (1, 2)
        model.learn_one(None if missing else values[i])
        return model.forecast_one()

    return step


def _score_step(
    backend: str, values: list[float], mode: str, *, dense: bool = False
) -> Step:
    levels = tuple(i / 1024 for i in range(1, 1024)) if dense else (0.025, 0.5, 0.975)
    issued = forecast.Forecast(
        0, (1,), (0.5,), (1.5,), levels, (tuple(3 * p - 1 for p in levels),)
    )
    options = _options(forecast.nonconformity, backend)

    def step(i: int) -> Any:
        score = forecast.nonconformity(issued, 1, values[i], mode, alpha=0.1, **options)
        return score, forecast.interval(issued, 1, score, mode, alpha=0.1, **options)

    return step


def _forecasts(backend: str, values: list[float]) -> Iterator[Case]:
    for cls in (forecast.SeasonalNaive, forecast.HoltWinters):
        for horizon in (1, 24):
            yield Case(
                "forecast",
                f"{cls.__name__}@{horizon}",
                lambda cls=cls, horizon=horizon: _forecast_step(
                    _component(cls, backend, season_length=24, horizon=horizon), values
                ),
            )
    yield Case(
        "forecast",
        "score_interval@cqr-dense",
        lambda: _score_step(backend, values, "cqr", dense=True),
    )
    for mode in ("absolute", "scaled", "cqr"):
        yield Case(
            "forecast",
            f"score_interval@{mode}",
            lambda mode=mode: _score_step(backend, values, mode),
        )


def _lof_ties(backend: str, events: int) -> Step:
    model = _component(LocalOutlierFactor, backend, k=3, window_size=31)
    rows = [{"a": i % 7 + 0.1, "b": i % 3 + 0.2} for i in range(events)]

    def step(i: int) -> float:
        score = model.score_one(rows[i])
        model.learn_one(rows[i])
        return score

    return step


def _loda_attribution(backend: str, events: int, width: int = 8) -> Step:
    model = _component(LODA, backend, seed=7)
    values = np.random.default_rng(42).standard_normal((events + model.warm_up, width))
    names = [f"f{i}" for i in range(width)]
    rows = [dict(zip(names, row, strict=True)) for row in values.tolist()]
    for row in rows[: model.warm_up]:
        model.learn_one(row)
    queries = rows[model.warm_up :]
    return lambda i: model.attribute_one(queries[i])


def _drift_step(detector: Any, values: list[float]) -> Step:
    def step(i: int) -> Any:
        return detector.update(values[i])

    return step


def _drift(backend: str, values: list[float]) -> Iterator[Case]:
    # Repeated upward and downward shifts exercise the restart paths.
    signal = [x + 3.0 * ((i // 500) % 2) for i, x in enumerate(values)]
    for cls, label, params in (
        (drift.ADWIN, "ADWIN", {}),
        (drift.ADWIN, "ADWIN@bounded", {"max_window_size": 256, "clock": 1}),
        (drift.KSWIN, "KSWIN", {"seed": 42}),
        (drift.CUSUM, "CUSUM", {}),
        (drift.CUSUM, "CUSUM@fixed", {"target": 0.0, "scale": 1.0}),
        (drift.PageHinkley, "PageHinkley", {}),
    ):
        yield Case(
            "drift",
            label,
            lambda cls=cls, params=params: _drift_step(
                _component(cls, backend, **params), signal
            ),
        )


def _transform_step(component: Any, values: list[float]) -> Step:
    rows = [
        {
            f"x{j}": v + values[(i + 7 * j) % len(values)] * (1.0 + j / 16)
            for j in range(16)
        }
        for i, v in enumerate(values)
    ]

    def step(i: int) -> Any:
        x = rows[i]
        result = component.transform_one(x)
        component.learn_one(x)
        return result

    return step


def _transforms(backend: str, values: list[float]) -> Iterator[Case]:
    names = [f"x{i}" for i in range(16)]
    params = {"features": names, "n_components": 4}
    for cls, options in (
        (transform.StandardScaler, {}),
        (transform.MinMaxScaler, {"clip": True}),
        (transform.RollingRobustScaler, {}),
        (transform.RandomProjection, {**params, "seed": 42}),
        (transform.IncrementalPCA, params),
    ):
        yield Case(
            "transform",
            cls.__name__,
            lambda cls=cls, options=options: _transform_step(
                _component(cls, backend, **options), values
            ),
        )

    # Seeded initialisation is separate from the per-event projection.
    def prepare() -> Step:
        options = _options(transform.RandomProjection, backend)

        def step(i: int) -> Any:
            return transform.RandomProjection(
                **params, seed=42 + i, **options
            ).random_matrix

        return step

    yield Case("transform", "RandomProjection@init", prepare)


def _sequence_step(component: Any, values: list[float]) -> Step:
    rows = [{"x": v + 2.0, "y": 0.5 * v + 3.0, "z": v * 2.0} for v in values]

    def step(i: int) -> Any:
        x = rows[i]
        component.learn_one(x)
        return component.transform_one(x)

    return step


def _sequences(backend: str, values: list[float]) -> Iterator[Case]:
    settings = [
        (transform.Lags, "Lags", {"lags": [1, 4, 12, 24]}),
        (transform.Difference, "Difference", {"lag": 12}),
        (
            transform.Difference,
            "Difference@percent",
            {"kind": "percent", "apply_to": ["x", "y"]},
        ),
        (transform.ExponentialSmoother, "ExponentialSmoother", {}),
        (transform.Deseasonalize, "Deseasonalize", {"season_length": 24}),
        (transform.Despike, "Despike", {"window_size": 64}),
    ]
    for name in (
        "sum",
        "mean",
        "std",
        "min",
        "max",
        "range",
        "median",
        "quantile",
        "iqr",
        "mad",
        "slope",
        "zscore",
        "robust_zscore",
        "rank",
        "rms",
        "skewness",
        "kurtosis",
    ):
        settings.append(
            (
                transform.RollingStatistic,
                f"RollingStatistic@{name}",
                {"window_size": 64, "statistic": name, "quantile": 0.91},
            )
        )
    for cls, label, options in settings:
        yield Case(
            "sequence",
            label,
            lambda cls=cls, options=options: _sequence_step(
                _component(cls, backend, **options), values
            ),
        )


def _feature_step(component: Any, values: list[float], kind: str) -> Step:
    rows = []
    for i, v in enumerate(values):
        row = {f"f{j}": v + j / 4 for j in range(16)}
        if kind == "missing":
            row.pop(f"f{i % 16}")
            row[f"f{(i + 7) % 16}"] = float("nan")
        if kind == "calendar":
            row["t"] = 1_650_000_000.0 + 153.25 * i
        if kind == "categorical":
            row.update({f"c{j}": str((i + j) % 11) for j in range(8)})
        rows.append(row)

    def step(i: int) -> Any:
        x = rows[i]
        result = component.transform_one(x)
        component.learn_one(x)
        return result

    return step


def _features(backend: str, values: list[float]) -> Iterator[Case]:
    names = [f"f{i}" for i in range(16)]
    categories = {f"c{i}": list(range(8)) for i in range(8)}
    for cls, options, kind in (
        (transform.Passthrough, {}, "finite"),
        (transform.Select, {"features": names[::2]}, "finite"),
        (transform.Rename, {"mapping": {k: "new_" + k for k in names[::2]}}, "finite"),
        (transform.FeatureSchemaGuard, {"features": names}, "finite"),
        (transform.SignedLog, {}, "finite"),
        (transform.CalendarFeatures, {"cycles": ["day", "week", "year"]}, "calendar"),
        (
            transform.Imputer,
            {"strategy": "mean", "features": names, "indicate": True},
            "missing",
        ),
        (transform.OneHotEncoder, {"categories": categories}, "categorical"),
        (
            transform.FrequencyEncoder,
            {"features": list(categories), "window_size": 256},
            "categorical",
        ),
    ):
        yield Case(
            "features",
            cls.__name__,
            lambda cls=cls, options=options, kind=kind: _feature_step(
                _component(cls, backend, **options), values, kind
            ),
        )


def _regression_step(model: Any, values: list[float]) -> Step:
    rows = [
        {f"x{j}": values[(i + 7 * j) % len(values)] for j in range(8)}
        for i in range(len(values))
    ]

    def step(i: int) -> Any:
        x = rows[i]
        issued = model.predict_one(x)
        model.learn_one(x, values[(i + 1) % len(values)])
        return issued

    return step


def _regressors(backend: str, values: list[float]) -> Iterator[Case]:
    for cls, options, label in (
        (forecast.RLSRegressor, {}, ""),
        (forecast.RandomFourierRegressor, {"seed": 42}, ""),
        (forecast.PassiveAggressiveRegressor, {}, ""),
        (forecast.SGDRegressor, {}, ""),
        (forecast.KNNRegressor, {}, ""),
        (forecast.KNNRegressor, {"weighted": True}, "@weighted"),
    ):
        yield Case(
            "regression",
            cls.__name__ + label,
            lambda cls=cls, options=options: _regression_step(
                _component(cls, backend, **options), values
            ),
        )


def _tree_step(component: Any, values: list[float]) -> Step:
    def step(i: int) -> Any:
        x = {
            "a": values[i],
            "b": values[(i + 7) % len(values)],
            "c": values[(i + 11) % len(values)],
        }
        value = 1.0 if values[i] > 0.0 else -1.0
        issued = component.predict_one(x)
        component.learn_one(x, value if i < len(values) // 2 else -value)
        return issued

    return step


def _trees(backend: str, values: list[float]) -> Iterator[Case]:
    for cls, params in (
        (forecast.HoeffdingTreeRegressor, {}),
        (forecast.AdaptiveRandomForestRegressor, {"n_models": 3, "seed": 42}),
    ):
        for mode in ("mean", "linear", "adaptive"):
            yield Case(
                "trees",
                f"{cls.__name__}@{mode}",
                lambda cls=cls, params=params, mode=mode: _tree_step(
                    _component(cls, backend, leaf_prediction=mode, **params), values
                ),
            )


def _recursive(backend: str, values: list[float]) -> Iterator[Case]:
    for cls, options in (
        (forecast.AutoRegressive, {"order": 4, "difference": 1}),
        (
            forecast.EchoStateForecaster,
            {"seed": 42, "n_reservoir": 32, "leak_rate": 0.7},
        ),
    ):
        for horizon in (1, 24):
            yield Case(
                "recursive",
                f"{cls.__name__}@{horizon}",
                lambda cls=cls, options=options, horizon=horizon: _forecast_step(
                    _component(cls, backend, horizon=horizon, **options), values
                ),
            )


def _kalman(backend: str, values: list[float]) -> Iterator[Case]:
    for label, options in (
        ("level", {"horizon": 1}),
        (
            "seasonal",
            {"horizon": 24, "season_length": 24, "harmonics": 4, "slope_ratio": 0.001},
        ),
    ):
        for mode, learn in (("learned", True), ("fixed", False)):
            yield Case(
                "kalman",
                f"kalman@{label}-{mode}",
                lambda options=options, learn=learn: _forecast_step(
                    _component(
                        forecast.KalmanForecaster,
                        backend,
                        learn_ratios=learn,
                        **options,
                    ),
                    values,
                    # Spread the first observations over a full season so
                    # the diffuse filter can separate neighboring harmonics.
                    spaced_start=options.get("season_length", 0),
                ),
            )


def _nested(backend: str, values: list[float]) -> Iterator[Case]:
    def lag(horizon: int, child: str) -> Step:
        base = _component(forecast.RLSRegressor, child)
        model = _component(
            forecast.LagForecaster,
            backend,
            base,
            horizon=horizon,
            order=4,
            difference=1,
            season_length=12,
            seasonal_order=1,
            harmonics=1,
        )
        return _forecast_step(model, values)

    def ensemble(horizon: int, child: str) -> Step:
        models = [
            _component(cls, child, horizon=horizon, season_length=12)
            for cls in (forecast.SeasonalNaive, forecast.HoltWinters)
        ]
        model = _component(forecast.EnsembleForecaster, backend, models)
        return _forecast_step(model, values)

    for recipe in (lag, ensemble):
        for horizon in (1, 24):
            for label, child in (("wrapper", "python"), ("all", backend)):
                yield Case(
                    "nested",
                    f"{recipe.__name__}@{horizon}-{label}",
                    lambda recipe=recipe, horizon=horizon, child=child: recipe(
                        horizon, child
                    ),
                )


def _calibration_step(model: Any, values: list[float]) -> Step:
    def step(i: int) -> Any:
        threshold = model.predict(i)
        if i >= 3:
            model.update(i - 3, values[i - 3])
        return threshold

    return step


def _history_step(model: Any, values: list[float]) -> Step:
    def step(i: int) -> Any:
        model.push(values[i])
        return model.conformal_quantile(0.95), model.spread(200), model.recent_range(25)

    return step


def _calibrators(backend: str, values: list[float]) -> Iterator[Case]:
    for method in calibration.CALIBRATORS:
        yield Case(
            "calibration",
            f"calibration@{method}",
            lambda method=method: _calibration_step(
                _component(calibration.ScoreCalibrator, backend, method, alpha=0.1),
                values,
            ),
        )
    for window in (100, 1024):
        yield Case(
            "calibration",
            f"history@{window}",
            lambda window=window: _history_step(
                _component(calibration.ScoreHistory, backend, window), values
            ),
        )


def _extreme(backend: str, values: list[float]) -> Iterator[Case]:
    for method in ("spot", "dspot"):
        for window in (100, 1024):
            yield Case(
                "extreme",
                f"{method}@{window}",
                lambda method=method, window=window: _calibration_step(
                    _component(
                        calibration.ScoreCalibrator,
                        backend,
                        method,
                        alpha=0.001,
                        window_size=window,
                        level=0.98,
                    ),
                    values,
                ),
            )


def _prequential_step(backend: str, values: list[float], width: int) -> Step:
    evaluator = _component(
        evaluate.PrequentialEvaluator,
        backend,
        NullModel(backend="python"),
        measure_time=False,
    )
    rows = [{f"x{j}": v + j for j in range(width)} for v in values]

    def step(i: int) -> Any:
        return evaluator.update(rows[i], i % 2)

    return step


def _ranking_step(backend: str, size: int) -> Step:
    evaluator = _component(
        evaluate.PrequentialEvaluator,
        backend,
        RandomModel(seed=42, backend="python"),
        measure_time=False,
        metrics=True,
        metric_window_size=size,
    )
    for i in range(size):
        evaluator.update({"x": float(i)}, int(i % 17 < 3))
    return lambda i: evaluator.result()


def _range_step(backend: str, size: int, margin: int) -> Step:
    rng = np.random.default_rng(42)
    labels = (np.arange(size) % 72 < 5).astype(float)
    scores = np.round(rng.standard_normal(size) + labels, 1)
    options = _options(evaluate.vus, backend)
    return lambda i: evaluate.vus(labels, scores, window_size=margin, **options)


def _evaluation(backend: str, values: list[float]) -> Iterator[Case]:
    for width in (2, 32):
        yield Case(
            "evaluation",
            f"prequential@{width}",
            lambda width=width: _prequential_step(backend, values, width),
        )
    for size in (128, 4096):
        yield Case(
            "evaluation",
            f"ranking@{size}",
            lambda size=size: _ranking_step(backend, size),
            max_steps=16,
        )
    for size, margin in ((512, 24), (4096, 100)):
        yield Case(
            "evaluation",
            f"vus@{size}",
            lambda size=size, margin=margin: _range_step(backend, size, margin),
            max_steps=1,
        )


def _forecast_evaluation(backend: str, values: list[float]) -> Iterator[Case]:
    def build(horizon: int, child: str) -> Step:
        base = _component(
            forecast.SeasonalNaive, child, horizon=horizon, season_length=12
        )
        evaluator = _component(
            evaluate.ForecastEvaluator,
            backend,
            base,
            season_length=12,
            measure_time=False,
        )

        def step(i: int) -> Any:
            row = evaluator.update(None if i % 43 in (1, 2) else values[i])
            return row, evaluator.result() if i == len(values) - 1 else None

        return step

    for horizon in (1, 24, 96):
        for label, child in (("wrapper", "python"), ("all", backend)):
            yield Case(
                "forecast_evaluation",
                f"lead_errors@{horizon}-{label}",
                lambda horizon=horizon, child=child: build(horizon, child),
            )


def _replay(backend: str, size: int, width: int, dtype: str) -> Step:
    # Construct once, outside the timed iteration. Use Fortran order like Shuttle.
    values = np.arange(size * width).astype(dtype).reshape((width, size)).T
    stream = _component(
        datasets.SyntheticStream, backend, values, np.arange(size) % 2, ()
    )
    events = iter(stream)
    return lambda i: next(events)


def _generate(backend: str, size: int, width: int) -> Step:
    options = _options(datasets.synthetic, backend)

    def step(i: int) -> Any:
        stream = datasets.synthetic(
            seed=42 + i, n_samples=size, n_features=width, **options
        )
        return stream.arrays(), stream.anomalies

    return step


def _datasets(backend: str, values: list[float]) -> Iterator[Case]:
    for width, dtype in ((3, "float64"), (9, "int16"), (32, "float32")):
        yield Case(
            "datasets",
            f"replay@{width}-{dtype}",
            lambda width=width, dtype=dtype: _replay(
                backend, len(values), width, dtype
            ),
        )
    for width in (3, 32):
        yield Case(
            "datasets",
            f"synthetic@5000x{width}",
            lambda width=width: _generate(backend, 5000, width),
            max_steps=3,
        )


def _pipeline_step(
    backend: str, child: str, values: list[float], width: int, branched: bool
) -> Step:
    names = [f"x{i}" for i in range(width)]
    events = [{name: v + (j % 4) / 10 for j, name in enumerate(names)} for v in values]
    terminal = ThresholdModel(backend=child, ceiling=1.5)
    scaler = transform.StandardScaler(backend=child)
    if branched:
        nodes = [
            compose.GraphNode(
                "left", transform.Select(backend=child, features=names[::2])
            ),
            compose.GraphNode(
                "right", transform.Select(backend=child, features=names[1::2])
            ),
            compose.GraphNode("scaled", scaler, "left"),
            compose.MergeNode("full", ("scaled", "right")),
        ]
        model = _component(compose.GraphPipeline, backend, nodes, terminal, "full")
    else:
        prefix = _component(
            Pipeline, backend, transform.SignedLog(backend=child), scaler
        )
        model = _component(Pipeline, backend, prefix, terminal)

    def step(i: int) -> Any:
        x = events[i]
        score = model.score_one(x)
        model.learn_one(x)
        return score, model.readiness, getattr(model, "last_learning_outcome", None)

    return step


def _pipelines(backend: str, values: list[float]) -> Iterator[Case]:
    for width in (2, 32):
        for kind in ("linear", "graph"):
            for label, child in (("wrapper", "python"), ("all", backend)):
                yield Case(
                    "pipelines",
                    f"{kind}@{width}-{label}",
                    lambda width=width, kind=kind, child=child: _pipeline_step(
                        backend, child, values, width, kind == "graph"
                    ),
                    score_with_state=True,
                )


def _catalog_step(backend: str, values: list[float], kind: str, cold: bool) -> Step:
    # Old checkouts require an explicit parameter on every level.
    options = _options(catalog.DetectorConfig.build, backend)

    def member(name: str, **params: Any) -> dict[str, Any]:
        if not options:
            params["backend"] = "python"
        return {"id": name, "params": params}

    if kind == "score":
        model = member(
            "score_ensemble",
            models=[member("random", seed=7), member("knn", k=5)],
            warm_up=8,
        )
    else:
        lag = member("lag_forecaster", regressor=member("rls_regressor"))
        ensemble = member(
            "ensemble_forecaster",
            forecasters=[lag, member("seasonal_naive", season_length=12)],
        )
        model = member("residual_detector", target="y", model=ensemble)
    config = catalog.DetectorConfig(catalog.ComponentConfig.from_mapping(model))
    plan = config.resolve()

    def build() -> Any:
        return plan.build(**options)

    sample = build()
    nested = (
        [sample, *sample.models]
        if kind == "score"
        else [
            sample,
            sample.model,
            *sample.model.forecasters,
            sample.model.forecasters[0].regressor,
        ]
    )
    if any(c.active_backend != backend for c in nested):
        raise ValueError(f"{kind} did not pin all nested components")
    if cold:
        return lambda i: build().readiness

    def step(i: int) -> Any:
        event = {"y": values[i]}
        score = sample.score_one(event)
        sample.learn_one(event)
        return score, sample.readiness

    return step


def _catalog_cases(backend: str, values: list[float]) -> Iterator[Case]:
    for kind in ("score", "residual"):
        for mode in ("build", "stream"):
            yield Case(
                "catalog",
                f"catalog_{kind}@{mode}",
                lambda kind=kind, mode=mode: _catalog_step(
                    backend, values, kind, mode == "build"
                ),
                max_steps=64 if mode == "build" else None,
                score_with_state=mode == "stream",
            )


def _history_member(backend: str, name: str) -> Any:
    if name.startswith("lof"):
        window = 1000 if name == "lof-1000" else 31
        return LocalOutlierFactor(k=3, window_size=window, backend=backend)
    if name == "loda":
        return LODA(warm_up=10, seed=7, backend=backend)
    return RSHash(warm_up=10, n_members=4, seed=7, backend=backend)


def _decision_step(backend: str, events: int, name: str, filtered: bool) -> Step:
    evaluator = _component(
        evaluate.PrequentialEvaluator,
        backend,
        _history_member(backend, name),
        warm_up=27,
        learn_filter=(lambda x, score: score is None or score <= 1.0)
        if filtered
        else None,
        learn_policy_name="inlier" if filtered else None,
        metrics=not filtered,
        measure_time=False,
    )
    rows = [{"a": i % 7 + 0.1, "b": i % 3 + 0.2} for i in range(events)]
    return lambda i: evaluator.update(rows[i], int(i % 3 == 0))


def _ensemble_history(backend: str, events: int, name: str) -> Step:
    model = ScoreEnsemble(
        [_history_member(backend, name), NullModel(backend=backend)],
        normalize="rank" if name.startswith("lof") else "zscore",
        window_size=64,
        warm_up=5,
        backend=backend,
    )
    if name == "lof-1000":
        points = np.random.default_rng(42).integers(20, size=(events, 3)).astype(float)
        rows = [dict(zip("abc", row, strict=True)) for row in points.tolist()]
    else:
        rows = [{"a": i % 7 + 0.1, "b": i % 3 + 0.2} for i in range(events)]

    def step(i: int) -> Any:
        score = model.score_one(rows[i])
        # These values enter the history on learn. Check them exactly.
        stored = model._scored[1]
        model.learn_one(rows[i])
        return score, stored, model.readiness

    return step


def cases(backend: str, events: int) -> Iterator[Case]:
    rng = np.random.default_rng(42)
    values = (
        np.sin(np.arange(events) * np.pi / 12) + rng.normal(0.0, 0.1, events)
    ).tolist()
    yield from _forecasts(backend, values)
    yield Case("parity", "lof@ties", lambda: _lof_ties(backend, events))
    yield Case("parity", "loda@attribute", lambda: _loda_attribution(backend, events))
    yield Case("parity", "loda@256", lambda: _loda_attribution(backend, events, 256))
    yield from _drift(backend, values)
    yield from _transforms(backend, values)
    yield from _sequences(backend, values)
    yield from _features(backend, values)
    yield from _regressors(backend, values)
    yield from _trees(backend, values)
    yield from _recursive(backend, values)
    yield from _kalman(backend, values)
    yield from _nested(backend, values)
    yield from _calibrators(backend, values)
    yield from _extreme(backend, values)
    yield from _evaluation(backend, values)
    yield Case(
        "decisions", "filter@lof", lambda: _decision_step(backend, events, "lof", True)
    )
    for name in ("lof", "loda", "rshash"):
        yield Case(
            "decisions",
            f"metrics@{name}",
            lambda name=name: _decision_step(backend, events, name, False),
        )
    yield from _forecast_evaluation(backend, values)
    yield from _datasets(backend, values)
    yield from _pipelines(backend, values)
    yield from _catalog_cases(backend, values)
    for name in ("lof", "lof-1000", "loda", "rshash"):
        yield Case(
            "history",
            f"history@{name}",
            lambda name=name: _ensemble_history(backend, events, name),
            score_with_state=True,
        )


def _trace(results: list[Any]) -> str:
    """Hash each output independently of object sharing across steps."""
    digest = hashlib.sha256()
    for result in results:
        digest.update(pickle.dumps(result, protocol=5))
    return digest.hexdigest()


def _measure(
    case: Case, events: int, min_seconds: float, *, include_scores: bool = False
) -> dict[str, Any]:
    if case.max_steps is not None:
        events = min(events, case.max_steps)
    samples = []
    first = None
    duration = 0
    while not samples or (
        duration < min_seconds * 1e9 and len(samples) < detectors.MAX_RUNS
    ):
        step = case.build()
        elapsed = np.empty(events, dtype=np.int64)
        results = [None] * events
        clock = time.perf_counter_ns
        for i in range(events):
            start = clock()
            output = step(i)
            elapsed[i] = clock() - start
            results[i] = output
        trace = _trace(results)
        if first is not None and trace != first:
            raise ValueError(f"nonrepeatable output in {case.name}")
        first = trace
        duration += int(elapsed.sum())
        samples.append(elapsed)
    rates = [events * 1e9 / int(v.sum()) for v in samples]
    row = {
        "case": case.name,
        "suite": case.suite,
        "steps": events,
        "events_per_second": statistics.median(rates),
        "p99_us": float(np.percentile(np.concatenate(samples), 99) / 1000),
        "trace": first,
        "runs": len(samples),
    }
    if include_scores and case.suite == "parity":
        row["scores"] = results
    elif include_scores and case.score_with_state:
        row["scores"] = [step[0] for step in results]
        row["state_trace"] = _trace([step[1:] for step in results])
    return row


def _select(args: argparse.Namespace) -> list[Case]:
    suites = {s.strip() for s in args.suites.split(",")} if args.suites else set()
    names = {s.strip() for s in args.cases.split(",")} if args.cases else set()
    selected = [
        c
        for c in cases(args.backend, args.events)
        if (not suites or c.suite in suites) and (not names or c.name in names)
    ]
    if len({c.name for c in selected}) != len(selected):
        raise ValueError("benchmark case names must be unique")
    if (
        not selected
        or suites - {c.suite for c in selected}
        or names - {c.name for c in selected}
    ):
        raise ValueError("unknown or empty suite or case selection")
    return selected


def _worker(args: argparse.Namespace) -> int:
    selected = _select(args)
    print(
        json.dumps({"jobs": len(selected), "environment": detectors.environment()}),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        row = _measure(
            selected[request["job"]],
            args.events,
            request["min_seconds"],
            include_scores=request["include_scores"],
        )
        print(json.dumps(row), flush=True)
    return 0


def _summary(rows: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    summary = []
    for i, job in enumerate(rows["base"][0]):
        pair = [
            [run[i] for run in rows[side]] + rows[side + "_extra"][i]
            for side in ("base", "candidate")
        ]
        if len({(r["suite"], r["case"]) for runs in pair for r in runs}) != 1:
            raise ValueError("benchmark workers selected different cases")
        exact = len({r["trace"] for runs in pair for r in runs}) == 1
        repeatable = all(len({r["trace"] for r in runs}) == 1 for runs in pair)
        same_state = pair[0][0].get("state_trace") == pair[1][0].get("state_trace")
        equal = repeatable and same_state and pair[1][0].get("close_scores", exact)
        timing = detectors._timing(*pair, args)
        rates = [
            statistics.median(r["events_per_second"] for r in runs) for runs in pair
        ]
        ratio, lo, hi, direction = timing["speed"]
        latency, lat_low, lat_high, lat_direction = timing["p99 latency"]
        summary.append(
            {
                "case": job["case"],
                "suite": job["suite"],
                "python": rates[0],
                "rust": rates[1],
                "ratio": ratio,
                "low": lo,
                "high": hi,
                "p99_ratio": latency,
                "p99_low": lat_low,
                "p99_high": lat_high,
                "p99_direction": lat_direction,
                "direction": direction,
                "same": equal,
                "exact": exact,
                "rounds": len(pair[0]),
            }
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", default="", help="comma-separated component suites")
    parser.add_argument("--cases", default="", help="comma-separated exact case names")
    parser.add_argument("--events", type=int, default=3000)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--min-seconds", type=float, default=0.02)
    parser.add_argument(
        "--against", help="compare an earlier Python revision with current Rust"
    )
    parser.add_argument(
        "--json", help="write every paired timing and complete-trace hash"
    )
    parser.add_argument(
        "--forbid-slower",
        action="store_true",
        help="also fail on a confirmed loss of speed or increase in p99 latency",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list matching suites and case names without running them",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--backend",
        default="python",
        choices=("rust", "python"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.rounds < 6 or args.events < 1 or not 0 <= args.min_seconds < float("inf"):
        parser.error(
            "need at least six rounds, positive events and a finite nonnegative minimum duration"
        )
    if args.worker:
        return _worker(args)
    try:
        selected = _select(args)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for case in selected:
            print(case.suite, case.name, sep="\t")
        return 0
    root = Path(__file__).resolve().parent.parent
    args.compare_backends = not args.against
    args.memory = args.pareto = False
    args.min_gain, args.latency_tolerance = 0.05, 0.25
    child = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--suites",
        args.suites,
        "--cases",
        args.cases,
        "--events",
        str(args.events),
    ]
    commands = {
        "base": [*child, "--backend", "python"],
        "candidate": [*child, "--backend", "rust"],
    }
    rows = detectors._alternate(root, commands, args, args.min_seconds)
    if rows is None:
        return 2
    checks = _summary(rows, args)
    if args.json:
        detectors._write_json(
            args.json,
            {
                "environment": detectors.environment(),
                "events": args.events,
                "base": detectors._git("rev-parse", "--short", args.against)
                if args.against
                else detectors._candidate_id(root),
                "candidate": detectors._candidate_id(root),
                "rows": rows,
                "checks": checks,
            },
        )
    print(
        "| Case | Python steps/s | Rust steps/s | Speedup | 95% interval | p99 change | Pairs | Outputs |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for item in checks:
        outputs = "same" if item["exact"] else "close"
        print(
            f"| {item['case']} | {item['python']:,.0f} | {item['rust']:,.0f} | {item['ratio']:.2f}× "
            f"| {item['low']:.2f}×–{item['high']:.2f}× | {item['p99_ratio'] - 1:+.1%} "
            f"| {item['rounds']} | {outputs if item['same'] else 'different'} |"
        )
    return int(
        any(
            not item["same"]
            or (
                args.forbid_slower
                and (item["direction"] < 0 or item["p99_direction"] < 0)
            )
            for item in checks
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
