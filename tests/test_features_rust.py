"""Schema, timestamp, missing-value and categorical transforms."""

import math
import pickle
from collections import UserDict
from datetime import timedelta, timezone

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.transform import (
    CalendarFeatures,
    FeatureSchemaGuard,
    FrequencyEncoder,
    Imputer,
    OneHotEncoder,
    Passthrough,
    Rename,
    Select,
    SignedLog,
)
from tests.backend_helpers import switch_backend

_NUMERIC = [
    (FeatureSchemaGuard, {}),
    (FeatureSchemaGuard, {"features": ["z", "x", "y"]}),
    (SignedLog, {}),
    (SignedLog, {"apply_to": ["y", "x"]}),
    (Passthrough, {}),
    (Rename, {"mapping": {"x": "b", "z": "c"}}),
    (Select, {"features": ["y", "z"]}),
]
_CATEGORICAL = [
    (OneHotEncoder, {"categories": {"name": ["red", "blue"], "group": [1, 2, "-1"]}}),
    (FrequencyEncoder, {"features": ["name", "group"]}),
    (FrequencyEncoder, {"features": ["name", "group"], "window_size": 7}),
]


def _equal(left, right):
    assert list(left) == list(right)
    for key in left:
        if isinstance(left[key], float):
            assert left[key].hex() == right[key].hex()
        else:
            assert left[key] == right[key]


@pytest.mark.parametrize(("cls", "params"), _NUMERIC)
def test_projection_order_coercion_and_signed_logs(cls, params, monkeypatch):
    pytest.importorskip("aberrant_rs")
    native = cls(**params)
    reference = cls(backend="python", **params)
    assert native.active_backend == "rust"
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(410, 3))
    rows[0] = [0.0, -0.0, np.nextafter(0.0, 1.0)]
    rows[190:210] *= 1e290
    for i, values in enumerate(rows.tolist()):
        if i in (0, 5, 109, 120):
            native = switch_backend(native, monkeypatch)
        names = "xyz" if i % 2 else "yzx"
        x = dict(zip(names, values, strict=True))
        if i % 9 == 2:
            x = UserDict(x)
        if i % 11 == 3:
            x["z"] = str(x["z"])
            if cls is FeatureSchemaGuard:
                # The schema guard deliberately rejects numeric strings.
                for guard in (native, reference):
                    before = pickle.dumps(guard)
                    with pytest.raises(
                        ValidationError, match="Feature 'z' must be numeric"
                    ):
                        guard.transform_one(x)
                    with pytest.raises(
                        ValidationError, match="Feature 'z' must be numeric"
                    ):
                        guard.learn_one(x)
                    assert before == pickle.dumps(guard)
                continue
        assert native.readiness == reference.readiness
        _equal(native.transform_one(x), reference.transform_one(x))
        native.learn_one(x)
        reference.learn_one(x)
    before = pickle.dumps(native)
    with pytest.raises(ValidationError):
        native.learn_one({"x": 1.0, "y": 0.0, "z": math.inf})
    assert before == pickle.dumps(native)


@pytest.mark.parametrize(
    "zone",
    ["UTC", timezone(timedelta(hours=5, minutes=30)), timezone(timedelta(hours=-6))],
)
def test_calendar_leap_centuries_and_subsecond_timestamps(zone):
    pytest.importorskip("aberrant_rs")
    params = {"timezone": zone, "cycles": ["year", "day", "week"]}
    native = CalendarFeatures(**params, backend="rust")
    reference = CalendarFeatures(**params, backend="python")
    for ts in [
        -2203891200.0,
        -0.123456,
        0.0,
        951825600.0,
        1709164800.0,
        4107542400.0,
        *np.random.default_rng(5).uniform(0, 3e9, 513).tolist(),
    ]:
        x = {"a": 1.0, "t": ts, "b": 2.0}
        _equal(native.transform_one(x), reference.transform_one(x))
    with pytest.raises(ValidationError, match="already exist"):
        native.transform_one({"t": 1.0, "t_week_sin": 0.0})


def test_calendar_falls_back_on_missing_keys_and_impossible_dates():
    rs = pytest.importorskip("aberrant_rs")
    assert rs.calendar_features({}, "t", (2000, 2, 29, 1), 0.0, ["year"]) is None
    row = {"t": 1.0}
    assert rs.calendar_features(row, "t", (1900, 2, 29, 3), 0.0, ["year"]) is None
    assert row == {"t": 1.0}


@pytest.mark.parametrize(("cls", "params"), _CATEGORICAL)
def test_unknown_missing_evicted_and_large_categories(cls, params, monkeypatch):
    pytest.importorskip("aberrant_rs")
    reference = cls(backend="python", **params)
    native = cls(**params)
    assert native.active_backend == "rust"
    values = [
        1,
        1.0,
        -0.0,
        2**73,
        True,
        -1,
        None,
        math.nan,
        2.0,
        2.0**95,
        4,
        1,
        1,
        2,
        "3",
    ]
    for i in range(209):
        if i in (42, 62):
            native = switch_backend(native, monkeypatch)
        x = {"group": values[i % len(values)], "number": 2.0}
        if i % 4:
            x["name"] = ("red", "blue", "other", "yellow", "☃")[i % 5]
        if i % 5 == 1:
            x.pop("group")
        _equal(native.transform_one(x), reference.transform_one(x))
        native.learn_one(x)
        reference.learn_one(x)
        if cls is FrequencyEncoder:
            assert native._counts == reference._counts
            assert native._totals == reference._totals
            assert native._recent == reference._recent
    before = pickle.dumps(native)
    with pytest.raises(ValidationError, match="category"):
        native.learn_one({"name": "red", "group": 1.5})
    assert before == pickle.dumps(native)


@pytest.mark.parametrize("strategy", ["last", "mean", "constant"])
@pytest.mark.parametrize("indicate", [True, False])
@pytest.mark.parametrize("declared", [True, False])
def test_imputation_sparse_rollback_and_checkpoints(
    strategy, indicate, declared, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    params = {
        "strategy": strategy,
        "indicate": indicate,
        "features": ["x", "y", "z"] if declared else None,
    }
    reference = Imputer(backend="python", **params)
    native = Imputer(**params)
    for i, row in enumerate(np.random.default_rng(3).normal(size=(151, 3)).tolist()):
        if i in (17, 29):
            native = switch_backend(native, monkeypatch)
        x = dict(zip("xyz", row, strict=True))
        if i % 5 == 1:
            x.pop("z")
        if i % 3 == 2:
            x["x"] = None
        if not i % 7:
            x["y"] = math.nan
        if i % 4 == 1:
            x["y"] = "4.3"
        _equal(native.transform_one(x), reference.transform_one(x))
        if i % 13 == 3:
            before = pickle.dumps(native)
            with (
                pytest.raises(RuntimeError, match="abort"),
                native.learning_transaction(x),
            ):
                native.learn_one(x)
                raise RuntimeError("abort")
            assert pickle.dumps(native) == before
        native.learn_one(x)
        reference.learn_one(x)
        assert native.readiness == reference.readiness
        assert native._mean == reference._mean
        assert native._last == reference._last
        assert native._count == reference._count


@pytest.mark.parametrize(
    ("cls", "params"), _NUMERIC + _CATEGORICAL + [(Imputer, {}), (CalendarFeatures, {})]
)
def test_optional_dependency(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="other", **params)
