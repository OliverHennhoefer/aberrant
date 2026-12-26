"""Bit-exact rolling features, application-held states and rollback."""

import math
import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.exceptions import ValidationError
from aberrant.transform import (
    Deseasonalize,
    Despike,
    Difference,
    ExponentialSmoother,
    Lags,
    RollingStatistic,
)
from aberrant.transform._sequence import _STATISTIC
from tests.backend_helpers import switch_backend

_CASES = [
    (Lags, {"lags": [1, 4, 9]}),
    (Difference, {"lag": 3}),
    (Difference, {"kind": "percent"}),
    (ExponentialSmoother, {"span": 4}),
    (Deseasonalize, {"season_length": 7, "memory": 6}),
    (Despike, {"window_size": 15}),
    *(
        (RollingStatistic, {"statistic": s, "window_size": 24, "quantile": 0.04})
        for s in _STATISTIC
    ),
]


@pytest.mark.parametrize(("cls", "params"), _CASES)
def test_scalar_step_and_external_histories(cls, params):
    pytest.importorskip("aberrant_rs")
    native = cls(**params, backend="rust")
    reference = cls(**params, backend="python")
    state = reference.initial_state()
    values = np.random.default_rng(42).standard_normal(312)
    values[13:49] = 0.5
    values[51:132] += 1e14
    values[160:190] *= 1e-200
    for value in values.tolist():
        previous = pickle.dumps(state)
        expected = reference.step(state, value)
        actual = native.step(state, value)
        assert actual == expected
        assert pickle.dumps(state) == previous
        state = actual[0]
        assert native.valid_state(state)
        assert reference.valid_state(state)


@pytest.mark.parametrize(("cls", "params"), _CASES)
@pytest.mark.parametrize("apply_to", [None, ["a", "b"]])
def test_multivariate_rollback_and_portable_histories(
    cls, params, apply_to, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    native = cls(**params, apply_to=apply_to)
    reference = cls(**params, apply_to=apply_to, backend="python")
    assert native.active_backend == "rust"
    values = np.random.default_rng(42).standard_normal((176, 3))
    values[18:60, 0] = 2.5
    for i, (a, b, c) in enumerate(values.tolist()):
        if i in (0, 5, 111, 118):
            native = switch_backend(native, monkeypatch)
        event = {"b": b, "a": a}
        if i % 3:
            event["extra"] = c
        assert native.readiness == reference.readiness
        assert list(native.transform_one(event).items()) == list(
            reference.transform_one(event).items()
        )
        if i % 29 == 0:
            previous = pickle.dumps(native)
            with (
                pytest.raises(RuntimeError, match="downstream"),
                native.learning_transaction(event),
            ):
                native.learn_one(event)
                raise RuntimeError("downstream")
            assert pickle.dumps(native) == previous
        native.learn_one(event)
        reference.learn_one(event)
        assert native._states == reference._states
        assert native.transform_one(event) == reference.transform_one(event)
        if i % 13 == 0:
            assert native.transform_one(event) == reference.transform_one(event)
    native.reset()
    assert native.readiness == reference.clone().readiness


@pytest.mark.parametrize(("cls", "params"), _CASES[:7])
def test_sequence_optional_dependency(cls, params, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert cls(**params).active_backend == "python"
    with pytest.raises(ImportError):
        cls(backend="rust", **params)
    with pytest.raises(ValueError, match="backend"):
        cls(backend="bad", **params)


@pytest.mark.parametrize(
    ("cls", "params", "initial", "later"),
    [
        (Difference, {"kind": "percent"}, {"x": 0.0}, {"x": 2.0}),
        (Difference, {}, {"x": 1.7e308}, {"x": -1.7e308}),
        (RollingStatistic, {"statistic": "sum"}, {"x": 1.7e308}, {"x": 1.7e308}),
        (RollingStatistic, {"statistic": "sum"}, {"x": 0.0}, {"x": math.nan}),
        (Lags, {}, {"x": 1.0}, {"x": 2.0, "x_lag1": 1.0}),
        (ExponentialSmoother, {"apply_to": ["x"]}, {"x": 1.0}, {"y": 2.0}),
    ],
)
def test_first_failure_has_the_same_feature_and_reason(cls, params, initial, later):
    pytest.importorskip("aberrant_rs")
    errors = []
    for impl in ("python", "rust"):
        component = cls(backend=impl, **params)
        component.learn_one(initial)
        before = pickle.dumps(component)
        with pytest.raises(ValidationError) as raised:
            component.learn_one(later)
        errors.append(str(raised.value))
        assert before == pickle.dumps(component)
    assert errors[0] == errors[1]


def test_deseasonalize_can_continue_python_length_counters():
    pytest.importorskip("aberrant_rs")
    count = 2**150
    state = (count, (2.0, -3.0), (1.0, 4.0), (count // 2,) * 2)
    reference = Deseasonalize(season_length=2, backend="python")
    native = Deseasonalize(season_length=2, backend="rust")
    assert native.valid_state(state)
    assert native.step(state, 4.0) == reference.step(state, 4.0)

    for component in (native, reference):
        component._states["x"] = state
        component._seen["x"] = count
        component.learn_one({"x": 4.0})
    assert native._states == reference._states
    assert native.transform_one({"x": 4.0}) == reference.transform_one({"x": 4.0})


@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (Lags, {"lags": [1, 2**150]}),
        (Deseasonalize, {"season_length": 2, "memory": 2**150}),
    ],
)
def test_configuration_beyond_native_integer_limits(cls, params):
    pytest.importorskip("aberrant_rs")
    native = cls(backend="rust", **params)
    reference = cls(backend="python", **params)
    assert native.active_backend == "python"
    for x in (2.0, 3.0, 5.0, 8.0):
        event = {"x": x}
        native.learn_one(event)
        reference.learn_one(event)
        assert native.transform_one(event) == reference.transform_one(event)
        assert native._states == reference._states


def test_sequence_subclass_overrides_are_respected():
    pytest.importorskip("aberrant_rs")

    class CustomLags(Lags):
        def _names(self, feature: str) -> tuple[str, ...]:
            return tuple(f"{feature}_custom_{lag}" for lag in self.lags)

    custom = CustomLags(lags=[1], backend="auto")
    assert custom.active_backend == "python"
    custom.learn_one({"x": 2.0})
    assert custom.transform_one({"x": 5.0}) == {"x": 5.0, "x_custom_1": 2.0}
