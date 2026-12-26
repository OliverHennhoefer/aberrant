"""Online linear regression by recursive least squares."""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.validation import (
    FeatureSchema,
    PreparedFeatures,
    coerce_event_number,
    coerce_finite_number,
)
from aberrant.base._backend import BackendSupport
from aberrant.base.forecast import Forecast
from aberrant.base.protocols import FeatureMap
from aberrant.base.readiness import Readiness
from aberrant.forecast._arithmetic import blend
from aberrant.forecast.base import BaseRegressor, check_spread_parameters


def with_intercept(values: np.ndarray) -> np.ndarray:
    """Append a constant column to a dense one-dimensional design."""
    design = np.empty(values.size + 1, dtype=np.float64)
    design[:-1] = values
    design[-1] = 1.0
    return design


def rls_update(
    weights: np.ndarray,
    covariance: np.ndarray,
    z: np.ndarray,
    target: float,
    forgetting: float,
    *,
    rust: ModuleType | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """One recursive least-squares step: the prior error and the new state.

    Raises OverflowError, before anything changes, when the step is not
    representable.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        error = target - float(weights @ z)
        pz = covariance @ z
        denominator = forgetting + float(z @ pz)
        gain = pz / denominator
        new_weights = weights + gain * error
        # Joseph form (I - k z')P(I - k z')' + lambda k k', in two rank-one
        # steps: it stays positive where P - k (Pz)' cancels to zero.
        if rust is not None:
            if not (math.isfinite(error) and math.isfinite(denominator)):
                raise OverflowError("Regression arithmetic exceeds the float range")
            new_covariance = np.empty_like(covariance)
            rust.rls_reduce(covariance, gain, pz, new_covariance)
            reduced_z = new_covariance @ z
            rust.rls_finish(new_covariance, reduced_z, gain, forgetting, new_weights)
            return error, new_weights, new_covariance
        buf = np.outer(gain, pz)
        new_covariance = covariance - buf
        reduced_z = new_covariance @ z
        np.outer(reduced_z, gain, out=buf)
        new_covariance -= buf
        np.outer(gain, gain, out=buf)
        buf *= forgetting
        new_covariance += buf
        new_covariance /= forgetting
        new_covariance += new_covariance.T
        new_covariance *= 0.5
    if not (
        math.isfinite(error)
        and math.isfinite(denominator)
        and np.isfinite(new_weights).all()
        and np.isfinite(new_covariance).all()
    ):
        raise OverflowError("Regression arithmetic exceeds the float range")
    return error, new_weights, new_covariance


class RLSRegressor(BackendSupport, BaseRegressor):
    """Predict a target linearly from covariates, by recursive least squares.

    Each event updates the weights exactly as a least-squares refit with
    geometrically faded event weights would, at O(d^2) cost for ``d``
    coefficients. The covariate names are fixed by the first learned event.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        forgetting: Weight factor in (0, 1] applied to past events at every
            update. 1 weighs all events equally; 0.999 remembers roughly the
            last 1,000.
        delta: Positive initial variance of the coefficients. Larger values
            mean a weaker prior towards zero.
        fit_intercept: Whether to learn a constant term.
        residual_alpha: Weight of each new absolute error in the faded mean
            absolute error that gives the spread, in (0, 1].
        min_scale: Positive floor for the reported spread, in target units.

    Notes:
        Once ``d`` events are learned, each further event's error is measured
        against the prediction made before learning it, and the faded mean
        absolute error of those errors is the reported spread. The model is
        ready after the first such error, at ``d + 1`` events. With
        ``forgetting < 1`` and covariates that stop varying, the coefficient
        covariance can grow without bound; keep inputs informative or use 1.
        Unrepresentable arithmetic raises OverflowError without changing state.

    Examples:
        ```python
        from aberrant.forecast import RLSRegressor

        model = RLSRegressor()
        for a, b in [(0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0)]:
            x = {"a": a, "b": b}
            prediction = model.predict_one(x)  # None until ready
            model.learn_one(x, 2.0 * a - b + 1.0)
        model.predict_one({"a": 3.0, "b": 2.0}).mean  # close to (5.0,)
        ```

    References:
        Haykin, Adaptive Filter Theory, 5th ed., chapter 10 (recursive
        least-squares adaptive filters).
    """

    def __init__(
        self,
        *,
        forgetting: float = 0.999,
        delta: float = 1000.0,
        fit_intercept: bool = True,
        residual_alpha: float = 0.05,
        min_scale: float = 1e-6,
        backend: Backend = "auto",
    ) -> None:
        self.forgetting = coerce_finite_number(forgetting, label="forgetting")
        if not 0 < self.forgetting <= 1:
            raise ValueError("forgetting must be in (0, 1]")
        self.delta = coerce_finite_number(delta, label="delta")
        if self.delta <= 0:
            raise ValueError("delta must be positive")
        if not isinstance(fit_intercept, bool):
            raise ValueError("fit_intercept must be a boolean")
        self.fit_intercept = fit_intercept
        self._init_backend(backend)
        self.residual_alpha, self.min_scale = check_spread_parameters(
            residual_alpha, min_scale
        )
        self._reset_state()

    @property
    def readiness(self) -> Readiness:
        """Ready once a spread has been measured, after ``d + 1`` events.

        ``d`` counts the coefficients, the intercept included, and
        ``required`` is ``None`` until the first event sets it.
        """
        names = self._schema.names
        required = None if names is None else len(names) + self.fit_intercept + 1
        return Readiness(self._mae is not None, self.n_samples_seen, required)

    @property
    def feature_names(self) -> tuple[str, ...] | None:
        """Covariate names in coefficient order, once learned."""
        return self._schema.names

    @property
    def coefficients(self) -> dict[str, float]:
        """Learned weight per covariate, and ``"intercept"`` when fitted."""
        names = self._schema.names or ()
        weights = dict(zip(names, self._weights.tolist(), strict=False))
        if self.fit_intercept and self._weights.size:
            weights["intercept"] = float(self._weights[-1])
        return weights

    def _reset_state(self) -> None:
        """Forget coefficients, covariate names and the spread."""
        self._schema = FeatureSchema()
        self.n_samples_seen = 0
        self._weights = np.zeros(0)
        self._covariance = np.zeros((0, 0))
        self._mae: float | None = None

    def _design(self, x: FeatureMap) -> tuple[np.ndarray, PreparedFeatures]:
        prepared = self._schema.preview(x, rust=self._rust)
        values = prepared.values
        if self.fit_intercept:
            values = (
                with_intercept(values)
                if self._rust is not None
                else np.append(values, 1.0)
            )
        return values, prepared

    def predict_one(self, x: FeatureMap) -> Forecast | None:
        """Predict the target of the event with covariates ``x`` at lead 0."""
        z, _ = self._design(x)
        if self._mae is None:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(self._weights @ z)
        if not math.isfinite(mean):
            raise OverflowError("Regression arithmetic exceeds the float range")
        return Forecast(
            origin=self.n_samples_seen,
            leads=(0,),
            mean=(mean,),
            scale=(max(self.min_scale, self._mae),),
        )

    def learn_one(self, x: FeatureMap, y: float) -> None:
        """Learn the target ``y`` of the event with covariates ``x``."""
        target = coerce_event_number(y, label="y")
        z, prepared = self._design(x)
        d = z.size
        if self._weights.size == 0:
            weights = np.zeros(d)
            covariance = np.eye(d) * self.delta
        else:
            weights, covariance = self._weights, self._covariance
        error, new_weights, new_covariance = rls_update(
            weights, covariance, z, target, self.forgetting, rust=self._rust
        )
        mae = self._mae
        if self.n_samples_seen >= d:
            mae = (
                abs(error)
                if mae is None
                else blend(mae, abs(error), self.residual_alpha)
            )
        self._schema.commit(prepared)
        self._weights, self._covariance, self._mae = new_weights, new_covariance, mae
        self.n_samples_seen += 1
