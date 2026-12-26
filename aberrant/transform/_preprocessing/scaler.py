"""Preprocessing transformers for data scaling and normalization."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager

from aberrant._utils.backend import Backend
from aberrant._utils.validation import coerce_feature_values
from aberrant.base._backend import BackendSupport
from aberrant.base.readiness import Readiness
from aberrant.base.transformer import BaseTransformer
from aberrant.exceptions import ValidationError


def _restore_features[Value: (int, float)](
    values: MutableMapping[str, Value], previous: dict[str, Value | None]
) -> None:
    """Restore changed feature values, including their prior absence."""
    for feature, value in previous.items():
        if value is None:
            values.pop(feature, None)
        else:
            values[feature] = value


class MinMaxScaler(BackendSupport, BaseTransformer):
    """
    Min-max scaler for normalizing features to a specified range.

    Scales each feature linearly to a target range, typically [0, 1]. This scaling is useful
    for algorithms that are sensitive to the scale of input features.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        feature_range: Target range for scaled features.
        clip: Bound transformed values to ``feature_range``. False preserves
            extrapolation beyond the extrema learned so far.

    Examples:
        ```python
        from aberrant.transform import MinMaxScaler

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.learn_one({"x": 5.0, "y": 10.0})
        transformed = scaler.transform_one({"x": 3.0, "y": 8.0})
        ```
    """

    def __init__(
        self,
        *,
        feature_range: tuple[float, float] = (0, 1),
        clip: bool = False,
        backend: Backend = "auto",
    ) -> None:
        """
        Initialize the MinMaxScaler.

        Args:
            feature_range: The desired range of transformed features (default is (0, 1)).
            clip: Whether transformed values are clipped to the target range.
        """
        super().__init__()
        self._init_backend(backend)
        if len(feature_range) != 2:
            raise ValueError("feature_range must contain exactly two values")
        lower, upper = (float(bound) for bound in feature_range)
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError("feature_range bounds must be finite")
        if lower >= upper:
            raise ValueError("feature_range lower bound must be less than upper bound")
        self.feature_range = (lower, upper)
        if not isinstance(clip, bool):
            raise ValueError("clip must be a boolean")
        self.clip = clip
        self.min: dict[str, float] = {}
        self.max: dict[str, float] = {}

    @property
    def readiness(self) -> Readiness:
        return Readiness(bool(self.min), int(bool(self.min)), 1)

    @contextmanager
    def learning_transaction(self, x: dict[str, float]) -> Iterator[None]:
        """Restore extrema if this or a downstream pipeline stage rejects an event."""
        previous_min = {feature: self.min.get(feature) for feature in x}
        previous_max = {feature: self.max.get(feature) for feature in x}
        try:
            yield
        except BaseException:
            _restore_features(self.min, previous_min)
            _restore_features(self.max, previous_max)
            raise

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update the min and max values for each feature in the input data.

        Args:
            x: A dictionary of feature-value pairs.
        """
        if self._rust is not None and self._rust.minmax_learn(x, self.min, self.max):
            return
        for feature, numeric_value in coerce_feature_values(x).items():
            if feature not in self.min:
                self.min[feature] = math.inf
                self.max[feature] = -math.inf

            self.min[feature] = min(self.min[feature], numeric_value)
            self.max[feature] = max(self.max[feature], numeric_value)

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        """
        Scale the input data to the specified feature range.

        Args:
            x: A dictionary of feature-value pairs.

        Returns:
            The scaled feature-value pairs.

        Before the first learned event every feature maps to the lower bound of
        ``feature_range``, so score-before-learn loops can start cold.

        Raises:
            ValueError: If a feature was not seen once learning has started.
        """
        if self._rust is not None:
            scaled: dict[str, float] | None = self._rust.minmax_transform(
                x, self.min, self.max, self.feature_range, self.clip
            )
            if scaled is not None:
                return scaled
        values = coerce_feature_values(x)
        if not self.min:
            return dict.fromkeys(values, self.feature_range[0])
        scaled_x = {}
        for feature, numeric_value in values.items():
            if feature not in self.min or feature not in self.max:
                raise ValidationError(
                    f"Feature '{feature}' has not been seen during learning."
                )

            if self.min[feature] == self.max[feature]:
                # If min == max, assign the lower bound of the range
                scaled_x[feature] = float(self.feature_range[0])
            else:
                # Standard min-max scaling formula
                scaled_value = (numeric_value - self.min[feature]) / (
                    self.max[feature] - self.min[feature]
                )
                scaled_value = (
                    scaled_value * (self.feature_range[1] - self.feature_range[0])
                    + self.feature_range[0]
                )
                if self.clip:
                    scaled_value = min(
                        self.feature_range[1], max(self.feature_range[0], scaled_value)
                    )
                scaled_x[feature] = float(scaled_value)

        return scaled_x


class StandardScaler(BackendSupport, BaseTransformer):
    """
    Standard scaler for normalizing features using z-score normalization.

    Transforms features to have zero mean and unit variance (when with_std=True).
    This is useful for algorithms that assume features are normally distributed
    and on similar scales.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        with_std: Whether to scale to unit variance.

    Examples:
        ```python
        from aberrant.transform import StandardScaler

        scaler = StandardScaler()
        scaler.learn_one({"x": 5.0, "y": 10.0})
        transformed = scaler.transform_one({"x": 3.0, "y": 8.0})
        ```
    """

    def __init__(self, *, with_std: bool = True, backend: Backend = "auto") -> None:
        """
        Initialize the StandardScaler.

        Args:
            with_std: Whether normalization should be divided by standard deviation.
        """
        super().__init__()
        self._init_backend(backend)
        self.with_std = with_std
        self.counts: Counter[str] = Counter()
        self.means: defaultdict[str, float] = defaultdict(float)
        self.sum_sq_diffs: defaultdict[str, float] = defaultdict(float)

    @property
    def readiness(self) -> Readiness:
        observed = min(self.counts.values(), default=0)
        return Readiness(observed >= 1, observed, 1)

    @contextmanager
    def learning_transaction(self, x: dict[str, float]) -> Iterator[None]:
        """Restore running moments if a pipeline update fails."""
        previous_counts = {feature: self.counts.get(feature) for feature in x}
        previous_means = {feature: self.means.get(feature) for feature in x}
        previous_diffs = {feature: self.sum_sq_diffs.get(feature) for feature in x}
        try:
            yield
        except BaseException:
            _restore_features(self.counts, previous_counts)
            _restore_features(self.means, previous_means)
            _restore_features(self.sum_sq_diffs, previous_diffs)
            raise

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update the mean and standard deviation for each feature incrementally.

        Uses Welford's online algorithm for numerical stability.

        Args:
            x: A dictionary of feature-value pairs.
        """
        if self._rust is not None and self._rust.standard_learn(
            x, self.counts, self.means, self.sum_sq_diffs, bool(self.with_std)
        ):
            return
        for feature, numeric_value in coerce_feature_values(x).items():
            self.counts[feature] += 1
            old_mean = self.means[feature]

            # Welford's online algorithm for mean and variance
            self.means[feature] += (numeric_value - old_mean) / self.counts[feature]
            if self.with_std:
                self.sum_sq_diffs[feature] += (numeric_value - old_mean) * (
                    numeric_value - self.means[feature]
                )

    def _safe_div(self, a: float, b: float) -> float:
        """Safely divide two numbers, returning 0.0 if divisor is zero."""
        return a / b if b != 0.0 else 0.0

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        """
        Transform input data to z-scores (standard scores).

        Args:
            x: A dictionary of feature-value pairs.

        Returns:
            The standardized feature-value pairs.

        Before the first learned event every feature maps to ``0.0``, the
        standardized mean, so score-before-learn loops can start cold.

        Raises:
            ValueError: If a feature was not seen once learning has started.
        """
        if self._rust is not None:
            scaled: dict[str, float] | None = self._rust.standard_transform(
                x, self.counts, self.means, self.sum_sq_diffs, bool(self.with_std)
            )
            if scaled is not None:
                return scaled
        values = coerce_feature_values(x)
        if not self.counts:
            return dict.fromkeys(values, 0.0)
        scaled_x = {}
        for feature, numeric_value in values.items():
            if feature not in self.means:
                raise ValidationError(
                    f"Feature '{feature}' has not been seen during learning."
                )

            if self.with_std:
                variance = (
                    self.sum_sq_diffs[feature] / self.counts[feature]
                    if self.counts[feature] > 0
                    else 0.0
                )
                std_dev = variance**0.5
                scaled_x[feature] = self._safe_div(
                    numeric_value - self.means[feature], std_dev
                )
            else:
                scaled_x[feature] = numeric_value - self.means[feature]

        return scaled_x
