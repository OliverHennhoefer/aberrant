"""Exact rolling median/IQR scaling with explicit calibration control."""

import math
from bisect import bisect_left, insort
from collections.abc import Iterator
from contextlib import contextmanager

from aberrant._utils.statistics import linear_quantile
from aberrant._utils.validation import coerce_feature_values, coerce_finite_number
from aberrant.base.readiness import Readiness
from aberrant.base.transformer import BaseTransformer
from aberrant.exceptions import ValidationError


class RollingRobustScaler(BaseTransformer):
    """Center each feature by its recent median and divide by its recent IQR.

    Quartiles use linear interpolation at positions ``(n - 1) * q``. Each
    feature retains its last ``window_size`` observations independently;
    missing features neither advance nor evict that feature's window. A zero
    interquartile range uses ``fallback_scale``, preserving novel deviations
    from a constant reference instead of mapping every candidate to zero.

    ``transform_one`` is read-only and uses provisional statistics even before
    ``warm_up`` observations. Read ``readiness`` to exclude this warm-up
    from evaluation. Freeze a ready calibration before fitting a downstream
    model when its stored references must share one coordinate system.
    Adaptive updates do not re-express downstream points or split boundaries.

    For F features in an event and window size W, adaptive learning costs
    O(F W), transformation O(F), and persistent storage O(D W) for D
    distinct learned features. Use a schema guard to bound D. Frozen learning
    validates inputs in O(F) and leaves calibration unchanged.

    Args:
        window_size: Maximum observations retained per feature.
        warm_up: Minimum retained observations per learned feature for
            readiness; this does not disable provisional transformation.
        fallback_scale: Positive finite divisor used only when IQR is zero.
    """

    def __init__(
        self,
        *,
        window_size: int = 256,
        warm_up: int = 1,
        fallback_scale: float = 1.0,
    ) -> None:
        for name, value in (("window_size", window_size), ("warm_up", warm_up)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if warm_up > window_size:
            raise ValueError("warm_up must not exceed window_size")
        scale = coerce_finite_number(fallback_scale, label="fallback_scale")
        if scale <= 0.0:
            raise ValueError("fallback_scale must be positive")
        self.window_size = window_size
        self.warm_up = warm_up
        self.fallback_scale = scale
        self._windows: dict[str, tuple[float, ...]] = {}
        self._sorted: dict[str, list[float]] = {}
        self._statistics: dict[str, tuple[float, float]] = {}
        self._frozen = False

    @property
    def readiness(self) -> Readiness:
        """Ready once every learned feature has at least ``warm_up`` values.

        An empty scaler is not ready. Learning a new feature can make an
        adaptive scaler unready again; use a schema guard for fixed inputs.
        """
        ready = bool(self._windows) and all(
            len(window) >= self.warm_up for window in self._windows.values()
        )
        observed = min(self.sample_counts.values(), default=0)
        return Readiness(ready, observed, self.warm_up)

    @property
    def sample_counts(self) -> dict[str, int]:
        """Return an owned snapshot of retained observations per feature."""
        return {feature: len(window) for feature, window in self._windows.items()}

    @property
    def is_frozen(self) -> bool:
        """Whether learning validates events without updating calibration."""
        return self._frozen

    def freeze(self) -> None:
        """Freeze a ready calibration; unseen features are then rejected."""
        if not self.readiness.ready:
            raise ValueError("Cannot freeze before all learned features are ready")
        self._frozen = True

    def unfreeze(self) -> None:
        """Resume rolling updates from the retained calibration window."""
        self._frozen = False

    @contextmanager
    def learning_transaction(self, x: dict[str, float]) -> Iterator[None]:
        """Restore this event's windows if a downstream pipeline update fails."""
        previous = {
            feature: (
                self._windows.get(feature),
                self._sorted.get(feature),
                self._statistics.get(feature),
            )
            for feature in x
        }
        try:
            yield
        except BaseException:
            for feature, (window, ordered, statistics) in previous.items():
                if window is None or ordered is None or statistics is None:
                    self._windows.pop(feature, None)
                    self._sorted.pop(feature, None)
                    self._statistics.pop(feature, None)
                else:
                    self._windows[feature] = window
                    self._sorted[feature] = ordered
                    self._statistics[feature] = statistics
            raise

    def learn_one(self, x: dict[str, float]) -> None:
        """Validate and stage all feature windows before committing any update."""
        values = coerce_feature_values(x)
        if self._frozen:
            for feature in values:
                self._require_seen(feature)
            return
        windows: dict[str, tuple[float, ...]] = {}
        sorted_windows: dict[str, list[float]] = {}
        statistics: dict[str, tuple[float, float]] = {}
        for feature, value in values.items():
            prev_window = self._windows.get(feature, ())
            prev_sorted = self._sorted.get(feature)
            ordered = [] if prev_sorted is None else list(prev_sorted)
            if len(prev_window) == self.window_size:
                del ordered[bisect_left(ordered, prev_window[0])]
                window = (*prev_window[1:], value)
            else:
                window = (*prev_window, value)
            insort(ordered, value)
            median = linear_quantile(ordered, 0.5)
            iqr = linear_quantile(ordered, 0.75) - linear_quantile(ordered, 0.25)
            if not math.isfinite(median) or not math.isfinite(iqr):
                raise ValidationError(
                    f"Feature '{feature}' median and IQR must be finite"
                )
            windows[feature] = window
            sorted_windows[feature] = ordered
            statistics[feature] = (median, iqr if iqr > 0.0 else self.fallback_scale)
        self._windows.update(windows)
        self._sorted.update(sorted_windows)
        self._statistics.update(statistics)

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        """Scale without learning; reject unseen features or non-finite output.

        Before the first learned event every feature maps to ``0.0``, the
        robust center, so score-before-learn loops can start cold.
        """
        values = coerce_feature_values(x)
        if not self._statistics:
            return dict.fromkeys(values, 0.0)
        transformed = {}
        for feature, value in values.items():
            self._require_seen(feature)
            median, scale = self._statistics[feature]
            scaled = (value - median) / scale
            if not math.isfinite(scaled):
                # A finite result may exist even when subtraction overflows.
                scaled = value / scale - median / scale
            if not math.isfinite(scaled):
                raise ValidationError(
                    f"Feature '{feature}' scaled value must be finite"
                )
            transformed[feature] = scaled
        return transformed

    def _require_seen(self, feature: str) -> None:
        if feature not in self._statistics:
            raise ValidationError(
                f"Feature '{feature}' has not been seen during learning"
            )
