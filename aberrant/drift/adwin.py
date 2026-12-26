"""ADWIN (ADaptive WINdowing) drift detector."""

import math
import sys
from typing import Any

from aberrant._utils.backend import Backend
from aberrant._utils.validation import coerce_integer_count
from aberrant.base._backend import BackendSupport
from aberrant.drift.base import BaseDriftDetector, _finite_observation


class ADWIN(BackendSupport, BaseDriftDetector):
    """
    ADWIN (ADaptive WINdowing) drift detector.

    ADWIN maintains a variable-length window of recent data and detects
    concept drift by comparing the distributions of two subwindows.
    When drift is detected, it shrinks the window to remove old data.

    The algorithm uses an exponential histogram (bucket structure) for
    memory-efficient storage and the Hoeffding bound for statistical
    significance testing.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        delta: Significance level for drift detection. Lower values make
            the detector more conservative. Default is 0.002.
        clock: How often to check for drift (every `clock` samples).
            Default is 32.
        max_buckets: Maximum number of buckets per level. Default is 5.
        min_window_length: Minimum subwindow size for comparison.
            Default is 5.
        warm_up: Number of samples before drift detection starts.
            Default is 10.
        max_window_size: Optional hard bound on represented observations.
            Oldest whole buckets are discarded when the bound is exceeded,
            which can leave fewer observations than the bound. None preserves
            the adaptive algorithm's O(log n) storage on stationary streams.

    Examples:
        ```python
        from aberrant.drift import ADWIN

        detector = ADWIN(delta=0.002)
        drift_points = []
        for index, value in enumerate([0.0] * 64 + [1.0] * 64):
            if detector.update(value):
                drift_points.append(index)
        ```

    References:
        Bifet, A., & Gavalda, R. (2007). Learning from time-changing data
        with adaptive windowing. In Proceedings of the 2007 SIAM
        International Conference on Data Mining (pp. 443-448).
        https://doi.org/10.1137/1.9781611972771.42
        Reference implementation:
        https://github.com/Waikato/moa/blob/master/moa/src/main/java/moa/classifiers/core/driftdetection/ADWIN.java
    """

    def __init__(
        self,
        *,
        delta: float = 0.002,
        clock: int = 32,
        max_buckets: int = 5,
        min_window_length: int = 5,
        warm_up: int = 10,
        max_window_size: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        clock = coerce_integer_count(clock, label="clock")
        max_buckets = coerce_integer_count(max_buckets, label="max_buckets")
        min_window_length = coerce_integer_count(
            min_window_length, label="min_window_length"
        )
        warm_up = coerce_integer_count(warm_up, label="warm_up", minimum=0)
        if max_window_size is not None:
            max_window_size = coerce_integer_count(
                max_window_size, label="max_window_size"
            )
            if max_window_size < 2 * min_window_length:
                raise ValueError(
                    "max_window_size must be an integer at least 2 * min_window_length or None"
                )

        self.delta = delta
        self.clock = clock
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.warm_up = warm_up
        self.max_window_size = max_window_size
        self._init_backend(backend)

        self._reset_state()

    def _reset_state(self) -> None:
        """Initialize or reset internal state."""
        self._native = self._new_histogram()
        # Bucket structure: list of levels, each level has buckets
        # Each bucket stores (count, sum, variance_sum)
        self._counts: list[int] = []  # Number of buckets at each level
        self._sums: list[list[float]] = []  # Sum at each bucket
        self._variances: list[list[float]] = []  # Variance contribution

        self._total: float = 0.0  # Total sum of all elements
        self._variance: float = 0.0  # Total variance
        self._width: int = 0  # Current window width
        self._n_detections: int = 0
        self._drift_detected: bool = False
        self._samples_since_reset: int = 0

    def _new_histogram(self) -> Any:
        if self._rust is None:
            return None
        # A limit beyond Python's address space can never bind.
        capacity = self.max_window_size
        return self._rust.AdwinBuckets(
            min(self.max_buckets, sys.maxsize),
            None if capacity is None else min(capacity, sys.maxsize),
        )

    @property
    def _bucket_count(self) -> list[int]:
        if self._native is None:
            return self._counts
        return list(self._native.counts())

    @property
    def _bucket_sum(self) -> list[list[float]]:
        if self._native is None:
            return self._sums
        return [[total for total, _ in row] for row in self._native.buckets()]

    @property
    def _bucket_variance(self) -> list[list[float]]:
        if self._native is None:
            return self._variances
        return [[m2 for _, m2 in row] for row in self._native.buckets()]

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        for key in ("_counts", "_sums", "_variances", "_native"):
            state.pop(key)
        state["_bucket_count"] = self._bucket_count
        state["_bucket_sum"] = self._bucket_sum
        state["_bucket_variance"] = self._bucket_variance
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        props = state.copy()
        counts = props.pop("_bucket_count")
        sums = props.pop("_bucket_sum")
        variances = props.pop("_bucket_variance")
        super().__setstate__(props)
        self._native = self._new_histogram()
        if self._native is None:
            self._counts, self._sums, self._variances = counts, sums, variances
        else:
            rows = [
                list(zip(totals, moments, strict=True))
                for totals, moments in zip(sums, variances, strict=True)
            ]
            if [len(row) for row in rows] != counts:
                raise ValueError("invalid ADWIN bucket counts")
            self._native.restore(
                rows,
                (self._width, self._total, self._variance),
                samples=min(self._samples_since_reset, sys.maxsize),
            )
            self._counts, self._sums, self._variances = [], [], []

    def _soft_reset(self) -> None:
        """Reset detector state but preserve n_detections counter."""
        n_detections = self._n_detections
        self._reset_state()
        self._n_detections = n_detections

    @property
    def drift_detected(self) -> bool:
        """Return True if drift was detected on the last update."""
        return self._drift_detected

    @property
    def width(self) -> int:
        """Current window width (number of observations)."""
        return self._width

    @property
    def n_detections(self) -> int:
        """Total number of drift detections."""
        return self._n_detections

    @property
    def estimation(self) -> float:
        """Current mean estimate of the window."""
        if self._width == 0:
            return 0.0
        return self._total / self._width

    @property
    def variance(self) -> float:
        """Current variance estimate of the window."""
        if self._width <= 1:
            return 0.0
        return self._variance / self._width

    def update(self, x: float) -> bool:
        """
        Update the detector with a new observation.

        Args:
            x: The observed value.

        Returns:
            Whether the current observation signalled drift.
        """
        x = _finite_observation(x)

        # Auto-reset after drift detection (following River's behavior)
        if self._drift_detected:
            self._soft_reset()
        self._drift_detected = False
        self._samples_since_reset += 1
        if self._native is not None:
            check = (
                self._samples_since_reset % self.clock == 0
                and self._samples_since_reset > self.warm_up
            )
            try:
                state, detected = self._native.update(
                    x, check, min(self.min_window_length, sys.maxsize), self.delta
                )
            except (ArithmeticError, ValueError):
                # The reference admits the observation before checking for
                # overflow in compression or a cut.
                self._width, self._total, self._variance = self._native.moments()
                raise
            self._width, self._total, self._variance = state
            self._drift_detected = bool(detected)
            if self._drift_detected:
                self._n_detections += 1
            return self._drift_detected

        if self.max_window_size is not None:
            while self._width >= self.max_window_size:
                # Remove a complete oldest bucket to preserve its exact moments.
                # Expire before insertion so compression cannot merge the new
                # observation into one oversized bucket and discard it as well.
                self._remove_oldest(2 ** (len(self._counts) - 1))

        # Add new element to the window
        self._insert_element(x)

        # Check for drift periodically
        if self._samples_since_reset % self.clock == 0:
            self._detect_change()

        return self._drift_detected

    def _insert_element(self, x: float) -> None:
        """Insert a new element into the bucket structure."""
        self._width += 1

        # Update variance using Welford's online algorithm
        previous_total = self._total
        self._total += x
        if self._width > 1:
            old_mean = previous_total / (self._width - 1)
            new_mean = self._total / self._width
            self._variance += (x - old_mean) * (x - new_mean)

        # Add element as a new bucket at level 0
        if len(self._counts) == 0:
            self._counts.append(0)
            self._sums.append([])
            self._variances.append([])

        self._counts[0] += 1
        self._sums[0].append(x)
        self._variances[0].append(0.0)

        # Compress buckets if needed
        self._compress_buckets()

    def _compress_buckets(self) -> None:
        """Compress buckets when a level exceeds max_buckets."""
        level = 0
        while level < len(self._counts):
            if self._counts[level] <= self.max_buckets:
                break

            # Ensure next level exists
            if level + 1 >= len(self._counts):
                self._counts.append(0)
                self._sums.append([])
                self._variances.append([])

            # Merge two oldest buckets into one at next level
            n1 = 2**level
            n2 = 2**level

            # Get the two oldest buckets at this level
            s1 = self._sums[level][0]
            s2 = self._sums[level][1]
            v1 = self._variances[level][0]
            v2 = self._variances[level][1]

            # Compute merged bucket statistics
            merged_sum = s1 + s2
            mean1 = s1 / n1
            mean2 = s2 / n2
            merged_var = v1 + v2 + n1 * n2 * (mean1 - mean2) ** 2 / (n1 + n2)

            # Remove two oldest buckets from current level
            del self._sums[level][:2]
            del self._variances[level][:2]
            self._counts[level] -= 2

            # Add merged bucket to next level
            self._sums[level + 1].append(merged_sum)
            self._variances[level + 1].append(merged_var)
            self._counts[level + 1] += 1

            level += 1

    def _detect_change(self) -> None:
        """Check for drift by comparing subwindows."""
        if self._width < 2 * self.min_window_length:
            return

        if self._samples_since_reset <= self.warm_up:
            return

        # Try different split points
        n0 = 0
        sum0 = 0.0
        variance = self.variance
        delta_prime = self.delta / math.log(self._width)
        log_term = math.log(2 / delta_prime)

        # Iterate through buckets from newest to oldest
        for level in range(len(self._counts)):
            bucket_size = 2**level
            for i in range(self._counts[level] - 1, -1, -1):
                n0 += bucket_size
                sum0 += self._sums[level][i]

                n1 = self._width - n0
                if n0 < self.min_window_length or n1 < self.min_window_length:
                    continue

                sum1 = self._total - sum0
                mean0 = sum0 / n0
                mean1 = sum1 / n1

                # Hoeffding bound for the difference of means
                m = 1.0 / n0 + 1.0 / n1
                eps = math.sqrt(2 * m * variance * log_term)
                eps += 2 / 3 * m * log_term

                if abs(mean0 - mean1) > eps:
                    # Shrink window by removing oldest elements
                    self._remove_oldest(n1)
                    self._drift_detected = True
                    self._n_detections += 1
                    return

    def _remove_oldest(self, count: int) -> None:
        """Remove the oldest `count` elements from the window."""
        if self._native is not None:
            state = self._native.remove(min(max(count, 0), self._width))
            self._width, self._total, self._variance = state
            return
        original_total = self._total
        original_variance = self._variance
        original_width = self._width
        removed_sum = 0.0
        removed_variance = 0.0
        removed_count = 0

        # Remove from highest levels (oldest data) first
        for level in range(len(self._counts) - 1, -1, -1):
            bucket_size = 2**level
            while self._counts[level] > 0 and removed_count + bucket_size <= count:
                # Remove oldest bucket at this level
                bucket_sum = self._sums[level][0]
                bucket_variance = self._variances[level][0]
                if removed_count > 0:
                    removed_mean = removed_sum / removed_count
                    bucket_mean = bucket_sum / bucket_size
                    removed_variance += (
                        removed_count
                        * bucket_size
                        * (removed_mean - bucket_mean) ** 2
                        / (removed_count + bucket_size)
                    )
                removed_sum += bucket_sum
                removed_variance += bucket_variance
                removed_count += bucket_size

                del self._sums[level][0]
                del self._variances[level][0]
                self._counts[level] -= 1

        self._total = original_total - removed_sum
        self._width = original_width - removed_count

        if self._width > 0 and removed_count > 0:
            removed_mean = removed_sum / removed_count
            remaining_mean = self._total / self._width
            between_groups = (
                removed_count
                * self._width
                * (removed_mean - remaining_mean) ** 2
                / original_width
            )
            self._variance = max(
                0.0,
                original_variance - removed_variance - between_groups,
            )
        else:
            self._variance = 0.0

        while self._counts and self._counts[-1] == 0:
            self._counts.pop()
            self._sums.pop()
            self._variances.pop()
