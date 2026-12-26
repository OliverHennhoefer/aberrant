"""KSWIN (Kolmogorov-Smirnov WINdowing) drift detector."""

from collections import deque
from typing import Any

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import coerce_integer_count
from aberrant.base._backend import BackendSupport
from aberrant.drift.base import BaseDriftDetector, _finite_observation


class KSWIN(BackendSupport, BaseDriftDetector):
    """
    KSWIN (Kolmogorov-Smirnov WINdowing) drift detector.

    KSWIN detects concept drift by comparing recent observations with
    historical data using the Kolmogorov-Smirnov two-sample test.
    This is a distribution-free test that makes no assumptions about
    the underlying data distribution.

    The detector maintains a sliding window and compares the most recent
    samples with a random sample from the earlier part of the window, using
    the exact two-sample KS p-value. After a drift, the most recent
    ``stat_size`` samples become the new window.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        alpha: Significance level for the KS test. Lower values require
            stronger evidence to detect drift. Default is 0.005.
        window_size: Size of the sliding window. Default is 100.
        stat_size: Number of samples to use for comparison. Must be
            less than window_size / 2. Default is 30.
        seed: Random seed for reproducibility. Default is None.

    Examples:
        ```python
        from aberrant.drift import KSWIN

        detector = KSWIN(alpha=0.005)
        drift_points = []
        for index, value in enumerate([0.0] * 100 + [1.0] * 100):
            if detector.update(value):
                drift_points.append(index)
        ```

    References:
        Raab, C., Heusinger, M., & Schleif, F. M. (2020). Reactive Soft
        Prototype Computing for Concept Drift Streams.
        Neurocomputing, 416, 340-351.
        https://doi.org/10.1016/j.neucom.2019.11.111
        Reference implementation:
        https://github.com/scikit-multiflow/scikit-multiflow/blob/master/src/skmultiflow/drift_detection/kswin.py
    """

    def __init__(
        self,
        *,
        alpha: float = 0.005,
        window_size: int = 100,
        stat_size: int = 30,
        seed: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        window_size = coerce_integer_count(window_size, label="window_size", minimum=1)
        stat_size = coerce_integer_count(stat_size, label="stat_size", minimum=1)
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if stat_size >= window_size / 2:
            raise ValueError("stat_size must be less than window_size / 2")

        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        self.seed = seed
        self._init_backend(backend)

        self._rng = Rng(seed, backend=backend)
        self._reset_state()

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if "backend" not in state:
            # Older KSWIN checkpoints used a Python-only root stream.
            rng = Rng(self._rng.key[0], backend=self.backend)
            rng.state = self._rng.state
            self._rng = rng

    def _reset_state(self) -> None:
        """Initialize or reset internal state."""
        self._window: deque[float] = deque(maxlen=self.window_size)
        self._drift_detected: bool = False
        self._n_detections: int = 0
        self._p_value: float | None = None
        self._statistic: float | None = None

    @property
    def drift_detected(self) -> bool:
        """Return True if drift was detected on the last update."""
        return self._drift_detected

    @property
    def n_detections(self) -> int:
        """Total number of drift detections."""
        return self._n_detections

    @property
    def p_value(self) -> float | None:
        """P-value from the last KS test, or None if not yet computed."""
        return self._p_value

    @property
    def statistic(self) -> float | None:
        """KS statistic from the last test, or None if not yet computed."""
        return self._statistic

    def update(self, x: float) -> bool:
        """
        Update the detector with a new observation.

        Args:
            x: The observed value.

        Returns:
            Whether the current observation signalled drift.
        """
        x = _finite_observation(x)
        self._drift_detected = False
        self._window.append(x)

        # Only check for drift when we have enough data
        if len(self._window) >= self.window_size:
            self._check_drift()

        return self._drift_detected

    def _check_drift(self) -> None:
        """Perform the KS test to check for drift."""
        window_values = list(self._window)

        # Recent samples (most recent stat_size observations)
        recent = window_values[-self.stat_size :]

        # Historical samples (random sample from earlier window)
        n_historical = len(window_values) - self.stat_size
        sample_indices = self._rng.choice(
            n_historical, size=self.stat_size, replace=False
        ).tolist()
        historical = [window_values[i] for i in sample_indices]

        test = _ks_two_sample if self._rust is None else self._rust.ks_two_sample
        statistic, p_value = test(recent, historical)
        self._statistic = statistic
        self._p_value = p_value

        # Detect drift if p-value is below threshold and statistic is significant
        if p_value <= self.alpha and statistic > 0.1:
            self._drift_detected = True
            self._n_detections += 1
            # The recent samples start the window of the new concept.
            self._window = deque(recent, maxlen=self.window_size)


def _ks_two_sample(first: list[float], second: list[float]) -> tuple[float, float]:
    """Return the two-sided KS statistic and its exact p-value for equal sizes.

    The result equals ``scipy.stats.ks_2samp(first, second, method="exact")``.
    With equal sizes ``n`` the statistic is ``h / n`` for the largest count
    difference ``h`` of the two empirical distributions, and the p-value is the
    share of lattice paths that leave the band ``|x - y| < h``, summed in
    SciPy's nested form to avoid cancellation.
    """
    n = len(first)
    if n == 0 or len(second) != n:
        raise ValueError("KS samples must be non-empty and of equal size")
    first = sorted(first)
    second = sorted(second)
    h = 0
    i = j = 0
    while i < n and j < n:
        value = first[i] if first[i] <= second[j] else second[j]
        while i < n and first[i] == value:
            i += 1
        while j < n and second[j] == value:
            j += 1
        diff = i - j if i >= j else j - i
        h = max(h, diff)
    if h == 0:
        return 0.0, 1.0
    probability = 0.0
    for k in range(n // h, -1, -1):
        term = 1.0
        for j in range(h):
            term = (n - k * h - j) * term / (n + k * h + j + 1)
        probability = term * (1.0 - probability)
    return h / n, min(max(2 * probability, 0.0), 1.0)
