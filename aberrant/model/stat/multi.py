"""Statistical models for multivariate moving window analysis."""

from collections import deque
from collections.abc import Collection, Sequence
from itertools import chain

import numpy as np

from aberrant._utils.backend import Backend, reduction_block
from aberrant._utils.validation import FeatureSchema, coerce_integer_count
from aberrant.base._backend import BackendSupport
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness


def _float_array(values: np.ndarray | Collection[float]) -> np.ndarray:
    """Return window values as a float64 array, reading Python floats directly.

    ``np.fromiter`` builds the same array as ``np.asarray`` from a list or
    deque of floats, without first inspecting the sequence's shape.
    """
    if isinstance(values, np.ndarray):
        return values
    return np.fromiter(values, dtype=np.float64, count=len(values))


def _window_rows(window: Collection[list[float]], width: int) -> np.ndarray:
    """Stack equally long rows of floats into the array ``np.array`` builds."""
    count = len(window)
    flat = np.fromiter(
        chain.from_iterable(window), dtype=np.float64, count=count * width
    )
    return flat.reshape(count, width)


def _covariance(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    ddof: int = 1,
) -> float:
    """
    Calculate the covariance between two arrays using numpy for efficiency.

    Args:
        x: First dataset.
        y: Second dataset.
        ddof: Delta degrees of freedom for Bessel correction.

    Returns:
        Covariance value.

    Raises:
        ValueError: If datasets have different lengths.
    """
    x_array = _float_array(x)
    y_array = _float_array(y)

    if len(x_array) != len(y_array):
        raise ValueError("Both datasets must have the same length.")

    if len(x_array) <= ddof:
        return 0.0

    return float(np.cov(x_array, y_array, ddof=ddof)[0, 1])


def _paired_length(window: dict[str, deque[float]]) -> int:
    """Number of paired values in a bivariate window, ``0`` before learning."""
    return min((len(values) for values in window.values()), default=0)


def _initialize_bivariate_windows(
    window: dict[str, deque[float]],
    names: tuple[str, ...],
    window_size: int,
) -> None:
    """Initialize both feature windows from a validated two-feature schema."""
    for name in names:
        window.setdefault(name, deque(maxlen=window_size))


def _centered_covariance(rows: np.ndarray, bias: bool) -> np.ndarray:
    """Finish np.cov on centered feature rows with NumPy's BLAS."""
    covariance: np.ndarray = np.dot(rows, rows.T)
    covariance *= 1.0 / (rows.shape[1] - (0 if bias else 1))
    return covariance


class _BivariateWindowModel(BackendSupport, BaseModel):
    """Shared bounded two-feature window state for bivariate statistical models."""

    def __init__(
        self,
        *,
        window_size: int = 256,
        bias: bool = True,
        features: list[str] | None = None,
        backend: Backend = "auto",
    ) -> None:
        super().__init__()
        window_size = coerce_integer_count(window_size, label="window_size")
        self.window_size = window_size
        self.window: dict[str, deque[float]] = {}
        self.features = None if features is None else list(features)
        self._schema = FeatureSchema(names=features, expected_size=2)
        self.bias = bias
        self._init_backend(backend)
        if self._schema.names is not None:
            _initialize_bivariate_windows(
                self.window,
                self._schema.names,
                self.window_size,
            )

    @property
    def readiness(self) -> Readiness:
        """Ready once the window holds two events."""
        return Readiness.after(_paired_length(self.window), 2)

    def learn_one(self, x: dict[str, float]) -> None:
        """Append one validated, finite bivariate observation."""
        prepared = self._schema.preview(x)
        if not self._schema.is_established:
            _initialize_bivariate_windows(
                self.window,
                prepared.names,
                self.window_size,
            )
        # Validate the complete point before mutating either feature window.
        for name, value in zip(prepared.names, prepared.values, strict=True):
            self.window[name].append(float(value))
        self._schema.commit(prepared)

    def _covariances(
        self, names: tuple[str, ...], values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Center both windows together and keep NumPy's exact dot order."""
        assert self._rust is not None
        x, y = self.window[names[0]], self.window[names[1]]
        before = np.empty((2, len(x)))
        after = np.empty((2, len(x) + 1))
        self._rust.centered_preview(
            x, y, (values[0], values[1]), before, after, reduction_block()
        )
        return _centered_covariance(before, self.bias), _centered_covariance(
            after, self.bias
        )


class MovingCovariance(_BivariateWindowModel):
    """
    Moving covariance anomaly detection model.

    Calculates the difference between the covariance of a window with a new value
    and the covariance of the current window. Designed for bivariate data streams.

    Args:
        window_size: Number of recent values to consider.
        bias: If False, applies Bessel correction (ddof=1).
        features: Feature names for the two variables. If None, uses the first learned names.
        backend: Use Python, require Rust or select automatically.

    Raises:
        ValueError: If window_size is not positive.

    Examples:
        ```python
        from aberrant.model.stat import MovingCovariance

        model = MovingCovariance(window_size=10)
        model.learn_one({"x": 1.0, "y": 2.0})
        score = model.score_one({"x": 1.5, "y": 2.5})
        ```
    """

    def score_one(self, x: dict[str, float]) -> float:
        """
        Compute anomaly score based on covariance change.

        Calculates covariance(window + x) - covariance(window).

        Args:
            x: Data point to score.

        Returns:
            Covariance difference. Returns 0.0 if insufficient data.
        """
        prepared = self._schema.preview(x)
        names = self._schema.names
        if names is None or len(self.window[names[0]]) < 2:
            return 0.0

        if len(self.window[names[0]]) != len(self.window[names[1]]):
            raise ValueError("Window lengths must match.")
        if self._rust is not None:
            before, after = self._covariances(names, prepared.values)
            return abs(float(after[0, 1]) - float(before[0, 1]))
        window_0 = _float_array(self.window[names[0]])
        window_1 = _float_array(self.window[names[1]])

        # Create score windows efficiently using numpy
        score_0 = np.append(window_0, prepared.values[0])
        score_1 = np.append(window_1, prepared.values[1])

        ddof = 0 if self.bias else 1

        # Calculate covariances
        window_cov = _covariance(window_0, window_1, ddof=ddof)
        score_cov = _covariance(score_0, score_1, ddof=ddof)

        difference = score_cov - window_cov
        return abs(difference)


class MovingCorrelationCoefficient(_BivariateWindowModel):
    """Score the candidate-induced change in bivariate Pearson correlation.

    The detector compares the correlation of the retained two-feature window
    with the correlation after temporarily appending the candidate. It returns
    the absolute change.
    Windows with fewer than two paired values have correlation ``0.0``.

    Args:
        window_size: Maximum number of recent paired observations to retain.
        bias: Use population normalization when true and sample normalization
            when false. The normalization cancels in Pearson correlation but is
            also applied consistently to covariance and standard deviations.
        features: Explicit names for the two features. If omitted, the first
            successfully learned mapping establishes a sorted schema.
        backend: Use Python, require Rust or select automatically.
    """

    def _correlation_coefficient(
        self,
        window_0: Sequence[float] | np.ndarray,
        window_1: Sequence[float] | np.ndarray,
    ) -> float:
        len_0 = len(window_0)
        len_1 = len(window_1)
        if len_0 != len_1:
            raise ValueError("Both windows must have the same length.")
        if len_0 < 2:
            return 0.0
        cov_matrix = np.cov(window_0, window_1, ddof=0 if self.bias else 1)
        return self._correlation(cov_matrix)

    @staticmethod
    def _correlation(cov_matrix: np.ndarray) -> float:
        var_0 = float(cov_matrix[0, 0])
        var_1 = float(cov_matrix[1, 1])
        if var_0 <= 0.0 or var_1 <= 0.0:
            return 0.0
        return float(cov_matrix[0, 1] / ((var_0**0.5) * (var_1**0.5)))

    def score_one(self, x: dict[str, float]) -> float:
        """Return the correlation change induced by a candidate observation.

        Args:
            x: Candidate with exactly the established two feature names.

        Returns:
            Absolute correlation difference.
        """
        prepared = self._schema.preview(x)
        names = self._schema.names
        if names is None or not self.readiness.ready:
            return 0.0
        if self._rust is not None:
            before, after = self._covariances(names, prepared.values)
            return abs(self._correlation(after) - self._correlation(before))
        window_0 = _float_array(self.window[names[0]])
        window_1 = _float_array(self.window[names[1]])
        score_0 = np.append(window_0, prepared.values[0])
        score_1 = np.append(window_1, prepared.values[1])
        corr_coeff_diff = self._correlation_coefficient(
            score_0, score_1
        ) - self._correlation_coefficient(window_0, window_1)
        return abs(corr_coeff_diff)


class MovingMahalanobisDistance(BackendSupport, BaseModel):
    """Score squared Mahalanobis distance from a recent reference window.

    The score uses the retained observations' feature mean and covariance
    matrix. It is ``0.0`` until three observations have been learned. A small,
    scale-aware diagonal term is added when the covariance matrix is singular
    or numerically ill-conditioned.

    Args:
        window_size: Maximum number of recent observations to retain.
        bias: Pass population normalization to NumPy covariance when true;
            use sample normalization when false.
        features: Explicit feature order. If omitted, the first successfully
            learned mapping establishes a sorted schema.
        backend: Use Python, require Rust or select automatically.
    """

    def __init__(
        self,
        *,
        window_size: int = 256,
        bias: bool = True,
        features: list[str] | None = None,
        backend: Backend = "auto",
    ) -> None:
        """Initialize the bounded multivariate window."""
        window_size = coerce_integer_count(window_size, label="window_size")
        self.window_size = window_size
        self.window: deque[list[float]] = deque([], maxlen=window_size)
        self.features = None if features is None else list(features)
        self._schema = FeatureSchema(names=features)
        self.bias = bias
        self._init_backend(backend)
        self._cached_decomp: (
            tuple[np.ndarray, float, float, np.ndarray, np.ndarray | None] | None
        ) = None

    def __getstate__(self) -> dict[str, object]:
        state = super().__getstate__()
        state["_cached_decomp"] = None
        return state

    @property
    def readiness(self) -> Readiness:
        """Ready once the window holds three events."""
        return Readiness.after(len(self.window), 3)

    def learn_one(self, x: dict[str, float]) -> None:
        """Append one validated, finite observation.

        Args:
            x: Feature mapping matching the established schema.
        """
        prepared = self._schema.preview(x)
        self.window.append(prepared.values.tolist())
        self._cached_decomp = None
        self._schema.commit(prepared)

    def score_one(self, x: dict[str, float]) -> float:
        """Calculate squared Mahalanobis distance to the window mean.

        Args:
            x: Candidate feature mapping; it is not appended by this method.

        Returns:
            Squared Mahalanobis distance, or ``0.0`` before three reference
            observations exist.
        """
        prepared = self._schema.preview(x)
        if not self._schema.is_established or len(self.window) < 3:
            return 0.0
        _, whitened, _ = self._decomposed(prepared.values, compute_weighted=False)
        return float(whitened @ whitened)

    def attribute_one(self, x: dict[str, float]) -> dict[str, float]:
        """Return each feature's share of ``score_one(x)``.

        The squared distance ``d' S^-1 d`` splits into ``d_j (S^-1 d)_j`` per
        feature, so the shares sum to the score. A share is negative when the
        feature's deviation is what its correlations with the others predict,
        which makes the event less unusual. All shares are 0 before three
        observations.
        """
        prepared = self._schema.preview(x)
        names = prepared.names
        if not self._schema.is_established or len(self.window) < 3:
            return dict.fromkeys(names, 0.0)
        difference, _, weighted = self._decomposed(
            prepared.values, compute_weighted=True
        )
        assert weighted is not None
        return dict(zip(names, (difference * weighted).tolist(), strict=True))

    def _window_decomposition(
        self, n_features: int
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray | None]:
        cached = self._cached_decomp
        if cached is not None:
            return cached
        previous_points = _window_rows(self.window, n_features)
        if self._rust is not None:
            origin = previous_points[0].copy()
            offset_factor, scale, means = self._rust.center_window(
                previous_points, reduction_block()
            )
            if scale == 0.0:
                cached = (origin, 1.0, 0.0, origin, None)
                self._cached_decomp = cached
                return cached
            cov_matrix = _centered_covariance(previous_points.T, self.bias)
            return self._factor(
                origin, offset_factor, scale, np.asarray(means), cov_matrix
            )
        origin = previous_points[0]
        if np.all(previous_points == origin):
            # Preserve the absolute 1e-6 covariance floor for constant windows,
            # where there is no observed variance to define a relative scale.
            cached = (origin, 1.0, 0.0, origin, None)
            self._cached_decomp = cached
            return cached

        # Center before selecting a common scale: a large constant coordinate
        # must not suppress the variance of smaller changing coordinates.
        with np.errstate(over="ignore"):
            offsets = previous_points - origin
        offset_factor = 1.0
        if not np.all(np.isfinite(offsets)):
            # Opposite finite extremes can overflow when subtracted directly.
            offset_factor = 0.5
            offsets = previous_points * offset_factor - origin * offset_factor
        scale = float(np.max(np.abs(offsets)))
        scaled_points = offsets / scale

        cov_matrix = np.atleast_2d(np.cov(scaled_points, rowvar=False, bias=self.bias))
        return self._factor(
            origin, offset_factor, scale, np.mean(scaled_points, axis=0), cov_matrix
        )

    def _factor(
        self,
        origin: np.ndarray,
        offset_factor: float,
        scale: float,
        mean: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray | None]:
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        if eigenvalues[0] <= 1e-12 * eigenvalues[-1]:
            regularization = 1e-6 * float(np.trace(cov_matrix)) / len(cov_matrix)
            cov_matrix += regularization * np.eye(len(cov_matrix))

        # Solving through a positive-definite factor yields a squared norm,
        # avoiding unstable explicit inverses and negative squared distances.
        factor = np.linalg.cholesky(cov_matrix)
        cached = (origin, offset_factor, scale, mean, factor)
        self._cached_decomp = cached
        return cached

    def _decomposed(
        self, values: np.ndarray, *, compute_weighted: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``(d, L^-1 d, S^-1 d)`` for the window, where ``S = L L'``.

        All three are in one common scale of the features.
        """
        origin, offset_factor, scale, mean, factor = self._window_decomposition(
            values.size
        )
        if factor is None:
            whitened = (values - origin) / 1e-3
            return whitened, whitened, whitened

        if self._rust is not None:
            diff = values.copy()
            self._rust.query_difference(diff, origin, offset_factor, scale, mean)
        else:
            with np.errstate(over="ignore"):
                query_offset = values * offset_factor - origin * offset_factor
            scaled_query = query_offset / scale
            overflowed = np.isinf(query_offset)
            if np.any(overflowed):
                scaled_query[overflowed] = (
                    values[overflowed] * offset_factor / scale
                    - origin[overflowed] * offset_factor / scale
                )
            diff = scaled_query - mean
        whitened = np.linalg.solve(factor, diff)
        weighted = np.linalg.solve(factor.T, whitened) if compute_weighted else None
        return diff, whitened, weighted
