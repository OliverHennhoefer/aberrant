"""Shared rolling matrix-profile lifecycle and exact distance kernels."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable
from functools import lru_cache
from itertools import chain, islice
from types import ModuleType
from typing import Any, cast

import numpy as np

from aberrant._utils.backend import Backend, reduction_block
from aberrant._utils.validation import FeatureSchema, PreparedFeatures
from aberrant.base._backend import BackendSupport
from aberrant.base.model import BaseModel
from aberrant.base.readiness import Readiness


def _resolve_parameters(
    subsequence_length: int,
    window_size: int | None,
    normalize: bool,
    exclusion_zone: int | None,
) -> tuple[int, int]:
    """Validate shared configuration and resolve capacity and exclusion defaults."""
    parameters = {
        "subsequence_length": subsequence_length,
        "window_size": window_size,
        "exclusion_zone": exclusion_zone,
    }
    for name, value in parameters.items():
        if value is None and name != "subsequence_length":
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if subsequence_length < 2:
        raise ValueError("subsequence_length must be at least 2")
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be a boolean")
    resolved_zone = (
        (subsequence_length + 3) // 4 if exclusion_zone is None else exclusion_zone
    )
    resolved_window = 16 * subsequence_length if window_size is None else window_size
    if resolved_zone < 0:
        raise ValueError("exclusion_zone must be nonnegative")
    if resolved_window < subsequence_length + resolved_zone + 1:
        raise ValueError(
            "window_size must be at least subsequence_length + exclusion_zone + 1"
        )
    return resolved_window, resolved_zone


type _Summary = tuple[int, float, float]


class _NativeRows[T: float | np.ndarray | _Summary | list[_Summary]]:
    """Typed Python view of rows in a bounded Rust history.

    Raw rows are scalars or vectors. Statistic rows are triples or one
    triple per channel. Snapshots retain the original deque layout.
    """

    def __init__(self, module: ModuleType, source: deque[T]) -> None:
        self._module = module
        self.maxlen = source.maxlen
        self._rows: Any = None
        self._shape: tuple[int, ...] = ()
        for row in source:
            self.append(row)

    def __len__(self) -> int:
        return 0 if self._rows is None else len(self._rows)

    def append(self, value: T) -> None:
        if self._rows is None:
            self._shape = np.asarray(value).shape
            self._rows = self._module.ProfileRows(math.prod(self._shape), self.maxlen)
        if isinstance(value, float):
            self._rows.append([value])
        elif isinstance(value, np.ndarray):
            self._rows.append(value.tolist())
        elif isinstance(value, tuple):
            self._rows.append(value)
        else:
            self._rows.append(list(chain.from_iterable(value)))

    def read(self, start: int, count: int) -> np.ndarray:
        values = np.empty((count, *self._shape), dtype=np.float64)
        if count:
            self._rows.read(start, values)
        return values

    def preview(self, start: int, value: T) -> np.ndarray:
        values = np.empty((len(self) - start + 1, *self._shape), dtype=np.float64)
        self._rows.read(start, values[:-1])
        values[-1] = np.asarray(value)
        return values

    def as_deque(self, *, statistics: bool) -> deque[T]:
        rows: deque[Any] = deque(maxlen=self.maxlen)
        for row in self.read(0, len(self)):
            if statistics:
                if row.ndim == 1:
                    rows.append(_triple(row))
                else:
                    rows.append([_triple(channel) for channel in row])
            elif row.ndim == 0:
                rows.append(float(row))
            else:
                rows.append(row.copy())
        return rows


def _triple(values: np.ndarray) -> tuple[int, float, float]:
    return int(values[0]), float(values[1]), float(values[2])


class _BaseRollingMatrixProfile[
    Sample: (float, np.ndarray),
    Statistics: (tuple[int, float, float], list[tuple[int, float, float]]),
](BackendSupport, BaseModel):
    """Keep observations, window statistics, and absolute indices aligned."""

    _expected_size: int | None = None

    def __init__(
        self,
        *,
        subsequence_length: int,
        window_size: int | None = None,
        normalize: bool = True,
        exclusion_zone: int | None = None,
        backend: Backend = "auto",
    ) -> None:
        resolved_window, resolved_zone = _resolve_parameters(
            subsequence_length, window_size, normalize, exclusion_zone
        )
        self.subsequence_length = subsequence_length
        self.window_size = resolved_window
        self.normalize = normalize
        self.exclusion_zone = resolved_zone
        self._init_backend(backend)
        self._reset_state()

    def _reset_state(self) -> None:
        """Clear history, schema, and absolute indices; preserve configuration."""
        self._schema = FeatureSchema(expected_size=self._expected_size)
        self._init_rows(
            deque(maxlen=self.window_size),
            deque(maxlen=self.window_size - self.subsequence_length + 1),
        )
        self._samples_seen = 0

    def _init_rows(self, samples: deque[Sample], summaries: deque[Statistics]) -> None:
        self._samples: deque[Sample] | _NativeRows[Sample] = (
            samples if self._rust is None else _NativeRows(self._rust, samples)
        )
        self._summaries: deque[Statistics] | _NativeRows[Statistics] = (
            summaries if self._rust is None else _NativeRows(self._rust, summaries)
        )

    @property
    def _history(self) -> deque[Sample]:
        if isinstance(self._samples, _NativeRows):
            return self._samples.as_deque(statistics=False)
        return self._samples

    @property
    def _statistics(self) -> deque[Statistics]:
        if isinstance(self._summaries, _NativeRows):
            return self._summaries.as_deque(statistics=True)
        return self._summaries

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_samples")
        state.pop("_summaries")
        state["_history"] = self._history
        state["_statistics"] = self._statistics
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        props = state.copy()
        samples = props.pop("_history")
        summaries = props.pop("_statistics")
        super().__setstate__(props)
        self._init_rows(samples, summaries)

    @property
    def n_samples_seen(self) -> int:
        """Number of successfully learned events since initialization or reset."""
        return self._samples_seen

    @property
    def n_history(self) -> int:
        """Number of retained observations, at most ``window_size``."""
        return len(self._samples)

    @property
    def readiness(self) -> Readiness:
        """Ready once the next event has an eligible reference subsequence."""
        return Readiness.after(
            self._samples_seen, self.subsequence_length + self.exclusion_zone
        )

    def _learn(
        self,
        prepared: PreparedFeatures,
        value: Sample,
        summarize: Callable[[np.ndarray, ModuleType | None], Statistics],
    ) -> None:
        statistics = None
        if len(self._samples) >= self.subsequence_length - 1:
            if isinstance(self._samples, _NativeRows):
                query = self._samples.preview(
                    len(self._samples) - self.subsequence_length + 1, value
                )
            else:
                # Iterate from the newest end so learning remains O(m), not O(W).
                tail: list[Sample] = list(
                    islice(reversed(self._samples), self.subsequence_length - 1)
                )
                query = np.asarray([*reversed(tail), value], dtype=np.float64)
            statistics = summarize(query, self._rust)

        self._schema.commit(prepared)
        self._samples.append(value)
        if statistics is not None:
            self._summaries.append(statistics)
        self._samples_seen += 1

    def _query(
        self, value: Sample
    ) -> tuple[np.ndarray, np.ndarray, list[Statistics] | np.ndarray, int]:
        """Prepare an eligible reference series and query without advancing state."""
        egress = int(len(self._samples) == self.window_size)
        count = (
            len(self._samples)
            - egress
            + 1
            - self.subsequence_length
            - self.exclusion_zone
        )
        statistics: list[Statistics] | np.ndarray
        if isinstance(self._samples, _NativeRows) and isinstance(
            self._summaries, _NativeRows
        ):
            combined = self._samples.preview(egress, value)
            statistics = self._summaries.read(egress, count)
        else:
            history = np.asarray(self._history, dtype=np.float64)
            combined = np.concatenate(
                (history[egress:], np.asarray([value], dtype=np.float64))
            )
            statistics = list(islice(self._statistics, egress, egress + count))
        window_start = max(0, self._samples_seen - self.window_size + 1)
        return (
            combined[: count + self.subsequence_length - 1],
            combined[-self.subsequence_length :],
            statistics,
            window_start,
        )


@lru_cache(maxsize=256)
def _next_fast_length(size: int) -> int:
    """Return the smallest 5-smooth length of at least ``size``.

    It equals ``scipy.fft.next_fast_len(size, real=True)``: real FFTs are
    fastest on lengths whose only prime factors are 2, 3 and 5.
    """
    if size <= 6:
        return size
    best = 1 << (size - 1).bit_length()
    power_of_five = 1
    while power_of_five < best:
        odd_part = power_of_five
        while odd_part < best:
            quotient = -(-size // odd_part)
            candidate = odd_part << (quotient - 1).bit_length()
            best = min(best, candidate)
            odd_part *= 3
        power_of_five *= 5
    return best


def _valid_convolution(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Return ``scipy.signal.fftconvolve(signal, kernel, mode="valid")``.

    The kernel must have at least two values and must not be longer than the
    signal. This makes the same real FFT calls at the same fast length as
    SciPy, without its general shape handling, which dominated the cost of
    these short transforms. NumPy and SciPy share the pocketfft kernels, so
    the result matches SciPy to the last bit or two.
    """
    length = _next_fast_length(signal.size + kernel.size - 1)
    spectrum = np.fft.rfft(signal, length) * np.fft.rfft(kernel, length)
    full = np.fft.irfft(spectrum, length)
    return cast(np.ndarray, full[kernel.size - 1 : signal.size])


def _statistics_array(flat: Iterable[float], shape: tuple[int, ...]) -> np.ndarray:
    """Read flattened window statistics into a float64 array of ``shape``.

    ``np.fromiter`` with a known count builds the array ``np.asarray`` would
    build from the nested tuples, in one pass instead of a shape discovery
    pass and a copy pass.
    """
    return np.fromiter(flat, dtype=np.float64, count=math.prod(shape)).reshape(shape)


def _window_statistics(
    values: np.ndarray, rust: ModuleType | None = None
) -> tuple[int, float, float]:
    """Return a power-of-two exponent, mean offset, and population deviation.

    Statistics use scaled differences from the first value. Scaling by a power
    of two preserves small differences at large offsets and also keeps very
    small or large finite inputs away from squared-norm underflow/overflow.
    """
    if rust is not None:
        centered = np.empty(values.size, dtype=np.float64)
        exponent, mean = rust.profile_center(values, centered, reduction_block())
        return exponent, mean, float(np.linalg.norm(centered)) / math.sqrt(values.size)

    exponent = math.frexp(float(np.max(np.abs(values))))[1]
    scaled = np.ldexp(values, -exponent)
    shifted = scaled - scaled[0]
    mean = float(np.mean(shifted))
    std = float(np.linalg.norm(shifted - mean)) / math.sqrt(values.size)
    return exponent, mean, std


def _multivariate_window_statistics(
    values: np.ndarray,
    rust: ModuleType | None = None,
) -> list[tuple[int, float, float]]:
    return [
        _window_statistics(values[:, channel], rust)
        for channel in range(values.shape[1])
    ]


def _normalized_window(
    values: np.ndarray, statistics: tuple[int, float, float] | np.ndarray
) -> np.ndarray:
    exponent, mean, std = statistics
    scaled = np.ldexp(values, -int(exponent))
    return cast(np.ndarray, ((scaled - scaled[0]) - mean) / std)


def _distance_bounds(
    series: np.ndarray,
    query: np.ndarray,
    statistics: np.ndarray,
    query_statistics: tuple[int, float, float],
    *,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute MASS squared distances and conservative roundoff allowances.

    These estimates only screen candidates. Every potential minimum is measured
    directly, including candidates whose FFT estimate is ill-conditioned.
    Return squared lower/upper bounds and their distance scale exponent.
    Multiply their square roots by 2**exponent to recover distance units.
    """
    m = query.size
    if normalize and query_statistics[2] == 0.0:
        squared = np.where(statistics[:, 2] == 0.0, 0.0, float(m))
        return squared, squared.copy(), 0

    exponent = math.frexp(float(np.max(np.abs(series))))[1]
    if not normalize:
        exponent = max(exponent, query_statistics[0])
    scaled = np.ldexp(series, -exponent)
    centered = scaled - scaled[0]
    shifts = statistics[:, 0].astype(np.int64) - exponent
    means = centered[: statistics.shape[0]] + np.ldexp(statistics[:, 1], shifts)
    deviations = np.ldexp(statistics[:, 2], shifts)

    if normalize:
        transformed_query = _normalized_window(query, query_statistics)
    else:
        transformed_query = np.ldexp(query, -exponent) - scaled[0]
    products = _valid_convolution(centered, transformed_query[::-1])

    # FFT forward/inverse error grows with transform depth and operand norms.
    # The margin also covers moment arithmetic and the subsequent subtraction.
    depth = max(1, (series.size + m - 2).bit_length())
    rounding = 64.0 * np.finfo(np.float64).eps * (m + depth)
    # Bound the operand norms by sqrt(length) * max(abs(x)); squaring very
    # small values in an ordinary norm would underflow and erase this margin.
    product_error = (
        rounding
        * math.sqrt(series.size * m)
        * float(np.max(np.abs(centered)))
        * float(np.max(np.abs(transformed_query)))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if normalize:
            covariance = products - means * float(np.sum(transformed_query))
            squared = 2.0 * m - 2.0 * covariance / deviations
            error = 2.0 * product_error / deviations + rounding * m
            constant = statistics[:, 2] == 0.0
            squared[constant] = float(m)
            error[constant] = 0.0
        else:
            energy = m * (deviations * deviations + means * means)
            query_energy = float(np.dot(transformed_query, transformed_query))
            squared = energy + query_energy - 2.0 * products
            error = np.maximum(
                2.0 * product_error + rounding * (energy + query_energy),
                np.finfo(np.float64).tiny,
            )

        unreliable = ~np.isfinite(squared) | ~np.isfinite(error) | (squared < -error)
        lower = np.maximum(0.0, squared - error)
        upper = np.maximum(0.0, squared + error)
    lower[unreliable] = 0.0
    upper[unreliable] = np.inf
    return lower, upper, 0 if normalize else exponent


def _screen(
    series: np.ndarray,
    query: np.ndarray,
    statistics: np.ndarray,
    query_stats: tuple[int, float, float],
    *,
    normalize: bool,
    rust: ModuleType | None,
    joint: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Screen by squared distance, or by rescaled distance for joint matches."""
    if rust is None or (normalize and query_stats[2] == 0.0):
        lower, upper, exponent = _distance_bounds(
            series, query, statistics, query_stats, normalize=normalize
        )
        return _rescale_bounds(lower, upper, exponent) if joint else (lower, upper)

    centered = np.empty(series.size, dtype=np.float64)
    transformed = np.empty(query.size, dtype=np.float64)
    params = rust.profile_transform(
        series, query, query_stats, normalize, (centered, transformed)
    )
    products = _valid_convolution(centered, transformed[::-1])
    reduction = float(
        np.sum(transformed) if normalize else np.dot(transformed, transformed)
    )
    lower = np.empty(products.size, dtype=np.float64)
    upper = np.empty_like(lower)
    rust.profile_bounds(
        (centered, statistics, products),
        params,
        reduction,
        normalize,
        joint,
        (lower, upper),
    )
    return lower, upper


def _nearest_match(
    series: np.ndarray,
    query: np.ndarray,
    statistics: list[tuple[int, float, float]] | np.ndarray,
    *,
    normalize: bool,
    rust: ModuleType | None = None,
) -> tuple[float, int]:
    """Find the exact nearest eligible window, resolving ties chronologically."""
    m = query.size
    query_statistics = _window_statistics(query, rust)
    stats = (
        statistics
        if isinstance(statistics, np.ndarray)
        else _statistics_array(chain.from_iterable(statistics), (len(statistics), 3))
    )
    constants = stats[:, 2] == 0.0
    if normalize and query_statistics[2] == 0.0:
        matches = np.flatnonzero(constants)
        return (0.0, int(matches[0])) if matches.size else (math.sqrt(m), 0)

    lower, upper = _screen(
        series, query, stats, query_statistics, normalize=normalize, rust=rust
    )
    candidates = np.flatnonzero(lower <= float(np.min(upper)))
    normalized_query = (
        _normalized_window(query, query_statistics) if normalize else query
    )
    best_distance = math.inf
    best_index = 0
    for candidate in candidates:
        index = int(candidate)
        reference = series[index : index + m]
        if normalize:
            distance = (
                math.sqrt(m)
                if constants[index]
                else float(
                    np.linalg.norm(
                        _normalized_window(reference, statistics[index])
                        - normalized_query
                    )
                )
            )
        else:
            # math.dist uses a scaled norm, including for subnormal differences.
            distance = math.dist(reference, query)
        if distance < best_distance:
            best_distance, best_index = distance, index
            if distance == 0.0:
                break
    if not math.isfinite(best_distance):
        raise OverflowError("Nearest Euclidean distance exceeds the float64 range")
    return best_distance, best_index


def _rescale_bounds(
    lower: np.ndarray, upper: np.ndarray, exponent: int
) -> tuple[np.ndarray, np.ndarray]:
    """Put squared channel bounds into common distance units, rounding outward."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lower = np.maximum(0.0, np.nextafter(np.sqrt(lower), -np.inf))
        upper = np.nextafter(np.sqrt(upper), np.inf)
        lower = np.maximum(0.0, np.nextafter(np.ldexp(lower, exponent), -np.inf))
        upper = np.nextafter(np.ldexp(upper, exponent), np.inf)
    unreliable = ~np.isfinite(lower) | ~np.isfinite(upper)
    lower[unreliable] = 0.0
    upper[unreliable] = np.inf
    return lower, upper


def _nearest_multivariate_match(
    series: np.ndarray,
    query: np.ndarray,
    statistics: list[list[tuple[int, float, float]]] | np.ndarray,
    *,
    normalize: bool,
    rust: ModuleType | None = None,
) -> tuple[float, int, list[float]]:
    """Minimize the largest channel distance at a common historical start."""
    m, channels = query.shape
    stats = (
        statistics
        if isinstance(statistics, np.ndarray)
        else _statistics_array(
            chain.from_iterable(chain.from_iterable(statistics)),
            (len(statistics), channels, 3),
        )
    )
    query_statistics = _multivariate_window_statistics(query, rust)
    lower = np.zeros(len(statistics))
    upper = np.zeros(len(statistics))
    transformed_queries = []
    for channel, query_stats in enumerate(query_statistics):
        channel_lower, channel_upper = _screen(
            series[:, channel],
            query[:, channel],
            stats[:, channel, :],
            query_stats,
            normalize=normalize,
            rust=rust,
            joint=True,
        )
        np.maximum(lower, channel_lower, out=lower)
        np.maximum(upper, channel_upper, out=upper)
        transformed_queries.append(
            _normalized_window(query[:, channel], query_stats)
            if normalize and query_stats[2] != 0.0
            else query[:, channel]
        )

    # Screen joint bounds only: the common winner need not be any channel's
    # individual nearest match. All plausible joint minima need refinement.
    candidates = np.flatnonzero(lower <= float(np.min(upper)))
    best_distance = math.inf
    best_index = 0
    best_channels: list[float] = []
    for candidate in candidates:
        index = int(candidate)
        distances = []
        pruned = False
        for channel, query_stats in enumerate(query_statistics):
            reference = series[index : index + m, channel]
            if normalize:
                reference_stats = statistics[index][channel]
                constant_reference = reference_stats[2] == 0.0
                constant_query = query_stats[2] == 0.0
                if constant_reference or constant_query:
                    distance = (
                        0.0 if constant_reference and constant_query else math.sqrt(m)
                    )
                else:
                    distance = float(
                        np.linalg.norm(
                            _normalized_window(reference, reference_stats)
                            - transformed_queries[channel]
                        )
                    )
            else:
                distance = math.dist(reference, query[:, channel])
            if distance >= best_distance:
                pruned = True
                break
            distances.append(distance)
        if pruned:
            continue
        joint_distance = max(distances)
        if joint_distance < best_distance:
            best_distance, best_index, best_channels = joint_distance, index, distances
            if joint_distance == 0.0:
                break
    if not math.isfinite(best_distance):
        raise OverflowError("Nearest Euclidean distance exceeds the float64 range")
    return best_distance, best_index, best_channels
