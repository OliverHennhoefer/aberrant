"""The score history that the calibrators of one stream share."""

from __future__ import annotations

import bisect
import math
from collections import deque
from itertools import islice

from aberrant._utils.validation import coerce_integer_count

# The longest lookback a method asks of the history, beyond its window.
LOOKBACK = 1024


class ScoreHistory:
    """The latest scores in arrival order, and the last ``window_size`` of them sorted.

    Every calibrator of one score stream reads the same history. A calibrator
    learns a score in :meth:`~aberrant.calibration.OnlineCalibrator.update`
    before the score joins the history, so it adapts against the window it
    predicted from.

    The history keeps the last ``max(window_size, lookback)`` scores, so its memory
    stays bounded on an endless stream.

    Args:
        window_size: Number of recent scores in the calibration window.
        lookback: Number of recent scores that :meth:`recent`,
            :meth:`recent_range` and :meth:`spread` can reach.
    """

    def __init__(self, window_size: int, lookback: int = LOOKBACK) -> None:
        self.window_size = coerce_integer_count(window_size, label="window_size")
        self.lookback = max(
            self.window_size, coerce_integer_count(lookback, label="lookback")
        )
        # One more than the window, so the score leaving it is still at hand.
        self._recent: deque[float] = deque(maxlen=self.lookback + 1)
        self._sorted: list[float] = []
        self._count = 0
        self._max_abs = 0.0

    @property
    def count(self) -> int:
        """Number of scores seen."""
        return self._count

    @property
    def window_sorted(self) -> list[float]:
        """The calibration window in ascending order. Do not mutate."""
        return self._sorted

    @property
    def max_abs_score(self) -> float:
        """Largest absolute score seen."""
        return self._max_abs

    def push(self, score: float) -> None:
        """Add a score, dropping the oldest one from the window when full."""
        self._recent.append(score)
        self._count += 1
        bisect.insort_left(self._sorted, score)
        if len(self._sorted) > self.window_size:
            _remove_sorted(self._sorted, self._recent[-1 - self.window_size])
        self._max_abs = max(self._max_abs, abs(score))

    def recent(self, n: int) -> list[float]:
        """The last ``n`` scores, oldest first."""
        if n > self.lookback:
            raise ValueError(
                f"The history keeps the last {self.lookback} scores; {n} were asked for"
            )
        out = list(islice(reversed(self._recent), n))
        out.reverse()
        return out

    def recent_range(self, n: int) -> float:
        """Largest absolute score among the last ``n`` scores."""
        if n > self.lookback:
            raise ValueError(
                f"The history keeps the last {self.lookback} scores; {n} were asked for"
            )
        if n == self.window_size:
            if not self._sorted:
                return 0.0
            return max(abs(self._sorted[0]), abs(self._sorted[-1]))
        return max((abs(s) for s in islice(reversed(self._recent), n)), default=0.0)

    def spread(self, n: int) -> float:
        """Range (max - min) of the last ``n`` scores, 0 for fewer than two values."""
        if n > self.lookback:
            raise ValueError(
                f"The history keeps the last {self.lookback} scores; {n} were asked for"
            )
        if n == self.window_size:
            if not self._sorted:
                return 0.0
            low, high = self._sorted[0], self._sorted[-1]
            return high - low if high > low else 0.0
        iterator = islice(reversed(self._recent), n)
        first = next(iterator, None)
        if first is None:
            return 0.0
        low = high = first
        for s in iterator:
            if s < low:
                low = s
            elif s > high:
                high = s
        return high - low if high > low else 0.0

    def cap(self, q: float) -> float:
        """Clip a threshold to the largest absolute score seen.

        This also makes infinite thresholds finite. A threshold is unchanged
        before the first score, and NaN becomes the largest absolute score.
        """
        if not self._count:
            return q
        if math.isnan(q):
            return self._max_abs
        return max(-self._max_abs, min(self._max_abs, q))

    def conformal_quantile(self, beta: float) -> float:
        """The ``ceil((n + 1) beta)``-th smallest score of the window.

        ``+inf`` when that rank exceeds the window, ``-inf`` when ``beta <= 0``.
        """
        return conformal_quantile(self._sorted, beta)


def conformal_quantile(sorted_scores: list[float], beta: float) -> float:
    """Conformal quantile of ascending scores at level ``beta``."""
    n = len(sorted_scores)
    if beta <= 0:
        return -math.inf
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * beta - 1e-12)
    if rank > n:
        return math.inf
    return sorted_scores[max(rank, 1) - 1]


def pinball(y: float, q: float, tau: float) -> float:
    """Pinball (quantile) loss of predicting ``q`` for ``y`` at level ``tau``."""
    d = y - q
    return tau * d if d >= 0 else (tau - 1) * d


def _remove_sorted(values: list[float], value: float) -> None:
    index = bisect.bisect_left(values, value)
    if index < len(values) and values[index] == value:
        del values[index]
