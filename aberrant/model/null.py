"""Null model for baseline anomaly detection."""

from collections.abc import Iterable
from typing import cast

from aberrant._utils.backend import Backend
from aberrant.base._backend import BackendSupport
from aberrant.base.model import BaseModel


class NullModel(BackendSupport, BaseModel):
    """
    Null model that serves as a baseline for anomaly detection.

    This model never learns from data and always returns a score of 0.0,
    indicating no anomalies are detected. It's useful as a baseline for
    comparing other anomaly detection models.

    Args:
        backend: Use Python, require Rust or select automatically for batch
            scores. A single event always returns the same literal zero.

    Examples:
        ```python
        from aberrant.model import NullModel

        model = NullModel()
        score = model.score_one({"feature1": 1.0, "feature2": 2.0})
        model.learn_one({"feature1": 1.0, "feature2": 2.0})
        assert score == 0.0
        ```
    """

    def __init__(self, *, backend: Backend = "auto") -> None:
        """Initialize the null model."""
        super().__init__()
        self._init_backend(backend)

    def learn_one(self, x: dict[str, float]) -> None:
        """
        Update the model with a single data point.

        This method does nothing as the null model never learns.

        Args:
            x: Feature dictionary with string keys and float values.
        """
        pass

    def score_one(self, x: dict[str, float]) -> float:
        """
        Compute anomaly score for a single data point.

        Args:
            x: Feature dictionary with string keys and float values.

        Returns:
            Always returns 0.0 (no anomaly detected).
        """
        return 0.0

    def score_many(self, xs: Iterable[dict[str, float]]) -> list[float]:
        """Emit one zero per event, including for single-pass iterators."""
        if self._rust is not None and type(self) is NullModel:
            return cast(list[float], self._rust.null_scores(xs))
        return super().score_many(xs)
