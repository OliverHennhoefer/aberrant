"""Bounded score retention and optional exact ranking metrics."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from importlib import import_module
from types import ModuleType
from typing import Any, cast

from aberrant._utils.backend import reduction_block
from aberrant.exceptions import MissingOptionalDependencyError

_Metric = Callable[[Sequence[int], Sequence[float]], float]


class RankingMetrics:
    """Keep only labeled scores and load the evaluation extra on demand."""

    def __init__(
        self, *, enabled: bool, window_size: int | None, use_rust: bool = False
    ) -> None:
        self._enabled = bool(enabled)
        self.pairs: deque[tuple[int, float]] = deque(maxlen=window_size)
        self._ap: _Metric | None = None
        self._auc: _Metric | None = None
        if self._enabled and not use_rust:
            self._load_metrics()

    def _load_metrics(self) -> tuple[_Metric, _Metric]:
        if self._ap is None or self._auc is None:
            try:
                metrics = import_module("sklearn.metrics")
            except ImportError as exc:
                raise MissingOptionalDependencyError(
                    "prequential_evaluator", "eval"
                ) from exc
            self._ap = cast(_Metric, metrics.average_precision_score)
            self._auc = cast(_Metric, metrics.roc_auc_score)
        return self._ap, self._auc

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        state.pop("_ap", None)
        state.pop("_auc", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self._ap = None
        self._auc = None

    def update(self, label: int | None, score: float) -> None:
        if self._enabled and label is not None:
            self.pairs.append((label, score))

    def snapshot(
        self, rust: ModuleType | None = None
    ) -> tuple[float | None, float | None, float | None]:
        if not self._enabled or not self.pairs:
            return None, None, None
        if rust is not None:
            result: tuple[float | None, float | None, float | None] = (
                rust.ranking_metrics(list(self.pairs), reduction_block())
            )
            return result
        ap_fn, auc_fn = self._load_metrics()
        labels, scores = zip(*self.pairs, strict=True)
        positives = sum(labels)
        prevalence = positives / len(labels)
        # AP is undefined without a positive class; ROC AUC needs both classes.
        ap = float(ap_fn(labels, scores)) if positives else None
        auc = float(auc_fn(labels, scores)) if 0 < positives < len(labels) else None
        return ap, auc, prevalence
