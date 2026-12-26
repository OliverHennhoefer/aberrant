"""Fill in missing feature values at the input boundary."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Literal

from aberrant._utils.backend import Backend
from aberrant._utils.validation import coerce_event_number, coerce_finite_number
from aberrant.base._backend import BackendSupport
from aberrant.base.readiness import Readiness
from aberrant.base.transformer import BaseTransformer
from aberrant.exceptions import ValidationError

Strategy = Literal["last", "mean", "constant"]
_STRATEGIES = ("last", "mean", "constant")


class Imputer(BackendSupport, BaseTransformer):
    """Fill in a missing value: an absent feature, ``None`` or NaN.

    Every other component rejects missing values, so an imputer goes first
    in a pipeline that receives them. ``"last"`` carries a feature's last
    observed value forward, ``"mean"`` uses the mean of its observed values
    and ``"constant"`` uses ``value``. Until a feature has been observed,
    ``"last"`` and ``"mean"`` fill in ``value`` too, and the imputer is not
    ready. Infinite and non-numeric values are rejected, not filled.

    The schema is ``features`` or else the keys of the first learned event;
    an event with any other key is rejected. Missing values never update the
    learned values. Output keeps the schema order, followed by
    ``{feature}_missing`` (1.0 or 0.0) for each feature when ``indicate``.

    Args:
        backend: Select Python, require Rust, or use Rust when installed (auto).
        strategy: ``"last"``, ``"mean"`` or ``"constant"``.
        value: Fill for ``"constant"``, and for a feature not yet observed.
        indicate: Add a missing indicator per feature, so a detector can
            learn how often values go missing.
        features: The schema, in output order; ``None`` takes the first
            learned event's keys.
    """

    def __init__(
        self,
        *,
        strategy: Strategy = "last",
        value: float = 0.0,
        indicate: bool = False,
        features: Sequence[str] | None = None,
        backend: Backend = "auto",
    ) -> None:
        if strategy not in _STRATEGIES:
            raise ValueError(f"strategy must be one of {', '.join(_STRATEGIES)}")
        if type(indicate) is not bool:
            raise ValueError("indicate must be a boolean")
        if isinstance(features, str | bytes):
            raise ValueError("features must be a sequence of names, not a string")
        names = None if features is None else tuple(features)
        if names is not None and (
            not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("features must be distinct, non-empty feature names")
        self.strategy = strategy
        self.value = coerce_finite_number(value, label="value")
        self.indicate = indicate
        self._init_backend(backend)
        self.features = None if names is None else list(names)
        self._names = names
        self._name_set: frozenset[str] | None = (
            None if names is None else frozenset(names)
        )
        self._indicator_pairs: tuple[tuple[str, str], ...] | None = (
            None
            if names is None or not indicate
            else tuple((name, f"{name}_missing") for name in names)
        )
        self._clashes_checked = False
        self._last: dict[str, float] = {}
        self._count: dict[str, int] = {}
        self._mean: dict[str, float] = {}

    @property
    def readiness(self) -> Readiness:
        """Ready once the schema is known and, unless constant, every feature
        has been observed."""
        if self._names is None:
            return Readiness(False, 0, 1)
        if self.strategy == "constant":
            return Readiness(True, 1, 1)
        observed = min(self._count.get(name, 0) for name in self._names)
        return Readiness(observed >= 1, min(observed, 1), 1)

    def _split(
        self, x: Mapping[str, object]
    ) -> tuple[tuple[str, ...], dict[str, float]]:
        names = self._names if self._names is not None else tuple(x)
        name_set = self._name_set if self._name_set is not None else frozenset(names)
        if self._rust is not None and (not self.indicate or self._clashes_checked):
            native: dict[str, float] | None = self._rust.observed_values(
                x, names, name_set
            )
            if native is not None:
                return names, native
        extra = [key for key in x if key not in name_set]
        if extra:
            raise ValidationError(f"Unexpected features: {sorted(extra)}")
        observed: dict[str, float] = {}
        for name in names:
            raw = x.get(name)
            if raw is None:
                continue
            try:
                number = float(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError) as error:
                raise ValidationError(f"Feature '{name}' must be numeric") from error
            if math.isnan(number):
                continue
            observed[name] = coerce_event_number(number, label=f"Feature '{name}'")
        if self.indicate and not self._clashes_checked:
            clashes = [
                f"{name}_missing" for name in names if f"{name}_missing" in name_set
            ]
            if clashes:
                raise ValidationError(f"Features already exist: {clashes}")
            if self._names is not None:
                self._clashes_checked = True
        return names, observed

    def learn_one(self, x: dict[str, float]) -> None:
        """Learn the observed values; missing ones change nothing."""
        names, observed = self._split(x)
        if self._names is None:
            self._names = names
            self._name_set = frozenset(names)
            if self.indicate:
                self._indicator_pairs = tuple(
                    (name, f"{name}_missing") for name in names
                )
                self._clashes_checked = True
        if self._rust is not None and self._rust.imputer_learn(
            observed, self._count, self._mean, self._last
        ):
            return
        for name, number in observed.items():
            count = self._count.get(name, 0) + 1
            mean = self._mean.get(name, 0.0)
            self._count[name] = count
            self._mean[name] = mean + number / count - mean / count
            self._last[name] = number

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        """The event with every missing value filled in, in schema order."""
        names, observed = self._split(x)
        if self._rust is not None and (
            not self.indicate or self._indicator_pairs is not None
        ):
            replacements = None
            if self.strategy == "last":
                replacements = self._last
            elif self.strategy == "mean":
                replacements = self._mean
            filled: dict[str, float] = self._rust.imputer_fill(
                names, observed, replacements, self.value, self._indicator_pairs
            )
            return filled
        result = {name: observed.get(name, self._fill(name)) for name in names}
        if self.indicate:
            pairs = (
                self._indicator_pairs
                if self._indicator_pairs is not None
                else tuple((name, f"{name}_missing") for name in names)
            )
            for name, indicator in pairs:
                result[indicator] = 0.0 if name in observed else 1.0
        return result

    def _fill(self, name: str) -> float:
        if self.strategy == "last":
            return self._last.get(name, self.value)
        if self.strategy == "mean":
            return self._mean.get(name, self.value)
        return self.value

    @contextmanager
    def learning_transaction(self, x: dict[str, float]) -> Iterator[None]:
        """Restore the schema and learned values if a pipeline update fails."""
        saved = (
            self._names,
            self._name_set,
            self._indicator_pairs,
            self._clashes_checked,
            dict(self._last),
            dict(self._count),
            dict(self._mean),
        )
        try:
            yield
        except BaseException:
            (
                self._names,
                self._name_set,
                self._indicator_pairs,
                self._clashes_checked,
                self._last,
                self._count,
                self._mean,
            ) = saved
            raise
