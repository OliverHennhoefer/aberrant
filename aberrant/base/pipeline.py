"""Composition with distinct transformer and model capabilities."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from typing import Any, NoReturn, Self, cast, overload

from aberrant.exceptions import IncompatibleComponentError, PipelineError

from .protocols import (
    FeatureMap,
    ModelProtocol,
    TransactionalLearnerProtocol,
    TransformerProtocol,
)
from .readiness import Readiness

_NUMERIC_SCORE_TYPES = (int, float)


class Pipeline:
    """Chain transformers with a transformer or model terminal.

    Construction returns a :class:`TransformerPipeline` or :class:`ModelPipeline`
    exposing only the terminal's capability. Learning uses post-update
    transformations; transformation and scoring never invoke learning methods.
    Nested pipelines are flattened into one prefix and terminal.
    """

    @overload
    def __new__(
        cls, first: TransformerProtocol, second: TransformerProtocol
    ) -> TransformerPipeline: ...

    @overload
    def __new__(
        cls, first: TransformerProtocol, second: ModelProtocol
    ) -> ModelPipeline: ...

    # Mypy rejects a union in __new__ even when both variants subclass Pipeline.
    def __new__(  # type: ignore[misc]
        cls, first: TransformerProtocol, second: TransformerProtocol | ModelProtocol
    ) -> TransformerPipeline | ModelPipeline:
        if not isinstance(first, TransformerProtocol) or isinstance(
            first, ModelProtocol
        ):
            raise IncompatibleComponentError(
                first.__class__.__name__, "an unambiguous transformer component"
            )
        is_transformer = isinstance(second, TransformerProtocol)
        is_model = isinstance(second, ModelProtocol)
        if is_transformer == is_model:
            raise IncompatibleComponentError(
                second.__class__.__name__,
                "an unambiguous transformer or model component",
            )
        pipeline: TransformerPipeline | ModelPipeline
        if cls is Pipeline:
            pipeline = (
                object.__new__(TransformerPipeline)
                if is_transformer
                else object.__new__(ModelPipeline)
            )
        elif (issubclass(cls, TransformerPipeline) and is_transformer) or (
            issubclass(cls, ModelPipeline) and is_model
        ):
            pipeline = object.__new__(cls)
        else:
            raise IncompatibleComponentError(
                second.__class__.__name__,
                f"a terminal compatible with {cls.__name__}",
            )
        pipeline._initialize(first, second)
        return pipeline

    def _initialize(
        self, first: TransformerProtocol, second: TransformerProtocol | ModelProtocol
    ) -> None:
        prefix = first.stages if isinstance(first, TransformerPipeline) else (first,)
        self._prefix: tuple[TransformerProtocol, ...]
        self._terminal: TransformerProtocol | ModelProtocol
        if isinstance(second, Pipeline):
            self._prefix = prefix + second._prefix
            self._terminal = second._terminal
        else:
            self._prefix = prefix
            self._terminal = second
        self._prefix_transactional = tuple(
            isinstance(stage, TransactionalLearnerProtocol) for stage in self._prefix
        )
        self._terminal_transactional = isinstance(
            self._terminal, TransactionalLearnerProtocol
        )
        self._has_transactional = (
            any(self._prefix_transactional) or self._terminal_transactional
        )

    @property
    def first(self) -> TransformerProtocol:
        """Return the transformer prefix as a composable component."""
        first = self._prefix[0]
        for stage in self._prefix[1:]:
            first = Pipeline(first, stage)
        return first

    @property
    def second(self) -> TransformerProtocol | ModelProtocol:
        """Return the terminal component."""
        return self._terminal

    @property
    def ends_in_transformer(self) -> bool:
        """Whether this pipeline can transform output and accept another stage."""
        return isinstance(self, TransformerPipeline)

    @property
    def readiness(self) -> Readiness:
        """The first stage that is not ready, otherwise the terminal's readiness."""
        for transformer in self._prefix:
            readiness = transformer.readiness
            if not readiness.ready:
                return readiness
        return self._terminal.readiness

    def learn_one(self, x: FeatureMap) -> None:
        """Learn from one sample using each prefix transformer's updated state."""
        if not self._has_transactional:
            current = x
            for transformer in self._prefix:
                transformer.learn_one(current)
                current = self._checked_transform(transformer, current)
            self._terminal.learn_one(current)
            return
        with ExitStack() as transaction:
            current = x
            for transformer, is_transactional in zip(
                self._prefix, self._prefix_transactional, strict=True
            ):
                if is_transactional:
                    transaction.enter_context(
                        cast(
                            "TransactionalLearnerProtocol", transformer
                        ).learning_transaction(current)
                    )
                transformer.learn_one(current)
                current = self._checked_transform(transformer, current)
            if self._terminal_transactional:
                transaction.enter_context(
                    cast(
                        "TransactionalLearnerProtocol", self._terminal
                    ).learning_transaction(current)
                )
            self._terminal.learn_one(current)

    def _transform_prefix(self, x: FeatureMap) -> FeatureMap:
        for transformer in self._prefix:
            x = self._checked_transform(transformer, x)
        return x

    def get_params(self) -> dict[str, Any]:
        """Return the two components this pipeline was built from."""
        return {"first": self.first, "second": self.second}

    def clone(self) -> Self:
        """Return a new, untrained pipeline of clones of every stage.

        Raises:
            TypeError: A stage has no ``clone()``.
        """
        stages = [_cloned(stage) for stage in (*self._prefix, self._terminal)]
        pipeline = stages[0]
        for stage in stages[1:]:
            pipeline = Pipeline(pipeline, stage)
        return cast("Self", pipeline)

    def reset(self) -> None:
        """Forget everything learned, as if this pipeline were just built."""
        fresh = self.clone()
        self._prefix = fresh._prefix
        self._terminal = fresh._terminal
        self._prefix_transactional = fresh._prefix_transactional
        self._terminal_transactional = fresh._terminal_transactional
        self._has_transactional = fresh._has_transactional

    def __getnewargs__(
        self,
    ) -> tuple[TransformerProtocol, TransformerProtocol | ModelProtocol]:
        return self.first, self.second

    def __repr__(self) -> str:
        components = (*self._prefix, self._terminal)
        return f"Pipeline({' | '.join(repr(component) for component in components)})"

    def __str__(self) -> str:
        return " | ".join(
            component.__class__.__name__
            for component in (*self._prefix, self._terminal)
        )

    @staticmethod
    def _checked_transform(
        transformer: TransformerProtocol, x: FeatureMap
    ) -> FeatureMap:
        transformed = transformer.transform_one(x)
        if not isinstance(transformed, dict):
            raise PipelineError(
                "Each transformer must return a dict[str, float] from transform_one."
            )
        return transformed


def _cloned(stage: Any) -> Any:
    clone = getattr(stage, "clone", None)
    if not callable(clone):
        raise TypeError(f"{type(stage).__name__} has no clone() to rebuild it from")
    return clone()


class TransformerPipeline(Pipeline):
    """A composable pipeline exposing transformed features."""

    _terminal: TransformerProtocol

    @property
    def stages(self) -> tuple[TransformerProtocol, ...]:
        """All transformer stages in execution order."""
        return (*self._prefix, self._terminal)

    def transform_one(self, x: FeatureMap) -> FeatureMap:
        """Apply the learned transformer stages without calling ``learn_one``."""
        return self._checked_transform(self._terminal, self._transform_prefix(x))

    @overload
    def __or__(self, other: TransformerProtocol) -> TransformerPipeline: ...

    @overload
    def __or__(self, other: ModelProtocol) -> ModelPipeline: ...

    def __or__(
        self, other: TransformerProtocol | ModelProtocol
    ) -> TransformerPipeline | ModelPipeline:
        return Pipeline(self, other)


class ModelPipeline(Pipeline):
    """A terminal pipeline exposing anomaly scores."""

    _terminal: ModelProtocol

    def score_one(self, x: FeatureMap) -> float:
        """Transform and score an event without calling any stage's ``learn_one``.

        The score is ``0.0`` while any stage is not ready.
        """
        if not self.readiness.ready:
            return 0.0
        score = self._terminal.score_one(self._transform_prefix(x))
        if not isinstance(score, _NUMERIC_SCORE_TYPES):
            raise PipelineError(
                "The final component must return a numeric score from score_one."
            )
        return float(score)

    def learn_many(self, xs: Iterable[FeatureMap]) -> None:
        """Learn the events of ``xs`` in order."""
        for x in xs:
            self.learn_one(x)

    def score_many(self, xs: Iterable[FeatureMap]) -> list[float]:
        """Score the events of ``xs`` against the current state, without learning."""
        return [self.score_one(x) for x in xs]

    def __or__(self, other: NoReturn) -> NoReturn:
        raise IncompatibleComponentError(
            self._terminal.__class__.__name__,
            "a transformer-ending pipeline before another component",
        )
