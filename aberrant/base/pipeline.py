"""Composition with distinct transformer and model capabilities."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from typing import Any, NoReturn, Self, cast, overload

from aberrant._utils.backend import Backend
from aberrant.base._backend import BackendSelection
from aberrant.exceptions import IncompatibleComponentError, PipelineError

from .protocols import (
    FeatureMap,
    ModelProtocol,
    TransactionalLearnerProtocol,
    TransformerProtocol,
)
from .readiness import Readiness

_NUMERIC_SCORE_TYPES = (int, float)


class Pipeline(BackendSelection):
    """Chain transformers with a transformer or model terminal.

    Construction returns a :class:`TransformerPipeline` or :class:`ModelPipeline`
    exposing only the terminal's capability. Learning uses post-update
    transformations; transformation and scoring never invoke learning methods.
    Nested pipelines are flattened into one prefix and terminal. The optional
    backend runs the prefix in order. Stages keep their own backend choices.
    """

    @overload
    def __new__(
        cls,
        first: TransformerProtocol,
        second: TransformerProtocol,
        *,
        backend: Backend = "auto",
    ) -> TransformerPipeline: ...

    @overload
    def __new__(
        cls,
        first: TransformerProtocol,
        second: ModelProtocol,
        *,
        backend: Backend = "auto",
    ) -> ModelPipeline: ...

    # Mypy rejects a union in __new__ even when both variants subclass Pipeline.
    def __new__(  # type: ignore[misc]
        cls,
        first: TransformerProtocol,
        second: TransformerProtocol | ModelProtocol,
        *,
        backend: Backend = "auto",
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
        pipeline._init_backend(backend)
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
            first = Pipeline(first, stage, backend=self.backend)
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
            self._terminal.learn_one(self._transform_prefix(x, learn=True))
            return
        with ExitStack() as transaction:
            current = self._transform_prefix(x, learn=True, transaction=transaction)
            if self._terminal_transactional:
                transaction.enter_context(
                    cast(
                        "TransactionalLearnerProtocol", self._terminal
                    ).learning_transaction(current)
                )
            self._terminal.learn_one(current)

    def _transform_prefix(
        self,
        x: FeatureMap,
        *,
        learn: bool = False,
        transaction: ExitStack | None = None,
    ) -> FeatureMap:
        if self._rust is not None:
            transformed: FeatureMap | None = self._rust.pipeline_forward(
                self._prefix, x, learn, self._prefix_transactional, transaction
            )
            if transformed is None:
                raise PipelineError(
                    "Each transformer must return a dict[str, float] from transform_one."
                )
            return transformed

        for index, transformer in enumerate(self._prefix):
            if learn:
                if transaction is not None and self._prefix_transactional[index]:
                    transaction.enter_context(
                        cast(
                            "TransactionalLearnerProtocol", transformer
                        ).learning_transaction(x)
                    )
                transformer.learn_one(x)
            x = self._checked_transform(transformer, x)
        return x

    def get_params(self) -> dict[str, Any]:
        """Return the two components this pipeline was built from."""
        params: dict[str, Any] = {"first": self.first, "second": self.second}
        if self.backend != "auto":
            params["backend"] = self.backend
        return params

    def clone(self) -> Self:
        """Return a new, untrained pipeline of clones of every stage.

        Raises:
            TypeError: A stage has no ``clone()``.
        """
        stages = [_cloned(stage) for stage in (*self._prefix, self._terminal)]
        pipeline = stages[0]
        for stage in stages[1:]:
            pipeline = Pipeline(pipeline, stage, backend=self.backend)
        return cast("Self", pipeline)

    def reset(self) -> None:
        """Forget everything learned, as if this pipeline were just built."""
        fresh = self.clone()
        self._prefix = fresh._prefix
        self._terminal = fresh._terminal
        self._prefix_transactional = fresh._prefix_transactional
        self._terminal_transactional = fresh._terminal_transactional
        self._has_transactional = fresh._has_transactional

    def __getnewargs_ex__(
        self,
    ) -> tuple[
        tuple[TransformerProtocol, TransformerProtocol | ModelProtocol],
        dict[str, Backend],
    ]:
        return (self.first, self.second), {"backend": self.backend}

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        state.pop("_rust", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Protocols 0 and 1 bypass __new__. Older pipelines have no selection.
        vars(self).update(state)
        self._init_backend(state.get("backend", "auto"))

    def __repr__(self) -> str:
        components = (*self._prefix, self._terminal)
        selection = "" if self.backend == "auto" else f", backend={self.backend!r}"
        return f"Pipeline({' | '.join(repr(component) for component in components)}{selection})"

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
        return Pipeline(self, other, backend=self.backend)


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
