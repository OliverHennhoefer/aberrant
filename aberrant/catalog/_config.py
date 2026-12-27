"""Safe declarative construction from built-in catalog identifiers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import cast

from aberrant import __version__
from aberrant._utils.backend import Backend, resolve_backend
from aberrant.base import (
    ForecasterProtocol,
    ModelProtocol,
    Pipeline,
    RegressorProtocol,
    TransformerProtocol,
)
from aberrant.base.descriptors import (
    Location,
    copy_parameter,
    invalid,
    raise_errors,
)
from aberrant.exceptions import ConfigurationError, ConfigurationIssue

from ._parameters import ConstructorParameters
from ._registry import (
    CATALOG_FORMAT_VERSION,
    FORECASTER_CATALOG,
    MODEL_CATALOG,
    TRANSFORMER_CATALOG,
    get_forecaster_spec,
    get_model_spec,
    get_transformer_spec,
)
from ._specs import (
    ComponentKind,
    ComponentSpec,
    ModelCapabilities,
    ModelSpec,
    TransformerSpec,
)

CONFIG_FORMAT_VERSION = 2
"""The `version` a detector configuration must declare."""


def _freeze_value(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_freeze_value(item) for item in value)
    return value


def _plain_value(value: object) -> object:
    if isinstance(value, ComponentConfig):
        return value.as_dict()
    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain_value(item) for item in value]
    return value


_COMPONENT_FIELDS = frozenset({"id", "params"})
_DETECTOR_FIELDS = frozenset({"version", "model", "transformers"})


def _reject_unexpected_fields(
    value: Mapping[str, object], allowed: frozenset[str], label: str
) -> None:
    unexpected = set(value) - allowed
    if unexpected:
        names = ", ".join(sorted(str(name) for name in unexpected))
        message = f"Unexpected {label} fields: {names}"
        raise ConfigurationError(
            message,
            issues=tuple(
                ConfigurationIssue("invalid_configuration", (str(name),), message)
                for name in sorted(unexpected, key=str)
            ),
        )


@dataclass(frozen=True, slots=True)
class ComponentConfig:
    """A catalog component identifier and its constructor parameters."""

    id: str
    params: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise invalid(
                "invalid_type", ("id",), "Component 'id' must be a non-empty string"
            )
        if not isinstance(self.params, Mapping):
            raise invalid(
                "invalid_type", ("params",), "Component 'params' must be an object"
            )
        if any(not isinstance(name, str) for name in self.params):
            raise invalid(
                "invalid_type", ("params",), "Component parameter names must be strings"
            )
        object.__setattr__(
            self,
            "params",
            MappingProxyType(
                {name: _freeze_value(value) for name, value in self.params.items()}
            ),
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> ComponentConfig:
        """Parse a strict JSON-compatible component object."""
        _reject_unexpected_fields(value, _COMPONENT_FIELDS, "component")
        if "id" not in value:
            raise invalid(
                "invalid_configuration",
                ("id",),
                "Component configuration requires 'id'",
            )
        params = value.get("params", {})
        if not isinstance(params, Mapping):
            raise invalid(
                "invalid_type", ("params",), "Component 'params' must be an object"
            )
        return cls(id=cast(str, value["id"]), params=params)

    def as_dict(self) -> dict[str, object]:
        """Return a detached JSON-compatible representation when values permit."""
        return {"id": self.id, "params": _plain_value(self.params)}


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Declarative configuration for transformers followed by one model."""

    model: ComponentConfig
    transformers: tuple[ComponentConfig, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.model, ComponentConfig):
            raise invalid(
                "invalid_type",
                ("model",),
                "Detector 'model' must be a component config",
            )
        try:
            transformers = tuple(self.transformers)
        except TypeError as exc:
            raise invalid(
                "invalid_type",
                ("transformers",),
                "Detector 'transformers' must contain component configs",
            ) from exc
        if any(not isinstance(item, ComponentConfig) for item in transformers):
            raise invalid(
                "invalid_type",
                ("transformers",),
                "Detector 'transformers' must contain component configs",
            )
        object.__setattr__(self, "transformers", transformers)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> DetectorConfig:
        """Parse the versioned, strict detector configuration format."""
        _reject_unexpected_fields(value, _DETECTOR_FIELDS, "detector")
        version = value.get("version", CONFIG_FORMAT_VERSION)
        if type(version) is not int or version != CONFIG_FORMAT_VERSION:
            raise invalid(
                "invalid_value",
                ("version",),
                f"Unsupported detector config version: {version!r}; "
                f"expected {CONFIG_FORMAT_VERSION}",
            )
        if "model" not in value:
            raise invalid(
                "invalid_configuration",
                ("model",),
                "Detector configuration requires 'model'",
            )

        raw_model = value["model"]
        if isinstance(raw_model, ComponentConfig):
            model = raw_model
        elif isinstance(raw_model, Mapping):
            with _at(("model",)):
                model = ComponentConfig.from_mapping(raw_model)
        else:
            raise invalid(
                "invalid_type", ("model",), "Detector 'model' must be an object"
            )

        raw_transformers = value.get("transformers", ())
        if not isinstance(raw_transformers, Sequence) or isinstance(
            raw_transformers, str | bytes
        ):
            raise invalid(
                "invalid_type",
                ("transformers",),
                "Detector 'transformers' must be an array",
            )
        transformers: list[ComponentConfig] = []
        errors: list[ConfigurationError] = []
        for index, item in enumerate(raw_transformers):
            if isinstance(item, ComponentConfig):
                transformers.append(item)
            elif isinstance(item, Mapping):
                try:
                    with _at(("transformers", index)):
                        transformers.append(ComponentConfig.from_mapping(item))
                except ConfigurationError as error:
                    errors.append(error)
            else:
                errors.append(
                    invalid(
                        "invalid_type",
                        ("transformers", index),
                        "Every detector transformer must be an object",
                    )
                )
        raise_errors(errors)
        return cls(model=model, transformers=tuple(transformers))

    def as_dict(self) -> dict[str, object]:
        """Return the canonical JSON-compatible configuration shape."""
        return {
            "version": CONFIG_FORMAT_VERSION,
            "transformers": [item.as_dict() for item in self.transformers],
            "model": self.model.as_dict(),
        }

    def fingerprint(self) -> str:
        """Return a deterministic SHA-256 digest of the canonical configuration."""
        return _fingerprint(self.normalized())

    def resolve(self) -> ResolvedDetectorConfig:
        """Resolve parameters and capabilities once, without learning."""
        return resolve_detector_config(self)

    def normalized(self) -> DetectorConfig:
        """Return a copy with constructor defaults and Python types resolved."""
        return normalize_detector_config(self)

    def capabilities(self) -> ModelCapabilities:
        """Resolve and validate the configured detector's operational metadata."""
        return detector_capabilities(self)

    def build(self, *, backend: Backend = "auto") -> ModelProtocol:
        """Construct with an optional runtime default for unpinned components."""
        return build_detector(self, backend=backend)


def _as_component_config(
    value: ComponentConfig | Mapping[str, object],
) -> ComponentConfig:
    return (
        value
        if isinstance(value, ComponentConfig)
        else ComponentConfig.from_mapping(value)
    )


def _dependency_spec(kind: ComponentKind, component_id: str) -> ComponentSpec:
    if kind is ComponentKind.FORECASTER:
        return get_forecaster_spec(component_id)
    if kind is ComponentKind.MODEL:
        return get_model_spec(component_id)
    raise RuntimeError(f"Unsupported nested component kind: {kind.value}")


@contextmanager
def _at(loc: Location) -> Iterator[None]:
    try:
        yield
    except ConfigurationError as error:
        error._prepend_location(loc)
        raise


@dataclass(frozen=True, slots=True)
class _ResolvedComponent:
    spec: ComponentSpec
    config: ComponentConfig
    constructor: ConstructorParameters
    params: Mapping[str, object]
    dependencies: tuple[
        tuple[str, _ResolvedComponent | tuple[_ResolvedComponent, ...]], ...
    ]
    loc: Location

    def build(self, backend: Backend, *, force_python: bool = False) -> object:
        # Build dependencies once. Copying their entire configuration trees
        # first would discard those copies as soon as the instances replace them.
        params: dict[str, object] = {}
        for name, dependency in self.dependencies:
            params[name] = (
                [item.build(backend, force_python=force_python) for item in dependency]
                if isinstance(dependency, tuple)
                else dependency.build(backend, force_python=force_python)
            )
        for name, value in self.params.items():
            if name not in params:
                params[name] = copy_parameter(value)
        # A runtime default never overrides a pinned component or changes
        # the canonical configuration. Metadata inspection forces known
        # optional backends to Python without masking invalid values.
        if force_python and params.get("backend") in ("auto", "rust", "faiss"):
            params["backend"] = "python"
        elif not force_python and params.get("backend") == "auto":
            params["backend"] = backend
        try:
            return self.constructor.component(**params)
        except (TypeError, ValueError) as error:
            message = f"Invalid parameters for {self.spec.kind.value} '{self.spec.id}': {error}"
            raise invalid("invalid_value", (*self.loc, "params"), message) from error


@dataclass
class _Resolution:
    # Inspection is shared only within this operation. No global mutable cache.
    constructors: dict[str, ConstructorParameters] = field(default_factory=dict)

    def constructor(self, spec: ComponentSpec) -> ConstructorParameters:
        if spec.import_path not in self.constructors:
            self.constructors[spec.import_path] = ConstructorParameters.inspect(
                spec.load()
            )
        return self.constructors[spec.import_path]

    def component(
        self,
        spec: ComponentSpec,
        config: ComponentConfig,
        loc: Location,
        *,
        declarative: bool = True,
    ) -> _ResolvedComponent:
        if declarative and not spec.declarative:
            raise invalid(
                "invalid_configuration",
                loc,
                f"{spec.kind.value.title()} '{spec.id}' requires runtime Python objects "
                "and cannot be built from declarative configuration",
            )
        with _at((*loc, "id")):
            constructor = self.constructor(spec)
        params = dict(config.params)
        dependencies: list[
            tuple[str, _ResolvedComponent | tuple[_ResolvedComponent, ...]]
        ] = []
        errors: list[ConfigurationError] = []
        for dependency in spec.dependencies:
            value = params.get(dependency.parameter)
            nested_loc = (*loc, "params", dependency.parameter)
            if dependency.many and _is_config_list(value):
                items: list[_ResolvedComponent] = []
                for index, item in enumerate(cast("Sequence[object]", value)):
                    try:
                        items.append(
                            self._nested(dependency.kind, item, (*nested_loc, index))
                        )
                    except ConfigurationError as error:
                        errors.append(error)
                if len(items) == len(cast("Sequence[object]", value)):
                    dependencies.append((dependency.parameter, tuple(items)))
                    params[dependency.parameter] = [
                        item.config.as_dict() for item in items
                    ]
                continue
            if not isinstance(value, ComponentConfig | Mapping):
                continue
            try:
                resolved_dependency = self._nested(dependency.kind, value, nested_loc)
                dependencies.append((dependency.parameter, resolved_dependency))
                params[dependency.parameter] = resolved_dependency.config.as_dict()
            except ConfigurationError as error:
                errors.append(error)
        resolved: dict[str, object] = {}
        try:
            with _at((*loc, "params")):
                resolved = spec.resolved_parameters(
                    params,
                    require_all=True,
                    _constructor=constructor,
                )
        except ConfigurationError as error:
            errors.append(error)
        raise_errors(errors)
        return _ResolvedComponent(
            spec,
            ComponentConfig(spec.id, resolved),
            constructor,
            MappingProxyType(resolved),
            tuple(dependencies),
            loc,
        )

    def _nested(
        self, kind: ComponentKind, value: object, loc: Location
    ) -> _ResolvedComponent:
        with _at(loc):
            nested = _as_component_config(
                cast("ComponentConfig | Mapping[str, object]", value)
            )
            with _at(("id",)):
                nested_spec = _dependency_spec(kind, nested.id)
        return self.component(nested_spec, nested, loc)


def _is_config_list(value: object) -> bool:
    return (
        isinstance(value, list | tuple)
        and bool(value)
        and all(isinstance(item, ComponentConfig | Mapping) for item in value)
    )


def _check_backend(backend: Backend) -> None:
    if backend != "auto":
        resolve_backend(backend)


def _model_instance(
    component: _ResolvedComponent, backend: Backend, *, force_python: bool = False
) -> ModelProtocol:
    model = component.build(backend, force_python=force_python)
    if not isinstance(model, ModelProtocol):  # pragma: no cover - catalog invariant
        raise RuntimeError(
            f"Catalog model '{component.spec.id}' has an invalid interface"
        )
    return model


def _transformer_instance(
    component: _ResolvedComponent, backend: Backend
) -> TransformerProtocol:
    transformer = component.build(backend)
    if not isinstance(transformer, TransformerProtocol):  # pragma: no cover
        raise RuntimeError(
            f"Catalog transformer '{component.spec.id}' has an invalid interface"
        )
    return transformer


def _runtime_component(
    spec: ComponentSpec, params: Mapping[str, object] | None
) -> _ResolvedComponent:
    return _Resolution().component(
        spec, ComponentConfig(spec.id, params or {}), (), declarative=False
    )


def create_model(
    component_id: str,
    params: Mapping[str, object] | None = None,
    *,
    backend: Backend = "auto",
) -> ModelProtocol:
    """Build a catalog model, using `backend` for each automatic choice."""
    _check_backend(backend)
    return _model_instance(
        _runtime_component(get_model_spec(component_id), params), backend
    )


def create_transformer(
    component_id: str,
    params: Mapping[str, object] | None = None,
    *,
    backend: Backend = "auto",
) -> TransformerProtocol:
    """Build a catalog transformer with an optional runtime backend."""
    _check_backend(backend)
    return _transformer_instance(
        _runtime_component(get_transformer_spec(component_id), params), backend
    )


def create_forecaster(
    component_id: str,
    params: Mapping[str, object] | None = None,
    *,
    backend: Backend = "auto",
) -> ForecasterProtocol | RegressorProtocol:
    """Build a catalog forecaster or regressor, including nested components.

    Use `backend` as the default for unpinned members of a lagged model or
    ensemble. An already constructed child retains its implementation.
    """
    _check_backend(backend)
    component = _runtime_component(get_forecaster_spec(component_id), params).build(
        backend
    )
    if not isinstance(
        component, ForecasterProtocol | RegressorProtocol
    ):  # pragma: no cover
        raise RuntimeError(
            f"Catalog forecaster '{component_id}' has an invalid interface"
        )
    return component


@dataclass(frozen=True, slots=True)
class ResolvedDetectorConfig:
    """Reusable canonical configuration and construction plan, without learned state.

    Resolution inspects each constructor once per operation and resolves each
    component occurrence once. Every build creates new components. Fingerprinting
    remains lazy: a runtime dependency may be buildable but not JSON serializable.
    Resolved plans are process-local metadata, not detector checkpoints.
    """

    config: DetectorConfig
    capabilities: ModelCapabilities
    _model: _ResolvedComponent = field(repr=False, compare=False)
    _transformers: tuple[_ResolvedComponent, ...] = field(repr=False, compare=False)

    @property
    def fingerprint(self) -> str:
        """The unchanged canonical JSON digest; rejects non-JSON values."""
        return _fingerprint(self.config)

    def build(self, *, backend: Backend = "auto") -> ModelProtocol:
        """Construct independent components with a runtime backend default.

        The plan and fingerprint are unchanged. Only automatic choices use
        the requested implementation, including in nested models.
        """
        _check_backend(backend)
        return _build_pipeline(
            _model_instance(self._model, backend), self._transformers, backend
        )


def _build_pipeline(
    model: ModelProtocol, transformers: tuple[_ResolvedComponent, ...], backend: Backend
) -> ModelProtocol:
    if not transformers:
        return model
    prefix = _transformer_instance(transformers[0], backend)
    for component in transformers[1:]:
        prefix = Pipeline(
            prefix, _transformer_instance(component, backend), backend=backend
        )
    return Pipeline(prefix, model, backend=backend)


def _canonicalize_backends(value: object) -> None:
    """Normalize execution choices in the detached fingerprint payload."""
    if isinstance(value, dict):
        params = value.get("params")
        if "id" in value and isinstance(params, dict):
            backend = params.pop("backend", None)
            if value["id"] == "knn":
                # Preserve the original float64 NumPy and float32 FAISS identities.
                params["backend"] = "faiss" if backend == "faiss" else "numpy"
            value = params
        for item in value.values():
            _canonicalize_backends(item)
    elif isinstance(value, list):
        for item in value:
            _canonicalize_backends(item)


def _fingerprint(config: DetectorConfig) -> str:
    try:
        payload = config.as_dict()
        _canonicalize_backends(payload)
        encoded = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    except (TypeError, ValueError) as error:
        raise ConfigurationError(
            "Detector configuration contains non-JSON values and cannot be fingerprinted"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def _resolve_components(
    config: DetectorConfig | Mapping[str, object],
) -> tuple[DetectorConfig, _ResolvedComponent, tuple[_ResolvedComponent, ...]]:
    parsed = (
        config
        if isinstance(config, DetectorConfig)
        else DetectorConfig.from_mapping(config)
    )
    resolution = _Resolution()
    errors: list[ConfigurationError] = []
    transformers: list[_ResolvedComponent] = []
    for index, item in enumerate(parsed.transformers):
        loc = ("transformers", index)
        try:
            with _at((*loc, "id")):
                spec = get_transformer_spec(item.id)
            transformers.append(resolution.component(spec, item, loc))
        except ConfigurationError as error:
            errors.append(error)
    model: _ResolvedComponent | None = None
    try:
        with _at(("model", "id")):
            model_spec = get_model_spec(parsed.model.id)
        model = resolution.component(model_spec, parsed.model, ("model",))
    except ConfigurationError as error:
        errors.append(error)
    raise_errors(errors)
    assert model is not None
    normalized = DetectorConfig(
        model.config, tuple(item.config for item in transformers)
    )
    return normalized, model, tuple(transformers)


def normalize_detector_config(
    config: DetectorConfig | Mapping[str, object],
) -> DetectorConfig:
    """Validate identifiers and parameter types, then apply constructor defaults.

    Does not construct algorithms or require compatible pipeline feature widths.
    """
    normalized, _, _ = _resolve_components(config)
    return normalized


def _capabilities_with_model(
    model: _ResolvedComponent,
    transformers: tuple[_ResolvedComponent, ...],
    backend: Backend,
    *,
    force_python: bool = False,
) -> tuple[ModelCapabilities, ModelProtocol]:
    feature_count: int | None = None
    for transformer in transformers:
        assert isinstance(transformer.spec, TransformerSpec)
        with _at((*transformer.loc, "params")):
            feature_count = transformer.spec._resolved_output_feature_count(
                transformer.params,
                feature_count,
            )
    assert isinstance(model.spec, ModelSpec)
    with _at((*model.loc, "params")):
        capabilities = model.spec._resolved_capabilities(model.params)
    instance = _model_instance(model, backend, force_python=force_python)
    capabilities = _with_warm_up(capabilities, instance)
    if feature_count is not None and not capabilities.feature_count.accepts(
        feature_count
    ):
        maximum = capabilities.feature_count.maximum
        expected = (
            str(capabilities.feature_count.minimum)
            if maximum == capabilities.feature_count.minimum
            else f"at least {capabilities.feature_count.minimum}"
            if maximum is None
            else f"{capabilities.feature_count.minimum} to {maximum}"
        )
        raise invalid(
            "invalid_configuration",
            model.loc,
            f"Model '{model.spec.id}' expects {expected} features, but its "
            f"transformer pipeline produces {feature_count}",
        )
    return capabilities, instance


def _with_warm_up(
    capabilities: ModelCapabilities, model: ModelProtocol
) -> ModelCapabilities:
    readiness = model.readiness
    if readiness.unit is not capabilities.warm_up_unit:  # pragma: no cover
        raise RuntimeError(
            f"{type(model).__name__} counts its warm-up in {readiness.unit.value}, "
            f"but the catalog declares {capabilities.warm_up_unit.value}"
        )
    return replace(capabilities, warm_up=readiness.required)


def model_capabilities(
    component_id: str,
    params: Mapping[str, object] | None = None,
) -> ModelCapabilities:
    """Describe a built-in model configuration, including its warm-up.

    The warm-up is read from a freshly built model's ``readiness``; it is
    ``None`` when ``params`` lack a required parameter.
    """
    spec = get_model_spec(component_id)
    resolved = (
        spec.resolved_parameters(params) if spec.available else dict(params or {})
    )
    capabilities = spec._resolved_capabilities(resolved)
    try:
        # Metadata inspection should not import optional runtimes.
        model = _model_instance(
            _runtime_component(spec, params), "python", force_python=True
        )
    except ConfigurationError:
        return capabilities
    return _with_warm_up(capabilities, model)


def catalog_manifest() -> dict[str, object]:
    """Describe every built-in component without importing optional runtimes."""
    models = []
    for spec in MODEL_CATALOG.values():
        entry = spec.as_dict()
        entry["capabilities"] = (
            model_capabilities(spec.id).as_dict()
            if spec.dependency_module is None
            else None
        )
        models.append(entry)
    return {
        "version": CATALOG_FORMAT_VERSION,
        "aberrant_version": __version__,
        "models": models,
        "transformers": [spec.as_dict() for spec in TRANSFORMER_CATALOG.values()],
        "forecasters": [spec.as_dict() for spec in FORECASTER_CATALOG.values()],
    }


def resolve_detector_config(
    config: DetectorConfig | Mapping[str, object],
) -> ResolvedDetectorConfig:
    """Resolve a reusable configuration, building the model once for its warm-up."""
    normalized, model, transformers = _resolve_components(config)
    capabilities, _ = _capabilities_with_model(
        model, transformers, "python", force_python=True
    )
    return ResolvedDetectorConfig(normalized, capabilities, model, transformers)


def detector_capabilities(
    config: DetectorConfig | Mapping[str, object],
) -> ModelCapabilities:
    """Resolve capabilities and reject statically incompatible feature widths."""
    return resolve_detector_config(config).capabilities


def build_detector(
    config: DetectorConfig | Mapping[str, object],
    *,
    backend: Backend = "auto",
) -> ModelProtocol:
    """Build a model or pipeline from a declarative configuration.

    `backend` selects the pipeline and all automatically configured stages,
    recursively. Explicit component choices such as `"python"` and KNN's
    `"faiss"` take precedence. No parameter or fingerprint is changed.
    """
    _check_backend(backend)
    _, model, transformers = _resolve_components(config)
    _, instance = _capabilities_with_model(model, transformers, backend)
    return _build_pipeline(instance, transformers, backend)
