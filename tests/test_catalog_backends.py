"""Cross-backend contracts for every catalog entry and nested construction."""

import inspect
import math
from unittest.mock import Mock

import pytest

from aberrant import catalog
from aberrant._utils import backend
from aberrant.base import ForecasterProtocol
from aberrant.catalog import (
    ComponentConfig,
    DetectorConfig,
    build_detector,
    create_forecaster,
    create_model,
    create_transformer,
    detector_capabilities,
    model_capabilities,
    resolve_detector_config,
)
from aberrant.evaluate import PrequentialEvaluator
from aberrant.exceptions import ConfigurationError, MissingOptionalDependencyError
from aberrant.forecast import SeasonalNaive
from aberrant.model.distance import knn as knn_module
from tests.catalog_cases import (
    MODEL_IDS,
    TRANSFORMER_IDS,
    TRANSFORMER_PARAMS,
    event_factory,
    quick_params,
)
from tests.score_sequences import assert_scores_close


def _seeded(spec, params):
    signature = inspect.signature(spec.load())
    assert signature.parameters["backend"].default == "auto"
    if "seed" in signature.parameters:
        return {**params, "seed": 7}
    return params


@pytest.mark.parametrize("name", MODEL_IDS)
def test_all_declarative_models_match_python_scores_and_readiness(name):
    pytest.importorskip("aberrant_rs")
    params = _seeded(catalog.get_model_spec(name), quick_params(name))
    model = create_model(name, params, backend="rust")
    reference = create_model(name, params, backend="python")
    assert model.active_backend == "rust"
    assert reference.active_backend == "python"
    sample = event_factory(name)
    actual, expected = [], []
    for i in range(max(150, (model.readiness.required or 0) + 1)):
        x = sample(i)
        assert model.readiness == reference.readiness
        actual.append(float(model.score_one(x)))
        expected.append(float(reference.score_one(x)))
        model.learn_one(x)
        reference.learn_one(x)
    assert_scores_close(actual, expected)
    # The portable detector payload excludes the requested backend. Compare
    # every byte of learned state even when final scores differ by rounding.
    if hasattr(model, "_export_state"):
        assert model._export_state() == reference._export_state()
    assert model.readiness == reference.readiness
    assert model.readiness.ready


@pytest.mark.parametrize("name", TRANSFORMER_IDS)
def test_all_transformers_match_values_and_key_order(name):
    pytest.importorskip("aberrant_rs")
    params = _seeded(
        catalog.get_transformer_spec(name), TRANSFORMER_PARAMS.get(name, {})
    )
    trans = create_transformer(name, params, backend="rust")
    reference = create_transformer(name, params, backend="python")
    assert trans.active_backend == "rust"
    assert reference.active_backend == "python"
    sample = event_factory(name)
    for i in range(120):
        x = sample(i)
        trans.learn_one(x)
        reference.learn_one(x)
        assert trans.readiness == reference.readiness
        result = trans.transform_one(x)
        expected = reference.transform_one(x)
        assert list(result) == list(expected)
        assert [float(v).hex() for v in result.values()] == [
            float(v).hex() for v in expected.values()
        ]


_LAG = {"id": "lag_forecaster", "params": {"regressor": {"id": "rls_regressor"}}}
_MEMBERS = [_LAG, {"id": "seasonal_naive", "params": {"season_length": 4}}]
_FORECASTS = {
    "lag_forecaster": _LAG["params"],
    "ensemble_forecaster": {"forecasters": _MEMBERS},
    "holt_winters": {"season_length": 4},
}


@pytest.mark.parametrize("name", catalog.FORECASTER_CATALOG)
def test_all_forecasters_and_regressors_match(name):
    pytest.importorskip("aberrant_rs")
    params = _seeded(catalog.get_forecaster_spec(name), _FORECASTS.get(name, {}))
    native = create_forecaster(name, params, backend="rust")
    reference = create_forecaster(name, params, backend="python")
    assert native.active_backend == "rust"
    assert reference.active_backend == "python"
    for i in range(90):
        target = math.sin(i / 4)
        assert native.readiness == reference.readiness
        if isinstance(native, ForecasterProtocol):
            assert native.forecast_one() == reference.forecast_one()
            native.learn_one(target)
            reference.learn_one(target)
        else:
            x = {"a": math.cos(i / 4), "b": float(i % 7)}
            assert native.predict_one(x) == reference.predict_one(x)
            native.learn_one(x, target)
            reference.learn_one(x, target)


def _config():
    forecast = {"id": "ensemble_forecaster", "params": {"forecasters": _MEMBERS}}
    return DetectorConfig(
        ComponentConfig("residual_detector", {"target": "y", "model": forecast}),
        (ComponentConfig("standard_scaler"), ComponentConfig("signed_log")),
    )


def _implementations(model):
    detector = model.second
    ensemble = detector.model
    lag, seasonal = ensemble.forecasters
    return [
        component.active_backend
        for component in (
            model,
            *model.first.stages,
            detector,
            ensemble,
            lag,
            lag.regressor,
            seasonal,
        )
    ]


def test_repeated_builds_pin_the_entire_plan_without_mutation():
    pytest.importorskip("aberrant_rs")
    original = _config()
    plan = original.resolve()
    before = plan.fingerprint
    rust = plan.build(backend="rust")
    python = plan.build(backend="python")
    assert _implementations(rust) == ["rust"] * 8
    assert _implementations(python) == ["python"] * 8
    for selection in ("python", "rust"):
        evaluator = PrequentialEvaluator(original, backend=selection)
        assert _implementations(evaluator.model) == [selection] * 8
        supplied = PrequentialEvaluator(python, backend=selection)
        assert supplied.model is python
        assert _implementations(supplied.model) == ["python"] * 8
    assert plan.fingerprint == before == original.fingerprint()
    for i in range(200):
        event = {"y": math.sin(i)}
        assert_scores_close(rust.score_one(event), python.score_one(event))
        rust.learn_one(event)
        python.learn_one(event)
    assert plan.build(backend="python").readiness != python.readiness


def test_explicit_member_choices_and_runtime_components_are_preserved():
    pytest.importorskip("aberrant_rs")
    ensemble = create_model(
        "score_ensemble",
        {
            "models": [
                {"id": "random", "params": {"seed": 8, "backend": "python"}},
                {"id": "random", "params": {"seed": 7}},
            ]
        },
        backend="rust",
    )
    assert [m.active_backend for m in ensemble.models] == ["python", "rust"]
    assert (
        create_model("knn", {"backend": "numpy"}, backend="rust").active_backend
        == "numpy"
    )
    supplied = SeasonalNaive(backend="python")
    detector = create_model(
        "residual_detector", {"target": "a", "model": supplied}, backend="rust"
    )
    assert detector.model is supplied
    assert supplied.active_backend == "python"


def test_metadata_and_explicit_python_never_probe_rust(monkeypatch):
    # A lazily loaded model can import rust_module by name. Watch the import
    # inside it so no module can keep a reference to the test double.
    backend.rust_module.cache_clear()
    imports = Mock()
    monkeypatch.setattr(backend, "importlib", imports)
    catalog.catalog_manifest()
    config = _config()
    assert (
        _implementations(PrequentialEvaluator(config, backend="python").model)
        == ["python"] * 8
    )
    for obj in (config, config.resolve()):
        assert _implementations(obj.build(backend="python")) == ["python"] * 8
    assert (
        _implementations(catalog.build_detector(config.as_dict(), backend="python"))
        == ["python"] * 8
    )
    imports.import_module.assert_not_called()


def test_unavailable_rust_fails_only_on_a_required_build(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    config = _config()
    for build in (config.build, config.resolve().build):
        assert _implementations(build()) == ["python"] * 8
        with pytest.raises(ImportError, match="aberrant-rs"):
            build(backend="rust")
        with pytest.raises(ValueError, match="backend"):
            build(backend="unknown")


def test_metadata_inspection_avoids_probing_pinned_rust_and_faiss(monkeypatch):
    backend.rust_module.cache_clear()
    rust_imports = Mock()
    faiss_imports = Mock()
    monkeypatch.setattr(backend, "importlib", rust_imports)
    monkeypatch.setattr(knn_module, "import_module", faiss_imports)

    pinned_configs = [
        (
            DetectorConfig(
                ComponentConfig("moving_zscore", {"window_size": 10, "backend": "rust"})
            ),
            10,
        ),
        (DetectorConfig(ComponentConfig("knn", {"backend": "rust"})), 10),
        (DetectorConfig(ComponentConfig("knn", {"backend": "faiss"})), 10),
        (
            DetectorConfig(
                ComponentConfig(
                    "score_ensemble",
                    {
                        "models": [
                            {"id": "random", "params": {"seed": 7, "backend": "rust"}},
                            {"id": "knn", "params": {"backend": "faiss"}},
                        ]
                    },
                )
            ),
            60,
        ),
        (
            DetectorConfig(
                ComponentConfig(
                    "residual_detector",
                    {
                        "target": "y",
                        "model": {
                            "id": "ensemble_forecaster",
                            "params": {
                                "forecasters": [
                                    {
                                        "id": "lag_forecaster",
                                        "params": {
                                            "regressor": {
                                                "id": "rls_regressor",
                                                "params": {"backend": "rust"},
                                            }
                                        },
                                    },
                                    {
                                        "id": "seasonal_naive",
                                        "params": {
                                            "season_length": 4,
                                            "backend": "rust",
                                        },
                                    },
                                ]
                            },
                        },
                    },
                )
            ),
            None,
        ),
    ]

    for config, expected_warm_up in pinned_configs:
        caps = model_capabilities(config.model.id, config.model.params)
        assert caps.warm_up == expected_warm_up
        resolved = resolve_detector_config(config)
        assert resolved.capabilities == caps
        assert detector_capabilities(config) == caps

    rust_imports.import_module.assert_not_called()
    faiss_imports.assert_not_called()


def test_metadata_inspection_does_not_mask_invalid_backend_and_build_keeps_pins(
    monkeypatch,
):
    invalid_configs = [
        DetectorConfig(
            ComponentConfig("moving_zscore", {"window_size": 10, "backend": "bogus"})
        ),
        DetectorConfig(ComponentConfig("knn", {"backend": "bogus"})),
        DetectorConfig(
            ComponentConfig(
                "score_ensemble",
                {"models": [{"id": "knn", "params": {"backend": "bogus"}}]},
            )
        ),
        DetectorConfig(
            ComponentConfig(
                "residual_detector",
                {
                    "target": "y",
                    "model": {
                        "id": "seasonal_naive",
                        "params": {"season_length": 4, "backend": "bogus"},
                    },
                },
            )
        ),
    ]
    for config in invalid_configs:
        with pytest.raises(ConfigurationError, match="backend"):
            model_capabilities(config.model.id, config.model.params)
        with pytest.raises(ConfigurationError, match="backend"):
            resolve_detector_config(config)
        with pytest.raises(ConfigurationError, match="backend"):
            detector_capabilities(config)

    monkeypatch.setattr(backend, "rust_module", lambda: None)

    def missing_faiss(_name):
        raise ModuleNotFoundError("faiss")

    monkeypatch.setattr(knn_module, "import_module", missing_faiss)

    rust_config = DetectorConfig(
        ComponentConfig("moving_zscore", {"window_size": 10, "backend": "rust"})
    )
    faiss_config = DetectorConfig(ComponentConfig("knn", {"backend": "faiss"}))

    resolved_rust = resolve_detector_config(rust_config)
    with pytest.raises(ImportError, match="aberrant-rs"):
        resolved_rust.build(backend="python")
    with pytest.raises(ImportError, match="aberrant-rs"):
        build_detector(rust_config, backend="python")

    resolved_faiss = resolve_detector_config(faiss_config)
    with pytest.raises(MissingOptionalDependencyError, match="faiss"):
        resolved_faiss.build(backend="python")
    with pytest.raises(MissingOptionalDependencyError, match="faiss"):
        build_detector(faiss_config, backend="python")
