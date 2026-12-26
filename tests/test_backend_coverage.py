"""Keep the optional backend examples and full benchmark inventory executable."""

import inspect
import math

import pytest

from aberrant import catalog
from aberrant.model.graph import MIDAS
from benchmarks import detectors, tooling


def test_all_detector_benchmarks_cover_the_catalog():
    python = detectors.catalog_cases({"all"}, "python")
    native = detectors.catalog_cases({"tabular", "graph", "series", "deep"}, "rust")
    assert {case.name.partition("@")[0] for case in python} == set(
        catalog.MODEL_CATALOG
    )
    assert len({case.name for case in python}) == len(python)
    assert [(case.name, case.parameters) for case in native] == [
        (case.name, case.parameters) for case in python
    ]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_selected_implementation_every_detector(backend):
    if backend == "rust":
        pytest.importorskip("aberrant_rs")
    for case in detectors.catalog_cases({"all"}, backend):
        if case.suite == "deep" and not catalog.get_model_spec("autoencoder").available:
            continue
        model = case.factory()
        assert model.active_backend == backend, case.name
        if case.name.startswith("score_ensemble"):
            assert all(member.active_backend == "python" for member in model.models)
        if case.name.startswith("residual_detector"):
            assert model.model.active_backend == backend


def test_benchmark_supports_a_revision_before_random_backend(monkeypatch):
    class PreviousRandom:
        def __init__(self, *, seed=1):
            self.seed = seed

    def signature(name):
        assert name in {"random", "score_ensemble"}
        return inspect.signature(PreviousRandom)

    class PreviousEnsemble:
        def __init__(self, name, params):
            self.members = [PreviousRandom(**p["params"]) for p in params["models"]]

    monkeypatch.setattr(detectors, "_signature", signature)
    monkeypatch.setattr(detectors, "create_model", PreviousEnsemble)
    params = detectors.BASELINE_PARAMS["score_ensemble"]
    model = detectors._model("score_ensemble", params, "python")
    assert [member.seed for member in model.members] == [
        detectors.SEED,
        detectors.SEED + 1,
    ]
    assert params["models"][0]["params"]["backend"] == "python"


@pytest.mark.parametrize(
    "flags", [["--suites", "series,typo"], ["--cases", "knn,typo"]]
)
def test_benchmarks_fail_if_a_requested_group_is_missing(flags):
    with pytest.raises(SystemExit, match="2"):
        detectors.main(flags)


def test_all_tool_cases_are_unambiguous():
    python = list(tooling.cases("python", 40))
    native = list(tooling.cases("rust", 40))
    assert len({case.name for case in python}) == len(python)
    assert [(case.suite, case.name, case.max_steps) for case in native] == [
        (case.suite, case.name, case.max_steps) for case in python
    ]


def test_documented_graph_example():
    reference = MIDAS(seed=7, backend="python")
    candidate = MIDAS(seed=7, backend="auto")
    for i in range(500):
        edge = {"src": i % 7, "dst": i * 3 % 17, "t": i // 10}
        expected = reference.score_one(edge)
        actual = candidate.score_one(edge)
        assert math.isclose(actual, expected, rel_tol=1e-14, abs_tol=1e-15)
        reference.learn_one(edge)
        candidate.learn_one(edge)
