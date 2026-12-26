"""Pipeline parity including failed transformations and rollback."""

import pickle
from contextlib import contextmanager

import pytest

from aberrant._utils import backend
from aberrant.base import BaseTransformer, Pipeline
from aberrant.compose import GraphExecutionError, GraphNode, GraphPipeline, MergeNode
from aberrant.exceptions import PipelineError
from aberrant.model import NullModel
from aberrant.model.stat import MovingCovariance
from aberrant.transform import Select, SignedLog, StandardScaler


def _linear(engine):
    first = Pipeline(
        StandardScaler(backend="python"), SignedLog(backend="python"), backend=engine
    )
    return first | MovingCovariance(window_size=16, backend="python")


def _graph(engine, observer=None):
    nodes = [
        GraphNode("x", Select(features=["x"], backend="python")),
        GraphNode("y", Select(features=["y"], backend="python")),
        GraphNode("scaled", StandardScaler(backend="python"), "y"),
        MergeNode("features", ("scaled", "x")),
    ]
    return GraphPipeline(
        nodes,
        MovingCovariance(window_size=16, backend="python"),
        "features",
        observer=observer,
        backend=engine,
    )


def _events():
    for i in range(90):
        x, y = float(i % 17), float(i * i % 13)
        yield {"x": x, "y": y} if i % 2 else {"y": y, "x": x}


def _run(pipeline):
    results = []
    for event in _events():
        score = pipeline.score_one(event)
        pipeline.learn_one(event)
        results.append(
            (
                score,
                pipeline.readiness,
                getattr(pipeline, "last_learning_outcome", None),
            )
        )
    return results


@pytest.mark.parametrize("build", [_linear, _graph])
def test_pipeline_parity_and_backend_ownership(build):
    pytest.importorskip("aberrant_rs")
    model = build("rust")
    expected = _run(build("python"))
    assert model.active_backend == "rust"
    if isinstance(model, GraphPipeline):
        assert model.model.active_backend == "python"
    else:
        assert model.first.active_backend == "rust"
        assert model.second.active_backend == "python"
    assert _run(model) == expected
    fresh = model.clone()
    assert fresh.active_backend == "rust"
    assert _run(fresh) == expected
    restored = pickle.loads(pickle.dumps(model))
    assert restored.active_backend == "rust"
    assert _run(restored) == _run(model)
    model.reset()
    assert _run(model) == expected


@pytest.mark.parametrize("build", [_linear, _graph])
def test_pipeline_checkpoints_reselect_auto(build, monkeypatch):
    pytest.importorskip("aberrant_rs")
    model = build("auto")
    _run(model)
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        restored = pickle.loads(pickle.dumps(model))
        assert restored.active_backend == "python"
        assert _run(restored) == _run(model)
        state = pickle.dumps(restored)
        with pytest.raises(ImportError):
            build("rust")
    assert pickle.loads(state).active_backend == "rust"


@pytest.mark.parametrize("protocol", [0, 1])
@pytest.mark.parametrize("selection", ["python", "rust", "auto", "legacy"])
def test_pipeline_restores_without_calling_new(protocol, selection):
    if selection == "rust":
        pytest.importorskip("aberrant_rs")
    engine = "auto" if selection == "legacy" else selection
    model = _linear(engine)
    _run(model)
    if selection == "legacy":
        del model.backend
    restored = pickle.loads(pickle.dumps(model, protocol=protocol))
    assert restored.backend == engine
    assert restored.active_backend == model.active_backend
    assert _run(restored) == _run(model)


class _Stage(BaseTransformer):
    def __init__(self, key, log):
        self.key = key
        self.log = log
        self.bad = False

    @contextmanager
    def learning_transaction(self, x):
        self.log.append((self.key, "enter", x))
        try:
            yield
        finally:
            self.log.append((self.key, "exit", x))

    def learn_one(self, x):
        self.log.append((self.key, "learn", x))

    def transform_one(self, x):
        self.log.append((self.key, "transform", x))
        return 0 if self.bad else {"x": x["x"] + 1}


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_failed_prefix_unwinds_in_reverse(engine):
    if engine == "rust":
        pytest.importorskip("aberrant_rs")
    log = []
    a = _Stage("a", log)
    b = _Stage("b", log)
    model = Pipeline(a, b, backend=engine) | NullModel(backend="python")
    b.bad = True
    with pytest.raises(PipelineError, match="dict"):
        model.learn_one({"x": 1.0})
    assert [(key, action, x["x"]) for key, action, x in log] == [
        ("a", "enter", 1.0),
        ("a", "learn", 1.0),
        ("a", "transform", 1.0),
        ("b", "enter", 2.0),
        ("b", "learn", 2.0),
        ("b", "transform", 2.0),
        ("b", "exit", 2.0),
        ("a", "exit", 1.0),
    ]


def test_graph_schema_and_merge_errors_preserve_state():
    pytest.importorskip("aberrant_rs")
    for engine in ("python", "rust"):
        model = _graph(engine)
        model.learn_one({"x": 1.0, "y": -0.0})
        state = pickle.dumps(model)
        for row in (
            {"x": 3.0},
            {"x": 4.0, "y": float("inf")},
            {"x": 1.0, "y": 2.0, "z": 0.0},
        ):
            with pytest.raises(ValueError):
                model.learn_one(row)
            assert pickle.dumps(model) == state
        invalid = GraphPipeline(
            [
                GraphNode(key, Select(features=["x"], backend="python"))
                for key in ("a", "b")
            ]
            + [MergeNode("joined", ("a", "b"))],
            NullModel(backend="python"),
            "joined",
            backend=engine,
        )
        with pytest.raises(GraphExecutionError, match="duplicate"):
            invalid.learn_one({"x": 1.0})
        assert not invalid.failed


def test_observers_receive_identical_values_and_order():
    pytest.importorskip("aberrant_rs")

    def run(engine):
        log = []

        def record(event):
            log.append((event.node_id, event.phase, event.inputs, event.output))

        graph = _graph(engine, record)
        return _run(graph), log

    assert run("rust") == run("python")


def test_pure_pipeline_never_imports_the_extension(monkeypatch):
    monkeypatch.setattr(
        backend, "rust_module", lambda: pytest.fail("unexpected extension lookup")
    )
    for build in (_linear, _graph):
        model = build("python")
        assert model.active_backend == "python"
        assert _run(model) == _run(model.clone())
        assert pickle.loads(pickle.dumps(model)).active_backend == "python"
