"""Check backend selection in-process and across the benchmark workers."""

import json

import pytest

from benchmarks import detectors


def test_catalog_comparisons_pair_the_same_parameters():
    python = {c.name: c for c in detectors.catalog_cases({"tabular"}, "python")}
    auto = {c.name: c for c in detectors.catalog_cases({"tabular"})}
    for name in (
        "null",
        "threshold",
        "knn",
        "random",
        "adaptive_one_class_svm",
        "online_ecod",
        "online_ecod@window",
        "online_ecod@hybrid",
        "online_copod",
        "online_copod@window",
        "online_copod@hybrid",
    ):
        assert auto[name].parameters == python[name].parameters
        assert python[name].factory().active_backend == "python"
    assert json.loads(python["random"].parameters)["seed"] == detectors.SEED


@pytest.mark.parametrize(
    "flags",
    [
        ["--base-backend", "rust"],
        ["--require-close-scores"],
        ["--require-same-scores", "--require-close-scores"],
        ["--compare-backends", "--backend", "rust"],
        ["--compare-backends", "--against", "HEAD"],
    ],
)
def test_conflicting_comparison_flags(flags):
    with pytest.raises(SystemExit, match="2"):
        detectors.main(flags)


def test_paired_workers_require_both_backends_and_save_checks(tmp_path):
    pytest.importorskip("aberrant_rs")
    output = tmp_path / "comparison.json"
    assert (
        detectors.main(
            [
                "--compare-backends",
                "--cases",
                "knn,random",
                "--events",
                "1500",
                "--rounds",
                "1",
                "--min-seconds",
                "0",
                "--require-same-scores",
                "--json",
                str(output),
            ]
        )
        == 0
    )
    data = json.loads(output.read_text())
    for side, expected in (("base", "python"), ("candidate", "rust")):
        rows = data["rows"][side][0]
        assert {row["case"] for row in rows} == {"knn", "random"}
        assert {row["backend"] for row in rows} == {expected}
    assert all(check["same_scores"] for check in data["checks"])
    assert all(check["close_scores"] for check in data["checks"])
    assert "scores" not in rows[0]


def test_score_tolerance_is_elementwise_and_preserves_infinities():
    assert detectors.scores_close([1.0 + 2e-16, 1e-16], [1.0, 0.0])
    assert not detectors.scores_close([1.0, 1e-12], [1.0, 0.0])
    assert not detectors.scores_close([1.0, 1.0], [1.0])
    assert not detectors.scores_close([float("nan")], [float("nan")])
    assert detectors.scores_close([float("inf")], [float("inf")])
    assert not detectors.scores_close([float("-inf")], [float("inf")])


def test_old_numpy_only_knn_cannot_be_mislabeled_as_rust(monkeypatch):
    class Previous:
        def __init__(self, *, backend="numpy"):
            self.backend = backend

    monkeypatch.setattr(
        detectors, "_signature", lambda _: detectors.inspect.signature(Previous)
    )
    monkeypatch.setattr(detectors, "create_model", lambda _, params: Previous(**params))
    assert detectors._model("knn", {}, "python").backend == "numpy"
    with pytest.raises(ValueError, match="no Rust"):
        detectors._model("knn", {}, "rust")


@pytest.mark.parametrize("name", ["autoencoder", "autoencoder@double"])
def test_deep_benchmark_adapts_to_stream_width_and_replays_seed(name):
    torch = pytest.importorskip("torch")
    cases = {case.name: case for case in detectors.catalog_cases({"deep"}, "python")}
    state = torch.random.get_rng_state().clone()
    case = cases[name]
    stream = detectors.make_stream("synthetic", 2500).head(8, 3)
    model, scores, _, _ = detectors.run_once(case, stream)
    assert model.active_backend == "python"
    assert model.model.input_size == 3
    assert (model.x_tensor.dtype == torch.float64) == name.endswith("@double")
    assert torch.equal(state, torch.random.get_rng_state())
    assert detectors.fingerprint(scores) == detectors.fingerprint(
        detectors.run_once(case, stream)[1]
    )


def test_residual_benchmarks_pin_nested_forecaster():
    for backend in ("python", "rust"):
        if backend == "rust":
            pytest.importorskip("aberrant_rs")
        cases = detectors.catalog_cases({"series"}, backend)
        for case in cases:
            if case.name.startswith("residual_detector"):
                detector = case.factory()
                assert (
                    detector.active_backend == detector.model.active_backend == backend
                )


@pytest.mark.parametrize(
    ("flag", "close", "status"),
    [
        ("--require-close-scores", True, 0),
        ("--require-close-scores", False, 1),
        ("--require-same-scores", True, 1),
    ],
)
def test_paired_score_checks_keep_the_exact_option(monkeypatch, flag, close, status):
    args = detectors.build_parser().parse_args(["--compare-backends", flag])
    monkeypatch.setattr(detectors, "_alternate", lambda *args: {})
    check = {"same_scores": False, "close_scores": close, "worse": []}
    monkeypatch.setattr(detectors, "_verdicts", lambda *args: ([], [], [check]))
    assert detectors.against(args) == status


def test_benchmark_source_archive_does_not_read_an_unknown_path(tmp_path, monkeypatch):
    monkeypatch.setattr(detectors, "_git", lambda *args: "unknown")
    assert detectors._candidate_id(tmp_path) == "unknown"
