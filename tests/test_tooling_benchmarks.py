"""Check paired tool selection, repeatability and cross-worker output checks."""

import json

import pytest

from benchmarks import tooling


def test_forecaster_trace_includes_every_lead_and_scale():
    jobs = {c.name: c for c in tooling.cases("python", 100)}
    case = jobs["HoltWinters@24"]
    step = case.build()
    for i in range(100):
        result = step(i)
    assert len(result.mean) == len(result.scale) == 24
    assert (
        tooling._measure(case, 100, 0)["trace"]
        == tooling._measure(case, 100, 0)["trace"]
    )


def test_comparison_rejects_mismatched_traces():
    row = {
        "suite": "tests",
        "case": "sample",
        "events_per_second": 1.0,
        "p99_us": 1.0,
        "trace": "a",
    }
    rows = {
        "base": [[row]] * 6,
        "candidate": [[{**row, "trace": "b"}]] * 6,
        "base_extra": [[]],
        "candidate_extra": [[]],
    }
    args = tooling.argparse.Namespace(min_gain=0.05, latency_tolerance=0.25)
    assert tooling._summary(rows, args)[0]["same"] is False
    # Rounding in a score is acceptable only if all other outputs match.
    rows["base"][0] = [{**row, "state_trace": "ready"}]
    rows["candidate"][0] = [
        {**row, "trace": "b", "close_scores": True, "state_trace": "ready"}
    ]
    assert tooling._summary(rows, args)[0]["same"] is True
    rows["candidate"][0][0]["state_trace"] = "not ready"
    assert tooling._summary(rows, args)[0]["same"] is False
    rows["base"][0] = [row]
    # A close first pair cannot hide a nonrepeatable candidate.
    rows["candidate"][0] = [{**row, "trace": "c", "close_scores": True}]
    assert tooling._summary(rows, args)[0]["same"] is False


def test_tooling_workers_pair_both_implementations(tmp_path):
    pytest.importorskip("aberrant_rs")
    path = tmp_path / "report.json"
    assert (
        tooling.main(
            [
                "--cases",
                "SeasonalNaive@24,lof@ties,loda@attribute",
                "--events",
                "112",
                "--rounds",
                "6",
                "--min-seconds",
                "0",
                "--json",
                str(path),
            ]
        )
        == 0
    )
    data = json.loads(path.read_text())
    assert all(check["same"] for check in data["checks"])
    assert data["checks"][0]["exact"]
    assert data["checks"][0]["case"] == "SeasonalNaive@24"
    assert len(data["rows"]["base"]) == len(data["rows"]["candidate"]) == 6


def test_trace_compares_values_even_if_steps_share_storage():
    x = {"v": (1.0, -0.0)}
    assert tooling._trace([x, x]) == tooling._trace([x, x.copy()])
    assert tooling._trace([x, x]) != tooling._trace([x, {"v": (1.0, 0.0)}])


def test_list_does_not_build_or_time_the_cases(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("timed a case")

    monkeypatch.setattr(tooling.detectors, "_alternate", unexpected)
    assert tooling.main(["--list", "--cases", "HoltWinters@24, SeasonalNaive@24"]) == 0
    assert set(capsys.readouterr().out.splitlines()) == {
        "forecast\tHoltWinters@24",
        "forecast\tSeasonalNaive@24",
    }
    with pytest.raises(SystemExit, match="2"):
        tooling.main(["--list", "--suites", "forecast,typo"])


def test_latency_loss_is_visible_even_without_a_speed_change(monkeypatch):
    row = {
        "suite": "forecast",
        "case": "SeasonalNaive@1",
        "events_per_second": 1000.0,
        "p99_us": 1.0,
        "trace": "a",
    }
    rows = {
        "base": [[row]] * 7,
        "candidate": [[{**row, "p99_us": 2.0}]] * 7,
        "base_extra": [[]],
        "candidate_extra": [[]],
    }
    monkeypatch.setattr(tooling.detectors, "_alternate", lambda *args: rows)
    assert tooling.main(["--suites", "forecast"]) == 0
    assert tooling.main(["--suites", "forecast", "--forbid-slower"]) == 1
    rows["candidate"] = [[{**row, "suite": "different"}]] * 7
    with pytest.raises(ValueError, match="different cases"):
        tooling.main(["--suites", "forecast"])


@pytest.mark.parametrize("name", ["lof@ties", "loda@attribute", "loda@256"])
def test_scoring_parity_benchmarks_use_fitted_models(name):
    pytest.importorskip("aberrant_rs")

    def outputs(backend):
        case = next(c for c in tooling.cases(backend, 120) if c.name == name)
        step = case.build()
        return [step(i) for i in range(120)]

    results = outputs("python")
    if name == "lof@ties":
        assert any(score > 0.0 for score in results)
    else:
        assert len(results[0]) == (256 if name == "loda@256" else 8)
        assert any(v != 0.0 for v in results[0].values())
    assert tooling.detectors.scores_close(outputs("rust"), results)


def test_scoring_parity_requires_exact_feature_names_and_order():
    scores = [{"a": 1.0, "b": 0.0}]
    assert tooling.detectors.scores_close([{"a": 1.0 + 2e-16, "b": 0.0}], scores)
    assert not tooling.detectors.scores_close([{"b": 0.0, "a": 1.0}], scores)
    assert not tooling.detectors.scores_close([{"a": 1.0, "c": 0.0}], scores)


def test_drift_benchmarks_replay_shifts():
    cases = [case for case in tooling.cases("python", 1050) if case.suite == "drift"]
    assert {case.name for case in cases} == {
        "ADWIN",
        "ADWIN@bounded",
        "CUSUM",
        "CUSUM@fixed",
        "KSWIN",
        "PageHinkley",
    }
    for case in cases:
        step = case.build()
        signals = [step(i) for i in range(1050)]
        assert all(isinstance(s, bool) for s in signals)
        assert any(signals)


def test_transform_benchmarks_use_stable_seeds_and_cover_initialisation():
    jobs = {c.name: c for c in tooling.cases("python", 101) if c.suite == "transform"}
    assert "RandomProjection@init" in jobs
    for case in jobs.values():
        assert (
            tooling._measure(case, 101, 0)["trace"]
            == tooling._measure(case, 101, 0)["trace"]
        )


def test_all_rolling_statistics_have_benchmarks():
    from aberrant.transform._sequence import _STATISTIC  # noqa: PLC0415

    names = {c.name for c in tooling.cases("python", 101) if c.suite == "sequence"}
    assert {f"RollingStatistic@{s}" for s in _STATISTIC} <= names


def test_all_builtin_transformers_have_component_benchmarks():
    from aberrant import transform  # noqa: PLC0415

    names = {
        c.name.partition("@")[0]
        for c in tooling.cases("python", 101)
        if c.suite in {"features", "sequence", "transform"}
    }
    assert set(transform.__all__) == names


def test_regression_cases_predict_before_learning():
    cases = [c for c in tooling.cases("python", 130) if c.suite == "regression"]
    assert {c.name for c in cases} >= {
        "RLSRegressor",
        "RandomFourierRegressor",
        "KNNRegressor@weighted",
    }
    for case in cases:
        step = case.build()
        assert step(0) is None
        for i in range(1, 130):
            issued = step(i)
        assert issued.origin == 129
        assert issued.leads == (0,)


def test_regression_tree_cases_cover_each_leaf_mode():
    labels = {
        case.name for case in tooling.cases("python", 105) if case.suite == "trees"
    }
    assert labels == {
        f"{cls}@{mode}"
        for cls in ("HoeffdingTreeRegressor", "AdaptiveRandomForestRegressor")
        for mode in ("mean", "linear", "adaptive")
    }


def test_recursive_cases_compare_every_forecast_lead():
    cases = [c for c in tooling.cases("python", 105) if c.suite == "recursive"]
    assert len(cases) == 4
    for case in cases:
        step = case.build()
        for i in range(105):
            issued = step(i)
        assert len(issued.mean) == int(case.name.split("@")[1])


def test_kalman_cases_reach_a_fitted_model():
    cases = [c for c in tooling.cases("python", 105) if c.suite == "kalman"]
    assert len(cases) == 4
    for case in cases:
        step = case.build()
        for i in range(105):
            issued = step(i)
        assert issued is not None
        assert len(issued.mean) == (24 if "seasonal" in case.name else 1)


def test_nested_cases_isolate_child_costs():
    cases = [c for c in tooling.cases("python", 105) if c.suite == "nested"]
    assert len(cases) == 8
    for case in cases:
        step = case.build()
        for i in range(105):
            issued = step(i)
        assert len(issued.mean) == int(case.name.split("@")[1].split("-")[0])


def test_all_calibration_methods_have_a_delayed_benchmark():
    cases = {
        c.name: c for c in tooling.cases("python", 105) if c.suite == "calibration"
    }
    for method in tooling.calibration.CALIBRATORS:
        step = cases[f"calibration@{method}"].build()
        assert all(step(i) == float("inf") for i in range(4))
        for i in range(4, 105):
            step(i)
    for window in (100, 1024):
        assert len(cases[f"history@{window}"].build()(0)) == 3


def test_extreme_suite_exercises_both_window_sizes():
    cases = [c for c in tooling.cases("python", 105) if c.suite == "extreme"]
    assert {c.name for c in cases} == {
        "spot@100",
        "spot@1024",
        "dspot@100",
        "dspot@1024",
    }
    for case in cases:
        step = case.build()
        for i in range(105):
            threshold = step(i)
        assert threshold < float("inf")


def test_batch_metrics_use_a_whole_series_per_call():
    cases = {c.name: c for c in tooling.cases("python", 40) if c.suite == "evaluation"}
    measured = tooling._measure(cases["vus@512"], 40, 0.0)
    assert measured["steps"] == 1
    assert len(cases) == 6
    assert tooling._measure(cases["prequential@2"], 40, 0.0)["steps"] == 40


def test_forecast_evaluation_includes_final_totals():
    cases = [
        c for c in tooling.cases("python", 105) if c.suite == "forecast_evaluation"
    ]
    assert len(cases) == 6
    for case in cases:
        step = case.build()
        for i in range(105):
            record, result = step(i)
        assert result.n_seen == 105
        assert len(record.errors) == len(result.leads) == result.horizon


def test_dataset_cases_measure_generation_and_replay_separately():
    cases = [c for c in tooling.cases("python", 99) if c.suite == "datasets"]
    assert len(cases) == 5
    for case in cases:
        step = case.build()
        if case.max_steps is None:
            rows = [step(i) for i in range(99)]
            assert rows[-1][1] == 0
            assert len(rows[0][0]) in (3, 9, 32)
        else:
            (x, y), injected = step(0)
            assert x.shape[0] == len(y) == 5000
            assert len(injected) == 10


def test_pipeline_cases_check_child_and_wrapper_modes():
    cases = [c for c in tooling.cases("python", 40) if c.suite == "pipelines"]
    assert len(cases) == 8
    for case in cases:
        step = case.build()
        for i in range(40):
            score, ready, outcome = step(i)
            assert score in (0.0, 1.0)
            assert ready.ready
            if outcome:
                assert outcome.model_updates == i + 1


def test_catalog_cases_time_build_and_stream_separately():
    cases = [c for c in tooling.cases("python", 40) if c.suite == "catalog"]
    assert len(cases) == 4
    for case in cases:
        step = case.build()
        if case.max_steps is None:
            for i in range(40):
                _, ready = step(i)
            assert ready.ready
        else:
            assert step(0) == step(1)


def test_history_cases_check_member_inputs_separately_from_final_scores():
    cases = [case for case in tooling.cases("python", 42) if case.suite == "history"]
    assert {c.name for c in cases} == {
        "history@lof",
        "history@lof-1000",
        "history@loda",
        "history@rshash",
    }
    for case in cases:
        row = tooling._measure(case, 42, 0, include_scores=True)
        assert len(row["scores"]) == 42
        assert row["state_trace"]
