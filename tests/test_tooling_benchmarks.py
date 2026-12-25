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


def test_tooling_workers_pair_both_implementations(tmp_path):
    pytest.importorskip("aberrant_rs")
    path = tmp_path / "report.json"
    assert (
        tooling.main(
            [
                "--cases",
                "SeasonalNaive@24",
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
    assert data["checks"][0]["same"]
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


@pytest.mark.parametrize("name", ["lof@ties", "loda@attribute"])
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
        assert len(results[0]) == 8
        assert any(v != 0.0 for v in results[0].values())
    assert tooling._trace(results) == tooling._trace(outputs("rust"))
