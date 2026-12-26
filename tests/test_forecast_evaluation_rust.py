"""Cross-backend scoring of sparse, missing and delayed forecast leads."""

import math
import pickle
from dataclasses import dataclass

import pytest

from aberrant._utils import backend
from aberrant.base import Readiness
from aberrant.base.forecast import Forecast
from aberrant.evaluate import ForecastEvaluator
from aberrant.exceptions import ValidationError
from tests.backend_helpers import switch_backend


@dataclass
class _Scripted:
    horizon: int
    sparse: bool
    seen: int = 0
    fail: bool = False

    @property
    def readiness(self):
        return Readiness(True)

    def forecast_one(self):
        if self.seen % 19 < 2:
            return None
        leads = (
            (0, 1, 3, 7, 17, 2**90)
            if self.sparse
            else tuple(range(1, self.horizon + 1))
        )
        means = tuple(float(i % 101) + self.seen / 10 for i in leads)
        scales = tuple(0.5 + i % 3 for i in leads) if self.seen % 11 else None
        return Forecast(origin=self.seen, leads=leads, mean=means, scale=scales)

    def learn_one(self, value):
        if self.fail:
            raise RuntimeError("failed learning")
        self.seen += 1


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("horizon", [1, 6, 24, 128])
def test_forecast_ledger_matches_records_and_all_totals(horizon, sparse, monkeypatch):
    pytest.importorskip("aberrant_rs")

    def make(impl):
        return ForecastEvaluator(
            _Scripted(horizon, sparse),
            warm_up=5,
            season_length=7,
            measure_time=False,
            backend=impl,
        )

    model = make("auto")
    reference = make("python")
    for i in range(320):
        if i in (0, 10, 57, 79, 180, 189):
            model = switch_backend(model, monkeypatch)
        value = None if i % 7 == 1 or 42 <= i < 48 else math.cos(i / 6.0)
        assert model.update(value) == reference.update(value)
        if i % 9 == 0:
            assert model.result() == reference.result()
            assert model._lead_totals() == reference._lead_totals()
        assert len(model._pending) <= horizon
    before = pickle.dumps(model)
    with pytest.raises(ValidationError):
        model.update(math.inf)
    assert pickle.dumps(model) == before
    model.forecaster.fail = True
    with pytest.raises(RuntimeError, match="failed learning"):
        model.update(17.0)
    model.forecaster.fail = False
    assert pickle.dumps(model) == before
    assert model.update(2.0) == reference.update(2.0)
    assert model.result() == reference.result()


def test_python_checkpoint_accepts_large_lifetime_counters(monkeypatch):
    pytest.importorskip("aberrant_rs")
    with monkeypatch.context() as patch:
        patch.setattr(backend, "rust_module", lambda: None)
        evaluator = ForecastEvaluator(_Scripted(2, False), measure_time=False)
        evaluator.evaluate([1.0, 2.0, 3.0, 4.0])
        for total in evaluator._totals:
            total.n += 2**150
            total.n_spread += 2**150
        state = pickle.dumps(evaluator)
    model = pickle.loads(state)
    assert model.active_backend == "rust"
    assert model.update(5.0) == evaluator.update(5.0)
    assert model.result() == evaluator.result()


def test_native_forecast_ledger_bounds_and_stale_updates():
    rs = pytest.importorskip("aberrant_rs")
    with pytest.raises(ValueError):
        rs.ForecastLedger([])
    ledger = rs.ForecastLedger([(0.0, 0.0, 0.0, 0.0)])
    with pytest.raises(ValueError):
        ledger.prepare(1.0, ((1,), (), None))
    step = ledger.prepare(2.0, ((1,), (1.0,), None))
    other = ledger.prepare(3.0, None)
    assert ledger.publish(step) == (1.0,)
    with pytest.raises(ValueError):
        ledger.publish(step)
    with pytest.raises(ValueError):
        ledger.publish(other)
    assert ledger.totals() == [(1, 1.0, 1.0, 1.0, 0, 0.0)]


def test_forecast_evaluation_selection_is_optional(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    assert ForecastEvaluator(_Scripted(6, False)).active_backend == "python"
    with pytest.raises(ImportError):
        ForecastEvaluator(_Scripted(1, False), backend="rust")
