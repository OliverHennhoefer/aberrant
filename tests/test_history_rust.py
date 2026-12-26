"""Keep scores exact when they drive learning decisions or enter histories."""

import pickle

import pytest

from aberrant._utils import backend
from aberrant.base import Pipeline
from aberrant.evaluate import PrequentialEvaluator
from aberrant.model import NullModel, ScoreEnsemble
from aberrant.model.distance import LocalOutlierFactor
from aberrant.model.sketch import LODA, RSHash
from aberrant.transform import Select
from tests.score_sequences import assert_scores_close


def _member(name, engine):
    if name == "lof":
        return LocalOutlierFactor(k=3, window_size=31, backend=engine)
    if name == "loda":
        return LODA(warm_up=10, seed=7, backend=engine)
    return RSHash(warm_up=10, n_members=4, seed=7, backend=engine)


def _events(n):
    for i in range(n):
        yield {"a": i % 7 + 0.1, "b": i % 3 + 0.2}


def _histories(ensemble):
    return [
        (list(history.recent), list(history.ordered)) for history in ensemble._histories
    ]


@pytest.mark.parametrize("name", ["lof", "loda", "rshash"])
@pytest.mark.parametrize("normalization", ["rank", "zscore"])
def test_rank_and_zscore_use_the_original_member_values(name, normalization):
    pytest.importorskip("aberrant_rs")

    def build(engine):
        return ScoreEnsemble(
            [_member(name, engine), NullModel(backend=engine)],
            normalize=normalization,
            window_size=64,
            warm_up=5,
            backend=engine,
        )

    reference = build("python")
    native = build("rust")
    actual, expected = [], []
    # The 28th LOF score differs by one ulp outside the ensemble on some
    # NumPy builds. The 502nd LODA score tests a low-variance window.
    for i, x in enumerate(_events(580)):
        if i % 13:
            expected.append(reference.score_one(x))
            actual.append(native.score_one(x))
        reference.learn_one(x)
        native.learn_one(x)
        assert reference.readiness == native.readiness
        assert _histories(reference) == _histories(native)
        if i in (27, 128, 501):
            assert (
                reference.models[0]._export_state() == native.models[0]._export_state()
            )
            native = pickle.loads(pickle.dumps(native))
    assert_scores_close(actual, expected)


def test_ties_inside_a_pipeline_survive_a_backend_change(monkeypatch):
    pytest.importorskip("aberrant_rs")

    def make(engine):
        member = Pipeline(
            Select(features=["a", "b"], backend=engine),
            _member("lof", engine),
            backend=engine,
        )
        return ScoreEnsemble(
            [member, NullModel(backend=engine)],
            window_size=64,
            warm_up=5,
            backend=engine,
        )

    reference = make("python")
    candidate = make("auto")
    for i, x in enumerate(_events(130)):
        assert_scores_close(candidate.score_one(x), reference.score_one(x))
        candidate.learn_one(x)
        reference.learn_one(x)
        assert _histories(candidate) == _histories(reference)
        if i == 27:
            with monkeypatch.context() as patch:
                patch.setattr(backend, "rust_module", lambda: None)
                candidate = pickle.loads(pickle.dumps(candidate))
                assert candidate.models[0].second.active_backend == "python"
        if i == 40:
            candidate = pickle.loads(pickle.dumps(candidate))
            assert candidate.models[0].second.active_backend == "rust"


def test_failed_member_score_does_not_change_subsequent_scoring(monkeypatch):
    pytest.importorskip("aberrant_rs")
    lof = _member("lof", "rust")
    for x in _events(27):
        lof.learn_one(x)
    point = list(_events(28))[-1]
    expected = lof.score_one(point)
    ensemble = ScoreEnsemble([lof, NullModel(backend="python")], backend="python")

    def fail(_):
        raise RuntimeError("sort failed")

    with monkeypatch.context() as patch:
        patch.setattr("aberrant.model.distance.lof._tie_order", fail)
        with pytest.raises(RuntimeError, match="sort failed"):
            ensemble.learn_one(point)
        assert lof.score_one(point) == expected
        assert _histories(ensemble) == [([], []), ([], [])]
    ensemble.learn_one(point)
    assert len(ensemble._histories[0]) == 1


def test_threshold_filter_preserves_learned_state():
    pytest.importorskip("aberrant_rs")

    def build(engine):
        return PrequentialEvaluator(
            _member("lof", engine),
            warm_up=27,
            learn_filter=lambda x, score: score is None or score <= 1.0,
            learn_policy_name="inlier",
            measure_time=False,
            backend=engine,
        )

    reference, native = build("python"), build("rust")
    # On a tie the first scored event can round to either side of the filter.
    for x in _events(96):
        assert reference.update(x) == native.update(x)
    assert reference.model._export_state() == native.model._export_state()
    assert reference.result() == native.result()


@pytest.mark.parametrize("name", ["lof", "loda", "rshash"])
def test_ranking_retains_the_original_labeled_scores(name):
    pytest.importorskip("aberrant_rs")
    pytest.importorskip("sklearn.metrics")

    def build(engine):
        return PrequentialEvaluator(
            _member(name, engine),
            warm_up=27,
            metrics=True,
            measure_time=False,
            backend=engine,
        )

    reference, native = build("python"), build("rust")
    for i, x in enumerate(_events(580), 1):
        label = int(i % 3 == 1)
        assert reference.update(x, label) == native.update(x, label)
    assert reference._ranking.pairs == native._ranking.pairs
    assert reference.result() == native.result()


def test_evaluator_requests_exact_scores_only_during_stateful_calls(monkeypatch):
    model = NullModel(backend="python")
    seen = []

    def score(x):
        seen.append(backend.SCORE_IS_STATE.get())
        if x["a"] < 0:
            raise RuntimeError("score failed")
        return 0.0

    monkeypatch.setattr(model, "score_one", score)
    plain = PrequentialEvaluator(model)
    filtered = PrequentialEvaluator(
        model, learn_filter=lambda x, score: True, learn_policy_name="all"
    )
    plain.update({"a": 0.0}, 1)
    with pytest.raises(RuntimeError, match="score failed"):
        filtered.update({"a": -1.0})
    plain.update({"a": 0.0})
    assert seen == [False, True, False]
