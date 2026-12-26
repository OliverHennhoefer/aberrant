"""Avoid repeating field names once per tree in portable forest checkpoints."""

import pytest

from aberrant.model.forest import (
    RHF,
    MondrianIsolationForest,
    OnlineIsolationForest,
    RandomCutForest,
)


@pytest.mark.parametrize(
    "forest", [MondrianIsolationForest, OnlineIsolationForest, RandomCutForest, RHF]
)
def test_checkpoint_shares_repeated_tree_keys(forest):
    pytest.importorskip("aberrant_rs")
    model = forest(n_trees=4, seed=7, backend="rust")
    for i in range(300):
        model.learn_one({"x": float(i % 7), "y": i / 17})
    trees = model._export_state()["trees"]
    assert len(trees) == 4
    # Pickle memoizes repeated strings by identity, not equality.
    keys = [key for tree in trees for key in tree]
    assert len(set(map(id, keys))) == len(set(keys))
