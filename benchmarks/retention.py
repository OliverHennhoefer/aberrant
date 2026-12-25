"""Measure retained Python allocations of the bounded detector fixtures.

Run from the repository root, for example:

    python -m benchmarks.retention --backend python
    python -m benchmarks.retention --backend rust --case random-histogram

A standalone interpreter avoids pytest and worker traffic during tracing.
The metric is the growth in traced Python bytes after a fixed warm-up.
It includes allocations from libraries called by the model. Rust heap
allocations are outside tracemalloc and are not compared here.
"""

from __future__ import annotations

import argparse
import gc
import json
import tracemalloc
from collections.abc import Callable
from typing import Any

from aberrant._utils.backend import Backend
from aberrant.model.distance import (
    KNN,
    CellNeighborhoodDetector,
    LocalOutlierFactor,
    SDOStream,
)
from aberrant.model.forest import (
    RHF,
    ASDIsolationForest,
    HalfSpaceTrees,
    MondrianIsolationForest,
    OnlineIsolationForest,
    RandomCutForest,
    XStream,
)

CASES: dict[str, Callable[[Backend], Any]] = {
    "asd": lambda backend: ASDIsolationForest(
        n_trees=2, max_samples=16, window_size=16, seed=1, backend=backend
    ),
    "halfspace": lambda backend: HalfSpaceTrees(
        n_trees=2, height=4, window_size=16, seed=1, backend=backend
    ),
    "mondrian-bounded": lambda backend: MondrianIsolationForest(
        n_trees=2, subspace_size=2, window_size=16, seed=1, backend=backend
    ),
    "online": lambda backend: OnlineIsolationForest(
        n_trees=2, max_leaf_samples=4, window_size=16, seed=1, backend=backend
    ),
    "random-cut": lambda backend: RandomCutForest(
        n_trees=2, sample_size=16, seed=1, backend=backend
    ),
    "random-histogram": lambda backend: RHF(
        n_trees=2, window_size=16, max_depth=4, seed=1, backend=backend
    ),
    "xstream": lambda backend: XStream(
        k=4,
        n_chains=2,
        depth=3,
        sketch_width=8,
        n_hashes=2,
        window_size=16,
        warm_up=16,
        max_feature_cache_size=16,
        seed=1,
        backend=backend,
    ),
    "sdostream": lambda backend: SDOStream(
        max_observers=8, n_neighbors=2, seed=1, backend=backend
    ),
    "cell-neighborhood": lambda backend: CellNeighborhoodDetector(
        k=2, window_size=16, slide_size=1, backend=backend
    ),
    "lof": lambda backend: LocalOutlierFactor(k=2, window_size=16, backend=backend),
    "knn": lambda backend: KNN(k=2, window_size=16, backend=backend),
}


def measure(name: str, backend: Backend) -> dict[str, int | str]:
    """Record both boundaries of the 1,500-event retention check."""
    model = CASES[name](backend)
    selected = model.active_backend
    if backend not in ("auto", selected):
        raise RuntimeError(f"{name} did not select backend={backend!r}")
    tracemalloc.start()
    try:
        for i in range(1500):
            model.learn_one({"x": float(i % 17), "y": float(i % 5)})
        gc.collect()
        initial = tracemalloc.get_traced_memory()[0]
        for i in range(1500, 3000):
            model.learn_one({"x": float(i % 17), "y": float(i % 5)})
        gc.collect()
        final = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    return {
        "case": name,
        "backend": selected,
        "initial": initial,
        "final": final,
        "growth": final - initial,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--backend", choices=("auto", "python", "rust"), default="auto")
    args = parser.parse_args()
    for name in [args.case] if args.case else CASES:
        print(json.dumps(measure(name, args.backend)), flush=True)


if __name__ == "__main__":
    main()
