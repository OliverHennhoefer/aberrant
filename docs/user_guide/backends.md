# Python and Rust backends

The base install uses Python and NumPy. Some detectors also need optional
packages such as PyTorch for `Autoencoder`. Install the extension to run
supported operations in Rust.

```bash
python -m pip install "aberrant[rust]"
```

| Selection | What happens |
| --- | --- |
| `backend="auto"` (default) | Use the matching version of `aberrant-rs` when installed. Otherwise use Python. A version mismatch produces a warning. |
| `backend="python"` | Run the reference implementation even if Rust is installed. |
| `backend="rust"` | Require the matching extension. Construction raises `ImportError` if it is unavailable. |

Check `active_backend` on an instance to see what was selected. `backend`
stores the requested choice. KNN also retains its explicit `"numpy"` and
`"faiss"` choices. The FAISS index uses a different numeric representation.
Use `"python"` and `"rust"` for float64 parity comparisons.

## Compare the same stream

Use fresh detectors and supply the same seed and events in the same order.
Scoring can advance a model's random stream, even without learning.

```python
import math

from aberrant.model.graph import MIDAS

reference = MIDAS(seed=7, backend="python")
candidate = MIDAS(seed=7, backend="auto")

print(candidate.active_backend)
for i in range(500):
    edge = {"src": i % 7, "dst": i * 3 % 17, "t": i // 10}
    expected = reference.score_one(edge)
    actual = candidate.score_one(edge)
    assert math.isclose(actual, expected, rel_tol=1e-14, abs_tol=1e-15)
    reference.learn_one(edge)
    candidate.learn_one(edge)
```

Seeded models use the same PCG64-DXSM stream and independent child streams.
The tests check random draws, generator positions, state transitions and
readiness exactly. Both backends use the scalar Box–Muller formula for a
single normal draw and the NumPy transform for arrays. The two forms can
round differently, even with the same random words. A seed controls the
model's draws. It cannot make a user-supplied network, callback or different
BLAS implementation deterministic.

Final scores and feature attribution values can differ by rounding. The
parity tests use `rtol=1e-14` and `atol=1e-15`. Near a decision boundary,
`1.0` and `1.0000000000000002` pass this comparison but give different results
for `score > 1.0`. Pin one backend when such a difference would affect a
downstream decision.

Within `ScoreEnsemble`, member scores that enter the normalization history
match exactly because they affect future ranks. `PrequentialEvaluator` uses
the same rule for scores passed to `learn_filter` and labeled scores
retained for ranking metrics.

## Select the components

- **Detectors** support the three choices across the catalog, including graph
  streams, time series, forecast residuals and ensembles. See the
  [model guide](models.md) for algorithm-specific behavior.
- **Transformers and pipelines** can select different implementations.
  A [linear pipeline](pipelines.md) or [graph pipeline](graph_pipelines.md)
  keeps the components you supplied. For a single default across a whole
  configuration, pass `backend` to [the catalog builder](integrations.md#select-an-implementation-for-a-whole-detector).
- **Forecasting** supports the choices for [forecasters, regressors, residual
  scores and intervals](forecasting.md). A directly supplied regressor or
  forecaster retains its implementation.
- **Streaming tools** expose the same selection for
  [drift detection](drift.md), [score calibration](calibration.md),
  [evaluation](evaluation.md) and [dataset generation and replay](datasets.md).

The selected implementation can still call shared Python and NumPy code.
For example, the matrix profiles retain NumPy FFTs, the PyTorch wrapper
keeps the supplied network and optimizer, and the scalar score of
`NullModel` is always zero. Its batch method uses Rust when selected.
The `dl`, `eval` and `faiss` extras remain independent of `rust`.

## Save and resume

Use `"auto"` when a component must resume on installations with and without
the extension. Checkpoints record the portable state, including RNG
positions. On restore `"auto"` selects the available implementation again.
An explicit `"rust"` still requires the extension. Use the same version of
aberrant and install any dependencies of your supplied components. Only
unpickle trusted files.

## Measure your workload

Results depend on feature count, window length, warm-up, hardware and
time spent in user code. Crossing the Python boundary has a cost, especially
for tiny scalar operations. In a source checkout, compare both backends
on the same events and check that all scores agree.

```bash
uv run --locked --extra rust python benchmarks/detectors.py --suites graph --compare-backends --require-close-scores
uv run --locked --extra rust python benchmarks/tooling.py --list
uv run --locked --extra rust python benchmarks/tooling.py --suites drift,forecast
```

Use `--suites all` with the detector benchmark to include tabular, time
series, graph and deep learning workloads. The deep learning suite needs
PyTorch, so include `--extra dl` alongside `--extra rust`. Replace
`--require-close-scores` with `--require-same-scores` when you need exact
score fingerprints.

The reports use paired medians and 95% intervals. A ratio above 1 means
more events per second in Rust. A negative p99 change means lower latency
at the 99th percentile. Python allocation tracing omits native heap
allocations. Do not infer total memory savings from those numbers alone.
