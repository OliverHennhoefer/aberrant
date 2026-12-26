# Contributing to ABERRANT

Thanks for contributing.

## Development setup

```bash
uv sync --group docs
```

Install local Git hooks (including pre-push checks):

```bash
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
```

## Quality gates

Run these before opening a PR:

```bash
uv run python -m ruff check .
uv run python -m mypy aberrant
uv run python -m pytest -n auto -q
uv build
```

`-n auto` runs the tests on every CPU core with pytest-xdist. Leave it out to
debug a single test. To see which lines the unit tests miss:

```bash
uv run python -m pytest tests --ignore=tests/integration -n auto --cov=aberrant --cov-report=term-missing:skip-covered -q
```

To run integration tests directly:

```bash
uv run python -m pytest tests/integration -n auto -q
```

They check each detector's ROC-AUC and PR-AUC against floors in
`tests/integration/test_detection_quality.py`. When a change moves a detector
on purpose, measure it over the seeds 42 and 0 to 3 and set the floors 0.02
(ROC-AUC) and 0.05 (PR-AUC) below the lowest value.

Slow checks (more seeds, shuffled COVER, comparisons with river) are marked
`benchmark` and run nightly. To run them locally:

```bash
uv sync --group benchmark
uv run python -m pytest tests/integration -m benchmark -q
```

## Performance work

`benchmarks/detectors.py` measures catalog detectors on tabular and time
series data by default. Add `--suites graph` for the four graph detectors
on discrete edge streams, or `--suites tabular,series,graph` for all three
suites. Use `--suites all` for all catalog detectors.
Use `--suites deep` for the separate PyTorch wrapper benchmark with
a seeded network, SGD and a mean squared error loss. Include both
`--extra dl` and `--extra rust` for that comparison. To measure a Rust port, include `--extra rust` in `uv run`.

Use `--compare-backends` for a paired comparison from the same checkout.
It requires the extension and pins the two workers to `python` and `rust`.
The benchmark checks the selected implementation before timing. Use
`--backend python` or `--backend rust` for a single measurement. With
`--against REF` set `--base-backend python` to measure the earlier Python
implementation even when the extension is installed. Both workers share
the installed extension, so this cannot compare two builds of the Rust code.

```bash
uv run --locked --extra rust python benchmarks/detectors.py \
    --cases knn,null,random,threshold --compare-backends --pareto \
    --require-same-scores --json .benchmarks/detectors.json
uv run --locked --extra rust python benchmarks/kernels.py
uv run --locked --extra rust --extra dl python benchmarks/detectors.py \
    --suites all --compare-backends --pareto --require-close-scores \
    --json .benchmarks/all.json
```

The benchmark reports events per second, per-event latency, pickled state
size, traced memory, the event at which the detector becomes ready, ROC-AUC,
PR-AUC and a fingerprint of its exact scores. Python's `tracemalloc` misses
Rust heap allocations, so its figures alone cannot establish memory savings
for a native backend. A kept change must be a Pareto improvement. It must
improve at least one of these axes without worsening any of them across all
affected cases. To judge a change, edit the working tree and compare it with
the last commit.

```bash
uv run python benchmarks/detectors.py --cases loda --against HEAD \
    --pareto --require-same-scores --log .benchmarks/results.tsv \
    --note "what the change does"
```

`--against` starts a fresh worker process per version each round and runs
each case on both back to back, so both halves of a pair see the same
machine load; each round times a case for at least `--min-seconds` (0.25 s).
A timing counts as faster or slower only when a distribution-free 95%
interval of the median ratio excludes no change and the median moves by at
least `--min-gain` (5%) for speed or `--latency-tolerance` (25%) for p99
latency, the noisier of the two. `--rounds` (7) sets how many rounds run; a
case whose median moved past its threshold gets as many again, and its
verdict and the interval shown both come from all of its rounds. Sizes count as
changed beyond both 2% and 4 KiB; quality counts any change in ROC-AUC or
PR-AUC; readiness counts any change in the event at which the model becomes
ready. `--pareto` exits 0 when some axis got better and none got worse, 1
when any axis of any case got worse, and 3 when nothing moved beyond the
noise. It implies `--memory`, which traces one more run per side and case.

A change that improves one axis at another's cost is a trade-off, and it is
rejected unless it is a deliberate one: pass
`--accept-tradeoff "why it is a net benefit"`, which the log records, and
spell the trade-off out in the pull request, with the numbers, for review.

`--cases` keeps the loop fast, but a change outside one detector's own
module can move every detector that imports it, so run the final check
without `--cases` (about 25 minutes for the whole catalog).
Paired runs report `same` for matching fingerprints and `close` for repeatable
scores within the tolerance below. Use `--require-close-scores` for paired
comparisons. `--require-same-scores` still requires exact fingerprints.
Use it when optimizing a single backend. Check the score fixtures in
`tests/data/score_sequences/` and run the test suite to cover inputs the
benchmark never reaches, such as a very large `window_size`. Detectors whose
parameters the benchmark overrides also run at their defaults
(`<id>@defaults`), so a gain in one regime cannot hide a loss in the other.

Timings are noisy on shared machines: run nothing else meanwhile, and treat
`within noise` as no gain. `--profile --cases loda` prints the hottest
functions, but cProfile inflates code that makes many small Python calls.
The repository needs uv 0.12.18 or later.

### Retained allocations

The bounded forest and distance fixtures use a standalone interpreter so
`tracemalloc` cannot include test-runner traffic. Each JSON line records
traced bytes after 1,500 and 3,000 learned events and the difference.
A positive difference below 64 KiB allows for bounded topology changes.
The measurement covers Python allocations, including calls to other
libraries. Use a separate heap profiler to investigate native storage.

```bash
uv run --locked python -m benchmarks.retention --backend python
uv run --locked --extra rust python -m benchmarks.retention --backend rust
```

## Randomness

Every seeded draw goes through `aberrant._utils.rng.Rng`, never through
`np.random` or `random` directly. Its module docstring specifies the
generator and each sampling algorithm exactly, so another implementation can
reproduce a stream bit for bit; `tests/data/rng_vectors.json` holds known
answers, written by `python tests/rng_vectors.py` from the scalar reference
in `tests/rng_reference.py`. Give independent parts of a model their own
stream with `rng.child(index)` rather than drawing seeds from a shared one.
A new sampling method belongs in the specification, the reference and the
vectors as well. NumPy's own generators are fine for test inputs.

## Rust port

`crates/` holds the optional Rust backend (`aberrant-rs`, installed by
`aberrant[rust]`). `aberrant-core` is plain Rust and `aberrant-py` its Python
bindings, built with maturin into the separate module `aberrant_rs`. Python
stays the reference: a port must reproduce it, which
`tests/data/rng_vectors.json` and `tests/test_rng_rust.py` check for the
random stream and `tests/test_*_rust.py` check for all seven forest models
(`ASDIsolationForest`, `HalfSpaceTrees`, `MondrianIsolationForest`,
`OnlineIsolationForest`, `RHF`, `RandomCutForest`, and `XStream`), the
distance models (`CellNeighborhoodDetector`, `LocalOutlierFactor`, and
`SDOStream`), all three sketch models (`LODA`, `MStream`, and `RSHash`), and
the graph models (`AnoEdgeL`, `ISCONNA`, `MIDAS`, and `StreamSpot`).

Keep RNG state, sampling, hashing, eviction and learned state exact. Match
the reference addition order whenever rounding can affect a state update.
For example, `StreamSpot` uses NumPy's pairwise reduction and `AnoEdgeL` uses
Python's compensated sum. For final floating-point scores and attribution
values, compare with `rtol=1e-14` and `atol=1e-15` using
`tests.score_sequences.assert_scores_close`. Check feature names, order,
readiness and checkpoint state separately with exact equality.

The [backend guide](docs/user_guide/backends.md) explains how to select
implementations and resume checkpoints. `tests/test_backend_coverage.py`
checks that both benchmark variants cover every catalog detector.
`tests/test_catalog_backends.py` exercises the public builders for
declarative detectors, transformers and forecast components.

Tests that use `aberrant_rs` skip when the extension is missing.
To work on the port, install a Rust toolchain with `rustup` and run the
following commands.

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv sync --extra rust   # builds aberrant_rs; rebuilds when Rust files change
uv run --extra rust python -m mypy.stubtest aberrant_rs \
    --allowlist crates/aberrant-py/stubtest-allowlist.txt
uv run --extra rust python -m pytest tests/test_*_rust.py \
    tests/test_backend_coverage.py tests/test_catalog_backends.py -q
```

A plain `uv sync` removes `aberrant_rs` again. `aberrant-rs` is version-locked
to `aberrant`, so a version bump updates `aberrant/__init__.py`,
`[workspace.package].version` in `Cargo.toml`, and the `aberrant-rs==...` pin
in `pyproject.toml` (followed by `cargo update -w` and `uv lock`).

## Component benchmarks

`benchmarks/tooling.py` measures online components directly. The default
pairs explicit Python and Rust implementations in the same checkout.
Add `--against REF` to import the Python baseline from that revision.
Fresh workers alternate the order of the two implementations and repeat
cases that cross the detector benchmark's timing thresholds. Repeats on
each backend and all forecast traces must match exactly. The `parity`,
`pipelines`, `catalog` and `history` suites compare final scores and
attribution values with the tolerance above. Readiness, learning outcomes
and member scores saved in an ensemble history must match exactly. The
`decisions` suite checks full evaluation records including scores used for
learning decisions and ranking metrics.
Use `--list` to see available cases and `--forbid-slower` to fail on
confirmed throughput or p99 latency regressions.

```bash
uv run --locked --extra rust python benchmarks/tooling.py --suites forecast --json .benchmarks/forecast.json
uv run --locked --extra rust python benchmarks/tooling.py --suites parity --json .benchmarks/parity.json
```

## PR expectations

- Keep changes scoped and reviewable.
- Add or update tests for behavior changes.
- Update docs for user-facing API changes.
- Add a changelog entry under `Unreleased` in `CHANGELOG.md`.

## Optional dependency policy

- Base test suite must pass without optional extras.
- Tests requiring optional dependencies must skip when dependency is absent.

## Commit guidance

- Use clear, imperative commit messages.
- Avoid mixing unrelated refactors with bug fixes.
