# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog and the project aims to follow
Semantic Versioning.

## [Unreleased]

### Added

- Add a backend selection and checkpoint guide, plus `--suites all`
  for paired benchmarks of every detector, including PyTorch. Use
  `--require-close-scores` to check repeated runs and score tolerances.
- Catalog builders accept a runtime backend choice for the whole detector,
  including nested models. Add `catalog.create_forecaster` for forecasters
  and regressors, and keep metadata inspection independent of the extension.
- Optional Rust pipeline execution, graph schema checks and ordered merges.
  Each supplied component retains its own backend.
- Optional Rust dataset replay and synthetic generation with a seeded
  stream shared with Python.
- Optional Rust matching of due forecast leads and accumulation of
  forecast errors and spreads in `ForecastEvaluator`.
- Optional Rust prequential event validation, average precision, ROC AUC
  and range-aware VUS curve construction. Evaluation and model backends
  can be selected independently.
- Native moving means, peak windows, refit selection and Grimshaw grid
  reductions for SPOT and DSPOT tail calibration.
- Rust Student-t mixture quantiles, changepoint posteriors, age weights
  and prior moments for the five Bayesian calibration methods.
- Optional Rust score histories for every `ScoreCalibrator` method, plus
  native conformal ranks, adaptive expert thresholds and age-weighted
  quantiles for NexCP. Checkpoints retain delayed feedback and tied ranks.
- Optional Rust lag vectors, inverse differences and per-lead ensemble
  updates for `LagForecaster` and `EnsembleForecaster`. The forecaster
  comparison script can now pin a backend for every nested model.
- Optional Rust covariance, tangent filter and variance updates for
  `KalmanForecaster` with both fixed and learned ratios.
- Optional Rust forecast paths, readout updates and error tracking for
  `AutoRegressive` and `EchoStateForecaster`.
- Rust histogram updates and Hoeffding split decisions for
  `HoeffdingTreeRegressor` and `AdaptiveRandomForestRegressor`, including
  seeded online bagging and drift detection.
- Optional Rust updates for `RLSRegressor`, `RandomFourierRegressor`,
  `SGDRegressor`, `PassiveAggressiveRegressor` and `KNNRegressor`. The
  component benchmarks now measure predict-then-learn regression streams.
- Optional Rust feature selection, validation, imputation, signed logs,
  calendar cycles, one-hot encoding and category frequencies. All 20
  built-in transformers now support backend selection.
- Optional Rust transitions for `Lags`, `Difference`, `ExponentialSmoother`,
  `Deseasonalize`, `Despike` and all 17 `RollingStatistic` features.
- Optional Rust scaling, schema checks, random projections and incremental
  PCA updates.
- Optional Rust drift detection for `ADWIN`, `CUSUM`, `KSWIN` and
  `PageHinkley`, with portable checkpoints and the same seeded KS samples.
- Optional Rust residual and quantile scores, intervals and seasonal
  forecasts with `ResidualDetector`, `HoltWinters` and `SeasonalNaive`.
  `benchmarks/tooling.py` pairs implementations in separate workers and
  checks full output traces, including means and spreads at every lead.
- Optional Rust feature mapping, model-local RNG, residual scaling and
  weight updates for `OnlineAutoencoderEnsemble`. `Autoencoder` can use Rust
  for small dense float32 and float64 CPU input and finite checks while retaining
  the supplied PyTorch components. Added the `deep` detector benchmark suite.
- Optional Rust histories and distance bounds for `RollingMatrixProfile`
  and `MultivariateRollingMatrixProfile`, plus native sliding moments and
  distance reductions for `DAMP`. Checkpoints retain their Python layout.
- Optional Rust tail ranks, digest compression, skew signs and aggregation
  for `OnlineECOD` and `OnlineCOPOD`. `AdaptiveOneClassSVM` can use Rust for
  running statistics, kernel inputs, support-vector selection and seeded
  sampling during gamma adaptation.
- Optional Rust windows for `MovingZScore`, `MovingMAD` and `ScoreEnsemble`,
  and Rust centering and scaling for `MovingCovariance`,
  `MovingCorrelationCoefficient` and `MovingMahalanobisDistance`.
- Optional Rust backends for `KNN`, `RandomModel`, `ThresholdModel` and
  `NullModel.score_many`. With `backend="auto"`, checkpoints can move
  between installations with and without the matching extension.
  `KNN` still accepts `"numpy"` and `"faiss"`.
- Paired Python and Rust runs in `benchmarks/detectors.py` via
  `--compare-backends`. `benchmarks/kernels.py` measures batch scoring
  and random draws, checking outputs and stream positions.
- Optional Rust backend via `pip install "aberrant[rust]"`, which installs
  the companion `aberrant-rs` package pinned to `aberrant`'s exact version
  (`aberrant` itself stays pure Python).
- `backend="auto" | "python" | "rust"` (default `"auto"`) and
  `.active_backend` on all 36 catalog models, 20 transformers, 14 forecasters,
  4 drift detectors, `ScoreCalibrator`, `ScoreHistory`, `PrequentialEvaluator`,
  `vus` and `ForecastEvaluator`. `"auto"` uses the Rust port whenever a
  matching `aberrant-rs` is installed and falls back to Python otherwise.
  Explicit `"rust"` requires it. Both backends preserve the random stream and
  state transitions, with floating-point scores and attribution values matching
  within rounding tolerance.
- Portable pickles for all Rust-backed components. With `backend="auto"`,
  checkpoints resume on either implementation. Graph models retain the seed
  used to generate their hash functions even when constructed with
  `seed=None`. Same-version graph checkpoints that predate the shared `Rng`
  keep their original hash functions and use Python.

### Changed

- Speed up updates in the Rust Mondrian, Online Isolation and Random Cut
  forests by reusing tree paths, bounds and rows during insertions and
  evictions.
- Reduce Rust checkpoint size for Mondrian, Online Isolation Forest,
  Random Cut Forest and RHF by sharing field names across trees.
- Reuse the Rust ranking input for counts at tied scores. VUS curves
  share threshold counts and distances to nearby ranges across margins.
- Keep learning filters and labeled rankings in `PrequentialEvaluator`
  consistent across backends when detector scores are tied.
- Speed up Rust sliding ranks, calibration and tail queries. Adaptive
  SVM selects the median directly for larger inputs. Student-t mixtures
  reuse the same gamma ratio across quantile iterations.
- Single normal draws now use the scalar Box–Muller reference on both
  backends, avoiding temporary arrays. Some historical scalar normals can
  differ in the last few bits. Array draws, random words and generator
  positions are unchanged.
- Reuse a matching distance row, projection bins or proposed graph update
  when Rust LOF, LODA and StreamSpot learn a scored observation. These
  temporary values stay out of checkpoints.
- Keep the scores that enter `ScoreEnsemble` histories exact across
  backends, including tied LOF neighborhoods and logarithms in LODA and
  RSHash. Standalone scores can still differ by rounding.
- Speed up the Rust cell-neighborhood detector and reduce retained memory
  by indexing up to three varying features. Candidate points still pass
  the full-dimensional radius check.
- With `k=1`, `LocalOutlierFactor` now finds the nearest remaining point
  after both cached neighbors leave the window. Previously the next score
  could change after a checkpoint round trip.
- Reduce the cost of scaling matrix profiles in Rust. DAMP computes
  rolling deviations without storing two prefix sums per observation
  and packs longer FFT results before transferring them to Rust.
- `AnoEdgeL`, `ISCONNA` and `MIDAS` convert NumPy scalar decay factors to
  Python floats so score previews use the same precision as the sketch
  updates on both backends.
- Reuse the nearest active observers when Rust `SDOStream` learns a
  point it just scored. Integer ages reuse decay factors without changing
  the order of tied observers or the checkpoint format.
- `StreamSpot` sums squared distances in the same pairwise order on every
  backend. This can change ties for wide sketches on NumPy 2.2.
- Reduce Rust ASD retraining and RHF insertion costs. Dense sampling
  uses the same partial shuffle for more sample sizes, preserving the
  random draws and generator position.
- **Breaking for seeded results:** every seeded draw now comes from one
  random stream that aberrant specifies itself instead of NumPy's samplers.
  The generator is PCG64-DXSM, seeded through a SplitMix64 hash of the seed;
  bounded integers use Lemire's method, sampling without replacement a
  partial Fisher-Yates shuffle, normals Box-Muller and Poisson counts table
  inversion. A NumPy release can no longer change a seeded result, and
  another implementation can reproduce a stream bit for bit from the
  specification in `aberrant/_utils/rng.py` and the known answers in
  `tests/data/rng_vectors.json`, as the Rust port in `crates/` does. For the
  same seed, the scores of every randomized detector, `RandomProjection`'s
  matrix, KSWIN's samples and the streams of `aberrant.datasets.synthetic`
  differ from 2.0.0. Detection quality does not: over 200 seeds, attribution
  accuracy of `HalfSpaceTrees` and `LODA` moved by less than its standard
  error.
  Forests give each tree its own stream, named by the forest's seed and the
  tree's index. Seeds must be integers in `[0, 2**64)` or `None`; KSWIN no
  longer accepts other hashable seeds. `Autoencoder` still seeds PyTorch's
  generator.
- Stop Rust XStream scoring once deeper levels cannot improve a chain's
  score. Reuse evicted projection slots, compute each RSHash counter
  offset once and reuse MIDAS bins when learning a scored edge.
- Forest models with a Rust backend (`ASDIsolationForest`,
  `MondrianIsolationForest`, `OnlineIsolationForest`, `RHF`,
  `RandomCutForest`, and `XStream`) sum spans, extension weights, kurtosis
  weights, tree path lengths, and chain scores left to right instead of with
  NumPy's pairwise sums, so that Rust ports add in the same order.
- Speed up Rust `HalfSpaceTrees` initialization by building each tree
  in its own workspace and skipping recursion into leaves.
- `RandomCutForest` rejects a window whose total span overflows before it
  evicts points or changes the checkpoint. Uniform draws between finite
  bounds now stay finite even when the width overflows.
- Reuse projected bins in Rust `MStream` when learning a scored record.
  Rust `ISCONNA` can advance fractional absence gaps in one addition
  when this preserves the result of each individual increment.

### Fixed

- Avoid repeated work in the Python RNG when bounded integer arrays and
  sampling without replacement reject many raw words. Both backends keep
  the same values and generator positions.
- MStream now keeps identical numeric projection coefficients, generator
  positions and signed-zero bounds across Python and Rust checkpoints.
  Its record hashes use NumPy when cancellation can change the sign.
- Python and Rust now use the same scalar logarithm for Mondrian split
  times. Mondrian and Online isolation forests keep the same signed zeros
  in tree bounds. Rust isolation forests use Python's exponentiation
  rounding for scores.
- Eliminated reachable Rust panic/overflow paths in `AnoEdgeL` submatrix
  updates, `ADWIN` bucket expiry, `StreamSpot` recency counters, and huge
  `Poisson` lambdas, and hardened `MStream` import and PyO3 buffer validation.
- Excluded the execution-engine `backend` selector from canonical catalog
  fingerprints so `DetectorConfig.fingerprint()` remains backward-compatible
  with 2.0.0 and invariant across `auto`, `python`, and `rust`.
- Respected subclass overrides and accurate `active_backend` reporting on
  sequence transformers, `ScoreCalibrator`, and restored `OnlineAutoencoderEnsemble`
  checkpoints, made `KNNRegressor` updates atomic, and avoided copying large
  PyTorch tensors to Rust during `Autoencoder` finite checks.

### Development

- A Cargo workspace under `crates/` holds the optional Rust backend:
  `aberrant-core` implements the random stream and the accelerated models,
  transformers, forecasters, drift detectors, calibrators and evaluators, and
  `aberrant-py` builds the `aberrant-rs` (`aberrant_rs`) abi3 extension with
  maturin via `uv sync --extra rust`. The `aberrant` distribution stays pure
  Python and leaves `crates/` out of its sdist. CI checks the crates with
  rustfmt, clippy, cargo tests, Python parity tests, and combined Python
  coverage reports, and checks the type stubs against the compiled extension
  with `mypy.stubtest`. The release workflow verifies the version lock across
  `aberrant/__init__.py`, `Cargo.toml`, and `pyproject.toml`, builds
  `aberrant-rs` abi3 wheels (Linux, macOS, Windows) and sdist, and publishes
  `aberrant-rs` to PyPI ahead of `aberrant`.
- `benchmarks/detectors.py --suites graph` compares all four graph
  detectors on discrete edge streams, including exact score fingerprints.

## [2.0.0] - 2026-12-07

### Added

- Sequence transformers in `aberrant.transform`, each per feature and
  limited to `apply_to=` when given: `Lags` appends earlier values,
  `Difference` the change or percent change over `lag` events,
  `ExponentialSmoother` an exponentially weighted mean, `Despike` replaces
  spikes by the window median (Hampel), `RollingStatistic` a window's sum,
  mean, deviation, extremes, median, quantile, IQR, MAD, slope, z-score,
  robust z-score, rank, RMS, skewness or kurtosis, and `Deseasonalize`
  subtracts a robust level per position of the cycle. In a pipeline,
  learning and scoring see the same output for an event. The catalog lists
  them as `lags`, `difference`, `exponential_smoother`, `despike`,
  `rolling_statistic` and `deseasonalize`. Window deviations avoid squares
  that overflow or vanish, and windows keep a sorted copy, so an event costs
  O(W). `initial_state`, `step`, `valid_state` and `lead` let an
  application keep each feature's state itself.
- `aberrant.transform.Imputer` fills in a missing value, whether an absent
  feature, `None` or NaN, with the feature's last value, its mean or a
  constant, and adds `{feature}_missing` indicators on request. Only
  observed values are learned. The catalog lists it as `imputer`.
- Categorical features: `aberrant.transform.OneHotEncoder` replaces a
  feature by one indicator per declared category plus `{feature}_other`,
  and `FrequencyEncoder` by the share of learned values, over all or the
  last `window_size`, with the same category. Categories are text or
  integers compared as text; a missing category comes out as NaN for an
  `Imputer`. The catalog lists them as `one_hot_encoder` and
  `frequency_encoder`.
- `aberrant.transform.SignedLog` compresses heavy tails with
  `sign(x) * log(1 + |x|)`, and `CalendarFeatures` replaces a Unix
  timestamp by the sine and cosine of its position in the day, week or year
  of a time zone. The catalog lists them as `signed_log` and
  `calendar_features`.
- `aberrant.datasets.synthetic` generates a labelled stream of correlated,
  seasonal features with spikes, level shifts, bursts of variance,
  flatlines and decouplings injected after a clean prefix, without a
  download. `SyntheticStream.anomalies` lists each one's kind, feature and
  events.
- `aberrant.model.ScoreEnsemble` combines two or more detectors. Each
  member's score is ranked or z-scored against that member's last
  `window_size` learned scores, and the results are combined by mean, max
  or median. Members that support `learning_transaction` are restored when
  another member fails to learn. The catalog lists it as `score_ensemble`
  with its members nested under `models`.
- `aberrant.evaluate.ForecastEvaluator`: forecast-before-learn evaluation of
  a forecaster. Every observed value is scored once at each lead, and each
  lead reports MAE, RMSE, bias, MASE against the seasonal naive forecast,
  and the ratio of the error to the issued spread. Missing values are
  learned and not scored, and pending forecasts take O(horizon) memory.
  `benchmarks/compare_forecasters.py` uses it.
- `ScoreCalibrator("spot")` and `ScoreCalibrator("dspot")`: streaming peaks
  over threshold (Siffer et al., KDD 2017) over the calibration window. A
  generalized Pareto tail fitted to the window's peaks gives thresholds for
  an `alpha` below `1 / window`, where the window's conformal quantile does
  not exist. DSPOT calibrates the deviation from a moving mean. Their
  thresholds are not clipped to the largest score seen;
  `CalibratorSpec.extrapolates` marks such methods.
- `aberrant.evaluate.vus`: VUS-ROC and VUS-PR (Paparrizos et al., VLDB
  2022), the volume under the range-based ROC and PR surfaces over margins
  from 0 to `window_size`. Each labeled anomaly range counts as one event, with
  partial credit near it. It follows the reference package's
  `RangeAUC_volume_opt` and needs NumPy only.
- `aberrant.drift.CUSUM`: the two-sided tabular CUSUM on standardized
  observations, with `k` and `h` in standard deviations. The reference mean
  and deviation are estimated over a warm-up, again after each signal, unless
  `target` and `scale` fix them. `direction` and `onset` say which way the
  mean moved and when the change most likely began.
- `aberrant.forecast.KalmanForecaster`: a structural time series model,
  forecast from an exact diffuse Kalman filter. It has a local level, a slope
  with `slope_ratio`, and a trigonometric season with `season_length`, whose
  `harmonics` trade detail for fewer states on long cycles. Its spread is the
  predictive standard deviation of each lead, with the noise variance
  estimated online, and `learn_one(None)` learns a missing reading. The
  step variance ratios are learned online by recursive maximum likelihood,
  through a tangent filter of their derivatives, unless
  `learn_ratios=False`; `ratios` reports them. The catalog lists it as
  `kalman_forecaster`.
- `aberrant.forecast.AutoRegressive`: a seasonal autoregression on a
  differenced series (SARIMA without moving-average terms) whose weights
  recursive least squares with forgetting updates at every value. Leads
  beyond 1 are forecast recursively, the spread is each lead's faded mean
  absolute error, and `learn_one(None)` learns a missing value. The catalog
  lists it as `autoregressive`. `benchmarks/compare_forecasters.py` compares
  every forecaster on synthetic series.
- `aberrant.forecast.EnsembleForecaster`: runs several forecasters and
  combines them per lead with weights learned online by ML-Poly on the
  absolute error, with `forgetting` for weights that follow a change. The
  catalog lists it as `ensemble_forecaster`, whose `forecasters` are a list
  of nested forecasters; `ComponentDependency.many` marks such a parameter.
- `aberrant.forecast.EchoStateForecaster`: an echo state network. A fixed
  random reservoir of leaky tanh units, scaled to `spectral_radius`, keeps a
  fading memory of the standardized, optionally differenced series, and a
  linear readout learns online by recursive least squares. Leads beyond 1
  feed the forecasts back into the reservoir. The catalog lists it as
  `echo_state_forecaster`.
- `aberrant.forecast.LagForecaster`: forecasts a series with any regressor
  of its own past: recent values, the same phase of earlier cycles and
  sine and cosine terms of the phase, on an optionally differenced series.
  Leads beyond 1 are forecast recursively. The catalog lists it as
  `lag_forecaster`, with its regressor nested in `regressor`.
- Online regressors, each also usable in `LagForecaster` and
  `ResidualDetector`: `RandomFourierRegressor` (kernel ridge regression by
  random Fourier features and recursive least squares),
  `PassiveAggressiveRegressor` (PA-II), `SGDRegressor` (AdaGrad on the Huber
  loss) and `KNNRegressor` (nearest recent events). They standardize their
  covariates and target over a `warm_up`. The catalog lists them as
  `random_fourier_regressor`, `passive_aggressive_regressor`,
  `sgd_regressor` and `knn_regressor`.
- `aberrant.forecast.HoeffdingTreeRegressor`: an online regression tree
  that splits a leaf once a Hoeffding bound supports it, scoring each split
  against the leaf's own model, with mean, linear or adaptive leaves. Over
  lagged values in `LagForecaster` it is a threshold autoregression.
  `aberrant.forecast.AdaptiveRandomForestRegressor` bags such trees by
  Poisson weights over random covariate subsets and replaces a tree whose
  error ADWIN finds drifting by one grown in the background since a
  warning. The catalog lists them as `hoeffding_tree_regressor` and
  `adaptive_random_forest_regressor`.
- `attribute_one(x)` on `LODA`, `MovingMahalanobisDistance` and
  `HalfSpaceTrees`, alongside `OnlineECOD` and `OnlineCOPOD`: each feature's
  share of the score, without learning. The shares sum to the score minus
  the model's documented baseline. `AttributingModelProtocol` in
  `aberrant.base` recognizes such models.

### Fixed

- `MondrianIsolationForest` keeps the `subspace_size` it was built with.
  Learning used to lower it to the number of features, so `reset()` and
  `clone()` after a narrow stream sampled too few features from a wider one.
- The transform API page documents every transformer again; its entries
  had lost their class names. The pipeline and transformer guides build
  their `OnlineIsolationForest` with a window it accepts, and the custom
  components in the pipeline guide have the `readiness` the protocols require.

- `RLSRegressor.readiness.required` counts the intercept. With
  `fit_intercept=True` it said one event fewer than the model needs.
- `MovingCorrelationCoefficient` scores `0.0` until its window holds two
  pairs. With one, it scored the full correlation of the two-point window,
  always 1.
- `MStream` scores numeric features with `sign(x) * log10(1 + |x|)`. It used
  to reject every value at or below -1, so a standardized stream such as
  `StandardScaler() | MStream()` failed after a few events. Non-negative
  values score as before.
- `ThresholdModel` rejects non-numeric and non-finite features. A NaN
  reading used to score 0, so a broken sensor never raised an alarm.
- `ISCONNA` no longer scores an edge 0 when its combined statistic leaves the
  float range, and no longer raises `OverflowError` for large `alpha`, `beta`
  or `gamma`. Such a score saturates at the largest float, and a zero
  component still gives 0. Scores inside
  the float range are unchanged.
- `SDOStream` now replaces the observer with the lowest
  `observations / (1 - exp(-age / T))`, as in the authors' reference
  implementation. Dividing by the plain age evicted long-lived observers that
  were still popular. On SHUTTLE, HTTP and COVER, prequential ROC-AUC and AP
  stay level or rise (COVER ROC-AUC 0.62 to 0.68).
- `SDOStream` samples observers in proportion to the elapsed event time
  rather than at least one time unit, so results no longer depend on the unit
  of an explicit `time_key` (with `T` in the same unit), and a point at the
  same instant as the last sampled one is not sampled. With implicit arrival
  order the sampling is unchanged.
- `LODA` scores the mean negative log bin probability instead of the
  mean negative log density floored at 0. Features with a narrow range give
  densities above 1, so the floor clipped most scores, and some outliers, to 0;
  on Gaussian data scaled by 0.1 it lowered ROC-AUC from 0.999 to 0.92. The
  bins of a projection share one width, so the new score differs from the
  unclipped density score by a constant per model and ranks events the same
  way, now independently of the feature scale. Score values change, so revisit
  any threshold tuned on the old scale.
- `KSWIN` uses the exact two-sample KS p-value, as the authors'
  implementation does, instead of the asymptotic one. For the default 30
  against 30 samples the asymptotic p-value is too small: on 5,000 samples of
  Gaussian noise it raised 22 false alarms over two seeds, the exact one 15.
  After a drift the most recent `stat_size` samples become the new window, as
  in the paper, instead of clearing it, so the next test comes
  `window_size - stat_size` samples later.
- `RSHash` normalizes bucket occupancy by the faded number of
  learned samples instead of the total count. With fading, occupancy settles
  while the total keeps growing, so every score drifted towards 1 as a stream
  grew: the only point ever seen scored 0.33 after 1,000 samples. Without
  fading (`decay=0`) scores are unchanged. On SHUTTLE, HTTP and COVER,
  prequential ROC-AUC and AP stay level or rise.
- The docstrings of `XStream`, `LODA` and `OnlineIsolationForest`
  state where they differ from their papers or reference implementations:
  XStream's chain aggregation, LODA's sign projection weights and the
  logarithm base of the online isolation forest's depth limit.

### Changed

- The README is rewritten. It opens with the problem a stream poses and a
  figure of seven months of New York taxi counts, in which the five highest
  peaks of the `RollingMatrixProfile` score fall on the five events that the
  Numenta Anomaly Benchmark labels (`docs/scripts/taxi_figure.py`). Its
  quickstart flags Shuttle events with `OnlineIsolationForest` and an
  adaptive `ScoreCalibrator` threshold and prints the outcome, and one
  inventory lists every detector and the components around it. A scope
  section states what a score and a threshold do not promise. The comparison
  table with river and PySAD is gone: PySAD 0.8 ships MIDAS, DAMP and a
  matrix profile, which the table marked as missing, and the migration guide
  no longer claims that neither library has them.
- The README's DAMP figure is redrawn and sits with the detectors for other
  kinds of streams. It shows the eleven heartbeats around the anomalous one
  at a scale where their shapes can be read, above the score of the whole
  recording, in place of the full 30,000-sample trace and an overlay of all
  181 beats.
- `CellNeighborhoodDetector` is about twice as fast, with the same scores
  and less memory: each cell stores its points once, as rows of one array
  that a score measures in batches, and candidate cells are compared as one
  integer array.
- `XStream` scores and learns about 12% faster with the same scores: sketch
  hashes use int32 arithmetic where the sums fit and a mask for power-of-two
  widths, and chain scores come from a precomputed table for small windows.
- Most detectors, forecasters, drift detectors, transformers, calibrators,
  pipelines and evaluators do less work per event, with the same scores.
  Among the larger changes: `vus` sorts scores once and adds each range in
  place, `ForecastEvaluator` matches errors to leads by bisection, `KSWIN`
  compares its windows in one merge, `RollingRobustScaler` and the conformal
  calibrators keep sorted windows, `RLSRegressor` allocates two matrices per
  update instead of nine, `MovingMahalanobisDistance` reuses its
  decomposition while the window is unchanged, and `RHF` computes its root
  statistics once per forest. Dataset streams convert rows in chunks and
  verify checksums while downloading.
- The README's logo and figures switch with GitHub's light or dark theme in
  every browser, including Safari.
- **Breaking:** aberrant requires Python 3.12 or newer and is tested on 3.12
  to 3.14.
- **Breaking:** `ForecasterProtocol.learn_one` takes `None` for a missing
  value, and every forecaster accepts it. `SeasonalNaive` and `HoltWinters`
  advance without a correction, report the spread of the longer lead each
  forecast becomes, and score only forecasts issued after observed values.
  During their warm-up a gap takes the value one cycle earlier (in the first
  cycle the last observed value), and missing values before the first
  observed one do not start the series. A custom forecaster must accept
  `None` too.

- `XStream` keeps the projected points of its two windows while they take
  no more memory than one count-min sketch, and its pickles then store those
  points instead of the sketches, which loading counts again. With the
  defaults a pickle shrinks from about 25 MB to 0.55 MB and writes 30 times
  faster; loading takes about 65 ms longer. Scores do not change.

- **Breaking:** `OnlineECOD.explain_one` and `OnlineCOPOD.explain_one` are
  now `attribute_one`, the name every model that splits its score among
  features uses. `explain_one` stays on `ResidualDetector` and
  `MultivariateRollingMatrixProfile`, which return their own tuples.

- **Breaking:** pickles of models, transformers, forecasters, drift detectors
  and calibrators record the aberrant version that wrote them, and only that
  version restores them. Any other version, and every pickle written before
  2.0, raises the new `IncompatibleStateError` instead of loading state the
  running code may misread. Caches that models used to drop by hand are
  declared once in `_transient`; `MinMaxScaler` no longer upgrades pickles
  written before its `clip` option.

- **Breaking:** the benchmark datasets moved from `aberrant.stream` to
  `aberrant.datasets`, and the core installation depends on NumPy alone:
  tqdm and filelock are gone. `load(Dataset.SHUTTLE)` returns a
  `DatasetStream` that yields `(features, label)` pairs when iterated, can be
  replayed, and gives `arrays()`; labels are integers. Archives are cached in
  `ABERRANT_DATA_DIR`, or `~/.cache/aberrant` when it is unset, instead of
  `~/.aberrant/datasets`. A download is checked against its SHA-256 before it
  is cached and a cached file before it is read, so a corrupt file is never
  parsed; it is moved into place atomically, which makes the cache lock and
  metadata file unnecessary. `load(..., fetch=False)` replaces
  `auto_download=False`. Downloads no longer retry.

- **Breaking:** calibration methods describe their parameters with the same
  `ParameterDescriptor` and `ValueDescriptor` the component catalog derives
  from constructors, now public in `aberrant.base`. `CalibratorSpec.schema()`
  gives the parameters as JSON Schema, with `title`, `description`, `default`
  and `minimum` or `exclusiveMinimum` bounds, in the shape the catalog gives
  components. `ScoreCalibrator` raises `ConfigurationError`, with an issue per
  failure, for an unknown method or an unknown, mistyped or out-of-range
  parameter; integer parameters reject floats such as `8.0`. `CALIBRATORS` is
  read-only, like the component catalogs.

- **Breaking:** every model, transformer, forecaster, regressor and pipeline
  reports `readiness`: a `Readiness(ready, observed, required, unit)` saying
  whether it has learned enough, counted in events, buckets, observers or
  active graphs (`ReadinessUnit`). `BaseModel` and `BaseTransformer` default to
  ready from the first event, and the protocols require the property, so a
  duck-typed component must define it. A model scores `0.0`, a pipeline scores
  `0.0` and a forecaster returns `None` while not ready. `is_ready` is gone;
  read `readiness.ready`.
- **Breaking:** the catalog reads each model's warm-up from a freshly built
  instance's `readiness` instead of recomputing it, so the two cannot drift.
  `ModelCapabilities.warm_up` is that `required` count or `None`, and
  `warm_up_unit` its unit. `model_capabilities(id, params)` replaces
  `ModelSpec.capabilities(params)`. Resolving a `DetectorConfig` now builds the
  model once, so constructor errors surface at resolution.
- **Breaking:** `PrequentialEvaluator` excludes events while the model's
  `readiness` is not ready, for any unit and for pipelines. `warm_up` (default
  `0`) excludes further learned events on top of that. The `readiness` callback
  and `higher_is_more_anomalous` are gone, and metrics always rank higher
  scores as more anomalous.
- **Breaking:** `GraphPipeline.score_one` returns `0.0` until the graph is
  ready instead of raising `GraphNotReadyError`, and the graph reads each
  node's and the model's `readiness` instead of `minimum_updates` and
  `model_minimum_updates`.
- **Breaking:** `OnlineIsolationForest` rejects a `window_size` that cannot hold
  more than `max_leaf_samples / subsample` events. Such a forest never scored.
- **Breaking:** `MStream` starts scoring once learned events span `warm_up`
  buckets, so the first event of the bucket that ends the warm-up scores
  `0.0`. Earlier, an unlearned candidate's own bucket could end it.
- **Breaking:** `MovingZScore` and `MovingMAD` (IDs `moving_zscore` and
  `moving_mad`) replace the ten univariate moving statistics. Each scores
  how far a value lies from the last `window_size` learned values, as
  `|x - mean| / std` or as the modified z-score `|x - median| / (1.4826 * MAD)`,
  and scores `0.0` until `warm_up` values (by default `window_size`) have been
  learned. `MovingZScore` updates in constant time; `MovingMAD` resists a few
  extreme values in its window. On SHUTTLE both reach ROC-AUC 0.98.
- **Breaking:** `MovingCovariance` and `MovingCorrelationCoefficient` always
  score the absolute change; the `abs_diff` parameter is gone.
- **Breaking:** `KNN(k=10, window_size=1000, backend="numpy")` keeps its own
  window of recent events and scores the mean Euclidean distance to the `k`
  nearest of them, `0.0` until the window holds `k` events. The default NumPy
  backend needs no extra; `backend="faiss"` uses an exact FAISS index and needs
  `aberrant[faiss]`. KNN no longer takes a `similarity_engine`.
- **Breaking:** one shared contract for models, transformers, forecasters,
  regressors and drift detectors. Each stores its constructor arguments under
  their own names, `get_params()` returns them, `clone()` builds an untrained
  copy, `reset()` returns the instance to that state, and `repr` shows the
  arguments that differ from their defaults. Models also get `learn_many` and
  `score_many`. Hand-written `reset` and `__repr__` methods are gone, so every
  `reset()` now matches a freshly built component, seeded generators included.
  `Pipeline`, `GraphPipeline` and `ScoreCalibrator` follow the same
  contract; a pipeline clones each stage, and `ScoreCalibrator`'s `repr` no
  longer lists parameters at their defaults. Pickles of a `GraphPipeline`
  carry the version stamp too.
- **Breaking:** one score convention: higher is more anomalous, `0.0` until the
  model has learned enough to judge, and the raw statistic otherwise.
  `OnlineIsolationForest` scores `0.0` instead of `1.0` until it can normalize
  path lengths, and `AnoEdgeL` scores `0.0` before its first learned edge.
- **Breaking:** every constructor takes keyword arguments only, for example
  `HalfSpaceTrees(n_trees=25, height=8)` instead of `HalfSpaceTrees(25, 8)`.
  The wrapped components stay positional in
  `ResidualDetector(model, target=...)` and `ScoreEnsemble(models, ...)`, and
  the method in `ScoreCalibrator(method, alpha=...)`.
- **Breaking:** classes named after their method without a prefix:
  `StreamingLODA` is `LODA`, `StreamingRSHash` is `RSHash`, `XLagDAMP` is
  `DAMP`, `IncrementalOneClassSVMAdaptiveKernel` is `AdaptiveOneClassSVM`,
  `StreamRandomHistogramForest` is `RHF` and `SignedGraphSketchDetector` is
  `StreamSpot`. Their catalog ids follow (`loda`, `rshash`, `damp`,
  `adaptive_one_class_svm`, `rhf`, `streamspot`), and the ids of `AnoEdgeL`, `XStream`, `MStream`
  and `SDOStream` keep the acronym whole: `anoedge_l`, `xstream`, `mstream`,
  `sdostream`.
- **Breaking:** one name per concept across all constructors.
  - Tree count: `n_trees` (was `n_estimators` on `ASDIsolationForest`,
    `MondrianIsolationForest` and `RHF`, `num_trees`
    on `OnlineIsolationForest`).
  - Warm-up: `warm_up`, in the unit the docstring names (was
    `warm_up_samples`, `warmup_samples`, `warm_up_buckets`, `warm_up_slides`,
    `warm_up_graphs`, `warm_up_observers`, `init_sample_size`, `min_samples`
    and `IncrementalPCA`'s `n0`, `ADWIN`'s `grace_period`, `PageHinkley`'s
    `min_instances`, and `warmup` on `CUSUM`, `PrequentialEvaluator` and
    `ForecastEvaluator`). Results follow: `EvaluationResult.warm_up` and
    `n_warm_up`, the exclusion `"warm_up"`, `ForecastResult.warm_up`, and
    `ModelCapabilities.warm_up` and `warm_up_unit`, which the catalog
    manifest lists under `warm_up`. `OnlineAutoencoderEnsemble` has two
    warm-ups, `feature_map_warm_up` and `detector_warm_up` (were
    `feature_map_grace` and `ad_grace`), which also name its phases, and
    `adaptive_after_warm_up` (was `adaptive_after_warmup`).
  - Window length: `window_size`, on `ScoreCalibrator` and `ScoreHistory`
    too (was `window`).
  - Counts: an `n_` prefix, so `AnoEdgeL(n_dense_submatrices=...)` and
    `StreamSpot(n_clusters=...)` (were `num_dense_submatrices` and
    `num_clusters`).
  - Hash rows and counters per row: `n_hashes` and `sketch_width` (was
    `count_min_rows`/`count_min_cols` on `MIDAS` and `ISCONNA`,
    `rows`/`buckets` on `MStream`, `hash_num`/`bins` on `RSHash`,
    `cms_num_hashes`/`cms_width` on `XStream`). `AnoEdgeL` takes `n_hashes`
    planes of `sketch_rows` by `sketch_cols`.
  - Fixed feature order: `features` (was `keys` on `IncrementalPCA`,
    `RandomProjection` and the multivariate `Moving*` models).
  - `RSHash(components_num=...)` is `n_members`, `MondrianIsolationForest`'s
    `lambda_` is `lifetime`, and `SDOStream`'s `k`, `T`, `qv` and
    `x_neighbors` are `max_observers`, `time_scale`, `inactive_quantile` and
    `n_neighbors`.
  - `LODA`, `CellNeighborhoodDetector` and `StreamSpot` no longer take
    `eps`; `DAMP`'s threshold for constant subsequences is `min_std`.
    `StreamSpot` scores `d / (1 + d)` without the
    `1e-9` it added to the denominator.
  - `MovingCovariance`, `MovingCorrelationCoefficient` and
    `MovingMahalanobisDistance` default to `window_size=256`.
- **Breaking:** detector configurations and the catalog manifest use format
  version 2. A version 1 configuration is rejected; rename its ids and
  parameters as listed above and set `"version": 2`.
- **Breaking:** every public class and function has exactly one import path,
  and `aberrant.exceptions` exports only its exceptions.
  - `aberrant.model.iforest` is now `aberrant.model.forest`.
  - The exceptions moved from `aberrant.base` to `aberrant.exceptions`.
  - `Forecast` is imported from `aberrant.forecast` only.
  - `Architecture`, `VanillaAutoencoder` and `VanillaLSTMAutoencoder` load
    from `aberrant.model.deep`; `aberrant.base.Architecture` and
    `aberrant.utils.deep` are gone.
  - `Readiness`, `Select`, `Rename` and `Passthrough` are no longer
    re-exported from `aberrant.compose`; import them from `aberrant.base` and
    `aberrant.transform`.
  - `aberrant.transform.preprocessing`, `aberrant.transform.projection` and
    `aberrant.utils` became private; import from `aberrant.transform`.
- **Breaking:** `ADWIN.update`, `KSWIN.update` and `PageHinkley.update` return
  whether this value completed a drift, the same flag `drift_detected` then
  holds, so a stream loop reads `if detector.update(value):`. They used to
  return the detector for chaining.
- **Breaking:** integer constructor parameters, such as `n_trees`, `window_size`
  or `warm_up`, reject fractions and booleans with `ValueError`.
  `HalfSpaceTrees(n_trees=2.5)` or `LODA(n_bins=True)` used to be
  accepted and truncated or read as 1. Pass an `int` (NumPy integers work too);
  a float such as `25.0`, for example from a JSON config, needs `int(...)`.
- `MissingOptionalDependencyError` subclasses `ImportError`, so
  `except ImportError` catches a missing extra. `KNN(backend="faiss")`
  raises it when FAISS is not installed.
- SciPy is no longer a dependency, which removes about 95 MB from an
  installation and cuts `import aberrant.drift` from about 0.7 s to under
  0.1 s. `KSWIN` computes the exact two-sample KS test itself and the matrix
  profile detectors use NumPy's FFT. KSWIN p-values and statistics are
  bit-identical to SciPy's; matrix profile scores match to the last bit or
  two, depending on how NumPy and SciPy were built. An update of a default `KSWIN` costs
  about 30 µs instead of 320 µs, and it no longer changes the process-wide
  warning filters on each test, which was not thread-safe.
- Models, transformers, drift detectors, forecasters, calibrators and the
  evaluator raise `ValidationError` for every rejected event: a missing,
  extra, non-string, non-numeric or non-finite field, or an out-of-order
  timestamp. `ValidationError` now subclasses `ValueError`, so existing
  `except ValueError` handlers still catch it, and services can catch it alone
  to set bad events aside. Constructor and configuration errors keep raising
  `ValueError` and `ConfigurationError`. `IncrementalPCA` and
  `RandomProjection` raise it instead of `KeyError` for a missing feature.
- Runtime and optional dependencies have no upper version bounds, so
  aberrant no longer blocks an application from upgrading NumPy,
  scikit-learn, PyTorch or FAISS. CI installs the lowest supported
  versions and runs a smoke stream on Python 3.12.
- The `all` extra installs only `eval`, `dl` and `faiss`.
- The package declares its license as the SPDX expression `MIT` (PEP 639).
- `StreamSpot` keeps its graphs in least-recently-seen order,
  so evicting one at `max_graphs` no longer scans every graph. Scores and the
  evicted graphs are unchanged; with the default 4,096 graphs and a new graph
  every other event, an event costs 50 µs instead of 180 µs.
- The `dtaci` calibrator finds where a score falls in the sorted window by
  bisection instead of a linear scan. Thresholds are unchanged; at a window of
  1,000 an update costs 7.5 µs instead of 30 µs.

### Development

- CI runs ruff and mypy once, in a `lint` job, and the `test` matrix over
  Python 3.12 to 3.14 on Linux and Windows runs only the tests.
- The 25 per-model scripts under `examples/models/` gave way to one script
  per model family (`forest.py`, `distance.py`, `sketch.py`, `stat.py`,
  `svm.py`, `deep.py`, `graph.py`, `timeseries.py`, `forecast.py`). They
  evaluate with `PrequentialEvaluator`, so every detector learns every event:
  the old scripts warmed up on label-0 events only, which leaked labels into
  training. A new `examples` CI job runs every script and executes every
  notebook; the notebooks install packages only on Colab, so CI runs them
  against the checkout.
- pytest rejects unknown markers and configuration keys, and an `xfail`
  test that passes fails the run.
- `LocalOutlierFactor` is checked score by score against scikit-learn's
  novelty LOF over a sliding window, for both metrics.
- Integration tests check detection quality with floors instead of PR-AUC
  ranges. Every tabular detector runs from one table on 5,000 SHUTTLE rows
  (387 anomalies instead of about 40), and must keep ROC-AUC and PR-AUC within
  0.02 and 0.05 of the lowest value `main` reached over five seeds, with
  finite, non-constant scores. Upper bounds are gone, so a better detector
  keeps passing. `MovingMedian` left the table: a median moves the same for
  every value above it, so its score cannot rank outliers (ROC-AUC 0.49).
  The kNN and `OnlineAutoencoderEnsemble` cases standardize their inputs:
  on raw shuffled COVER features the ensemble ranked anomalies below chance
  (ROC-AUC 0.31), with a `StandardScaler` in front 0.98.
- A nightly Benchmark workflow runs tests marked `benchmark`: the floors over
  four more seeds, shuffled COVER with a leakage alarm at ROC-AUC 0.999, and
  comparisons with river for `HalfSpaceTrees`, `ADWIN` and `PageHinkley`.
  Pull requests skip them.
- The FAISS CI job runs the kNN quality case, which no job ran before.
- `tests/utils.py` keeps only `DataGenerator.generate_streaming_data`, the one
  helper a test uses, and the `benchmark` dependency group drops
  `pytest-benchmark`, which no test used.
- The unused figure of three scored sensor streams (`docs/img/stream-*.svg`
  and `docs/scripts/stream_figure.py`) is gone; the README shows the DAMP
  discord figure instead.
- `benchmarks/compare_peers.py`, which no longer ran on 2.0, became
  `benchmarks/detectors.py`, an internal benchmark of every catalog detector.
  It reports throughput, per-event latency, pickled state size, the event at
  which a detector becomes ready, ROC-AUC, PR-AUC and a fingerprint of the
  exact scores. `--baseline` compares with an earlier run, and
  `--require-same-scores` fails when a change moved any score. The river and
  PySAD comparisons moved behind `--peers`.
- `benchmarks/detectors.py --against REF` alternates the working tree with a
  git ref over several rounds and calls each case faster, slower or within
  noise from a bootstrap interval of the median speed ratio. `--forbid-slower`
  and `--require-same-scores` turn it into a gate, and `--log` appends the
  verdicts to a tab-separated file. Detectors whose parameters the benchmark
  overrides also run at their defaults, rows flag a stream that never filled
  the detector's window, `--memory` reports what the live model retains, and
  a missing baseline row now fails `--require-same-scores`.
- `benchmarks/detectors.py --against REF --pareto` judges every case on
  speed, p99 latency, pickled state, peak and retained memory, ROC-AUC,
  PR-AUC, readiness and determinism, and passes only when some axis got
  better and none got worse. A trade-off passes only with
  `--accept-tradeoff "reason"`, which the log records. `--against` now runs
  each case on both versions back to back in a fresh pair of workers per
  round, uses a sign-test interval of the median instead of a bootstrap, times
  fast detectors for at least `--min-seconds`, and gives a case whose median
  timing moved as many rounds again, judging it on all of them; `--min-gain`
  defaults to 5%. The table shows both sides' ev/s and the number of rounds,
  and log rows identify uncommitted changes by a hash of their diff.
- `CellNeighborhoodDetector` has an exact score fixture, including window
  eviction, ties on the radius and an explicit time key.

### Removed

- **Breaking:** `aberrant.stream` with `DatasetManager`, `DatasetCacheStore`,
  `CacheEntry`, `CacheMetadata`, `CacheInfo`, `DownloadBackend`,
  `UrlLibDownloadBackend`, `DatasetArtifactValidator`, `NpzStreamer`,
  `BatchStreamer`, `DATASET_REGISTRY`, `get_dataset_info`, `list_available`,
  `list_by_category`, `get_categories`, `list_cached`, `clear_cache`,
  `get_cache_info`, `get_default_manager`, `set_cache_dir` and the progress
  bars. Use `Dataset.X.info`, `DATASETS`, `DatasetStream`, `data_dir()` and
  delete that directory to clear the cache.
- **Breaking:** `CalibratorParameter`, with its editor hints `low`, `high` and
  `step`. Use `CalibratorSpec.parameters` or `CalibratorSpec.schema()`.
- **Breaking:** `conformal_quantile` and `pinball` from `aberrant.calibration`.
  They were helpers of the built-in methods.
- **Breaking:** `ReadinessProtocol`, `WarmupRequirement`, `WarmupUnit`,
  `GraphNotReadyError`, `GraphNode.minimum_updates`,
  `GraphPipeline(model_minimum_updates=...)`, the forecasters' `is_ready`, and
  `resettable` and `higher_is_more_anomalous` in model capabilities. Every
  component resets, and every score is higher when more anomalous.
- **Breaking:** `MovingAverage`, `MovingVariance`, `MovingSkewness`,
  `MovingKurtosis`, `MovingMedian`, `MovingQuantile`,
  `MovingInterquartileRange`, `MovingAverageAbsoluteDeviation`,
  `MovingGeometricAverage` and `MovingHarmonicAverage`, with their catalog
  IDs. They scored the change a value
  would cause in a window statistic, which is not a distance from normal and
  partly negative. Use `MovingZScore` or `MovingMAD`. The catalog's
  `retained_values` warm-up unit went with them.
- **Breaking:** `aberrant.similarity`, `FaissSimilaritySearchEngine`,
  `BaseSimilaritySearchEngine`, the `similarity_engine` catalog kind,
  `SIMILARITY_ENGINE_CATALOG`, `get_similarity_engine_spec`,
  `create_similarity_engine` and the manifest's `similarity_engines` list. The
  KNN backends replace them.
- **Breaking:** `normalize_score` on `AnoEdgeL`, `ISCONNA`, `MIDAS`,
  `StreamSpot` and `RandomCutForest`, and `score_scale` on `RandomCutForest`.
  Map raw scores to a common scale with `aberrant.calibration`.
- **Breaking:** `OnlineIsolationForest.n_jobs`, `learn_batch` and
  `score_batch`. The threads could not run in parallel under the GIL, and the
  batch path learned chunks differently from `learn_one`. Use `learn_many` and
  `score_many`, which match `learn_one` and `score_one` exactly.
- **Breaking:** `AdaptiveOneClassSVM.get_model_info()`. Read its attributes
  directly.
- **Breaking:** `SeasonalResidualDetector` and its catalog ID
  `seasonal_residual_detector`. `ResidualDetector(HoltWinters(season_length=m),
  target="x")` scores the same events identically; in a configuration use the
  `residual_detector` ID with a nested `holt_winters` model.
- **Breaking:** `QuantileThreshold` and its catalog ID `quantile_threshold`.
  Models return scores only, and alarm thresholds come from
  `aberrant.calibration`: `ScoreCalibrator("split", alpha=0.01, window_size=1000)`
  keeps the conformal quantile of a rolling score window, and sixteen other
  methods adapt to drift or extrapolate the tail. Compare each score with `predict(t)` before calling
  `update(t, score)`. The catalog's `score` event kind went with it.
- **Breaking:** `predict_one` and `predict_threshold` on
  `CellNeighborhoodDetector`, `AnoEdgeL`, `StreamSpot` and `LODA`, and
  `predict_one` on `AdaptiveOneClassSVM`. Compare `score_one` with a threshold
  instead, ideally one learned by a `ScoreCalibrator`.
- **Breaking:** `StationaryRegionNeighborDetector` and its catalog ID
  `stationary_region_neighbor_detector`. It scored exactly like
  `CellNeighborhoodDetector`, and `skip_threshold` did nothing. A rebuild
  after the STARE paper and its reference code (balloon kernel density over
  cell kernels, z-scored against the neighbors) stayed near or below chance
  on nine benchmark datasets, so 2.0 ships no STARE. Use
  `CellNeighborhoodDetector`.
- **Breaking:** `CellNeighborhoodDetector`'s `subspace_dim` and `seed`
  parameters. Neither changed a score.
- `ModelNotFittedError`, `TransformationError` and `UnsupportedFeatureError`
  from `aberrant.base`. Nothing raised them.
- The `dev`, `docs`, `security` and `benchmark` extras. They are dependency
  groups now (PEP 735), so contributor tools never reach a library
  installation: `uv sync` installs `dev`, and `uv sync --group docs` adds the
  documentation toolchain.
- `GraphGatedOneClassSVM`. Its node models scored `rho - w·x` on unscaled
  features, which is negative for almost every point, and the score was
  clipped at 0, so it returned 0 for every sample on SHUTTLE and COVER
  (ROC-AUC 0.50). Its child nodes never trained. It followed no published
  method, so there was nothing to correct it towards.
- The weekly OpenSSF Scorecard workflow and the Scorecard badge in the
  README.

## [1.5.0] - 2026-11-10

### Added

- `aberrant.forecast`: online forecasters and regressors for forecast-based
  anomaly detection. A forecaster learns one series with `learn_one(y)` and
  forecasts leads `1..horizon` with `forecast_one()`; a regressor learns a
  target from covariates with `learn_one(x, y)` and predicts it with
  `predict_one(x)` at lead 0. Both return a `Forecast` (in `aberrant.base`,
  with `ForecasterProtocol` and `RegressorProtocol`) holding a point forecast
  and a spread per lead, and optionally quantiles on any level grid. Three
  models: `SeasonalNaive`, additive `HoltWinters` and `RLSRegressor`
  (recursive least squares with forgetting). `ResidualDetector` turns any of
  them into a detector that scores the target against the forecast issued
  `lead` events earlier; around `HoltWinters` it reproduces
  `SeasonalResidualDetector` exactly. `nonconformity` (absolute, scaled, CQR)
  and `interval` connect forecasts to `aberrant.calibration` with the target
  event as the delayed-feedback key.
- `ResidualDetector.forecast_for(x)` returns the forecast an event is scored
  against: the one a forecaster issued `lead` events earlier, or a regressor's
  prediction from the event's covariates. It does not read the target, so the
  expected value and, with `interval`, its band are known before the value
  arrives.
- Forecasters in the catalog. `FORECASTER_CATALOG` and `get_forecaster_spec`
  list `seasonal_naive`, `holt_winters` and `rls_regressor` with their
  constructor schemas, and the manifest has a `forecasters` section. The
  `residual_detector` model takes its forecaster as a nested
  `{"id", "params"}` component, so a forecast-based detector can be built,
  validated and fingerprinted from a `DetectorConfig`. Its capabilities follow
  the nested model: a forecaster takes one feature and warms up for two seasons
  plus `lead - 1` events; a regressor takes the target and its covariates.
- `aberrant.calibration`: online calibration of score streams with delayed
  feedback. `ScoreCalibrator` issues a threshold with `predict(key)` and learns
  each score with `update(key, score)` once it is known, so forecast leads and
  late labels work. Fifteen methods are registered in `CALIBRATORS` with their
  parameters, family and coverage (exchangeable, long run or none): rolling
  split conformal, ACI,
  DtACI, AgACI, quantile tracking, conformal PID, NexCP, ECI, SF-OGD, SAOCP,
  Bayesian belief CP, BOCPD with and without ACI, changepoint-weighted CP and
  discounted Bayes. They are ports of the Timestral Uncertainty Arena's
  methods and reproduce its thresholds on fixtures generated from it.
  A calibrator's `ScoreHistory` keeps the last `max(window, lookback)`
  scores, so its memory and pickled size stay bounded on an endless stream;
  `recent(n)` gives the latest scores and `count` counts every score seen.
- `OnlineECOD` and `OnlineCOPOD` in `aberrant.model.stat`: truly online
  ECOD and COPOD that score each sample against per-feature reference
  distributions before learning it. A bounded t-digest per feature (with an
  optional half-life), an exact sliding window, or an ESOD-style hybrid of
  the two holds the reference; an optional SPOT-style generalized Pareto
  tail keeps scoring values past the observed range; `explain_one` returns
  each feature's contribution. Window scores equal the batch methods, and
  `aggregation="pyod"` reproduces PyOD's ECOD and COPOD exactly.
- The README footer shows the BMWK funding acknowledgement, as in nonconform.
- A weekly OpenSSF Scorecard analysis that publishes its results to
  scorecard.dev and code scanning, and a Scorecard badge in the README.
- A README figure of three sensor streams scored event by event, rendered in
  light and dark variants by the reproducible `docs/scripts/stream_figure.py`.
- `docs/img/social-preview.png` for the repository's social preview card.
- `CITATION.cff`, so GitHub and Zenodo can offer citation metadata.
- Tagged releases now create a GitHub release with the matching changelog
  section and the built distributions attached.
- CI uploads branch coverage to Codecov through OIDC, without a stored token,
  and the README shows a coverage badge. Coverage status checks are
  informational and never block a pull request.
- Three executed example notebooks with Open in Colab badges: a prequential
  quickstart on Shuttle, MIDAS on a graph stream, and quantile-threshold
  alerts with Page-Hinkley drift detection.
- A "Coming from river or PySAD" guide that maps their loops and components to
  aberrant.
- A README figure in which `XLagDAMP` finds the one anomalous heartbeat in a
  noisy 30,000-sample ECG from the UCR Time Series Anomaly Archive, rendered
  by the reproducible `docs/scripts/discord_figure.py`.
- `benchmarks/compare_peers.py` measures score-then-learn throughput and
  ROC-AUC of the hot detectors against river and PySAD with matched parameters.
  It is a manual benchmark and not part of CI, and it needs PySAD 0.7 or later,
  whose `fit_score_partial` scores an event before learning it.

### Changed

- Workflow tokens follow least privilege: write permissions are declared only
  on the jobs that need them, and the GitHub release is created by the PyPI
  publishing job after a successful upload.
- `SECURITY.md` links the private advisory form and states a 90-day
  coordinated disclosure timeline.
- Shortened the README: one-line feature bullets, a production link to
  Aberration and the integration guide at the top, and the integration,
  dataset, related-project and contributing sections left to the docs.
- Rewrote the README opening around real-time stream detection, with a
  dataset-backed quickstart, a comparison with river and PySAD, and links to
  related projects.
- Updated package metadata: a new summary, keywords, development-status,
  audience, topic and typing classifiers, and Python 3.13 and 3.14 support.
- Extended the CI test matrix to CPython 3.13 and 3.14.
- The docs site and issue templates use the lowercase `aberrant` name and the
  "real-time anomaly detection for data streams" tagline.
- `StandardScaler`, `MinMaxScaler` and `RollingRobustScaler` return neutral
  values (`0.0`, or the lower bound of `feature_range` for `MinMaxScaler`)
  before their first learned event instead of raising `ValueError`, so a
  score-before-learn loop can start on the first event. A feature that was
  not seen after learning has started still raises `ValueError`.
- The README quickstart scores each event before learning it; the migration
  guide's aberrant loop uses the same score-then-learn order.
- The README quickstart runs `OnlineIsolationForest` on raw Shuttle features
  instead of two scalers in front of `HalfSpaceTrees`, since its splits do not
  depend on feature scale. The pipeline example notes that its
  `StandardScaler` is there for `IncrementalPCA`.
- Feature validation checks a plain `dict` sample with the committed feature
  names and finite `float` or `numpy.float64` values in one pass. Any other
  sample takes the complete validation path and is accepted or rejected as
  before. Numeric coercion no longer calls NumPy per value. Half-Space Trees
  scores and learns about 45% more events per second.
- `StreamingLODA` finds the bins of all projections with one vectorized
  comparison instead of one `np.searchsorted` call per projection, fixes the
  bin widths when warm-up ends and fits the warm-up histograms in one pass.
  Score sequences are unchanged, and it scores and learns about 45 times more
  events per second. The warm-up histograms are fitted in row batches of at
  most about a million edge comparisons, so large warm-ups with many bins need
  no more memory than before.
- `HalfSpaceTrees` walks its complete trees with flat loops instead of
  recursion, pivots the window masses over one list of all nodes and scores
  from the validated values without building an array. `HSTNode` and `HSTLeaf`
  are slotted dataclasses. Score sequences are unchanged, and it scores and
  learns about 2.5 times more events per second.
- `OnlineIsolationForest.learn_one` and `score_one` route a single row through
  each tree with plain comparisons instead of partitioning a one-row batch at
  every node, and they no longer start worker threads, so `n_jobs` only
  applies to `learn_batch` and `score_batch`. Branches split on a feature
  index instead of a one-hot projection vector, derive their bounding box from
  their subtree when they collapse instead of updating it on every learn and
  unlearn, and the tree depth limit is computed only when a leaf may split.
  Score sequences are unchanged, and the default forest scores and learns
  about 40 times more events per second.
- `LocalOutlierFactor` keeps, for every window point, a sorted list of at
  most `2 * k` nearest window points while learning, so k-distances and the
  neighborhoods of the query's neighbors are read from those lists instead of
  measuring the window again for each of them. Ties keep the order of a full
  sort of the window, and distances are summed in NumPy's order over a
  feature-major window. Score sequences are unchanged, and with the defaults it
  scores and learns about 200 times more events per second. Learning now
  measures the new point against the window.
- `XStream` descends all chains at once with array operations instead of
  walking every chain level by level, reuses the chain paths when it learns
  the point it has just scored, and projects a sample with one weighted
  `np.bincount`. Window swaps exchange the current and reference sketches
  instead of copying them, and counters use the smallest integer type that
  holds a full window, `int16` for the default window of 256. Score sequences
  are unchanged, and with the defaults it scores and learns about 80 times
  more events per second. A sample whose bins overflow still raises
  `OverflowError`, now before any counter changes.
- `StreamRandomHistogramForest` plans an insertion into all trees at once:
  the moments and selected attributes of every branch on the point's path are
  updated together with array operations, and only the node that must be
  rebuilt is folded again, value by value. Leaves keep no moments, since
  inserting into a leaf rebuilds it from its points. Learning the point that
  was just scored applies the insertions that scoring planned instead of
  planning them again; pickles leave that preview out. Score sequences are
  unchanged, and with the defaults it scores and learns about 100 times more
  events per second.
- `RandomCutForest` walks a point down all trees at once: each level samples
  the cuts of every tree with array operations, while every tree still draws
  from its own generator. Scoring walks the query as its insertion would
  instead of inserting it, removing it and copying the generator state, and
  learning the point that was just scored reuses those walks, walking again
  only below the branches that removing the oldest point changed. Boxes are
  kept as the lower corner over the negated upper corner, so one array
  operation merges two, and removals stop updating boxes at the first one
  that stays the same. The trees share each stored point instead of copying
  it, and pickles leave the planned walks out. Score sequences, tree
  structure and generator states are unchanged, and with the defaults it
  scores and learns 4 to 5 times more events per second. Scoring a point
  whose distance to a stored point overflows float64 no longer raises from
  inside the trial insertion, since the walk never splits a leaf.
- `MondrianIsolationForest` inserts a point into all trees at once. Boxes
  nest along a walk, so only the blocks near the leaf that the point lies
  outside sample a split time; one array operation computes their extension
  rates for every tree, and the blocks above a change only count the point and
  grow the bounds it lies beyond. Scoring keeps the walks of every tree, so
  learning the point that was just scored reuses them; pickles leave them out.
  Window rebuilds insert each window point into all trees at once, and a tree
  that fails during a rebuild leaves the trees after it as a tree-by-tree
  rebuild would. Score sequences, tree structure and generator states are
  unchanged, and with the defaults it scores and learns about 5 times more
  events per second. `MondrianLeaf.from_point` now stores float64 bounds for
  any numeric point.
- `IncrementalOneClassSVMAdaptiveKernel` computes the kernels between a point
  and all support vectors, and the distances behind each gamma estimate, with
  array operations instead of one pair at a time. It standardizes with the
  running statistics once per call instead of once per vector, and restacks
  the support vectors only when they change. Score sequences, support vectors,
  gamma and generator states are unchanged, and with the defaults it scores
  and learns about 18 to 20 times more events per second.
- `ASDIsolationForest` scores a point by walking all trees at once over flat
  node arrays, which each retraining fills while it builds the trees. Trees
  are built from one row per feature, so every node takes the minima and
  maxima of all features with two reductions, and draws its split feature
  with `Generator.integers` instead of the equivalent but slower
  `Generator.choice`. Score sequences, trees and generator states are
  unchanged. With the defaults it scores and learns about 2 times more events
  per second, and about 2.5 to 3 times more with PySAD's window of 2,048
  events.
- `StreamingRSHash` hashes a point into all of its tables with integer array
  operations instead of a Python loop over every table and subspace feature,
  and reads and increments its counters with one array operation each.
  Learning a point right after scoring it reuses the buckets that scoring
  computed; pickles leave them out. Score sequences, counts and generator
  states are unchanged, and with the defaults it scores and learns about 9
  times more events per second.
- `ISCONNA` updates the one sketch cell per row that an edge touches as plain
  Python numbers instead of copying the cells into small arrays and masking
  them, and takes the minima and maxima of its scores without NumPy. Score
  sequences and sketches are unchanged, and with the defaults it scores and
  learns about 3.5 to 4 times more events per second.
- `MovingCovariance`, `MovingCorrelationCoefficient` and
  `MovingMahalanobisDistance` read their windows of Python floats into arrays
  with `np.fromiter` instead of `np.asarray` and `np.array`, which first walk
  the whole window to find its shape and type. Scores are unchanged. With a
  window of 1,000 events, `MovingCovariance` scores and learns about 2 times
  more events per second, `MovingMahalanobisDistance` about 1.6 times and
  `MovingCorrelationCoefficient` about 1.1 times.
- `MStream` reads and increments the counts of all numeric and categorical
  features with one array operation each instead of a Python loop, and skips
  the integer check when no feature is categorical. The integer check compares
  the distance to the nearest integer directly instead of calling
  `np.allclose`, with the same threshold. Scores and counts are unchanged, and
  with the defaults it scores and learns about 1.7 times more events per
  second than 1.4.0.
- `RollingMatrixProfile` and `MultivariateRollingMatrixProfile` compute the
  screening convolution with SciPy's real FFTs directly, which gives the bits
  of `scipy.signal.fftconvolve` without its general shape handling, and read
  the stored window statistics into an array with `np.fromiter`. Scores,
  matches and channel distances are unchanged. With a subsequence length of
  32 and the default window, both score and learn about 1.4 times more events
  per second.
- `XLagDAMP` learning the value it just scored reuses the backward search that
  scoring ran from the same history, instead of searching again; pickles
  leave that search out. Scores, the best-so-far score and the history are
  unchanged. With a subsequence length of 32 and the default lag, scoring
  then learning each value runs about 1.9 times more events per second.
- Removed state that was written but never read: an accumulator and a
  counter in `ADWIN`, an attribute `MovingInterquartileRange.score_one` set
  on the model while scoring, and the unused `NumericScalar` alias in
  `aberrant.utils.validation`. Scores and drift decisions are unchanged.
- `QuantileThreshold` keeps its score window sorted as scores arrive instead
  of sorting the whole window on every `learn_one`. Thresholds are identical;
  20,000 updates with a window of 10,000 take 0.04 s instead of 17.9 s.
  Objects pickled by earlier versions cannot be loaded.
- `RandomProjection` validates `n_components` like `IncrementalPCA`: it must
  be a positive integer, so floats and booleans are refused. The error text
  is now "n_components must be positive integer".
- The `PrequentialEvaluator` docstring states that a `learn_filter` refusing
  every unscored event never completes warm-up.

### Removed

- `MondrianTree.learn_one_from_global` and `score_one_from_global`. The
  forest projects all trees at once and nothing in the package called them.
- The unused `LossFunction` alias in `aberrant.utils.deep.loss_func`.

## [1.4.0] - 2026-10-30

### Added

- Reusable `DetectorConfig.resolve()` and `resolve_detector_config()` plans with
  canonical configuration, capabilities, fingerprints and fresh detector builds.
- Immutable `ConfigurationIssue` records on configuration errors, including
  complete nested parameter locations and independent field diagnostics.

### Changed

- Learning transactions are a learner capability shared by transformers and
  terminal models in both linear and graph pipelines.
- Constructor parameter descriptors now share coercion, defaults, schema output
  and error locations. Detector construction and evaluator initialization resolve
  parameters once per component occurrence, without a process-wide cache.

- Require Python 3.11 or newer to use patched filelock releases; continuously
  tested Python versions are now 3.11 and 3.12 on Windows and Linux.

### Fixed

- Require filelock 4.2.4 or newer for dataset cache locking and update the locked
  certifi, msgpack, setuptools, and virtualenv dependencies to patched releases.
- Align Ruff's pre-commit hooks with version 0.17.2 and preserve the existing
  positional constructor APIs when enabling its new lint rules.

## [1.3.0] - 2026-10-16

### Added

- Standalone programmatic `GraphPipeline` for feature branching/merging with
  staged post-update readiness, one update per node, detached branch values,
  transformer rollback through terminal learning, explicit uncertain-state
  failures, and optional detached execution observations.
- Public `Select`, `Rename`, and `Passthrough` transformers and catalog entries;
  catalog output-name resolution; optional component readiness descriptions.
- `MinMaxScaler(clip=False)` preserves extrapolation by default and offers
  explicit clipping for bounded-input applications.

Existing linear `Pipeline` behaviour and `DetectorConfig` version 1 are retained.

### Fixed

- Use the symmetric eigensolver for online PCA covariance updates, avoiding
  complex round-off bases and implicit imaginary-value truncation.

## [1.2.0] - 2026-10-08

### Added

- Package-wide streaming longevity regressions covering bounded retention,
  eviction, lazy infinite inputs, deep optimizer/graph storage, and accelerated
  counter/timestamp aging; documented remaining numeric and retention limits.
- Optional bounded-history modes for `MondrianIsolationForest(window_size=...)`
  and `ADWIN(max_window_size=...)`, preserving default lifetime semantics.

- Core-only `SeasonalResidualDetector` with additive Holt-Winters forecasts,
  causal raw/scaled residual scores and explanations, two-cycle initialization,
  bounded seasonal state, reset/readiness, catalog construction, and a seeded
  fixed-cadence example.
- `RollingRobustScaler` with bounded per-feature median/IQR calibration,
  readiness diagnostics, deviation-preserving zero-IQR fallback, explicit
  freeze/unfreeze controls, transactional pipeline rollback, catalog support,
  and a deterministic comparison of frozen and adaptive calibration.
- `PrequentialEvaluator` with immutable per-event records and cumulative results,
  score-before-learn ordering, explicit warm-up/readiness and label-free learning
  policies, catalog construction/fingerprints, separate model-call timings, and
  optional bounded-window or exact full-stream ranking metrics.

### Changed

- Updated locked fsspec to 2026.6.0 to resolve CVE-2026-104851 reported by
  dependency-audit CI.
- Hardened long-running processing against oversized-batch storage retention,
  non-integer capacities that disable batching, warm-up completion or eviction,
  deep Mondrian/Random Cut tree recursion,
  fixed-width sketch counter wrapping, lossy integer clocks/IDs, and several
  large-time or finite-input numeric failures. Page-Hinkley now updates its mean
  without accumulating an overflowing lifetime sum.

- Unified the bounded radius-neighbor detectors and ISCONNA's preview/learning
  transitions to remove duplicated scoring and state-update logic.
- Built-in pipeline transformers now restore their learned state when a later
  stage rejects an event. Custom transformers can opt into this behavior through
  `TransactionalTransformerProtocol`.
- Simplified FAISS retention around validated vectors and staged index updates;
  its `window` and `keys` diagnostics return owned snapshots.
- Updated all pinned CodeQL steps to 4.38.2 and grouped their Dependabot
  updates to keep action versions aligned.
- Updated the locked urllib3 dependency to 2.8.0 to fix three security
  advisories reported by the dependency audit.
- Added a CI policy check requiring all CodeQL steps to use the same commit.

### Fixed

- Bounded components share strict integer-capacity validation; NumPy integer
  capacities normalize before storage and ADWIN's cross-parameter arithmetic.
- SDOStream rejects timestamps outside its float64 storage range before state
  changes; RSHash preserves mixed integer/float elapsed times without overflow
  or loss of small gaps at large clock values.
- KitNET rejects overflowing training events without partially updating its
  ensemble, feature-map transition, schema, counters, or random generator.
- Shared linear-quantile interpolation across rolling robust scaling and moving
  statistics, preserving narrow-window IQRs and constant subnormal references.
- Geometric and harmonic catalog warm-up now counts retained values, with the
  geometric minimum resolved from `absoluteValues`, so evaluation requires an
  explicit readiness policy instead of admitting warm-up sentinel scores.
- Prequential evaluation rejects complex labels before scoring or learning,
  including NumPy complex scalars that previously lost their imaginary part.
- Prevented RSHash decay underflow from poisoning subsequent learning.
- Kept radius-neighbor cell candidates consistent with distance tolerances.
- Matched autoencoder input tensors to the supplied module's device and dtype.
- Restored cached artifacts when metadata publication fails and closed
  interleaved NPZ streams independently.
- Kept PCA components unchanged if online eigendecomposition fails.

### Development

- Aligned the pre-commit Ruff version with the lockfile and applied its formatting.
- Updated uv to 0.12.18 in GitHub Actions and relaxed the minimum version
  requirement so Dependabot can update the lockfile.
- Updated virtualenv to a patched release for CVE-2026-102925 and included
  development dependencies in the security audit.

## [1.1.0] - 2026-09-25

### Added

- `MultivariateRollingMatrixProfile` exact, causal joint subsequence scores over
  bounded history, with common-match indices, per-channel distance explanations,
  normalized/raw distances, catalog and pipeline integration, and a seeded
  phase-change example. Scalar matrix-profile numerical helpers are shared.
- `RollingMatrixProfile` exact, causal subsequence scores and nearest-match
  indices over bounded history, with normalized/raw Euclidean distances,
  constant-window support, catalog integration, and a streaming example.
- Immutable, machine-readable catalogs for every built-in model, transformer,
  and similarity engine, including parameter schemas, optional dependency
  availability, and configuration-resolved operational capabilities.
- Versioned `DetectorConfig` construction with allowlisted component IDs,
  nested similarity-engine configuration, feature-width validation, and stable
  configuration fingerprints.
- Public `FeatureSchemaGuard` input transformer and typed catalog configuration
  errors.
- Stable `aberrant.similarity.FaissSimilaritySearchEngine` import path.

### Changed

- Updated the pinned build backend to Hatchling 1.32.4 and refreshed GitHub
  Actions dependencies, including aligned CodeQL 4.38.1 steps.

## [1.0.0] - 2026-09-07

### Added

- Documented compatibility policy for the stable public API.
- Release tag/version validation before distribution builds and publication.
- API reference entries for `ModelPipeline` and `TransformerPipeline`, with
  documentation rebuilds triggered by package source changes.
- Public API exports for `aberrant.model.svm`, `aberrant.model.stat`, `aberrant.stream`,
  `aberrant.transform`, and deep lazy exports.
- Regression tests for feature-order stability in `OnlineIsolationForest`.
- Regression tests for `keys=` initialization in multivariate statistical models.
- Optional dependency extras for benchmark tooling.
- Repository standards and CI/security/release workflows.
- `OnlineAutoencoderEnsemble` deep detector with phased warm-up, tests, docs,
  and an example script.
- `MStream` sketch-based streaming detector with `aberrant.model.sketch` public API,
  unit/integration tests, docs, and example script.
- `StreamingLODA` sketch-based detector with `aberrant.model.sketch` public API,
  unit/integration tests, docs, and an example script.
- `SDOStream` bounded-memory observer-based detector in `aberrant.model.distance`
  with unit/integration tests, docs, and example script.
- `MIDAS` graph-stream detector in `aberrant.model.graph` with public export,
  unit/integration tests, docs, and example script.
- `AnoEdgeL` graph-stream detector in `aberrant.model.graph` with public export,
  unit/integration tests, docs, and example script.
- `XLagDAMP` pure-online time-series discord detector based on the original
  authors' X-Lag Amnesic DAMP implementation, with bounded history, reference
  formula tests, synthetic integration coverage, docs, and example script.
- Production hardening CI jobs for base-install smoke and optional-extras smoke.
- Trusted SHA256 checksums for built-in dataset artifacts.
- `py.typed` marker for downstream type-checker support.
- Stateful `FeatureSchema`, `MonotonicClock`, `NumericEventBoundary`, and
  `EdgeEventBoundary` components with explicit preview/commit semantics.
- Typed dataset cache, metadata, download, validation, and stream components.

### Changed

- Mondrian and random-histogram trees now represent leaves and branches separately, with complete bounds and children instead of optional node fields.

- Paper-derived custom variants now have accurate canonical public names:
  `CellNeighborhoodDetector`, `StationaryRegionNeighborDetector`,
  `SignedGraphSketchDetector`, `OnlineAutoencoderEnsemble`,
  `MondrianIsolationForest`, `StreamingRSHash`, and `StreamingLODA`.
- `StreamRandomHistogramForest` now uses `max_depth` exclusively; the historical
  `max_bins` parameter and attribute were removed. Per-node random values are
  generated lazily so memory scales with visited nodes instead of complete-tree
  capacity. Exact seeded score sequences may change under the new derivation.
- `OnlineIsolationForest` now enforces deterministic feature ordering and key-set checks.
- Dataset module version now uses `aberrant.__version__` as single source of truth.
- Documentation was rewritten to match the current public API.
- `aberrant[dev]` now includes `torch` and `scikit-learn` so the full test suite can
  run from the dev environment.
- Integration tests now run by default (no environment-variable gate).
- CI and release workflows now run `mypy aberrant` as a full-package type gate.
- `faiss-cpu` moved from base dependency to optional `aberrant[faiss]`.
- Public import tests are split into base-install and extras-install smoke tests.
- Dataset streaming now defaults to non-interactive mode (no progress bars unless enabled).
- PyTorch architectures now initialize with model-owned generators without
  replacing process-wide RNG state.
- Public package routers now expose concrete static types; optional exports are
  explicit and excluded from wildcard imports.
- MStream and XStream now store initialized algorithm state in single typed
  state objects, and isolation trees use explicit leaf/branch unions.

### Fixed

- Reject PCA configurations with fewer warm-up samples than retained components
  and prevent zero-residual normalization at `tol=0` from corrupting projections.
- Honor negative and zero quantile thresholds when classifying scores. Equality
  now consistently returns `1.0`, including at zero; below nonpositive thresholds
  the output is `0.0`.
- Compute geometric means in the log domain to avoid window-product overflow
  and underflow.
- Stabilize Mahalanobis scoring for singular and ill-conditioned covariance
  matrices so ordinary correlated observations cannot produce negative distances.
- Apply the configured formatter across the package, examples, and tests.

- Isolate the release wheel smoke test from the checkout and verify that imports resolve inside the installation environment.

- Include all non-integration tests in pull-request CI and coverage, including root-level pipeline, validation, dataset, and workflow checks.

- Give transformer and model pipelines distinct runtime capabilities and one canonical stage sequence. `Pipeline(...)` and `|` retain valid execution behavior; use `TransformerPipeline` and `ModelPipeline` in place of generic pipeline annotations.

- Validate entire transformer samples before updating scaler statistics or
  committing projection schemas; failed initialization can be retried.

- Cache only candidate cell neighborhoods in the stationary-region detector;
  recompute exact distances so query order and adjacent-cell updates cannot
  reuse stale neighbor counts.

- Preserve per-tree sampling membership when online isolation forests evict
  observations, preventing negative or drifting tree populations.

- Simplify cell-neighborhood scoring to one bounded index; preserve fractional
  scarcity scores and prevent score-only queries from accumulating cache entries.

- Restored Achlioptas' target-dimension normalization in `RandomProjection`.
- Kept ADWIN variance exact when old buckets are removed.
- Made the FAISS engine return mean L2 distance instead of mean squared L2
  distance, matching its public contract.
- Hardened dataset cache metadata/download publication and limited cache clearing
  to files owned by the dataset manager.
- Rejected non-finite observations before they can poison persistent scaler,
  drift-detector, threshold, projection, or autoencoder state.
- `keys=` initialization path in multivariate statistical detectors.
- Deep tests now skip gracefully when `torch` is unavailable.
- Packaging metadata now correctly declares MIT classifier.
- Dataset cache validation now enforces trusted checksum verification.

### Removed

- Legacy `aberrant.stream.streamer` parquet module.
- `aberrant.model.svm/todo.txt` from distributable package contents.
- Historical model aliases and the `DatasetStreamer` forwarding facade.
- The `aberrant.model.stat.uni` compatibility module; univariate statistics are
  imported from `aberrant.model.stat`.
