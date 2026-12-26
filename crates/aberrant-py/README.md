# aberrant-rs

The optional Rust backend of [aberrant](https://github.com/OliverHennhoefer/aberrant),
a library for online anomaly detection.

Install it through aberrant's extra:

```bash
pip install "aberrant[rust]"
```

aberrant stays pure Python and uses this module when it is installed in the
same version. All 36 catalog anomaly detectors (forest, distance including
`KNN`, sketch, graph, statistical, adaptive SVM, time series, reconstruction,
residual, ensemble, and baseline models), all 20 built-in transformers, all 14
forecasters and online regressors, all 4 drift detectors (`ADWIN`, `CUSUM`,
`KSWIN`, and `PageHinkley`), `ScoreCalibrator` and `ScoreHistory`, and
`PrequentialEvaluator`, `vus`, and `ForecastEvaluator` default to
`backend="auto"` and accelerate in Rust when this package is installed. Both
backends preserve the random stream and state transitions; floating-point
scores and attribution values can differ by rounding. Components using
`backend="auto"` can resume from pickles with or without this package. Explicit
`backend="rust"` requires the matching package when creating or restoring a
component.
