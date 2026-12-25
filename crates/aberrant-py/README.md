# aberrant-rs

The optional Rust backend of [aberrant](https://github.com/OliverHennhoefer/aberrant),
a library for online anomaly detection.

Install it through aberrant's extra:

```bash
pip install "aberrant[rust]"
```

aberrant stays pure Python and uses this module when it is installed in the
same version. All forest detectors (`ASDIsolationForest`, `HalfSpaceTrees`,
`MondrianIsolationForest`, `OnlineIsolationForest`, `RHF`, `RandomCutForest`,
and `XStream`), the non-FAISS distance detectors (`CellNeighborhoodDetector`,
`LocalOutlierFactor`, and `SDOStream`), the sketch detectors (`LODA`,
`MStream`, and `RSHash`), and the graph detectors (`AnoEdgeL`, `ISCONNA`,
`MIDAS`, and `StreamSpot`) then run in Rust. Both backends preserve the random
stream and state transitions. Floating-point scores and attribution values
can differ by rounding. Models using the default `backend="auto"` can resume from
pickles with or without this package. Explicit `backend="rust"` requires
the matching package when creating or restoring a model.
