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
`LocalOutlierFactor`, and `SDOStream`), and all sketch detectors (`LODA`,
`MStream`, and `RSHash`) then run in Rust and reproduce their Python models
(bit for bit on arithmetic scores, and up to last-bit `log`/`pow` rounding
otherwise). Nothing else changes: the models keep their API, and their
pickles load with or without this package.
