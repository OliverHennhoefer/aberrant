# aberrant-rs

The optional Rust backend of [aberrant](https://github.com/OliverHennhoefer/aberrant),
a library for online anomaly detection.

Install it through aberrant's extra:

```bash
pip install "aberrant[rust]"
```

aberrant stays pure Python and uses this module when it is installed in the
same version. Models with a Rust backend, such as `RandomCutForest`, then run
in Rust and return the same scores, bit for bit, as their Python
implementation. Nothing else changes: the models keep their API, and their
pickles load with or without this package.
