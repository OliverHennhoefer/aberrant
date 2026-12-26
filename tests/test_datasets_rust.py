"""Dataset generation and replay on either installation."""

import pickle

import numpy as np
import pytest

from aberrant import datasets
from aberrant._utils import backend


@pytest.mark.parametrize("seed", [0, 42, 2**64 - 1])
@pytest.mark.parametrize("season", [None, 1, 29])
@pytest.mark.parametrize("width", [2, 9, 65])
def test_synthetic_streams_match_bitwise(seed, season, width):
    pytest.importorskip("aberrant_rs")

    def make(impl):
        return datasets.synthetic(
            seed=seed,
            n_samples=2051,
            n_features=width,
            n_anomalies=17,
            length=3,
            season_length=season,
            backend=impl,
        )

    reference = make("python")
    stream = make("rust")
    assert stream.active_backend == "rust"
    assert reference.active_backend == "python"
    assert stream.anomalies == reference.anomalies
    for actual, expected in zip(stream.arrays(), reference.arrays(), strict=True):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    for (x, y), (ref, label) in zip(stream, reference, strict=True):
        assert list(x.items()) == list(ref.items())
        assert y == label


@pytest.mark.parametrize("dtype", ["float64", ">f8", "float32", "int16", "uint64", "?"])
@pytest.mark.parametrize("shape", [(2052, 9), (3, 0), (0, 7)])
def test_archives_keep_types_and_feature_order(tmp_path, dtype, shape):
    pytest.importorskip("aberrant_rs")
    path = tmp_path / "test.npz"
    rows, cols = shape
    features = np.arange(rows * cols).reshape((cols, rows)).T.astype(dtype)
    if features.dtype.kind == "f" and features.size:
        features[0, 0] = -0.0
    np.savez(path, X=features, y=np.arange(rows) % 2)
    reference = datasets.DatasetStream(path, backend="python")
    stream = datasets.DatasetStream(path, backend="rust")
    assert stream.active_backend == "rust"
    assert len(stream) == len(reference) == rows
    for row, expected in zip(stream, reference, strict=True):
        assert pickle.dumps(row) == pickle.dumps(expected)
    if rows:
        first, _ = next(iter(stream))
        first["a"] = 0
        assert "a" not in next(iter(stream))[0]


def test_python_does_not_probe_rust(monkeypatch, tmp_path):
    def unexpected():
        raise AssertionError("Python looked for the extension")

    monkeypatch.setattr(backend, "rust_module", unexpected)
    stream = datasets.synthetic(seed=7, backend="python")
    assert stream.active_backend == "python"
    first = next(iter(stream))
    path = tmp_path / "events.npz"
    features, labels = stream.arrays()
    np.savez(path, X=features, y=labels)
    assert next(iter(datasets.DatasetStream(path, backend="python"))) == first


def test_replay_survives_backend_changes(tmp_path, monkeypatch):
    pytest.importorskip("aberrant_rs")
    generated = datasets.synthetic(seed=35)
    path = tmp_path / "events.npz"
    features, labels = generated.arrays()
    np.savez(path, X=features, y=labels)
    archive = datasets.DatasetStream(path)
    monkeypatch.setattr(datasets, "_cached_path", lambda d: path)
    monkeypatch.setattr(datasets, "_is_verified", lambda path, info: True)
    assert datasets.load("shuttle", backend="rust").active_backend == "rust"
    assert datasets.load("shuttle", backend="python").active_backend == "python"
    for stream in (generated, archive):
        with monkeypatch.context() as patch:
            patch.setattr(backend, "rust_module", lambda: None)
            restored = pickle.loads(pickle.dumps(stream))
            assert restored.active_backend == "python"
            reference = list(restored)
        assert restored.active_backend == "rust"
        assert list(restored) == reference


def test_backend_is_validated_before_any_download(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    monkeypatch.setattr(
        datasets, "_cached_path", lambda d: pytest.fail("accessed cache")
    )
    for make in (
        lambda b: datasets.load("shuttle", backend=b),
        lambda b: datasets.synthetic(backend=b),
        lambda b: datasets.DatasetStream(tmp_path, backend=b),
    ):
        with pytest.raises(ValueError, match="backend"):
            make("invalid")
        with pytest.raises(ImportError, match="aberrant-rs"):
            make("rust")


def test_native_replay_only_converts_requested_rows():
    rs = pytest.importorskip("aberrant_rs")
    rows = rs.SampleRows(["feature_0"], [[1], []])
    assert next(rows) == {"feature_0": 1}
    with pytest.raises(ValueError):
        next(rows)
    with pytest.raises(ValueError):
        rs.synthetic_walk(np.ones((4, 1)))
    data = np.ones(4)
    data.flags.writeable = False
    with pytest.raises(ValueError):
        rs.synthetic_walk(data)
