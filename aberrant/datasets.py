"""Labelled benchmark datasets, downloaded once and replayed as streams.

Each dataset is a NumPy archive from one fixed release. A download is checked
against the dataset's SHA-256 before it is cached, and a cached file again
before it is read, so a corrupt or tampered file is never parsed. Files are
cached in ``ABERRANT_DATA_DIR``, or ``~/.cache/aberrant`` when that is unset.

`synthetic` generates a labelled stream with known anomalies instead, without
a download.

Labels are for evaluation: an unsupervised model learns from the features
alone.

Examples:
    ```python
    from aberrant.datasets import Dataset

    assert Dataset.SHUTTLE.info.n_features == 9
    ```
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import IO, Literal

import numpy as np

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.rng import Rng
from aberrant._utils.validation import coerce_finite_number, coerce_integer_count

RELEASE_URL = (
    "https://github.com/OliverHennhoefer/nonconform/releases/download/v0.9.17-datasets"
)
"""Where `download` fetches each dataset's archive from."""
Sample = tuple[dict[str, float], int]
"""One event: its features by name and its label, 1 for an anomaly."""


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """What a dataset holds and where it comes from.

    Attributes:
        name: Human-readable name.
        description: What the rows are and which ones are anomalous.
        filename: Archive name in the release, without ``.npz``.
        n_samples: Number of rows.
        n_features: Number of features per row.
        anomaly_rate: Share of rows labelled anomalous.
        source: Where the data originally comes from.
        category: Application domain, such as ``"medical"``.
        sha256: SHA-256 of the archive.
    """

    name: str
    description: str
    filename: str
    n_samples: int
    n_features: int
    anomaly_rate: float
    source: str
    category: str
    sha256: str


class Dataset(StrEnum):
    """The registered datasets; ``Dataset.SHUTTLE.info`` describes one."""

    FRAUD = "fraud"
    SHUTTLE = "shuttle"
    ANNTHYROID = "annthyroid"
    BREAST = "breast"
    HEPATITIS = "hepatitis"
    LYMPHOGRAPHY = "lymphography"
    MAMMOGRAPHY = "mammography"
    THYROID = "thyroid"
    BACKDOOR = "backdoor"
    HTTP = "http"
    SMTP = "smtp"
    IONOSPHERE = "ionosphere"
    CARDIO = "cardio"
    COVER = "cover"
    GLASS = "glass"
    LETTER = "letter"
    MAGIC_GAMMA = "magic_gamma"
    MNIST = "mnist"
    MUSK = "musk"
    OPTDIGITS = "optdigits"
    PAGEBLOCKS = "pageblocks"
    PENDIGITS = "pendigits"
    SATIMAGE2 = "satimage2"
    STAMPS = "stamps"
    DONORS = "donors"

    @property
    def info(self) -> DatasetInfo:
        """What this dataset holds."""
        return DATASETS[self]


DATASETS: Mapping[Dataset, DatasetInfo] = MappingProxyType(
    {
        Dataset.FRAUD: DatasetInfo(
            name="Credit Card Fraud Detection",
            description="European credit card fraud dataset with anonymized features",
            filename="fraud",
            n_samples=284807,
            n_features=30,
            anomaly_rate=0.00173,
            source="Kaggle Credit Card Fraud Dataset",
            category="financial",
            sha256="353b9a156b3f20e0739fafacdff76ef5cad1eeb7323be0ae71d384bf0e2594a6",
        ),
        Dataset.SHUTTLE: DatasetInfo(
            name="Space Shuttle",
            description="NASA space shuttle dataset for anomaly detection",
            filename="shuttle",
            n_samples=58000,
            n_features=9,
            anomaly_rate=0.07,
            source="UCI Machine Learning Repository",
            category="engineering",
            sha256="26900b0f6be45d9ddb7a402c9b2f956ceda42d23a8ca4cf4406b8bc1352823d1",
        ),
        Dataset.ANNTHYROID: DatasetInfo(
            name="Thyroid Disease (ANN)",
            description="Thyroid disease detection dataset for neural networks",
            filename="annthyroid",
            n_samples=7200,
            n_features=21,
            anomaly_rate=0.075,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="e738f7c58a8740d2c4aac4c71ff49ce5e1d1aa16f44178135fc9c09df05fad1b",
        ),
        Dataset.BREAST: DatasetInfo(
            name="Breast Cancer Wisconsin",
            description="Breast cancer diagnostic dataset with cell characteristics",
            filename="breast_w",
            n_samples=569,
            n_features=30,
            anomaly_rate=0.373,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="4f37ce07dbc25ddad8178fdc6d664ab46d2d0000ee28c2787c3c7ff3c03ef9f6",
        ),
        Dataset.HEPATITIS: DatasetInfo(
            name="Hepatitis",
            description="Hepatitis patient data for outcome prediction",
            filename="hepatitis",
            n_samples=155,
            n_features=19,
            anomaly_rate=0.206,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="4a87a2f7d8013e5bfde63294fae61ec7a612322de72f338a7f9491749025ad98",
        ),
        Dataset.LYMPHOGRAPHY: DatasetInfo(
            name="Lymphography",
            description="Lymphatic system diagnosis dataset",
            filename="lymphography",
            n_samples=148,
            n_features=18,
            anomaly_rate=0.041,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="dad977b04f4ea65b78ccd0e9f76b45175bad605165b37e63f3cc177845e67037",
        ),
        Dataset.MAMMOGRAPHY: DatasetInfo(
            name="Mammography",
            description="Mammographic screening for breast cancer detection",
            filename="mammography",
            n_samples=11183,
            n_features=6,
            anomaly_rate=0.023,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="a0308ac9712d78321073b1c2dc98dc37665c0f35c1cc33019416fe8f8d7de7ea",
        ),
        Dataset.THYROID: DatasetInfo(
            name="Thyroid Disease",
            description="Thyroid function diagnosis dataset",
            filename="thyroid",
            n_samples=3772,
            n_features=6,
            anomaly_rate=0.025,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="8de161b3f235b7647bb0b39a836d983ff61d67bf234edac461da2d71e889cb87",
        ),
        Dataset.BACKDOOR: DatasetInfo(
            name="Network Backdoor",
            description="Network intrusion detection - backdoor attacks",
            filename="backdoor",
            n_samples=2329,
            n_features=196,
            anomaly_rate=0.028,
            source="KDD Cup 1999 Network Intrusion",
            category="security",
            sha256="164481cd9688306b0742c25e996c876ba561ee975629b9fdb53f8ee51b1ed911",
        ),
        Dataset.HTTP: DatasetInfo(
            name="HTTP Network Traffic",
            description="HTTP-based network anomaly detection",
            filename="http",
            n_samples=567498,
            n_features=3,
            anomaly_rate=0.004,
            source="KDD Cup 1999 Network Intrusion",
            category="security",
            sha256="9d98710091551587f4740cfc851a6b064fff6319a337c2dc77ee6da4bcc2e02c",
        ),
        Dataset.SMTP: DatasetInfo(
            name="SMTP Email Traffic",
            description="SMTP protocol anomaly detection",
            filename="smtp",
            n_samples=95156,
            n_features=3,
            anomaly_rate=0.0003,
            source="KDD Cup 1999 Network Intrusion",
            category="security",
            sha256="d2569fc9bc12115419e3f5b37d19921e10e6c26e5ad1e61064cfb0fbc402dfdd",
        ),
        Dataset.IONOSPHERE: DatasetInfo(
            name="Ionosphere Radar",
            description="Ionosphere radar signal classification",
            filename="ionosphere",
            n_samples=351,
            n_features=33,
            anomaly_rate=0.359,
            source="UCI Machine Learning Repository",
            category="physics",
            sha256="bca46cb0cfd1bf9ddef6cde5ad2215d54fb0189508d0d4c4eb98e788cad69001",
        ),
        Dataset.CARDIO: DatasetInfo(
            name="Cardiovascular Disease",
            description="Cardiovascular disease dataset with patient vitals",
            filename="cardio",
            n_samples=1831,
            n_features=21,
            anomaly_rate=0.096,
            source="Cardiovascular Disease Dataset",
            category="medical",
            sha256="bc5009bde6930b4d298b594f31b34485a9a17210cff0e8fb00a8c3068b885a2d",
        ),
        Dataset.COVER: DatasetInfo(
            name="Forest Cover Type",
            description="Forest cover type classification (class 4 as anomaly)",
            filename="cover",
            n_samples=286048,
            n_features=10,
            anomaly_rate=0.009,
            source="UCI Machine Learning Repository",
            category="environmental",
            sha256="945a097c3542ae81a551bf1c06dcad78a755d94f84fcaf1d60687e42d1a656df",
        ),
        Dataset.GLASS: DatasetInfo(
            name="Glass Identification",
            description="Glass type identification (float processed as anomaly)",
            filename="glass",
            n_samples=214,
            n_features=9,
            anomaly_rate=0.042,
            source="UCI Machine Learning Repository",
            category="materials",
            sha256="aa7a8db1d475ba01a10488af454bc15220a3d5951b010b03b7020567d8152cdc",
        ),
        Dataset.LETTER: DatasetInfo(
            name="Letter Recognition",
            description="Letter recognition (vowels vs consonants)",
            filename="letter",
            n_samples=1600,
            n_features=32,
            anomaly_rate=0.025,
            source="UCI Machine Learning Repository",
            category="vision",
            sha256="f986d3da80cf1fa2aea83a5ebe73b7d4800e0d4c01fdd1ae074b58d20f10d039",
        ),
        Dataset.MAGIC_GAMMA: DatasetInfo(
            name="MAGIC Gamma Telescope",
            description="Gamma ray detection in telescope data",
            filename="magic_gamma",
            n_samples=19020,
            n_features=10,
            anomaly_rate=0.352,
            source="UCI Machine Learning Repository",
            category="astronomy",
            sha256="0be375984d7af9ea7a63b12206c240840d8b7daa3607021c5fb8756407dd86f1",
        ),
        Dataset.MNIST: DatasetInfo(
            name="MNIST Handwritten Digits",
            description="MNIST digit recognition (digit 0 as normal, others anomalous)",
            filename="mnist",
            n_samples=7603,
            n_features=100,
            anomaly_rate=0.092,
            source="MNIST Database",
            category="vision",
            sha256="be7706272325fdd3592c1be555ae1a82f916a2f8545f4f8cbaa548ab102cc44c",
        ),
        Dataset.MUSK: DatasetInfo(
            name="Musk Molecules",
            description="Musk vs non-musk molecule classification",
            filename="musk",
            n_samples=3062,
            n_features=166,
            anomaly_rate=0.032,
            source="UCI Machine Learning Repository",
            category="chemistry",
            sha256="2ed3f4392197b76a1e59116ff880c7720a4b026cf4842073a53b56fdea265017",
        ),
        Dataset.OPTDIGITS: DatasetInfo(
            name="Optical Digit Recognition",
            description="Optical digit recognition dataset",
            filename="optdigits",
            n_samples=5216,
            n_features=64,
            anomaly_rate=0.029,
            source="UCI Machine Learning Repository",
            category="vision",
            sha256="60de17a375a278ba220a7849727d998aa02b5e2f9fd17732a004bba28de4656e",
        ),
        Dataset.PAGEBLOCKS: DatasetInfo(
            name="Page Layout Analysis",
            description="Document page layout block classification",
            filename="pageBlocks",
            n_samples=5473,
            n_features=10,
            anomaly_rate=0.107,
            source="UCI Machine Learning Repository",
            category="document",
            sha256="10a9b4d5bb5d3b9083caab4c4062f665610eada703c3d927bf7c34b1f2d0d223",
        ),
        Dataset.PENDIGITS: DatasetInfo(
            name="Pen-Based Recognition",
            description="Pen-based handwritten digit recognition",
            filename="pendigits",
            n_samples=6870,
            n_features=16,
            anomaly_rate=0.023,
            source="UCI Machine Learning Repository",
            category="vision",
            sha256="c4936b89dcdad59d303020e492f763a0f54170080d787c77497609acbb9c2d79",
        ),
        Dataset.SATIMAGE2: DatasetInfo(
            name="Satellite Image (Landsat)",
            description="Satellite image classification (red soil as anomaly)",
            filename="satimage2",
            n_samples=5803,
            n_features=36,
            anomaly_rate=0.013,
            source="UCI Machine Learning Repository",
            category="remote_sensing",
            sha256="1b056e357f801b8b20c3f380a30224a3c4088d7ed764ec5a24828dc9b1918d6f",
        ),
        Dataset.STAMPS: DatasetInfo(
            name="Stamp Verification",
            description="Postage stamp verification dataset",
            filename="stamps",
            n_samples=340,
            n_features=9,
            anomaly_rate=0.091,
            source="Postage Stamp Dataset",
            category="verification",
            sha256="99fe739447284f613fa54bf2dccdb51c5120175ce6260adec6dad77576c42509",
        ),
        Dataset.DONORS: DatasetInfo(
            name="Blood Donors",
            description="Blood donation prediction dataset",
            filename="donors",
            n_samples=748,
            n_features=4,
            anomaly_rate=0.239,
            source="UCI Machine Learning Repository",
            category="medical",
            sha256="5824ec854465f2763b4bfe3da1ae9f25ed5433b5c6e265d42e37da4f82a58679",
        ),
    }
)
"""Every dataset's `DatasetInfo`, read-only."""


class _Stream:
    # Preserve the implementation choice, never the extension, in pickles.
    backend: Backend = "auto"

    def __init__(self, backend: Backend) -> None:
        resolve_backend(backend)
        self.backend = backend

    @property
    def active_backend(self) -> Literal["python", "rust"]:
        """Which implementation replays the stream."""
        return "rust" if resolve_backend(self.backend) is not None else "python"


class DatasetStream(_Stream):
    """A labelled NumPy archive, replayed row by row.

    Iterating yields ``(features, label)`` pairs: features named
    ``feature_0``, ``feature_1``, ... and an integer label, 1 for an anomaly.
    Each iteration reads the archive afresh, so a stream can be replayed.

    Args:
        path: An ``.npz`` file with a two-dimensional array ``X`` and a label
            array ``y`` of the same length.
        info: The registered dataset the file holds, if any.
        backend: Select how rows are converted to feature dictionaries.
    """

    def __init__(
        self,
        path: str | Path,
        info: DatasetInfo | None = None,
        *,
        backend: Backend = "auto",
    ) -> None:
        super().__init__(backend)
        self.path = Path(path)
        self.info = info

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """The feature matrix and the label vector."""
        with np.load(self.path) as archive:
            if "X" not in archive or "y" not in archive:
                raise ValueError(f"{self.path} must hold arrays X and y")
            features, labels = archive["X"], archive["y"]
        if features.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"{self.path} must hold a 2-D X and a 1-D y")
        if len(features) != len(labels):
            raise ValueError(
                f"{self.path} holds {len(features)} rows but {len(labels)} labels"
            )
        return features, labels

    def __iter__(self) -> Iterator[Sample]:
        return _samples(*self.arrays(), self.backend)

    def __len__(self) -> int:
        return len(self.arrays()[1])

    def __repr__(self) -> str:
        return f"DatasetStream({str(self.path)!r})"


_SAMPLE_CHUNK_SIZE = 1024


def _samples(
    features: np.ndarray, labels: np.ndarray, backend: Backend
) -> Iterator[Sample]:
    rust = resolve_backend(backend)
    names = [f"feature_{index}" for index in range(features.shape[1])]
    n_rows = len(features)
    for start in range(0, n_rows, _SAMPLE_CHUNK_SIZE):
        stop = start + _SAMPLE_CHUNK_SIZE
        # NumPy preserves the scalar type and handles strides and byte order.
        rows = features[start:stop].tolist()
        targets = labels[start:stop].tolist()
        if rust is not None and type(features) is np.ndarray and features.ndim == 2:
            yield from zip(rust.SampleRows(names, rows), map(int, targets), strict=True)
        else:
            for row, label in zip(rows, targets, strict=True):
                yield dict(zip(names, row, strict=True)), int(label)


Anomaly = Literal["spike", "level_shift", "variance", "flatline", "decoupling"]
"""A kind of anomaly `synthetic` can inject."""
_ANOMALIES: tuple[Anomaly, ...] = (
    "spike",
    "level_shift",
    "variance",
    "flatline",
    "decoupling",
)


@dataclass(frozen=True, slots=True)
class InjectedAnomaly:
    """One anomaly of a synthetic stream.

    Attributes:
        kind: What was injected, one of `Anomaly`.
        feature: The feature it changed.
        start: Its first event.
        stop: The event after its last one.
    """

    kind: Anomaly
    feature: str
    start: int
    stop: int


class SyntheticStream(_Stream):
    """A generated labelled stream, replayed row by row like `DatasetStream`.

    Attributes:
        anomalies: Every injected anomaly, in order.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        anomalies: tuple[InjectedAnomaly, ...],
        *,
        backend: Backend = "auto",
    ) -> None:
        super().__init__(backend)
        self._features = features
        self._labels = labels
        self.anomalies = anomalies

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Copies of the feature matrix and the label vector."""
        return self._features.copy(), self._labels.copy()

    def __iter__(self) -> Iterator[Sample]:
        return _samples(self._features, self._labels, self.backend)

    def __len__(self) -> int:
        return len(self._labels)

    def __repr__(self) -> str:
        return (
            f"SyntheticStream(n_samples={len(self)}, "
            f"n_features={self._features.shape[1]}, "
            f"n_anomalies={len(self.anomalies)})"
        )


def synthetic(
    *,
    n_samples: int = 5000,
    n_features: int = 3,
    anomalies: Sequence[Anomaly] = _ANOMALIES,
    n_anomalies: int = 10,
    length: int = 20,
    clean_prefix: int | None = None,
    season_length: int | None = 100,
    noise: float = 0.1,
    seed: int = 0,
    backend: Backend = "auto",
) -> SyntheticStream:
    """Generate a labelled stream with known anomalies, without a download.

    Every feature follows one shared signal, a seasonal cycle plus a slow
    random walk, with its own offset, weight and noise, so the features are
    correlated. After ``clean_prefix`` normal events, ``n_anomalies``
    anomalies follow at random places that never overlap, taking the kinds
    in ``anomalies`` in turn, each on one random feature:

    - ``"spike"``: one event six standard deviations off.
    - ``"level_shift"``: ``length`` events shifted by three deviations.
    - ``"variance"``: ``length`` events with three times the spread.
    - ``"flatline"``: ``length`` events stuck at one value, like a frozen
      sensor.
    - ``"decoupling"``: ``length`` events that follow the shared signal in
      the opposite direction, so each value looks normal on its own but the
      relationship between the features breaks. Needs two features.

    Every event of an anomaly is labelled 1. The same arguments always give
    the same stream.

    Args:
        n_samples: Events in the stream.
        n_features: Features per event, named ``feature_0``, ``feature_1``, ...
        anomalies: The kinds to inject, used in turn.
        n_anomalies: Anomalies to inject.
        length: Events per anomaly, except a spike.
        clean_prefix: Normal events before the first anomaly, for warm-up;
            ``None`` takes a fifth of the stream.
        season_length: Events per cycle of the shared signal, or ``None``
            for none.
        noise: Standard deviation of each feature's own noise.
        seed: Seed of the generator.
        backend: Choose `python`, `rust` or `auto` for the random stream,
            mean-reverting walk and replay.
    """
    n_samples = coerce_integer_count(n_samples, label="n_samples")
    n_features = coerce_integer_count(n_features, label="n_features")
    n_anomalies = coerce_integer_count(n_anomalies, label="n_anomalies", minimum=0)
    length = coerce_integer_count(length, label="length")
    prefix = (
        n_samples // 5
        if clean_prefix is None
        else coerce_integer_count(clean_prefix, label="clean_prefix", minimum=0)
    )
    noise = coerce_finite_number(noise, label="noise")
    if noise < 0:
        raise ValueError("noise must be at least 0")
    kinds = _kinds(anomalies, n_features)
    slot = (n_samples - prefix) // n_anomalies if n_anomalies else n_samples
    if prefix > n_samples or slot < length:
        raise ValueError(
            "n_samples leaves too little room after clean_prefix for "
            "n_anomalies anomalies of this length"
        )

    rng = Rng(seed, backend=backend)
    shared = _shared_signal(rng, n_samples, season_length)
    offsets = rng.uniform(-1.0, 1.0, n_features)
    weights = rng.uniform(0.5, 1.5, n_features) * rng.choice([-1.0, 1.0], n_features)
    own = rng.normal(0.0, noise, (n_samples, n_features))
    features = np.outer(shared, weights)
    features += offsets
    features += own
    scale = np.maximum(features[: prefix or n_samples].std(axis=0), 1e-12)
    labels = np.zeros(n_samples, dtype=np.int64)

    injected = []
    for index in range(n_anomalies):
        kind = kinds[index % len(kinds)]
        column = int(rng.integers(n_features))
        size = 1 if kind == "spike" else length
        start = prefix + index * slot + int(rng.integers(slot - size + 1))
        stop = start + size
        window = features[start:stop, column]
        if kind == "decoupling":
            following = offsets[column] - shared[start:stop] * weights[column]
            window[:] = following + own[start:stop, column]
        else:
            _distort(window, kind, scale[column], rng)
        labels[start:stop] = 1
        injected.append(InjectedAnomaly(kind, f"feature_{column}", start, stop))
    return SyntheticStream(features, labels, tuple(injected), backend=backend)


def _kinds(anomalies: Sequence[Anomaly], n_features: int) -> tuple[Anomaly, ...]:
    if isinstance(anomalies, str) or not anomalies:
        raise ValueError("anomalies must be a non-empty sequence of kinds")
    kinds = tuple(anomalies)
    if any(kind not in _ANOMALIES for kind in kinds) or len(set(kinds)) != len(kinds):
        raise ValueError(f"anomalies must be distinct ones of {', '.join(_ANOMALIES)}")
    if "decoupling" in kinds and n_features < 2:
        raise ValueError("decoupling anomalies need at least two features")
    return kinds


def _shared_signal(rng: Rng, n_samples: int, season_length: int | None) -> np.ndarray:
    """A slow mean-reverting random walk, plus a seasonal cycle if asked."""
    walk: np.ndarray = rng.normal(0.0, 0.05, n_samples)
    rust = resolve_backend(rng.backend)
    if rust is not None:
        rust.synthetic_walk(walk)
    else:
        level = 0.0
        for index, step in enumerate(walk):
            level = 0.98 * level + step
            walk[index] = level
    if season_length is None:
        return walk
    season = coerce_integer_count(season_length, label="season_length")
    walk += np.sin(2 * np.pi * np.arange(n_samples) / season)
    return walk


def _distort(window: np.ndarray, kind: Anomaly, scale: float, rng: Rng) -> None:
    sign = float(rng.choice([-1.0, 1.0]))
    if kind == "spike":
        window += sign * 6 * scale
    elif kind == "level_shift":
        window += sign * 3 * scale
    elif kind == "variance":
        window += rng.normal(0.0, 3 * scale, len(window))
    else:
        window[:] = window[0]


def data_dir() -> Path:
    """Where datasets are cached: ``ABERRANT_DATA_DIR`` or ``~/.cache/aberrant``."""
    configured = os.environ.get("ABERRANT_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "aberrant"


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _is_verified(path: Path, info: DatasetInfo) -> bool:
    return path.is_file() and hmac.compare_digest(_sha256(path), info.sha256)


def _open_url(url: str) -> IO[bytes]:
    response: IO[bytes] = urllib.request.urlopen(url, timeout=60)
    return response


def _cached_path(dataset: Dataset) -> Path:
    return data_dir() / f"{dataset.info.filename}.npz"


def download(dataset: Dataset | str, *, force: bool = False) -> Path:
    """Cache a dataset unless a verified copy is cached, and return its path.

    The archive is written to a temporary file next to the cache and moved
    into place only once its SHA-256 matches, so concurrent downloads and
    interrupted ones never leave a partial file under the dataset's name.

    Raises:
        ValueError: The downloaded archive does not match its SHA-256.
        OSError: The download failed.
    """
    dataset = Dataset(dataset)
    path = _cached_path(dataset)
    if not force and _is_verified(path, dataset.info):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.part")
    try:
        digest = hashlib.sha256()
        with (
            temporary.open("xb") as file,
            _open_url(f"{RELEASE_URL}/{path.name}") as response,
        ):
            while chunk := response.read(1 << 20):
                file.write(chunk)
                digest.update(chunk)
        if not hmac.compare_digest(digest.hexdigest(), dataset.info.sha256):
            raise ValueError(
                f"The download of {dataset.value} does not match its SHA-256; "
                "nothing was cached. Try again, or report it if it persists."
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load(
    dataset: Dataset | str, *, fetch: bool = True, backend: Backend = "auto"
) -> DatasetStream:
    """A verified registered dataset as a replayable stream.

    Args:
        dataset: The dataset, or its value such as ``"shuttle"``.
        fetch: Download the dataset when no verified copy is cached.
        backend: Select how rows are converted to feature dictionaries.

    Raises:
        FileNotFoundError: ``fetch`` is false and no verified copy is cached.
    """
    resolve_backend(backend)
    dataset = Dataset(dataset)
    path = _cached_path(dataset)
    if not _is_verified(path, dataset.info):
        if not fetch:
            raise FileNotFoundError(
                f"{dataset.value} is not cached in {path.parent}; "
                f"call download({dataset.value!r}) or load it with fetch=True"
            )
        download(dataset, force=True)
    return DatasetStream(path, dataset.info, backend=backend)


__all__ = [
    "DATASETS",
    "RELEASE_URL",
    "Anomaly",
    "Dataset",
    "DatasetInfo",
    "DatasetStream",
    "InjectedAnomaly",
    "Sample",
    "SyntheticStream",
    "data_dir",
    "download",
    "load",
    "synthetic",
]
