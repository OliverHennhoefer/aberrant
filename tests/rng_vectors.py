"""Write known-answer vectors of aberrant's random stream.

The vectors come from the scalar reference in ``tests/rng_reference.py`` and
are stored in ``tests/data/rng_vectors.json``, where any implementation of
the stream (the Rust port in ``crates/aberrant-core``, for one) can check
itself against them.
Doubles are stored as the integers of their IEEE 754 bits, so no decimal
parsing is involved. ``tests/test_rng.py`` checks that the file is current.

Run ``python tests/rng_vectors.py`` to rewrite the file.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

if __package__:
    from tests.rng_reference import Reference
else:  # run as a script
    from rng_reference import Reference

PATH = Path(__file__).parent / "data" / "rng_vectors.json"
KEYS = [[0], [1], [42], [2**64 - 1], [7, 0], [7, 1], [7, 1, 2**63]]
SPANS = [1, 2, 3, 10, 1000, 2**32, 2**63 + 1, 2**64 - 1, 2**64]
POISSON = [0.0, 0.5, 6.0, 37.5, 1234.5]


def _bits(value: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", value))[0])


def vectors() -> dict[str, Any]:
    """Return the vectors as JSON-ready data."""
    streams = []
    for key in KEYS:
        ref = Reference(tuple(key))
        streams.append(
            {
                "key": key,
                "state": ref.state,
                "increment": ref.increment,
                "raw": [ref.next() for _ in range(8)],
                "random_bits": [_bits(ref.random()) for _ in range(8)],
            }
        )
    bounded = []
    for span in SPANS:
        ref = Reference((3, span % 2**64))
        bounded.append(
            {
                "key": [3, span % 2**64],
                "span": span,
                "values": [ref.bounded(span) for _ in range(16)],
                "state_after": ref.state,
            }
        )
    samples = []
    for n, size in [(1, 1), (10, 10), (1000, 12), (2**40, 8)]:
        ref = Reference((11, n))
        samples.append(
            {"key": [11, n], "n": n, "size": size, "values": ref.sample(n, size)}
        )
    p = [0.1, 0.0, 0.5, 0.4, 0.0]
    ref = Reference((13,))
    weighted = {"key": [13], "p": p, "values": [ref.weighted(p) for _ in range(16)]}
    poisson = []
    for lam in POISSON:
        ref = Reference((17,))
        poisson.append(
            {
                "key": [17],
                "lam": lam,
                "values": [ref.poisson(lam) for _ in range(16)],
                "state_after": ref.state,
            }
        )
    ref = Reference((19,))
    normal = [_bits(ref.standard_normal()) for _ in range(8)]
    exponential = [_bits(ref.standard_exponential()) for _ in range(8)]
    return {
        "description": (
            "Known answers of aberrant's random stream; see aberrant/_utils/rng.py. "
            "Doubles are IEEE 754 bit patterns. normal_bits and exponential_bits "
            "may differ in the last place between math libraries."
        ),
        "streams": streams,
        "bounded": bounded,
        "sample_without_replacement": samples,
        "weighted": weighted,
        "poisson": poisson,
        "normal": {"key": [19], "normal_bits": normal, "exponential_bits": exponential},
    }


if __name__ == "__main__":
    PATH.write_text(json.dumps(vectors(), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {PATH}")
