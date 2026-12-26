"""Compare Python and Rust work outside the per-event detector harness.

Run with ``uv run --extra rust python benchmarks/kernels.py``. Each pair
starts with identical independent state. Check results and RNG positions
before and after timing. Report median timings and median paired speedups.
"""

from __future__ import annotations

import argparse
import statistics
import timeit
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from aberrant._utils.backend import Backend
from aberrant._utils.rng import Rng
from aberrant.model import NullModel


@dataclass
class Work:
    """One repeatable operation and any stream whose state it consumes."""

    run: Callable[[], Any]
    rng: Rng | None = None

    def check(self, other: Work) -> None:
        np.testing.assert_array_equal(self.run(), other.run(), strict=True)
        if self.rng is not None:
            assert other.rng is not None
            if self.rng.state != other.rng.state:
                raise ValueError("the generator positions differ")


def cases(backend: Backend, size: int) -> Iterator[tuple[str, Work]]:
    """Each operation has its own stream, including when filtered by name."""
    events: list[dict[str, float]] = [{}] * size
    null = NullModel(backend=backend)
    yield "null.score_many", Work(lambda: null.score_many(events))
    draws: dict[str, Callable[[Rng], Any]] = {
        "rng.raw": lambda rng: rng.raw(size),
        "rng.random": lambda rng: rng.random(size),
        "rng.uniform": lambda rng: rng.uniform(-5.0, 7.0, size),
        "rng.integers": lambda rng: rng.integers(0, 1000, size),
        # These spans reject about half and a quarter of the words, respectively.
        "rng.integers.wide": lambda rng: rng.integers(
            2**63 + 1, size=size, dtype=np.uint64
        ),
        "rng.choice": lambda rng: rng.choice(10 * size, size, replace=False),
        "rng.choice.wide": lambda rng: rng.choice(2**62 + 2**50, size, replace=False),
        "rng.standard_normal.scalar": lambda rng: rng.standard_normal(),
        "rng.normal.scalar": lambda rng: rng.normal(1.5, 0.75),
        "rng.normal": lambda rng: rng.normal(size=size),
        "rng.exponential": lambda rng: rng.standard_exponential(size),
        "rng.poisson": lambda rng: rng.poisson(1.0, size),
    }
    for name, draw in draws.items():
        rng = Rng(42, backend=backend)
        yield name, Work(lambda draw=draw, rng=rng: draw(rng), rng)


def compare(
    python: Work, rust: Work, rounds: int, seconds: float
) -> tuple[float, float, float]:
    """Alternate order, using the same number of calls on both sides."""
    python.check(rust)
    timers = [timeit.Timer(item.run) for item in (python, rust)]
    calls = 1
    while min(timer.timeit(calls) for timer in timers) < seconds / 8:
        calls *= 2
    calls *= 8
    times: list[list[float]] = [[], []]
    for index in range(rounds):
        for side in (index % 2, 1 - index % 2):
            times[side].append(timers[side].timeit(calls) / calls)
    python.check(rust)
    ratios = [a / b for a, b in zip(*times, strict=True)]
    return (
        statistics.median(times[0]),
        statistics.median(times[1]),
        statistics.median(ratios),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024, help="values per call")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--min-seconds", type=float, default=0.02)
    args = parser.parse_args()
    if args.rounds < 1 or args.size < 1 or not 0 < args.min_seconds < float("inf"):
        parser.error("rounds, size and min-seconds must be positive and finite")
    print(f"{args.rounds} paired rounds, {args.size} values per array call")
    print("| Operation | Python µs | Rust µs | Speedup |")
    print("| --- | ---: | ---: | ---: |")
    pairs = zip(cases("python", args.size), cases("rust", args.size), strict=True)
    for (name, py), (other, rs) in pairs:
        assert name == other
        left, right, speedup = compare(py, rs, args.rounds, args.min_seconds)
        print(f"| {name} | {left * 1e6:.2f} | {right * 1e6:.2f} | {speedup:.2f}× |")


if __name__ == "__main__":
    main()
