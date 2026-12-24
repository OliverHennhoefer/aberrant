"""A literal, scalar transcription of the stream specification in ``rng.py``.

It uses only Python integers and the ``math`` module, one draw at a time, so
it reads like the specification and shares no code with the vectorized
:class:`aberrant._utils.rng.Rng`. The tests check the two against each other,
and ``python tests/rng_vectors.py`` writes vectors from it that other
implementations of the stream can be checked against.
"""

from __future__ import annotations

import math

MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
GOLDEN = 0x9E3779B97F4A7C15
DOMAIN = 0x6162657272616E74
MULTIPLIER = 0xDA942042E4DD58B5


def mix(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


class Reference:
    def __init__(self, key: tuple[int, ...]) -> None:
        h = mix(DOMAIN ^ len(key))
        for word in key:
            h = mix(h ^ mix((word + GOLDEN) & MASK64))
        o = [mix((h + i * GOLDEN) & MASK64) for i in range(1, 5)]
        self.state = (o[0] << 64) | o[1]
        self.increment = ((o[2] << 64) | o[3]) | 1

    def next(self) -> int:
        hi = self.state >> 64
        lo = (self.state & MASK64) | 1
        hi ^= hi >> 32
        hi = (hi * MULTIPLIER) & MASK64
        hi ^= hi >> 48
        hi = (hi * lo) & MASK64
        self.state = (self.state * MULTIPLIER + self.increment) & MASK128
        return hi

    def random(self) -> float:
        return (self.next() >> 11) * 2.0**-53

    def bounded(self, n: int) -> int:
        if n == 1 << 64:
            return self.next()
        threshold = ((1 << 64) - n) % n
        while True:
            m = self.next() * n
            if m & MASK64 >= threshold:
                return m >> 64

    def integers(self, low: int, high: int) -> int:
        return low + self.bounded(high - low)

    def uniform(self, low: float, high: float) -> float:
        u = self.random()
        if math.isinf(high - low):
            return low * (1.0 - u) + high * u
        return low + (high - low) * u

    def standard_normal(self) -> float:
        u1 = self.random()
        u2 = self.random()
        return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)

    def standard_exponential(self) -> float:
        return -math.log(1.0 - self.random())

    def poisson(self, lam: float) -> int:
        parts = max(1, math.ceil(lam / 500.0))
        part = lam / parts
        p = math.exp(-part)
        table = [p]
        k = 0
        while True:
            k += 1
            p = p * part / k
            if k > part and table[-1] + p == table[-1]:
                break
            table.append(table[-1] + p)
        total = 0
        for _ in range(parts):
            u = self.random()
            total += sum(1 for entry in table if entry <= u)
        return total

    def sample(self, n: int, size: int) -> list[int]:
        # Positions not yet swapped hold their own index.
        positions: dict[int, int] = {}
        for i in range(size):
            j = i + self.bounded(n - i)
            positions[i], positions[j] = positions.get(j, j), positions.get(i, i)
        return [positions.get(i, i) for i in range(size)]

    def weighted(self, p: list[float]) -> int:
        cdf = []
        total = 0.0
        for value in p:
            total += value
            cdf.append(total)
        cdf = [value / cdf[-1] for value in cdf]
        u = self.random()
        return sum(1 for value in cdf if value <= u)
