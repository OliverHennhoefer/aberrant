"""Seeded random streams defined by aberrant, not by NumPy.

Every seeded draw in aberrant comes from :class:`Rng`. Its generator and the
way each distribution turns generator outputs into values are fixed here, in
a few lines each, so that another implementation (the Rust port in
``crates/aberrant-core``) can
reproduce a stream exactly from the specification below. NumPy runs the
generator and vectorizes the arithmetic, but no NumPy sampling algorithm is
part of the contract, so NumPy releases cannot change a seeded result.

Specification
-------------
All integers are unsigned 64-bit unless stated otherwise and arithmetic on
them wraps. ``mix(z)`` is the SplitMix64 finalizer::

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)

Stream key
    A stream is named by a key, a sequence of words ``(seed, *path)``.
    ``Rng(seed)`` has the key ``(seed,)``, ``Rng(None)`` draws its seed from
    the operating system, and ``rng.child(*words)`` appends ``words``.

Key to state
    ``h = mix(DOMAIN ^ len(key))`` with ``DOMAIN = 0x6162657272616E74``
    (ASCII ``"aberrant"``), then ``h = mix(h ^ mix(word + GOLDEN))`` for
    every word, with ``GOLDEN = 0x9E3779B97F4A7C15``. Four SplitMix64 outputs
    ``o_i = mix(h + i * GOLDEN)`` for ``i = 1..4`` give the 128-bit state
    ``o_1 << 64 | o_2`` and increment ``(o_3 << 64 | o_4) | 1``.

Generator
    PCG64-DXSM (NumPy's ``PCG64DXSM``). Each output is computed from the
    current 128-bit state ``s``, which then advances::

        hi = s >> 64; lo = (s & MASK64) | 1
        hi ^= hi >> 32; hi *= 0xDA942042E4DD58B5; hi ^= hi >> 48; hi *= lo
        s = s * 0xDA942042E4DD58B5 + increment      # mod 2**128
        return hi

``random()``
    ``(next() >> 11) * 2**-53``, a double in ``[0, 1)``. One output.

``integers(low, high)``
    ``low + bounded(high - low)`` for a span ``1 <= n <= 2**64``. A span of
    ``2**64`` returns ``next()``. Otherwise Lemire's method: draw ``x``, take
    the 128-bit product ``m = x * n`` and redraw while
    ``m & MASK64 < (2**64 - n) % n``; the value is ``m >> 64``. Rejections are
    rare, but they consume outputs, so each value takes the next accepted one.

``uniform(low, high)``
    ``low + (high - low) * u`` for one draw ``u = random()``. If the width
    overflows, use ``low * (1 - u) + high * u`` with the same draw.

``standard_normal()``
    Box-Muller on two uniforms ``u1, u2`` drawn in that order, keeping one of
    the pair: ``sqrt(-2 * log(1 - u1)) * cos(2 * pi * u2)``.
    ``normal(loc, scale)`` is ``loc + scale * standard_normal()``. A single
    draw uses scalar math. Arrays use NumPy's vector operations on both
    backends. These transforms can round differently from one another.

``standard_exponential()``
    ``-log(1 - random())``.

``poisson(lam)``
    Inversion with one uniform. The table holds ``F_k``, running sums of
    ``p_0 = exp(-lam)`` and ``p_k = p_(k-1) * lam / k`` evaluated left to
    right, and stops at the first ``k > lam`` with ``F_(k-1) + p_k == F_(k-1)``.
    The draw is the number of entries ``F_k <= random()``. A ``lam`` above
    500 is split into ``m = ceil(lam / 500)`` equal parts whose draws are
    summed, so it takes ``m`` uniforms.

``choice(n, size, replace=False)``
    A partial Fisher-Yates shuffle of ``0..n-1``: for ``i`` in
    ``0..size-1`` swap position ``i`` with ``i + bounded(n - i)``, then return
    the first ``size`` positions. With replacement it is
    ``integers(0, n, size)``. With probabilities ``p`` it is the number of
    entries of ``cumsum(p) / sum(p)`` at or below ``random()``, the cumulative
    sum running left to right and dividing by its last entry.

Arrays are filled in C order, one value after the other, matching the scalar
draws. Values from ``random``, ``uniform``, ``integers`` and ``choice`` are
bit-exact across scalar, array and Rust implementations. Values that pass
through ``log``, ``cos`` or ``exp`` can differ in the last place between math
libraries (including scalar ``math`` and vectorized NumPy kernels), but they
always consume the same outputs, so the streams stay aligned.
"""

from __future__ import annotations

import math
import operator
import secrets
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Literal, SupportsIndex, overload

import numpy as np
from numpy.random.bit_generator import ISeedSequence

from aberrant._utils.backend import Backend, resolve_backend
from aberrant._utils.validation import coerce_integer_count

__all__ = ["Rng", "mix64", "stream_state"]

_MASK64 = (1 << 64) - 1
_TWO_64 = 1 << 64
_GOLDEN = 0x9E3779B97F4A7C15
_DOMAIN = 0x6162657272616E74  # ASCII "aberrant"
_TWO_PI = 2.0 * math.pi
_POISSON_PART = 500.0
_LOW32 = np.uint64(0xFFFFFFFF)
_SHIFT32 = np.uint64(32)


def mix64(z: int) -> int:
    """Return the SplitMix64 finalizer of a 64-bit word."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def stream_state(key: Sequence[int]) -> tuple[int, int]:
    """Return the 128-bit PCG state and increment of a stream key."""
    h = mix64(_DOMAIN ^ len(key))
    for word in key:
        h = mix64(h ^ mix64((word + _GOLDEN) & _MASK64))
    o1, o2, o3, o4 = (mix64((h + i * _GOLDEN) & _MASK64) for i in range(1, 5))
    return (o1 << 64) | o2, ((o3 << 64) | o4) | 1


def _word(value: object, label: str) -> int:
    word = coerce_integer_count(value, label=label, minimum=0)
    if word >= _TWO_64:
        raise ValueError(f"{label} must be smaller than 2**64")
    return word


class _NoSeed(ISeedSequence):
    """Seeds NumPy's generator with zeros; :class:`Rng` sets the state next."""

    def generate_state(self, n_words: int, dtype: Any = np.uint32) -> np.ndarray:
        return np.zeros(n_words, dtype=dtype)


_NO_SEED = _NoSeed()


def _shape(size: int | tuple[int, ...] | None, *params: Any) -> tuple[int, ...]:
    if size is not None:
        return (operator.index(size),) if np.ndim(size) == 0 else tuple(size)  # type: ignore[arg-type]
    return np.broadcast_shapes(*(np.shape(param) for param in params))


def _product(x: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the high and low words of the 128-bit products ``x * n``."""
    x0, x1 = x & _LOW32, x >> _SHIFT32
    n0, n1 = n & _LOW32, n >> _SHIFT32
    p00, p01, p10, p11 = x0 * n0, x0 * n1, x1 * n0, x1 * n1
    middle = (p00 >> _SHIFT32) + (p01 & _LOW32) + (p10 & _LOW32)
    high = p11 + (p01 >> _SHIFT32) + (p10 >> _SHIFT32) + (middle >> _SHIFT32)
    return high, x * n


@lru_cache(maxsize=32)
def _poisson_table(lam: float) -> np.ndarray:
    p = math.exp(-lam)
    total = p
    table = [total]
    k = 0
    while True:
        k += 1
        p = p * lam / k
        if k > lam and total + p == total:
            break
        total += p
        table.append(total)
    return np.array(table)


class Rng:
    """A seeded PCG64-DXSM stream with aberrant's own sampling algorithms.

    See the module docstring for the exact algorithms. Draws that NumPy's
    ``Generator`` also offers keep its method names and argument order.

    Args:
        seed: Non-negative integer below ``2**64``, or ``None`` for a seed
            from the operating system.
        path: Further key words, as appended by :meth:`child`.
        backend: Generator implementation. The default keeps the NumPy
            reference stream independent of the optional extension.
    """

    __slots__ = ("_bits", "_generator", "_native", "backend", "key")

    def __init__(
        self,
        seed: int | None = None,
        *,
        path: Sequence[int] = (),
        backend: Backend = "python",
    ) -> None:
        module = resolve_backend(backend)
        root = secrets.randbits(64) if seed is None else _word(seed, "seed")
        key = (root, *(_word(word, "stream path word") for word in path))
        self.key: tuple[int, ...] = key
        self.backend = backend
        self._native = None if module is None else module.Rng(root, path=list(key[1:]))
        if self._native is not None:
            return
        self._bits = np.random.PCG64DXSM(_NO_SEED)  # type: ignore[arg-type]
        self.state = stream_state(key)
        self._generator = np.random.Generator(self._bits)

    def child(self, *path: int) -> Rng:
        """Return the independent stream whose key extends this one's."""
        return Rng(self.key[0], path=(*self.key[1:], *path), backend=self.backend)

    @property
    def active_backend(self) -> Literal["python", "rust"]:
        """The implementation advancing this stream."""
        return "python" if self._native is None else "rust"

    @property
    def state(self) -> tuple[int, int]:
        """The 128-bit generator state and increment."""
        if self._native is not None:
            s, inc = self._native.state
            return s, inc
        state = self._bits.state["state"]
        return int(state["state"]), int(state["inc"])

    @state.setter
    def state(self, value: tuple[int, int]) -> None:
        if self._native is not None:
            self._native.state = value
            return
        self._bits.state = {
            "bit_generator": "PCG64DXSM",
            "state": {"state": value[0], "inc": value[1]},
            "has_uint32": 0,
            "uinteger": 0,
        }

    def advance(self, delta: int) -> None:
        """Move the stream as if ``delta`` outputs were drawn; negative rewinds."""
        if self._native is not None:
            # Steps are modulo the full period. PyO3 takes a signed i128.
            half = 1 << 127
            self._native.advance((operator.index(delta) + half) % (2 * half) - half)
        else:
            self._bits.advance(delta)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_restore, (self.key, self.state, self.backend))

    def __copy__(self) -> Rng:
        return _restore(self.key, self.state, self.backend)

    def __deepcopy__(self, memo: dict[int, Any]) -> Rng:
        return _restore(self.key, self.state, self.backend)

    def __repr__(self) -> str:
        return f"Rng(key={self.key})"

    # Raw outputs and uniforms -------------------------------------------------

    @overload
    def raw(self, size: None = None) -> int: ...
    @overload
    def raw(self, size: int | tuple[int, ...]) -> np.ndarray: ...
    def raw(self, size: int | tuple[int, ...] | None = None) -> int | np.ndarray:
        """Return generator outputs as unsigned 64-bit integers."""
        if self._native is not None:
            if size is None:
                return int(self._native.raw())
            output = np.empty(size, dtype=np.uint64)
            self._native.fill_raw(output if output.ndim else output.reshape(1))
            return output
        if size is None:
            return int(self._bits.random_raw())
        shape = _shape(size)
        return self._bits.random_raw(math.prod(shape)).reshape(shape)

    @overload
    def random(self, size: None = None) -> float: ...
    @overload
    def random(self, size: int | tuple[int, ...]) -> np.ndarray: ...
    def random(self, size: int | tuple[int, ...] | None = None) -> float | np.ndarray:
        """Return doubles in ``[0, 1)``, ``(next() >> 11) * 2**-53`` each."""
        # NumPy computes exactly this for PCG64DXSM; the tests pin it.
        if self._native is not None:
            if size is None:
                return float(self._native.random())
            output = np.empty(size, dtype=np.float64)
            self._native.fill_random(output if output.ndim else output.reshape(1))
            return output
        return self._generator.random(size)

    def uniform(
        self,
        low: float | np.ndarray = 0.0,
        high: float | np.ndarray = 1.0,
        size: int | tuple[int, ...] | None = None,
    ) -> Any:
        """Interpolate between the bounds, even if their difference overflows."""
        if (
            self._native is not None
            and size is None
            and type(low) is float
            and type(high) is float
        ):
            return float(self._native.uniform(low, high))
        if size is None and np.ndim(low) == 0 and np.ndim(high) == 0:
            lo, hi = float(low), float(high)
            width = hi - lo
            u = self.random()
            if math.isinf(width):
                return lo * (1.0 - u) + hi * u
            return lo + width * u
        draws = self.random(_shape(size, low, high))
        lows, highs = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        with np.errstate(over="ignore"):
            widths = highs - lows
        wide = np.isinf(widths)
        if not wide.any():
            return lows + widths * draws
        return np.where(
            wide,
            lows * (1.0 - draws) + highs * draws,
            lows + np.where(wide, 0.0, widths) * draws,
        )

    # Integers ----------------------------------------------------------------

    def _bounded(self, span: int) -> int:
        """Return one integer in ``[0, span)`` for ``1 <= span <= 2**64``."""
        if self._native is not None:
            return int(self._native.integers(span))
        if span == _TWO_64:
            return int(self._bits.random_raw())
        threshold = (_TWO_64 - span) % span
        while True:
            product = int(self._bits.random_raw()) * span
            if product & _MASK64 >= threshold:
                return product >> 64

    def _bounded_many(self, span: int, count: int) -> np.ndarray:
        """Sample one fixed span without discarding draws after a rejection."""
        bound = np.asarray(span, dtype=np.uint64)
        threshold = np.uint64(_TWO_64 % span)
        out = np.empty(count, dtype=np.uint64)
        start = 0
        while start < count:
            # At most this many draws can be accepted. Keep them in stream
            # order and request only as many more as are still missing.
            high, low = _product(self.raw(count - start), bound)
            accepted = high[low >= threshold]
            out[start : start + accepted.size] = accepted
            start += accepted.size
        return out

    def integers(
        self,
        low: SupportsIndex,
        high: SupportsIndex | None = None,
        size: int | tuple[int, ...] | None = None,
        dtype: Any = np.int64,
    ) -> Any:
        """Return integers in ``[low, high)``, or ``[0, low)`` without ``high``."""
        if high is None:
            low, high = 0, low
        lo, hi = operator.index(low), operator.index(high)
        span = hi - lo
        if not 0 < span <= _TWO_64:
            raise ValueError("integers needs low < high and high - low <= 2**64")
        kind = np.dtype(dtype)
        info = np.iinfo(kind)
        if lo < info.min or hi - 1 > info.max:
            raise ValueError(f"[{lo}, {hi}) does not fit {kind}")
        if size is None:
            return kind.type(lo + self._bounded(span))
        shape = _shape(size)
        count = math.prod(shape)
        if self._native is not None:
            offsets = np.empty(count, dtype=np.uint64)
            self._native.fill_bounded(offsets, span)
        elif span == _TWO_64:
            offsets = self.raw(count)
        else:
            offsets = self._bounded_many(span, count)
        values = offsets + np.uint64(lo & _MASK64)
        if kind.kind == "i":
            values = values.view(np.int64)
        return values.astype(kind, copy=False).reshape(shape)

    # Choice ------------------------------------------------------------------

    def _partial_shuffle(self, n: int, size: int) -> np.ndarray:
        if size == 0:
            return np.empty(0, dtype=np.int64)
        if self._native is not None:
            return np.asarray(self._native.sample(n, size), dtype=np.int64)
        spans = np.arange(n, n - size, -1, dtype=np.uint64)
        high, low = _product(self.raw(size), spans)
        rejected = np.flatnonzero(low < (np.uint64(0) - spans) % spans)
        if rejected.size:
            # Each shuffle step has a different bound. After the first
            # rejection the remaining words belong to different steps.
            first = int(rejected[0])
            self.advance(first + 1 - size)
            for i in range(first, size):
                high[i] = self._bounded(n - i)
        targets = (high + np.arange(size, dtype=np.uint64)).tolist()
        moved: dict[int, int] = {}
        out = []
        for i, j in enumerate(targets):
            picked = moved.get(j, j)
            moved[j] = moved.get(i, i)
            out.append(picked)
        return np.array(out, dtype=np.int64)

    def _weighted(
        self,
        n: int,
        p: Sequence[float] | np.ndarray,
        size: int | tuple[int, ...] | None,
    ) -> Any:
        weights = np.asarray(p, dtype=np.float64)
        if weights.shape != (n,):
            raise ValueError("p must have one probability per entry")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("probabilities must be finite and non-negative")
        with np.errstate(over="ignore"):  # an infinite sum is rejected below
            cdf = np.cumsum(weights)
        if not 0.0 < cdf[-1] < math.inf:
            raise ValueError("probabilities must not all be zero or sum to infinity")
        cdf /= cdf[-1]
        index = np.searchsorted(cdf, self.random(size), side="right")
        return int(index) if size is None else index

    def choice(
        self,
        a: int | Sequence[Any] | np.ndarray,
        size: int | tuple[int, ...] | None = None,
        replace: bool = True,
        p: Sequence[float] | np.ndarray | None = None,
    ) -> Any:
        """Draw from ``range(a)`` or the entries of ``a``."""
        if isinstance(a, int | np.integer):
            pool = None
            n = int(a)
        else:
            pool = np.asarray(a)
            n = len(pool)
        if n <= 0:
            raise ValueError("choice needs a non-empty population")
        if p is not None:
            if not replace:
                raise ValueError("choice with p supports only replace=True")
            index = self._weighted(n, p, size)
        elif replace:
            index = self.integers(0, n, size)
        else:
            shape = _shape(1 if size is None else size)
            count = math.prod(shape)
            if count > n:
                raise ValueError(
                    "cannot take more samples than entries without replacement"
                )
            index = self._partial_shuffle(n, count).reshape(shape)
            if size is None:
                index = index[0]
        return index if pool is None else pool[index]

    # Continuous distributions -------------------------------------------------

    def standard_normal(self, size: int | tuple[int, ...] | None = None) -> Any:
        """Return Box-Muller normals, two uniforms each."""
        if size is None:
            if self._native is not None:
                return float(self._native.standard_normal())
            u1, u2 = self.random(), self.random()
            return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(_TWO_PI * u2)
        shape = _shape(size)
        draws = self.random(2 * math.prod(shape))
        values = np.sqrt(-2.0 * np.log(1.0 - draws[0::2])) * np.cos(
            _TWO_PI * draws[1::2]
        )
        return values.reshape(shape)

    def normal(
        self,
        loc: float | np.ndarray = 0.0,
        scale: float | np.ndarray = 1.0,
        size: int | tuple[int, ...] | None = None,
    ) -> Any:
        """Return ``loc + scale * standard_normal()``, broadcast like NumPy."""
        if size is None and (
            (type(loc) in (float, int) and type(scale) in (float, int))
            or (np.ndim(loc) == 0 and np.ndim(scale) == 0)
        ):
            return loc + scale * self.standard_normal()
        return np.asarray(loc) + np.asarray(scale) * self.standard_normal(
            _shape(size, loc, scale)
        )

    def standard_exponential(self, size: int | tuple[int, ...] | None = None) -> Any:
        """Return ``-log(1 - random())``."""
        if size is None:
            # Mondrian stores scalar draws in its split times. Use the same
            # scalar log as the reference sampler and Rust.
            return -math.log(1.0 - self.random())
        return -np.log(1.0 - self.random(size))

    def poisson(self, lam: float, size: int | tuple[int, ...] | None = None) -> Any:
        """Return Poisson counts by table inversion."""
        lam = float(lam)
        if not (math.isfinite(lam) and lam >= 0.0):
            raise ValueError("lam must be finite and non-negative")
        parts = max(1, math.ceil(lam / _POISSON_PART))
        table = _poisson_table(lam / parts)
        shape = _shape(1 if size is None else size)
        draws = self.random((math.prod(shape), parts))
        counts = np.searchsorted(table, draws, side="right").sum(axis=1)
        return int(counts[0]) if size is None else counts.reshape(shape)


def _restore(
    key: tuple[int, ...], state: tuple[int, int], backend: Backend = "python"
) -> Rng:
    rng = Rng(key[0], path=key[1:], backend=backend)
    rng.state = state
    return rng
