//! aberrant's seeded random stream.
//!
//! This is a port of `aberrant/_utils/rng.py`, whose module docstring is the
//! specification. Given the same key, [`Rng`] produces the same generator
//! outputs as the Python `Rng` and turns them into the same values:
//! [`Rng::random`], [`Rng::uniform`], [`Rng::below`], [`Rng::integers`],
//! [`Rng::sample`], [`WeightedIndex`] and [`Poisson`] are bit-exact. Values
//! that pass through `ln`, `cos` or `exp` ([`Rng::standard_normal`],
//! [`Rng::standard_exponential`] and the table of [`Poisson`]) can differ in
//! the last place between math libraries, but they consume the same outputs,
//! so the two streams stay aligned. `tests/data/rng_vectors.json` holds the
//! known answers both implementations are tested against.
//!
//! In short: a stream is named by a key of 64-bit words `(seed, *path)`,
//! hashed with the `SplitMix64` finalizer into the 128-bit state and increment
//! of a PCG64-DXSM generator (`NumPy`'s `PCG64DXSM`).

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
/// ASCII `"aberrant"`.
const DOMAIN: u64 = 0x6162_6572_7261_6E74;
/// The "cheap multiplier" of PCG64-DXSM, used for both output and state step.
const MULTIPLIER: u64 = 0xDA94_2042_E4DD_58B5;
/// `2**-53`, the spacing of the doubles [`Rng::random`] returns.
const UNIT: f64 = 1.0 / (1u64 << 53) as f64;
/// [`Poisson`] splits a mean above this into equal parts.
const POISSON_PART: f64 = 500.0;

/// The `SplitMix64` finalizer of a 64-bit word.
#[must_use]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The 128-bit PCG state and increment of a stream key.
#[must_use]
pub fn stream_state(key: &[u64]) -> (u128, u128) {
    let mut h = mix64(DOMAIN ^ key.len() as u64);
    for &word in key {
        h = mix64(h ^ mix64(word.wrapping_add(GOLDEN)));
    }
    let o = |i: u64| mix64(h.wrapping_add(i.wrapping_mul(GOLDEN))) as u128;
    ((o(1) << 64) | o(2), ((o(3) << 64) | o(4)) | 1)
}

/// Invalid parameters of a distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RngError {
    /// Weights were empty, negative, not finite or all zero.
    InvalidWeights,
    /// A Poisson mean was negative or not finite.
    InvalidLambda,
}

impl fmt::Display for RngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidWeights => {
                "weights must be finite, non-negative and not all zero, one per entry"
            }
            Self::InvalidLambda => "lam must be finite and non-negative",
        })
    }
}

impl Error for RngError {}

/// A seeded PCG64-DXSM stream with aberrant's own sampling algorithms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: u128,
    increment: u128,
    key: Vec<u64>,
}

impl Rng {
    /// The stream with the key `(seed,)`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_path(seed, &[])
    }

    /// The stream with the key `(seed, *path)`.
    #[must_use]
    pub fn with_path(seed: u64, path: &[u64]) -> Self {
        let mut key = Vec::with_capacity(1 + path.len());
        key.push(seed);
        key.extend_from_slice(path);
        let (state, increment) = stream_state(&key);
        Self {
            state,
            increment,
            key,
        }
    }

    /// The independent stream whose key is this one's followed by `path`.
    #[must_use]
    pub fn child(&self, path: &[u64]) -> Self {
        let mut words = self.key[1..].to_vec();
        words.extend_from_slice(path);
        Self::with_path(self.key[0], &words)
    }

    /// The key that named this stream.
    #[must_use]
    pub fn key(&self) -> &[u64] {
        &self.key
    }

    /// The 128-bit generator state and increment.
    #[must_use]
    pub fn state(&self) -> (u128, u128) {
        (self.state, self.increment)
    }

    /// Set the generator state and increment, as returned by [`Rng::state`].
    pub fn set_state(&mut self, state: u128, increment: u128) {
        self.state = state;
        self.increment = increment;
    }

    /// The next generator output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut hi = (self.state >> 64) as u64;
        let lo = (self.state as u64) | 1;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(MULTIPLIER);
        hi ^= hi >> 48;
        hi = hi.wrapping_mul(lo);
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER as u128)
            .wrapping_add(self.increment);
        hi
    }

    /// Move the stream as if `delta` outputs were drawn; negative rewinds.
    ///
    /// Takes `O(log |delta|)` steps: the generator is a linear congruential
    /// generator with period `2**128`, so a rewind is a jump by
    /// `2**128 - |delta|`.
    pub fn advance(&mut self, delta: i128) {
        let mut delta = delta as u128;
        let (mut acc_mult, mut acc_plus) = (1u128, 0u128);
        let (mut cur_mult, mut cur_plus) = (MULTIPLIER as u128, self.increment);
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
    }

    /// A double in `[0, 1)`: `(next() >> 11) * 2**-53`. One output.
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * UNIT
    }

    /// Interpolate with one draw, including when the width overflows.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let u = self.random();
        let width = high - low;
        if width.is_infinite() {
            low * (1.0 - u) + high * u
        } else {
            low + width * u
        }
    }

    /// An integer in `[0, n)` by Lemire's method.
    ///
    /// Redraws while the low word of `next() * n` is below `2**64 % n`, so a
    /// value can take more than one output. [`Rng::next_u64`] covers the
    /// span `2**64`.
    ///
    /// # Panics
    ///
    /// If `n` is zero.
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "below needs n > 0");
        loop {
            let product = (self.next_u64() as u128) * (n as u128);
            // The threshold is below n. Skip the division for small spans,
            // where the extra low-word comparison is predictable.
            let low = product as u64;
            if (u32::try_from(n).is_ok() && low >= n) || low >= n.wrapping_neg() % n {
                return (product >> 64) as u64;
            }
        }
    }

    /// An integer in `[low, high)`: `low + below(high - low)`.
    ///
    /// # Panics
    ///
    /// If `low >= high`.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        assert!(low < high, "integers needs low < high");
        let span = (high as i128 - low as i128) as u64;
        low.wrapping_add(self.below(span) as i64)
    }

    /// `size` distinct integers from `[0, n)`, in the order they were drawn.
    ///
    /// A partial Fisher-Yates shuffle of `0..n`: position `i` is swapped with
    /// `i + below(n - i)` for `i` in `0..size`. `NumPy`'s
    /// `choice(n, size, replace=False)` in the Python `Rng`.
    ///
    /// # Panics
    ///
    /// If `size > n` or the shuffle cannot be allocated.
    pub fn sample(&mut self, n: u64, size: usize) -> Vec<u64> {
        self.try_sample(n, size)
            .expect("sample needs size <= n and available storage")
    }

    /// Fallible [`Self::sample`]. Check the size and reserve both collections
    /// before the first draw so errors never consume part of the stream.
    pub fn try_sample(&mut self, n: u64, size: usize) -> Option<Vec<u64>> {
        if size as u128 > n as u128 {
            return None;
        }
        // At up to eight words per draw, swapping positions directly avoids
        // hashing while keeping scratch space proportional to the sample.
        let dense = size > 1 && n <= size.saturating_mul(8) as u64;
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(if dense { n as usize } else { size })
            .ok()?;
        if size == 1 {
            positions.push(self.below(n));
        } else if dense {
            positions.extend(0..n);
            for i in 0..size {
                let j = i + self.below(n - i as u64) as usize;
                positions.swap(i, j);
            }
            positions.truncate(size);
        } else {
            // One insertion per draw. The previous occupant is the selected item.
            let mut moved = HashMap::new();
            moved.try_reserve(size).ok()?;
            for i in 0..size as u64 {
                let j = i + self.below(n - i);
                let displaced = moved.get(&i).copied().unwrap_or(i);
                positions.push(moved.insert(j, displaced).unwrap_or(j));
            }
        }
        Some(positions)
    }

    /// Box-Muller on two uniforms `u1, u2`, keeping
    /// `sqrt(-2 ln(1 - u1)) cos(2 pi u2)`.
    pub fn standard_normal(&mut self) -> f64 {
        let u1 = self.random();
        let u2 = self.random();
        (-2.0 * (1.0 - u1).ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// `loc + scale * standard_normal()`.
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `-ln(1 - random())`.
    pub fn standard_exponential(&mut self) -> f64 {
        -(1.0 - self.random()).ln()
    }

    /// A Poisson count. Builds the table of [`Poisson`] on every call; keep a
    /// [`Poisson`] to draw many counts with the same mean.
    ///
    /// # Errors
    ///
    /// [`RngError::InvalidLambda`] if `lam` is negative or not finite.
    pub fn poisson(&mut self, lam: f64) -> Result<u64, RngError> {
        Ok(Poisson::new(lam)?.sample(self))
    }
}

/// Indices drawn with given weights, `choice(n, p=weights)` in Python.
///
/// The draw is the number of entries of `cumsum(weights) / sum(weights)` at or
/// below `random()`; the cumulative sum runs left to right and is divided by
/// its last entry.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedIndex {
    cdf: Vec<f64>,
}

impl WeightedIndex {
    /// Normalize the cumulative weights once.
    ///
    /// # Errors
    ///
    /// [`RngError::InvalidWeights`] if `weights` is empty, holds a negative or
    /// non-finite value, or sums to zero.
    pub fn new(weights: &[f64]) -> Result<Self, RngError> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(RngError::InvalidWeights);
        }
        let mut total = 0.0;
        let mut cdf: Vec<f64> = weights
            .iter()
            .map(|w| {
                total += w;
                total
            })
            .collect();
        // Weights summing to infinity are not finite either.
        if !(total > 0.0 && total.is_finite()) {
            return Err(RngError::InvalidWeights);
        }
        for c in &mut cdf {
            *c /= total;
        }
        Ok(Self { cdf })
    }

    /// One index. One output.
    pub fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.random();
        self.cdf.partition_point(|&c| c <= u)
    }
}

/// Poisson counts with one mean, by table inversion.
///
/// The table holds the running sums `F_k` of `p_0 = exp(-lam)` and
/// `p_k = p_(k-1) * lam / k`, up to the first `k > lam` that no longer changes
/// the sum. A count is the number of entries `F_k <= random()`. A mean above
/// 500 is split into `ceil(lam / 500)` equal parts whose counts are summed,
/// one output each.
#[derive(Debug, Clone, PartialEq)]
pub struct Poisson {
    table: Vec<f64>,
    parts: u64,
}

impl Poisson {
    /// Build the table for the mean `lam`.
    ///
    /// # Errors
    ///
    /// [`RngError::InvalidLambda`] if `lam` is negative or not finite.
    #[expect(
        clippy::float_cmp,
        reason = "the table ends exactly where adding p no longer changes the sum"
    )]
    pub fn new(lam: f64) -> Result<Self, RngError> {
        if !(lam.is_finite() && lam >= 0.0) {
            return Err(RngError::InvalidLambda);
        }
        let parts_f = (lam / POISSON_PART).ceil();
        if !(parts_f.is_finite() && parts_f < (u64::MAX as f64)) {
            return Err(RngError::InvalidLambda);
        }
        let parts = (parts_f as u64).max(1);
        let lam = lam / parts as f64;
        let mut p = (-lam).exp();
        let mut total = p;
        let mut table = vec![total];
        let mut k = 0u64;
        loop {
            k += 1;
            p = p * lam / k as f64;
            if k as f64 > lam && total + p == total {
                break;
            }
            total += p;
            table.push(total);
        }
        Ok(Self { table, parts })
    }

    /// One count.
    pub fn sample(&self, rng: &mut Rng) -> u64 {
        (0..self.parts)
            .map(|_| {
                let u = rng.random();
                self.table.partition_point(|&f| f <= u) as u64
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_matches_stepping_and_rewinds() {
        let mut stepped = Rng::with_path(5, &[1, 2]);
        let mut jumped = stepped.clone();
        for _ in 0..1000 {
            stepped.next_u64();
        }
        jumped.advance(1000);
        assert_eq!(stepped.state(), jumped.state());
        jumped.advance(-1000);
        assert_eq!(jumped.state(), Rng::with_path(5, &[1, 2]).state());
        jumped.advance(0);
        assert_eq!(jumped.state(), Rng::with_path(5, &[1, 2]).state());
    }

    #[test]
    fn child_extends_the_key() {
        let root = Rng::new(9);
        assert_eq!(root.child(&[3]).key(), &[9, 3]);
        assert_eq!(root.child(&[3]).child(&[4]), Rng::with_path(9, &[3, 4]));
        assert_ne!(root.child(&[3]).state(), root.child(&[4]).state());
    }

    #[test]
    fn failed_sample_does_not_consume_draws() {
        let mut rng = Rng::new(3);
        let before = rng.state();
        assert_eq!(rng.try_sample(0, 0), Some(Vec::new()));
        assert!(rng.try_sample(2, 3).is_none());
        assert!(rng.try_sample(u64::MAX, usize::MAX).is_none());
        assert_eq!(rng.state(), before);
    }

    #[test]
    fn one_sample_draws_even_from_a_singleton() {
        let mut sample = Rng::new(67);
        let mut expected = sample.clone();
        for n in [1, 4, 5, (1 << 63) + 1, u64::MAX] {
            assert_eq!(sample.sample(n, 1), [expected.below(n)]);
            assert_eq!(sample.state(), expected.state());
        }
    }

    #[test]
    fn dense_and_sparse_sampling_agree() {
        // The dense path stores every position, the sparse one only the
        // touched ones; both run the same shuffle.
        for (n, size) in [(10, 3), (40, 10), (41, 10), (80, 10), (81, 10), (1000, 999)] {
            let mut dense = Rng::new(n);
            let mut positions: Vec<u64> = (0..n).collect();
            for i in 0..size {
                let j = i + dense.below(n - i as u64) as usize;
                positions.swap(i, j);
            }
            positions.truncate(size);
            let mut sampled = Rng::new(n);
            assert_eq!(sampled.sample(n, size), positions, "n={n} size={size}");
            assert_eq!(sampled.state(), dense.state());
        }
    }

    #[test]
    fn integers_cover_the_whole_i64_range() {
        let mut rng = Rng::new(1);
        let mut copy = rng.clone();
        let value = rng.integers(i64::MIN, i64::MAX);
        let expected = i64::MIN.wrapping_add(copy.below(u64::MAX) as i64);
        assert_eq!(value, expected);
    }

    #[test]
    fn invalid_parameters_are_errors() {
        assert_eq!(WeightedIndex::new(&[]), Err(RngError::InvalidWeights));
        assert_eq!(
            WeightedIndex::new(&[0.0, 0.0]),
            Err(RngError::InvalidWeights)
        );
        assert_eq!(
            WeightedIndex::new(&[1.0, -0.5]),
            Err(RngError::InvalidWeights)
        );
        assert_eq!(
            WeightedIndex::new(&[f64::MAX, f64::MAX]),
            Err(RngError::InvalidWeights)
        );
        assert_eq!(Poisson::new(-1.0), Err(RngError::InvalidLambda));
        assert_eq!(Poisson::new(f64::NAN), Err(RngError::InvalidLambda));
        assert_eq!(Poisson::new(1e25), Err(RngError::InvalidLambda));
    }

    #[test]
    fn zero_weights_are_never_drawn() {
        let weights = WeightedIndex::new(&[0.0, 1.0, 0.0, 3.0, 0.0]).unwrap();
        let mut rng = Rng::new(2);
        for _ in 0..1000 {
            assert!(matches!(weights.sample(&mut rng), 1 | 3));
        }
    }
}
