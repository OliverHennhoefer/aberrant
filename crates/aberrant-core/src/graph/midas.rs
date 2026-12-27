//! Candidate-inclusive MIDAS and MIDAS-R count-min sketches.

use crate::blake2b::KeyedHash;
use crate::rng::Rng;
use std::sync::OnceLock;

use super::valid_counts;

/// The elapsed bucket count can be larger than any machine integer.
#[derive(Clone, Copy, Debug)]
pub enum TimeIndex {
    /// Round both integers separately, even above 2^53.
    Ordinary {
        /// One-based bucket index.
        index: f64,
        /// Index minus one.
        elapsed: f64,
    },
    /// For an index above 1e150, Python computes these from the full integer.
    Large {
        /// Reciprocal of the index.
        inverse: f64,
        /// Natural logarithm of the index.
        log_index: f64,
    },
}

impl TimeIndex {
    fn statistic(self, current: f64, total: f64) -> f64 {
        let (inverse, log_index, adjustment) = match self {
            Self::Ordinary { index, elapsed } => {
                if elapsed == 0.0 {
                    return 0.0;
                }
                if current <= 1e150 / index {
                    let scaled = (current - total / index) * index;
                    // Python's ** 2 calls libm pow. Keep LLVM from replacing
                    // it with a multiply, which occasionally rounds differently.
                    return scaled.powf(std::hint::black_box(2.0)) / (total * elapsed);
                }
                (index.recip(), index.ln(), (index / elapsed).ln())
            }
            // index / (index - 1) rounds to 1.0 at this scale.
            Self::Large { inverse, log_index } => (inverse, log_index, 0.0),
        };
        let residual = (current - total * inverse).abs();
        if residual == 0.0 {
            return 0.0;
        }
        let log_score = 2.0 * residual.ln() + log_index + adjustment - total.ln();
        log_score.min(f64::MAX.ln()).exp()
    }
}

/// Each pair of current/cumulative tables shares its row hash functions.
/// Rows are ordered by edge, source and destination (edge only for MIDAS).
#[derive(Debug)]
pub struct Midas {
    rows: usize,
    width: usize,
    decay: f64,
    keys: Vec<KeyedHash>,
    pending: OnceLock<([Vec<u8>; 3], Vec<usize>)>,
    current: Vec<f64>,
    total: Vec<f64>,
}

impl Midas {
    /// Create empty sketches with the same salts as the Python model.
    ///
    /// # Errors
    /// Returns an error for invalid dimensions or decay.
    pub fn new(
        rows: usize,
        width: usize,
        decay: f64,
        relational: bool,
        seed: u64,
    ) -> Result<Self, &'static str> {
        let groups = if relational { 3 } else { 1 };
        let dims = [groups, rows, width];
        let current = super::table(&dims, decay, 0.0)?;
        let total = super::table(&dims, decay, 0.0)?;
        let mut rng = Rng::new(seed);
        let mut keys = super::reserve(groups * rows)?;
        keys.extend((0..groups * rows).map(|_| KeyedHash::new(rng.below(u64::MAX), 8)));
        Ok(Self {
            rows,
            width,
            decay: if relational { decay } else { 0.0 },
            keys,
            pending: OnceLock::new(),
            current,
            total,
        })
    }

    fn positions(&self, payloads: [&[u8]; 3]) -> Vec<usize> {
        self.keys
            .iter()
            .enumerate()
            .map(|(row, key)| {
                let col = key.hash(payloads[row / self.rows]) % self.width as u64;
                row * self.width + col as usize
            })
            .collect()
    }

    /// Preview the maximum candidate statistic, without changing counters.
    /// Payloads are the tagged edge and endpoint bytes from Python, including
    /// its variable-width encoding for identifiers outside signed int64.
    #[must_use]
    pub fn score(&self, payloads: [&[u8]; 3], rollover: bool, time: TimeIndex) -> f64 {
        // The indices depend only on the payloads and fixed row keys.
        // Retain at most one hash block per identifier, even for big integers.
        let cached = payloads.iter().all(|p| p.len() <= 128).then(|| {
            self.pending
                .get_or_init(|| (payloads.map(<[u8]>::to_vec), self.positions(payloads)))
        });
        let bins = match cached {
            Some((key, bins)) if key.each_ref().map(Vec::as_slice) == payloads => bins,
            _ => &self.positions(payloads),
        };
        let mut score: f64 = 0.0;
        for group in bins.chunks_exact(self.rows) {
            let mut current = f64::INFINITY;
            let mut total = f64::INFINITY;
            for &index in group {
                current = current.min(self.current[index]);
                total = total.min(self.total[index]);
            }
            if rollover {
                current *= self.decay;
            }
            score = score.max(time.statistic(current + 1.0, total + 1.0));
        }
        score
    }

    /// Roll over once and increment the same bins used by `score`.
    pub fn learn(&mut self, payloads: [&[u8]; 3], rollover: bool) {
        if rollover {
            if self.decay == 0.0 {
                self.current.fill(0.0);
            } else if self.decay < 1.0 {
                for count in &mut self.current {
                    *count *= self.decay;
                }
            }
        }
        let bins = self
            .pending
            .take()
            .filter(|(key, _)| key.each_ref().map(Vec::as_slice) == payloads)
            .map_or_else(|| self.positions(payloads), |(_, bins)| bins);
        for index in bins {
            self.current[index] += 1.0;
            self.total[index] += 1.0;
        }
    }

    /// Current and cumulative tables, in row-major order.
    #[must_use]
    pub fn tables(&self) -> (&[f64], &[f64]) {
        (&self.current, &self.total)
    }

    /// Restore the two tables. Keys are regenerated from the original seed.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions and invalid counts before mutation.
    pub fn import(&mut self, current: Vec<f64>, total: Vec<f64>) -> Result<(), &'static str> {
        if current.len() != self.current.len()
            || total.len() != self.total.len()
            || !valid_counts(&current)
            || !valid_counts(&total)
            || current.iter().zip(&total).any(|(c, t)| c > t)
        {
            return Err("Invalid MIDAS state: inconsistent sketch counts");
        }
        self.pending.take();
        self.current = current;
        self.total = total;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_bins_require_all_three_payloads() {
        let first: [&[u8]; 3] = [b"edge", b"src", b"dst"];
        let other: [&[u8]; 3] = [b"edge", b"other", b"dst"];
        let large: [&[u8]; 3] = [&[5; 129], b"src", b"dst"];
        let time = TimeIndex::Ordinary {
            index: 3.,
            elapsed: 2.,
        };
        let mut a = Midas::new(2, 31, 0.5, true, 42).unwrap();
        let mut b = Midas::new(2, 31, 0.5, true, 42).unwrap();
        for row in [other, first, large] {
            let _ = a.score(first, false, time);
            assert_eq!(
                a.score(row, true, time).to_bits(),
                b.score(row, true, time).to_bits()
            );
            a.learn(row, true);
            b.learn(row, true);
            assert_eq!(a.tables(), b.tables());
        }
    }

    #[test]
    fn only_learning_rolls_over() {
        let payloads: [&[u8]; 3] = [b"edge", b"src", b"dst"];
        let time = TimeIndex::Ordinary {
            index: 3.0,
            elapsed: 2.0,
        };
        for relational in [false, true] {
            let mut model = Midas::new(2, 7, 0.5, relational, 42).unwrap();
            model.learn(payloads, false);
            let (current, total) = model.tables();
            let saved = (current.to_vec(), total.to_vec());
            let expected = if relational { 1.5 } else { 1.0 };
            assert_eq!(
                model.score(payloads, true, time).to_bits(),
                time.statistic(expected, 2.0).to_bits()
            );
            assert!(model.import(vec![], vec![]).is_err());
            assert_eq!(model.tables(), (saved.0.as_slice(), saved.1.as_slice()));
            model.learn(payloads, true);
            assert_eq!(
                model.current.iter().copied().fold(0.0, f64::max).to_bits(),
                expected.to_bits()
            );
        }
    }
}
