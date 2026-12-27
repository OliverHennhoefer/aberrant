//! Exponential bucket histogram for ADWIN. Merge and expiry visit the same
//! buckets, in the same order, as the Python reference.

use crate::NumericError;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
struct Bucket {
    sum: f64,
    m2: f64,
}

/// All occupied levels, from unit buckets to the oldest, largest group.
#[derive(Clone, Debug)]
pub struct Window {
    levels: Vec<VecDeque<Bucket>>,
    limit: usize,
    capacity: Option<usize>,
    width: usize,
    total: f64,
    variance: f64,
}

// Python's float ** 2 calls libm pow. Keep its rounding (which occasionally
// differs from x*x) even when LLVM recognizes a constant integer exponent.
fn square(value: f64) -> Result<f64, NumericError> {
    let squared = value.powf(std::hint::black_box(2.0));
    if squared.is_infinite() && value.is_finite() {
        return Err(NumericError::Overflow("numerical result out of range"));
    }
    Ok(squared)
}

impl Window {
    /// Start an unbounded or hard-capped histogram.
    ///
    /// # Errors
    /// Require positive bucket and window limits.
    pub fn new(limit: usize, capacity: Option<usize>) -> Result<Self, &'static str> {
        if limit == 0 || capacity == Some(0) {
            return Err("invalid bucket or window limit");
        }
        Ok(Self {
            levels: Vec::new(),
            limit,
            capacity,
            width: 0,
            total: 0.,
            variance: 0.,
        })
    }

    /// Retained width, total and unnormalized variance.
    #[must_use]
    pub fn moments(&self) -> (usize, f64, f64) {
        (self.width, self.total, self.variance)
    }

    /// Number of occupied buckets per level.
    #[must_use]
    pub fn counts(&self) -> Vec<usize> {
        self.levels.iter().map(VecDeque::len).collect()
    }

    /// Paired bucket sums and unnormalized variances for portable snapshots.
    #[must_use]
    pub fn buckets(&self) -> Vec<Vec<(f64, f64)>> {
        self.levels
            .iter()
            .map(|row| row.iter().map(|b| (b.sum, b.m2)).collect())
            .collect()
    }

    /// Restore a histogram using the sample count since the last reset.
    /// A failed merge leaves excess buckets. Expiry can later remove the
    /// offending pair before the remaining extra buckets have been merged.
    ///
    /// # Errors
    /// Reject mismatched counts, excessive levels and capacity violations.
    pub fn restore(
        &mut self,
        data: Vec<Vec<(f64, f64)>>,
        state: (usize, f64, f64),
        samples: usize,
    ) -> Result<(), &'static str> {
        let (width, total, variance) = state;
        // Python creates the next level before trying the merge. Rust
        // creates it afterwards. Accept both layouts after an overflow.
        let pending = matches!(data.as_slice(), [.., row, _] if row.len() > self.limit);
        let peak = samples.min(self.capacity.unwrap_or(samples));
        let max_levels = usize::BITS - peak.leading_zeros();
        if data.len() > max_levels as usize
            || samples < width
            || (width == 0) != data.is_empty()
            || (samples == width && data.last().is_some_and(Vec::is_empty) && !pending)
            || self.capacity.is_some_and(|max| width > max)
        {
            return Err("invalid ADWIN state");
        }
        let mut computed = 0_usize;
        let mut levels = Vec::new();
        for (i, row) in data.into_iter().enumerate() {
            let size = 1_usize << i;
            // A leaf is a single finite observation. Combining finite inputs
            // can overflow in a parent bucket, but never gives negative M2.
            if row
                .iter()
                .any(|&(sum, m2)| m2 < 0. || (i == 0 && (!sum.is_finite() || m2 != 0.)))
            {
                return Err("invalid ADWIN bucket");
            }
            if samples == width && row.len() > self.limit {
                // Without expiry, the two oldest buckets must still fail to merge.
                let n = size as f64;
                if square(row[0].0 / n - row[1].0 / n).is_ok() {
                    return Err("too many ADWIN buckets");
                }
            }
            computed = size
                .checked_mul(row.len())
                .and_then(|v| computed.checked_add(v))
                .ok_or("ADWIN width overflow")?;
            levels.push(
                row.into_iter()
                    .map(|(sum, m2)| Bucket { sum, m2 })
                    .collect(),
            );
        }
        if computed != width {
            return Err("ADWIN width mismatch");
        }
        self.levels = levels;
        self.width = width;
        self.total = total;
        self.variance = variance;
        Ok(())
    }

    /// Expire complete oldest buckets before admitting the next sample.
    ///
    /// # Errors
    /// Reject non-finite observations before expiry. Bucket merging and
    /// expiry may overflow on otherwise valid observations.
    pub fn insert(&mut self, value: f64) -> Result<(), NumericError> {
        if !value.is_finite() {
            return Err(NumericError::Invalid("observation must be finite"));
        }
        if let Some(max) = self.capacity {
            while self.width >= max {
                let Some(top) = self.levels.len().checked_sub(1) else {
                    return Err(NumericError::Invalid("invalid ADWIN state"));
                };
                self.remove(1_usize << top)?;
            }
        }
        self.width = self
            .width
            .checked_add(1)
            .ok_or(NumericError::Overflow("ADWIN width overflow"))?;
        let previous = self.total;
        self.total += value;
        if self.width > 1 {
            let old = previous / (self.width - 1) as f64;
            let new = self.total / self.width as f64;
            self.variance += (value - old) * (value - new);
        }
        if self.levels.is_empty() {
            self.levels.push(VecDeque::new());
        }
        self.levels[0].push_back(Bucket { sum: value, m2: 0. });
        let mut level = 0;
        while self.levels[level].len() > self.limit {
            let a = self.levels[level][0];
            let b = self.levels[level][1];
            let n = (1_usize << level) as f64;
            let m2 = a.m2 + b.m2 + n * n * square(a.sum / n - b.sum / n)? / (n + n);
            self.levels[level].drain(..2);
            level += 1;
            if level == self.levels.len() {
                self.levels.push(VecDeque::new());
            }
            self.levels[level].push_back(Bucket {
                sum: a.sum + b.sum,
                m2,
            });
        }
        Ok(())
    }

    /// Detect a mean shift, starting with the smallest, newest buckets.
    ///
    /// # Errors
    /// A cut can trigger the same overflow as explicit bucket expiry.
    pub fn detect(&mut self, min_length: usize, delta: f64) -> Result<bool, NumericError> {
        if min_length == 0 || self.width / 2 < min_length {
            return Ok(false);
        }
        let variance = self.variance / self.width as f64;
        let delta_prime = delta / (self.width as f64).ln();
        if delta_prime == 0.0 {
            return Err(NumericError::DivisionByZero);
        }
        let log_term = (2.0 / delta_prime).ln();
        let mut n0 = 0;
        let mut sum0 = 0.;
        for (level, row) in self.levels.iter().enumerate() {
            for bucket in row.iter().rev() {
                n0 += 1_usize << level;
                sum0 += bucket.sum;
                let n1 = self.width - n0;
                if n0 < min_length || n1 < min_length {
                    continue;
                }
                let mean0 = sum0 / n0 as f64;
                let mean1 = (self.total - sum0) / n1 as f64;
                let m = 1.0 / n0 as f64 + 1.0 / n1 as f64;
                let radicand = 2.0 * m * variance * log_term;
                if radicand < 0.0 {
                    return Err(NumericError::Invalid("math domain error"));
                }
                let eps = radicand.sqrt() + (2.0 / 3.0) * m * log_term;
                if (mean0 - mean1).abs() > eps {
                    self.remove(n1)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Remove up to `count` oldest observations in complete buckets.
    ///
    /// # Errors
    /// Reject overflowing reference powers in the variance decomposition.
    pub fn remove(&mut self, count: usize) -> Result<(), NumericError> {
        let mut sum = 0.;
        let mut m2 = 0.;
        let mut removed = 0;
        // Every level represents buckets of size 2^level and total width fits in usize,
        // so restore() and insert() maintain levels.len() <= usize::BITS.
        let mut pops_buf = [0_usize; usize::BITS as usize];
        let pops = &mut pops_buf[..self.levels.len()];
        for (level, row) in self.levels.iter().enumerate().rev() {
            let size = 1_usize << level;
            for &bucket in row {
                if size > count - removed {
                    break;
                }
                if removed > 0 {
                    let diff = sum / removed as f64 - bucket.sum / size as f64;
                    m2 +=
                        (removed as f64) * (size as f64) * square(diff)? / (removed + size) as f64;
                }
                sum += bucket.sum;
                m2 += bucket.m2;
                removed += size;
                pops[level] += 1;
            }
        }
        let original = self.width;
        let width = original - removed;
        let total = self.total - sum;
        let variance = if width > 0 && removed > 0 {
            let diff = sum / removed as f64 - total / width as f64;
            let between = (removed as f64) * (width as f64) * square(diff)? / original as f64;
            (self.variance - m2 - between).max(0.0)
        } else {
            0.
        };
        for (row, &take) in self.levels.iter_mut().zip(pops.iter()) {
            if take > 0 {
                row.drain(..take);
            }
        }
        self.width = width;
        self.total = total;
        self.variance = variance;
        while self.levels.last().is_some_and(VecDeque::is_empty) {
            self.levels.pop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_windows_round_trip_and_detect_a_shift() {
        let mut left = Window::new(4, Some(127)).unwrap();
        for _ in 0..500 {
            left.insert(1.).unwrap();
            assert!(left.width <= 127);
        }
        let mut right = Window::new(4, Some(127)).unwrap();
        right.restore(left.buckets(), left.moments(), 500).unwrap();
        for _ in 0..128 {
            left.insert(10.).unwrap();
            right.insert(10.).unwrap();
            let found = left.detect(5, 0.002).unwrap();
            assert_eq!(found, right.detect(5, 0.002).unwrap());
            assert_eq!(left.moments(), right.moments());
            if found {
                return;
            }
        }
        panic!("no detected change");
    }

    #[test]
    fn remove_overflow_preserves_window_state() {
        let mut window = Window::new(4, Some(4)).unwrap();
        window
            .restore(
                vec![vec![(1e200, 0.0), (-1e200, 0.0), (0.0, 0.0)]],
                (3, 0.0, 0.0),
                3,
            )
            .unwrap();
        let before_moments = window.moments();
        let before_buckets = window.buckets();
        assert!(window.remove(2).is_err());
        assert_eq!(window.moments(), before_moments);
        assert_eq!(window.buckets(), before_buckets);
        // Removing a single bucket does not combine means across the huge jump.
        assert!(window.insert(0.0).is_ok());
    }
}
