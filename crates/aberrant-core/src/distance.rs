//! Distance-based streaming anomaly detectors.

pub mod knn;
pub mod lof;
pub mod nets;
pub mod sdostream;

/// Match a contiguous `NumPy` reduction, including releases which call
/// the pairwise loop separately for each iterator buffer.
pub(crate) fn array_sum(values: &[f64], block: usize) -> f64 {
    if block == 0 || block >= values.len() {
        sum_like_numpy(values)
    } else {
        values.chunks(block).map(sum_like_numpy).sum()
    }
}

/// Sum a slice of floats in the exact pairwise order `NumPy` uses for a
/// contiguous 1D reduction (`< 8` sequential, `<= 128` 8-way interleaved,
/// `> 128` split at `(n / 2) - (n / 2) % 8`).
pub(crate) fn sum_like_numpy(values: &[f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n < 8 {
        let mut total = values[0];
        for &v in &values[1..] {
            total += v;
        }
        return total;
    }
    if n <= 128 {
        let mut partial = [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
        ];
        let stop = n - (n % 8);
        let mut i = 8;
        while i < stop {
            for lane in 0..8 {
                partial[lane] += values[i + lane];
            }
            i += 8;
        }
        let mut total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        total += (partial[4] + partial[5]) + (partial[6] + partial[7]);
        for &v in &values[stop..] {
            total += v;
        }
        return total;
    }
    let mut half = n / 2;
    half -= half % 8;
    sum_like_numpy(&values[..half]) + sum_like_numpy(&values[half..])
}
