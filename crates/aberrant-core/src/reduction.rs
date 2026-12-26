//! Contiguous floating-point reductions in `NumPy` order. Rounding here
//! can change which neighbor or feature group the next update selects.

pub(crate) fn array_sum(values: &[f64], block: usize) -> f64 {
    map_sum(values, block, |x| x)
}

pub(crate) fn map_sum<T: Copy>(values: &[T], block: usize, term: impl Fn(T) -> f64) -> f64 {
    // Reuse the same slice. A unary map needs no second load.
    zip_sum(values, values, block, |x, _| term(x))
}

/// Sum a term per pair without materializing the transformed row. `NumPy`
/// before 2.3 starts a new reduction at each iterator buffer boundary.
#[inline]
pub(crate) fn zip_sum<T: Copy>(
    xs: &[T],
    ys: &[T],
    block: usize,
    term: impl Fn(T, T) -> f64,
) -> f64 {
    assert_eq!(xs.len(), ys.len());
    if xs.is_empty() {
        return 0.0;
    }
    if block != 0 && block < xs.len() {
        return buffered_sum(xs, ys, block, &term);
    }
    sum_row(xs, ys, &term)
}

// Keep the iterator-buffer loop separate from the common single-row path.
#[inline(never)]
fn buffered_sum<T: Copy>(xs: &[T], ys: &[T], block: usize, term: &impl Fn(T, T) -> f64) -> f64 {
    xs.chunks(block)
        .zip(ys.chunks(block))
        .map(|(x, y)| sum_row(x, y, term))
        .sum()
}

#[inline]
fn sum_row<T: Copy>(xs: &[T], ys: &[T], term: &impl Fn(T, T) -> f64) -> f64 {
    if xs.len() < 8 {
        xs.iter().zip(ys).map(|(&x, &y)| term(x, y)).sum()
    } else {
        pairwise(xs, ys, term)
    }
}

// `NumPy` splits large rows at an eight-aligned midpoint. Each leaf has
// at least eight entries. Reduce the lanes before adding the tail.
fn pairwise<T: Copy>(xs: &[T], ys: &[T], term: &impl Fn(T, T) -> f64) -> f64 {
    let n = xs.len();
    if n > 128 {
        let mid = (n / 2) & !7;
        return pairwise(&xs[..mid], &ys[..mid], term) + pairwise(&xs[mid..], &ys[mid..], term);
    }

    let x = xs.chunks_exact(8);
    let y = ys.chunks_exact(8);
    // Start at -0.0 to preserve the sign when all terms are negative zero.
    let mut partial = [-0.0; 8];
    let tail = x.remainder().iter().zip(y.remainder());
    for (a, b) in x.zip(y) {
        for lane in 0..8 {
            partial[lane] += term(a[lane], b[lane]);
        }
    }
    let mut total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    total += (partial[4] + partial[5]) + (partial[6] + partial[7]);
    for (&a, &b) in tail {
        total += term(a, b);
    }
    total
}

/// Sum `value(i)` for `0..len` in `NumPy` pairwise order without materializing
/// an intermediate buffer.
#[inline]
pub(crate) fn indexed_sum<F>(len: usize, block: usize, value: F) -> f64
where
    F: Fn(usize) -> f64,
{
    if len == 0 {
        return 0.0;
    }
    if block != 0 && block < len {
        return buffered_indexed_sum(len, block, &value);
    }
    sum_range(0, len, &value)
}

#[inline(never)]
fn buffered_indexed_sum<F: Fn(usize) -> f64>(len: usize, block: usize, value: &F) -> f64 {
    (0..len)
        .step_by(block)
        .map(|start| sum_range(start, start + block.min(len - start), value))
        .sum()
}

#[inline]
fn sum_range<F: Fn(usize) -> f64>(start: usize, end: usize, value: &F) -> f64 {
    let n = end - start;
    if n < 8 {
        (start..end).map(value).sum()
    } else if n <= 128 {
        pairwise_leaf_range(start, end, value)
    } else {
        pairwise_range(start, end, value)
    }
}

fn pairwise_range<F: Fn(usize) -> f64>(start: usize, end: usize, value: &F) -> f64 {
    let n = end - start;
    if n > 128 {
        let mid = start + ((n / 2) & !7);
        return pairwise_range(start, mid, value) + pairwise_range(mid, end, value);
    }
    pairwise_leaf_range(start, end, value)
}

#[inline]
fn pairwise_leaf_range<F: Fn(usize) -> f64>(start: usize, end: usize, value: &F) -> f64 {
    let n = end - start;
    let full_end = start + (n & !7);
    let mut partial = [-0.0; 8];
    let mut i = start;
    while i < full_end {
        for (lane, slot) in partial.iter_mut().enumerate() {
            *slot += value(i + lane);
        }
        i += 8;
    }
    let mut total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    total += (partial[4] + partial[5]) + (partial[6] + partial[7]);
    for j in full_end..end {
        total += value(j);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::{array_sum, indexed_sum, map_sum, zip_sum};

    #[test]
    fn cancellation_across_reduction_boundaries() {
        // np.sum(np.resize([2.**54, 1., 1., -2.**54, 1., 1., 1.], 257))
        // with `NumPy` 2.2 buffer sizes 16 and 64, then `NumPy` 2.3+.
        let large = 2_f64.powi(54);
        let pattern = [large, 1., 1., -large, 1., 1., 1.];
        let row: [f64; 257] = std::array::from_fn(|i| pattern[i % pattern.len()]);
        for (block, expected) in [(16, 37.), (64, 109.), (0, 116.)] {
            assert_eq!(array_sum(&row, block), expected);
            assert_eq!(map_sum(&row, block, |x| -x), -expected);
            assert_eq!(zip_sum(&row, &row, block, |a, b| a + b), 2. * expected);
            assert_eq!(indexed_sum(row.len(), block, |i| row[i]), expected);
        }
    }

    #[test]
    fn indexed_sum_matches_array_sum_exactly() {
        let large = 2_f64.powi(54);
        let pattern = [large, 1.0, -0.0, -large, 1.0e-16, 1.0, 1.0, 0.25, -0.0];
        let values: Vec<f64> = (0..512)
            .map(|i| {
                let base = pattern[i % pattern.len()];
                if i % 37 == 0 {
                    base + (i as f64) * 1.0e-15
                } else {
                    base
                }
            })
            .collect();
        let neg_zeros = [-0.0_f64; 512];
        for len in 0..=512 {
            for block in [0, 1, 8, 128] {
                assert_eq!(
                    indexed_sum(len, block, |i| values[i]).to_bits(),
                    array_sum(&values[..len], block).to_bits(),
                    "mismatch for len={len}, block={block}"
                );
                assert_eq!(
                    indexed_sum(len, block, |i| neg_zeros[i]).to_bits(),
                    array_sum(&neg_zeros[..len], block).to_bits(),
                    "signed-zero mismatch for len={len}, block={block}"
                );
            }
        }
    }

    #[test]
    fn preserve_zero_sign() {
        assert_eq!(array_sum(&[], 0).to_bits(), 0.0_f64.to_bits());
        for width in [1, 7, 8, 9, 127, 128, 129] {
            assert_eq!(
                array_sum(&[-0.; 129][..width], 0).to_bits(),
                (-0.0_f64).to_bits()
            );
        }
    }
}
