//! Streaming graph detectors. The caller validates event fields and owns
//! the arbitrary-precision clock. Each bucket change is one rollover,
//! regardless of the size of the timestamp gap.

pub mod anoedge;
pub mod isconna;
pub mod midas;
pub mod streamspot;

use crate::rng::Rng;

/// Draw all multipliers before all offsets, in the same order as the
/// two calls to Python's `Rng.integers`.
fn hash_parameters(seed: u64, count: usize, modulus: u64) -> Result<Vec<(u64, u64)>, &'static str> {
    let mut rng = Rng::new(seed);
    let mut pairs = reserve(count)?;
    let range = modulus.max(2) - 1;
    pairs.extend((0..count).map(|_| (1 + rng.below(range), 0)));
    for (_, offset) in &mut pairs {
        *offset = rng.below(modulus);
    }
    Ok(pairs)
}

/// The caller can reduce arbitrarily large or negative identifiers modulo
/// the sketch size first. Use a wide intermediate even for small residues.
fn bucket(value: usize, (multiplier, offset): (u64, u64), size: usize) -> usize {
    ((value as u128 * u128::from(multiplier) + u128::from(offset)) % size as u128) as usize
}

fn valid_counts(values: &[f64]) -> bool {
    values.iter().all(|&v| v.is_finite() && v >= 0.0)
}

/// The dimensions come from Python. Check the byte size for each element
/// type, including keys and submatrices that can be larger than a count.
fn reserve<T>(len: usize) -> Result<Vec<T>, &'static str> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| "Graph sketch dimensions too large")?;
    Ok(values)
}

fn table<T: Clone>(dimensions: &[usize], decay: f64, initial: T) -> Result<Vec<T>, &'static str> {
    if !(0.0 < decay && decay <= 1.0) {
        return Err("time_decay_factor must be in (0, 1]");
    }
    let len = dimensions
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0)
        .ok_or("Invalid graph sketch dimensions")?;
    let mut values = reserve(len)?;
    values.resize(len, initial);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_dimensions_return_errors_before_initialization() {
        assert!(midas::Midas::new(usize::MAX, 2, 1.0, true, 0).is_err());
        assert!(isconna::Isconna::new(1, usize::MAX, 1.0, false, 0).is_err());
        assert!(anoedge::AnoEdgeL::new(0, 2, 1, 1, 1.0, 0).is_err());
        assert!(streamspot::StreamSpot::new(usize::MAX, 1, 1, 1, 0).is_err());
        assert!(hash_parameters(0, isize::MAX as usize / 16 + 1, 7).is_err());
    }
}
