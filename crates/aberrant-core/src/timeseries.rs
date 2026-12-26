//! Sliding statistics and distance screens for matrix profiles and DAMP.
//! The FFT and the final candidate norms stay in the reference implementation.

pub mod damp;
pub mod profile;

use crate::reduction::array_sum;

fn max_abs(data: &[f64]) -> f64 {
    data.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()))
}

// frexp exponent of the greatest finite magnitude, including subnormals.
fn exponent(magnitude: f64) -> i32 {
    let bits = magnitude.to_bits();
    let field = (bits >> 52) as i32;
    if field != 0 {
        field - 1022
    } else if bits == 0 {
        0
    } else {
        63 - bits.leading_zeros() as i32 - 1073
    }
}

fn pow2(shift: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&shift));
    f64::from_bits(((shift + 1023) as u64) << 52)
}

// Multiply by an exact power of two, even when the factor alone would
// underflow or overflow. Leave at least 54 bits for the final downward
// step so a subnormal result is rounded only once.
fn scale(mut value: f64, shift: i32) -> f64 {
    let mut remaining = shift.clamp(-2200, 2200);
    while remaining > 1023 {
        value *= pow2(1023);
        remaining -= 1023;
    }
    while remaining < -1022 {
        value *= pow2(-968);
        remaining += 968;
    }
    value * pow2(remaining)
}

/// Scale relative to the first value, subtract the mean offset and return
/// both parameters for later normalization. The caller takes the BLAS norm.
///
/// # Errors
/// A window must contain at least one observation.
pub fn center(values: &mut [f64], block: usize) -> Result<(i32, f64), &'static str> {
    let exp = exponent(max_abs(values));
    let origin = scale(*values.first().ok_or("empty window")?, -exp);
    for value in values.iter_mut() {
        *value = scale(*value, -exp) - origin;
    }
    let mean = array_sum(values, block) / values.len() as f64;
    for value in values {
        *value -= mean;
    }
    Ok((exp, mean))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_power_of_two_rescaling() {
        for (x, e) in [
            (0., 0),
            (1., 1),
            (8., 4),
            (f64::MAX, 1024),
            (f64::MIN_POSITIVE, -1021),
            (f64::from_bits(1), -1073),
            (f64::from_bits(7), -1071),
        ] {
            assert_eq!(exponent(x), e);
            assert_eq!(scale(scale(x, -e), e).to_bits(), x.to_bits());
        }
        assert_eq!(scale(1.0, -1075).to_bits(), 0);
        assert_eq!(scale(3.0, -1075).to_bits(), 2);
        assert_eq!(scale(-0.0, 1700).to_bits(), (-0.0_f64).to_bits());
    }
}
