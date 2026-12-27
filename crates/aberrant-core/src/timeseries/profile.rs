//! Candidate screening for rolling univariate and multivariate profiles.
//! Scale each channel independently and retain every start whose lower
//! bound overlaps the best upper bound. `NumPy` refines those starts exactly.

use super::{exponent, max_abs, scale};
use std::collections::VecDeque;

/// Bounded, chronological row storage. No allocation proportional to a
/// user-supplied capacity is made before learning the observations.
#[derive(Debug)]
pub struct Rows {
    values: VecDeque<f64>,
    width: usize,
    capacity: usize,
}

impl Rows {
    /// Start empty with fixed row width and maximum number of rows.
    ///
    /// # Errors
    /// The dimensions must be nonzero.
    pub fn new(width: usize, capacity: usize) -> Result<Self, &'static str> {
        if width == 0 || capacity == 0 {
            return Err("invalid history dimensions");
        }
        Ok(Self {
            values: VecDeque::new(),
            width,
            capacity,
        })
    }

    /// The number of retained rows.
    #[must_use]
    pub fn count(&self) -> usize {
        self.values.len() / self.width
    }

    /// Append a row, evicting the oldest only after validating the row.
    ///
    /// # Errors
    /// Appended rows must have the configured width.
    pub fn append(&mut self, values: &[f64]) -> Result<(), &'static str> {
        if values.len() != self.width {
            return Err("incorrect history row width");
        }
        if self.count() == self.capacity {
            self.values.drain(..self.width);
        }
        self.values.extend(values);
        Ok(())
    }

    /// Read a contiguous row range in chronological order.
    ///
    /// # Errors
    /// The requested rows must all be present.
    pub fn rows(&self, start: usize, count: usize) -> Result<Vec<f64>, &'static str> {
        if start > self.count() || count > self.count() - start {
            return Err("invalid history slice");
        }
        Ok(self
            .values
            .range(start * self.width..(start + count) * self.width)
            .copied()
            .collect())
    }
}

/// Parameters common to every start in a channel's convolution.
#[derive(Clone, Copy, Debug)]
pub struct Screen {
    /// Power-of-two scaling exponent of the reference series.
    pub exponent: i32,
    /// Length of the candidate subsequence.
    pub length: usize,
    /// FFT and moment rounding allowance.
    pub rounding: f64,
    /// Absolute product error.
    pub product_error: f64,
}

/// Prepare the two inputs to the reference real FFT. Return the transformed
/// query in forward order for reductions and reverse it only for convolution.
///
/// # Errors
/// A nonempty query must fit in the series. A constant normalized query
/// uses the separate constant-distance rule.
pub fn transform(
    series: &mut [f64],
    query: &mut [f64],
    stats: (i32, f64, f64),
    normalize: bool,
) -> Result<Screen, &'static str> {
    let n = series.len();
    let m = query.len();
    if m < 2 || n < m || !(-1073..=1024).contains(&stats.0) || (normalize && stats.2 == 0.0) {
        return Err("invalid profile query");
    }
    let mut exp = exponent(max_abs(series));
    if !normalize {
        exp = exp.max(stats.0);
    }
    let origin = scale(series[0], -exp);
    for value in series.iter_mut() {
        *value = scale(*value, -exp) - origin;
    }
    if normalize {
        let start = scale(query[0], -stats.0);
        for value in query.iter_mut() {
            *value = ((scale(*value, -stats.0) - start) - stats.1) / stats.2;
        }
    } else {
        for value in query.iter_mut() {
            *value = scale(*value, -exp) - origin;
        }
    }
    let depth = (usize::BITS - (n + m - 2).leading_zeros()).max(1);
    let rounding = 64.0 * f64::EPSILON * (m as f64 + f64::from(depth));
    let product_error =
        rounding * ((n as f64) * (m as f64)).sqrt() * max_abs(series) * max_abs(query);
    Ok(Screen {
        exponent: exp,
        length: m,
        rounding,
        product_error,
    })
}

/// The reduction of the transformed query required by the distance measure.
#[derive(Clone, Copy, Debug)]
pub enum Query {
    /// Sum of normalized values for covariance correction.
    Normalized(f64),
    /// Dot product of the scaled raw query with itself.
    Raw(f64),
}

impl Screen {
    /// Conservative squared-distance intervals after convolution. Joint
    /// profiles compare distances across channels and need outward rounding
    /// at both the square root and the rescaling step.
    ///
    /// # Errors
    /// Validate channel, window and product shapes before indexing.
    pub fn bounds(
        self,
        centered: &[f64],
        stats: &[f64],
        products: &[f64],
        reduction: Query,
        joint: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        if self.length < 2
            || !(-1073..=1024).contains(&self.exponent)
            || centered.len().checked_sub(self.length).map(|k| k + 1) != Some(products.len())
            || products.len().checked_mul(3) != Some(stats.len())
        {
            return Err("invalid distance profile dimensions");
        }
        let m = self.length as f64;
        let exponent = if matches!(reduction, Query::Normalized(_)) {
            0
        } else {
            self.exponent
        };
        let mut lower = Vec::with_capacity(products.len());
        let mut upper = Vec::with_capacity(products.len());
        for ((&origin, window), &product) in
            centered.iter().zip(stats.chunks_exact(3)).zip(products)
        {
            let shift = (window[0] as i32).clamp(-1073, 1024) - self.exponent;
            let mean = origin + scale(window[1], shift);
            let deviation = scale(window[2], shift);
            let (squared, error) = match reduction {
                Query::Normalized(_) if window[2] == 0.0 => (m, 0.0),
                Query::Normalized(sum) => {
                    let covariance = product - mean * sum;
                    (
                        2.0 * m - 2.0 * covariance / deviation,
                        2.0 * self.product_error / deviation + self.rounding * m,
                    )
                }
                Query::Raw(energy) => {
                    let reference = m * (deviation * deviation + mean * mean);
                    (
                        reference + energy - 2.0 * product,
                        (2.0 * self.product_error + self.rounding * (reference + energy))
                            .max(f64::MIN_POSITIVE),
                    )
                }
            };
            let (lo, hi) = if !squared.is_finite() || !error.is_finite() || squared < -error {
                (0.0, f64::INFINITY)
            } else {
                let lo = (squared - error).max(0.0);
                let hi = (squared + error).max(0.0);
                if joint {
                    rescale(lo, hi, exponent)
                } else {
                    (lo, hi)
                }
            };
            lower.push(lo);
            upper.push(hi);
        }
        Ok((lower, upper))
    }
}

// Bounds are nonnegative. One representable step towards the outside
// includes a possible rounding error in each operation. Keep zero at zero.
fn rescale(lower: f64, upper: f64, exp: i32) -> (f64, f64) {
    fn down(v: f64) -> f64 {
        if v.is_finite() {
            f64::from_bits(v.abs().to_bits().saturating_sub(1))
        } else {
            0.0
        }
    }
    fn up(v: f64) -> f64 {
        if v.is_finite() {
            f64::from_bits(v.abs().to_bits() + 1)
        } else {
            f64::INFINITY
        }
    }
    let lo = down(scale(down(lower.sqrt()), exp));
    let hi = up(scale(up(upper.sqrt()), exp));
    if hi.is_finite() {
        (lo, hi)
    } else {
        (0.0, f64::INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_retains_row_order_across_eviction() {
        let mut history = Rows::new(2, 2).unwrap();
        for row in [[1., 2.], [3., 4.], [5., 6.]] {
            history.append(&row).unwrap();
        }
        assert!(history.append(&[0.]).is_err());
        assert_eq!(history.rows(0, 2).unwrap(), vec![3., 4., 5., 6.]);
        assert_eq!(history.rows(1, 1).unwrap(), vec![5., 6.]);
        assert!(history.rows(1, 2).is_err());
    }

    #[test]
    fn joint_bounds_enclose_zero_and_overflow() {
        assert_eq!(rescale(-0., -0., 0), (0., f64::from_bits(2)));
        assert_eq!(rescale(1., f64::MAX, 1024), (0., f64::INFINITY));
    }

    #[test]
    fn invalid_fft_products_keep_candidates() {
        let mut series = [1., 2., 3.];
        let screen = transform(&mut series, &mut [1., 2.], (2, 0.125, 0.125), true).unwrap();
        let stats = [2., 0.125, 0.125, 2., 0., 0.];
        let (lo, hi) = screen
            .bounds(
                &series,
                &stats,
                &[f64::NAN, 0.],
                Query::Normalized(0.),
                true,
            )
            .unwrap();
        assert_eq!((lo[0], hi[0]), (0., f64::INFINITY));
        assert!(lo[1] < 2.0_f64.sqrt() && hi[1] > 2.0_f64.sqrt());
        assert!(
            screen
                .bounds(&series, &stats, &[], Query::Raw(0.), false)
                .is_err()
        );
    }
}
