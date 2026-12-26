//! Empirical tail masses for ECOD and COPOD. Equal values count towards
//! both tails. Query rows retain the digest's zero padding because its
//! length determines the order of the pairwise reduction.

use crate::reduction::array_sum;

/// One sorted reference column per feature. The caller retains arrival
/// order for expiration, moment refreshes and portable checkpoints.
#[derive(Debug)]
pub struct WindowRanks {
    rows: Vec<Vec<f64>>,
}

impl WindowRanks {
    /// Start empty or restore sorted columns from a checkpoint.
    ///
    /// # Errors
    /// Columns must be sorted, finite and of equal length.
    pub fn new(rows: Vec<Vec<f64>>) -> Result<Self, &'static str> {
        if rows.is_empty()
            || rows.iter().any(|row| {
                row.len() != rows[0].len() || !row.is_sorted() || !row.iter().all(|v| v.is_finite())
            })
        {
            return Err("invalid sorted window");
        }
        Ok(Self { rows })
    }

    /// The occupied values in each column.
    #[must_use]
    pub fn rows(&self) -> &[Vec<f64>] {
        &self.rows
    }

    /// Insert a sample, removing the oldest sample when the window is full.
    ///
    /// # Errors
    /// Reject mismatched or invalid events before mutating any column.
    pub fn learn(&mut self, values: &[f64], old: Option<&[f64]>) -> Result<(), &'static str> {
        if values.len() != self.rows.len() || !values.iter().all(|v| v.is_finite()) {
            return Err("invalid window sample");
        }
        if let Some(leaving) = old {
            if leaving.len() != values.len()
                || self
                    .rows
                    .iter()
                    .zip(leaving)
                    .any(|(row, v)| row.get(row.partition_point(|x| x < v)) != Some(v))
            {
                return Err("expired sample missing from window");
            }
        }
        for (i, (row, &value)) in self.rows.iter_mut().zip(values).enumerate() {
            if let Some(leaving) = old {
                row.remove(row.partition_point(|&x| x < leaving[i]));
            }
            row.insert(row.partition_point(|&x| x < value), value);
        }
        Ok(())
    }

    /// Counts at most and at least the candidate, including ties.
    ///
    /// # Errors
    /// The query must have one value per column.
    pub fn masses(&self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        if x.len() != self.rows.len() {
            return Err("incompatible tail query");
        }
        Ok(self
            .rows
            .iter()
            .zip(x)
            .map(|(row, &value)| {
                let at_most = row.partition_point(|&v| v <= value);
                let below = row.partition_point(|&v| v < value);
                (at_most as f64, (row.len() - below) as f64)
            })
            .unzip())
    }
}

/// A digest centroid in the same column order as `_Centroids.arrays`.
#[derive(Clone, Copy, Debug)]
pub struct Centroid {
    mean: f64,
    weight: f64,
    low: f64,
    high: f64,
    low_weight: f64,
    high_weight: f64,
    m2: f64,
}

impl From<[f64; 7]> for Centroid {
    fn from([mean, weight, low, high, low_weight, high_weight, m2]: [f64; 7]) -> Self {
        Self {
            mean,
            weight,
            low,
            high,
            low_weight,
            high_weight,
            m2,
        }
    }
}

impl Centroid {
    /// Return the serialized columns.
    #[must_use]
    pub fn columns(self) -> [f64; 7] {
        [
            self.mean,
            self.weight,
            self.low,
            self.high,
            self.low_weight,
            self.high_weight,
            self.m2,
        ]
    }

    #[allow(clippy::float_cmp, reason = "exact ties share the same endpoint atom")]
    fn absorb(&mut self, next: Self) {
        let delta = next.mean - self.mean;
        let combined = self.weight + next.weight;
        self.m2 += next.m2 + delta * delta * self.weight * next.weight / combined;
        self.weight = combined;
        self.mean += delta * next.weight / combined;
        if next.low < self.low {
            self.low = next.low;
            self.low_weight = next.low_weight;
        } else if next.low == self.low {
            self.low_weight += next.low_weight;
        }
        if next.high > self.high {
            self.high = next.high;
            self.high_weight = next.high_weight;
        } else if next.high == self.high {
            self.high_weight += next.high_weight;
        }
    }
}

/// Greedy k2 compression in the supplied stable sort order. `growth` is
/// `exp(step)` computed by the same libm as the Python implementation.
pub fn compress(points: &mut Vec<Centroid>, total: f64, growth: f64) {
    if points.len() <= 1 || total <= 0.0 {
        return;
    }
    let mut out = 0;
    let mut done = 0.0;
    let mut limit = 0.0;
    for i in 1..points.len() {
        let next = points[i];
        if done + points[out].weight + next.weight <= limit {
            points[out].absorb(next);
        } else {
            done += points[out].weight;
            let q = done / total;
            let next_limit = if q <= 0.0 {
                0.0
            } else if q >= 1.0 {
                1.0
            } else {
                let odds = q / (1.0 - q) * growth;
                odds / (1.0 + odds)
            };
            limit = next_limit * total;
            out += 1;
            points[out] = next;
        }
    }
    points.truncate(out + 1);
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    low: f64,
    high: f64,
    low_atom: f64,
    high_atom: f64,
    interior: f64,
    start: f64,
    end: f64,
}

impl From<Centroid> for Interval {
    #[allow(clippy::float_cmp, reason = "point masses have identical endpoints")]
    fn from(c: Centroid) -> Self {
        let high_atom = if c.low == c.high { 0.0 } else { c.high_weight };
        let interior = (c.weight - c.low_weight - high_atom).max(0.0);
        let has_interior = interior > 1e-12 * c.weight;
        let safe = if has_interior { interior } else { 1.0 };
        let center = if has_interior {
            (c.weight * c.mean - c.low_weight * c.low - high_atom * c.high) / safe
        } else {
            c.mean
        };
        let square = |x: f64| x * x;
        let spread = c.m2
            - c.low_weight * square(c.low - c.mean)
            - high_atom * square(c.high - c.mean)
            - interior * square(center - c.mean);
        let half = (3.0 * if spread < 0.0 { 0.0 } else { spread } / safe).sqrt();
        let clip = |v: f64| {
            if v < c.low {
                c.low
            } else if v > c.high {
                c.high
            } else {
                v
            }
        };
        Self {
            low: c.low,
            high: c.high,
            low_atom: c.low_weight,
            high_atom,
            interior: if has_interior { interior } else { 0.0 },
            start: clip(center - half),
            end: clip(center + half),
        }
    }
}

impl Interval {
    fn masses(self, x: f64) -> (f64, f64) {
        let (below, above) = if self.end > self.start {
            let span = self.end - self.start;
            (
                ((x - self.start) / span).clamp(0.0, 1.0),
                ((self.end - x) / span).clamp(0.0, 1.0),
            )
        } else {
            (f64::from(self.start <= x), f64::from(self.start >= x))
        };
        let left = self.low_atom * f64::from(self.low <= x)
            + self.high_atom * f64::from(self.high <= x)
            + self.interior * below;
        let right = self.low_atom * f64::from(self.low >= x)
            + self.high_atom * f64::from(self.high >= x)
            + self.interior * above;
        (left, right)
    }
}

/// Precomputed endpoint atoms and interior intervals for a sketch query.
#[derive(Debug)]
pub struct DigestIndex {
    features: Vec<Vec<Interval>>,
    width: usize,
}

impl DigestIndex {
    /// Build the derived query index after a merge, rescaling or restore.
    #[must_use]
    pub fn new(centroids: Vec<Vec<Centroid>>) -> Self {
        let width = centroids
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or_default()
            .max(1);
        let features = centroids
            .into_iter()
            .map(|row| row.into_iter().map(Interval::from).collect())
            .collect();
        Self { features, width }
    }

    /// Tail masses of the compressed portion, before the pending buffer
    /// and common weight normalization.
    ///
    /// # Errors
    /// Reject a query with a mismatched feature count.
    pub fn masses(&self, x: &[f64], block: usize) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        if self.features.len() != x.len() {
            return Err("incompatible tail query");
        }
        let mut left = vec![0.0; self.width];
        let mut right = vec![0.0; self.width];
        Ok(self
            .features
            .iter()
            .zip(x)
            .map(|(items, &value)| {
                for (i, &item) in items.iter().enumerate() {
                    (left[i], right[i]) = item.masses(value);
                }
                left[items.len()..].fill(0.0);
                right[items.len()..].fill(0.0);
                (array_sum(&left, block), array_sum(&right, block))
            })
            .unzip())
    }
}

/// Central moment sums for one feature.
#[derive(Clone, Copy, Debug)]
pub struct Moments {
    /// Mean.
    pub mean: f64,
    /// Sum of squared deviations.
    pub m2: f64,
    /// Sum of cubed deviations.
    pub m3: f64,
}

impl Moments {
    /// Combine with one unit-weight sample. The cube is supplied by the
    /// caller to preserve `NumPy` vector power rounding at a skewness tie.
    #[must_use]
    pub fn augmented(self, weight: f64, delta: f64, cube: f64) -> Self {
        let total = weight + 1.0;
        Self {
            mean: self.mean + delta / total,
            m2: self.m2 + delta * delta * weight / total,
            m3: self.m3 + cube * weight * (weight - 1.0) / (total * total)
                - 3.0 * delta * self.m2 / total,
        }
    }

    /// The skew sign, with the same resolution test for a constant column.
    #[must_use]
    pub fn sign(self, weight: f64) -> f64 {
        let threshold = 1e-15 * self.mean;
        if self.m2 / weight <= threshold * threshold || self.m3 == 0.0 {
            0.0
        } else {
            self.m3.signum()
        }
    }
}

/// Tail aggregation convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Aggregation {
    /// The largest of three totals, choosing the first in a tie.
    Paper,
    /// ECOD per-coordinate maxima.
    Ecod,
    /// COPOD per-coordinate maxima.
    Copod,
}

/// Aggregate negative log tails and return the individual feature terms.
///
/// # Errors
/// Both tails and the skew signs must have the same feature count.
pub fn aggregate(
    mut left: Vec<f64>,
    mut right: Vec<f64>,
    signs: &[f64],
    mode: Aggregation,
    block: usize,
) -> Result<(f64, Vec<f64>), &'static str> {
    if left.len() != right.len() || left.len() != signs.len() {
        return Err("incompatible tail vectors");
    }
    let mut terms = Vec::with_capacity(left.len());
    for ((l, r), &sign) in left.iter_mut().zip(&mut right).zip(signs) {
        *l = -*l;
        *r = -*r;
        let skewed = if sign < 0.0 {
            *l
        } else if mode == Aggregation::Paper || sign > 0.0 {
            *r
        } else {
            *l + *r
        };
        let maximum = |a: f64, b: f64| if a.is_nan() || a > b { a } else { b };
        terms.push(match mode {
            Aggregation::Paper => skewed,
            Aggregation::Ecod => maximum(skewed, maximum(*l, *r)),
            Aggregation::Copod => maximum(skewed, 0.5 * (*l + *r)),
        });
    }
    if mode != Aggregation::Paper {
        return Ok((array_sum(&terms, block), terms));
    }
    let mut best = (array_sum(&left, block), left);
    for candidate in [right, terms] {
        let total = array_sum(&candidate, block);
        if !best.0.is_nan() && (total.is_nan() || total > best.0) {
            best = (total, candidate);
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_window_maintains_ties() {
        let mut window = WindowRanks::new(vec![vec![0., 1., 1.], vec![2., 3., 5.]]).unwrap();
        assert_eq!(
            window.masses(&[1., 4.]).unwrap(),
            (vec![3., 2.], vec![2., 1.])
        );
        assert!(window.learn(&[0., 3.], Some(&[0., 4.])).is_err());
        window.learn(&[2., 3.], Some(&[0., 5.])).unwrap();
        assert_eq!(window.rows(), &[vec![1., 1., 2.], vec![2., 3., 3.]]);
    }

    #[test]
    fn atoms_and_interior_are_counted_separately() {
        let index = DigestIndex::new(vec![vec![Centroid::from([1., 4., 0., 2., 1., 1., 2.5])]]);
        assert_eq!(index.masses(&[0.], 0).unwrap(), (vec![1.], vec![4.]));
        assert_eq!(index.masses(&[1.], 0).unwrap(), (vec![2.], vec![2.]));
        assert_eq!(index.masses(&[2.], 0).unwrap(), (vec![4.], vec![1.]));
    }

    #[test]
    fn paper_ties_keep_left_terms() {
        let (score, terms) = aggregate(
            vec![-2., -1.],
            vec![-1., -2.],
            &[0., 0.],
            Aggregation::Paper,
            0,
        )
        .unwrap();
        assert_eq!((score, terms), (3., vec![2., 1.]));
    }
}
