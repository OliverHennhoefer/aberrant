//! Empirical tail masses for ECOD and COPOD. Equal values count towards
//! both tails. Query rows retain the digest's zero padding because its
//! length determines the order of the pairwise reduction.

use crate::reduction::{array_sum, map_sum};

/// One sorted reference column per feature. The caller retains arrival
/// order for expiration, moment refreshes and portable checkpoints.
#[derive(Debug)]
pub struct WindowRanks {
    rows: Vec<Vec<f64>>,
    removals: Vec<usize>,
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
        let removals = Vec::with_capacity(rows.len());
        Ok(Self { rows, removals })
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
            if leaving.len() != values.len() {
                return Err("expired sample missing from window");
            }
            self.removals.clear();
            for (row, v) in self.rows.iter().zip(leaving) {
                let removal = row.partition_point(|x| x < v);
                if row.get(removal) != Some(v) {
                    return Err("expired sample missing from window");
                }
                self.removals.push(removal);
            }
            for ((row, &removal), &value) in self.rows.iter_mut().zip(&self.removals).zip(values) {
                let insertion = row.partition_point(|&x| x < value);
                if insertion <= removal {
                    row.copy_within(insertion..removal, insertion + 1);
                    row[insertion] = value;
                } else {
                    row.copy_within(removal + 1..insertion, removal);
                    row[insertion - 1] = value;
                }
            }
        } else {
            for (row, &value) in self.rows.iter_mut().zip(values) {
                row.insert(row.partition_point(|&x| x < value), value);
            }
        }
        Ok(())
    }

    /// Write counts at most and at least the candidate, including ties.
    ///
    /// # Errors
    /// The query and output slices must have one value per column.
    pub fn masses_into(
        &self,
        x: &[f64],
        left: &mut [f64],
        right: &mut [f64],
    ) -> Result<(), &'static str> {
        let n = self.rows.len();
        if x.len() != n || left.len() != n || right.len() != n {
            return Err("incompatible tail query");
        }
        for (((row, &value), l), r) in self.rows.iter().zip(x).zip(left).zip(right) {
            let below = row.partition_point(|&v| v < value);
            let at_most = below + row[below..].partition_point(|&v| v <= value);
            *l = at_most as f64;
            *r = (row.len() - below) as f64;
        }
        Ok(())
    }

    /// Counts at most and at least the candidate, including ties.
    ///
    /// # Errors
    /// The query must have one value per column.
    pub fn masses(&self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        let n = self.rows.len();
        if x.len() != n {
            return Err("incompatible tail query");
        }
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        self.masses_into(x, &mut left, &mut right)?;
        Ok((left, right))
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

fn sum_pair_row(items: &[Interval], start: usize, end: usize, x: f64) -> (f64, f64) {
    if start >= items.len() {
        return (0.0, 0.0);
    }
    let n = end - start;
    if n < 8 {
        let mut left = 0.0;
        let mut right = 0.0;
        for item in items.iter().take(end).skip(start) {
            let (l, r) = item.masses(x);
            left += l;
            right += r;
        }
        return (left, right);
    }
    pairwise_pair(items, start, end, x)
}

fn pairwise_pair(items: &[Interval], start: usize, end: usize, x: f64) -> (f64, f64) {
    if start >= items.len() {
        return (0.0, 0.0);
    }
    let n = end - start;
    if n > 128 {
        let mid = start + ((n / 2) & !7);
        let (l0, r0) = pairwise_pair(items, start, mid, x);
        let (l1, r1) = pairwise_pair(items, mid, end, x);
        return (l0 + l1, r0 + r1);
    }
    let mut partial_l = [-0.0; 8];
    let mut partial_r = [-0.0; 8];
    let full_end = start + (n & !7);
    let mut idx = start;
    while idx < full_end && idx + 8 <= items.len() {
        for lane in 0..8 {
            let (l, r) = items[idx + lane].masses(x);
            partial_l[lane] += l;
            partial_r[lane] += r;
        }
        idx += 8;
    }
    if idx < full_end {
        for lane in 0..8 {
            if let Some(item) = items.get(idx + lane) {
                let (l, r) = item.masses(x);
                partial_l[lane] += l;
                partial_r[lane] += r;
            } else {
                partial_l[lane] += 0.0;
                partial_r[lane] += 0.0;
            }
        }
        idx += 8;
    }
    if idx < full_end {
        for lane in 0..8 {
            partial_l[lane] += 0.0;
            partial_r[lane] += 0.0;
        }
    }
    let mut left = (partial_l[0] + partial_l[1]) + (partial_l[2] + partial_l[3]);
    left += (partial_l[4] + partial_l[5]) + (partial_l[6] + partial_l[7]);
    let mut right = (partial_r[0] + partial_r[1]) + (partial_r[2] + partial_r[3]);
    right += (partial_r[4] + partial_r[5]) + (partial_r[6] + partial_r[7]);
    for item in items.iter().take(end).skip(full_end) {
        let (l, r) = item.masses(x);
        left += l;
        right += r;
    }
    if end > full_end.max(items.len()) {
        left += 0.0;
        right += 0.0;
    }
    (left, right)
}

fn padded_pair_sum(items: &[Interval], width: usize, x: f64, block: usize) -> (f64, f64) {
    if width == 0 {
        return (0.0, 0.0);
    }
    if block != 0 && block < width {
        let mut left = 0.0;
        let mut right = 0.0;
        let mut start = 0;
        while start < width {
            let end = (start + block).min(width);
            let (l, r) = sum_pair_row(items, start, end, x);
            left += l;
            right += r;
            start = end;
        }
        return (left, right);
    }
    sum_pair_row(items, 0, width, x)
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

    /// Number of indexed features.
    #[must_use]
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Whether the index has no features.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Write tail masses of the compressed portion into caller buffers,
    /// before the pending buffer and common weight normalization.
    ///
    /// # Errors
    /// Reject a query or output slices with a mismatched feature count.
    pub fn masses_into(
        &self,
        x: &[f64],
        left: &mut [f64],
        right: &mut [f64],
        block: usize,
    ) -> Result<(), &'static str> {
        let n = self.features.len();
        if x.len() != n || left.len() != n || right.len() != n {
            return Err("incompatible tail query");
        }
        for (((items, &value), l), r) in self.features.iter().zip(x).zip(left).zip(right) {
            (*l, *r) = padded_pair_sum(items, self.width, value, block);
        }
        Ok(())
    }

    /// Tail masses of the compressed portion, before the pending buffer
    /// and common weight normalization.
    ///
    /// # Errors
    /// Reject a query with a mismatched feature count.
    pub fn masses(&self, x: &[f64], block: usize) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        let n = self.features.len();
        if n != x.len() {
            return Err("incompatible tail query");
        }
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        self.masses_into(x, &mut left, &mut right, block)?;
        Ok((left, right))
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

fn reduce_terms(n: usize, block: usize, term: impl Fn(usize) -> f64) -> f64 {
    if n < 8 {
        return (0..n).map(term).sum();
    }
    if n <= 128 {
        let mut buf = [0.0; 128];
        for (i, slot) in buf[..n].iter_mut().enumerate() {
            *slot = term(i);
        }
        return array_sum(&buf[..n], block);
    }
    let buf: Vec<f64> = (0..n).map(term).collect();
    array_sum(&buf, block)
}

/// Aggregate negative log tails, optionally writing individual feature terms.
///
/// # Errors
/// Both tails, the skew signs, and any output slice must have the same feature count.
pub fn aggregate_into(
    left: &[f64],
    right: &[f64],
    signs: &[f64],
    mode: Aggregation,
    block: usize,
    terms: Option<&mut [f64]>,
) -> Result<f64, &'static str> {
    let n = left.len();
    if n != right.len() || n != signs.len() || terms.as_ref().is_some_and(|out| out.len() != n) {
        return Err("incompatible tail vectors");
    }
    let term_at = |i: usize| {
        let nl = -left[i];
        let nr = -right[i];
        let sign = signs[i];
        let skewed = if sign < 0.0 {
            nl
        } else if mode == Aggregation::Paper || sign > 0.0 {
            nr
        } else {
            nl + nr
        };
        let maximum = |a: f64, b: f64| if a.is_nan() || a > b { a } else { b };
        match mode {
            Aggregation::Paper => skewed,
            Aggregation::Ecod => maximum(skewed, maximum(nl, nr)),
            Aggregation::Copod => maximum(skewed, 0.5 * (nl + nr)),
        }
    };
    if mode != Aggregation::Paper {
        if let Some(out) = terms {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = term_at(i);
            }
            return Ok(array_sum(out, block));
        }
        return Ok(reduce_terms(n, block, term_at));
    }
    let left_total = map_sum(left, block, |x| -x);
    let right_total = map_sum(right, block, |x| -x);
    let skew_total = reduce_terms(n, block, term_at);
    let mut best = (0, left_total);
    for (candidate, total) in [(1, right_total), (2, skew_total)] {
        if !best.1.is_nan() && (total.is_nan() || total > best.1) {
            best = (candidate, total);
        }
    }
    if let Some(out) = terms {
        match best.0 {
            0 => {
                for (slot, &l) in out.iter_mut().zip(left) {
                    *slot = -l;
                }
            }
            1 => {
                for (slot, &r) in out.iter_mut().zip(right) {
                    *slot = -r;
                }
            }
            _ => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = term_at(i);
                }
            }
        }
    }
    Ok(best.1)
}

/// Aggregate negative log tails and return the individual feature terms.
///
/// # Errors
/// Both tails and the skew signs must have the same feature count.
#[allow(
    clippy::needless_pass_by_value,
    reason = "preserve existing public signature while delegating to aggregate_into"
)]
pub fn aggregate(
    left: Vec<f64>,
    right: Vec<f64>,
    signs: &[f64],
    mode: Aggregation,
    block: usize,
) -> Result<(f64, Vec<f64>), &'static str> {
    let n = left.len();
    if n != right.len() || n != signs.len() {
        return Err("incompatible tail vectors");
    }
    let mut terms = vec![0.0; n];
    let score = aggregate_into(&left, &right, signs, mode, block, Some(&mut terms))?;
    Ok((score, terms))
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
        assert_eq!(window.rows(), &[vec![0., 1., 1.], vec![2., 3., 5.]]);
        window.learn(&[2., 3.], Some(&[0., 5.])).unwrap();
        assert_eq!(window.rows(), &[vec![1., 1., 2.], vec![2., 3., 3.]]);
        window.learn(&[0., 6.], Some(&[2., 2.])).unwrap();
        assert_eq!(window.rows(), &[vec![0., 1., 1.], vec![3., 3., 6.]]);
        let mut left = [0.0; 2];
        let mut right = [0.0; 2];
        window
            .masses_into(&[1., 3.], &mut left, &mut right)
            .unwrap();
        assert_eq!((left, right), ([3., 2.], [2., 3.]));
    }

    #[test]
    fn atoms_and_interior_are_counted_separately() {
        let index = DigestIndex::new(vec![vec![Centroid::from([1., 4., 0., 2., 1., 1., 2.5])]]);
        assert_eq!(index.masses(&[0.], 0).unwrap(), (vec![1.], vec![4.]));
        assert_eq!(index.masses(&[1.], 0).unwrap(), (vec![2.], vec![2.]));
        assert_eq!(index.masses(&[2.], 0).unwrap(), (vec![4.], vec![1.]));
    }

    #[test]
    fn padded_pair_sum_matches_array_sum() {
        let large = 2_f64.powi(54);
        let pattern = [large, 1., 1., -large, 1., 1., 1.];
        for width in [0, 1, 7, 8, 9, 128, 129, 257] {
            for len in [0, 1, 7, 8, 15, width].into_iter().filter(|&l| l <= width) {
                let items: Vec<Interval> = (0..len)
                    .map(|i| {
                        let w = pattern[i % pattern.len()].abs();
                        Interval::from(Centroid::from([0., w, 0., 0., w, 0., 0.]))
                    })
                    .collect();
                let mut padded_l = vec![0.0; width];
                let mut padded_r = vec![0.0; width];
                for (i, item) in items.iter().enumerate() {
                    (padded_l[i], padded_r[i]) = item.masses(0.0);
                }
                for block in [0, 16, 64] {
                    let expected = (array_sum(&padded_l, block), array_sum(&padded_r, block));
                    let actual = padded_pair_sum(&items, width, 0.0, block);
                    assert_eq!(actual.0.to_bits(), expected.0.to_bits());
                    assert_eq!(actual.1.to_bits(), expected.1.to_bits());
                }
            }
        }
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
        let score_only = aggregate_into(
            &[-2., -1.],
            &[-1., -2.],
            &[0., 0.],
            Aggregation::Paper,
            0,
            None,
        )
        .unwrap();
        assert_eq!(score_only, 3.);
    }
}
