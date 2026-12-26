//! AnoEdge-L local dense-submatrix detection.

use std::collections::HashSet;

use super::{bucket, hash_parameters, reserve, table};

/// Python 3.12+ uses Neumaier summation for `sum` of Python floats. The
/// summation order affects strict density comparisons, and hence later edges.
fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut high, mut low) = (0.0_f64, 0.0);
    for value in values {
        let next = high + value;
        if next.is_finite() {
            low += if high.abs() >= value.abs() {
                (high - next) + value
            } else {
                (value - next) + high
            };
        } else {
            low = 0.0;
        }
        high = next;
    }
    high + low
}

fn density(total: f64, rows: usize, cols: usize) -> f64 {
    total / ((rows * cols) as f64).sqrt()
}

/// Position of the lowest sum, breaking ties by the dimension's index.
fn weakest(axis: &[(usize, f64)]) -> Option<usize> {
    if axis.len() <= 1 {
        return None;
    }
    axis.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.1.partial_cmp(&b.1)
                .unwrap_or_else(|| a.1.total_cmp(&b.1))
                .then(a.0.cmp(&b.0))
        })
        .map(|(pos, _)| pos)
}

fn valid_axis(axis: &[(usize, f64)], size: usize) -> bool {
    let mut seen = HashSet::new();
    !axis.is_empty()
        && axis
            .iter()
            .all(|&(i, x)| i < size && x.is_finite() && seen.insert(i))
}

/// One selected submatrix. Keep the order of the Python dictionaries,
/// including after removing and re-adding a dimension.
#[derive(Clone, Debug, PartialEq)]
pub struct Submatrix {
    /// Total weight in the selected rows and columns.
    pub total: f64,
    /// Row indices and row sums in insertion order.
    pub rows: Vec<(usize, f64)>,
    /// Column indices and column sums in insertion order.
    pub cols: Vec<(usize, f64)>,
}

impl Submatrix {
    fn new(index: usize) -> Self {
        Self {
            total: 0.0,
            rows: vec![(index, 0.0)],
            cols: vec![(index, 0.0)],
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.total = other.total;
        self.rows.clear();
        self.rows.extend_from_slice(&other.rows);
        self.cols.clear();
        self.cols.extend_from_slice(&other.cols);
    }

    fn decay(&mut self, factor: f64) {
        self.total *= factor;
        for (_, weight) in self.rows.iter_mut().chain(&mut self.cols) {
            *weight *= factor;
        }
    }

    fn density(&self) -> f64 {
        density(self.total, self.rows.len(), self.cols.len())
    }

    fn update(&mut self, row: usize, col: usize, value: &impl Fn(usize, usize) -> f64) {
        let row_pos = self.rows.iter().position(|&(r, _)| r == row);
        let col_pos = self.cols.iter().position(|&(c, _)| c == col);
        if let (Some(i), Some(j)) = (row_pos, col_pos) {
            self.total += 1.0;
            self.rows[i].1 += 1.0;
            self.cols[j].1 += 1.0;
            return;
        }
        let add_row = row_pos.is_none();
        let add_col = col_pos.is_none();
        let row_sum = if add_row {
            sum(self.cols.iter().map(|&(c, _)| value(row, c)))
        } else {
            0.0
        };
        let col_sum = if add_col {
            sum(self.rows.iter().map(|&(r, _)| value(r, col)))
        } else {
            0.0
        };
        let corner = if add_row && add_col {
            value(row, col)
        } else {
            0.0
        };
        let total = self.total + row_sum + col_sum + corner;
        let rows = self.rows.len() + usize::from(add_row);
        let cols = self.cols.len() + usize::from(add_col);
        if self.density() >= density(total, rows, cols) {
            return;
        }
        if add_row {
            self.rows.push((row, row_sum));
            for (c, weight) in &mut self.cols {
                *weight += value(row, *c);
            }
        }
        if add_col {
            self.cols.push((col, col_sum + corner));
            for (r, weight) in &mut self.rows {
                *weight += value(*r, col);
            }
        }
        self.total = total;
        while self.delete_weakest(value) {}
    }

    fn delete_weakest(&mut self, value: &impl Fn(usize, usize) -> f64) -> bool {
        let (rows, cols) = (self.rows.len(), self.cols.len());
        let row = weakest(&self.rows);
        let col = weakest(&self.cols);
        let without_row = row.map_or(0.0, |i| {
            density(self.total - self.rows[i].1, rows - 1, cols)
        });
        let without_col = col.map_or(0.0, |j| {
            density(self.total - self.cols[j].1, rows, cols - 1)
        });
        if without_row > self.density() && without_row > without_col {
            let Some(i) = row else {
                return false;
            };
            let (r, weight) = self.rows.remove(i);
            for (c, count) in &mut self.cols {
                *count -= value(r, *c);
            }
            self.total -= weight;
        } else if without_col > self.density() && without_col > without_row {
            let Some(j) = col else {
                return false;
            };
            let (c, weight) = self.cols.remove(j);
            for (r, count) in &mut self.rows {
                *count -= value(*r, c);
            }
            self.total -= weight;
        } else {
            return false;
        }
        true
    }

    fn likelihood(&self, row: usize, col: usize, value: &impl Fn(usize, usize) -> f64) -> f64 {
        let mut score = sum(self.rows.iter().map(|&(r, _)| value(r, col)))
            + sum(self.cols.iter().map(|&(c, _)| value(row, c)));
        let mut count = self.rows.len() + self.cols.len();
        if self.rows.iter().any(|&(r, _)| r == row) && self.cols.iter().any(|&(c, _)| c == col) {
            score -= value(row, col);
            count -= 1;
        }
        score / count as f64
    }
}

/// One fixed-size sketch plane and a set of dense submatrices per hash.
#[derive(Debug)]
pub struct AnoEdgeL {
    rows: usize,
    cols: usize,
    decay: f64,
    hashes: Vec<(u64, u64)>,
    sketch: Vec<f64>,
    matrices: Vec<Submatrix>,
}

impl AnoEdgeL {
    /// Start with singleton diagonal submatrices.
    ///
    /// # Errors
    /// Returns an error for invalid dimensions or decay.
    pub fn new(
        rows: usize,
        cols: usize,
        planes: usize,
        dense: usize,
        decay: f64,
        seed: u64,
    ) -> Result<Self, &'static str> {
        if dense == 0 || dense > rows.min(cols) {
            return Err("Invalid number of dense submatrices");
        }
        let sketch = table(&[planes, rows, cols], decay, 0.0)?;
        let mut matrices = reserve(planes * dense)?;
        matrices.extend((0..planes).flat_map(|_| (0..dense).map(Submatrix::new)));
        Ok(Self {
            rows,
            cols,
            decay,
            hashes: hash_parameters(seed, planes, rows.max(cols) as u64)?,
            sketch,
            matrices,
        })
    }

    /// Preview only the submatrices and the sketch cells that they touch.
    #[must_use]
    pub fn score(&self, src: usize, dst: usize, rollover: bool) -> f64 {
        let factor = if rollover { self.decay } else { 1.0 };
        let planes = self.sketch.chunks_exact(self.rows * self.cols);
        let groups = self
            .matrices
            .chunks_exact(self.matrices.len() / self.hashes.len());
        let mut best = f64::INFINITY;
        let mut candidate = Submatrix {
            total: 0.0,
            rows: Vec::new(),
            cols: Vec::new(),
        };
        for ((sketch, group), &hash) in planes.zip(groups).zip(&self.hashes) {
            let row = bucket(src, hash, self.rows);
            let col = bucket(dst, hash, self.cols);
            let value = |r: usize, c: usize| {
                sketch[r * self.cols + c] * factor + f64::from(r == row && c == col)
            };
            let mut score = 0.0;
            for learned in group {
                candidate.copy_from(learned);
                if factor < 1.0 {
                    candidate.decay(factor);
                }
                candidate.update(row, col, &value);
                score += candidate.likelihood(row, col, &value);
            }
            best = best.min(score);
        }
        best.max(0.0)
    }

    /// Insert the edge before updating the selected dimensions.
    pub fn learn(&mut self, src: usize, dst: usize, rollover: bool) {
        if rollover && self.decay < 1.0 {
            for count in &mut self.sketch {
                *count *= self.decay;
            }
            for matrix in &mut self.matrices {
                matrix.decay(self.decay);
            }
        }
        let dense = self.matrices.len() / self.hashes.len();
        let planes = self.sketch.chunks_exact_mut(self.rows * self.cols);
        let groups = self.matrices.chunks_exact_mut(dense);
        for ((sketch, group), &hash) in planes.zip(groups).zip(&self.hashes) {
            let row = bucket(src, hash, self.rows);
            let col = bucket(dst, hash, self.cols);
            sketch[row * self.cols + col] += 1.0;
            let value = |r: usize, c: usize| sketch[r * self.cols + c];
            for matrix in group {
                matrix.update(row, col, &value);
            }
        }
    }

    /// Row-major counts and submatrices, grouped by plane.
    #[must_use]
    pub fn state(&self) -> (&[f64], &[Submatrix]) {
        (&self.sketch, &self.matrices)
    }

    /// Restore the sketch and ordered selections.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, invalid counts or invalid selections.
    pub fn import(
        &mut self,
        sketch: Vec<f64>,
        matrices: Vec<Submatrix>,
    ) -> Result<(), &'static str> {
        if sketch.len() != self.sketch.len()
            || !super::valid_counts(&sketch)
            || matrices.len() != self.matrices.len()
            || matrices.iter().any(|m| {
                !m.total.is_finite()
                    || m.total < 0.0
                    || !valid_axis(&m.rows, self.rows)
                    || !valid_axis(&m.cols, self.cols)
            })
        {
            return Err("Invalid AnoEdgeL state: inconsistent sketch or submatrix");
        }
        self.sketch = sketch;
        self.matrices = matrices;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deletes_weakest_row_without_reordering() {
        let mut matrix = Submatrix {
            total: 21.0,
            rows: vec![(1, 10.0), (2, 1.0), (0, 10.0)],
            cols: vec![(0, 10.5), (1, 10.5)],
        };
        assert!(matrix.delete_weakest(&|_, _| 0.5));
        assert_eq!(matrix.rows, [(1, 10.0), (0, 10.0)]);
        assert_eq!(matrix.cols, [(0, 10.0), (1, 10.0)]);
        assert_eq!(weakest(&matrix.rows), Some(1));
    }

    #[test]
    fn selection_survives_reload() {
        let mut model = AnoEdgeL::new(4, 5, 2, 2, 0.7, 42).unwrap();
        for i in 0..50 {
            model.learn(i % 4, i % 5, i % 3 == 0);
        }
        let mut restored = AnoEdgeL::new(4, 5, 2, 2, 0.7, 42).unwrap();
        restored
            .import(model.sketch.clone(), model.matrices.clone())
            .unwrap();
        assert_eq!(
            restored.score(3, 1, true).to_bits(),
            model.score(3, 1, true).to_bits()
        );
        let mut bad = model.matrices.clone();
        bad[0].rows.push((4, 0.0));
        assert!(restored.import(model.sketch.clone(), bad).is_err());
        assert_eq!(restored.state(), model.state());
    }

    #[test]
    fn overflowing_counts_and_negative_total_do_not_panic() {
        assert_eq!(sum([1e308, 1e308].into_iter()), f64::INFINITY);
        let mut model = AnoEdgeL::new(3, 3, 1, 1, 1.0, 7).unwrap();
        let sketch = vec![1e308; 9];
        let matrices = vec![Submatrix {
            total: 1e308,
            rows: vec![(0, 1e308)],
            cols: vec![(0, 1e308), (1, 1e308)],
        }];
        model.import(sketch, matrices).unwrap();
        let _ = model.score(2, 2, false);
        model.learn(2, 2, false);

        let mut singleton_row = Submatrix {
            total: -1.0,
            rows: vec![(0, -1.0)],
            cols: vec![(0, -0.5), (1, -0.5)],
        };
        assert!(!singleton_row.delete_weakest(&|_, _| 0.0));
        assert_eq!(singleton_row.rows.len(), 1);
    }
}
