//! Dense reference window for the float64 nearest-neighbor detector.

use super::array_sum;

/// A row-major circular buffer, in the same physical order used for
/// partitioning in the Python detector. Grow only as events arrive.
#[derive(Clone, Debug)]
pub struct Knn {
    width: usize,
    capacity: usize,
    next: usize,
    rows: Vec<f64>,
}

impl Knn {
    /// Start empty with the given window size.
    ///
    /// # Errors
    /// The window must hold at least one event.
    pub fn new(capacity: usize) -> Result<Self, &'static str> {
        if capacity == 0 {
            return Err("window_size must be positive");
        }
        Ok(Self {
            width: 0,
            capacity,
            next: 0,
            rows: Vec::new(),
        })
    }

    /// Append a validated event, evicting the oldest when full.
    ///
    /// # Errors
    /// Reject empty or inconsistent rows before changing the window.
    pub fn learn(&mut self, row: &[f64]) -> Result<(), &'static str> {
        if row.is_empty() || (self.width != 0 && row.len() != self.width) {
            return Err("incompatible feature count");
        }
        self.width = row.len();
        let start = self.next * self.width;
        if start == self.rows.len() {
            self.rows.extend_from_slice(row);
        } else {
            self.rows[start..start + self.width].copy_from_slice(row);
        }
        self.next = (self.next + 1) % self.capacity;
        Ok(())
    }

    /// Squared Euclidean distances in physical window order. Selection is
    /// shared with the Python path: `np.partition` may permute the first k
    /// values differently across platforms, affecting the mean's last bits.
    ///
    /// # Errors
    /// Reject an empty window or a mismatched query.
    pub fn squared_distances(&self, query: &[f64], block: usize) -> Result<Vec<f64>, &'static str> {
        if self.width == 0 || query.len() != self.width {
            return Err("incompatible feature count");
        }
        let mut scratch = vec![0.0; self.width];
        Ok(self
            .rows
            .chunks_exact(self.width)
            .map(|row| {
                if self.width < 8 {
                    return row
                        .iter()
                        .zip(query)
                        .map(|(&v, &q)| (v - q) * (v - q))
                        .sum();
                }
                for ((slot, &v), &q) in scratch.iter_mut().zip(row).zip(query) {
                    *slot = (v - q) * (v - q);
                }
                array_sum(&scratch, block)
            })
            .collect())
    }

    /// Occupied rows for portable checkpoints.
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }

    /// Restore a checkpoint without replaying the stream.
    ///
    /// # Errors
    /// Reject mismatched dimensions or a cursor outside the live window.
    pub fn restore(
        &mut self,
        rows: Vec<f64>,
        width: usize,
        next: usize,
    ) -> Result<(), &'static str> {
        if width == 0
            || rows.len() % width != 0
            || rows.len() / width > self.capacity
            || next >= self.capacity
            || (rows.len() / width < self.capacity && next != rows.len() / width)
        {
            return Err("invalid nearest-neighbor window");
        }
        self.rows = rows;
        self.width = width;
        self.next = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_survives_restore_and_invalid_events() {
        let mut window = Knn::new(2).unwrap();
        for x in [1.0, 2.0, 3.0] {
            window.learn(&[x, 0.0]).unwrap();
        }
        let mut resumed = Knn::new(2).unwrap();
        resumed.restore(window.rows().to_vec(), 2, 1).unwrap();
        assert!(resumed.learn(&[1.0]).is_err());
        assert!(resumed.restore(vec![1.0], 2, 0).is_err());
        resumed.learn(&[0.0, 4.0]).unwrap();
        assert_eq!(
            resumed.squared_distances(&[0.0, 0.0], 0).unwrap(),
            vec![9.0, 16.0]
        );
    }
}
