//! Tree ensembles, ported from `aberrant/model/forest`.

pub mod asd;
pub mod halfspace;
pub mod mondrian;
pub mod online;
pub mod rand_hist;
pub mod random_cut;
pub mod xstream;

const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

// Python float ** float uses the platform pow function. LLVM otherwise
// rewrites the constant base to exp2, whose last bit can differ from pow.
fn isolation_score(exponent: f64) -> f64 {
    std::hint::black_box(2.0_f64).powf(exponent)
}

pub(super) fn average_path_length(n: u64) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n == 2 {
        return 1.0;
    }
    let m = (n - 1) as f64;
    2.0 * (m.ln() + EULER_MASCHERONI) - (2.0 * m) / (n as f64)
}

/// Fixed-capacity sliding window of equal-width rows stored in a flat buffer.
///
/// Invariant: while `len < capacity`, `head == 0` and `data.len() == len * width`.
/// Once `len == capacity`, `data.len() == capacity * width` and rows wrap modulo `capacity`.
#[derive(Debug, Clone)]
pub(super) struct RingWindow {
    data: Vec<f64>,
    width: usize,
    capacity: usize,
    head: usize,
    len: usize,
}

impl RingWindow {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            data: Vec::new(),
            width: 0,
            capacity,
            head: 0,
            len: 0,
        }
    }

    pub(super) fn from_flat(capacity: usize, width: usize, data: Vec<f64>) -> Self {
        debug_assert!(width > 0);
        debug_assert_eq!(data.len() % width, 0);
        let len = data.len() / width;
        debug_assert!(len <= capacity);
        Self {
            data,
            width,
            capacity,
            head: 0,
            len,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code, reason = "part of RingWindow API")]
    pub(super) fn clear(&mut self) {
        self.data.clear();
        self.width = 0;
        self.head = 0;
        self.len = 0;
    }

    #[allow(dead_code, reason = "part of RingWindow API")]
    #[inline]
    pub(super) fn row(&self, index: usize) -> &[f64] {
        debug_assert!(index < self.len);
        let slot = if self.len < self.capacity {
            index
        } else {
            let sum = self.head + index;
            if sum >= self.capacity {
                sum - self.capacity
            } else {
                sum
            }
        };
        let start = slot * self.width;
        &self.data[start..start + self.width]
    }

    pub(super) fn push(&mut self, row: &[f64]) {
        if self.capacity == 0 {
            return;
        }
        if self.width == 0 {
            debug_assert_ne!(row, []);
            self.width = row.len();
        } else {
            debug_assert_eq!(row.len(), self.width);
        }
        if self.len < self.capacity {
            self.data.extend_from_slice(row);
            self.len += 1;
        } else {
            let start = self.head * self.width;
            self.data[start..start + self.width].copy_from_slice(row);
            self.head += 1;
            if self.head == self.capacity {
                self.head = 0;
            }
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &[f64]> {
        let (tail, wrap) = if self.width == 0 || self.len == 0 {
            (&[][..], &[][..])
        } else if self.head == 0 {
            (&self.data[..self.len * self.width], &[][..])
        } else {
            let split = self.head * self.width;
            (&self.data[split..], &self.data[..split])
        };
        let width = self.width.max(1);
        tail.chunks_exact(width).chain(wrap.chunks_exact(width))
    }

    pub(super) fn export_rows(&self) -> Vec<f64> {
        if self.len == 0 || self.width == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.len * self.width);
        if self.head == 0 {
            out.extend_from_slice(&self.data[..self.len * self.width]);
        } else {
            let split = self.head * self.width;
            out.extend_from_slice(&self.data[split..]);
            out.extend_from_slice(&self.data[..split]);
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact row round-trip checks")]
mod tests {
    use super::RingWindow;

    #[test]
    fn ring_window_wraps_and_exports_oldest_first() {
        let mut win = RingWindow::new(3);
        assert_eq!(win.len(), 0);
        assert_eq!(win.export_rows(), Vec::<f64>::new());
        assert_eq!(win.iter().count(), 0);

        for i in 0..7 {
            let base = (i * 2) as f64;
            win.push(&[base, base + 1.0]);
        }
        assert_eq!(win.len(), 3);
        assert_eq!(win.row(0), &[8.0, 9.0]);
        assert_eq!(win.row(1), &[10.0, 11.0]);
        assert_eq!(win.row(2), &[12.0, 13.0]);
        assert_eq!(win.export_rows(), vec![8.0, 9.0, 10.0, 11.0, 12.0, 13.0]);
        let collected: Vec<&[f64]> = win.iter().collect();
        assert_eq!(
            collected,
            vec![&[8.0, 9.0][..], &[10.0, 11.0], &[12.0, 13.0]]
        );

        let restored = RingWindow::from_flat(3, 2, win.export_rows());
        assert_eq!(restored.export_rows(), win.export_rows());
        win.clear();
        assert_eq!(win.len(), 0);
        assert_eq!(win.iter().count(), 0);
    }
}
