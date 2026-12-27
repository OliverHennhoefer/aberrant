//! ISCONNA frequency, consecutive-width and absence-gap sketches.

use super::{bucket, hash_parameters, table};

/// One cell in the portable layout. No padding between the two flags,
/// two signed counters and six float64 values.
const CELL_BYTES: usize = 2 + 8 * 8;

// Refresh one contiguous slice per bucket. The period divides the u8
// counter range and even a preview is at most 128 steps past a refresh.
const SLICES: usize = 128;
const CURRENT: u8 = 1;
const PREVIOUS: u8 = 2;

// Keep the sketch at the same 66 bytes per cell as the NumPy arrays.
// Two presence bits share a byte, leaving one byte for the refresh clock.
#[repr(C, packed(2))]
#[derive(Clone, Copy, Debug)]
struct Cell {
    updated: u8,
    busy: u8,
    width_time: i64,
    gap_time: i64,
    frequency_current: f64,
    frequency_accumulated: f64,
    width_current: f64,
    width_accumulated: f64,
    gap_current: f64,
    gap_accumulated: f64,
}

const _: () = assert!(size_of::<Cell>() == CELL_BYTES);

impl Cell {
    const EMPTY: Self = Self {
        updated: 0,
        busy: 0,
        width_time: 1,
        gap_time: 1,
        frequency_current: 0.0,
        frequency_accumulated: 0.0,
        width_current: 0.0,
        width_accumulated: 0.0,
        gap_current: 0.0,
        gap_accumulated: 0.0,
    };

    fn advance_to(&mut self, bucket: u8, decay: f64) {
        let mut steps = bucket.wrapping_sub(self.updated);
        if steps == 0 {
            return;
        }
        self.updated = bucket;
        // After at most two rollovers both presence flags are clear.
        while steps > 0 && self.busy != 0 {
            self.roll_over(decay);
            steps -= 1;
        }
        if steps == 0 {
            return;
        }
        // A power of decay can round differently from repeated multiplication.
        if self.frequency_current > 0.0 && decay < 1.0 {
            // A subnormal count can round back to itself indefinitely.
            let next = self.frequency_current * decay;
            if next < self.frequency_current {
                self.frequency_current = next;
                for _ in 1..steps {
                    self.frequency_current *= decay;
                }
            }
        }
        // Up to 2^53, subtracting these whole steps from the result is exact.
        // If that recovers the gap, every intermediate +1 is representable too.
        let elapsed = f64::from(steps);
        let end = self.gap_current + elapsed;
        #[allow(clippy::float_cmp, reason = "only batch exact additions")]
        if end <= (1_u64 << 53) as f64 && end - elapsed == self.gap_current {
            self.gap_current = end;
        } else {
            for _ in 0..steps {
                self.gap_current += 1.0;
            }
        }
    }

    fn roll_over(&mut self, decay: f64) {
        self.frequency_current *= decay;
        if self.busy & CURRENT == 0 {
            if self.busy & PREVIOUS != 0 {
                self.gap_accumulated += self.gap_current;
                self.gap_current *= decay;
                self.gap_time = self.gap_time.saturating_add(1);
            }
            self.gap_current += 1.0;
        }
        self.busy = (self.busy & CURRENT) << 1;
    }

    fn observe(&mut self, decay: f64) {
        self.frequency_current += 1.0;
        self.frequency_accumulated += 1.0;
        if self.busy & CURRENT == 0 {
            if self.busy & PREVIOUS == 0 {
                self.width_accumulated += self.width_current;
                self.width_current *= decay;
                self.width_time = self.width_time.saturating_add(1);
            }
            self.width_current += 1.0;
            self.busy |= CURRENT;
        }
    }

    fn counts(&self) -> [f64; 6] {
        [
            self.frequency_current,
            self.frequency_accumulated,
            self.width_current,
            self.width_accumulated,
            self.gap_current,
            self.gap_accumulated,
        ]
    }

    fn encode(self) -> [u8; CELL_BYTES] {
        let mut bytes = [0; CELL_BYTES];
        bytes[0] = self.busy & CURRENT;
        bytes[1] = (self.busy & PREVIOUS) >> 1;
        let times = [self.width_time, self.gap_time].map(i64::to_le_bytes);
        let counts = self.counts().map(f64::to_le_bytes);
        for (dst, word) in bytes[2..]
            .chunks_exact_mut(8)
            .zip(times.into_iter().chain(counts))
        {
            dst.copy_from_slice(&word);
        }
        bytes
    }

    fn decode(bytes: &[u8; CELL_BYTES]) -> Result<Self, &'static str> {
        let word = |n: usize| std::array::from_fn(|i| bytes[2 + 8 * n + i]);
        let cell = Self {
            updated: 0,
            busy: bytes[0] | (bytes[1] << 1),
            width_time: i64::from_le_bytes(word(0)),
            gap_time: i64::from_le_bytes(word(1)),
            frequency_current: f64::from_le_bytes(word(2)),
            frequency_accumulated: f64::from_le_bytes(word(3)),
            width_current: f64::from_le_bytes(word(4)),
            width_accumulated: f64::from_le_bytes(word(5)),
            gap_current: f64::from_le_bytes(word(6)),
            gap_accumulated: f64::from_le_bytes(word(7)),
        };
        if bytes[0] > 1
            || bytes[1] > 1
            || cell.width_time < 1
            || cell.gap_time < 1
            || !super::valid_counts(&cell.counts())
        {
            return Err("Invalid ISCONNA state: invalid cell");
        }
        Ok(cell)
    }
}

fn g_test(current: f64, accumulated: f64, elapsed: f64, log_elapsed: Option<f64>) -> f64 {
    if current == 0.0 || accumulated == 0.0 || elapsed == 0.0 {
        return 0.0;
    }
    let log_ratio = match log_elapsed {
        Some(log) => current.ln() + log - accumulated.ln(),
        None => (current * elapsed / accumulated).ln(),
    };
    2.0 * current * log_ratio.abs()
}

/// Fixed-size sketches for edges and optionally both endpoints.
#[derive(Debug)]
pub struct Isconna {
    bucket: u8,
    width: usize,
    decay: f64,
    hashes: Vec<(u64, u64)>,
    cells: Vec<Cell>,
}

impl Isconna {
    /// Initialize all groups with the same hash coefficients.
    ///
    /// # Errors
    /// Returns an error for invalid dimensions or decay.
    pub fn new(
        rows: usize,
        width: usize,
        decay: f64,
        endpoints: bool,
        seed: u64,
    ) -> Result<Self, &'static str> {
        let groups = if endpoints { 3 } else { 1 };
        let cells = table(&[groups, rows, width], decay, Cell::EMPTY)?;
        Ok(Self {
            bucket: 0,
            width,
            decay,
            hashes: hash_parameters(seed, rows, u64::from(u32::MAX))?,
            cells,
        })
    }

    fn identifiers(&self, src: usize, dst: usize) -> [usize; 3] {
        let edge = (src as u128 + 347 * dst as u128) % self.width as u128;
        [edge as usize, src, dst]
    }

    /// Preview each component separately. Pass the logarithm of elapsed
    /// buckets as well when the time index exceeds 1e150.
    #[must_use]
    pub fn components(
        &self,
        src: usize,
        dst: usize,
        rollover: bool,
        elapsed: f64,
        log_elapsed: Option<f64>,
    ) -> (f64, f64, f64) {
        let mut frequency: f64 = 0.0;
        let mut width: f64 = 0.0;
        let mut gap: f64 = 0.0;
        let next = self.bucket.wrapping_add(u8::from(rollover));
        let groups = self.cells.chunks_exact(self.width * self.hashes.len());
        for (group, id) in groups.zip(self.identifiers(src, dst)) {
            let mut current = f64::INFINITY;
            let mut accumulated = f64::INFINITY;
            let mut shortest_width = Cell::EMPTY;
            let mut shortest_gap = Cell::EMPTY;
            for (row, &hash) in self.hashes.iter().enumerate() {
                let mut cell = group[row * self.width + bucket(id, hash, self.width)];
                cell.advance_to(next, self.decay);
                cell.observe(self.decay);
                current = current.min(cell.frequency_current);
                accumulated = accumulated.min(cell.frequency_accumulated);
                // Match argmin's first row on ties, even at i64::MAX.
                if row == 0 || cell.width_time < shortest_width.width_time {
                    shortest_width = cell;
                }
                if row == 0 || cell.gap_time < shortest_gap.gap_time {
                    shortest_gap = cell;
                }
            }
            frequency = frequency.max(g_test(current, accumulated, elapsed, log_elapsed));
            width = width.max(g_test(
                shortest_width.width_current,
                shortest_width.width_accumulated,
                (shortest_width.width_time - 1) as f64,
                None,
            ));
            gap = gap.max(g_test(
                shortest_gap.gap_current,
                shortest_gap.gap_accumulated,
                (shortest_gap.gap_time - 1) as f64,
                None,
            ));
        }
        (frequency, width, gap)
    }

    /// Catch up the selected cells and one slice of the sketch per rollover.
    pub fn learn(&mut self, src: usize, dst: usize, rollover: bool) {
        if rollover {
            self.bucket = self.bucket.wrapping_add(1);
            let slice = usize::from(self.bucket) % SLICES;
            let len = self.cells.len();
            for cell in &mut self.cells[len * slice / SLICES..len * (slice + 1) / SLICES] {
                cell.advance_to(self.bucket, self.decay);
            }
        }
        let ids = self.identifiers(src, dst);
        let groups = self.cells.chunks_exact_mut(self.width * self.hashes.len());
        for (group, id) in groups.zip(ids) {
            for (row, &hash) in self.hashes.iter().enumerate() {
                let cell = &mut group[row * self.width + bucket(id, hash, self.width)];
                cell.advance_to(self.bucket, self.decay);
                cell.observe(self.decay);
            }
        }
    }

    /// Materialize pending rollovers one cell at a time in checkpoint order.
    pub fn encoded_cells(&self) -> impl ExactSizeIterator<Item = [u8; CELL_BYTES]> + '_ {
        self.cells.iter().copied().map(|mut cell| {
            cell.advance_to(self.bucket, self.decay);
            cell.encode()
        })
    }

    /// Packed, little-endian cells in group, row and column order.
    #[must_use]
    pub fn export(&self) -> Vec<u8> {
        self.encoded_cells().flatten().collect()
    }

    /// Restore a complete set of cells.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, flags, times and counters.
    pub fn import(&mut self, mut bytes: &[u8]) -> Result<(), &'static str> {
        if bytes.len() != self.cells.len() * CELL_BYTES {
            return Err("Invalid ISCONNA state: inconsistent sketch dimensions");
        }
        let mut cells = super::reserve(self.cells.len())?;
        while let Some((cell, rest)) = bytes.split_first_chunk() {
            cells.push(Cell::decode(cell)?);
            bytes = rest;
        }
        self.cells = cells;
        self.bucket = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_and_large_gaps_match_individual_increments() {
        let limit = (1_u64 << 53) as f64;
        for gap in [0.125, 0.7, 7.25, 127.9, limit - 3.0, limit, limit + 2.0] {
            let mut expected = gap;
            for steps in 1..=128 {
                expected += 1.0;
                let mut cell = Cell {
                    gap_current: gap,
                    ..Cell::EMPTY
                };
                cell.advance_to(steps, 0.7);
                assert_eq!(cell.gap_current.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn deferred_updates_match_each_rollover_across_counter_wrap() {
        for decay in [1.0, 0.7, 0.01, 1e-300] {
            let mut model = Isconna::new(1, 257, decay, false, 3).unwrap();
            let mut eager = vec![Cell::EMPTY; model.width];
            model.bucket = u8::MAX - 37;
            for (i, cell) in model.cells.iter_mut().enumerate() {
                cell.updated = model.bucket;
                cell.gap_current = [0.0, 0.1, 0.7, (1_u64 << 53) as f64][i % 4];
                cell.frequency_current = f64::from_bits((i % 3) as u64);
                eager[i] = *cell;
            }
            for i in 0..500 {
                let src = (i / 9) % 17;
                let index = bucket(src, model.hashes[0], model.width);
                for cell in &mut eager {
                    cell.roll_over(decay);
                }
                eager[index].observe(decay);
                model.learn(src, 0, true);
                if i % 53 == 0 {
                    let expected: Vec<_> = eager.iter().copied().flat_map(Cell::encode).collect();
                    assert_eq!(model.export(), expected);
                }
            }
        }
    }

    #[test]
    fn counters_saturate_and_preview_preserves_state() {
        let mut model = Isconna::new(1, 1, 0.7, false, 1).unwrap();
        model.cells[0].width_time = i64::MAX;
        model.cells[0].gap_time = i64::MAX;
        model.cells[0].busy = PREVIOUS;
        let saved = model.export();
        let _ = model.components(0, 0, true, 1.0, None);
        assert_eq!(saved, model.export());
        model.learn(0, 0, true);
        let cell = model.cells[0];
        assert_eq!((cell.width_time, cell.gap_time), (i64::MAX, i64::MAX));
        model.import(&saved).unwrap();
        assert_eq!(saved, model.export());
        assert!(model.import(&saved[1..]).is_err());
        let mut invalid = saved.clone();
        invalid[0] = 2;
        assert!(model.import(&invalid).is_err());
        assert_eq!(saved, model.export());
    }
}
