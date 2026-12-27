//! Bounded cell-neighborhood detector (`NETS`) for streaming anomaly detection.
//!
//! Port of `aberrant.model.distance.nets.CellNeighborhoodDetector`. Uses exact
//! IEEE-754 integer-ratio floor division for grid-cell coordinates (with a fast
//! `i64` path and an arbitrary-precision fallback for extreme finite floats) so
//! every candidate cell and neighbor count matches Python bit-for-bit.

use std::collections::{HashMap, VecDeque};
use std::fmt;

const MAX_NEIGHBOR_OFFSETS: usize = 20_000;

// Match the Python boundary decision even when a naive sum loses the
// contributions of small coordinates. Most rows need only the fast sum.
fn within_radius(row: &[f64], query: &[f64], limit: f64, close: f64) -> bool {
    let squares = row.iter().zip(query).map(|(x, y)| {
        let diff = x - y;
        diff * diff
    });
    let distance = squares.clone().sum::<f64>();
    if (distance - limit).abs() <= close {
        let mut total = 0.0;
        let mut correction = 0.0;
        for square in squares {
            let term = square - correction;
            let updated = total + term;
            correction = (updated - total) - term;
            total = updated;
        }
        return total <= limit;
    }
    distance <= limit
}

/// Errors returned by [`CellNeighborhoodDetector`] construction, ingestion,
/// scoring, or state import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetsError {
    /// Invalid hyperparameter passed to [`CellNeighborhoodDetector::new`].
    InvalidParam(&'static str),
    /// Empty feature vector passed to learn or score.
    Empty,
    /// Feature vector length differs from the committed schema width.
    Dimension {
        /// Width established on the first learned event.
        expected: usize,
        /// Width of the rejected event.
        got: usize,
    },
    /// Non-finite feature value encountered.
    NotFinite,
    /// Serialized state failed structural validation.
    InvalidState(&'static str),
}

impl fmt::Display for NetsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) => f.write_str(msg),
            Self::Empty => f.write_str("Input dictionary cannot be empty"),
            Self::Dimension { expected, got } => {
                write!(f, "Expected {expected} features, got {got}")
            }
            Self::NotFinite => f.write_str("Feature values must be finite"),
            Self::InvalidState(msg) => write!(f, "Invalid NETS state: {msg}"),
        }
    }
}

impl std::error::Error for NetsError {}

/// Portable snapshot of a [`CellNeighborhoodDetector`].
///
/// Stores the retained window points in FIFO arrival order (oldest first)
/// together with `samples_seen`. Cell indexes and caches are rebuilt
/// deterministically on import.
#[derive(Debug, Clone, PartialEq)]
pub struct NetsState {
    /// Feature dimension once established, or `None` before any learning.
    pub dim: Option<usize>,
    /// Total number of learned events seen so far.
    pub samples_seen: usize,
    /// Flat row-major retained window points (`n_retained * dim`), oldest first.
    pub window: Vec<f64>,
}

/// Smallest representable `f64` strictly greater than `x` (MSRV 1.85 safe).
#[inline]
fn next_up_f64(x: f64) -> f64 {
    const TINY_BITS: u64 = 0x1;
    const CLEAR_SIGN_MASK: u64 = 0x7fff_ffff_ffff_ffff;
    let bits = x.to_bits();
    if x.is_nan() || bits == f64::INFINITY.to_bits() {
        return x;
    }
    let abs = bits & CLEAR_SIGN_MASK;
    let next_bits = if abs == 0 {
        TINY_BITS
    } else if bits == abs {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(next_bits)
}

/// Decompose a finite non-zero `f64` into `(neg, mantissa, exp)` such that
/// `|v| = mantissa * 2^exp` with `mantissa > 0`, `mantissa` odd, and `< 2^53`.
#[inline]
fn decompose_f64(v: f64) -> Option<(bool, u64, i32)> {
    if v == 0.0 {
        return None;
    }
    let bits = v.to_bits();
    let neg = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut mantissa, mut exp) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, raw_exp - 1075)
    };
    let tz = mantissa.trailing_zeros();
    mantissa >>= tz;
    exp += tz as i32;
    Some((neg, mantissa, exp))
}

/// Exact signed integer cell coordinate, canonicalized so values fitting in
/// `i64` always use `I64` and values outside `i64` use `Big` (little-endian
/// base-2^64 magnitude limbs with no trailing zero limbs).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CellCoord {
    I64(i64),
    Big { neg: bool, limbs: Vec<u64> },
}

impl CellCoord {
    fn from_sign_and_limbs(neg: bool, mut limbs: Vec<u64>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.is_empty() {
            return Self::I64(0);
        }
        if limbs.len() == 1 {
            let mag = limbs[0];
            if !neg {
                if let Ok(v) = i64::try_from(mag) {
                    return Self::I64(v);
                }
            } else if let Ok(v) = i64::try_from(mag) {
                return Self::I64(-v);
            } else if mag == i64::MIN.unsigned_abs() {
                return Self::I64(i64::MIN);
            }
        }
        Self::Big { neg, limbs }
    }

    fn from_sign_and_u128(neg: bool, mag: u128) -> Self {
        if mag == 0 {
            return Self::I64(0);
        }
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;
        if hi == 0 {
            Self::from_sign_and_limbs(neg, vec![lo])
        } else {
            Self::from_sign_and_limbs(neg, vec![lo, hi])
        }
    }

    fn to_sign_and_limbs(&self) -> (bool, Vec<u64>) {
        match self {
            Self::I64(v) => {
                if *v == 0 {
                    (false, Vec::new())
                } else {
                    (*v < 0, vec![v.unsigned_abs()])
                }
            }
            Self::Big { neg, limbs } => (*neg, limbs.clone()),
        }
    }

    fn add_i64(&self, delta: i64) -> Self {
        if delta == 0 {
            return self.clone();
        }
        if let Self::I64(v) = *self {
            if let Some(sum) = v.checked_add(delta) {
                return Self::I64(sum);
            }
        }
        let (a_neg, a_limbs) = self.to_sign_and_limbs();
        let b_neg = delta < 0;
        let b_mag = delta.unsigned_abs();
        if a_neg == b_neg {
            let limbs = add_u64_to_limbs(&a_limbs, b_mag);
            Self::from_sign_and_limbs(a_neg, limbs)
        } else {
            match cmp_limbs_u64(&a_limbs, b_mag) {
                std::cmp::Ordering::Equal => Self::I64(0),
                std::cmp::Ordering::Greater => {
                    let limbs = sub_u64_from_limbs(&a_limbs, b_mag);
                    Self::from_sign_and_limbs(a_neg, limbs)
                }
                std::cmp::Ordering::Less => {
                    let a_val = a_limbs.first().copied().unwrap_or(0);
                    Self::from_sign_and_limbs(b_neg, vec![b_mag - a_val])
                }
            }
        }
    }

    fn abs_diff_limbs(&self, other: &Self) -> Vec<u64> {
        if let (Self::I64(a), Self::I64(b)) = (self, other) {
            let d = a.abs_diff(*b);
            return if d == 0 { Vec::new() } else { vec![d] };
        }
        let (a_neg, a_limbs) = self.to_sign_and_limbs();
        let (b_neg, b_limbs) = other.to_sign_and_limbs();
        if a_neg == b_neg {
            match cmp_limbs(&a_limbs, &b_limbs) {
                std::cmp::Ordering::Equal => Vec::new(),
                std::cmp::Ordering::Greater => sub_limbs(&a_limbs, &b_limbs),
                std::cmp::Ordering::Less => sub_limbs(&b_limbs, &a_limbs),
            }
        } else {
            add_limbs(&a_limbs, &b_limbs)
        }
    }
}

fn add_u64_to_limbs(limbs: &[u64], add: u64) -> Vec<u64> {
    let mut out = limbs.to_vec();
    let mut carry = add;
    for limb in &mut out {
        let (sum, overflow) = limb.overflowing_add(carry);
        *limb = sum;
        carry = u64::from(overflow);
        if carry == 0 {
            break;
        }
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

fn sub_u64_from_limbs(limbs: &[u64], sub: u64) -> Vec<u64> {
    let mut out = limbs.to_vec();
    let mut borrow = sub;
    for limb in &mut out {
        let (diff, underflow) = limb.overflowing_sub(borrow);
        *limb = diff;
        borrow = u64::from(underflow);
        if borrow == 0 {
            break;
        }
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

fn add_limbs(a: &[u64], b: &[u64]) -> Vec<u64> {
    let len = a.len().max(b.len());
    let mut out = Vec::with_capacity(len + 1);
    let mut carry = 0u128;
    for i in 0..len {
        let av = u128::from(a.get(i).copied().unwrap_or(0));
        let bv = u128::from(b.get(i).copied().unwrap_or(0));
        let sum = av + bv + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

/// Requires `a >= b`.
fn sub_limbs(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0u64;
    for (i, &av) in a.iter().enumerate() {
        let bv = b.get(i).copied().unwrap_or(0);
        let (d1, u1) = av.overflowing_sub(bv);
        let (d2, u2) = d1.overflowing_sub(borrow);
        out.push(d2);
        borrow = u64::from(u1 || u2);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

fn cmp_limbs(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    let a_len = a.iter().rposition(|&x| x != 0).map_or(0, |idx| idx + 1);
    let b_len = b.iter().rposition(|&x| x != 0).map_or(0, |idx| idx + 1);
    a_len.cmp(&b_len).then_with(|| {
        for i in (0..a_len).rev() {
            let ord = a[i].cmp(&b[i]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        std::cmp::Ordering::Equal
    })
}

fn cmp_limbs_u64(a: &[u64], b: u64) -> std::cmp::Ordering {
    if b == 0 {
        cmp_limbs(a, &[])
    } else {
        cmp_limbs(a, &[b])
    }
}

/// Compute exact `floor(value / radius)` for finite `value` and decomposed
/// positive `radius = m_r * 2^e_r` (`m_r < 2^53`).
fn exact_cell_floor(value: f64, m_r: u64, e_r: i32) -> CellCoord {
    let Some((neg, m_v, e_v)) = decompose_f64(value) else {
        return CellCoord::I64(0);
    };
    let shift = e_v - e_r;
    if shift < -53 {
        // |value / radius| < 2^53 * 2^(-54) / 1 = 0.5 < 1.
        return if neg {
            CellCoord::I64(-1)
        } else {
            CellCoord::I64(0)
        };
    }
    if shift <= 64 {
        let (num, den) = if shift >= 0 {
            (u128::from(m_v) << (shift as u32), u128::from(m_r))
        } else {
            (u128::from(m_v), u128::from(m_r) << ((-shift) as u32))
        };
        let q = num / den;
        let rem = num % den;
        let mag = if neg && rem != 0 { q + 1 } else { q };
        return CellCoord::from_sign_and_u128(neg, mag);
    }

    // shift > 64: divide (m_v << shift) by m_r (< 2^53) in base 2^64.
    let s = shift as usize;
    let word_shift = s / 64;
    let bit_shift = s % 64;
    let mut limbs = vec![0u64; word_shift + 2];
    limbs[word_shift] = m_v << bit_shift;
    if bit_shift > 0 {
        limbs[word_shift + 1] = m_v >> (64 - bit_shift);
    }
    let d = u128::from(m_r);
    let mut rem = 0u128;
    for limb in limbs.iter_mut().rev() {
        let cur = (rem << 64) | u128::from(*limb);
        *limb = (cur / d) as u64;
        rem = cur % d;
    }
    if neg && rem != 0 {
        limbs = add_u64_to_limbs(&limbs, 1);
    }
    CellCoord::from_sign_and_limbs(neg, limbs)
}

/// Exact `max(2, floor(cell_radius) + 1)` bound on per-axis cell index delta.
#[derive(Clone, Debug)]
enum CellDelta {
    All,
    U64(u64),
    Big(Vec<u64>),
}

impl CellDelta {
    fn from_cell_radius(cell_radius: f64) -> Self {
        if !cell_radius.is_finite() {
            return Self::All;
        }
        let Some((neg, m, exp)) = decompose_f64(cell_radius) else {
            return Self::U64(2);
        };
        if neg {
            return Self::U64(2);
        }
        if exp < 0 {
            let rshift = (-exp) as u32;
            let floored = if rshift >= 64 { 0 } else { m >> rshift };
            return Self::U64(2u64.max(floored + 1));
        }
        let s = exp as usize;
        if s <= 10 {
            // m < 2^53, m << 10 < 2^63, so floored + 1 fits safely in u64.
            let floored = m << s;
            return Self::U64(2u64.max(floored + 1));
        }
        let word_shift = s / 64;
        let bit_shift = s % 64;
        let mut limbs = vec![0u64; word_shift + 2];
        limbs[word_shift] = m << bit_shift;
        if bit_shift > 0 {
            limbs[word_shift + 1] = m >> (64 - bit_shift);
        }
        limbs = add_u64_to_limbs(&limbs, 1);
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.len() <= 1 {
            Self::U64(2u64.max(limbs.first().copied().unwrap_or(0)))
        } else {
            Self::Big(limbs)
        }
    }
}

fn coord_delta_within(diff: &[u64], span: &CellDelta) -> bool {
    match span {
        CellDelta::All => true,
        CellDelta::U64(s) => cmp_limbs_u64(diff, *s) != std::cmp::Ordering::Greater,
        CellDelta::Big(s) => cmp_limbs(diff, s) != std::cmp::Ordering::Greater,
    }
}

fn is_neighbor_i64(a: &[i64], b: &[i64], span: &CellDelta) -> bool {
    match span {
        CellDelta::All => true,
        CellDelta::U64(s) => a.iter().zip(b.iter()).all(|(&x, &y)| x.abs_diff(y) <= *s),
        CellDelta::Big(s) => a.iter().zip(b.iter()).all(|(&x, &y)| {
            let diff = x.abs_diff(y);
            let limbs = if diff == 0 { &[][..] } else { &[diff][..] };
            cmp_limbs(limbs, s) != std::cmp::Ordering::Greater
        }),
    }
}

fn is_neighbor_coords_i64(coords: &[CellCoord], small: &[i64], span: &CellDelta) -> bool {
    if matches!(span, CellDelta::All) {
        return true;
    }
    coords.iter().zip(small.iter()).all(|(a, &b)| {
        let diff = a.abs_diff_limbs(&CellCoord::I64(b));
        coord_delta_within(&diff, span)
    })
}

fn is_neighbor_coords(a: &[CellCoord], b: &[CellCoord], span: &CellDelta) -> bool {
    if matches!(span, CellDelta::All) {
        return true;
    }
    a.iter().zip(b.iter()).all(|(x, y)| {
        let diff = x.abs_diff_limbs(y);
        coord_delta_within(&diff, span)
    })
}

/// Fill `scratch` with exact `i64` cell coordinates, or return the first
/// overflowing axis and its [`CellCoord::Big`] value.
fn fill_cell_coords(
    values: &[f64],
    m_r: u64,
    e_r: i32,
    scratch: &mut Vec<i64>,
) -> Result<(), (usize, CellCoord)> {
    scratch.clear();
    for (idx, &v) in values.iter().enumerate() {
        match exact_cell_floor(v, m_r, e_r) {
            CellCoord::I64(c) => scratch.push(c),
            big @ CellCoord::Big { .. } => return Err((idx, big)),
        }
    }
    Ok(())
}

fn finish_big_cell(
    prefix: &[i64],
    overflow_idx: usize,
    big: CellCoord,
    values: &[f64],
    m_r: u64,
    e_r: i32,
) -> Box<[CellCoord]> {
    let mut coords = Vec::with_capacity(values.len());
    for &c in prefix {
        coords.push(CellCoord::I64(c));
    }
    coords.push(big);
    for &v in &values[overflow_idx + 1..] {
        coords.push(exact_cell_floor(v, m_r, e_r));
    }
    coords.into_boxed_slice()
}

fn offset_big_coords(base: &[CellCoord], offset: &[i64]) -> CellKey {
    let mut coords = Vec::with_capacity(base.len());
    let mut all_small = true;
    for (b, &d) in base.iter().zip(offset.iter()) {
        let next = b.add_i64(d);
        if !matches!(next, CellCoord::I64(_)) {
            all_small = false;
        }
        coords.push(next);
    }
    if all_small {
        let small: Vec<i64> = coords
            .into_iter()
            .map(|c| match c {
                CellCoord::I64(v) => v,
                CellCoord::Big { .. } => unreachable!(),
            })
            .collect();
        CellKey::I64(small.into_boxed_slice())
    } else {
        CellKey::Big(coords.into_boxed_slice())
    }
}

fn accumulate_members(
    members: &CellMembers,
    values: &[f64],
    dim: usize,
    limit: f64,
    close: f64,
    k: usize,
    neighbors: &mut usize,
) -> bool {
    for row in members.live_slice().chunks_exact(dim) {
        if within_radius(row, values, limit, close) {
            *neighbors += 1;
            if *neighbors >= k {
                return true;
            }
        }
    }
    false
}

/// Compact cell key: `I64` for all normal finite inputs, `Big` only when at
/// least one coordinate falls outside `i64`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CellKey {
    I64(Box<[i64]>),
    Big(Box<[CellCoord]>),
}

impl CellKey {
    fn from_point(values: &[f64], m_r: u64, e_r: i32) -> Self {
        let mut small = Vec::with_capacity(values.len());
        match fill_cell_coords(values, m_r, e_r, &mut small) {
            Ok(()) => Self::I64(small.into_boxed_slice()),
            Err((idx, big)) => Self::Big(finish_big_cell(&small, idx, big, values, m_r, e_r)),
        }
    }

    fn dim(&self) -> usize {
        match self {
            Self::I64(s) => s.len(),
            Self::Big(s) => s.len(),
        }
    }
}

/// FIFO flat row buffer for one occupied cell, mirroring Python `_CellMembers`.
#[derive(Clone, Debug)]
struct CellMembers {
    dim: usize,
    rows: Vec<f64>,
    start: usize,
    count: usize,
}

impl CellMembers {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            rows: Vec::with_capacity(dim),
            start: 0,
            count: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    fn live_slice(&self) -> &[f64] {
        &self.rows[self.start * self.dim..(self.start + self.count) * self.dim]
    }

    fn append(&mut self, point: &[f64]) {
        self.rows.extend_from_slice(point);
        self.count += 1;
    }

    fn pop_oldest(&mut self) {
        self.start += 1;
        self.count -= 1;
        let total_rows = self.rows.len() / self.dim;
        if total_rows > 2 && 4 * self.count < total_rows {
            self.rows.drain(0..self.start * self.dim);
            self.start = 0;
            self.rows.shrink_to((2 * self.count + 1) * self.dim);
        }
    }
}

/// Bounded cell-neighborhood streaming outlier detector (`NETS`).
#[derive(Clone, Debug)]
pub struct CellNeighborhoodDetector {
    k: usize,
    radius: f64,
    window_size: usize,
    slide_size: usize,
    warm_up: usize,
    distance_tolerance: f64,
    radius_m: u64,
    radius_e: i32,
    distance_limit_sq: f64,
    max_cell_delta: CellDelta,

    dim: Option<usize>,
    samples_seen: usize,
    /// FIFO queue of `(cell_key, point)` for O(1) eviction and deterministic export.
    window_cells: VecDeque<CellKey>,
    window_points: VecDeque<f64>,
    /// Occupied cells whose coordinates all fit in `i64`.
    small_cells: HashMap<Box<[i64]>, CellMembers>,
    /// Occupied cells with at least one coordinate outside `i64`.
    big_cells: HashMap<Box<[CellCoord]>, CellMembers>,
    /// Single-entry neighbor cache for an existing cell (cleared on cell birth/death).
    neighbor_cache: Option<(CellKey, Vec<CellKey>)>,
    /// Dimension and radius are fixed until reset, which clears the table.
    /// Flat row-major buffer of length `n_offsets * dim`.
    neighbor_offsets: Option<Vec<i64>>,
    /// Reusable coordinate scratch buffers for zero-alloc slice probing.
    coord_scratch: Vec<i64>,
    probe_scratch: Vec<i64>,
}

impl CellNeighborhoodDetector {
    /// Construct a new bounded cell-neighborhood detector.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError::InvalidParam`] when hyperparameters are out of range.
    pub fn new(
        k: usize,
        radius: f64,
        window_size: usize,
        slide_size: usize,
        warm_up: usize,
        distance_tolerance: f64,
    ) -> Result<Self, NetsError> {
        if k == 0 {
            return Err(NetsError::InvalidParam("k must be a positive integer"));
        }
        if window_size == 0 {
            return Err(NetsError::InvalidParam(
                "window_size must be a positive integer",
            ));
        }
        if slide_size == 0 {
            return Err(NetsError::InvalidParam(
                "slide_size must be a positive integer",
            ));
        }
        if warm_up == 0 {
            return Err(NetsError::InvalidParam(
                "warm_up must be a positive integer",
            ));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(NetsError::InvalidParam(
                "radius must be finite and positive",
            ));
        }
        if window_size <= k {
            return Err(NetsError::InvalidParam(
                "window_size must be greater than k",
            ));
        }
        if !distance_tolerance.is_finite() || distance_tolerance < 0.0 {
            return Err(NetsError::InvalidParam(
                "distance_tolerance must be finite and non-negative",
            ));
        }

        let Some((_, radius_m, radius_e)) = decompose_f64(radius) else {
            return Err(NetsError::InvalidParam(
                "radius must be finite and positive",
            ));
        };
        let distance_limit_sq = radius * radius + distance_tolerance;
        let distance_bound = next_up_f64(distance_limit_sq);
        let accepted_radius = next_up_f64(distance_bound.sqrt());
        let cell_radius = next_up_f64(accepted_radius / radius);
        let max_cell_delta = CellDelta::from_cell_radius(cell_radius);

        Ok(Self {
            k,
            radius,
            window_size,
            slide_size,
            warm_up,
            distance_tolerance,
            radius_m,
            radius_e,
            distance_limit_sq,
            max_cell_delta,
            dim: None,
            samples_seen: 0,
            window_cells: VecDeque::new(),
            window_points: VecDeque::new(),
            small_cells: HashMap::new(),
            big_cells: HashMap::new(),
            neighbor_cache: None,
            neighbor_offsets: None,
            coord_scratch: Vec::new(),
            probe_scratch: Vec::new(),
        })
    }

    /// Configured `k`.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Configured `radius`.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Configured `window_size`.
    #[must_use]
    pub const fn window_size(&self) -> usize {
        self.window_size
    }

    /// Configured `slide_size`.
    #[must_use]
    pub const fn slide_size(&self) -> usize {
        self.slide_size
    }

    /// Configured `warm_up`.
    #[must_use]
    pub const fn warm_up(&self) -> usize {
        self.warm_up
    }

    /// Configured `distance_tolerance`.
    #[must_use]
    pub const fn distance_tolerance(&self) -> f64 {
        self.distance_tolerance
    }

    /// Number of samples processed via [`Self::learn`].
    #[must_use]
    pub const fn n_samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Whether the detector is ready to emit non-zero scores.
    #[must_use]
    pub fn ready(&self) -> bool {
        let warm_target = self.warm_up.saturating_mul(self.slide_size);
        self.samples_seen >= warm_target && self.window_cells.len() > self.k
    }

    /// `(ready, observed, required)` matching `Readiness`.
    #[must_use]
    pub fn readiness(&self) -> (bool, usize, usize) {
        let warm_target = self.warm_up.saturating_mul(self.slide_size);
        let required = warm_target.max(self.k + 1);
        (self.ready(), self.samples_seen, required)
    }

    /// Reset all learned state while preserving hyperparameters.
    pub fn reset(&mut self) {
        self.dim = None;
        self.samples_seen = 0;
        self.window_cells.clear();
        self.window_points.clear();
        self.small_cells.clear();
        self.big_cells.clear();
        self.neighbor_cache = None;
        self.neighbor_offsets = None;
        self.coord_scratch.clear();
        self.probe_scratch.clear();
    }

    fn total_cells(&self) -> usize {
        self.small_cells.len() + self.big_cells.len()
    }

    fn contains_cell(&self, cell: &CellKey) -> bool {
        match cell {
            CellKey::I64(key) => self.small_cells.contains_key(key.as_ref()),
            CellKey::Big(key) => self.big_cells.contains_key(key.as_ref()),
        }
    }

    fn get_members(&self, cell: &CellKey) -> Option<&CellMembers> {
        match cell {
            CellKey::I64(key) => self.small_cells.get(key.as_ref()),
            CellKey::Big(key) => self.big_cells.get(key.as_ref()),
        }
    }

    fn validate_values(&self, values: &[f64]) -> Result<(), NetsError> {
        if values.is_empty() {
            return Err(NetsError::Empty);
        }
        if let Some(expected) = self.dim {
            if values.len() != expected {
                return Err(NetsError::Dimension {
                    expected,
                    got: values.len(),
                });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(NetsError::NotFinite);
        }
        Ok(())
    }

    /// Retain one validated observation and evict the oldest when full.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn learn(&mut self, values: &[f64]) -> Result<(), NetsError> {
        self.validate_values(values)?;
        let dim = values.len();
        if self.dim.is_none() {
            self.dim = Some(dim);
            self.coord_scratch.reserve(dim);
            self.probe_scratch.reserve(dim);
        }

        match fill_cell_coords(
            values,
            self.radius_m,
            self.radius_e,
            &mut self.coord_scratch,
        ) {
            Ok(()) => {
                let key_slice = self.coord_scratch.as_slice();
                if let Some(members) = self.small_cells.get_mut(key_slice) {
                    members.append(values);
                } else {
                    self.neighbor_cache = None;
                    let mut members = CellMembers::new(dim);
                    members.append(values);
                    self.small_cells.insert(key_slice.into(), members);
                }
                self.window_cells.push_back(CellKey::I64(key_slice.into()));
            }
            Err((idx, big)) => {
                let cell = finish_big_cell(
                    &self.coord_scratch,
                    idx,
                    big,
                    values,
                    self.radius_m,
                    self.radius_e,
                );
                if let Some(members) = self.big_cells.get_mut(cell.as_ref()) {
                    members.append(values);
                } else {
                    self.neighbor_cache = None;
                    let mut members = CellMembers::new(dim);
                    members.append(values);
                    self.big_cells.insert(cell.clone(), members);
                }
                self.window_cells.push_back(CellKey::Big(cell));
            }
        }
        self.window_points.extend(values.iter().copied());

        if self.window_cells.len() > self.window_size {
            if let Some(old_cell) = self.window_cells.pop_front() {
                for _ in 0..dim {
                    self.window_points.pop_front();
                }
                match old_cell {
                    CellKey::I64(key) => {
                        let remove_cell =
                            if let Some(members) = self.small_cells.get_mut(key.as_ref()) {
                                members.pop_oldest();
                                members.is_empty()
                            } else {
                                false
                            };
                        if remove_cell {
                            self.small_cells.remove(key.as_ref());
                            self.neighbor_cache = None;
                        }
                    }
                    CellKey::Big(key) => {
                        let remove_cell =
                            if let Some(members) = self.big_cells.get_mut(key.as_ref()) {
                                members.pop_oldest();
                                members.is_empty()
                            } else {
                                false
                            };
                        if remove_cell {
                            self.big_cells.remove(key.as_ref());
                            self.neighbor_cache = None;
                        }
                    }
                }
            }
        }
        self.samples_seen += 1;
        Ok(())
    }

    fn build_offsets(dim: usize, span: i64) -> Vec<i64> {
        let side = (2 * span + 1) as usize;
        let total = side.pow(dim as u32);
        let mut out = Vec::with_capacity(total * dim);
        let mut current = vec![-span; dim];
        loop {
            out.extend_from_slice(&current);
            let mut axis = dim;
            while axis > 0 {
                axis -= 1;
                if current[axis] < span {
                    current[axis] += 1;
                    break;
                }
                current[axis] = -span;
                if axis == 0 {
                    return out;
                }
            }
            if dim == 0 {
                return out;
            }
        }
    }

    // Enumerate the grid only when it is no larger than the occupied-cell scan.
    fn offset_span(&self, dim: usize) -> Option<i64> {
        let CellDelta::U64(span) = self.max_cell_delta else {
            return None;
        };
        let side = span.checked_mul(2)?.checked_add(1)?;
        let count = side.checked_pow(dim.try_into().ok()?)?;
        let limit = self.total_cells().min(MAX_NEIGHBOR_OFFSETS);
        (count <= limit as u64).then_some(span as i64)
    }

    fn ensure_offsets(&mut self, dim: usize) -> bool {
        if let Some(span) = self.offset_span(dim) {
            self.neighbor_offsets
                .get_or_insert_with(|| Self::build_offsets(dim, span));
            true
        } else {
            false
        }
    }

    fn probe_i64_offset(
        base: &[i64],
        offset: &[i64],
        probe: &mut Vec<i64>,
    ) -> Result<(), Box<[CellCoord]>> {
        probe.clear();
        for (i, (&b, &d)) in base.iter().zip(offset.iter()).enumerate() {
            if let Some(sum) = b.checked_add(d) {
                probe.push(sum);
            } else {
                let mut coords = Vec::with_capacity(base.len());
                for &c in &*probe {
                    coords.push(CellCoord::I64(c));
                }
                coords.push(CellCoord::I64(b).add_i64(d));
                for j in (i + 1)..base.len() {
                    coords.push(CellCoord::I64(base[j]).add_i64(offset[j]));
                }
                return Err(coords.into_boxed_slice());
            }
        }
        Ok(())
    }

    fn candidate_cells(&mut self, cell: &CellKey) -> Vec<CellKey> {
        let dim = cell.dim();
        if self.ensure_offsets(dim) {
            let offsets = self
                .neighbor_offsets
                .as_deref()
                .expect("offsets initialized");
            let mut out = Vec::new();
            match cell {
                CellKey::I64(base) => {
                    for offset in offsets.chunks_exact(dim) {
                        match Self::probe_i64_offset(base, offset, &mut self.probe_scratch) {
                            Ok(()) => {
                                let probe = self.probe_scratch.as_slice();
                                if self.small_cells.contains_key(probe) {
                                    out.push(CellKey::I64(probe.into()));
                                }
                            }
                            Err(coords) => {
                                if !self.big_cells.is_empty()
                                    && self.big_cells.contains_key(coords.as_ref())
                                {
                                    out.push(CellKey::Big(coords));
                                }
                            }
                        }
                    }
                }
                CellKey::Big(base) => {
                    for offset in offsets.chunks_exact(dim) {
                        let candidate = offset_big_coords(base, offset);
                        if self.contains_cell(&candidate) {
                            out.push(candidate);
                        }
                    }
                }
            }
            out
        } else {
            let mut out = Vec::new();
            match cell {
                CellKey::I64(base) => {
                    for key in self.small_cells.keys() {
                        if is_neighbor_i64(key, base, &self.max_cell_delta) {
                            out.push(CellKey::I64(key.clone()));
                        }
                    }
                    for key in self.big_cells.keys() {
                        if is_neighbor_coords_i64(key, base, &self.max_cell_delta) {
                            out.push(CellKey::Big(key.clone()));
                        }
                    }
                }
                CellKey::Big(base) => {
                    for key in self.small_cells.keys() {
                        if is_neighbor_coords_i64(base, key, &self.max_cell_delta) {
                            out.push(CellKey::I64(key.clone()));
                        }
                    }
                    for key in self.big_cells.keys() {
                        if is_neighbor_coords(key, base, &self.max_cell_delta) {
                            out.push(CellKey::Big(key.clone()));
                        }
                    }
                }
            }
            out
        }
    }

    fn score_cells(&self, values: &[f64], cells: &[CellKey]) -> f64 {
        let dim = values.len();
        let limit = self.distance_limit_sq;
        let close = 4.0 * (dim + 2) as f64 * f64::EPSILON * limit.abs() + 1e-300;
        let mut neighbors = 0;
        for cell in cells {
            let Some(members) = self.get_members(cell) else {
                continue;
            };
            if accumulate_members(members, values, dim, limit, close, self.k, &mut neighbors) {
                return 0.0;
            }
        }
        1.0 - (neighbors as f64) / (self.k as f64)
    }

    fn score_uncached_i64(&mut self, values: &[f64]) -> f64 {
        let dim = values.len();
        let limit = self.distance_limit_sq;
        let close = 4.0 * (dim + 2) as f64 * f64::EPSILON * limit.abs() + 1e-300;
        let mut neighbors = 0;
        if self.ensure_offsets(dim) {
            let offsets = self
                .neighbor_offsets
                .as_deref()
                .expect("offsets initialized");
            for offset in offsets.chunks_exact(dim) {
                match Self::probe_i64_offset(&self.coord_scratch, offset, &mut self.probe_scratch) {
                    Ok(()) => {
                        if let Some(members) = self.small_cells.get(self.probe_scratch.as_slice()) {
                            if accumulate_members(
                                members,
                                values,
                                dim,
                                limit,
                                close,
                                self.k,
                                &mut neighbors,
                            ) {
                                return 0.0;
                            }
                        }
                    }
                    Err(coords) => {
                        if !self.big_cells.is_empty() {
                            if let Some(members) = self.big_cells.get(coords.as_ref()) {
                                if accumulate_members(
                                    members,
                                    values,
                                    dim,
                                    limit,
                                    close,
                                    self.k,
                                    &mut neighbors,
                                ) {
                                    return 0.0;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (key, members) in &self.small_cells {
                if is_neighbor_i64(key, &self.coord_scratch, &self.max_cell_delta)
                    && accumulate_members(
                        members,
                        values,
                        dim,
                        limit,
                        close,
                        self.k,
                        &mut neighbors,
                    )
                {
                    return 0.0;
                }
            }
            for (key, members) in &self.big_cells {
                if is_neighbor_coords_i64(key, &self.coord_scratch, &self.max_cell_delta)
                    && accumulate_members(
                        members,
                        values,
                        dim,
                        limit,
                        close,
                        self.k,
                        &mut neighbors,
                    )
                {
                    return 0.0;
                }
            }
        }
        1.0 - (neighbors as f64) / (self.k as f64)
    }

    fn score_uncached_big(&mut self, values: &[f64], query: &[CellCoord]) -> f64 {
        let dim = values.len();
        let limit = self.distance_limit_sq;
        let close = 4.0 * (dim + 2) as f64 * f64::EPSILON * limit.abs() + 1e-300;
        let mut neighbors = 0;
        if self.ensure_offsets(dim) {
            let offsets = self
                .neighbor_offsets
                .as_deref()
                .expect("offsets initialized");
            for offset in offsets.chunks_exact(dim) {
                let candidate = offset_big_coords(query, offset);
                if let Some(members) = self.get_members(&candidate) {
                    if accumulate_members(
                        members,
                        values,
                        dim,
                        limit,
                        close,
                        self.k,
                        &mut neighbors,
                    ) {
                        return 0.0;
                    }
                }
            }
        } else {
            for (key, members) in &self.small_cells {
                if is_neighbor_coords_i64(query, key, &self.max_cell_delta)
                    && accumulate_members(
                        members,
                        values,
                        dim,
                        limit,
                        close,
                        self.k,
                        &mut neighbors,
                    )
                {
                    return 0.0;
                }
            }
            for (key, members) in &self.big_cells {
                if is_neighbor_coords(key, query, &self.max_cell_delta)
                    && accumulate_members(
                        members,
                        values,
                        dim,
                        limit,
                        close,
                        self.k,
                        &mut neighbors,
                    )
                {
                    return 0.0;
                }
            }
        }
        1.0 - (neighbors as f64) / (self.k as f64)
    }

    /// Count exact neighbors within `radius`, returning `1 - min(count / k, 1)`.
    ///
    /// Note: takes `&mut self` only to update the single-entry neighbor cache
    /// for existing cells (never growing memory or affecting observable state).
    ///
    /// # Errors
    ///
    /// Returns [`NetsError`] if `values` is empty, non-finite, or mismatched in width.
    pub fn score(&mut self, values: &[f64]) -> Result<f64, NetsError> {
        self.validate_values(values)?;
        if !self.ready() {
            return Ok(0.0);
        }
        match fill_cell_coords(
            values,
            self.radius_m,
            self.radius_e,
            &mut self.coord_scratch,
        ) {
            Ok(()) => {
                if let Some((CellKey::I64(cached), candidates)) = &self.neighbor_cache {
                    if cached.as_ref() == self.coord_scratch.as_slice() {
                        return Ok(self.score_cells(values, candidates));
                    }
                }
                if !self.small_cells.contains_key(self.coord_scratch.as_slice()) {
                    return Ok(self.score_uncached_i64(values));
                }
                let query = CellKey::I64(self.coord_scratch.as_slice().into());
                let candidates = self.candidate_cells(&query);
                let score = self.score_cells(values, &candidates);
                self.neighbor_cache = Some((query, candidates));
                Ok(score)
            }
            Err((idx, big)) => {
                let coords = finish_big_cell(
                    &self.coord_scratch,
                    idx,
                    big,
                    values,
                    self.radius_m,
                    self.radius_e,
                );
                if let Some((CellKey::Big(cached), candidates)) = &self.neighbor_cache {
                    if cached.as_ref() == coords.as_ref() {
                        return Ok(self.score_cells(values, candidates));
                    }
                }
                if !self.big_cells.contains_key(coords.as_ref()) {
                    return Ok(self.score_uncached_big(values, &coords));
                }
                let query = CellKey::Big(coords);
                let candidates = self.candidate_cells(&query);
                let score = self.score_cells(values, &candidates);
                self.neighbor_cache = Some((query, candidates));
                Ok(score)
            }
        }
    }

    /// Export learned state in FIFO arrival order (oldest first).
    #[must_use]
    pub fn export(&self) -> NetsState {
        NetsState {
            dim: self.dim,
            samples_seen: self.samples_seen,
            window: self.window_points.iter().copied().collect(),
        }
    }

    /// Replace learned state with one from [`Self::export`] or Python.
    ///
    /// # Errors
    ///
    /// Returns [`NetsError::InvalidState`] without modifying the detector if
    /// `state` is inconsistent.
    pub fn import(&mut self, state: &NetsState) -> Result<(), NetsError> {
        let invalid = NetsError::InvalidState;
        let (dim, rows) = match state.dim {
            None => {
                if !state.window.is_empty() || state.samples_seen != 0 {
                    return Err(invalid(
                        "uninitialized NETS cannot hold window points or samples_seen",
                    ));
                }
                (None, 0)
            }
            Some(d) => {
                if d == 0
                    || state.window.len() % d != 0
                    || !state.window.iter().all(|v| v.is_finite())
                {
                    return Err(invalid("window does not hold finite d-wide points"));
                }
                let rows = state.window.len() / d;
                if rows > self.window_size {
                    return Err(invalid("window exceeds window_size"));
                }
                if rows == 0 && state.samples_seen > 0 {
                    return Err(invalid("samples_seen > 0 requires non-empty window"));
                }
                if state.samples_seen < rows {
                    return Err(invalid("samples_seen cannot be smaller than window length"));
                }
                (Some(d), rows)
            }
        };

        self.reset();
        self.dim = dim;
        self.samples_seen = state.samples_seen;
        if let Some(d) = dim {
            self.coord_scratch.reserve(d);
            self.probe_scratch.reserve(d);
            self.window_cells.reserve(rows);
            self.window_points.reserve(state.window.len());
            for row in state.window.chunks_exact(d) {
                let cell = CellKey::from_point(row, self.radius_m, self.radius_e);
                match &cell {
                    CellKey::I64(key) => {
                        self.small_cells
                            .entry(key.clone())
                            .or_insert_with(|| CellMembers::new(d))
                            .append(row);
                    }
                    CellKey::Big(key) => {
                        self.big_cells
                            .entry(key.clone())
                            .or_insert_with(|| CellMembers::new(d))
                            .append(row);
                    }
                }
                self.window_cells.push_back(cell);
                self.window_points.extend(row.iter().copied());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "exact round-trip and boundary checks")]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn exact_cell_floor_handles_extreme_floats() {
        let (_, m_r, e_r) = decompose_f64(1e-320).unwrap();
        let pos = exact_cell_floor(1.0, m_r, e_r);
        let neg = exact_cell_floor(-1.0, m_r, e_r);
        assert!(matches!(pos, CellCoord::Big { neg: false, .. }));
        assert!(matches!(neg, CellCoord::Big { neg: true, .. }));

        let (_, m1, e1) = decompose_f64(1.5).unwrap();
        assert_eq!(exact_cell_floor(0.0, m1, e1), CellCoord::I64(0));
        assert_eq!(exact_cell_floor(1.5, m1, e1), CellCoord::I64(1));
        assert_eq!(exact_cell_floor(-1.5, m1, e1), CellCoord::I64(-1));
        assert_eq!(exact_cell_floor(-1.500_001, m1, e1), CellCoord::I64(-2));
        assert_eq!(exact_cell_floor(1e-300, m1, e1), CellCoord::I64(0));
        assert_eq!(exact_cell_floor(-1e-300, m1, e1), CellCoord::I64(-1));
    }

    #[test]
    fn small_radius_and_subnormal_and_large_offset() {
        // Small radius: quotient overflows f64.
        let mut small = CellNeighborhoodDetector::new(2, 1e-320, 5, 1, 1, 1e-9).unwrap();
        for v in [1.0, 2.0, 3.0] {
            small.learn(&[v]).unwrap();
        }
        assert_eq!(small.score(&[1.0]).unwrap(), 0.5);

        // Subnormal squared distance rounding.
        let mut sub = CellNeighborhoodDetector::new(2, 1e-200, 5, 1, 1, f64::from_bits(1)).unwrap();
        for v in [2.5e-162, 1.0, 2.0] {
            sub.learn(&[v]).unwrap();
        }
        assert_eq!(sub.score(&[0.0]).unwrap(), 0.5);

        // Large offset 1e16.
        let eps = next_up_f64(3.51);
        let mut far = CellNeighborhoodDetector::new(2, 0.7, 5, 1, 1, eps).unwrap();
        let offset = 1e16;
        for v in [offset, offset + 100.0, offset + 200.0] {
            far.learn(&[v]).unwrap();
        }
        assert_eq!(far.score(&[offset + 2.0]).unwrap(), 0.5);
    }

    #[test]
    fn offsets_and_cached_neighbors_follow_the_window() {
        let mut model = CellNeighborhoodDetector::new(4, 1.0, 25, 1, 1, 0.0).unwrap();
        for x in 0..5 {
            model.learn(&[f64::from(x)]).unwrap();
        }
        assert_eq!(model.score(&[0.0]).unwrap(), 0.5);
        assert!(model.neighbor_offsets.is_some());
        // A score-only query outside the window must not evict an occupied cell.
        let cached = model.neighbor_cache.clone();
        assert_eq!(model.score(&[-1.0]).unwrap(), 0.75);
        assert_eq!(model.neighbor_cache, cached);

        model.reset();
        for x in 0..5 {
            for y in 0..5 {
                model.learn(&[f64::from(x), f64::from(y)]).unwrap();
            }
        }
        // Exactly 25 occupied cells. The table now spans two axes.
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.25);
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.25);
        model.learn(&[4.0, 4.0]).unwrap();
        // Eviction invalidates the cache and brings the scan below 25 cells.
        assert_eq!(model.score(&[0.0, 0.0]).unwrap(), 0.5);
    }

    #[test]
    fn imported_state_continues_exactly() {
        let mut rng = Rng::new(19);
        let mut original = CellNeighborhoodDetector::new(4, 1.0, 16, 2, 2, 1e-9).unwrap();
        for _ in 0..30 {
            let p = [rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)];
            original.learn(&p).unwrap();
        }
        let snapshot = original.export();
        let mut restored = CellNeighborhoodDetector::new(4, 1.0, 16, 2, 2, 1e-9).unwrap();
        restored.import(&snapshot).unwrap();

        for _ in 0..25 {
            let p = [rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)];
            assert_eq!(original.score(&p).unwrap(), restored.score(&p).unwrap());
            original.learn(&p).unwrap();
            restored.learn(&p).unwrap();
        }
    }

    #[test]
    fn inconsistent_state_is_rejected() {
        let mut det = CellNeighborhoodDetector::new(2, 1.0, 4, 1, 1, 1e-9).unwrap();
        let bad = NetsState {
            dim: Some(2),
            samples_seen: 10,
            window: vec![0.0; 10], // 5 rows > window_size 4
        };
        assert!(det.import(&bad).is_err());
        assert_eq!(det.n_samples_seen(), 0);
    }
}
