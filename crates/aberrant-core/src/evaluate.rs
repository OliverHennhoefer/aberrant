//! Evaluation of finite binary ranking samples and range-aware metrics.

pub mod forecast;

use crate::reduction::array_sum;
use std::cmp::Ordering;

/// Average precision, area under the ROC curve and label prevalence.
/// Missing classes have the same undefined metrics as in Python.
pub type Ranking = (Option<f64>, Option<f64>, Option<f64>);

/// Sort once and consume complete blocks of tied scores. Drop collinear ROC
/// thresholds exactly as the reference before reducing trapezoid areas.
///
/// # Errors
/// Return an error for non-binary labels or nonfinite scores.
pub fn ranking(mut pairs: Vec<(u8, f64)>, block: usize) -> Result<Ranking, &'static str> {
    if pairs.is_empty() {
        return Ok((None, None, None));
    }
    if pairs
        .iter()
        .any(|&(label, score)| label > 1 || !score.is_finite())
    {
        return Err("ranking requires binary labels and finite scores");
    }
    pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let mut counts = Vec::new();
    let mut positives = 0;
    for (i, &(label, score)) in pairs.iter().enumerate() {
        positives += usize::from(label);
        if i + 1 == pairs.len() || score > pairs[i + 1].1 {
            counts.push((positives, i + 1 - positives));
        }
    }
    let prevalence = Some(positives as f64 / pairs.len() as f64);
    if positives == 0 {
        return Ok((None, None, prevalence));
    }
    let mut contributions = Vec::with_capacity(counts.len());
    let mut previous = 0.;
    let total = positives as f64;
    for &(tp, fp) in &counts {
        let recall = tp as f64 / total;
        let precision = tp as f64 / (tp + fp) as f64;
        contributions.push((previous - recall) * precision);
        previous = recall;
    }
    // Precision-recall curves have decreasing recall.
    contributions.reverse();
    let ap = Some((-array_sum(&contributions, block)).max(0.));
    if positives == pairs.len() {
        return Ok((ap, None, prevalence));
    }
    contributions.clear();
    let negatives = (pairs.len() - positives) as f64;
    let (mut last_x, mut last_y) = (0., 0.);
    for (i, &(tp, fp)) in counts.iter().enumerate() {
        if i > 0 && i + 1 < counts.len() {
            let left = counts[i - 1];
            let right = counts[i + 1];
            if (tp - left.0, fp - left.1) == (right.0 - tp, right.1 - fp) {
                continue;
            }
        }
        let x = fp as f64 / negatives;
        let y = tp as f64 / total;
        contributions.push((x - last_x) * (y + last_y) / 2.);
        last_x = x;
        last_y = y;
    }
    Ok((ap, Some(array_sum(&contributions, block)), prevalence))
}

/// Precomputed ordering and threshold counters over either all `n` events or
/// only the merged anomaly region widened by `max_margin / 2`.
#[derive(Clone, Debug)]
enum CurveIndex {
    Full {
        order: Vec<usize>,
        found: Vec<usize>,
    },
    Compact {
        max_margin: usize,
        labels: Vec<f64>,
        ranges: Vec<(usize, usize)>,
        order: Vec<usize>,
        reached: Vec<usize>,
        found: Vec<usize>,
    },
}

#[derive(Clone, Copy)]
struct CurveSlice<'a> {
    labels: &'a [f64],
    ranges: &'a [(usize, usize)],
    order: &'a [usize],
    reached: &'a [usize],
    found: &'a [usize],
}

/// Common ordering, thresholds and range endpoints across all margins.
#[derive(Clone, Debug)]
pub struct RangeCurves {
    labels: Vec<f64>,
    scores: Vec<f64>,
    grid: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    predicted: Vec<usize>,
    index: CurveIndex,
}

fn merged_region(ranges: &[(usize, usize)], half: usize, n: usize) -> Vec<(usize, usize)> {
    let mut near = Vec::new();
    let mut start = ranges[0].0.saturating_sub(half);
    let mut end = ranges[0].1.saturating_add(half).min(n - 1);
    for &(left, right) in &ranges[1..] {
        let next_start = left.saturating_sub(half);
        let next_end = right.saturating_add(half).min(n - 1);
        if next_start <= end.saturating_add(1) {
            end = end.max(next_end);
        } else {
            near.push((start, end));
            start = next_start;
            end = next_end;
        }
    }
    near.push((start, end));
    near
}

fn sort_and_threshold(
    scores: &[f64],
    labels: &[f64],
    grid: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut order: Vec<_> = (0..scores.len()).collect();
    // Scores are finite. A stable numeric sort leaves -0.0 and +0.0
    // in arrival order when accumulating fractional credit.
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal));
    let mut reached_by_grid = Vec::with_capacity(grid.len());
    let mut found = Vec::with_capacity(grid.len());
    let (mut reached, mut positives) = (0, 0);
    for &threshold in grid {
        while reached < order.len() && scores[order[reached]] >= threshold {
            positives += usize::from(labels[order[reached]] > 0.);
            reached += 1;
        }
        reached_by_grid.push(reached);
        found.push(positives);
    }
    (order, reached_by_grid, found)
}

impl RangeCurves {
    /// Prepare a descending stable order. Zero contributions outside the
    /// widened ranges can stay out of the compact region for every margin up
    /// to `max_margin`.
    ///
    /// # Errors
    /// Require both classes, equal lengths and nonincreasing thresholds
    /// with at least one prediction per threshold.
    pub fn new(
        labels: Vec<f64>,
        scores: Vec<f64>,
        grid: Vec<f64>,
        max_margin: Option<usize>,
    ) -> Result<Self, &'static str> {
        if labels.len() != scores.len()
            || labels.iter().any(|v| ![0., 1.].contains(v))
            || !labels.contains(&1.)
            || !labels.contains(&0.)
            || grid.is_empty()
            || scores.iter().chain(&grid).any(|s| !s.is_finite())
            || grid.windows(2).any(|s| s[0] < s[1])
        {
            return Err("invalid binary series or threshold grid");
        }
        let n = scores.len();
        let mut ranges = Vec::new();
        let mut start = None;
        for (i, &label) in labels.iter().enumerate() {
            if label > 0. {
                start.get_or_insert(i);
            } else if let Some(first) = start.take() {
                ranges.push((first, i - 1));
            }
        }
        if let Some(first) = start {
            ranges.push((first, n - 1));
        }
        // `grid` is nonincreasing, so `idx` is the first threshold `<= s`,
        // meaning `s` counts toward `idx` and every later threshold.
        let mut counts = vec![0usize; grid.len()];
        for &s in &scores {
            let idx = grid.partition_point(|&t| t > s);
            if idx < counts.len() {
                counts[idx] += 1;
            }
        }
        let mut predicted = Vec::with_capacity(grid.len());
        let mut reached = 0;
        for count in counts {
            reached += count;
            if reached == 0 {
                return Err("threshold exceeds all scores");
            }
            predicted.push(reached);
        }
        if reached != n {
            return Err("threshold grid must cover the whole series");
        }
        let index = if let Some(m) = max_margin {
            let half_max = (m / 2).min(n);
            let near = merged_region(&ranges, half_max, n);
            let region_len: usize = near.iter().map(|&(a, b)| b - a + 1).sum();
            if region_len < n {
                let mut region_scores = Vec::with_capacity(region_len);
                let mut region_labels = Vec::with_capacity(region_len);
                let mut region_ranges = Vec::with_capacity(ranges.len());
                let mut offset = 0;
                let mut range_idx = 0;
                for &(a, b) in &near {
                    region_scores.extend_from_slice(&scores[a..=b]);
                    region_labels.extend_from_slice(&labels[a..=b]);
                    while range_idx < ranges.len() && ranges[range_idx].1 <= b {
                        let (left, right) = ranges[range_idx];
                        region_ranges.push((offset + (left - a), offset + (right - a)));
                        range_idx += 1;
                    }
                    offset += b - a + 1;
                }
                let (order, reached, found) =
                    sort_and_threshold(&region_scores, &region_labels, &grid);
                CurveIndex::Compact {
                    max_margin: m,
                    labels: region_labels,
                    ranges: region_ranges,
                    order,
                    reached,
                    found,
                }
            } else {
                let (order, _, found) = sort_and_threshold(&scores, &labels, &grid);
                CurveIndex::Full { order, found }
            }
        } else {
            let (order, _, found) = sort_and_threshold(&scores, &labels, &grid);
            CurveIndex::Full { order, found }
        };
        Ok(Self {
            labels,
            scores,
            grid,
            ranges,
            predicted,
            index,
        })
    }

    /// Number of score thresholds, excluding the curve's extra endpoints.
    #[must_use]
    pub fn thresholds(&self) -> usize {
        self.grid.len()
    }

    /// Maximum score in each widened segment. Adjacent segments stay
    /// separate when their inclusive endpoints do not intersect.
    fn peaks(&self, half: usize) -> Vec<f64> {
        let widen = |(left, right): (usize, usize)| {
            (
                left.saturating_sub(half),
                right.saturating_add(half).min(self.scores.len() - 1),
            )
        };
        let maximum = |start: usize, end: usize| {
            self.scores[start..=end]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let mut peaks = Vec::new();
        // Construction requires at least one positive label.
        let (mut start, mut end) = widen(self.ranges[0]);
        for &range in &self.ranges[1..] {
            let (left, right) = widen(range);
            if left > end {
                peaks.push(maximum(start, end));
                start = left;
            }
            end = right;
        }
        peaks.push(maximum(start, end));
        peaks.sort_unstable_by(f64::total_cmp);
        peaks
    }

    fn evaluate_curve(
        &self,
        slice: CurveSlice<'_>,
        margin: usize,
        half: usize,
        peaks: &[f64],
    ) -> [Vec<f64>; 3] {
        let n = self.scores.len();
        let mut soft = slice.labels.to_vec();
        if half > 0 {
            let weights: Vec<_> = (1..=half)
                .map(|d| (1. - d as f64 / margin as f64).sqrt())
                .collect();
            for &(left, right) in slice.ranges {
                for (v, w) in soft[right + 1..].iter_mut().zip(&weights) {
                    *v += w;
                }
                for (v, w) in soft[..left].iter_mut().rev().zip(&weights) {
                    *v += w;
                }
            }
        }
        let positives = slice.found[slice.found.len() - 1] as f64;
        let mut tpr = Vec::with_capacity(self.grid.len() + 2);
        let mut fpr = Vec::with_capacity(self.grid.len() + 2);
        let mut precision = Vec::with_capacity(self.grid.len() + 1);
        tpr.push(0.);
        fpr.push(0.);
        precision.push(1.);
        let (mut position, mut credit) = (0, 0.);
        for (i, &threshold) in self.grid.iter().enumerate() {
            let count = self.predicted[i];
            let limit = slice.reached[i];
            while position < limit {
                credit += soft[slice.order[position]].min(1.);
                position += 1;
            }
            let mass = positives.midpoint(positives + credit - slice.found[i] as f64);
            let hits = peaks.len() - peaks.partition_point(|&v| v < threshold);
            let existence = hits as f64 / peaks.len() as f64;
            tpr.push((credit / mass).min(1.) * existence);
            fpr.push((count as f64 - credit) / (n as f64 - mass));
            precision.push(credit / count as f64);
        }
        tpr.push(1.);
        fpr.push(1.);
        [tpr, fpr, precision]
    }

    /// Generate true and false positive rates and precision for one margin.
    /// The caller integrates the arrays with its own BLAS operations.
    #[must_use]
    pub fn curve(&self, margin: usize) -> [Vec<f64>; 3] {
        let half = (margin / 2).min(self.scores.len());
        let peaks = self.peaks(half);
        match &self.index {
            CurveIndex::Full { order, found } => self.evaluate_curve(
                CurveSlice {
                    labels: &self.labels,
                    ranges: &self.ranges,
                    order,
                    reached: &self.predicted,
                    found,
                },
                margin,
                half,
                &peaks,
            ),
            CurveIndex::Compact {
                max_margin,
                labels,
                ranges,
                order,
                reached,
                found,
            } if margin <= *max_margin => self.evaluate_curve(
                CurveSlice {
                    labels,
                    ranges,
                    order,
                    reached,
                    found,
                },
                margin,
                half,
                &peaks,
            ),
            CurveIndex::Compact { .. } => {
                let (order, _, found) = sort_and_threshold(&self.scores, &self.labels, &self.grid);
                self.evaluate_curve(
                    CurveSlice {
                        labels: &self.labels,
                        ranges: &self.ranges,
                        order: &order,
                        reached: &self.predicted,
                        found: &found,
                    },
                    margin,
                    half,
                    &peaks,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_ties_and_missing_classes() {
        assert_eq!(
            ranking(vec![(0, 1.), (1, 1.)], 0).unwrap(),
            (Some(0.5), Some(0.5), Some(0.5))
        );
        assert_eq!(
            ranking(vec![(1, 0.)], 0).unwrap(),
            (Some(1.), None, Some(1.))
        );
        assert_eq!(ranking(vec![(0, 2.)], 0).unwrap(), (None, None, Some(0.)));
        assert!(ranking(vec![(2, 2.)], 0).is_err());
    }
    #[test]
    fn stable_score_ties_include_both_zero_signs() {
        let curves =
            RangeCurves::new(vec![0., 1., 0., 0.], vec![-0., 0., -0., 0.], vec![0.], None).unwrap();
        let CurveIndex::Full { order, .. } = curves.index else {
            panic!("expected full curve index");
        };
        assert_eq!(order, [0, 1, 2, 3]);
    }

    #[test]
    fn late_first_segment_does_not_create_a_peak_at_zero() {
        let state = RangeCurves::new(
            vec![0., 0., 1., 0., 1.],
            vec![9., 2., 1., 3., 2.],
            vec![3., 2., 1.],
            None,
        )
        .unwrap();
        assert_eq!(state.peaks(0), [1., 2.]);
        assert_eq!(state.peaks(1), [3.]);
        assert_eq!(state.peaks(2), [9.]);
    }

    #[test]
    fn touching_and_separate_segments() {
        let state = RangeCurves::new(
            vec![1., 0., 1., 0., 0., 1.],
            vec![2., 1., 1., 0., 0., 1.],
            vec![2., 1., 0.],
            None,
        )
        .unwrap();
        assert_eq!(state.peaks(0), [1., 1., 2.]);
        assert_eq!(state.peaks(1), [1., 2.]);
        assert_eq!(state.peaks(2), [2.]);
        assert_eq!(state.curve(0)[2], [1., 1., 0.75, 0.5]);
        assert_eq!(state.curve(0), state.curve(1));
    }
    #[test]
    fn sparse_region_matches_full_and_falls_back_beyond_max_margin() {
        let n = 60;
        let mut labels = vec![0.; n];
        for i in [10, 11, 12, 30, 31, 48] {
            labels[i] = 1.;
        }
        let scores: Vec<f64> = (0..n).map(|i| ((i * 17) % 13) as f64 - 6.).collect();
        let grid = vec![6., 5., 4., 2., 0., 0., -3., -6.];
        let full = RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), None).unwrap();
        let sparse =
            RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), Some(8)).unwrap();
        assert!(matches!(sparse.index, CurveIndex::Compact { .. }));
        for margin in 0..=20 {
            assert_eq!(sparse.curve(margin), full.curve(margin));
        }
        let zero = RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), Some(0)).unwrap();
        assert!(matches!(zero.index, CurveIndex::Compact { .. }));
        for margin in [0, 1, 5] {
            assert_eq!(zero.curve(margin), full.curve(margin));
        }
        let dense = RangeCurves::new(labels, scores, grid, Some(200)).unwrap();
        assert!(matches!(dense.index, CurveIndex::Full { .. }));
        assert_eq!(dense.curve(250), full.curve(250));
    }
    #[test]
    fn compact_region_respects_interval_boundaries() {
        // With max_margin = 4 (half_max = 2), range [5, 5] widens to [3, 7]
        // and range [10, 10] widens to [8, 12] (touching: next_start == end + 1),
        // while range [11, 11] widens to [9, 13] (gap of 1 index at 8).
        let mut labels_touch = vec![0.; 20];
        labels_touch[5] = 1.;
        labels_touch[10] = 1.;
        let mut labels_gap = vec![0.; 20];
        labels_gap[5] = 1.;
        labels_gap[11] = 1.;
        let scores: Vec<f64> = (0..20).map(|i| ((i * 7) % 11) as f64).collect();
        let grid = vec![10., 8., 5., 2., 0.];
        for labels in [labels_touch, labels_gap] {
            let full =
                RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), None).unwrap();
            let compact = RangeCurves::new(labels, scores.clone(), grid.clone(), Some(4)).unwrap();
            assert!(matches!(compact.index, CurveIndex::Compact { .. }));
            for margin in 0..=8 {
                assert_eq!(compact.curve(margin), full.curve(margin));
            }
        }
    }
    #[test]
    fn signed_zero_ties_and_threshold_errors() {
        let labels = vec![0., 1., 0., 0., 0., 0., 0., 1., 0., 0.];
        let scores = vec![-0.0, 0.0, -0.0, 0.0, 1.0, -1.0, 0.0, -0.0, 0.0, -0.0];
        let grid = vec![1.0, 0.0, -0.0, -1.0];
        let full = RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), None).unwrap();
        let sparse =
            RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), Some(2)).unwrap();
        for margin in 0..=6 {
            assert_eq!(sparse.curve(margin), full.curve(margin));
        }
        assert_eq!(
            RangeCurves::new(labels.clone(), scores.clone(), vec![2.0, -1.0], Some(2)).unwrap_err(),
            "threshold exceeds all scores"
        );
        assert_eq!(
            RangeCurves::new(labels.clone(), scores.clone(), vec![1.0, 0.0], Some(2)).unwrap_err(),
            "threshold grid must cover the whole series"
        );
        assert_eq!(
            RangeCurves::new(labels, scores, vec![0.0, 1.0], Some(2)).unwrap_err(),
            "invalid binary series or threshold grid"
        );
    }
}
