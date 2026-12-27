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
    let mut has_positive = false;
    for &(label, score) in &pairs {
        if label > 1 || !score.is_finite() {
            return Err("ranking requires binary labels and finite scores");
        }
        has_positive |= label == 1;
    }
    if !has_positive {
        return Ok((None, None, Some(0.)));
    }
    pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let n = pairs.len();
    let mut positives = 0;
    let mut previous = pairs[0].1;
    // Finish each tie group at the next lower score. Consuming the pairs
    // lets the counts reuse their allocation.
    let mut counts: Vec<_> = pairs
        .into_iter()
        .enumerate()
        .filter_map(|(i, (label, score))| {
            let result = (score < previous).then_some((positives, i - positives));
            previous = score;
            positives += usize::from(label);
            result
        })
        .collect();
    counts.push((positives, n - positives));
    let prevalence = Some(positives as f64 / n as f64);
    let mut contributions = Vec::with_capacity(counts.len());
    let total = positives as f64;
    // Precision-recall curves have decreasing recall. Emit each step
    // directly in reduction order, down to the implicit zero at the end.
    let ap_step = |previous_tp: usize, (tp, fp): (usize, usize)| {
        let precision = tp as f64 / (tp + fp) as f64;
        (previous_tp as f64 / total - tp as f64 / total) * precision
    };
    contributions.extend(counts.windows(2).rev().map(|w| ap_step(w[0].0, w[1])));
    contributions.push(ap_step(0, counts[0]));
    let ap = Some((-array_sum(&contributions, block)).max(0.));
    if positives == n {
        return Ok((ap, None, prevalence));
    }
    contributions.clear();
    let negatives = (n - positives) as f64;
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

// An event in a gap may have its two closest ranges on the same side.
fn range_distances(ranges: &[(usize, usize)], i: usize) -> [usize; 2] {
    let split = ranges.partition_point(|&(_, end)| end < i);
    if ranges.get(split).is_some_and(|&(start, _)| start <= i) {
        return [0, 0];
    }
    let mut first = usize::MAX;
    let mut second = usize::MAX;
    for &(left, right) in &ranges[split.saturating_sub(2)..(split + 2).min(ranges.len())] {
        let d = left.saturating_sub(i) + i.saturating_sub(right);
        second = second.min(first.max(d));
        first = first.min(d);
    }
    [first, second]
}

#[derive(Clone, Debug)]
struct CurveIndex {
    half: usize,
    // Smallest half-width at which every retained event earns one unit.
    full_credit: usize,
    distances: Vec<[usize; 2]>,
    // Predicted events, true positives and retained events at each threshold.
    counts: Vec<[usize; 3]>,
}

impl CurveIndex {
    fn new(ranges: &[(usize, usize)], scores: &[f64], grid: &[f64], half: usize) -> Self {
        // Only events in the widest region can earn credit. Others still
        // count towards the number of predictions at each threshold.
        let mut counts = vec![[0; 3]; grid.len()];
        let mut tally = |span: &[f64], column: usize| {
            for &score in span {
                let rank = grid.partition_point(|&t| t > score);
                if let Some(bucket) = counts.get_mut(rank) {
                    bucket[column] += 1;
                }
            }
        };
        let mut order = Vec::new();
        let mut end = 0;
        for &(left, right) in ranges {
            let start = end.max(left.saturating_sub(half));
            tally(&scores[end..start], 0);
            end = (right + half + 1).min(scores.len());
            if half == 0 {
                // All retained events are positives. Their order is irrelevant.
                tally(&scores[start..end], 1);
            } else {
                order.extend(start..end);
            }
        }
        tally(&scores[end..], 0);
        // A numeric stable sort keeps both signs of zero in time order.
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal));
        let mut distances = Vec::with_capacity(order.len());
        let (mut skipped, mut found, mut full_credit) = (0, 0, 0);
        for (&threshold, bucket) in grid.iter().zip(&mut counts) {
            skipped += bucket[0];
            found += bucket[1];
            while let Some(&i) = order.get(distances.len()) {
                if scores[i] < threshold {
                    break;
                }
                let pair = range_distances(ranges, i);
                found += usize::from(pair[0] == 0);
                full_credit = full_credit.max(pair[1]);
                distances.push(pair);
            }
            let reached = if half == 0 { found } else { distances.len() };
            *bucket = [skipped + reached, found, reached];
        }
        let half = if order.len() == scores.len() {
            scores.len()
        } else {
            half
        };
        Self {
            half,
            full_credit,
            distances,
            counts,
        }
    }
}

/// Common ordering, thresholds and range endpoints across all margins.
#[derive(Clone, Debug)]
pub struct RangeCurves {
    scores: Vec<f64>,
    grid: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    index: CurveIndex,
    // First half-width that merges all ranges and covers both endpoints.
    cover: usize,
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
        for (i, label) in labels.into_iter().enumerate() {
            if label > 0. {
                start.get_or_insert(i);
            } else if let Some(first) = start.take() {
                ranges.push((first, i - 1));
            }
        }
        if let Some(first) = start {
            ranges.push((first, n - 1));
        }
        let half = max_margin.map_or(n, |m| (m / 2).min(n));
        let index = CurveIndex::new(&ranges, &scores, &grid, half);
        if index.counts[0][0] == 0 {
            return Err("threshold exceeds all scores");
        }
        if index.counts[grid.len() - 1][0] != n {
            return Err("threshold grid must cover the whole series");
        }
        // Expanded endpoints must coincide or overlap. Adjacent runs
        // still count as separate segments in the reference.
        let cover = ranges
            .windows(2)
            .map(|w| (w[1].0 - w[0].1).div_ceil(2))
            .fold(
                ranges[0].0.max(n - 1 - ranges[ranges.len() - 1].1),
                usize::max,
            );
        Ok(Self {
            scores,
            grid,
            ranges,
            index,
            cover,
        })
    }

    /// Number of score thresholds, excluding the curve's extra endpoints.
    #[must_use]
    pub fn thresholds(&self) -> usize {
        self.grid.len()
    }

    // A segment is found as soon as its highest score meets a threshold.
    // Count that first hit once, then accumulate in descending grid order.
    fn hits(&self, half: usize) -> Vec<usize> {
        // Each grid threshold admits at least one prediction.
        if half >= self.cover {
            return vec![1; self.grid.len()];
        }
        let mut hits = vec![0; self.grid.len()];
        let mut start = self.ranges[0].0.saturating_sub(half);
        let mut end = (self.ranges[0].1 + half).min(self.scores.len() - 1);
        let mut record = |start: usize, end: usize| {
            let peak = self.scores[start..=end]
                .iter()
                .fold(
                    f64::NEG_INFINITY,
                    |best, &s| if s > best { s } else { best },
                );
            hits[self.grid.partition_point(|&threshold| threshold > peak)] += 1;
        };
        for &(left, right) in &self.ranges[1..] {
            let next = left.saturating_sub(half);
            if next > end {
                record(start, end);
                start = next;
            }
            end = (right + half).min(self.scores.len() - 1);
        }
        record(start, end);
        for i in 1..hits.len() {
            hits[i] += hits[i - 1];
        }
        hits
    }

    /// Generate true and false positive rates and precision for one margin.
    /// The caller integrates the arrays with its own BLAS operations.
    #[must_use]
    pub fn curve(&self, margin: usize) -> [Vec<f64>; 3] {
        let n = self.scores.len();
        let half = (margin / 2).min(n);
        let expanded;
        let index = if half > self.index.half {
            expanded = CurveIndex::new(&self.ranges, &self.scores, &self.grid, half);
            &expanded
        } else {
            &self.index
        };
        let saturated = half >= index.full_credit;
        let width = if saturated { 0 } else { half };
        let mut weights = vec![0.; width + 2];
        weights[0] = 1.;
        for (i, w) in weights[1..=width].iter_mut().enumerate() {
            *w = (1. - (i + 1) as f64 / margin as f64).sqrt();
        }
        let hits = self.hits(half);
        let segments = hits[hits.len() - 1] as f64;
        let positives = index.counts[self.grid.len() - 1][1] as f64;
        let mut tpr = vec![0.; hits.len() + 2];
        let mut fpr = vec![0.; hits.len() + 2];
        let mut precision = vec![0.; hits.len() + 1];
        precision[0] = 1.;
        let (mut position, mut credit) = (0, 0.);
        // Repeatedly adding 1.0 reaches the prefix count exactly, up to
        // 2^53 where the next unit rounds back to the same value.
        for (i, (&[count, found, end], &found_segments)) in
            index.counts.iter().zip(&hits).enumerate()
        {
            if saturated {
                credit = (end as f64).min((1_u64 << 53) as f64);
            } else {
                for &[first, second] in &index.distances[position..end] {
                    // Two nonzero weights sum to at least 2 * sqrt(1/2).
                    let d = if second <= half {
                        0
                    } else {
                        first.min(half + 1)
                    };
                    credit += weights[d];
                }
                position = end;
            }
            let mass = positives.midpoint(positives + credit - found as f64);
            let existence = found_segments as f64 / segments;
            tpr[i + 1] = (credit / mass).min(1.) * existence;
            fpr[i + 1] = (count as f64 - credit) / (n as f64 - mass);
            precision[i + 1] = credit / count as f64;
        }
        tpr[hits.len() + 1] = 1.;
        fpr[hits.len() + 1] = 1.;
        [tpr, fpr, precision]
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
        assert!(ranking(vec![(0, 1.), (0, f64::NAN)], 0).is_err());
        let signed_ties = vec![(1, -0.), (0, 0.), (1, 1.), (0, 2.)];
        assert_eq!(
            ranking(signed_ties, 1).unwrap(),
            (Some(0.5), Some(0.375), Some(0.5))
        );
    }
    #[test]
    fn stable_score_ties_include_both_zero_signs() {
        let curves =
            RangeCurves::new(vec![0., 1., 0., 0.], vec![-0., 0., -0., 0.], vec![0.], None).unwrap();
        let far = usize::MAX;
        assert_eq!(
            curves.index.distances,
            [[1, far], [0, 0], [1, far], [2, far]]
        );
    }

    #[test]
    fn late_first_segment_does_not_create_a_peak_at_zero() {
        let state = RangeCurves::new(
            vec![0., 0., 1., 0., 1.],
            vec![9., 2., 1., 3., 2.],
            vec![9., 3., 2., 1.],
            None,
        )
        .unwrap();
        assert_eq!(state.hits(0), [0, 0, 1, 2]);
        assert_eq!(state.hits(1), [0, 1, 1, 1]);
        assert_eq!(state.hits(2), [1, 1, 1, 1]);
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
        assert_eq!(state.hits(0), [1, 3, 3]);
        assert_eq!(state.hits(1), [1, 2, 2]);
        assert_eq!(state.hits(2), [1, 1, 1]);
        assert_eq!(state.curve(0)[2], [1., 1., 0.75, 0.5]);
        assert_eq!(state.curve(0), state.curve(1));
    }
    #[test]
    fn coverage_requires_both_edges_and_overlap() {
        let curves = RangeCurves::new(
            vec![0., 0., 1., 0., 0., 1., 0., 0., 0.],
            vec![0., 0., 1., 0., 0., 1., 0., 0., 2.],
            vec![2., 1., 0.],
            Some(0),
        )
        .unwrap();
        assert_eq!(curves.hits(1), [0, 2, 2]);
        assert_eq!(curves.hits(2), [0, 1, 1]);
        assert_eq!(curves.hits(3), [1, 1, 1]);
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
        assert!(sparse.index.distances.len() < sparse.scores.len());
        for margin in 0..=20 {
            assert_eq!(sparse.curve(margin), full.curve(margin));
        }
        let zero = RangeCurves::new(labels.clone(), scores.clone(), grid.clone(), Some(0)).unwrap();
        assert_eq!(zero.index.distances.len(), 0);
        for margin in [0, 1, 5] {
            assert_eq!(zero.curve(margin), full.curve(margin));
        }
        let dense = RangeCurves::new(labels, scores, grid, Some(200)).unwrap();
        assert_eq!(dense.index.distances.len(), dense.scores.len());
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
            assert!(compact.index.distances.len() < compact.scores.len());
            for margin in 0..=8 {
                assert_eq!(compact.curve(margin), full.curve(margin));
            }
        }
    }
    #[test]
    fn closest_ranges_can_be_on_the_same_side() {
        let ranges = [(1, 2), (4, 5), (18, 19), (21, 22)];
        assert_eq!(range_distances(&ranges, 7), [2, 5]);
        assert_eq!(range_distances(&ranges, 16), [2, 5]);
        assert_eq!(range_distances(&ranges, 11), [6, 7]);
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
