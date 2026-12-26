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

/// Common ordering, thresholds and range endpoints across all margins.
#[derive(Clone, Debug)]
pub struct RangeCurves {
    labels: Vec<f64>,
    scores: Vec<f64>,
    grid: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    order: Vec<usize>,
    predicted: Vec<usize>,
    found: Vec<usize>,
}

impl RangeCurves {
    /// Prepare a descending stable order. Zero contributions outside the
    /// widened ranges can stay in this order for every margin.
    ///
    /// # Errors
    /// Require both classes, equal lengths and nonincreasing thresholds
    /// with at least one prediction per threshold.
    pub fn new(labels: Vec<f64>, scores: Vec<f64>, grid: Vec<f64>) -> Result<Self, &'static str> {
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
        let mut order: Vec<_> = (0..scores.len()).collect();
        // Scores are finite. A stable numeric sort leaves -0.0 and +0.0
        // in arrival order when accumulating fractional credit.
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal));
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
            ranges.push((first, scores.len() - 1));
        }
        let mut predicted = Vec::with_capacity(grid.len());
        let mut found = Vec::with_capacity(grid.len());
        let (mut reached, mut positives) = (0, 0);
        for &threshold in &grid {
            while reached < order.len() && scores[order[reached]] >= threshold {
                positives += usize::from(labels[order[reached]] > 0.);
                reached += 1;
            }
            if reached == 0 {
                return Err("threshold exceeds all scores");
            }
            predicted.push(reached);
            found.push(positives);
        }
        if reached != order.len() {
            return Err("threshold grid must cover the whole series");
        }
        Ok(Self {
            labels,
            scores,
            grid,
            ranges,
            order,
            predicted,
            found,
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

    /// Generate true and false positive rates and precision for one margin.
    /// The caller integrates the arrays with its own BLAS operations.
    #[must_use]
    pub fn curve(&self, margin: usize) -> [Vec<f64>; 3] {
        let n = self.scores.len();
        let half = (margin / 2).min(n);
        let mut soft = self.labels.clone();
        let weights: Vec<_> = (1..=half)
            .map(|d| (1. - d as f64 / margin as f64).sqrt())
            .collect();
        for &(left, right) in &self.ranges {
            for (v, w) in soft[right + 1..].iter_mut().zip(&weights) {
                *v += w;
            }
            for (v, w) in soft[..left].iter_mut().rev().zip(&weights) {
                *v += w;
            }
        }
        let peaks = self.peaks(half);
        let positives = self.found[self.found.len() - 1] as f64;
        let mut tpr = Vec::with_capacity(self.grid.len() + 2);
        let mut fpr = Vec::with_capacity(self.grid.len() + 2);
        let mut precision = Vec::with_capacity(self.grid.len() + 1);
        tpr.push(0.);
        fpr.push(0.);
        precision.push(1.);
        let (mut position, mut credit) = (0, 0.);
        for (i, &threshold) in self.grid.iter().enumerate() {
            let count = self.predicted[i];
            while position < count {
                credit += soft[self.order[position]].min(1.);
                position += 1;
            }
            let mass = positives.midpoint(positives + credit - self.found[i] as f64);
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
            RangeCurves::new(vec![0., 1., 0., 0.], vec![-0., 0., -0., 0.], vec![0.]).unwrap();
        assert_eq!(curves.order, [0, 1, 2, 3]);
    }

    #[test]
    fn late_first_segment_does_not_create_a_peak_at_zero() {
        let state = RangeCurves::new(
            vec![0., 0., 1., 0., 1.],
            vec![9., 2., 1., 3., 2.],
            vec![3., 2., 1.],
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
        )
        .unwrap();
        assert_eq!(state.peaks(0), [1., 1., 2.]);
        assert_eq!(state.peaks(1), [1., 2.]);
        assert_eq!(state.peaks(2), [2.]);
        assert_eq!(state.curve(0)[2], [1., 1., 0.75, 0.5]);
        assert_eq!(state.curve(0), state.curve(1));
    }
}
