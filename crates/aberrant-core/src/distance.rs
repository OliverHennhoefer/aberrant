//! Distance-based streaming anomaly detectors.

pub mod knn;
pub mod lof;
pub mod nets;
pub mod sdostream;

use crate::reduction::zip_sum;

#[inline]
pub(crate) fn squared_distance(xs: &[f64], ys: &[f64], block: usize) -> f64 {
    zip_sum(xs, ys, block, |x, y| {
        let d = x - y;
        d * d
    })
}

#[inline]
fn manhattan_distance(xs: &[f64], ys: &[f64]) -> f64 {
    zip_sum(xs, ys, 0, |x, y| (x - y).abs())
}
