//! Reuse a computed row when the same observation is learned after scoring.

use std::{borrow::Cow, sync::OnceLock};

// Score takes &self, so concurrent readers can ask about different points.
// Only the first row is retained. Learning consumes it even on a mismatch.
#[derive(Clone, Debug, Default)]
pub(crate) struct ScoreCache<T>(OnceLock<(Vec<f64>, Vec<T>)>);

impl<T: Clone> ScoreCache<T> {
    pub(crate) fn get(&self, point: &[f64], compute: impl Fn() -> Vec<T>) -> Cow<'_, [T]> {
        let (key, row) = self.0.get_or_init(|| (point.to_vec(), compute()));
        if key == point {
            Cow::Borrowed(row)
        } else {
            Cow::Owned(compute())
        }
    }

    pub(crate) fn take(&mut self, point: &[f64]) -> Option<Vec<T>> {
        let (key, row) = self.0.take()?;
        (key == point).then_some(row)
    }
}
