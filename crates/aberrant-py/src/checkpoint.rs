//! Shared fields and little-endian arrays in portable model checkpoints.

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::borrow::Cow;

pub(super) fn required<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    state
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("model state lacks '{key}'")))
}

// Portable arrays use signed int64 or float64 words in little-endian order.
// Decode the entire slice before any checked conversion of counts or indices.
fn decode<T>(item: &Bound<'_, PyAny>, read: impl Fn([u8; 8]) -> T) -> PyResult<Vec<T>> {
    let bytes: Cow<'_, [u8]> = item.extract()?;
    let words = bytes.chunks_exact(8);
    if !words.remainder().is_empty() {
        return Err(PyValueError::new_err(
            "model state arrays must hold whole 8-byte values",
        ));
    }
    Ok(words
        .map(|word| read(word.try_into().expect("chunks of 8")))
        .collect())
}

pub(super) fn floats(item: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    decode(item, f64::from_le_bytes)
}

pub(super) fn ints(item: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    decode(item, i64::from_le_bytes)
}

pub(super) fn checked_ints<T: TryFrom<i64>>(
    item: &Bound<'_, PyAny>,
    message: &'static str,
) -> PyResult<Vec<T>> {
    ints(item)?
        .into_iter()
        .map(|value| T::try_from(value).map_err(|_| PyValueError::new_err(message)))
        .collect()
}

pub(super) fn counts(item: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    checked_ints(item, "forest state counts must not be negative")
}

pub(super) fn indices(item: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    checked_ints(item, "forest state indices must not be negative")
}

pub(super) fn encode<const N: usize>(
    py: Python<'_>,
    words: impl ExactSizeIterator<Item = PyResult<[u8; N]>>,
) -> PyResult<Bound<'_, PyBytes>> {
    if words.len() > isize::MAX as usize / N {
        return Err(PyOverflowError::new_err("state buffer too large"));
    }
    PyBytes::new_with(py, words.len() * N, |out| {
        for (slot, word) in out.chunks_exact_mut(N).zip(words) {
            slot.copy_from_slice(&word?);
        }
        Ok(())
    })
}

pub(super) fn float_bytes<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyBytes>> {
    encode(py, values.iter().map(|x| Ok(x.to_le_bytes())))
}

pub(super) fn int_bytes<'py, T: Copy + TryInto<i64>>(
    py: Python<'py>,
    values: &[T],
) -> PyResult<Bound<'py, PyBytes>> {
    encode(
        py,
        values.iter().map(|&x| {
            x.try_into()
                .map(i64::to_le_bytes)
                .map_err(|_| PyValueError::new_err("model state integer out of int64 range"))
        }),
    )
}

pub(super) fn raw_bytes(item: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let bytes: Cow<'_, [u8]> = item.extract()?;
    Ok(bytes.into_owned())
}
