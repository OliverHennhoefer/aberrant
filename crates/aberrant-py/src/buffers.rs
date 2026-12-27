//! Copy via the stable buffer protocol. No unsafe array borrows, including
//! on a free-threaded interpreter or when arrays alias one another.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;

pub(super) fn check(condition: bool) -> PyResult<()> {
    if condition {
        Ok(())
    } else {
        Err(PyValueError::new_err("incompatible array shapes"))
    }
}

/// Every input and output in a row must have exactly the same 1-D shape.
pub(super) fn vectors<const N: usize>(first: &PyBuffer<f64>, others: [&PyBuffer<f64>; N]) -> bool {
    first.dimensions() == 1 && others.iter().all(|other| other.shape() == first.shape())
}

/// Preflight an output with the same exception as `PyBuffer::copy_from_slice`.
pub(super) fn writable<T: Element>(out: &PyBuffer<T>) -> PyResult<()> {
    if out.readonly() {
        return Err(PyBufferError::new_err("cannot write to read-only buffer"));
    }
    Ok(())
}
