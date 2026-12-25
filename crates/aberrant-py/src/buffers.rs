//! Copy via the stable buffer protocol. No unsafe array borrows, including
//! on a free-threaded interpreter or when arrays alias one another.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn check(condition: bool) -> PyResult<()> {
    if condition {
        Ok(())
    } else {
        Err(PyValueError::new_err("incompatible array shapes"))
    }
}
