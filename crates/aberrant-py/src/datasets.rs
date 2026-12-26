//! Row iteration and the synthetic generator's mean-reverting walk.
use crate::buffers::check;
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

#[pyfunction]
#[allow(clippy::needless_pass_by_value, reason = "PyO3 extracts owned buffers")]
fn synthetic_walk(py: Python<'_>, steps: PyBuffer<f64>) -> PyResult<()> {
    check(steps.dimensions() == 1 && !steps.readonly())?;
    let mut walk = steps.to_vec(py)?;
    let mut level = 0.0;
    for step in &mut walk {
        level = 0.98 * level + *step;
        *step = level;
    }
    steps.copy_from_slice(py, &walk)
}

/// `NumPy` converts array elements into Python objects in bounded chunks.
/// Build one dictionary only as the consumer requests it.
#[pyclass(module = "aberrant_rs")]
struct SampleRows {
    names: Vec<Py<PyString>>,
    rows: Py<PyList>,
    template: Py<PyDict>,
    offset: usize,
}

#[pymethods]
impl SampleRows {
    #[new]
    fn new(py: Python<'_>, names: Vec<Py<PyString>>, rows: Py<PyList>) -> PyResult<Self> {
        // Copy the same keys for each row so wide dictionaries only grow once.
        let template = PyDict::new(py);
        for name in &names {
            template.set_item(name.bind(py), py.None())?;
        }
        Ok(Self {
            names,
            rows,
            template: template.unbind(),
            offset: 0,
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let rows = self.rows.bind(py);
        if self.offset >= rows.len() {
            return Ok(None);
        }
        let row = rows.get_item(self.offset)?;
        let values = row.cast::<PyList>()?;
        check(values.len() == self.names.len())?;
        let features = self.template.bind(py).copy()?;
        for (name, value) in self.names.iter().zip(values.iter()) {
            features.set_item(name.bind(py), value)?;
        }
        self.offset += 1;
        Ok(Some(features))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SampleRows>()?;
    module.add_function(wrap_pyfunction!(synthetic_walk, module)?)?;
    Ok(())
}
