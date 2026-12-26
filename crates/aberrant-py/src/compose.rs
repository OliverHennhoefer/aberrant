//! Ordered Python callbacks and checked branch concatenation.
use crate::buffers::check;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

// The caller owns the ExitStack, including when a callback raises. Invalid
// transform outputs return to the wrapper for its usual PipelineError.
#[pyfunction]
fn pipeline_forward<'py>(
    stages: &Bound<'py, PyTuple>,
    x: &Bound<'py, PyAny>,
    learn: bool,
    transactional: &Bound<'py, PyTuple>,
    stack: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    check(stages.len() == transactional.len())?;
    let py = x.py();
    let mut current = x.clone();
    for (index, stage) in stages.iter().enumerate() {
        if learn {
            if let Some(contexts) = stack {
                if transactional.get_item(index)?.is_truthy()? {
                    let context =
                        stage.call_method1(intern!(py, "learning_transaction"), (&current,))?;
                    contexts.call_method1(intern!(py, "enter_context"), (context,))?;
                }
            }
            stage.call_method1(intern!(py, "learn_one"), (&current,))?;
        }
        current = stage.call_method1(intern!(py, "transform_one"), (&current,))?;
        if !current.is_instance(&py.get_type::<PyDict>())? {
            return Ok(None);
        }
    }
    Ok(Some(current))
}

/// Every source has already passed schema validation. Dict update preserves
/// source order. A shorter result means a key collision.
#[pyfunction]
fn merge_branches<'py>(
    available: &Bound<'py, PyDict>,
    inputs: &Bound<'py, PyTuple>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let merged = PyDict::new(available.py());
    for name in inputs {
        let Some(values) = available.get_item(name)? else {
            return Ok(None);
        };
        let row = values.cast::<PyDict>()?;
        let expected = merged.len() + row.len();
        merged.update(row.as_mapping())?;
        if merged.len() != expected {
            return Ok(None);
        }
    }
    Ok(Some(merged))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pipeline_forward, module)?)?;
    module.add_function(wrap_pyfunction!(merge_branches, module)?)?;
    Ok(())
}
