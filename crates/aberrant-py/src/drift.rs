//! Scalar drift detectors. Rust windows are converted to and from the
//! original Python bucket layout when checkpointing.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts owned sequences"
)]
use aberrant_core::drift::{self, Mode, adwin::Window};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn ks_two_sample(py: Python<'_>, first: Vec<f64>, second: Vec<f64>) -> PyResult<(f64, f64)> {
    py.detach(|| drift::ks(first, second))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn cusum_step(
    x: f64,
    reference: f64,
    deviation: f64,
    allowance: f64,
    upper: f64,
    lower: f64,
) -> (f64, f64) {
    let mut state = drift::Cusum { upper, lower };
    state.update(x, reference, deviation, allowance);
    (state.upper, state.lower)
}

type PageState = (f64, f64, f64, f64, f64);

#[pyfunction]
fn page_step(
    state: PageState,
    x: f64,
    n: f64,
    alpha: f64,
    delta: f64,
    threshold: f64,
    mode: &str,
) -> PyResult<(PageState, bool)> {
    let (mean, up, down, smallest, largest) = state;
    let mut page = drift::Page {
        mean,
        up,
        down,
        smallest,
        largest,
    };
    let side = match mode {
        "up" => Mode::Up,
        "down" => Mode::Down,
        "both" => Mode::Both,
        _ => return Err(PyValueError::new_err("invalid drift mode")),
    };
    page.update(x, n, alpha, delta);
    Ok((
        (page.mean, page.up, page.down, page.smallest, page.largest),
        page.detected(side, threshold),
    ))
}

type State = (usize, f64, f64);

#[pyclass(module = "aberrant_rs")]
struct AdwinBuckets(Window);

#[pymethods]
impl AdwinBuckets {
    #[new]
    fn new(limit: usize, capacity: Option<usize>) -> PyResult<Self> {
        Window::new(limit, capacity)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn buckets(&self) -> Vec<Vec<(f64, f64)>> {
        self.0.buckets()
    }
    fn moments(&self) -> State {
        self.0.moments()
    }
    fn counts(&self) -> Vec<usize> {
        self.0.counts()
    }
    #[pyo3(signature = (rows, state, *, samples=None))]
    fn restore(
        &mut self,
        rows: Vec<Vec<(f64, f64)>>,
        state: State,
        samples: Option<usize>,
    ) -> PyResult<()> {
        self.0
            .restore(rows, state, samples.unwrap_or(state.0))
            .map_err(PyValueError::new_err)
    }
    fn remove(&mut self, count: usize) -> PyResult<State> {
        self.0.remove(count).map_err(crate::numeric_error)?;
        Ok(self.0.moments())
    }
    fn update(
        &mut self,
        x: f64,
        check: bool,
        minimum: usize,
        delta: f64,
    ) -> PyResult<(State, bool)> {
        self.0.insert(x).map_err(crate::numeric_error)?;
        let changed = check
            && self
                .0
                .detect(minimum, delta)
                .map_err(crate::numeric_error)?;
        Ok((self.0.moments(), changed))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AdwinBuckets>()?;
    module.add_function(wrap_pyfunction!(ks_two_sample, module)?)?;
    module.add_function(wrap_pyfunction!(cusum_step, module)?)?;
    module.add_function(wrap_pyfunction!(page_step, module)?)?;
    Ok(())
}
