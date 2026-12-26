//! Bindings for graph models. Python owns input validation and the clock.

use std::io::Write as _;

use aberrant_core::graph::{anoedge, isconna, midas, streamspot};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList};

use crate::aberrant_rs::{float_bytes, floats, required};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Midas>()?;
    module.add_class::<Isconna>()?;
    module.add_class::<AnoEdgeL>()?;
    module.add_class::<StreamSpot>()
}

enum EdgePayloads {
    Inline {
        edge: [u8; 17],
        src: [u8; 9],
        dst: [u8; 9],
    },
    Heap {
        edge: Vec<u8>,
        src: Vec<u8>,
        dst: Vec<u8>,
    },
}

fn py_int_bytes(value: &Bound<'_, PyInt>) -> PyResult<Vec<u8>> {
    let bit_len: usize = value.call_method0("bit_length")?.extract()?;
    let nbytes = bit_len / 8 + 1;
    let kwargs = PyDict::new(value.py());
    kwargs.set_item("signed", true)?;
    value
        .call_method("to_bytes", (nbytes, "little"), Some(&kwargs))?
        .extract()
}

fn tagged_payload(tag_i64: u8, tag_big: u8, raw: Option<i64>, big_bytes: &[u8]) -> Vec<u8> {
    if let Some(value) = raw {
        let mut buf = Vec::with_capacity(9);
        buf.push(tag_i64);
        buf.extend_from_slice(&value.to_le_bytes());
        buf
    } else {
        let mut buf = Vec::with_capacity(1 + big_bytes.len());
        buf.push(tag_big);
        buf.extend_from_slice(big_bytes);
        buf
    }
}

impl EdgePayloads {
    fn from_py(src: &Bound<'_, PyInt>, dst: &Bound<'_, PyInt>) -> PyResult<Self> {
        let src_i64 = src.extract::<i64>().ok();
        let dst_i64 = dst.extract::<i64>().ok();
        if let (Some(s), Some(d)) = (src_i64, dst_i64) {
            let s_bytes = s.to_le_bytes();
            let d_bytes = d.to_le_bytes();
            let mut edge = [0u8; 17];
            edge[0] = b'e';
            edge[1..9].copy_from_slice(&s_bytes);
            edge[9..17].copy_from_slice(&d_bytes);
            let mut src_buf = [0u8; 9];
            src_buf[0] = b's';
            src_buf[1..9].copy_from_slice(&s_bytes);
            let mut dst_buf = [0u8; 9];
            dst_buf[0] = b'd';
            dst_buf[1..9].copy_from_slice(&d_bytes);
            return Ok(Self::Inline {
                edge,
                src: src_buf,
                dst: dst_buf,
            });
        }
        let s_var = py_int_bytes(src)?;
        let d_var = py_int_bytes(dst)?;
        let mut edge = Vec::with_capacity(1 + 20 + 1 + s_var.len() + d_var.len());
        edge.push(b'E');
        let _ = write!(edge, "{}:", s_var.len());
        edge.extend_from_slice(&s_var);
        edge.extend_from_slice(&d_var);
        Ok(Self::Heap {
            edge,
            src: tagged_payload(b's', b'S', src_i64, &s_var),
            dst: tagged_payload(b'd', b'D', dst_i64, &d_var),
        })
    }

    fn as_slices(&self) -> [&[u8]; 3] {
        match self {
            Self::Inline { edge, src, dst } => [edge, src, dst],
            Self::Heap { edge, src, dst } => [edge, src, dst],
        }
    }
}

#[pyclass(module = "aberrant_rs", name = "MIDAS")]
struct Midas {
    inner: midas::Midas,
}

#[pymethods]
impl Midas {
    #[new]
    #[pyo3(signature = (*, n_hashes, sketch_width, time_decay_factor, use_relational, seed))]
    fn new(
        n_hashes: usize,
        sketch_width: usize,
        time_decay_factor: f64,
        use_relational: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = midas::Midas::new(
            n_hashes,
            sketch_width,
            time_decay_factor,
            use_relational,
            seed,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn learn_edge(
        &mut self,
        src: &Bound<'_, PyInt>,
        dst: &Bound<'_, PyInt>,
        rollover: bool,
    ) -> PyResult<()> {
        let payloads = EdgePayloads::from_py(src, dst)?;
        self.inner.learn(payloads.as_slices(), rollover);
        Ok(())
    }

    fn score_edge(
        &self,
        src: &Bound<'_, PyInt>,
        dst: &Bound<'_, PyInt>,
        rollover: bool,
        index: f64,
        elapsed: f64,
    ) -> PyResult<f64> {
        let payloads = EdgePayloads::from_py(src, dst)?;
        Ok(self.inner.score(
            payloads.as_slices(),
            rollover,
            midas::TimeIndex::Ordinary { index, elapsed },
        ))
    }

    fn score_long_gap(
        &self,
        src: &Bound<'_, PyInt>,
        dst: &Bound<'_, PyInt>,
        rollover: bool,
        inverse: f64,
        log_index: f64,
    ) -> PyResult<f64> {
        let payloads = EdgePayloads::from_py(src, dst)?;
        Ok(self.inner.score(
            payloads.as_slices(),
            rollover,
            midas::TimeIndex::Large { inverse, log_index },
        ))
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (current, total) = self.inner.tables();
        let out = PyDict::new(py);
        out.set_item("current", PyBytes::new(py, &float_bytes(current)))?;
        out.set_item("total", PyBytes::new(py, &float_bytes(total)))?;
        Ok(out)
    }

    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        self.inner
            .import(
                floats(&required(state, "current")?)?,
                floats(&required(state, "total")?)?,
            )
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(module = "aberrant_rs", name = "ISCONNA")]
struct Isconna {
    inner: isconna::Isconna,
}

#[pymethods]
impl Isconna {
    #[new]
    #[pyo3(signature = (*, n_hashes, sketch_width, time_decay_factor, include_endpoints, seed))]
    fn new(
        n_hashes: usize,
        sketch_width: usize,
        time_decay_factor: f64,
        include_endpoints: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = isconna::Isconna::new(
            n_hashes,
            sketch_width,
            time_decay_factor,
            include_endpoints,
            seed,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn learn_edge(&mut self, src: usize, dst: usize, rollover: bool) {
        self.inner.learn(src, dst, rollover);
    }

    fn components(
        &self,
        src: usize,
        dst: usize,
        rollover: bool,
        elapsed: f64,
        log_elapsed: Option<f64>,
    ) -> (f64, f64, f64) {
        self.inner
            .components(src, dst, rollover, elapsed, log_elapsed)
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("cells", PyBytes::new(py, &self.inner.export()))?;
        Ok(out)
    }

    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        self.inner
            .import(required(state, "cells")?.extract()?)
            .map_err(PyValueError::new_err)
    }
}

type Axis = Vec<(usize, f64)>;
type Selection = (f64, Axis, Axis);

#[pyclass(module = "aberrant_rs", name = "AnoEdgeL")]
struct AnoEdgeL {
    inner: anoedge::AnoEdgeL,
}

#[pymethods]
impl AnoEdgeL {
    #[new]
    #[pyo3(signature = (*, sketch_rows, sketch_cols, n_hashes, n_dense_submatrices, time_decay_factor, seed))]
    fn new(
        sketch_rows: usize,
        sketch_cols: usize,
        n_hashes: usize,
        n_dense_submatrices: usize,
        time_decay_factor: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = anoedge::AnoEdgeL::new(
            sketch_rows,
            sketch_cols,
            n_hashes,
            n_dense_submatrices,
            time_decay_factor,
            seed,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn score_edge(&self, src: usize, dst: usize, rollover: bool) -> f64 {
        self.inner.score(src, dst, rollover)
    }

    fn learn_edge(&mut self, src: usize, dst: usize, rollover: bool) {
        self.inner.learn(src, dst, rollover);
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (sketch, matrices) = self.inner.state();
        let out = PyDict::new(py);
        out.set_item("sketch", PyBytes::new(py, &float_bytes(sketch)))?;
        let selections = PyList::empty(py);
        for m in matrices {
            selections.append((m.total, &m.rows, &m.cols))?;
        }
        out.set_item("submatrices", selections)?;
        Ok(out)
    }

    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let sketch = floats(&required(state, "sketch")?)?;
        let matrices: Vec<Selection> = required(state, "submatrices")?.extract()?;
        let matrices = matrices
            .into_iter()
            .map(|(total, rows, cols)| anoedge::Submatrix { total, rows, cols })
            .collect();
        self.inner
            .import(sketch, matrices)
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(module = "aberrant_rs", name = "StreamSpot")]
struct StreamSpot {
    inner: streamspot::StreamSpot,
    token_size: usize,
}

#[pymethods]
impl StreamSpot {
    #[new]
    #[pyo3(signature = (*, sketch_dim, shingle_size, n_clusters, max_graphs, token_size, seed))]
    fn new(
        sketch_dim: usize,
        shingle_size: usize,
        n_clusters: usize,
        max_graphs: usize,
        token_size: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let inner =
            streamspot::StreamSpot::new(sketch_dim, shingle_size, n_clusters, max_graphs, seed)
                .map_err(PyValueError::new_err)?;
        Ok(Self { inner, token_size })
    }

    #[getter]
    fn active_graphs(&self) -> usize {
        self.inner.active_graphs()
    }

    fn score_edge(&self, graph_id: f64, token: &[u8]) -> f64 {
        self.inner.score(graph_id, token)
    }

    fn learn_edge(&mut self, graph_id: f64, token: &[u8]) {
        self.inner.learn(graph_id, token);
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let (centers, counts) = self.inner.clusters();
        out.set_item("centers", PyBytes::new(py, &float_bytes(centers)))?;
        out.set_item("counts", PyBytes::new(py, &float_bytes(counts)))?;
        let graphs = PyList::empty(py);
        for graph in self.inner.graphs() {
            let sketch = PyBytes::new(py, &float_bytes(&graph.sketch));
            let tail = PyList::new(py, graph.tail.iter().map(|t| PyBytes::new(py, t)))?;
            graphs.append((graph.id, graph.last_seen, sketch, tail))?;
        }
        out.set_item("graphs", graphs)?;
        Ok(out)
    }

    fn import_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let centers = floats(&required(state, "centers")?)?;
        let counts = floats(&required(state, "counts")?)?;
        let mut graphs = Vec::new();
        for entry in required(state, "graphs")?.try_iter()? {
            let (id, last_seen, sketch, tail): (f64, usize, Bound<'_, PyBytes>, Vec<Vec<u8>>) =
                entry?.extract()?;
            graphs.push(streamspot::Graph {
                id,
                last_seen,
                sketch: floats(&sketch)?,
                tail: tail.into(),
            });
        }
        self.inner
            .import(graphs, centers, counts, self.token_size)
            .map_err(PyValueError::new_err)
    }
}
