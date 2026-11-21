//! Python bindings for `src/stt2lrc/lrc.py`.
//!
//! **Hand-maintained.** `rust-anything refresh` regenerates this file from the signatures in
//! `port.rs`, and in doing so deletes the Python boundary below. Do not run `refresh` on this
//! crate; edit `port.rs` and `lib.rs` together. The `size` gate skips this file (it is in the
//! generator's `GENERATED` list), so nothing checks it but the two recordings — see
//! `rust/recording/README.md`.
//!
//! Why the boundary is hand-written at all: `Line` crosses it as a real Python object.
//!
//! * `parse` and `read` return `Line` instances, so a caller can read `line.time` and compare
//!   with `==`, as the source's `@dataclass(frozen=True, slots=True)` allows.
//! * `compose`, `write` and `validate` read `.time` and `.text` off whatever they are given,
//!   exactly as the source does. A wrong argument therefore raises Python's own
//!   `AttributeError: 'str' object has no attribute 'time'` and
//!   `TypeError: 'NoneType' object is not iterable`, not a reworded copy.
//! * `read` and `write` go through `pathlib.Path`, so a bad path raises the same
//!   `FileNotFoundError` / `IsADirectoryError` / `TypeError` the original does.

// With `native` off the Python boundary below still compiles but nothing calls it: the
// exported symbol is what makes it reachable. The alternative -- cfg-ing several hundred
// lines of `#[pyfunction]` per crate -- would make this file impossible to read and
// impossible to diff against the signature list in `port.rs`.
#![cfg_attr(not(feature = "native"), allow(dead_code, unused_imports))]
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};

pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;

#[allow(unused_imports)]
use pynum::Num;

fn error(message: String) -> PyErr {
    use pyo3::exceptions as e;
    let (kind, text) = message.split_once(": ").unwrap_or(("", message.as_str()));
    let text = text.to_string();
    match kind {
        "TypeError" => e::PyTypeError::new_err(text),
        "KeyError" => e::PyKeyError::new_err(text),
        "IndexError" => e::PyIndexError::new_err(text),
        "OverflowError" => e::PyOverflowError::new_err(text),
        "ZeroDivisionError" => e::PyZeroDivisionError::new_err(text),
        "AttributeError" => e::PyAttributeError::new_err(text),
        "RuntimeError" => e::PyRuntimeError::new_err(text),
        "NotImplementedError" => e::PyNotImplementedError::new_err(text),
        "LookupError" => e::PyLookupError::new_err(text),
        "ArithmeticError" => e::PyArithmeticError::new_err(text),
        "UnicodeError" => e::PyUnicodeError::new_err(text),
        "ValueError" => e::PyValueError::new_err(text),
        _ => e::PyValueError::new_err(message),
    }
}

/// One rendered lyric line. Mirrors the source's `@dataclass(frozen=True, slots=True)`:
/// immutable, value-equal, and with no `__dict__` — which is why a recorder writes it as
/// `{"$repr": "Line"}` and why the adapters recording is the real gate for its value.
#[pyclass(name = "Line", module = "lrc_rs", frozen)]
#[derive(Clone, PartialEq)]
pub struct Line {
    #[pyo3(get)]
    pub time: f64,
    #[pyo3(get)]
    pub text: String,
}

#[pymethods]
impl Line {
    #[new]
    fn new(time: f64, text: String) -> Self {
        Self { time, text }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.extract::<PyRef<'_, Line>>() {
            Ok(other) => self.time == other.time && self.text == other.text,
            Err(_) => false,
        }
    }

    fn __repr__(&self) -> String {
        format!("Line(time={:?}, text={:?})", self.time, self.text)
    }
}

fn line_list(py: Python<'_>, lines: &[port::Line]) -> PyResult<Py<PyAny>> {
    let items: Vec<Py<PyAny>> = lines
        .iter()
        .map(|line| Ok(Py::new(py, Line::new(line.time, line.text.clone()))?.into_any()))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// What Python's `for line in lines` yields, as `Line`s.
///
/// Every error here is Python's own: a non-iterable raises `TypeError` naming its type, and a
/// dict iterates by key, so its string key dies on `.time` with the source's exact message.
///
/// One shape is accepted that Python never produces: `{"$object": "Line", "attrs": {...}}`,
/// which is how the recorder writes a slots dataclass. The diff harness cannot rebuild the
/// class (the original module is not in its `sys.modules`), so it hands the marker over
/// as-is; without this the port would reject the very arguments it recorded.
fn read_lines(lines: &Bound<'_, PyAny>) -> PyResult<Vec<port::Line>> {
    let mut out = Vec::new();
    for item in lines.try_iter()? {
        out.push(as_line(&item?)?);
    }
    Ok(out)
}

fn as_line(item: &Bound<'_, PyAny>) -> PyResult<port::Line> {
    if let Some(attrs) = marker_attrs(item)? {
        return marker_line(&attrs);
    }
    let time = item.getattr("time")?.extract::<f64>()?;
    let text = item.getattr("text")?.extract::<String>()?;
    Ok(port::Line::new(time, text))
}

/// The `attrs` of a `{"$object": _, "attrs": {...}}` marker, if `item` is one.
fn marker_attrs<'py>(item: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(dict) = item.cast::<PyDict>() else {
        return Ok(None);
    };
    if dict.len() != 2 || !dict.contains("$object")? {
        return Ok(None);
    }
    dict.get_item("attrs")
}

fn marker_line(attrs: &Bound<'_, PyAny>) -> PyResult<port::Line> {
    let attrs = attrs.cast::<PyDict>()?;
    let Some(time) = attrs.get_item("time")? else {
        return Err(PyAttributeError::new_err(
            "'dict' object has no attribute 'time'",
        ));
    };
    let time = marker_f64(&time)?;
    let text = match attrs.get_item("text")? {
        Some(text) => text.extract::<String>()?,
        None => String::new(),
    };
    Ok(port::Line::new(time, text))
}

/// A recorded float, including the `{"$num": "NaN"}` marker JSON cannot carry.
fn marker_f64(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(number) = value.extract::<f64>() {
        return Ok(number);
    }
    let marker: String = match value.cast::<PyDict>()?.get_item("$num")? {
        Some(inner) => inner.extract()?,
        None => String::new(),
    };
    Ok(match marker.as_str() {
        "NaN" => f64::NAN,
        "Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        "-0" => -0.0,
        _ => {
            return Err(PyAttributeError::new_err(
                "'dict' object has no attribute 'time'",
            ));
        }
    })
}

/// `pathlib.Path(path)`: resolves `str`, `Path` and `PathLike`, and raises Python's own
/// `TypeError: argument should be a str or an os.PathLike object ...` for anything else.
fn as_path<'py>(py: Python<'py>, path: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("pathlib")?.getattr("Path")?.call1((path,))
}

/// `format_timestamp`.
#[pyfunction]
#[pyo3(name = "format_timestamp", signature = (seconds))]
fn format_timestamp(seconds: f64) -> PyResult<String> {
    port::format_timestamp(seconds).map_err(error)
}

/// `parse_timestamp`.
#[pyfunction]
#[pyo3(name = "parse_timestamp", signature = (text))]
fn parse_timestamp(text: &str) -> Option<f64> {
    port::parse_timestamp(text)
}

/// `compose`.
#[pyfunction]
#[pyo3(name = "compose", signature = (lines, *, trailing_newline=false))]
fn compose(lines: &Bound<'_, PyAny>, trailing_newline: bool) -> PyResult<String> {
    port::compose(&read_lines(lines)?, trailing_newline).map_err(error)
}

/// `parse`.
#[pyfunction]
#[pyo3(name = "parse", signature = (text))]
fn parse(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    line_list(py, &port::parse(text))
}

/// `read`.
#[pyfunction]
#[pyo3(name = "read", signature = (path))]
fn read(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let target = as_path(py, path)?;
    let bytes = target.call_method0("read_bytes")?;
    // `decode("utf-8-sig", errors="replace")`: the BOM is dropped and a bad byte becomes
    // U+FFFD, exactly as the source asks for.
    let kwargs = PyDict::new(py);
    kwargs.set_item("errors", "replace")?;
    let text: String = bytes
        .call_method("decode", ("utf-8-sig",), Some(&kwargs))?
        .extract()?;
    line_list(py, &port::parse(&text))
}

/// `write`.
#[pyfunction]
#[pyo3(name = "write", signature = (path, lines, *, trailing_newline=false))]
fn write(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    lines: &Bound<'_, PyAny>,
    trailing_newline: bool,
) -> PyResult<Py<PyAny>> {
    // `Path(path)` is resolved before the body is composed, as in the source.
    let target = as_path(py, path)?;
    let body = port::compose(&read_lines(lines)?, trailing_newline).map_err(error)?;
    // `write_bytes` takes bytes; `str.encode("utf-8")` is what the source does.
    target.call_method1(
        "write_bytes",
        (pyo3::types::PyBytes::new(py, body.as_bytes()),),
    )?;
    Ok(target.unbind())
}

/// `validate`.
#[pyfunction]
#[pyo3(name = "validate", signature = (lines))]
fn validate(lines: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    port::validate(&read_lines(lines)?).map_err(error)
}

#[cfg(feature = "native")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Line>()?;
    m.add_function(wrap_pyfunction!(format_timestamp, m)?)?;
    m.add_function(wrap_pyfunction!(parse_timestamp, m)?)?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    Ok(())
}
