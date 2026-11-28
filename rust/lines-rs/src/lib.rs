//! Python bindings for `src/stt2lrc/lines.py`.
//!
//! **Hand-maintained.** `rust-anything refresh` regenerates this file from the signatures in
//! `port.rs`, and the generator cannot see what decides the recorded error cases:
//!
//! * `build_lines` reads `word.text`, `word.start` and `word.end` **as the grouping runs**, so
//!   which read fails first is observable. `build_lines(["a", 1])` dies on `.text`
//!   (`AttributeError: 'str' object has no attribute 'text'`), while `build_lines({"a": "b"})`
//!   iterates to a key and dies on `.end` (`AttributeError: 'str' object has no attribute
//!   'end'`), because `_duration` reads `group[-1].end` before `group[0].start`. A boundary
//!   that converted the argument up front would collapse both into one message.
//! * A non-list argument iterates in Python (`for word in words`), so its `TypeError` names
//!   the argument's type: `'int' object is not iterable`, `'bool' ...`, `'NoneType' ...`.
//! * `Segment` is a real Python class here, because callers read `.text` / `.start` / `.end`,
//!   and `collapse_repeats` returns the caller's own objects wherever Python does.
//!
//! Do not run `refresh` on this crate; edit `port.rs` and `lib.rs` together. `lib.rs` is in
//! the generator's `GENERATED` list, so the size gate skips it, and only the two recordings
//! check it (see `rust/recording/README.md`).

// With `native` off the Python boundary below still compiles but nothing calls it: the
// exported symbol is what makes it reachable. The alternative -- cfg-ing several hundred
// lines of `#[pyfunction]` per crate -- would make this file impossible to read and
// impossible to diff against the signature list in `port.rs`.
#![cfg_attr(not(feature = "native"), allow(dead_code, unused_imports))]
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

/// `Segment`, as the original module defines it: a frozen, slotted dataclass.
#[pyclass(name = "Segment", module = "lines_rs", frozen)]
#[derive(Clone)]
pub struct Segment {
    #[pyo3(get)]
    pub text: String,
    #[pyo3(get)]
    pub start: f64,
    #[pyo3(get)]
    pub end: f64,
}

impl From<&port::Segment> for Segment {
    fn from(segment: &port::Segment) -> Self {
        Self {
            text: segment.text.clone(),
            start: segment.start,
            end: segment.end,
        }
    }
}

#[pymethods]
impl Segment {
    #[new]
    #[pyo3(signature = (text, start, end))]
    fn py_new(text: String, start: f64, end: f64) -> Self {
        Self { text, start, end }
    }

    fn __repr__(&self) -> String {
        format!(
            "Segment(text={:?}, start={:?}, end={:?})",
            self.text, self.start, self.end
        )
    }
}

/// One argument item: a real Python object, or the `attrs` of a recorded `$object` marker.
///
/// Both are `Bound` handles, so nothing is read until the port asks for it — which is what
/// makes the error order match Python's.
enum Item<'py> {
    Object(Bound<'py, PyAny>),
    Marker(Bound<'py, PyDict>),
}

impl<'py> Item<'py> {
    /// `item.<name>` for an object, `attrs[name]` for a marker.
    ///
    /// A marker's missing field reports Python's own message for the missing attribute,
    /// which is what a real object without it would have produced.
    fn attr(&self, name: &str) -> Result<Bound<'py, PyAny>, String> {
        match self {
            Self::Object(object) => object.getattr(name).map_err(|err| err.to_string()),
            Self::Marker(attrs) => attrs
                .get_item(name)
                .map_err(|err| err.to_string())?
                .ok_or_else(|| format!("AttributeError: 'dict' object has no attribute '{name}'")),
        }
    }

    fn text(&self) -> Result<String, String> {
        let value = self.attr("text")?;
        value.extract::<String>().map_err(|err| err.to_string())
    }

    fn number(&self, name: &str) -> Result<f64, String> {
        let value = self.attr(name)?;
        if let Ok(number) = value.extract::<f64>() {
            return Ok(number);
        }
        // A recorded `{"$num": "NaN"}` marker, which JSON cannot carry.
        if let Ok(dict) = value.cast::<PyDict>()
            && let Ok(Some(inner)) = dict.get_item("$num")
            && let Ok(marker) = inner.extract::<String>()
        {
            return match marker.as_str() {
                "NaN" => Ok(f64::NAN),
                "Infinity" => Ok(f64::INFINITY),
                "-Infinity" => Ok(f64::NEG_INFINITY),
                "-0" => Ok(-0.0),
                _ => Err(format!(
                    "AttributeError: 'dict' object has no attribute '{name}'"
                )),
            };
        }
        // The value is not a float and not a `$num` marker: it fails as Python does when a
        // non-number reaches a float position.
        Err(value
            .extract::<f64>()
            .map_err(|err| err.to_string())
            .unwrap_err())
    }

    /// A `Kept::Given` handed back to the caller.
    ///
    /// Python returns the very object it was given, so a real object is returned as-is —
    /// identity included, which callers do rely on. A recorded marker has no Python object
    /// to give back, so it becomes an equivalent `Segment`: the recorder wrote it as a
    /// slots dataclass, and a `Segment` is what the original would have returned.
    fn give_back(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Object(object) => Ok(object.clone().unbind()),
            Self::Marker(attrs) => {
                let item = Item::Marker(attrs.clone());
                let text = item.text().map_err(error)?;
                let start = item.number("start").map_err(error)?;
                let end = item.number("end").map_err(error)?;
                Ok(Py::new(py, Segment { text, start, end })?.into_any())
            }
        }
    }
}

impl port::Word for Item<'_> {
    fn text(&self) -> Result<String, String> {
        Self::text(self)
    }
    fn start(&self) -> Result<f64, String> {
        self.number("start")
    }
    fn end(&self) -> Result<f64, String> {
        self.number("end")
    }
    /// The model segment, when the word has one.
    ///
    /// Optional on purpose: `Word.segment` is defaulted, so a caller may hand in words
    /// that never carried one (older fixtures, hand-built tests) and projection must
    /// fall back to pauses alone rather than raise. A recorded `$object` marker built
    /// before the field existed has no `segment` key at all, which is exactly that case.
    /// `None` is returned only for a missing attribute; a present-but-wrong value is a
    /// real error, as Python would raise on comparison.
    fn segment(&self) -> Result<Option<i64>, String> {
        let value = match self {
            Self::Object(object) => match object.getattr("segment") {
                Ok(value) => value,
                Err(_) => return Ok(None),
            },
            Self::Marker(attrs) => match attrs.get_item("segment").map_err(|err| err.to_string())? {
                Some(value) => value,
                None => return Ok(None),
            },
        };
        if value.is_none() {
            return Ok(None);
        }
        value.extract::<i64>().map(Some).map_err(|err| err.to_string())
    }
}

impl port::Line for Item<'_> {
    fn text(&self) -> Result<String, String> {
        Self::text(self)
    }
    fn start(&self) -> Result<f64, String> {
        self.number("start")
    }
    fn end(&self) -> Result<f64, String> {
        self.number("end")
    }
}

/// `for item in items`, with Python's `TypeError` naming a non-iterable's type.
fn read_all<'py>(items: &Bound<'py, PyAny>) -> PyResult<Vec<Item<'py>>> {
    let mut out = Vec::new();
    for item in items.try_iter()? {
        let item = item?;
        // `{"$object": name, "attrs": {...}}` is the recorder's shape for a slots dataclass.
        // Nothing else is a marker: a `{"$repr": ...}` dict stays a dict, so reading `.text`
        // from it fails exactly as Python's would.
        let marker = match item.cast::<PyDict>() {
            Ok(dict) if dict.len() == 2 && dict.contains("$object")? => {
                match dict.get_item("attrs")? {
                    Some(attrs) => Some(attrs.cast::<PyDict>()?.clone()),
                    None => None,
                }
            }
            _ => None,
        };
        out.push(match marker {
            Some(attrs) => Item::Marker(attrs),
            None => Item::Object(item),
        });
    }
    Ok(out)
}

/// `build_lines`.
#[pyfunction]
#[pyo3(name = "build_lines", signature = (words, *, lead_in=-0.2))]
fn build_lines(py: Python<'_>, words: &Bound<'_, PyAny>, lead_in: f64) -> PyResult<Py<PyAny>> {
    let items = read_all(words)?;
    let segments = port::build_lines(&items, lead_in).map_err(error)?;
    let out: Vec<Py<Segment>> = segments
        .iter()
        .map(|segment| Py::new(py, Segment::from(segment)))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, out)?.into_any().unbind())
}

/// `collapse_repeats`.
#[pyfunction]
#[pyo3(name = "collapse_repeats", signature = (lines, *, limit=1))]
fn collapse_repeats(py: Python<'_>, lines: &Bound<'_, PyAny>, limit: i64) -> PyResult<Py<PyAny>> {
    let items = read_all(lines)?;
    let kept = port::collapse_repeats(&items, limit).map_err(error)?;
    let mut out: Vec<Py<PyAny>> = Vec::with_capacity(kept.len());
    for entry in &kept {
        match entry {
            // Python returns the caller's own object here, so the original comes back.
            port::Kept::Given(index) => out.push(items[*index].give_back(py)?),
            port::Kept::Made(segment) => out.push(Py::new(py, Segment::from(segment))?.into_any()),
        }
    }
    Ok(PyList::new(py, out)?.into_any().unbind())
}

#[cfg(feature = "native")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Segment>()?;
    m.add_function(wrap_pyfunction!(build_lines, m)?)?;
    m.add_function(wrap_pyfunction!(collapse_repeats, m)?)?;
    Ok(())
}
