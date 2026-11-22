//! Python bindings for `src/stt2lrc/align.py`.
//!
//! **Hand-maintained.** `rust-anything refresh` regenerates this file from the signatures in
//! `port.rs`, and the generator cannot see what decides the recorded cases:
//!
//! * `Word.text`, `.start` and `.end` are read **lazily and in the source's order**, so a
//!   nonsense argument fails the way Python fails on it. `align(["a", 1], [...])` dies on
//!   `.text` (`AttributeError: 'str' object has no attribute 'text'`), a dict dies on
//!   `.text` too, and a non-iterable dies on iteration (`'NoneType' object is not iterable`).
//!   Converting the argument up front would collapse all three into one message.
//! * `Alignment` and `AlignedLine` are real Python classes, because callers read
//!   `.lines`, `.anchored`, `.coverage` and friends. The recorder writes them as
//!   `{"$repr": "Alignment"}`, so the recorded *crate* cases prove almost nothing here: the
//!   adapter gate (`align_fields`, 171 cases) is the one that compares values.
//! * `Sound` points at the original module's `to_romaji`. ADR-019 keeps that function in
//!   Python, so this crate asks for it instead of owning a copy; the front door replaces it
//!   with a sidecar call.
//!
//! Do not run `refresh` on this crate; edit `port.rs` and `lib.rs` together.

// With `native` off the Python boundary below still compiles but nothing calls it: the
// exported symbol is what makes it reachable. The alternative -- cfg-ing several hundred
// lines of `#[pyfunction]` per crate -- would make this file impossible to read and
// impossible to diff against the signature list in `port.rs`.
#![cfg_attr(not(feature = "native"), allow(dead_code, unused_imports))]
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;

#[allow(unused_imports)]
use pynum::Num;

create_exception!(
    align_rs,
    NoMatchError,
    PyValueError,
    "The lyrics share too little with the audio to place even one line."
);

fn error(py: Python<'_>, message: String) -> PyErr {
    use pyo3::exceptions as e;
    let (kind, text) = message.split_once(": ").unwrap_or(("", message.as_str()));
    let text = text.to_string();
    match kind {
        "NoMatchError" => NoMatchError::new_err(text),
        // Anything else is raised from a builtin, so look the type up rather than guessing:
        // `romaji` can fail with `ModuleNotFoundError` (no MeCab dictionary) and a wrong
        // translation here would hide that behind a `ValueError`.
        "ModuleNotFoundError" => e::PyModuleNotFoundError::new_err(text),
        "ImportError" => e::PyImportError::new_err(text),
        "OSError" => e::PyOSError::new_err(text),
        "MemoryError" => e::PyMemoryError::new_err(text),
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
        // Last resort: if Python knows a builtin with this name, raise that, so an unexpected
        // upstream error still arrives as itself.
        _ => match py
            .import("builtins")
            .and_then(|builtins| builtins.getattr(kind))
        {
            Ok(class) if class.is_instance_of::<pyo3::types::PyType>() => {
                PyErr::from_type(class.cast_into::<pyo3::types::PyType>().unwrap(), message)
            }
            _ => e::PyValueError::new_err(message),
        },
    }
}

/// `AlignedLine`, as the original module defines it: a frozen, slotted dataclass.
#[pyclass(name = "AlignedLine", module = "align_rs", frozen)]
#[derive(Clone)]
pub struct AlignedLine {
    #[pyo3(get)]
    pub text: String,
    #[pyo3(get)]
    pub start: f64,
    #[pyo3(get)]
    pub end: f64,
    #[pyo3(get)]
    pub anchored: bool,
    #[pyo3(get)]
    pub confidence: f64,
}

impl From<&port::AlignedLine> for AlignedLine {
    fn from(line: &port::AlignedLine) -> Self {
        Self {
            text: line.text.clone(),
            start: line.start,
            end: line.end,
            anchored: line.anchored,
            confidence: line.confidence,
        }
    }
}

#[pymethods]
impl AlignedLine {
    #[new]
    #[pyo3(signature = (text, start, end, anchored, confidence))]
    fn py_new(text: String, start: f64, end: f64, anchored: bool, confidence: f64) -> Self {
        Self {
            text,
            start,
            end,
            anchored,
            confidence,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "AlignedLine(text={:?}, start={:?}, end={:?}, anchored={:?}, confidence={:?})",
            self.text, self.start, self.end, self.anchored, self.confidence
        )
    }
}

/// `Alignment`, with its `total` property.
#[pyclass(name = "Alignment", module = "align_rs", frozen)]
pub struct Alignment {
    #[pyo3(get)]
    pub lines: Vec<Py<AlignedLine>>,
    #[pyo3(get)]
    pub anchored: usize,
    #[pyo3(get)]
    pub interpolated: usize,
    #[pyo3(get)]
    pub coverage: f64,
    #[pyo3(get)]
    pub asr_chars: usize,
    #[pyo3(get)]
    pub lyric_chars: usize,
}

#[pymethods]
impl Alignment {
    #[new]
    #[pyo3(signature = (lines, anchored, interpolated, coverage, asr_chars=0, lyric_chars=0))]
    fn py_new(
        lines: Vec<Py<AlignedLine>>,
        anchored: usize,
        interpolated: usize,
        coverage: f64,
        asr_chars: usize,
        lyric_chars: usize,
    ) -> Self {
        Self {
            lines,
            anchored,
            interpolated,
            coverage,
            asr_chars,
            lyric_chars,
        }
    }

    #[getter]
    fn total(&self) -> usize {
        self.lines.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Alignment(lines={}, anchored={}, interpolated={}, coverage={:?}, asr_chars={}, lyric_chars={})",
            self.lines.len(),
            self.anchored,
            self.interpolated,
            self.coverage,
            self.asr_chars,
            self.lyric_chars
        )
    }
}

/// One argument item: a real Python object, or the `attrs` of a recorded `$object` marker.
///
/// Nothing is read until the port asks for it, which is what makes the error order match
/// Python's.
enum Item<'py> {
    Object(Bound<'py, PyAny>),
    Marker(Bound<'py, PyDict>),
}

impl<'py> Item<'py> {
    /// `item.<name>` for an object, `attrs[name]` for a marker.
    fn attr(&self, name: &str) -> Result<Bound<'py, PyAny>, String> {
        match self {
            Self::Object(object) => object.getattr(name).map_err(|err| err.to_string()),
            Self::Marker(attrs) => attrs
                .get_item(name)
                .map_err(|err| err.to_string())?
                .ok_or_else(|| format!("AttributeError: 'dict' object has no attribute '{name}'")),
        }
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
        // Not a float and not a `$num` marker: fail as Python does on a non-number.
        Err(value
            .extract::<f64>()
            .map_err(|err| err.to_string())
            .unwrap_err())
    }
}

impl port::Word for Item<'_> {
    fn text(&self) -> Result<String, String> {
        // `word.text` must be a `str`; a non-string fails as Python would when the fold
        // meets it. `_asr_stream` reads `.text` before anything else.
        let value = self.attr("text")?;
        value.extract::<String>().map_err(|err| err.to_string())
    }
    fn start(&self) -> Result<f64, String> {
        self.number("start")
    }
    fn end(&self) -> Result<f64, String> {
        self.number("end")
    }
}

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

/// `_sound`: the original module's `to_romaji`, called across the Python boundary.
///
/// ADR-019: lindera cannot supply `feature.kana`, so romaji stays in Python and this port
/// borrows it. The front door installs a sidecar-backed version of the same trait.
struct PythonSound<'py> {
    module: Bound<'py, PyAny>,
    py: Python<'py>,
}

impl port::Sound for PythonSound<'_> {
    fn romaji(&self, text: &str) -> Result<String, String> {
        self.module
            .call_method1("to_romaji", (text,))
            .and_then(|value| value.extract::<String>())
            .map_err(|err| {
                // Keep the original's own type in the message so `error` can rebuild it.
                let kind = err
                    .get_type(self.py)
                    .name()
                    .map(|name| name.to_string())
                    .unwrap_or_else(|_| "RuntimeError".to_string());
                format!("{kind}: {}", err.value(self.py))
            })
    }
}

/// `align`.
#[pyfunction]
#[pyo3(name = "align", signature = (words, lines, *, lead_in=0.08, duration_lead=0.0, min_confidence=0.35, min_coverage=0.4))]
fn align(
    py: Python<'_>,
    words: &Bound<'_, PyAny>,
    lines: Vec<String>,
    lead_in: f64,
    duration_lead: f64,
    min_confidence: f64,
    min_coverage: f64,
) -> PyResult<Py<PyAny>> {
    // `align.py:109` checks `if not lines` before anything reads `words`, so a nonsense
    // `words` argument is never touched when the sheet is empty: `align(0, [])` succeeds
    // with an empty result instead of failing on iteration.
    if lines.is_empty() {
        return Ok(Py::new(
            py,
            Alignment {
                lines: Vec::new(),
                anchored: 0,
                interpolated: 0,
                coverage: 0.0,
                asr_chars: 0,
                lyric_chars: 0,
            },
        )?
        .into_any());
    }
    let items = read_all(words)?;
    // `stt2lrc.romaji` is untouched by the adapter gate, which only swaps `stt2lrc.align`.
    let module = py.import("stt2lrc.romaji")?.into_any();
    let sound = PythonSound { module, py };
    let result = port::align(
        &items,
        &lines,
        lead_in,
        duration_lead,
        min_confidence,
        min_coverage,
        &sound,
    )
    .map_err(|message| error(py, message))?;
    let lines = result
        .lines
        .iter()
        .map(|line| Py::new(py, AlignedLine::from(line)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Py::new(
        py,
        Alignment {
            lines,
            anchored: result.anchored,
            interpolated: result.interpolated,
            coverage: result.coverage,
            asr_chars: result.asr_chars,
            lyric_chars: result.lyric_chars,
        },
    )?
    .into_any())
}

#[cfg(feature = "native")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AlignedLine>()?;
    m.add_class::<Alignment>()?;
    m.add("NoMatchError", m.py().get_type::<NoMatchError>())?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    Ok(())
}
