//! Python bindings for `src/stt2lrc/audio.py`.
//!
//! **Hand-maintained.** `rust-anything refresh` regenerates this file from the
//! signatures in `port.rs` and would replace everything below with a
//! `serde_json::Value` boundary that cannot carry this unit's contract. Do not run
//! `refresh` on this crate; edit `port.rs` and `lib.rs` together. `lib.rs` is in the
//! generator's `GENERATED` list, so the size gate skips it, and the `audio` adapter
//! recording is what checks it.
//!
//! Three things decide that the boundary has to be hand-written:
//!
//! * **`DecodeError` must be a real Python class**, because three call sites catch
//!   it by name (`api.py:116`, `api.py:170`, `cli.py:72`). A `RuntimeError` with the
//!   right message would satisfy the recorded *text* and break every caller.
//! * **`AudioInfo` must be constructible positionally.** The tests substitute
//!   `audio.AudioInfo(120.0, 44100, 2, "mp3", False)`, and `probe` returns one whose
//!   `.duration` etc. are read as attributes.
//! * **`probe`, `decode` and `preview` go through `pathlib.Path`**, so a bad argument
//!   raises Python's own `TypeError` / `FileNotFoundError` rather than a reworded
//!   copy, and `str(Path(...))` normalisation happens where the original does.
//!
//! The module constants are re-exported from `port.rs` rather than restated, so the
//! suffix list and the codec set cannot drift from the logic that uses them.

use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList};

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

create_exception!(_native, DecodeError, PyRuntimeError, "The input is not decodable audio, or is outside the supported range.");

impl From<port::DecodeError> for PyErr {
    /// The port's error is this unit's error, so it crosses as its own type rather
    /// than as a `RuntimeError` carrying the same text.
    fn from(error: port::DecodeError) -> Self {
        DecodeError::new_err(error.0)
    }
}

/// `AudioInfo`, as the original defines it: a frozen, slotted dataclass.
#[pyclass(name = "AudioInfo", module = "audio_rs", frozen)]
#[derive(Clone)]
pub struct AudioInfo {
    #[pyo3(get)]
    pub duration: f64,
    #[pyo3(get)]
    pub sample_rate: i64,
    #[pyo3(get)]
    pub channels: i64,
    #[pyo3(get)]
    pub codec: String,
    #[pyo3(get)]
    pub has_cover: bool,
}

#[pymethods]
impl AudioInfo {
    #[new]
    #[pyo3(signature = (duration, sample_rate, channels, codec, has_cover))]
    fn new(
        duration: f64,
        sample_rate: i64,
        channels: i64,
        codec: String,
        has_cover: bool,
    ) -> Self {
        Self {
            duration,
            sample_rate,
            channels,
            codec,
            has_cover,
        }
    }

    fn __repr__(&self) -> String {
        // `@dataclass` repr, close enough to be readable and stable.
        format!(
            "AudioInfo(duration={:?}, sample_rate={}, channels={}, codec={:?}, has_cover={})",
            self.duration, self.sample_rate, self.channels, self.codec, self.has_cover
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.extract::<PyRef<'_, AudioInfo>>() {
            Ok(other) => {
                self.duration == other.duration
                    && self.sample_rate == other.sample_rate
                    && self.channels == other.channels
                    && self.codec == other.codec
                    && self.has_cover == other.has_cover
            }
            Err(_) => false,
        }
    }
}

/// `pathlib.Path(path)`: resolves `str`, `Path` and `PathLike`, and raises Python's
/// own `TypeError` for anything else. `str(...)` of the result is what the port is
/// given, so the original's normalisation (`./x.mp3` → `x.mp3`) is preserved.
fn as_path_string(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<String> {
    let resolved = py.import("pathlib")?.getattr("Path")?.call1((path,))?;
    resolved.str()?.extract::<String>()
}

/// `Path.name`. Spelled out because `Path::file_name` drops `..` and `.` where
/// Python's `.name` returns `".."` and `""`.
fn path_name(text: &str) -> String {
    let trimmed = text.trim_end_matches('/');
    let last = trimmed.rsplit('/').next().unwrap_or(trimmed);
    last.to_string()
}

/// `probe`.
#[pyfunction]
#[pyo3(name = "probe", signature = (path))]
fn probe(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<AudioInfo> {
    let text = as_path_string(py, path)?;
    let name = path_name(&text);
    // `port::AudioInfo` is the algorithm's own type; the class above is what Python
    // sees. Converting here keeps `port.rs` free of pyo3.
    let info = port::probe(&name, &text).map_err(PyErr::from)?;
    Ok(AudioInfo {
        duration: info.duration,
        sample_rate: info.sample_rate,
        channels: info.channels,
        codec: info.codec,
        has_cover: info.has_cover,
    })
}

/// `decode`.
#[pyfunction]
#[pyo3(name = "decode", signature = (path, target))]
fn decode(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let source = as_path_string(py, path)?;
    let destination = as_path_string(py, target)?;
    let name = path_name(&source);
    let written = port::decode(&name, &source, &destination)?;
    // The source returns the `Path` object it built, so the caller gets a `Path`.
    py.import("pathlib")?
        .getattr("Path")?
        .call1((written,))
        .map(Bound::unbind)
}

/// `preview`.
#[pyfunction]
#[pyo3(name = "preview", signature = (path, target))]
fn preview(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let source = as_path_string(py, path)?;
    let destination = as_path_string(py, target)?;
    let name = path_name(&source);
    let written = port::preview(&name, &source, &destination)?;
    py.import("pathlib")?
        .getattr("Path")?
        .call1((written,))
        .map(Bound::unbind)
}

#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(preview, m)?)?;
    m.add_class::<AudioInfo>()?;
    m.add("DecodeError", m.py().get_type::<DecodeError>())?;
    // Constants live in `port.rs`; re-exported so there is one definition.
    m.add("PREVIEW_SUFFIX", port::PREVIEW_SUFFIX)?;
    m.add("PREVIEW_BITRATE", port::PREVIEW_BITRATE)?;
    m.add("SAMPLE_RATE", port::SAMPLE_RATE)?;
    m.add("MAX_SECONDS", port::MAX_SECONDS)?;
    m.add("PLAYABLE_CODECS", PyList::new(m.py(), port::PLAYABLE_CODECS)?)?;
    m.add(
        "AUDIO_SUFFIXES",
        PyList::new(m.py(), port::AUDIO_SUFFIXES)?,
    )?;
    Ok(())
}
