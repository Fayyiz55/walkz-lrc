//! Python bindings for `src/stt2lrc/lyrics.py`.
//!
//! **Hand-maintained.** `rust-anything refresh` regenerates this file from the signatures in
//! `port.rs`, and the generator cannot see two things that matter:
//!
//! * `parse_path` raises `FileNotFoundError` / `IsADirectoryError` / `TypeError` from
//!   `pathlib.Path(path).read_bytes()` before any parsing happens. The port reads the file
//!   itself so those are Python's own exceptions with Python's own messages.
//! * `parse_bytes` raises `AttributeError: '<type>' object has no attribute 'decode'` for
//!   any argument that is not bytes — the source calls `data.decode(...)`. That message
//!   names the argument's type, so it has to be built here.
//!
//! Do not run `refresh` on this crate; edit `port.rs` and `lib.rs` together. `lib.rs` is in
//! the generator's `GENERATED` list, so the size gate skips it, and nothing but the two
//! recordings checks it (see `rust/recording/README.md`).

// With `native` off the Python boundary below still compiles but nothing calls it: the
// exported symbol is what makes it reachable. The alternative -- cfg-ing several hundred
// lines of `#[pyfunction]` per crate -- would make this file impossible to read and
// impossible to diff against the signature list in `port.rs`.
#![cfg_attr(not(feature = "native"), allow(dead_code, unused_imports))]
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes};

pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;
pub mod tables;

#[allow(unused_imports)]
use pynum::Num;

/// `data.decode(...)` on a non-bytes argument: `'<type>' object has no attribute 'decode'`.
fn not_bytes(obj: &Bound<'_, PyAny>) -> PyErr {
    let name = obj
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "object".to_string());
    PyAttributeError::new_err(format!("'{name}' object has no attribute 'decode'"))
}

/// `parse_bytes`.
#[pyfunction]
#[pyo3(name = "parse_bytes", signature = (data))]
fn parse_bytes(data: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    // `bytes` and `bytearray` both have `.decode`; nothing else does, so everything else
    // raises Python's own AttributeError naming the type it got.
    let bytes = if let Ok(bytes) = data.cast::<PyBytes>() {
        bytes.as_bytes().to_vec()
    } else if data.is_instance_of::<pyo3::types::PyByteArray>() {
        data.extract::<Vec<u8>>()?
    } else {
        return Err(not_bytes(data));
    };
    Ok(port::parse_bytes(&bytes))
}

/// `parse_path`.
#[pyfunction]
#[pyo3(name = "parse_path", signature = (path))]
fn parse_path(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    // `pathlib.Path(path)`: resolves `str`, `Path` and `PathLike`, and raises Python's own
    // `TypeError` for anything else.
    let target = py.import("pathlib")?.getattr("Path")?.call1((path,))?;
    // `read_bytes()`: this is where `FileNotFoundError` and `IsADirectoryError` come from,
    // with Python's own message and errno.
    let bytes = target.call_method0("read_bytes")?;
    let bytes: Vec<u8> = bytes.extract()?;
    Ok(port::parse_bytes(&bytes))
}

/// `parse_text`.
#[pyfunction]
#[pyo3(name = "parse_text", signature = (text))]
fn parse_text(text: String) -> Vec<String> {
    port::parse_text(&text)
}

#[cfg(feature = "native")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(parse_path, m)?)?;
    m.add_function(wrap_pyfunction!(parse_text, m)?)?;
    Ok(())
}
