//! Python bindings for `src/stt2lrc/script.py`: generated from the signatures in `port.rs` by rust-anything.
//! Regenerate with `rust-anything refresh` after changing them.

#[cfg(feature = "pyo3")]
use pyo3::prelude::*;

pub mod port;

#[cfg(feature = "pyo3")]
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

#[cfg(feature = "pyo3")]
fn has_kana_inner(text: String) -> Result<bool, String> {
    let out = port::has_kana(text)?;
    Ok(out)
}

/// `has_kana`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "has_kana", signature = (text))]
fn has_kana(text: String) -> PyResult<bool> {
    has_kana_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
fn has_kanji_inner(text: String) -> Result<bool, String> {
    let out = port::has_kanji(text)?;
    Ok(out)
}

/// `has_kanji`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "has_kanji", signature = (text))]
fn has_kanji(text: String) -> PyResult<bool> {
    has_kanji_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
fn has_japanese_inner(text: String) -> Result<bool, String> {
    let out = port::has_japanese(text)?;
    Ok(out)
}

/// `has_japanese`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "has_japanese", signature = (text))]
fn has_japanese(text: String) -> PyResult<bool> {
    has_japanese_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
fn is_latin_only_inner(text: String) -> Result<bool, String> {
    let out = port::is_latin_only(text)?;
    Ok(out)
}

/// `is_latin_only`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "is_latin_only", signature = (text))]
fn is_latin_only(text: String) -> PyResult<bool> {
    is_latin_only_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
fn to_hiragana_inner(text: String) -> Result<String, String> {
    let out = port::to_hiragana(text)?;
    Ok(out)
}

/// `to_hiragana`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "to_hiragana", signature = (text))]
fn to_hiragana(text: String) -> PyResult<String> {
    to_hiragana_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
fn fold_inner(text: String) -> Result<String, String> {
    let out = port::fold(text)?;
    Ok(out)
}

/// `fold`.
#[cfg(feature = "pyo3")]
#[pyfunction]
#[pyo3(name = "fold", signature = (text))]
fn fold(text: String) -> PyResult<String> {
    fold_inner(text).map_err(error)
}

#[cfg(feature = "pyo3")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(has_kana, m)?)?;
    m.add_function(wrap_pyfunction!(has_kanji, m)?)?;
    m.add_function(wrap_pyfunction!(has_japanese, m)?)?;
    m.add_function(wrap_pyfunction!(is_latin_only, m)?)?;
    m.add_function(wrap_pyfunction!(to_hiragana, m)?)?;
    m.add_function(wrap_pyfunction!(fold, m)?)?;
    Ok(())
}
