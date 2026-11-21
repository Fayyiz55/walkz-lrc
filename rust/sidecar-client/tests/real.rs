//! Against the **real** sidecar, in its real venv.
//!
//! The fake child proves framing and failure handling; it cannot prove that the
//! client and the actual process agree on the handshake, on the text ops, or on
//! the shape of a GPU reply. This file does, and it is gated on the venv existing
//! so a checkout without the 5.4 GB environment still runs the other tests.
//!
//! The GPU ops themselves are *not* called here: each costs 3–17 s and needs the
//! weights, and `rust/sidecar/tests/test_parity.py` already compares them against
//! the dev venv byte for byte. What is missing without this file is the crossing.

#![forbid(unsafe_code)]

use std::path::Path;
use std::time::Duration;

use sidecar_client::{Config, Sidecar};

/// The sidecar's own venv, or `None` when it has not been built here.
fn venv() -> Option<Config> {
    let config = Config::default();
    // Follows the same rule as the client: only an absolute path can be checked.
    config.program.is_file().then_some(config)
}

#[test]
fn the_real_sidecar_completes_its_handshake() {
    let Some(config) = venv() else {
        eprintln!("skipping: rust/sidecar/.venv is not built");
        return;
    };
    let sidecar = Sidecar::new(Config {
        ready_timeout: Duration::from_secs(60),
        ..config
    });
    sidecar.ping().expect("the real sidecar answers a ping");
    let ready = sidecar.ready().expect("the handshake was recorded");
    assert_eq!(ready.protocol, 1, "the client speaks protocol 1");
    assert!(!ready.python.is_empty());
    // No assertion on `device`: this machine has CUDA, CI may not, and the point
    // is only that the handshake is readable.
    eprintln!(
        "ready: python {} device {} cached {:?}",
        ready.python, ready.device, ready.models_cached
    );
    sidecar.stop();
}

/// `romaji` is the op `align` calls across the pipe, and the whole reason ADR-019
/// puts it in the sidecar. The output has to be the same string Python produces
/// in-process, because it reaches the `.lrc` verbatim.
#[test]
fn the_real_sidecar_returns_the_same_romaji_as_the_original() {
    let Some(config) = venv() else {
        eprintln!("skipping: rust/sidecar/.venv is not built");
        return;
    };
    let sidecar = Sidecar::new(config);
    // Measured output of `src/stt2lrc/romaji.py` in the dev venv, which is what the
    // app ships. Note `ichi tou sei`, not the ADR-019 hypothetical `ichi tou see`:
    // that string is what lindera's `pron` column *would* produce, and the whole
    // reason `to_romaji` stayed in Python.
    let cases = [
        ("君のことが好きだ", "kimi no koto ga sukida"),
        ("遠のいた", "toonoita"),
        ("一等星", "ichi tou sei"),
        ("もう", "mou"),
        ("こんにちは", "konnichiha"),
    ];
    for (text, expected) in cases {
        let got = sidecar.romaji(text).expect("the real sidecar answers");
        assert_eq!(got, expected, "romaji({text:?})");
    }
    sidecar.stop();
}

/// `needs_romaji` decides whether a line gets a twin at all, so it is called for
/// every line of every sheet.
#[test]
fn the_real_sidecar_answers_needs_romaji() {
    let Some(config) = venv() else {
        eprintln!("skipping: rust/sidecar/.venv is not built");
        return;
    };
    let sidecar = Sidecar::new(config);
    assert!(sidecar.needs_romaji("君のことが好きだ").expect("an answer"));
    assert!(
        !sidecar
            .needs_romaji("just English words")
            .expect("an answer")
    );
    sidecar.stop();
}

/// The idle exit is a clean `bye`, not a crash, so the client must be able to use
/// a child again after one — and must not have cached a dead handle.
#[test]
fn a_stopped_child_is_replaced_transparently() {
    let Some(config) = venv() else {
        eprintln!("skipping: rust/sidecar/.venv is not built");
        return;
    };
    let sidecar = Sidecar::new(config);
    sidecar.ping().expect("first child");
    sidecar.stop();
    sidecar.ping().expect("a fresh child after stop");
    sidecar.stop();
}

/// A path with no sidecar venv must produce the documented message, because that
/// is what a user without the environment actually sees.
#[test]
fn a_missing_venv_names_the_file_and_the_fix() {
    let config = Config {
        program: Path::new("/home/faiz/project/stt-to-lrc/rust/sidecar/.venv/bin/nope")
            .to_path_buf(),
        ..Config::default()
    };
    let sidecar = Sidecar::new(config);
    let error = sidecar.ping().unwrap_err();
    let text = error.to_port_string();
    assert!(text.contains("interpreter is missing"), "{text}");
}
