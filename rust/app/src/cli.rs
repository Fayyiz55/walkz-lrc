//! The CLI half of the front door: run the original with the same argv.
//!
//! `stt2lrc` is a CLI *and* a server, and this binary is both (ADR-018). Which one
//! a bare invocation means is decided by the environment rather than by an
//! argument, because both recordings exist and they disagree about "no arguments":
//!
//! * the HTTP harness starts the build with `PORT` set and expects a server;
//! * the recorded `no-args` CLI case passes nothing and expects argparse's
//!   usage error on stderr and exit code 2.
//!
//! So `PORT` present means server, and its absence means CLI. The original's own
//! entry point (`stt2lrc.cli:main`) behaves the same way: with no arguments it
//! prints the usage line and exits 2.
//!
//! Until the `cli` unit is ported, every command is a fallback to the installed
//! original — the same argv, the same cwd, stdin/stdout/stderr inherited, and its
//! exit code passed through unchanged. Each run is counted so the replay report
//! can see the fallback rate.

use std::ffi::OsString;
use std::io::Write;
use std::path::Path;
use std::process::Command;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const FALLBACK_LOG: &str = "RUST_ANYTHING_FALLBACK_LOG";

/// The original's CLI: the installed console script, exactly as recorded.
///
/// Not `python -m stt2lrc.cli`: the two differ in the traceback an uncaught error
/// prints, because `-m` inserts `runpy` frames. Two recorded cases (`-o ''`)
/// surface a traceback, and their stderr is compared byte for byte, so the frames
/// are part of the contract.
fn original_cli() -> (OsString, Vec<OsString>) {
    let root = Path::new(ROOT);
    let script = root.join(".venv/bin/stt2lrc");
    if script.is_file() {
        // Canonicalised because the path is printed in a traceback frame and
        // compared byte for byte; `rust/app/../../.venv` is the same file but not
        // the same text.
        let script = std::fs::canonicalize(&script).unwrap_or(script);
        return (script.into_os_string(), Vec::new());
    }
    // No venv: the console script is presumably on PATH.
    ("stt2lrc".into(), Vec::new())
}

/// Count this run as a fallback, so `app replay` can report the rate.
fn record_fallback(argv: &[OsString]) {
    let path = match std::env::var_os(FALLBACK_LOG) {
        Some(path) => path,
        None => return,
    };
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let joined: Vec<String> = argv
        .iter()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    let _ = writeln!(file, "cli {}", joined.join(" "));
}

/// Run the original CLI with this process's argv. Returns its exit code.
pub fn run(argv: Vec<OsString>) -> i32 {
    let (program, mut leading) = original_cli();
    leading.extend(argv.iter().cloned());
    record_fallback(&argv);

    let status = Command::new(program)
        .args(&leading)
        .env_remove(FALLBACK_LOG)
        .status();

    match status {
        // `status()` inherits the three streams, so the recorded stdout/stderr are
        // the original's own bytes, unwrapped.
        Ok(status) => status.code().unwrap_or(1),
        Err(error) => {
            eprintln!("front door: the original did not start: {error}");
            127
        }
    }
}

/// Whether this invocation is the server rather than the CLI.
pub fn is_server() -> bool {
    std::env::var_os("PORT").is_some()
}
