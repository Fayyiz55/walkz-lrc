//! The server's start-up and shutdown edges, and the replay handshake.
//!
//! # Why this file is small
//!
//! It used to hold the fallback path: a private Python uvicorn that `rust/app`
//! started for itself and forwarded to whenever a route was not ported yet. As of
//! the `api` port every one of the nine routes is native and the HTTP replay runs
//! at **0.0% fallback**, so the proxy, its client and the child process are gone.
//! The Python app still exists in the tree, untouched, as the reference
//! implementation and the rollback path (ADR-010) — but the Rust binary no longer
//! starts it, imports it or needs its venv to serve.
//!
//! # What still has to stay here
//!
//! [`report_fallbacks`] creates the fallback log when `RUST_ANYTHING_FALLBACK_LOG`
//! is set. `rust-anything app replay` needs that file to exist before it replays a
//! build: a missing log is how it tells "this build does not count fallbacks" from
//! "this build made none", and the difference decides whether a 0 is a pass or a
//! blind spot. Creating the file and never writing to it is exactly the claim this
//! binary can now make — every request is answered by Rust.
//!
//! [`shutdown_signal`] is here because Ctrl-C and SIGTERM have to stop the server
//! the same way, and the container sends the second one.

use std::io::Write;

/// The environment variable `rust-anything app replay` sets for the build it runs.
pub const FALLBACK_LOG: &str = "RUST_ANYTHING_FALLBACK_LOG";

fn log() -> Option<std::fs::File> {
    let path = std::env::var_os(FALLBACK_LOG)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
}

/// Tell `rust-anything app replay` this build counts its fallbacks.
///
/// Called once at start-up, before the listener. It only creates the file; a
/// request that no Rust route answered would call [`record_fallback`], and nothing
/// does any more.
pub fn report_fallbacks() {
    let _ = log();
}

/// Count one request as a fallback, for the replay's rate.
///
/// Kept because the counter is the contract with the harness even when the count
/// is zero: deleting it would make a future unported route silently uncounted
/// instead of loudly reported. There is no caller today — the routes cover every
/// case in the recording — which is why it is `#[expect]`ed rather than removed.
#[expect(dead_code, reason = "the counter is the replay's contract; no route falls back today")]
pub fn record_fallback(method: &str, target: &str) {
    if let Some(mut file) = log() {
        let _ = writeln!(file, "{method} {target}");
    }
}

/// Ctrl-C or SIGTERM: stop taking requests and finish the open ones.
pub async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("a SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
