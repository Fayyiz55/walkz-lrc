//! The front door for `stt2lrc`: both entry points, one binary (ADR-018).
//!
//! `stt2lrc` is a CLI and an HTTP server. `PORT` in the environment selects the
//! server; otherwise the arguments go to the CLI. See `cli.rs` for why the split
//! is the environment rather than a flag.

mod cli;
mod original;
mod units;

use std::net::SocketAddr;

use axum::serve::ListenerExt;

#[tokio::main]
async fn main() {
    if !cli::is_server() {
        // The CLI path runs the original synchronously and owns the three standard
        // streams, so nothing here may have opened them.
        let code = cli::run(std::env::args_os().skip(1).collect());
        std::process::exit(code);
    }

    original::report_fallbacks();
    let original = original::Original::start().await;
    let app = units::router().with_state(original.clone());
    let port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], port)))
        .await
        .expect("binding the port");
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(listener, app)
        .with_graceful_shutdown(original::shutdown_signal())
        .await
        .expect("serving");
    original.stop();
}
