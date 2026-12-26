//! The front door for `stt2lrc`: both entry points, one binary (ADR-018).
//!
//! `stt2lrc` is a CLI and an HTTP server. `PORT` in the environment selects the
//! server; otherwise the arguments go to the CLI. See `cli.rs` for why the split
//! is the environment rather than a flag.
//!
//! # The server's three parts
//!
//! `api.py` builds its state at *import* time — `WORKDIR`, `MAX_UPLOAD`, the
//! `Engine` and its worker thread — so a bad `STT2LRC_WORK` is a start-up failure
//! rather than a request failure. This does the same, and the order matters:
//!
//! * [`App`] holds what `api.py`'s module globals hold: the work directory, the
//!   upload cap, the job table and the port that builds a redirect's `Location`.
//! * The [`Registry`] is created first and handed to both sides: the routes read it
//!   and [`Engine::sharing`] publishes into it, so `GET /api/jobs/{id}` during a
//!   transcribe sees the running job rather than a table that never hears of it.
//! * The worker runs [`Engine::run_forever`] on a thread of its own, because it
//!   blocks until a job arrives and then blocks inside Demucs, and axum's runtime
//!   must keep answering polls while it does.
//!
//! The backend is leaked deliberately: the engine borrows `&dyn Gpu`/`&dyn Text`
//! and the worker thread lives exactly as long as the process. One leak of a lazy
//! handle is cheaper than an `Arc` in every trait method, and nothing else in the
//! binary can free it while the thread may still use it.

mod backend;
mod cli;
mod config;
mod lifecycle;
mod multipart;
mod pyjson;
mod setup;
mod units;

use std::net::ToSocketAddrs;
use std::path::PathBuf;
use std::sync::Arc;

use axum::serve::ListenerExt;
use jobs_rs::engine::Engine;
use jobs_rs::registry::Registry;

use crate::backend::SidecarBackend;

/// `Containerfile` binds 8000, and that is the port a container has to answer on.
const DEFAULT_PORT: u16 = 8000;
/// Loopback by default, which is what `uvicorn` does without `--host` — the way the
/// README starts the Python app. The container is the exception and says so:
/// `Containerfile.rust` sets `STT2LRC_HOST=0.0.0.0`, because a published port
/// (`-p 8000:8000`) cannot reach a process bound to the container's own loopback.
const DEFAULT_HOST: &str = "127.0.0.1";
/// `api.py`: `int(os.environ.get("STT2LRC_MAX_UPLOAD_MB", "80"))`.
const DEFAULT_MAX_UPLOAD_MB: u64 = 80;

#[tokio::main]
async fn main() {
    if !cli::is_server() {
        // `setup` is a subcommand, not a song: `stt2lrc setup` must not be read as
        // "no such file: setup". It is checked before the parser for that reason.
        if setup::is_setup(&std::env::args_os().skip(1).collect::<Vec<_>>()) {
            std::process::exit(setup::run());
        }
        // The CLI path runs the original synchronously and owns the three standard
        // streams, so nothing here may have opened them.
        let code = cli::dispatch(std::env::args_os().skip(1).collect());
        std::process::exit(code);
    }

    // The replay's handshake: create the fallback log and write nothing to it. Every
    // request is answered by a Rust route, so the rate this build reports is 0.
    lifecycle::report_fallbacks();

    let workdir: PathBuf = std::env::var_os("STT2LRC_WORK")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./work"));
    // `int(...) * 1_000_000`, and an unparsable value raises at import in Python, so
    // a value that is not a number is a start-up failure here too.
    let megabytes: u64 = std::env::var("STT2LRC_MAX_UPLOAD_MB")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(DEFAULT_MAX_UPLOAD_MB);
    let max_upload = megabytes * 1_000_000;
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_PORT);
    // Unset and empty both mean "the default". A value that does not resolve is a
    // start-up failure rather than a silent fallback, because binding somewhere the
    // operator did not ask for is how a service ends up exposed by accident.
    let host: String = std::env::var("STT2LRC_HOST")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let address = match (host.trim(), port).to_socket_addrs() {
        Ok(mut addresses) => match addresses.next() {
            Some(address) => address,
            None => {
                eprintln!("error: STT2LRC_HOST={host} resolved to no addresses");
                std::process::exit(2);
            }
        },
        Err(error) => {
            eprintln!("error: STT2LRC_HOST={host} is not a usable host: {error}");
            std::process::exit(2);
        }
    };

    let registry = Arc::new(Registry::new());
    // The engine is built before the listener so a work directory it cannot create
    // stops the process, as `jobs.Engine(WORKDIR)` does at import time.
    let backend: &'static SidecarBackend = Box::leak(Box::new(SidecarBackend::with_defaults()));

    // A song with published lyrics should not be re-heard from scratch: the lookup
    // runs before the GPU on the server, and never on the CLI, whose recorded cases
    // are the port's contract and are replayed with no network (ADR-044).
    let lookup = matches!(
        std::env::var("STT2LRC_LRCLIB")
            .ok()
            .as_deref()
            .map(str::trim),
        None | Some("") | Some("1") | Some("on") | Some("true") | Some("yes")
    );
    let built = if lookup {
        Engine::looking_up(
            workdir.clone(),
            backend,
            backend,
            Some(&jobs_rs::lyrics::LRCLIB),
            Arc::clone(&registry),
        )
    } else {
        Engine::sharing(workdir.clone(), backend, backend, Arc::clone(&registry))
    };
    // The server separates, and a job that asked not to (`separated=false` from the
    // page) takes the engine's own branch: the separator is reachable, and the
    // decision is the job's. A laptop that wants the fast path sends the flag rather
    // than the operator rebuilding without one.
    let built = built.map(|engine| engine.with_separator(backend));
    let engine = match built {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("error: {}", error.0);
            std::process::exit(2);
        }
    };
    // The table is in memory, so anything left under `uploads/` belongs to a
    // process that is gone: its job id answers nothing, and `/api/jobs/{id}/audio`
    // is the only reader, so this is the one moment those bytes are provably
    // unreachable. A finished job's upload is *not* pruned — its player streams
    // from it.
    engine.sweep_uploads();
    // Same argument for the exports: `/download` writes one per sheet and only a
    // delete removes it, so after a restart they are unreachable files.
    engine.sweep_exports();
    std::thread::Builder::new()
        .name("worker".to_string())
        .spawn(move || {
            let mut engine = engine;
            engine.run_forever()
        })
        .expect("starting the worker thread");

    // Say which device the ML sidecar will use, before any job asks. A build that
    // fell back to CPU looks identical to a GPU one until a song is timed, and the
    // handshake is the only honest source for it.
    eprintln!("stt2lrc listening on {address} — {}", backend.device_line());

    let app = units::App {
        workdir,
        registry,
        max_upload,
        port,
        backend,
    };
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .unwrap_or_else(|error| {
            // The usual cause is a second copy, which is not worth a backtrace.
            eprintln!("error: cannot listen on {address}: {error} (set PORT to use another port)");
            std::process::exit(2);
        });
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(listener, units::router().with_state(app))
        .with_graceful_shutdown(lifecycle::shutdown_signal())
        .await
        .expect("serving");
}
