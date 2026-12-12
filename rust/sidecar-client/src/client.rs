//! Spawning, keeping warm and talking to `rust/sidecar`.
//!
//! # Why this is synchronous
//!
//! `align` reaches `to_romaji` from inside a PyO3 call, which cannot await, and
//! the GPU ops run for minutes inside one request. An async client would need
//! `spawn_blocking` at every call site to avoid stalling the reactor, which is the
//! same blocking call with more machinery. So this is plain blocking IO behind a
//! mutex, and the HTTP side wraps it in `spawn_blocking`.
//!
//! # The three behaviours that are not obvious
//!
//! **A reader thread owns the pipe.** The child interleaves `ready`, `loading` and
//! `heartbeat` events with replies, and a reply can take 900 s. Reading directly
//! would need either non-blocking IO around `poll` or a busy loop. A thread per
//! child that forwards whole lines over a channel keeps the main path a plain
//! `recv_timeout`, and the channel closing is exactly the child's EOF.
//!
//! **Silence is measured in slices, not in the request timeout.** The heartbeat
//! ticks every 15 s *during* inference. If 45 s pass with no line at all, the
//! process is wedged; a wedged GPU call may already have written a stem, so the
//! request fails and the child is killed rather than retried. The per-op timeout
//! (900 s) is a separate, longer backstop.
//!
//! **The child is its own process group, and the group is what gets killed.**
//! Demucs shells out to ffmpeg, and killing only the Python process orphans a
//! decoder holding the audio file open. `Command::process_group(0)` makes the
//! child a group leader; `killpg` then reaches every descendant with no `unsafe`.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::ops::{DetectLanguage, Romaji, Separated, Transcribed};

/// Repo root, from this crate's manifest (`rust/sidecar-client/../..`).
const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// How long a fresh child has to announce `ready`. The sidecar prints it after
/// its lazy imports and before any model load, so this is generous; a cold import
/// of torch is a couple of seconds.
const READY_TIMEOUT: Duration = Duration::from_secs(30);

/// No line at all for this long means the child is wedged. Set against the
/// sidecar's 15 s heartbeat: three missed ticks.
const LIVENESS: Duration = Duration::from_secs(45);

/// `separate` decodes and runs Demucs; the app's own input cap is 15 minutes.
const TIMEOUT_SEPARATE: Duration = Duration::from_secs(900);

/// `detect_language` runs the 30 s classifier five times.
const TIMEOUT_DETECT: Duration = Duration::from_secs(300);

/// `transcribe` on a 15-minute song, beam 5.
const TIMEOUT_TRANSCRIBE: Duration = Duration::from_secs(900);

/// A text op is milliseconds; this only has to cover a cold MeCab load.
/// The text ops. `romaji` runs per word and per line of a whole song, so this is
/// generous on purpose: with `align` on a 700-word lyric file it is one call every
/// few milliseconds, and the budget only matters when the child is wedged.
pub const TIMEOUT_TEXT: Duration = Duration::from_secs(120);

/// More spawns than this inside the window means something is wrong with the
/// child that a retry will not fix.
const MAX_SPAWNS: usize = 3;
const SPAWN_WINDOW: Duration = Duration::from_secs(120);

/// Where the child's stderr tail is kept for a failure report.
const STDERR_TAIL: usize = 40;

/// What went wrong talking to the sidecar.
///
/// `Remote` carries the Python type name verbatim, so an error from the sidecar
/// keeps its own identity: `SeparationError` must stay distinguishable from a
/// client bug, because only one of them is retryable.
#[derive(Clone, Debug, PartialEq)]
pub enum SidecarError {
    /// The child exited, closed its pipe, or stopped answering mid-request.
    Died {
        detail: String,
        stderr_tail: Vec<String>,
    },
    /// Too many spawns in the window, or the interpreter could not start.
    Unavailable {
        detail: String,
        stderr_tail: Vec<String>,
    },
    /// The request outlived its per-op budget.
    Timeout { op: String, seconds: u64 },
    /// The sidecar answered `ok: false`. `kind` is its Python exception name.
    Remote { kind: String, message: String },
    /// A line arrived that is neither an event nor a reply.
    Protocol { detail: String },
}

impl SidecarError {
    /// The `TypeName: message` form the port uses for every error it raises.
    ///
    /// `Remote` already holds both halves, which is why a sidecar
    /// `SeparationError` reaches the caller as exactly
    /// `"SeparationError: <the message Python wrote>"`.
    pub fn to_port_string(&self) -> String {
        match self {
            Self::Remote { kind, message } => format!("{kind}: {message}"),
            Self::Timeout { op, seconds } => {
                format!("SidecarTimeout: {op} did not finish within {seconds}s")
            }
            Self::Died { detail, .. } => format!("SidecarDied: {detail}"),
            Self::Unavailable { detail, .. } => format!("SidecarUnavailable: {detail}"),
            Self::Protocol { detail } => format!("SidecarProtocol: {detail}"),
        }
    }
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_port_string())
    }
}

impl std::error::Error for SidecarError {}

/// What the child reported in its `ready` handshake.
#[derive(Clone, Debug, PartialEq)]
pub struct Ready {
    pub protocol: u32,
    pub python: String,
    pub device: String,
    /// `None` for a model the child could not inspect (no Hub cache, say).
    pub models_cached: Vec<(String, Option<bool>)>,
    /// The card's total memory in GiB. `None` off CUDA, or when the child could
    /// not inspect it: absent is not zero.
    pub vram_gb: Option<f64>,
    /// Free memory on the card right now, in GiB (ADR-063).
    ///
    /// The fit mark is computed from this rather than from the total, because a
    /// total says `large-v3` fits an 8 GB card that is already holding 7 GB. `None`
    /// when the build cannot answer, which must not be read as "full".
    pub vram_free_gb: Option<f64>,
}

impl Ready {
    /// Whether every weight set the handshake listed is on disk.
    pub fn all_cached(&self) -> bool {
        self.models_cached
            .iter()
            .all(|(_, cached)| *cached == Some(true))
    }
}

/// How to find and run the child. Defaults match this repo; tests override them.
///
/// The command is a program plus arguments rather than a fixed
/// `python -m <module>`: it is what the tests need to point at a stand-in script,
/// and it costs nothing in production.
#[derive(Clone, Debug)]
pub struct Config {
    /// The interpreter or script. Defaults to the sidecar's own venv interpreter.
    pub program: PathBuf,
    /// Arguments after the program. Defaults to `-m stt2lrc_sidecar`.
    pub args: Vec<String>,
    /// Arguments for the one-shot probe (`probe`), which prints the `ready`
    /// facts and exits. Kept apart from `args` because the daemon is a loop and
    /// the probe is one line on stdout (ADR-065).
    pub probe_args: Vec<String>,
    /// Working directory; the module is importable from here.
    pub cwd: PathBuf,
    /// Extra environment for the child, merged over the inherited environment.
    pub env: Vec<(String, String)>,
    pub ready_timeout: Duration,
    pub liveness: Duration,
    pub max_spawns: usize,
    pub spawn_window: Duration,
    pub stderr_tail: usize,
}

impl Default for Config {
    fn default() -> Self {
        // The check is on the program rather than on the directory: a half-built
        // venv has the directory and not the interpreter, and the error message
        // should name the file that is missing.
        let program = std::env::var_os("STT2LRC_SIDECAR_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(ROOT).join("rust/sidecar/.venv/bin/python"));
        Self {
            program,
            args: vec!["-m".to_string(), "stt2lrc_sidecar".to_string()],
            probe_args: vec!["-m".to_string(), "stt2lrc_sidecar.probe".to_string()],
            cwd: Path::new(ROOT).join("rust/sidecar"),
            env: Vec::new(),
            ready_timeout: READY_TIMEOUT,
            liveness: LIVENESS,
            max_spawns: MAX_SPAWNS,
            spawn_window: SPAWN_WINDOW,
            stderr_tail: STDERR_TAIL,
        }
    }
}

/// A message from the reader thread: one line, or the reason it stopped.
enum FromChild {
    Line(String),
    Failed(String),
}

struct Inner {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    lines: Option<Receiver<FromChild>>,
    stderr: Arc<Mutex<VecDeque<String>>>,
    next_id: u64,
    spawns: VecDeque<Instant>,
    ready: Option<Ready>,
}

impl Inner {
    fn stderr_tail(&self) -> Vec<String> {
        self.stderr
            .lock()
            .map(|tail| tail.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Kill the whole process group and forget the child.
    ///
    /// `killpg` rather than `Child::kill`: Demucs shells out to ffmpeg, which is a
    /// grandchild, and it holds the audio file open. The group is the child's own
    /// (see `spawn`), so this is also safe against killing ourselves.
    fn kill(&mut self) {
        if let Some(mut child) = self.child.take() {
            // A child this crate has already reaped (an idle exit noticed by
            // `ensure`) has no process left to signal, and its pid may since have
            // been reused by an unrelated process — `killpg` would then hit the
            // wrong group. `try_wait` answers that question without side effects.
            let gone = matches!(child.try_wait(), Ok(Some(_)));
            if !gone {
                let pid = child.id();
                #[cfg(unix)]
                {
                    use nix::sys::signal::{Signal, killpg};
                    use nix::unistd::Pid;
                    let _ = killpg(Pid::from_raw(pid as i32), Signal::SIGKILL);
                }
                // `kill` covers non-unix and the case where the group is already gone.
                let _ = child.kill();
            }
            let _ = child.wait();
        }
        self.stdin = None;
        self.lines = None;
        self.ready = None;
    }
}

/// A handle to one sidecar process, spawned lazily and kept warm.
///
/// Cloning the handle shares the same child: the mutex is what serialises
/// requests, which the sidecar requires (`separate` writes a fixed `vocals.wav`).
pub struct Sidecar {
    config: Config,
    inner: Mutex<Inner>,
}

impl Sidecar {
    /// A handle that spawns nothing until the first request.
    ///
    /// The app must not spawn at start: romaji and read-only views never touch the
    /// GPU, and a spawned child holds 5 GB of models resident.
    pub fn new(config: Config) -> Self {
        Self {
            config,
            inner: Mutex::new(Inner {
                child: None,
                stdin: None,
                lines: None,
                stderr: Arc::new(Mutex::new(VecDeque::new())),
                next_id: 1,
                spawns: VecDeque::new(),
                ready: None,
            }),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(Config::default())
    }

    /// The handshake, once a child has been spawned. `None` before first use.
    pub fn ready(&self) -> Option<Ready> {
        self.inner.lock().ok().and_then(|inner| inner.ready.clone())
    }

    /// The `ready` facts from the one-shot probe, starting no daemon.
    ///
    /// A read (the startup log, `/api/settings`) must not pay for a 502 MB child
    /// that imports torch and holds a CUDA context (ADR-065). This runs the
    /// module that prints the same object and exits, in about 0.3 s.
    pub fn probe(&self) -> Result<Ready, SidecarError> {
        probe(&self.config)
    }

    /// Stop the child if one is running. Safe to call more than once.
    pub fn stop(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.kill();
        }
    }

    /// Ensure a child is running and has announced `ready`.
    ///
    /// A live `Child` is not the same as a live process: the sidecar exits of its
    /// own accord after its idle timeout (ADR-007), and until something reaps it
    /// the handle still looks healthy. Trusting `child.is_some()` here meant the
    /// first request after an idle exit wrote into a closed pipe and failed the
    /// user's job with `Broken pipe`, when a respawn was one step away.
    fn ensure(&self, inner: &mut Inner) -> Result<(), SidecarError> {
        // `try_wait` reaps an exited child and reports it. This is the only honest
        // liveness check available without touching the pipe.
        let exited = inner
            .child
            .as_mut()
            .is_some_and(|child| !matches!(child.try_wait(), Ok(None)));
        if inner.child.is_some() && inner.ready.is_some() && !exited {
            return Ok(());
        }
        inner.kill();
        // A bare program name (`python3`) is resolved on `PATH`, so only an
        // absolute path can be checked up front.
        if self.config.program.is_absolute() && !self.config.program.is_file() {
            return Err(SidecarError::Unavailable {
                detail: format!(
                    "the sidecar interpreter is missing: {} (build it with rust/sidecar/README.md)",
                    self.config.program.display()
                ),
                stderr_tail: Vec::new(),
            });
        }

        // The guard: repeated death inside a short window is not something a fifth
        // spawn fixes, and each attempt loads 3 GB of weights.
        let now = Instant::now();
        while inner
            .spawns
            .front()
            .is_some_and(|at| now.duration_since(*at) > self.config.spawn_window)
        {
            inner.spawns.pop_front();
        }
        if inner.spawns.len() >= self.config.max_spawns {
            return Err(SidecarError::Unavailable {
                detail: format!(
                    "the sidecar died {} times in {}s; last stderr: {}",
                    inner.spawns.len(),
                    self.config.spawn_window.as_secs(),
                    inner.stderr_tail().join(" | ")
                ),
                stderr_tail: inner.stderr_tail(),
            });
        }
        inner.spawns.push_back(now);

        let mut child = spawn(&self.config).map_err(|detail| SidecarError::Unavailable {
            detail,
            stderr_tail: inner.stderr_tail(),
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| SidecarError::Unavailable {
                detail: "the child has no stdin".to_string(),
                stderr_tail: Vec::new(),
            })?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SidecarError::Unavailable {
                detail: "the child has no stdout".to_string(),
                stderr_tail: Vec::new(),
            })?;
        let stderr = child.stderr.take();
        inner.child = Some(child);

        // Drain stderr into a bounded tail. The child writes tracebacks and library
        // noise there, and a full pipe would block it — so this thread must run
        // whether or not anyone reads the tail.
        let tail = Arc::clone(&inner.stderr);
        let limit = self.config.stderr_tail;
        if let Some(stderr) = stderr {
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while matches!(reader.read_line(&mut line), Ok(n) if n > 0) {
                    if let Ok(mut tail) = tail.lock() {
                        if tail.len() == limit {
                            tail.pop_front();
                        }
                        tail.push_back(line.trim_end().to_string());
                    }
                    line.clear();
                }
            });
        }

        let (tx, rx) = channel();
        let channel = std::sync::mpsc::Sender::clone(&tx);
        std::thread::spawn(move || read_lines(stdout, channel));

        inner.stdin = Some(stdin);
        inner.lines = Some(rx);

        // Wait for `ready` before handing the child to a caller: the handshake is
        // the child's proof that stdout is its own, and a request sent before that
        // would race the library imports.
        let received = self.await_ready(inner)?;
        inner.ready = Some(received);
        Ok(())
    }

    /// Block until the `ready` event arrives, or the child fails to produce it.
    fn await_ready(&self, inner: &mut Inner) -> Result<Ready, SidecarError> {
        let deadline = Instant::now() + self.config.ready_timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                inner.kill();
                return Err(SidecarError::Unavailable {
                    detail: format!(
                        "the sidecar did not announce `ready` within {}s",
                        self.config.ready_timeout.as_secs()
                    ),
                    stderr_tail: inner.stderr_tail(),
                });
            }
            let line = match inner
                .lines
                .as_ref()
                .expect("a receiver, set by ensure")
                .recv_timeout(left)
            {
                Ok(FromChild::Line(line)) => line,
                Ok(FromChild::Failed(detail)) => {
                    inner.kill();
                    return Err(SidecarError::Unavailable {
                        detail,
                        stderr_tail: inner.stderr_tail(),
                    });
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    let detail = "the sidecar exited before announcing `ready`".to_string();
                    inner.kill();
                    return Err(SidecarError::Unavailable {
                        detail,
                        stderr_tail: inner.stderr_tail(),
                    });
                }
            };
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if value.get("event").and_then(Value::as_str) == Some("ready") {
                return Ok(parse_ready(&value));
            }
            // A `loading` or `heartbeat` before `ready` is not expected but harmless.
        }
    }

    /// Send one request and wait for its reply.
    pub fn call<T: DeserializeOwned>(
        &self,
        op: &str,
        args: Value,
        timeout: Duration,
    ) -> Result<T, SidecarError> {
        // A poisoned lock here would otherwise panic, and the panic poisons it for
        // every later call: one panicking thread would take the sidecar down for the
        // life of the process. Recover the guard and fail the request instead.
        let mut inner = match self.inner.lock() {
            Ok(inner) => inner,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.ensure(&mut inner)?;

        let id = inner.next_id;
        inner.next_id += 1;
        let request = serde_json::json!({"id": id, "op": op, "args": args});
        // One line, no embedded newlines: `serde_json` escapes any in the strings.
        let mut line = serde_json::to_string(&request).map_err(|error| SidecarError::Protocol {
            detail: format!("could not encode the request: {error}"),
        })?;
        line.push('\n');
        let written = match inner.stdin.as_mut() {
            // The child is always spawned with piped stdio, so a missing handle is a
            // bug in this crate rather than a state a caller can reach.
            None => Err("the child has no stdin".to_string()),
            Some(stdin) => stdin
                .write_all(line.as_bytes())
                .and_then(|()| stdin.flush())
                .map_err(|error| format!("could not write the request: {error}")),
        };
        if let Err(detail) = written {
            let stderr_tail = inner.stderr_tail();
            inner.kill();
            return Err(SidecarError::Died {
                detail,
                stderr_tail,
            });
        }

        let deadline = Instant::now() + timeout;
        loop {
            // Separate the two budgets: the liveness slice catches a wedged child
            // long before the op timeout, and the op timeout catches a slow one.
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                inner.kill();
                return Err(SidecarError::Timeout {
                    op: op.to_string(),
                    seconds: timeout.as_secs(),
                });
            }
            let slice = left.min(self.config.liveness);
            let line = match inner
                .lines
                .as_ref()
                .expect("a receiver, set by ensure")
                .recv_timeout(slice)
            {
                Ok(FromChild::Line(line)) => line,
                Ok(FromChild::Failed(detail)) => {
                    let stderr_tail = inner.stderr_tail();
                    inner.kill();
                    return Err(SidecarError::Died {
                        detail,
                        stderr_tail,
                    });
                }
                Err(RecvTimeoutError::Timeout) => {
                    // The slice expired. Either the op budget is gone too (checked
                    // at the top) or the child stopped beating: that is death.
                    if Instant::now() >= deadline {
                        continue;
                    }
                    inner.kill();
                    return Err(SidecarError::Died {
                        detail: format!(
                            "no line from the sidecar for {}s during `{op}`",
                            self.config.liveness.as_secs()
                        ),
                        stderr_tail: inner.stderr_tail(),
                    });
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let stderr_tail = inner.stderr_tail();
                    inner.kill();
                    return Err(SidecarError::Died {
                        detail: format!("the sidecar closed its pipe during `{op}`"),
                        stderr_tail,
                    });
                }
            };
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                inner.kill();
                return Err(SidecarError::Protocol {
                    detail: format!("a line was not JSON: {line}"),
                });
            };
            // A reply is the only line with `id`; everything else is an event.
            let Some(reply_id) = value.get("id") else {
                continue;
            };
            if reply_id.as_u64() != Some(id) {
                continue;
            }
            if value.get("ok").and_then(Value::as_bool) == Some(true) {
                let result = value.get("result").cloned().unwrap_or(Value::Null);
                return serde_json::from_value(result).map_err(|error| SidecarError::Protocol {
                    detail: format!("`{op}` returned a shape the client does not know: {error}"),
                });
            }
            let error = value.get("error").cloned().unwrap_or(Value::Null);
            let kind = error
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("SidecarError")
                .to_string();
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("no message")
                .to_string();
            return Err(SidecarError::Remote { kind, message });
        }
    }

    /// `separate`: write the vocal stem into `workdir` and report its facts.
    ///
    /// `seed` defaults to the sidecar's own (0, ADR-013); pass `Some(None)` for the
    /// old unseeded behaviour, which exists only for a side-by-side comparison.
    pub fn separate(
        &self,
        source: &Path,
        workdir: &Path,
        seed: Option<Option<i64>>,
    ) -> Result<Separated, SidecarError> {
        let mut args = serde_json::json!({
            "source": source,
            "workdir": workdir,
        });
        if let Some(seed) = seed {
            args["seed"] = serde_json::json!(seed);
        }
        self.call("separate", args, TIMEOUT_SEPARATE)
    }

    /// `detect_language`: the vote, its confidence and the windows behind it.
    ///
    /// `model_id` names the checkpoint (ADR-062) and is sent explicitly, like
    /// `transcribe`'s, so the child never silently substitutes its own default.
    pub fn detect_language(
        &self,
        stem: &Path,
        model_id: &str,
    ) -> Result<DetectLanguage, SidecarError> {
        self.call(
            "detect_language",
            serde_json::json!({"stem": stem, "model_id": model_id}),
            TIMEOUT_DETECT,
        )
    }

    /// `transcribe`: the words, in segment order.
    ///
    /// `model_id` names the checkpoint (ADR-062) and `separated` says whether the
    /// stem is a vocal track or the raw mix. Both are sent explicitly so the child
    /// never silently substitutes its own default.
    pub fn transcribe(
        &self,
        stem: &Path,
        language: Option<&str>,
        model_id: &str,
        separated: bool,
    ) -> Result<Transcribed, SidecarError> {
        self.call(
            "transcribe",
            serde_json::json!({
                "stem": stem,
                "language": language,
                "model_id": model_id,
                "separated": separated,
            }),
            TIMEOUT_TRANSCRIBE,
        )
    }

    /// `romaji`: the text op `align` calls for every word and every line.
    pub fn romaji(&self, text: &str) -> Result<String, SidecarError> {
        let reply: Romaji = self.call("romaji", serde_json::json!({"text": text}), TIMEOUT_TEXT)?;
        Ok(reply.romaji)
    }

    /// `needs_romaji`: whether a line carries Japanese at all.
    pub fn needs_romaji(&self, text: &str) -> Result<bool, SidecarError> {
        let reply: Value = self.call(
            "needs_romaji",
            serde_json::json!({"text": text}),
            TIMEOUT_TEXT,
        )?;
        reply
            .get("needs")
            .and_then(Value::as_bool)
            .ok_or_else(|| SidecarError::Protocol {
                detail: "`needs_romaji` did not return a boolean".to_string(),
            })
    }

    /// `ping`: alive, and cheap enough to use as a health probe.
    pub fn ping(&self) -> Result<(), SidecarError> {
        let _: Value = self.call("ping", serde_json::json!({}), TIMEOUT_TEXT)?;
        Ok(())
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        // Best effort: a leaked child would hold 5 GB of models.
        if let Ok(mut inner) = self.inner.lock() {
            inner.kill();
        }
    }
}

/// Run the one-shot probe and parse the `ready` object it prints.
///
/// Bounded by `ready_timeout`: a probe that hangs would otherwise hold the
/// settings read forever, and there is no pipe to close to stop it. The output is
/// tiny (one line), so reading it after the process exits cannot fill a pipe.
pub fn probe(config: &Config) -> Result<Ready, SidecarError> {
    let mut child = Command::new(&config.program)
        .args(&config.probe_args)
        .current_dir(&config.cwd)
        .envs(config.env.iter().map(|(key, value)| (key, value)))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| SidecarError::Unavailable {
            detail: format!(
                "could not run the settings probe ({} {} in {}): {error}",
                config.program.display(),
                config.probe_args.join(" "),
                config.cwd.display()
            ),
            stderr_tail: Vec::new(),
        })?;

    let deadline = Instant::now() + config.ready_timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                // 20 ms is well below a rotated drive's scheduling jitter and
                // costs one wake-up per probe; there is no `wait_timeout` in std.
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(SidecarError::Unavailable {
                    detail: format!(
                        "the settings probe did not finish within {}s",
                        config.ready_timeout.as_secs()
                    ),
                    stderr_tail: Vec::new(),
                });
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(SidecarError::Unavailable {
                    detail: format!("the settings probe could not be waited for: {error}"),
                    stderr_tail: Vec::new(),
                });
            }
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|error| SidecarError::Unavailable {
            detail: format!("the settings probe's output could not be read: {error}"),
            stderr_tail: Vec::new(),
        })?;
    let tail: Vec<String> = String::from_utf8_lossy(&output.stderr)
        .lines()
        .rev()
        .take(config.stderr_tail)
        .map(str::to_string)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if !output.status.success() {
        return Err(SidecarError::Unavailable {
            detail: format!("the settings probe exited {}", output.status),
            stderr_tail: tail,
        });
    }
    let text = String::from_utf8_lossy(&output.stdout);
    // The last parseable line, so a warning printed before the object does not
    // hide it.
    for line in text.lines().rev() {
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            return Ok(parse_ready(&value));
        }
    }
    Err(SidecarError::Protocol {
        detail: "the settings probe printed no JSON object".to_string(),
    })
}

/// Spawn the child as its own process group, with piped stdio.
fn spawn(config: &Config) -> Result<Child, String> {
    let mut command = Command::new(&config.program);
    command
        .args(&config.args)
        .current_dir(&config.cwd)
        .envs(config.env.iter().map(|(key, value)| (key, value)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Its own group, so `killpg` reaches ffmpeg too. Without this, `kill` on the
    // Python process leaves a decoder running and holding the audio file.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command.spawn().map_err(|error| {
        format!(
            "could not start the sidecar ({} {} in {}): {error}",
            config.program.display(),
            config.args.join(" "),
            config.cwd.display()
        )
    })
}

/// Forward every line from the child, then report why the pipe ended.
fn read_lines(stdout: ChildStdout, sink: std::sync::mpsc::Sender<FromChild>) {
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    loop {
        match reader.read_line(&mut line) {
            Ok(0) => {
                let _ = sink.send(FromChild::Failed(
                    "the sidecar exited and closed its pipe".to_string(),
                ));
                return;
            }
            Ok(_) => {
                let text = line.trim_end_matches(['\r', '\n']).to_string();
                line.clear();
                if text.is_empty() {
                    continue;
                }
                if sink.send(FromChild::Line(text)).is_err() {
                    return;
                }
            }
            Err(error) => {
                let _ = sink.send(FromChild::Failed(format!(
                    "reading from the sidecar failed: {error}"
                )));
                return;
            }
        }
    }
}

/// The `ready` event, which is not a `result` payload and so is parsed by hand.
fn parse_ready(value: &Value) -> Ready {
    let models_cached = value
        .get("models_cached")
        .and_then(Value::as_object)
        .map(|object| {
            object
                .iter()
                .map(|(name, cached)| (name.clone(), cached.as_bool()))
                .collect()
        })
        .unwrap_or_default();
    Ready {
        protocol: value.get("protocol").and_then(Value::as_u64).unwrap_or(0) as u32,
        python: value
            .get("python")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        device: value
            .get("device")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        models_cached,
        vram_gb: value.get("vram_gb").and_then(Value::as_f64),
        vram_free_gb: value.get("vram_free_gb").and_then(Value::as_f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A panic while the lock is held poisons the mutex, and `expect` on a poisoned
    /// one panics again — so one panicking thread would take the sidecar down for
    /// every later request, for the life of the process. The guard is recovered and
    /// the call carries on.
    #[test]
    fn a_poisoned_lock_is_recovered_rather_than_panicking_again() {
        // No program, so `ensure` refuses before spawning anything: the point is
        // that `call` reaches `ensure` at all instead of panicking on the guard.
        let sidecar = Sidecar::new(Config {
            program: PathBuf::from("/nonexistent/sidecar-python"),
            ..Config::default()
        });
        // Poison it the way a real panic would: hold the guard, then unwind.
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = sidecar.inner.lock().expect("a fresh lock");
            panic!("a thread died while holding the sidecar");
        }));
        assert!(poisoned.is_err(), "the helper must have poisoned the lock");

        // `call` reaches `ensure`, which with no program exits `Unavailable`; the
        // point is that it returns instead of panicking on the poisoned guard.
        let error = sidecar
            .call::<serde_json::Value>("ping", serde_json::json!({}), TIMEOUT_TEXT)
            .expect_err("a client with no program cannot call");
        assert!(
            matches!(error, SidecarError::Unavailable { .. }),
            "{error:?}"
        );
        // And the lock is usable afterwards, which it would not be after a second
        // panic inside `lock()`.
        let after = sidecar
            .call::<serde_json::Value>("ping", serde_json::json!({}), TIMEOUT_TEXT)
            .unwrap_err();
        assert!(matches!(after, SidecarError::Unavailable { .. }), "{after:?}");
    }

    /// The guest half of ADR-063: a total is not a fit, and absent is not zero.
    #[test]
    fn free_vram_parses_and_an_old_handshake_leaves_it_none() {
        let full = serde_json::json!({
            "protocol": 1,
            "python": "3.12",
            "device": "cuda",
            "models_cached": {},
            "vram_gb": 8.59,
            "vram_free_gb": 2.5,
        });
        let ready = parse_ready(&full);
        assert_eq!(ready.vram_gb, Some(8.59));
        assert_eq!(ready.vram_free_gb, Some(2.5));

        let old = serde_json::json!({
            "protocol": 1,
            "python": "3.12",
            "device": "cpu",
            "models_cached": {},
        });
        assert_eq!(parse_ready(&old).vram_free_gb, None, "absent is not zero");
        assert_eq!(parse_ready(&old).vram_gb, None);
    }
}
