//! The Rust half of the sidecar pipe: spawn it, keep it warm, frame requests.
//!
//! `rust/sidecar` owns the GPU work and, since ADR-019, `to_romaji`. This crate is
//! the only thing that talks to it. It is deliberately separate from `rust/app`:
//! `align` needs `to_romaji`, `jobs` needs all three GPU ops, and both want the
//! same spawn/warm/restart logic rather than two copies of it.
//!
//! The details that are not obvious, and why:
//!
//! * **One request in flight.** The sidecar refuses a concurrent request with
//!   `Busy` instead of queueing it, because `separate` writes a fixed `vocals.wav`
//!   into its workdir. The mutex is therefore part of the protocol contract, not
//!   tidiness.
//! * **Read the reply, not the events.** The child interleaves `ready`,
//!   `loading` and `heartbeat` events with replies; only a line carrying `id` is
//!   an answer to anything. Events are logged and skipped.
//! * **45 s of silence is death, not slowness.** The heartbeat ticks every 15 s
//!   *during* inference, so a gap that long means the process is wedged, and a
//!   wedged GPU call may already have written a stem — so the request fails and
//!   the child is killed rather than retried.
//! * **Kill the process group.** Demucs shells out to ffmpeg; killing only the
//!   Python process orphans a decoder that holds the audio file open.
//!
//! The types are plain `serde`, so a caller gets the sidecar's own field names
//! and the JSON stays the contract between the two languages.

#![forbid(unsafe_code)]

pub mod client;
pub mod ops;

pub use client::{Config, Ready, Sidecar, SidecarError, probe};
pub use ops::{
    DetectLanguage, LanguageWindow, Romaji, Separated, SungSpan, Transcribed, TranscribedWord,
};
