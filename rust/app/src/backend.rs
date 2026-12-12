//! The real [`Gpu`] and [`Text`]: the ML sidecar over its JSON-Lines pipe.
//!
//! `jobs-rs` deliberately knows nothing about the sidecar (see `engine.rs`): it
//! works against two traits so the engine can be tested without a GPU. This module
//! is the other half of that seam, and it is the only place in the port where a
//! song is actually processed.
//!
//! Two rules shape it:
//!
//! * **Lazy.** Nothing spawns until the first call. `--romaji` never touches this
//!   module's GPU methods, and a run that fails argument validation never spawns a
//!   child that would load 5 GB of models. `sidecar-client` already guarantees the
//!   lazy half; what this module adds is that it does not *call* it early.
//! * **`TypeName: message`.** Every error the sidecar raises crosses the pipe with
//!   its Python exception name (`SeparationError`, `DecodeError`), and the CLI
//!   prints the message verbatim. `SidecarError::to_port_string` already builds the
//!   form the port uses, so the mapping is a pass-through rather than a translation.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use jobs_rs::{Gpu, Model, Separator, SpokenWord, Text};
use lrc_rs::port::Line;
use sidecar_client::client::{Sidecar, SidecarError};
use sidecar_client::ops::{DetectLanguage, Transcribed};

/// The sidecar, seen as the two traits the engine reads.
///
/// One struct rather than two because a job uses both (`align` reads lyrics, then
/// transcribes, then romaji) and the sidecar serialises internally anyway. Keeping
/// them separate would mean two handles to one child and a rule about which may
/// spawn it.
pub struct SidecarBackend {
    sidecar: Sidecar,
}

impl SidecarBackend {
    pub fn new(sidecar: Sidecar) -> Self {
        Self { sidecar }
    }

    /// The default: the sidecar's own venv, spawned on first use.
    pub fn with_defaults() -> Self {
        Self::new(Sidecar::with_defaults())
    }

    /// Stop the child and reap it. Called on the way out so 5 GB of models do not
    /// outlive the CLI.
    pub fn stop(&self) {
        self.sidecar.stop();
    }

    /// One line naming the device the sidecar will use, for the startup log.
    ///
    /// The answer comes from the one-shot probe, not from a spawned child: the
    /// log is a read, and a read must not import torch or hold a CUDA context
    /// (ADR-065). If the probe cannot run, the line says so.
    pub fn device_line(&self) -> String {
        match self.sidecar.probe() {
            Ok(ready) => match ready.device.as_str() {
                "cuda" => format!("sidecar: cuda ({})", ready.python),
                other => format!("sidecar: {other} ({})", ready.python),
            },
            Err(_) => "sidecar: not reachable".to_string(),
        }
    }

    /// The probe's view of the machine, for the settings panel.
    ///
    /// Deliberately not the handshake: `detected()` pings, and a ping is what
    /// starts the 502 MB child (ADR-065). The probe answers the same facts in
    /// about 0.3 s and leaves the card as it found it.
    pub fn probed(&self) -> Option<sidecar_client::Ready> {
        self.sidecar.probe().ok()
    }

    /// The handshake the sidecar sent, or `None` when it did not answer.
    ///
    /// `setup` needs the distinction: "the sidecar said cpu" is a measurement, and
    /// "the sidecar is not installed" is not. Collapsing them would recommend from an
    /// assumption while printing it as a fact.
    ///
    /// This is the *daemon's* answer, and it spawns the child to get it: setup also
    /// needs `rocm`/`mps`, which the one-shot probe deliberately does not name
    /// (ADR-058, ADR-065). Setup stops the child it started.
    pub fn detected(&self) -> Option<sidecar_client::Ready> {
        if self.sidecar.ping().is_err() {
            return None;
        }
        self.sidecar.ready()
    }

    /// The `TypeName: message` form, for the engine's `JobError`.
    fn text(error: SidecarError) -> String {
        error.to_port_string()
    }
}

impl Gpu for SidecarBackend {
    /// `audio.decode`: the one WAV format, written to `target`.
    ///
    /// Local rather than in the sidecar. The decode path is `ffmpeg`, which is a
    /// process either way, and `audio-rs` already reproduces it byte for byte
    /// (13/13 adapter cases), so sending it over the pipe would add a round trip
    /// and a second implementation of the same command line.
    fn decode(&self, source: &Path, target: &Path) -> Result<PathBuf, String> {
        let name = source
            .file_name()
            .map(|part| part.to_string_lossy().into_owned())
            .unwrap_or_default();
        audio_rs::port::decode(&name, &source.to_string_lossy(), &target.to_string_lossy())
            .map(PathBuf::from)
            .map_err(|error| error.0)
    }

    fn detect_language(&self, stem: &Path, model_id: &str) -> Result<(String, f64), String> {
        let reply: DetectLanguage = self
            .sidecar
            .detect_language(stem, model_id)
            .map_err(Self::text)?;
        Ok((reply.language, reply.confidence))
    }

    /// `transcribe.transcribe`: the words, in order.
    ///
    /// The engine only reads the three fields it needs; `probability` is carried
    /// because a caller may want to weight on it later, and dropping it here would
    /// mean a second protocol field to add back.
    ///
    /// `model` is the job's checkpoint and `separated` its input's provenance. Both
    /// cross the pipe because they change the answer: `--model small` asks for a
    /// different checkpoint, and an unseparated run must skip the gap pass whose
    /// energy profile would read instruments as holes.
    fn transcribe(
        &self,
        stem: &Path,
        language: Option<&str>,
        model: &Model,
        separated: bool,
    ) -> Result<Vec<SpokenWord>, String> {
        let reply: Transcribed = self
            .sidecar
            .transcribe(stem, language, model.id(), separated)
            .map_err(Self::text)?;
        Ok(reply
            .words
            .into_iter()
            .map(|word| SpokenWord {
                text: word.text,
                start: word.start,
                end: word.end,
                probability: word.probability,
                segment: word.segment,
            })
            .collect())
    }

    /// The provider the sidecar reported, for ADR-058's `ep:` note.
    ///
    /// Reads the cached handshake rather than pinging: by the time a job is done the
    /// child has answered, and a ping here would be a round trip on the result path.
    /// A sidecar that never answered keeps the note silent instead of guessing.
    fn device(&self) -> Option<String> {
        self.sidecar
            .ready()
            .map(|ready| ready.device)
            .filter(|device| !device.is_empty())
    }
}

/// `transcribe.separate`: the vocal stem, written under `workdir`.
///
/// The reply carries the path the child wrote, which is the same path the engine
/// then caches, so the value is passed straight through rather than rebuilt.
impl Separator for SidecarBackend {
    fn separate(&self, wav: &Path, workdir: &Path) -> Result<PathBuf, String> {
        let reply = self
            .sidecar
            .separate(wav, workdir, None)
            .map_err(Self::text)?;
        Ok(PathBuf::from(reply.stem))
    }
}

impl Text for SidecarBackend {
    fn needs_romaji(&self, text: &str) -> Result<bool, String> {
        self.sidecar.needs_romaji(text).map_err(Self::text)
    }

    fn to_romaji(&self, text: &str) -> Result<String, String> {
        self.sidecar.romaji(text).map_err(Self::text)
    }

    /// `romaji.split_pairs`, with the source's default threshold.
    ///
    /// The wire carries a two-element list per pair, `[text, twin]`, because JSON has
    /// no tuple and the `null` twin is meaningful (it is "this line has none").
    fn split_pairs(&self, lines: &[String]) -> Result<Vec<(String, Option<String>)>, String> {
        let reply = self
            .sidecar
            .call::<SplitPairs>(
                "romaji_split",
                serde_json::json!({"lines": lines}),
                sidecar_client::client::TIMEOUT_TEXT,
            )
            .map_err(Self::text)?;
        Ok(reply
            .pairs
            .into_iter()
            .map(|pair| {
                let mut parts = pair.into_iter();
                // A `[text, twin]` pair; a short list is a protocol bug, and treating
                // the missing half as "no twin" is the reading that cannot invent text.
                let text = parts.next().flatten().unwrap_or_default();
                let twin = parts.next().flatten().filter(|text| !text.is_empty());
                (text, twin)
            })
            .collect())
    }

    /// `romaji.fill`: the sheet with a twin under every bare line.
    fn fill(&self, lines: &[(String, f64)], replace: bool) -> Result<Vec<(String, f64)>, String> {
        // `[text, stamp]` pairs: the child rebuilds tuples from them.
        let rows: Vec<[serde_json::Value; 2]> = lines
            .iter()
            .map(|(text, stamp)| [serde_json::json!(text), serde_json::json!(stamp)])
            .collect();
        let reply = self
            .sidecar
            .call::<Filled>(
                "romaji_fill",
                serde_json::json!({"lines": rows, "replace": replace}),
                sidecar_client::client::TIMEOUT_TEXT,
            )
            .map_err(Self::text)?;
        Ok(reply
            .lines
            .into_iter()
            .map(|pair| {
                let mut parts = pair.into_iter();
                let text = parts
                    .next()
                    .and_then(|value| value.as_str().map(str::to_string))
                    .unwrap_or_default();
                let stamp = parts.next().map(value_as_f64).unwrap_or(0.0);
                (text, stamp)
            })
            .collect())
    }

    /// `lrc.read`: the timed lines of a `.lrc`.
    fn read_lrc(&self, path: &Path) -> Result<Vec<Line>, String> {
        let bytes = read_with_pythons_errors(path)?;
        Ok(lrc_rs::port::read(&bytes))
    }

    /// `lyrics.parse_path`: the text lines of a lyric file.
    fn parse_lyrics(&self, path: &Path) -> Result<Vec<String>, String> {
        let bytes = read_with_pythons_errors(path)?;
        Ok(lyrics_rs::port::parse_bytes(&bytes))
    }
}

/// The replies the client has no named type for: `split_pairs` and `fill`.
///
/// Two-element lists rather than objects, because the child writes them from Python
/// tuples and a list keeps the order explicit on both sides.
#[derive(serde::Deserialize)]
struct SplitPairs {
    pairs: Vec<Vec<Option<String>>>,
}

#[derive(serde::Deserialize)]
struct Filled {
    lines: Vec<Vec<serde_json::Value>>,
}

/// A JSON stamp back to `f64`.
///
/// The child echoes what Rust sent, so this is `f64` in practice; a JSON integer is
/// accepted too because `0` and `1` are what a hand-written test case would use.
fn value_as_f64(value: serde_json::Value) -> f64 {
    match value {
        serde_json::Value::Number(number) => number.as_f64().unwrap_or(0.0),
        serde_json::Value::String(text) => text.parse().unwrap_or(0.0),
        _ => 0.0,
    }
}

/// Read a file the way `pathlib.Path.read_bytes()` fails, so a missing or directory
/// path reaches the CLI as the message the original prints.
///
/// `lrc-rs::port::read` takes bytes rather than a path on purpose (the boundary
/// reproduces `FileNotFoundError`/`IsADirectoryError` itself); this is that same
/// pair of messages for the engine's side of the seam, where the path came from the
/// user's arguments in the first place.
fn read_with_pythons_errors(path: &Path) -> Result<Vec<u8>, String> {
    match std::fs::metadata(path) {
        Err(error) => {
            if error.kind() == std::io::ErrorKind::NotFound {
                // `FileNotFoundError: [Errno 2] No such file or directory: '<path>'`
                Err(format!(
                    "FileNotFoundError: [Errno 2] No such file or directory: '{}'",
                    path.display()
                ))
            } else {
                Err(format!("OSError: {error}"))
            }
        }
        Ok(meta) if meta.is_dir() => Err(format!(
            "IsADirectoryError: [Errno 21] Is a directory: '{}'",
            path.display()
        )),
        Ok(_) => std::fs::read(path).map_err(|error| format!("OSError: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CLI checks `is_file()` before it ever calls the engine, so these messages
    /// are the internals' contract rather than the usual path. They still have to be
    /// Python's wording, because a future caller might not pre-check.
    #[test]
    fn reading_a_missing_file_fails_the_way_python_does() {
        let error = read_with_pythons_errors(Path::new("/nonexistent/song.lrc"))
            .expect_err("a missing file");
        assert!(error.starts_with("FileNotFoundError: [Errno 2]"), "{error}");
        assert!(error.contains("/nonexistent/song.lrc"), "{error}");
    }

    #[test]
    fn reading_a_directory_fails_the_way_python_does() {
        let dir = std::env::temp_dir().join(format!("stt2lrc-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch");
        let error = read_with_pythons_errors(&dir).expect_err("a directory");
        assert!(
            error.starts_with("IsADirectoryError: [Errno 21]"),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A stamp has to survive the round trip exactly, because it is written into the
    /// `.lrc` as centiseconds and a lost bit shows up as a moved line.
    #[test]
    fn stamps_round_trip_through_json() {
        assert_eq!(value_as_f64(serde_json::json!(1.25)), 1.25);
        assert_eq!(value_as_f64(serde_json::json!(0)), 0.0);
        assert_eq!(value_as_f64(serde_json::json!("2.5")), 2.5);
        // A non-number is a protocol bug, but reporting zero beats panicking in a
        // place the user cannot act on.
        assert_eq!(value_as_f64(serde_json::Value::Null), 0.0);
    }
}
