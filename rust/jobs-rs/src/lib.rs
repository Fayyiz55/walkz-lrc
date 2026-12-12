//! The engine: one song, one queue, three modes.
//!
//! Port of `src/stt2lrc/jobs.py`. Two modes share the pipeline and differ only in
//! where the text comes from — `transcribe` listens and writes the lines, `align`
//! takes the user's lyric file and gives it timings — and a third, `romaji`, is
//! pure text and must never touch the GPU.
//!
//! # Why this crate is a plain library
//!
//! Its observable behaviour is a `.lrc` file, a set of rows and a stream of
//! progress lines, not a value a test can compare, so its gate is the app replay
//! (`rust/app-cases/replay.sh`) rather than a `check_rust.py` adapter. It has no
//! `#[pymodule]` for the same reason, which also keeps it out of the two-
//! `PyInit__native` problem.
//!
//! # What carries over from the original, and why
//!
//! * **One worker.** Serialising is not a style choice: Demucs and `large-v3`
//!   together exceed this machine's 8 GB of VRAM class, and the workdir holds a
//!   single `vocals.wav`. Concurrency would corrupt the stem as well as thrash.
//! * **The stage ladder is user-visible.** `queued`/`decoding`/.../`done` and their
//!   percentages reach stderr and the HTTP status body, so [`Stage`]'s order and
//!   numbers are part of the contract, not an implementation detail.
//! * **Romaji branches before any audio.** `_process` returns early for
//!   [`Mode::Romaji`], and that is why the mode works with no GPU present.
//! * **The cache key is a digest, not a path.** First 1 MB plus the byte size, so a
//!   moved file still hits and an edited one does not.
//!
//! Everything expensive is behind a trait ([`Gpu`]) so the engine can be exercised
//! without a GPU and without the sidecar.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use align_rs::port::Sound;
use lrc_rs::port::Line;

/// The mode a job runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Transcribe,
    Align,
    /// Fill missing romaji into a lyric file that already has timestamps.
    Romaji,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Align => "align",
            Self::Romaji => "romaji",
        }
    }

    /// The three values the CLI and the API accept.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "transcribe" => Some(Self::Transcribe),
            "align" => Some(Self::Align),
            "romaji" => Some(Self::Romaji),
            _ => None,
        }
    }
}

/// Which Whisper checkpoint a transcribe job runs, and at what precision.
///
/// ADR-062: `large_v3` is the default and stays pinned; `small` is the measured
/// fast mode for a machine with no card. `medium` is accepted because the flag
/// should not lie about what exists, but it measured slower than `large_v3` on CPU
/// and nothing recommends it. The compute type travels with the size because the
/// two choices are made together — `int8` is what makes a checkpoint fit in a
/// laptop's memory, and it is wrong on CUDA, which has the room for fp16.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Model {
    #[default]
    LargeV3,
    Medium,
    Small,
}

impl Model {
    /// The `model_id` the sidecar's `transcribe` op expects. `large-v3` is the
    /// string `MODEL_ID` in `ops.py`; the others are checkpoints of the same family.
    pub fn id(&self) -> &'static str {
        match self {
            Self::LargeV3 => "Systran/faster-whisper-large-v3",
            Self::Medium => "Systran/faster-whisper-medium",
            Self::Small => "Systran/faster-whisper-small",
        }
    }

    /// The short name: the flag's spelling, and what the config file stores.
    ///
    /// Deliberately not derived from [`id`](Self::id) — the checkpoint id is a Hub
    /// repo and the short name is a word people type, and `store`/`parse` must agree
    /// on the same one or `setup` writes a file the resolver cannot read.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LargeV3 => "large-v3",
            Self::Medium => "medium",
            Self::Small => "small",
        }
    }

    /// The key this checkpoint's weights are filed under in the ready handshake's
    /// `models_cached`.
    ///
    /// `asr` is the pinned default and keeps its original bare name, because that
    /// predates the fast modes and a client that only knows `asr` must still read
    /// the truth. The others are spelled as the sidecar spells them.
    pub fn cache_key(&self) -> &'static str {
        match self {
            Self::LargeV3 => "asr",
            Self::Medium => "asr-medium",
            Self::Small => "asr-small",
        }
    }

    /// The note a non-default checkpoint adds, because the note is the only place a
    /// reader learns the result was produced by something other than the pinned
    /// model without measuring it.
    ///
    /// `small` also measured faster, so its note says so. `medium` measured *slower*
    /// than `large-v3` (ADR-062) and must not claim otherwise; it says which
    /// checkpoint ran and leaves the speed out, rather than staying silent. This was
    /// a review miss caught by the measurement: the first version labelled every
    /// non-default model "fast mode".
    pub fn note(&self) -> Option<&'static str> {
        match self {
            Self::LargeV3 => None,
            Self::Small => Some("fast mode: smaller model, rougher lines"),
            Self::Medium => Some("model: medium; measured slower than large-v3 on CPU"),
        }
    }

    /// The names the flag, the environment variable and the config file accept.
    /// `large` is the short spelling people type; `large-v3` is the checkpoint's.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim() {
            "large-v3" | "large" => Some(Self::LargeV3),
            "medium" => Some(Self::Medium),
            "small" => Some(Self::Small),
            _ => None,
        }
    }
}

/// The stage ladder, in the order a job climbs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Queued,
    /// Asking LRCLIB for published lyrics before the GPU is spent (ADR-044).
    Lookup,
    Decoding,
    Separating,
    Detecting,
    Transcribing,
    Aligning,
    Building,
    Done,
    Failed,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Lookup => "lookup",
            Self::Decoding => "decoding",
            Self::Separating => "separating",
            Self::Detecting => "detecting",
            Self::Transcribing => "transcribing",
            Self::Aligning => "aligning",
            Self::Building => "building",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    /// The percentage the UI and the progress line show.
    ///
    /// `FAILED` has no entry in the source's table and so reports 0. `LOOKUP` has
    /// no entry either: it is this port's own stage, a few seconds in front of
    /// `DECODING`'s 6%.
    pub fn progress(self) -> u32 {
        match self {
            Self::Queued => 0,
            Self::Lookup => 3,
            Self::Decoding => 6,
            Self::Separating => 14,
            Self::Detecting => 52,
            Self::Transcribing => 58,
            Self::Aligning => 82,
            Self::Building => 92,
            Self::Done => 100,
            Self::Failed => 0,
        }
    }

    /// Whether the rows are final: the UI stops accepting edits here.
    pub fn is_locked(self) -> bool {
        matches!(self, Self::Building | Self::Done)
    }

    /// Whether an edit may land on this job's rows.
    ///
    /// Only `done`. Not merely "locked": `building` is locked too, but there the
    /// worker has published the stage and is about to assign `rows` and `output`,
    /// so an edit accepted in that window would be overwritten with no sign it was
    /// ever taken. `failed` has no rows to edit and no output to recompose.
    pub fn accepts_edits(self) -> bool {
        matches!(self, Self::Done)
    }

    pub fn is_finished(self) -> bool {
        matches!(self, Self::Done | Self::Failed)
    }
}

/// A failure worth showing the user verbatim.
#[derive(Clone, Debug, PartialEq)]
pub struct JobError(pub String);

/// Why an edit was refused, when the caller has to answer differently for each.
///
/// Only `set_rows` needs this so far: a job whose rows are not final is a 409 —
/// the reader asked about the wrong moment — while an unknown job or a sheet
/// emptied to nothing is the request's own fault and stays a 400.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The request itself is wrong: unknown job, nothing left to export.
    Refused,
    /// The rows are not the reader's to change yet, or any more.
    Locked,
}

/// A refusal that says which kind it was.
#[derive(Clone, Debug, PartialEq)]
pub struct EditError {
    pub kind: ErrorKind,
    pub message: JobError,
}

impl EditError {
    pub fn refused(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Refused,
            message: JobError(message.into()),
        }
    }

    pub fn locked(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Locked,
            message: JobError(message.into()),
        }
    }
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message.0)
    }
}

impl std::error::Error for EditError {}

impl From<JobError> for EditError {
    fn from(error: JobError) -> Self {
        Self::refused(error.0)
    }
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JobError {}

impl From<String> for JobError {
    fn from(text: String) -> Self {
        // The port's `TypeName: message` form carries the type through; a plain
        // string is the message alone.
        Self(text)
    }
}

/// One job's state. Field for field with the original's dataclass.
#[derive(Clone, Debug)]
pub struct Job {
    /// The song. `None` in romaji mode, which reads a lyric file and no audio.
    pub source: Option<PathBuf>,
    pub mode: Mode,
    pub lyrics_path: Option<PathBuf>,
    /// Forced language, or `None` for detection.
    pub language: Option<String>,
    pub title: String,
    /// Romaji mode only: rewrite twins the file already has instead of keeping them.
    pub replace_romaji: bool,
    /// Transcribe only: put a romaji line under each Japanese line.
    ///
    /// `false` leaves the Japanese alone, for a sheet going to a reader that does not
    /// want the romanisation. The other two modes are unaffected: align keeps the
    /// twins the user's own file has, and romaji mode exists to add them.
    pub with_romaji: bool,
    /// Which Whisper checkpoint this job runs (ADR-062). A per-job input, not a
    /// backend setting, so the queue can mix sizes.
    pub model: Model,
    /// `false` when the job runs on the decoded song instead of a vocal stem.
    ///
    /// `--no-separate` on a machine with no card: Demucs is the expensive stage and
    /// the one Whisper does not need. False also tells the transcribe op to skip the
    /// gap pass, so the field reaches the sidecar rather than staying in the engine.
    pub separated: bool,
    pub id: String,
    pub stage: Stage,
    pub error: String,
    pub note: String,
    pub detected_language: String,
    pub language_probability: f64,
    pub rows: Vec<Line>,
    pub output: String,
    pub started: Instant,
    pub finished: Option<Instant>,
    pub warnings: Vec<String>,
}

impl Job {
    /// A job in `queued` with a fresh 12-hex id.
    pub fn new(mode: Mode) -> Self {
        Self {
            source: None,
            mode,
            lyrics_path: None,
            language: None,
            title: String::new(),
            replace_romaji: false,
            with_romaji: true,
            model: Model::default(),
            separated: true,
            id: new_id(),
            stage: Stage::Queued,
            error: String::new(),
            note: String::new(),
            detected_language: String::new(),
            language_probability: 0.0,
            rows: Vec::new(),
            output: String::new(),
            started: Instant::now(),
            finished: None,
            warnings: Vec::new(),
        }
    }

    /// The `.lrc` filename to offer for download, taken from the song's name.
    ///
    /// Romaji mode has no song, so it names the file after the lyric file it was
    /// given — `1-01 Cat and Lily.lrc` in, the same name out.
    ///
    /// The source's expression is
    /// `(self.title or (self.source or self.lyrics_path or Path("lyrics")).stem).strip()`,
    /// and the two subtleties are both load-bearing. `.stem` applies only to the
    /// *path* half, and `.strip()` applies only at the very end — so a title of
    /// `"   "` is truthy, survives the `or`, and then strips to an empty stem,
    /// which exports `.lrc` rather than falling back to the song's name. And a song
    /// named `" song .mp3"` exports `song.lrc`, not ` song .lrc`.
    ///
    /// `Path::file_stem` returns `None` for a path ending in `..` where Python's
    /// `.stem` is `".."`, so that case is spelled out in [`py_stem`].
    pub fn export_name(&self) -> String {
        let stem = if !self.title.is_empty() {
            self.title.clone()
        } else {
            let path = self
                .source
                .as_deref()
                .or(self.lyrics_path.as_deref())
                .unwrap_or(Path::new("lyrics"));
            py_stem(path)
        };
        format!("{}.lrc", py_strip(&stem))
    }

    /// `title or (source or lyrics_path or Path("lyrics")).name` — the display name.
    pub fn display_title(&self) -> String {
        if !self.title.is_empty() {
            return self.title.clone();
        }
        let path = self
            .source
            .as_deref()
            .or(self.lyrics_path.as_deref())
            .unwrap_or(Path::new("lyrics"));
        py_name(path)
    }

    pub fn progress(&self) -> u32 {
        self.stage.progress()
    }

    /// The JSON body the API returns and `--json` prints.
    pub fn as_dict(&self, with_rows: bool) -> serde_json::Value {
        let mut payload = serde_json::json!({
            "id": self.id,
            "title": self.display_title(),
            "filename": self.export_name(),
            "mode": self.mode.as_str(),
            "stage": self.stage.as_str(),
            "progress": self.progress(),
            "error": self.error,
            "note": self.note,
            "language": self.detected_language,
            "language_probability": round(self.language_probability, 3),
            "warnings": self.warnings,
            "row_count": self.rows.len(),
            "locked": self.stage.is_locked(),
            // Romaji mode reads a lyric file and has no song to play, so the UI
            // hides the transport instead of offering an empty player.
            "plays_audio": matches!(self.mode, Mode::Transcribe | Mode::Align),
            "elapsed": round(self.elapsed_seconds(), 1),
        });
        if with_rows {
            let rows: Vec<serde_json::Value> = self
                .rows
                .iter()
                .map(|row| {
                    let mut item = serde_json::json!({
                        "start": round(row.time, 2),
                        "text": row.text,
                    });
                    if row.loose {
                        item["loose"] = serde_json::Value::Bool(true);
                    }
                    item
                })
                .collect();
            payload["rows"] = serde_json::Value::Array(rows);
        }
        payload
    }

    /// `(finished or monotonic()) - started`, in seconds.
    fn elapsed_seconds(&self) -> f64 {
        match self.finished {
            Some(finished) => finished.duration_since(self.started).as_secs_f64(),
            None => self.started.elapsed().as_secs_f64(),
        }
    }
}

/// `Path.name`.
///
/// Public because the CLI prints these names and a Python-compatibility helper is
/// worth being able to check on its own, the way [`round`] is.
///
/// Python's `PurePath` normalises before it answers: `.` components vanish, runs of
/// `/` collapse, and the root alone has an empty name. `..` is *not* resolved — it
/// is a real name — which is the case `Path::file_name` gets wrong by returning
/// `None`. A path whose every component normalises away (`.`, `/`, ``) has no name.
pub fn py_name(path: &Path) -> String {
    let text = path.to_string_lossy();
    let mut parts: Vec<&str> = Vec::new();
    for part in text.split('/') {
        // Empty parts are the repeated or trailing separators; `.` is dropped
        // because a `..` cannot cancel it (they are the same directory).
        if part.is_empty() || part == "." {
            continue;
        }
        parts.push(part);
    }
    parts
        .last()
        .map(|part| (*part).to_string())
        .unwrap_or_default()
}

/// Python's `str.isspace()`, and so what `.strip()` removes.
///
/// Not `char::is_whitespace`: Python counts `\x1c`–`\x1f` (the file/group/record/
/// unit separators) and `\x85` (NEL) as whitespace, and does *not* count `\u{200b}`
/// (zero-width space). Getting this wrong shows up as a filename that keeps a
/// trailing separator the original would have dropped.
fn is_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{09}'..='\u{0d}'
            | '\u{1c}'..='\u{1f}'
            | '\u{20}'
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Python's `str.strip()` with no argument.
///
/// Public for the same reason as [`py_name`]: the API strips an upload's title with
/// it, and a Python-compatibility helper is worth being able to check on its own.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// `Path.suffix`: `.gz` for `a.tar.gz`, `""` for `a` and for a trailing dot.
///
/// The rule is the same one [`py_stem`] splits on — `suffix = name[i:]` when
/// `0 < i < len(name) - 1` — so a leading dot is part of the name (`.lrc` has no
/// suffix) and a trailing dot starts nothing (`a.b.` is its own stem). Both the API
/// and the CLI decide what to do with a file by this, so it lives here rather than
/// twice.
pub fn py_suffix(path: &Path) -> String {
    let name = py_name(path);
    match name.rfind('.') {
        Some(index) if index > 0 && index + 1 < name.len() => name[index..].to_string(),
        _ => String::new(),
    }
}

/// `Path.stem`: the name with its last suffix removed.
///
/// Public for the same reason as [`py_name`].
///
/// Python's rule is `suffix = name[i:] if 0 < i < len(name) - 1 else ''` where `i`
/// is the index of the last dot, which is not `rfind('.')` on its own:
///
/// * a leading dot is part of the name, so `.lrc` and `.b` have no suffix;
/// * a **trailing** dot is not the start of a suffix either, so `x..` and `a.b.`
///   are their own stems rather than `x.` and `a.b`;
/// * `..` is a name, not a dotted suffix, and `Path::file_stem` returns `None` for
///   it, which is why this is spelled out rather than delegated.
///
/// Dots are ASCII, so a byte index is a char boundary and the length comparison
/// works in bytes: `i + 1 < name.len()` says "there is at least one byte after the
/// dot", which is exactly "the dot is not the final character".
pub fn py_stem(path: &Path) -> String {
    let name = py_name(path);
    match name.rfind('.') {
        Some(index) if index > 0 && index + 1 < name.len() => name[..index].to_string(),
        _ => name,
    }
}

/// Python's `round(x, digits)`, which is half-to-even on the true binary value.
///
/// Rust's `{:.N}` formatter rounds the same way, so the format-and-reparse is the
/// whole implementation rather than a second approximation.
pub fn round(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.digits$}").parse::<f64>().unwrap_or(value)
}

/// An opaque 12-hex-character job id.
pub fn new_id() -> String {
    digest_bytes(&random_bytes(16))[..12].to_string()
}

/// 16 bytes from the OS. Falls back to the clock rather than panicking: an id only
/// has to be unlikely to collide.
fn random_bytes(count: usize) -> Vec<u8> {
    use std::io::Read;
    let mut buffer = vec![0u8; count];
    if let Ok(mut handle) = std::fs::File::open("/dev/urandom")
        && handle.read_exact(&mut buffer).is_ok()
    {
        return buffer;
    }
    let seed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = seed | 1;
    for slot in buffer.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *slot = (state & 0xff) as u8;
    }
    buffer
}

/// The digest the cache key is made from: first 1 MB plus the byte size.
///
/// Port of `_digest` (`src/stt2lrc/jobs.py:419`). A path is not the key, so a moved
/// file still hits the cache and an edited one does not.
pub fn digest(path: &Path) -> Result<String, JobError> {
    use sha2::Digest;
    use std::io::Read;
    let mut hasher = sha2::Sha256::new();
    let mut file = std::fs::File::open(path)
        .map_err(|error| JobError(format!("could not read {}: {error}", path.display())))?;
    let mut head = vec![0u8; 1_000_000];
    let mut filled = 0usize;
    loop {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(count) => {
                filled += count;
                if filled == head.len() {
                    break;
                }
            }
            Err(error) => {
                return Err(JobError(format!(
                    "could not read {}: {error}",
                    path.display()
                )));
            }
        }
    }
    head.truncate(filled);
    hasher.update(&head);
    let size = std::fs::metadata(path)
        .map_err(|error| JobError(format!("could not stat {}: {error}", path.display())))?
        .len();
    hasher.update(size.to_string().as_bytes());
    Ok(hex(&hasher.finalize()))
}

fn digest_bytes(bytes: &[u8]) -> String {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

/// Lowercase hex, as Python's `hashlib.hexdigest()` writes it.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from_digit((byte >> 4) as u32, 16).unwrap_or('0'));
        out.push(char::from_digit((byte & 0xf) as u32, 16).unwrap_or('0'));
    }
    out
}

/// `STT2LRC_LEAD_IN`, defaulting to `-0.2`.
///
/// Whisper's word starts lead the sung onset by roughly 200 ms, so a negative lead
/// corrects it rather than pushing every line early.
pub fn lead_in() -> f64 {
    std::env::var("STT2LRC_LEAD_IN")
        .ok()
        .and_then(|text| text.parse::<f64>().ok())
        .unwrap_or(-0.2)
}

/// `STT2LRC_DURATION_LEAD`, defaulting to `0.5` — the Python service's value.
///
/// One constant `lead_in` cannot correct an error that grows with the syllable being
/// sung. This adds that fraction of the line's own first word, which is what lands the
/// line on the vowel (ADR-041).
pub fn duration_lead() -> f64 {
    std::env::var("STT2LRC_DURATION_LEAD")
        .ok()
        .and_then(|text| text.parse::<f64>().ok())
        .unwrap_or(0.5)
}

/// The share of letters that are ASCII, for the "this is not Japanese" warning.
pub fn latin_ratio(text: &str) -> f64 {
    let mut letters = 0usize;
    let mut ascii = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            letters += 1;
            if ch.is_ascii() {
                ascii += 1;
            }
        }
    }
    if letters == 0 {
        return 0.0;
    }
    ascii as f64 / letters as f64
}

/// `json.dumps(job.as_dict(), ensure_ascii=False, indent=2)`, which is what `dump`
/// and `--keep-rows` write.
pub fn dump(job: &Job) -> String {
    serde_json::to_string_pretty(&job.as_dict(true)).unwrap_or_else(|_| "{}".to_string())
}

pub mod engine;
pub mod lyrics;
pub mod registry;

/// The GPU half of the pipeline, as the engine needs it.
///
/// A trait rather than direct sidecar calls so the engine can be exercised without
/// a GPU: the tests drive it with canned stems and transcripts, and the front door
/// points it at `sidecar-client`.
pub trait Gpu: Send + Sync {
    /// `audio.decode`: to the one WAV format, returning the path written.
    fn decode(&self, source: &Path, target: &Path) -> Result<PathBuf, String>;
    /// `transcribe.detect_language`: the vote and its confidence.
    ///
    /// `model_id` travels per call for the same reason as
    /// [`transcribe`](Self::transcribe): it is a property of the *job*. Detection
    /// used to call the sidecar with no checkpoint and the sidecar fell back to
    /// its own `MODEL_ID` (`large-v3`), so a CPU box that caches only `small` —
    /// and runs with `HF_HUB_OFFLINE=1` — raised `LocalEntryNotFoundError` at
    /// stage `detecting` and never transcribed.
    fn detect_language(&self, stem: &Path, model_id: &str) -> Result<(String, f64), String>;
    /// `transcribe.transcribe`: the words, in order.
    ///
    /// `model` and `separated` travel per call rather than living on the backend,
    /// because both are properties of the *job*: two songs queued back to back can
    /// ask for different checkpoints. `separated` is false when there was no vocal
    /// stem, and the gap pass must then be skipped — its energy profile reads the
    /// raw mix, where an instrument is indistinguishable from a hole.
    fn transcribe(
        &self,
        stem: &Path,
        language: Option<&str>,
        model: &Model,
        separated: bool,
    ) -> Result<Vec<SpokenWord>, String>;

    /// The provider this backend actually chose, for the job note (ADR-058).
    ///
    /// A default of `None` is deliberate: a test double has no provider, and making
    /// every one of them answer would be fifteen stubs for a line of text. Only the
    /// real backend knows, and only a real run needs to say `ep: cpu`.
    fn device(&self) -> Option<String> {
        None
    }
}

/// The separator, apart from [`Gpu`] on purpose (ADR-060).
///
/// Its runtime is about to change independently of the ASR — ONNX Runtime's
/// providers instead of torch's device — and align and romaji modes never separate
/// at all. Bundling it would make every test double answer a question it does not
/// have, and would tie the ASR choice to the separator's.
pub trait Separator: Send + Sync {
    /// `transcribe.separate`: the vocal stem, written under `workdir`.
    fn separate(&self, wav: &Path, workdir: &Path) -> Result<PathBuf, String>;
}

/// One transcribed word. The engine's own type, so `Gpu` carries no pyo3 or sidecar
/// dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
    /// The model segment the word came from; `lines` breaks a line where it changes.
    pub segment: i64,
}

/// The text half: `romaji` and the lrc read/write the romaji mode needs.
///
/// Separate from [`Gpu`] because romaji mode must work with no GPU at all — in the
/// port it is the sidecar's text ops, and a caller that only sets romaji should not
/// have to provide a separator.
pub trait Text: Send + Sync {
    fn needs_romaji(&self, text: &str) -> Result<bool, String>;
    fn to_romaji(&self, text: &str) -> Result<String, String>;
    /// `split_pairs`, with the source's default threshold.
    fn split_pairs(&self, lines: &[String]) -> Result<Vec<(String, Option<String>)>, String>;
    /// `fill`, with `replace` deciding what happens to a twin already present.
    fn fill(&self, lines: &[(String, f64)], replace: bool) -> Result<Vec<(String, f64)>, String>;
    /// `lrc.read`: the lines of a `.lrc`.
    fn read_lrc(&self, path: &Path) -> Result<Vec<Line>, String>;
    /// `lyrics.parse_path`.
    fn parse_lyrics(&self, path: &Path) -> Result<Vec<String>, String>;
}

/// `transcribe.CONFIDENCE_GATE`: below this the detected language is not trusted and
/// Japanese is assumed.
pub const CONFIDENCE_GATE: f64 = 0.8;

/// The cache is pruned to this many bytes, as `cache_cap_gb * 1e9`.
pub const DEFAULT_CACHE_CAP_GB: f64 = 5.0;

/// A stem smaller than this is not a stem; the source uses 2048 bytes.
pub const MIN_STEM_BYTES: u64 = 2048;

/// How long `wait` blocks before giving up.
pub const WAIT_TIMEOUT: Duration = Duration::from_secs(900);

impl std::fmt::Debug for dyn Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<Text>")
    }
}

impl std::fmt::Debug for dyn Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<Gpu>")
    }
}

/// `Sound` over a [`Text`], so `align` can reach romaji without knowing where it
/// comes from (ADR-019).
pub struct TextSound<'a, T: Text + ?Sized>(pub &'a T);

impl<T: Text + ?Sized> Sound for TextSound<'_, T> {
    fn romaji(&self, text: &str) -> Result<String, String> {
        self.0.to_romaji(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stage_ladder_reports_the_recorded_percentages() {
        assert_eq!(Stage::Queued.progress(), 0);
        assert_eq!(Stage::Lookup.progress(), 3);
        assert_eq!(Stage::Decoding.progress(), 6);
        assert_eq!(Stage::Separating.progress(), 14);
        assert_eq!(Stage::Detecting.progress(), 52);
        assert_eq!(Stage::Transcribing.progress(), 58);
        assert_eq!(Stage::Aligning.progress(), 82);
        assert_eq!(Stage::Building.progress(), 92);
        assert_eq!(Stage::Done.progress(), 100);
        // `FAILED` is not in the source's table, so it reports zero rather than 100.
        assert_eq!(Stage::Failed.progress(), 0);
    }

    /// The ladder is ordered, and `Done`/`Failed` are both finished but not locked
    /// in the same way. `wait` relies on `is_finished`.
    #[test]
    fn done_and_failed_are_finished_but_only_building_and_done_are_locked() {
        assert!(Stage::Done.is_finished());
        assert!(Stage::Failed.is_finished());
        assert!(!Stage::Building.is_finished());
        assert!(Stage::Building.is_locked());
        assert!(Stage::Done.is_locked());
        assert!(!Stage::Aligning.is_locked());
        assert!(Stage::Queued < Stage::Done);
    }

    #[test]
    fn modes_round_trip_through_their_names() {
        for mode in [Mode::Transcribe, Mode::Align, Mode::Romaji] {
            assert_eq!(Mode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(Mode::parse("Transcribe"), None);
        assert_eq!(Mode::parse(""), None);
    }

    /// `export_name` prefers the title, then the song, then the lyric file, then the
    /// literal `lyrics`. The romaji mode has no song, which is the case that matters.
    #[test]
    fn the_export_name_follows_the_title_then_the_source_then_the_lyrics() {
        let mut job = Job::new(Mode::Romaji);
        assert_eq!(job.export_name(), "lyrics.lrc");
        job.lyrics_path = Some(PathBuf::from("/a/1-01 Cat and Lily.lrc"));
        assert_eq!(job.export_name(), "1-01 Cat and Lily.lrc");
        job.source = Some(PathBuf::from("/a/song.mp3"));
        assert_eq!(job.export_name(), "song.lrc");
        job.title = "My Title".to_string();
        assert_eq!(job.export_name(), "My Title.lrc");
        // A title with surrounding space is stripped, but the strip is on the *whole*
        // chain, so a title of only spaces is truthy, survives the `or`, and then
        // strips to an empty stem: the export is `.lrc`, not the song's name.
        job.title = "  Song  ".to_string();
        assert_eq!(job.export_name(), "Song.lrc");
        job.title = "   ".to_string();
        assert_eq!(job.export_name(), ".lrc");
        job.title = "\t".to_string();
        assert_eq!(job.export_name(), ".lrc");
    }

    /// The song's stem is stripped too, so a name like `" song .mp3"` exports
    /// `song.lrc` rather than ` song .lrc`.
    #[test]
    fn the_stem_of_the_source_is_stripped_at_both_ends() {
        let mut job = Job::new(Mode::Transcribe);
        job.source = Some(PathBuf::from("/a/ song .mp3"));
        assert_eq!(job.export_name(), "song.lrc");
        // The display title is *not* stripped: it is `name`, not `stem`.
        assert_eq!(job.display_title(), " song .mp3");
    }

    /// `Path.stem` keeps `..` and treats a leading dot as part of the name.
    #[test]
    fn stems_and_names_follow_python_not_rust() {
        assert_eq!(py_stem(Path::new("/a/b/song.mp3")), "song");
        assert_eq!(py_stem(Path::new("/a/b/song")), "song");
        assert_eq!(py_stem(Path::new("/a/b/.lrc")), ".lrc");
        assert_eq!(py_stem(Path::new("/a/b/..")), "..");
        assert_eq!(py_stem(Path::new("/a/b/a.tar.gz")), "a.tar");
        // A name whose only dots are leading has no suffix, and so no stem either.
        assert_eq!(py_stem(Path::new("/a/x..")), "x..");
        assert_eq!(py_stem(Path::new("/a/a.b.")), "a.b.");
        assert_eq!(py_stem(Path::new("/a/.b")), ".b");

        assert_eq!(py_name(Path::new("/a/b/..")), "..");
        assert_eq!(py_name(Path::new("/")), "");
        assert_eq!(py_name(Path::new("")), "");
        assert_eq!(py_name(Path::new(".")), "");
        // Python normalises `a/.` to `a` and drops repeated separators, so `.name`
        // is the same for all three spellings.
        assert_eq!(py_name(Path::new("/a/./")), "a");
        assert_eq!(py_name(Path::new("/a/.")), "a");
        assert_eq!(py_name(Path::new("//a//b")), "b");
        assert_eq!(py_name(Path::new("/a//")), "a");
        assert_eq!(py_name(Path::new("song.mp3")), "song.mp3");
    }

    /// Python's whitespace set is not Rust's: the ASCII separators and NEL are
    /// spaces, and the zero-width space and BOM are not.
    #[test]
    fn strip_matches_pythons_whitespace_set() {
        assert_eq!(py_strip("  a b  "), "a b");
        assert_eq!(py_strip("\u{1c}a\u{1f}"), "a");
        assert_eq!(py_strip("\u{85}a\u{a0}"), "a");
        assert_eq!(py_strip("\u{2028}a\u{3000}"), "a");
        // Not whitespace in Python: a zero-width space and a BOM are kept.
        assert_eq!(py_strip("\u{200b}a"), "\u{200b}a");
        assert_eq!(py_strip("\u{feff}a"), "\u{feff}a");
    }

    /// The JSON body's field set is the API's contract, so it is pinned here rather
    /// than discovered from a failing replay.
    #[test]
    fn the_job_body_has_the_recorded_fields() {
        let job = Job::new(Mode::Align);
        let body = job.as_dict(false);
        let keys: Vec<&str> = body
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        for key in [
            "id",
            "title",
            "filename",
            "mode",
            "stage",
            "progress",
            "error",
            "note",
            "language",
            "language_probability",
            "warnings",
            "row_count",
            "locked",
            "plays_audio",
            "elapsed",
        ] {
            assert!(keys.contains(&key), "missing {key} in {keys:?}");
        }
        // `with_rows: false` is what a progress poll asks for.
        assert!(!keys.contains(&"rows"));
        assert_eq!(body["plays_audio"], true);
        assert_eq!(body["locked"], false);
    }

    /// Romaji mode has no song, so the UI must hide the player.
    #[test]
    fn romaji_mode_reports_no_audio_to_play() {
        let body = Job::new(Mode::Romaji).as_dict(true);
        assert_eq!(body["plays_audio"], false);
        assert!(body.get("rows").is_some());
    }

    /// `loose` marks interpolated rows, and marks both halves of a romaji pair.
    #[test]
    fn loose_rows_are_flagged_and_others_are_not() {
        let mut job = Job::new(Mode::Align);
        job.rows = vec![
            Line::new(1.0, "a".to_string()),
            Line::new(1.0, "b".to_string()).with_loose(true),
        ];
        let body = job.as_dict(true);
        assert_eq!(body["rows"][0].get("loose"), None);
        assert_eq!(body["rows"][1]["loose"], true);
    }

    #[test]
    fn rounding_matches_pythons_half_to_even() {
        assert_eq!(round(0.125, 2), 0.12);
        assert_eq!(round(0.375, 2), 0.38);
        assert_eq!(round(2.675, 2), 2.67);
        assert_eq!(round(1.0, 1), 1.0);
    }

    #[test]
    fn new_ids_are_twelve_hex_characters() {
        let id = new_id();
        assert_eq!(id.len(), 12);
        assert!(id.chars().all(|ch| ch.is_ascii_hexdigit()), "{id}");
        assert_ne!(new_id(), id);
    }

    /// The digest is over the first 1 MB and the size, so a `touch` changes nothing
    /// and an edit does.
    #[test]
    fn the_cache_digest_covers_the_head_and_the_size() {
        let dir = std::env::temp_dir().join(format!("stt2lrc-jobs-rs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch");
        let path = dir.join("a.bin");
        std::fs::write(&path, vec![7u8; 32]).expect("write");
        let first = digest(&path).expect("digest");
        std::fs::write(&path, vec![7u8; 33]).expect("rewrite");
        let second = digest(&path).expect("digest");
        assert_ne!(first, second, "the size is part of the key");
        std::fs::write(&path, vec![8u8; 33]).expect("rewrite");
        let third = digest(&path).expect("digest");
        assert_ne!(second, third, "the head is part of the key");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn latin_ratio_counts_letters_not_characters() {
        assert_eq!(latin_ratio("abc"), 1.0);
        assert_eq!(latin_ratio("あいう"), 0.0);
        assert_eq!(latin_ratio("abあ"), 2.0 / 3.0);
        // Punctuation and digits are not letters and do not count at all.
        assert_eq!(latin_ratio("123 !!!"), 0.0);
        assert_eq!(latin_ratio(""), 0.0);
    }

    #[test]
    fn the_lead_in_defaults_to_the_correction_not_to_zero() {
        // The environment is read at call time, so this asserts the default only
        // when the variable is unset.
        if std::env::var_os("STT2LRC_LEAD_IN").is_none() {
            assert_eq!(lead_in(), -0.2);
        }
    }
}
