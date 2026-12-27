//! The engine: submit, queue, run one job at a time, cache stems.
//!
//! Port of `Engine` (`src/stt2lrc/jobs.py:147`). The shape is deliberately the
//! original's: a `submit` that returns immediately, one worker that takes jobs in
//! order, and a `wait` for the CLI. What is different is that the worker is not a
//! thread — see [`Engine::run_next`] — because the front door owns its own
//! concurrency and a hidden thread would make the exit path unrefereeable.
//!
//! The three mode pipelines are the whole of this module:
//!
//! * [`Mode::Romaji`] — read a timed `.lrc`, fill missing twins, done. No audio, no
//!   GPU, and it must not wait behind a transcribe.
//! * [`Mode::Transcribe`] — decode, separate, detect, transcribe, group into lines,
//!   add romaji twins.
//! * [`Mode::Align`] — the same front half, then pair the user's lyric lines with
//!   the words and place them.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use align_rs::port::Word as AlignWord;
use lines_rs::port::{self as linebuilder, Kept, Line as LineSource, Segment};
use lrc_rs::port::{self as lrc, Line};

use crate::registry::Registry;
use crate::{
    CONFIDENCE_GATE, DEFAULT_CACHE_CAP_GB, EditError, Gpu, Job, JobError, MIN_STEM_BYTES, Mode,
    Separator, SpokenWord, Stage, Text, TextSound, duration_lead, latin_ratio, lead_in, lyrics,
    lyrics::Lyrics,
};

/// What the lyric lookup decided.
enum Asked {
    /// The job is finished: the lines were timed already.
    Done,
    /// The words are in hand; the align half supplies the timing.
    Align,
    /// No lyrics, or no answer: the original path.
    Miss,
}

/// One placed word, as `align` reads it.
struct PlacedWord {
    text: String,
    start: f64,
    end: f64,
}

impl AlignWord for PlacedWord {
    fn text(&self) -> Result<String, String> {
        Ok(self.text.clone())
    }
    fn start(&self) -> Result<f64, String> {
        Ok(self.start)
    }
    fn end(&self) -> Result<f64, String> {
        Ok(self.end)
    }
}

/// A segment read as a `collapse_repeats` line.
struct GroupLine(Segment);

impl LineSource for GroupLine {
    fn text(&self) -> Result<String, String> {
        Ok(self.0.text.clone())
    }
    fn start(&self) -> Result<f64, String> {
        Ok(self.0.start)
    }
    fn end(&self) -> Result<f64, String> {
        Ok(self.0.end)
    }
}

/// A `Kept` read back as `(text, start)`.
///
/// `Kept`'s own accessors are private to `lines-rs`, and widening them for this one
/// caller would add surface to a crate that is already gated and green. The variants
/// are public, though, and `Given`'s index is an index into the very slice whose
/// length bounded the call (that is what `collapse_repeats` returns), so matching
/// here is exact rather than a workaround.
fn kept_text(kept: &Kept, lines: &[GroupLine]) -> Result<(String, f64), String> {
    match kept {
        Kept::Given(index) => {
            let line = lines
                .get(*index)
                .ok_or_else(|| format!("IndexError: list index out of range ({index})"))?;
            Ok((line.0.text.clone(), line.0.start))
        }
        Kept::Made(segment) => Ok((segment.text.clone(), segment.start)),
    }
}

/// A word read as a `lines` word.
struct SpokenAsWord(SpokenWord);

impl linebuilder::Word for SpokenAsWord {
    fn text(&self) -> Result<String, String> {
        Ok(self.0.text.clone())
    }
    fn start(&self) -> Result<f64, String> {
        Ok(self.0.start)
    }
    fn end(&self) -> Result<f64, String> {
        Ok(self.0.end)
    }
    fn segment(&self) -> Result<Option<i64>, String> {
        Ok(Some(self.0.segment))
    }
}

/// The single-worker engine with a disk cache of expensive stems.
///
/// Owns the queue beside the jobs — through a [`Registry`], so the HTTP layer can
/// read a running job's progress without sharing this struct — and a stem cache
/// keyed by [`crate::digest`].
pub struct Engine<'a> {
    pub workdir: PathBuf,
    pub cache_dir: PathBuf,
    pub cache_cap: u64,
    gpu: &'a dyn Gpu,
    /// The separator, when this engine has one. `None` is both the `--no-separate`
    /// path and the honest state of a build whose ORT graph has not been fetched
    /// (ADR-060): a job that still asks for separation then fails with a reason
    /// rather than silently transcribing the mix.
    separator: Option<&'a dyn Separator>,
    text: &'a dyn Text,
    /// Where published lyrics come from. `None` means never ask, and never even
    /// read the file's tags — the CLI's default, whose recordings run offline.
    lyrics: Option<&'a dyn Lyrics>,
    registry: Arc<Registry>,
}

impl<'a> Engine<'a> {
    pub fn new(
        workdir: impl Into<PathBuf>,
        gpu: &'a dyn Gpu,
        text: &'a dyn Text,
    ) -> Result<Self, JobError> {
        Self::with_cap(workdir, gpu, text, DEFAULT_CACHE_CAP_GB)
    }

    /// The same engine, with or without a lyric lookup in front of the GPU.
    ///
    /// `None` means never ask — and never even read the file's tags. The CLI passes
    /// that, because its recorded cases are replayed with no network. A separate
    /// constructor rather than a fourth `Engine::new` argument, so every caller that
    /// does not want a lookup keeps the spelling it has.
    pub fn looking_up(
        workdir: impl Into<PathBuf>,
        gpu: &'a dyn Gpu,
        text: &'a dyn Text,
        lyrics: Option<&'a dyn Lyrics>,
        registry: Arc<Registry>,
    ) -> Result<Self, JobError> {
        let mut engine = Self::build(workdir, gpu, text, DEFAULT_CACHE_CAP_GB, registry)?;
        engine.lyrics = lyrics;
        Ok(engine)
    }

    pub fn with_cap(
        workdir: impl Into<PathBuf>,
        gpu: &'a dyn Gpu,
        text: &'a dyn Text,
        cache_cap_gb: f64,
    ) -> Result<Self, JobError> {
        Self::build(workdir, gpu, text, cache_cap_gb, Arc::new(Registry::new()))
    }

    /// The same engine, publishing into a table the caller already holds.
    ///
    /// The server needs this: it answers `GET /api/jobs/{id}` from the registry
    /// while [`Engine::run_forever`] is inside a transcribe, and a second registry
    /// would mean the reader never saw a running job.
    pub fn sharing(
        workdir: impl Into<PathBuf>,
        gpu: &'a dyn Gpu,
        text: &'a dyn Text,
        registry: Arc<Registry>,
    ) -> Result<Self, JobError> {
        Self::build(workdir, gpu, text, DEFAULT_CACHE_CAP_GB, registry)
    }

    fn build(
        workdir: impl Into<PathBuf>,
        gpu: &'a dyn Gpu,
        text: &'a dyn Text,
        cache_cap_gb: f64,
        registry: Arc<Registry>,
    ) -> Result<Self, JobError> {
        let workdir = workdir.into();
        std::fs::create_dir_all(&workdir).map_err(|error| {
            JobError(format!(
                "could not create the work directory {}: {error}",
                workdir.display()
            ))
        })?;
        let cache_dir = workdir.join("cache");
        std::fs::create_dir_all(&cache_dir).map_err(|error| {
            JobError(format!(
                "could not create the cache directory {}: {error}",
                cache_dir.display()
            ))
        })?;
        Ok(Self {
            workdir,
            cache_dir,
            cache_cap: (cache_cap_gb * 1_000_000_000.0) as u64,
            gpu,
            separator: None,
            text,
            lyrics: None,
            registry,
        })
    }

    /// Give this engine a separator, consuming and returning it so it chains.
    ///
    /// There is no separator by default, and that is not a degraded build: the CLI
    /// passes one unless `--no-separate` was given, and the server passes one when
    /// the sidecar reports it can. A job that asks for separation on an engine
    /// without one fails with a reason instead of quietly transcribing the mix.
    pub fn with_separator(mut self, separator: &'a dyn Separator) -> Self {
        self.separator = Some(separator);
        self
    }

    /// Delete every upload staged by a previous process.
    ///
    /// The job table is in memory, so after a restart no job exists and every
    /// directory under `uploads/` is unreachable: nothing answers `/api/jobs/{id}`
    /// for it, and `/api/jobs/{id}/audio` — the one endpoint that reads those
    /// bytes — 404s on the unknown id. Deleting them at start-up is therefore the
    /// safe boundary. Deleting them when a job finishes is *not*: `/audio` serves
    /// `job.source` from that same directory, either the original when the codec
    /// is already playable or a `preview.mp3` written beside it, so a sheet's
    /// player would go silent the moment it was pruned.
    pub fn sweep_uploads(&self) {
        let uploads = self.workdir.join("uploads");
        let Ok(entries) = std::fs::read_dir(&uploads) else {
            return;
        };
        for entry in entries.flatten() {
            // Only directories: a stray file is not ours to guess about.
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }

    /// Delete every export written by a previous process.
    ///
    /// `/download` writes `exports/<job id>.lrc` on every request and nothing else
    /// ever deletes it except `DELETE /api/jobs/{id}`. The job table is in memory,
    /// so after a restart those files answer nothing: `/download` for their id is a
    /// 404. Without this, every sheet ever downloaded sits there for the life of the
    /// work directory — small files individually, but nothing prunes them.
    ///
    /// Only `.lrc` files go. A directory under `exports/` is not ours to guess at,
    /// the same rule as `sweep_uploads`.
    pub fn sweep_exports(&self) {
        let exports = self.workdir.join("exports");
        let Ok(entries) = std::fs::read_dir(&exports) else {
            return;
        };
        for entry in entries.flatten() {
            let is_lrc = entry
                .path()
                .extension()
                .is_some_and(|suffix| suffix.eq_ignore_ascii_case("lrc"));
            if is_lrc && entry.file_type().is_ok_and(|kind| kind.is_file()) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    /// The table this engine publishes into. The server holds the same `Arc`.
    pub fn registry(&self) -> Arc<Registry> {
        Arc::clone(&self.registry)
    }

    /// Queue a job and return it. Nothing runs until [`Engine::run_next`] is called.
    pub fn submit(&mut self, job: Job) -> Job {
        self.registry.submit(job)
    }

    pub fn get(&self, job_id: &str) -> Option<Job> {
        self.registry.get(job_id)
    }

    /// Forget a job and delete the bytes it owns.
    ///
    /// Delegates to [`remove_job`], which the server also calls: the worker owns
    /// this `Engine` by value, so the HTTP front door holds the `Registry` and the
    /// workdir instead, and one implementation of "free what this job owns" keeps
    /// the two callers from disagreeing.
    pub fn remove(&self, job_id: &str) -> bool {
        remove_job(&self.registry, &self.workdir, job_id)
    }

    /// The rows, cloned: callers edit them and hand them back.
    pub fn rows(&self, job_id: &str) -> Option<Vec<Line>> {
        self.registry.rows(job_id)
    }

    /// Accept edited rows from the UI and recompose the output.
    ///
    /// Port of `set_rows`: blank rows are dropped, the rest clamped at zero and
    /// sorted by time, and an empty result is an error rather than an empty file.
    pub fn set_rows(&mut self, job_id: &str, rows: &[Line]) -> Result<Job, EditError> {
        self.registry.set_rows(job_id, rows)
    }

    /// Whether anything is still queued.
    pub fn pending(&self) -> usize {
        self.registry.pending()
    }

    /// Run the next queued job, if any. Returns its id.
    ///
    /// The original runs a worker thread; this runs whatever is next on the caller's
    /// thread, which is what the CLI's exit path wants. The server calls
    /// [`Engine::run_forever`] on a thread of its own instead.
    pub fn run_next(&mut self) -> Option<String> {
        let mut job = self.registry.pop()?;
        let job_id = job.id.clone();
        self.execute(&mut job);
        Some(job_id)
    }

    /// Run every queued job. The CLI's shape, where `wait` follows `submit`.
    pub fn run_all(&mut self) {
        while self.run_next().is_some() {}
    }

    /// The worker loop: take a job, run it, publish, repeat. Never returns.
    ///
    /// This is `_run_forever`, and the server runs it on one thread for the life of
    /// the process. A job's intermediate stages are published by [`Engine::publish`]
    /// so a poll in the middle sees them; the final state is published even when the
    /// job failed, which is how the UI learns the error.
    pub fn run_forever(&mut self) -> ! {
        loop {
            let mut job = self.registry.pop_wait();
            self.execute_caught(&mut job);
        }
    }

    /// [`Engine::execute`], with a panic turned into that job's failure.
    ///
    /// Python's worker catches `Exception` around `_process` and fails the job. A
    /// Rust panic would instead unwind out of `run_forever`, and the worker thread is
    /// the only one there is: every job queued afterwards would sit in `queued`
    /// forever, with no error printed anywhere. Catching it here fails the one job
    /// that panicked and leaves the loop running.
    ///
    /// Only the server's loop uses this. The CLI lets a panic out, where it is a bug
    /// report rather than a job to retry.
    pub fn execute_caught(&self, job: &mut Job) {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.execute(job);
        }));
        if let Err(payload) = caught {
            job.stage = Stage::Failed;
            job.error = panic_message(payload.as_ref());
            job.finished = Some(Instant::now());
            self.registry.publish(job);
        }
    }

    /// Run one job to a terminal stage and publish the result.
    fn execute(&self, job: &mut Job) {
        match self.process(job) {
            Ok(()) => {
                job.stage = Stage::Done;
                job.finished = Some(Instant::now());
            }
            Err(error) => {
                job.stage = Stage::Failed;
                job.error = error.0;
                job.finished = Some(Instant::now());
            }
        }
        self.registry.publish(job);
    }

    /// Make a stage change visible to a reader now.
    ///
    /// Called at every `job.stage = ...`. The clone is cheap until the rows exist,
    /// which is why publishing per stage costs nothing on the long GPU half.
    fn publish(&self, job: &Job) {
        self.registry.publish(job);
    }

    // -- the pipelines --------------------------------------------------

    fn process(&self, job: &mut Job) -> Result<(), JobError> {
        // Romaji mode is pure text: it must not queue behind (or wait for) the GPU
        // stages, and it must never touch a song, so it branches before decoding.
        if job.mode == Mode::Romaji {
            self.romaji(job)?;
            return Ok(());
        }

        let work = tempdir(&self.workdir)?;
        let result = self.pipeline(job, &work);
        // `finally`: the work directory always goes, success or not.
        let _ = std::fs::remove_dir_all(&work);
        self.prune_cache();
        result
    }

    fn pipeline(&self, job: &mut Job, work: &Path) -> Result<(), JobError> {
        // Published lyrics are better input than Whisper's hearing, so a lookup that
        // has them skips the GPU entirely (ADR-044). A miss costs one request.
        let mut timed_by_us = false;
        if job.mode == Mode::Transcribe {
            match self.consult_lookup(job, work)? {
                Asked::Done => {
                    self.publish(job);
                    return Ok(());
                }
                Asked::Align => timed_by_us = true,
                Asked::Miss => {}
            }
        }

        job.stage = Stage::Decoding;
        self.publish(job);
        let stem = self.stem(job, work)?;
        let rows = self.rows_for(job, &stem, timed_by_us)?;
        if !rows.is_empty() {
            job.output = lrc::compose(&rows, false).map_err(JobError)?;
        }
        job.rows = rows;
        if timed_by_us {
            // Set last: `stem` writes its own note on a cache hit, and this one is
            // about where the words came from.
            job.note = if job.lyrics_path.is_some() {
                "lyrics: LRCLIB (plain), timing from the song".to_string()
            } else {
                // `rows_for` dropped them: they were some other song's words.
                "lyrics: transcribed, the LRCLIB match did not fit the song".to_string()
            };
        }
        if let Some(extra) = job.model.note() {
            // ADR-062: the note says which checkpoint ran, and only `small` may add
            // that it was the faster one. Appended rather than replacing, so a cache
            // hit still reports it.
            job.note = if job.note.is_empty() {
                extra.to_string()
            } else {
                format!("{}; {extra}", job.note)
            };
        }
        // ADR-058: the provider this run actually used, so a slow result says why.
        // Appended last and only when the backend knows — a test double answers
        // `None`, and a job that never transcribed (a pure romaji run) never gets
        // here at all.
        if let Some(device) = self.gpu.device() {
            let line = format!("ep: {device}");
            job.note = if job.note.is_empty() {
                line
            } else {
                format!("{}; {line}", job.note)
            };
        }
        self.publish(job);
        Ok(())
    }

    /// Ask LRCLIB about a song that came without lyrics.
    fn consult_lookup(&self, job: &mut Job, work: &Path) -> Result<Asked, JobError> {
        let (Some(source), Some(client)) = (job.source.clone(), self.lyrics) else {
            return Ok(Asked::Miss);
        };
        job.stage = Stage::Lookup;
        self.publish(job);

        let named = match job.title.as_str() {
            "" => crate::py_stem(Path::new(&job.display_title())),
            title => title.to_string(),
        };
        let asked = lyrics::query(&source, &named);
        if asked.duration <= 0.0 || asked.title.is_empty() {
            // Nothing to ask about.
            return Ok(Asked::Miss);
        }
        let Some(found) = client.lookup(&asked.artist, &asked.title, asked.duration) else {
            return Ok(Asked::Miss);
        };

        match found {
            lyrics::Found::Instrumental => Err(JobError(
                "LRCLIB lists this track as instrumental, so there are no lyrics to time"
                    .to_string(),
            )),
            lyrics::Found::Synced(lines) => {
                job.stage = Stage::Building;
                self.publish(job);
                job.rows = self.with_twins(lines, job.with_romaji)?;
                job.note = "lyrics: LRCLIB (synced)".to_string();
                job.output = lrc::compose(&job.rows, false).map_err(JobError)?;
                Ok(Asked::Done)
            }
            lyrics::Found::Plain(lines) => {
                // The community's words, Whisper's timing: the align half reads a
                // file, so the text goes where the user's own would have gone.
                let path = work.join("lrclib.txt");
                std::fs::write(&path, lines.join("\n"))
                    .map_err(|error| JobError(format!("could not write the lyrics: {error}")))?;
                job.lyrics_path = Some(path);
                Ok(Asked::Align)
            }
        }
    }

    /// Add a romaji twin under every Japanese line, at the line's own stamp.
    ///
    /// The same rule `_transcribed` applies, and it is why a synced hit needs no
    /// GPU at all: the times are the community's and only the romaji needs the
    /// analyser. `with_romaji` is the transcribe tab's toggle; the flag only ever
    /// turns the twins off, because a synced hit happens only in that mode.
    fn with_twins(&self, lines: Vec<Line>, with_romaji: bool) -> Result<Vec<Line>, JobError> {
        let mut rows: Vec<Line> = Vec::with_capacity(lines.len() * 2);
        for line in lines {
            let text = line.text.clone();
            let stamp = line.time;
            rows.push(line);
            if with_romaji && self.text.needs_romaji(&text).map_err(JobError)? {
                let twin = self.text.to_romaji(&text).map_err(JobError)?;
                if !twin.is_empty() && twin != text {
                    rows.push(Line::new(stamp, twin));
                }
            }
        }
        Ok(rows)
    }

    /// Romaji mode: fill the missing twins into a file that is already timed.
    fn romaji(&self, job: &mut Job) -> Result<(), JobError> {
        let path = job
            .lyrics_path
            .clone()
            .ok_or_else(|| JobError("romaji mode needs a lyric file".to_string()))?;
        job.stage = Stage::Building;
        self.publish(job);
        let supplied = self.text.read_lrc(&path).map_err(JobError)?;
        if supplied.is_empty() {
            return Err(JobError(
                "that file has no timestamps in it — use “Time my lyrics” to add them first"
                    .to_string(),
            ));
        }
        let mut japanese = 0usize;
        for line in &supplied {
            if self.text.needs_romaji(&line.text).map_err(JobError)? {
                japanese += 1;
            }
        }
        if japanese == 0 {
            return Err(JobError(
                "no Japanese lines were found in that file, so there is no romaji to add"
                    .to_string(),
            ));
        }

        let source: Vec<(String, f64)> = supplied
            .iter()
            .map(|line| (line.text.clone(), line.time))
            .collect();
        let twins = self
            .text
            .fill(&source, job.replace_romaji)
            .map_err(JobError)?;
        let rows: Vec<Line> = twins
            .iter()
            .map(|(text, stamp)| Line::new(*stamp, text.clone()))
            .collect();
        let added = rows.len().saturating_sub(supplied.len());
        job.output = lrc::compose(&rows, false).map_err(JobError)?;
        job.rows = rows;

        if job.replace_romaji {
            // With `replace` the line count never moves for a rewritten twin, so "0
            // added" would be a lie about a run that rewrote every one. Compare with
            // the keep-existing result: the difference is exactly what changed.
            let kept = self.text.fill(&source, false).map_err(JobError)?;
            let changed = kept
                .iter()
                .zip(twins.iter())
                .filter(|(a, b)| a.0 != b.0)
                .count();
            let mut parts: Vec<String> = Vec::new();
            if added > 0 {
                parts.push(format!(
                    "{added} romaji line{} added",
                    if added == 1 { "" } else { "s" }
                ));
            }
            if changed > 0 {
                parts.push(format!("{changed} rewritten"));
            }
            job.note = if parts.is_empty() {
                "no romaji needed changing".to_string()
            } else {
                parts.join(", ")
            };
        } else {
            job.note = format!(
                "{added} romaji line{} added to {japanese} Japanese line{}",
                if added == 1 { "" } else { "s" },
                if japanese == 1 { "" } else { "s" }
            );
            if added == 0 {
                job.note = "every Japanese line already had romaji — nothing to add".to_string();
            }
        }
        job.detected_language = "ja".to_string();
        job.language_probability = 1.0;
        Ok(())
    }

    /// `_stem`: the cached vocal stem, or decode and separate to make one.
    ///
    /// With `job.separated == false` there is no Demucs step at all: the decoded
    /// song *is* the input, and it is cached under a different name because a raw
    /// mix and a vocal stem of the same upload are different audio — reusing one
    /// for the other would silently feed the transcriber the wrong file.
    fn stem(&self, job: &mut Job, work: &Path) -> Result<PathBuf, JobError> {
        let source = job
            .source
            .clone()
            .ok_or_else(|| JobError("this mode needs a song".to_string()))?;
        let key = crate::digest(&source)?;
        let dir = self.cache_dir.join(&key[..2]);
        let cached = if job.separated {
            dir.join(format!("{key}.wav"))
        } else {
            dir.join(format!("{key}.raw.wav"))
        };
        let size = std::fs::metadata(&cached)
            .map(|meta| meta.len())
            .unwrap_or(0);
        if size > MIN_STEM_BYTES {
            // A cache hit must still say *which* audio it is. A raw mix and a vocal
            // stem of the same upload are different files under different names, and
            // only the `.raw.wav` suffix tells them apart — which no reader sees.
            // Reporting the bare "reused" line here made a second `--no-separate` run
            // of the same song indistinguishable from a separated one.
            job.note = if job.separated {
                "stem reused from cache".to_string()
            } else {
                "stem reused from cache: the mix, not a vocal".to_string()
            };
            return Ok(cached);
        }

        let wav = self
            .gpu
            .decode(&source, &work.join("source.wav"))
            .map_err(JobError)?;
        let stem = if job.separated {
            job.stage = Stage::Separating;
            self.publish(job);
            let separator = self.separator.ok_or_else(|| {
                JobError(
                    "this job needs vocal separation, but no separator is available — \
                     run with --no-separate, or install one"
                        .to_string(),
                )
            })?;
            separator
                .separate(&wav, &work.join("demucs"))
                .map_err(JobError)?
        } else {
            wav
        };
        if let Some(parent) = cached.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                JobError(format!("could not create {}: {error}", parent.display()))
            })?;
        }
        // `shutil.move`: a rename within the work tree, a copy across filesystems.
        move_file(&stem, &cached)?;
        job.note = if job.separated {
            String::new()
        } else {
            "no separation: transcribing the mix".to_string()
        };
        Ok(cached)
    }

    /// `_rows`: detect, transcribe, then whichever mode's line builder.
    fn rows_for(&self, job: &mut Job, stem: &Path, aligned: bool) -> Result<Vec<Line>, JobError> {
        let mut language = job
            .language
            .clone()
            .filter(|text| !text.is_empty() && text != "auto");
        if language.is_none() {
            job.stage = Stage::Detecting;
            self.publish(job);
            let (detected, confidence) = self
                .gpu
                .detect_language(stem, job.model.id())
                .map_err(JobError)?;
            job.detected_language = detected.clone();
            job.language_probability = confidence;
            let chosen = if confidence >= CONFIDENCE_GATE {
                detected.clone()
            } else {
                "ja".to_string()
            };
            if confidence < CONFIDENCE_GATE {
                job.warnings.push(format!(
                    "language detected as {detected} at only {}; used {chosen}",
                    percent(confidence)
                ));
            }
            language = Some(chosen);
        } else {
            let forced = language.clone().unwrap_or_default();
            job.detected_language = forced;
            job.language_probability = 1.0;
        }

        job.stage = Stage::Transcribing;
        self.publish(job);
        let words = self
            .gpu
            .transcribe(stem, language.as_deref(), &job.model, job.separated)
            .map_err(JobError)?;
        if words.is_empty() {
            return Err(JobError(
                "no vocals were transcribed — the track may be instrumental, \
                 or the vocal stem is silent"
                    .to_string(),
            ));
        }

        if job.mode == Mode::Align || aligned {
            job.stage = Stage::Aligning;
            self.publish(job);
            let placed = self.aligned(job, &words);
            if placed.is_ok() || !aligned {
                return placed;
            }
            // Looked-up words that do not fit are a wrong guess of ours, not a wrong
            // file of the user's, so the job goes on as a miss would have (ADR-070).
            // Any error counts: a fault that is not about the words, such as a dead
            // sidecar, comes back from `transcribed` under its own name.
            job.lyrics_path = None;
        }
        self.transcribed(job, &words)
    }

    /// `_transcribed`: group the words into lines and add romaji twins.
    fn transcribed(&self, job: &mut Job, words: &[SpokenWord]) -> Result<Vec<Line>, JobError> {
        job.stage = Stage::Building;
        self.publish(job);
        let spoken: Vec<SpokenAsWord> = words.iter().cloned().map(SpokenAsWord).collect();
        let segments = linebuilder::build_lines(&spoken, lead_in()).map_err(JobError)?;
        let grouped: Vec<GroupLine> = segments.into_iter().map(GroupLine).collect();
        let kept = linebuilder::collapse_repeats(&grouped, linebuilder::DEFAULT_LIMIT)
            .map_err(JobError)?;
        if kept.is_empty() {
            return Err(JobError(
                "nothing usable came out of the transcription".to_string(),
            ));
        }

        let mut segments: Vec<(String, f64)> = Vec::with_capacity(kept.len());
        for item in &kept {
            segments.push(kept_text(item, &grouped).map_err(JobError)?);
        }

        let joined: String = segments.iter().map(|(text, _)| text.as_str()).collect();
        let script_ratio = latin_ratio(&joined);
        if job.language.as_deref() == Some("ja") && script_ratio > 0.8 {
            job.warnings.push(format!(
                "{} of the output is Latin script; retry with English if the song is not Japanese",
                percent(script_ratio)
            ));
        }

        let mut rows: Vec<Line> = Vec::with_capacity(segments.len() * 2);
        for (text, start) in segments {
            rows.push(Line::new(start, text.clone()));
            // The reader's choice, not a property of the song: the same Japanese
            // line is wanted with its romanisation by one person and without it by
            // another, and only the twin is optional.
            if job.with_romaji && self.text.needs_romaji(&text).map_err(JobError)? {
                let twin = self.text.to_romaji(&text).map_err(JobError)?;
                if !twin.is_empty() && twin != text {
                    rows.push(Line::new(start, twin));
                }
            }
        }
        Ok(rows)
    }

    /// `_aligned`: place the user's lyric lines against the sung words.
    fn aligned(&self, job: &mut Job, words: &[SpokenWord]) -> Result<Vec<Line>, JobError> {
        let path = job
            .lyrics_path
            .clone()
            .ok_or_else(|| JobError("this mode needs a lyric file".to_string()))?;
        let supplied = self.text.parse_lyrics(&path).map_err(JobError)?;
        if supplied.is_empty() {
            return Err(JobError("the lyric file has no lines in it".to_string()));
        }

        let pairs = self.text.split_pairs(&supplied).map_err(JobError)?;
        job.stage = Stage::Building;
        self.publish(job);
        let placed: Vec<PlacedWord> = words
            .iter()
            .map(|word| PlacedWord {
                text: word.text.clone(),
                start: word.start,
                end: word.end,
            })
            .collect();
        let originals: Vec<String> = pairs.iter().map(|(text, _)| text.clone()).collect();
        let sound = TextSound(self.text);
        let result = align_rs::port::align(
            &placed,
            &originals,
            lead_in(),
            duration_lead(),
            0.35,
            0.4,
            &sound,
        )
            // `NoMatchError` already reaches the user as its own `TypeName: message`
            // string, which is the form every `JobError` takes; there is no branch
            // to make here.
            .map_err(JobError)?;

        if result.interpolated > 0 {
            job.warnings.push(format!(
                "{} of {} lines could not be located and were placed between their \
                 neighbours — check the highlighted rows",
                result.interpolated,
                result.total()
            ));
        }

        let mut rows: Vec<Line> = Vec::with_capacity(result.lines.len() * 2);
        for (line, (original, provided)) in result.lines.iter().zip(pairs.iter()) {
            let loose = !line.anchored;
            rows.push(Line::new(line.start, original.clone()).with_loose(loose));
            if self.text.needs_romaji(original).map_err(JobError)? {
                // A twin the user's own file supplied is their text and stays
                // whatever the toggle says; only the twin we generate is optional.
                let twin = match provided {
                    Some(text) if !text.is_empty() => Some(text.clone()),
                    _ if job.with_romaji => Some(self.text.to_romaji(original).map_err(JobError)?),
                    _ => None,
                };
                if let Some(twin) = twin {
                    // The twin shares its partner's timestamp, so it is just as
                    // uncertain; marking both keeps a pair highlighted as a pair.
                    rows.push(Line::new(line.start, twin).with_loose(loose));
                }
            }
        }
        Ok(rows)
    }

    /// Drop the oldest cached stems until the cache fits its cap.
    ///
    /// Port of `_prune_cache`: oldest `mtime` first, and it stops as soon as the
    /// total fits rather than deleting down to some fraction.
    fn prune_cache(&self) {
        let mut files: Vec<(std::time::SystemTime, PathBuf, u64)> = Vec::new();
        collect_wavs(&self.cache_dir, &mut files);
        files.sort_by_key(|entry| entry.0);
        let mut total: u64 = files.iter().map(|(_, _, size)| *size).sum();
        for (_, path, size) in files {
            if total <= self.cache_cap {
                break;
            }
            total = total.saturating_sub(size);
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// `for path in cache_dir.rglob("*.wav")`, with its size and mtime.
fn collect_wavs(dir: &Path, out: &mut Vec<(std::time::SystemTime, PathBuf, u64)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            collect_wavs(&path, out);
        } else if path
            .extension()
            .is_some_and(|ext| ext == "wav" && meta.is_file())
        {
            let stamp = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            out.push((stamp, path, meta.len()));
        }
    }
}

/// `shutil.move`: a rename, or a copy-and-delete across filesystems.
fn move_file(from: &Path, to: &Path) -> Result<(), JobError> {
    if std::fs::rename(from, to).is_ok() {
        return Ok(());
    }
    std::fs::copy(from, to).map_err(|error| {
        JobError(format!(
            "could not move {} to {}: {error}",
            from.display(),
            to.display()
        ))
    })?;
    let _ = std::fs::remove_file(from);
    Ok(())
}

/// `tempfile.mkdtemp(dir=workdir, prefix="job-")`.
///
/// Not `tempfile` the crate: the original always puts the work directory under
/// `workdir`, so a job's scratch files share a filesystem with the cache.
fn tempdir(workdir: &Path) -> Result<PathBuf, JobError> {
    for attempt in 0u32..1000 {
        let name = format!("job-{}{attempt:04}", crate::new_id());
        let path = workdir.join(name);
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(JobError(format!(
                    "could not create a work directory in {}: {error}",
                    workdir.display()
                )));
            }
        }
    }
    Err(JobError(
        "could not find a free work directory name".to_string(),
    ))
}

/// `f"{value:.0%}"`, which Python formats as a rounded whole percent.
fn percent(value: f64) -> String {
    format!("{:.0}%", value * 100.0)
}

/// What a caught panic's payload says, in the shape a failed job's `error` uses.
///
/// Python writes `f"{type(error).__name__}: {error}"`, so a panic reads as
/// `Panic: <message>` and a panic without a message as `Panic: <the payload's debug>`.
/// `panic!("...")` carries a `&str` and `panic_any` carries whatever was thrown; both
/// are printed rather than guessed at.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    match payload.downcast_ref::<&str>() {
        Some(text) => format!("Panic: {text}"),
        None => match payload.downcast_ref::<String>() {
            Some(text) => format!("Panic: {text}"),
            None => "Panic: the job panicked".to_string(),
        },
    }
}

/// `Engine.remove`: forget a job and delete the bytes it owns.
///
/// Free-standing because the two callers hold different things: the CLI owns an
/// [`Engine`], while the server's worker owns the engine by value and the HTTP
/// front door holds only the [`Registry`] and the workdir.
///
/// The staging directory is named by an id of its own (`create_job` calls
/// `new_id()` a second time), so it can only be found through `job.source` or
/// `job.lyrics_path` — never by joining the job id onto `uploads/`, which would
/// remove nothing at all.
///
/// The stem cache is deliberately untouched: it is content-addressed and shared
/// between songs, so one cleared sheet must not take another's stems with it.
pub fn remove_job(registry: &Registry, workdir: &Path, job_id: &str) -> bool {
    let Some(job) = registry.remove(job_id) else {
        return false;
    };
    let uploads = workdir.join("uploads");
    for path in [job.source.as_deref(), job.lyrics_path.as_deref()]
        .into_iter()
        .flatten()
    {
        let Some(staging) = path.parent() else {
            continue;
        };
        // Only remove the containing directory when it really is one of ours: a
        // `Job` pointed at a checkout must lose its file, not the checkout.
        if staging.parent() == Some(uploads.as_path()) {
            let _ = std::fs::remove_dir_all(staging);
        } else {
            let _ = std::fs::remove_file(path);
        }
    }
    let _ = std::fs::remove_file(workdir.join("exports").join(format!("{job_id}.lrc")));
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `split_pairs` answers with: a sheet line and its optional twin.
    type Pairs = Vec<(String, Option<String>)>;

    /// A `Text` with no sidecar: enough for the romaji and align pipelines.
    struct FakeText {
        japanese: fn(&str) -> bool,
        romaji: fn(&str) -> String,
        pairs: fn(&[String]) -> Pairs,
        lrc: Vec<Line>,
        lyrics: Vec<String>,
        /// What `fill` returns for a given sheet. `None` uses the default, which
        /// puts a twin under every bare Japanese line.
        filled: Option<Vec<(String, f64)>>,
    }

    impl Text for FakeText {
        fn needs_romaji(&self, text: &str) -> Result<bool, String> {
            Ok((self.japanese)(text))
        }
        fn to_romaji(&self, text: &str) -> Result<String, String> {
            Ok((self.romaji)(text))
        }
        fn split_pairs(&self, lines: &[String]) -> Result<Vec<(String, Option<String>)>, String> {
            Ok((self.pairs)(lines))
        }
        fn fill(
            &self,
            lines: &[(String, f64)],
            _replace: bool,
        ) -> Result<Vec<(String, f64)>, String> {
            if let Some(filled) = &self.filled {
                return Ok(filled.clone());
            }
            let mut out = Vec::new();
            for (text, stamp) in lines {
                out.push((text.clone(), *stamp));
                if (self.japanese)(text) {
                    out.push(((self.romaji)(text), *stamp));
                }
            }
            Ok(out)
        }
        fn read_lrc(&self, _path: &Path) -> Result<Vec<Line>, String> {
            Ok(self.lrc.clone())
        }
        fn parse_lyrics(&self, _path: &Path) -> Result<Vec<String>, String> {
            Ok(self.lyrics.clone())
        }
    }

    /// A `Gpu` that would be a bug to reach in a text-only test.
    struct NoGpu;

    impl Gpu for NoGpu {
        fn decode(&self, _: &Path, _: &Path) -> Result<PathBuf, String> {
            Err("decode must not be reached".to_string())
        }
        fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
            Err("detect_language must not be reached".to_string())
        }
        fn transcribe(
            &self,
            _: &Path,
            _: Option<&str>,
            _: &crate::Model,
            _: bool,
        ) -> Result<Vec<SpokenWord>, String> {
            Err("transcribe must not be reached".to_string())
        }
    }

    /// A `Gpu` whose decode panics, standing in for any bug that unwinds inside a
    /// pipeline. Nothing in the crates should, which is why the guard exists.
    struct PanicGpu;

    impl Gpu for PanicGpu {
        fn decode(&self, _: &Path, _: &Path) -> Result<PathBuf, String> {
            panic!("the decoder exploded");
        }
        fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
            Err("detect_language must not be reached".to_string())
        }
        fn transcribe(
            &self,
            _: &Path,
            _: Option<&str>,
            _: &crate::Model,
            _: bool,
        ) -> Result<Vec<SpokenWord>, String> {
            Err("transcribe must not be reached".to_string())
        }
    }

    fn text() -> FakeText {
        FakeText {
            japanese: |text| text.contains('あ'),
            romaji: |text| format!("romaji:{text}"),
            pairs: |lines| lines.iter().map(|l| (l.clone(), None)).collect(),
            lrc: Vec::new(),
            lyrics: Vec::new(),
            filled: None,
        }
    }

    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt2lrc-engine-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// Romaji mode must work with no GPU, with no song, and without waiting: this is
    /// the mode that makes the port usable on a machine with no card.
    #[test]
    fn romaji_mode_fills_twins_without_touching_audio() {
        let dir = scratch();
        let mut fake = text();
        fake.lrc = vec![
            Line::new(1.0, "あのね".to_string()),
            Line::new(2.0, "hello".to_string()),
        ];
        let engine_text = fake;
        let mut engine = Engine::new(&dir, &NoGpu, &engine_text).expect("engine");

        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("song.lrc"));
        let id = engine.submit(job).id;
        assert_eq!(engine.pending(), 1);
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_ne!(job.stage, Stage::Failed, "{}", job.error);
        assert_eq!(job.stage, Stage::Done);
        assert_eq!(job.rows.len(), 3);
        assert_eq!(job.rows[1].text, "romaji:あのね");
        assert_eq!(job.rows[1].time, 1.0);
        assert_eq!(job.note, "1 romaji line added to 1 Japanese line");
        assert_eq!(job.detected_language, "ja");
        assert_eq!(job.language_probability, 1.0);
        assert_eq!(job.output, lrc::compose(&job.rows, false).unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The exact message a file with no timestamps produces, because the CLI prints
    /// it and the recorded case compares it.
    #[test]
    fn a_lyric_file_with_no_timestamps_is_refused_with_the_ui_hint() {
        let dir = scratch();
        let fake = text();
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("plain.lrc"));
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert_eq!(
            job.error,
            "that file has no timestamps in it — use “Time my lyrics” to add them first"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_with_no_japanese_is_refused() {
        let dir = scratch();
        let mut fake = text();
        fake.lrc = vec![Line::new(1.0, "no japanese here".to_string())];
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("song.lrc"));
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");
        assert_eq!(
            job.error,
            "no Japanese lines were found in that file, so there is no romaji to add"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Everything already has a twin: the note says so rather than claiming zero.
    ///
    /// The distinction matters because "0 romaji lines added to 1 Japanese line"
    /// reads as a failure, where the real answer is that the file was already
    /// complete and nothing was written differently.
    #[test]
    fn a_file_whose_japanese_already_has_romaji_says_nothing_to_add() {
        let dir = scratch();
        let mut fake = text();
        fake.lrc = vec![
            Line::new(1.0, "あのね".to_string()),
            Line::new(1.0, "anone".to_string()),
        ];
        // `fill` returns the sheet unchanged: every line already has its twin.
        fake.filled = Some(vec![
            ("あのね".to_string(), 1.0),
            ("anone".to_string(), 1.0),
        ]);
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("song.lrc"));
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(
            job.note,
            "every Japanese line already had romaji — nothing to add"
        );
        assert_eq!(job.rows.len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The singular/plural wording is user-visible, so both arms are pinned.
    #[test]
    fn the_romaji_note_pluralises_its_counts() {
        let dir = scratch();
        let mut fake = text();
        fake.lrc = vec![
            Line::new(1.0, "あのね".to_string()),
            Line::new(2.0, "あれは".to_string()),
        ];
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("song.lrc"));
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");
        assert_eq!(job.note, "2 romaji lines added to 2 Japanese lines");

        fake.filled = Some(vec![
            ("あのね".to_string(), 1.0),
            ("romaji:あのね".to_string(), 1.0),
        ]);
        fake.lrc = vec![Line::new(1.0, "あのね".to_string())];
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        let mut job = Job::new(Mode::Romaji);
        job.lyrics_path = Some(dir.join("one.lrc"));
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");
        assert_eq!(job.note, "1 romaji line added to 1 Japanese line");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `set_rows` drops blanks, clamps negatives and sorts, and refuses to produce an
    /// empty file. That last one is the message the editor shows.
    #[test]
    fn set_rows_cleans_and_refuses_an_empty_result() {
        let dir = scratch();
        let fake = text();
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        // Only a finished job accepts an edit; see `Stage::accepts_edits`.
        let mut job = Job::new(Mode::Align);
        job.stage = Stage::Done;
        job.rows = vec![Line::new(1.0, "a".to_string())];
        let id = engine.submit(job).id;

        let edited = vec![
            Line::new(3.0, "  third  ".to_string()),
            Line::new(-2.0, "first".to_string()),
            Line::new(2.0, "   ".to_string()),
        ];
        let job = engine.set_rows(&id, &edited).expect("accepted");
        assert_eq!(job.rows.len(), 2);
        assert_eq!(job.rows[0].time, 0.0, "clamped at zero");
        assert_eq!(job.rows[0].text, "first");
        assert_eq!(job.rows[1].text, "third", "trimmed");

        let empty = vec![Line::new(1.0, "  ".to_string())];
        assert_eq!(
            engine.set_rows(&id, &empty).unwrap_err().message.0,
            "there is nothing left to export"
        );
        assert_eq!(
            engine.set_rows("nope", &edited).unwrap_err().message.0,
            "unknown job"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A panicking job fails on its own; it must not take the worker with it. The
    /// Python worker catches `Exception` here, and without the catch a Rust panic
    /// unwinds out of the loop and every later job queues forever.
    #[test]
    fn a_panicking_job_fails_and_the_loop_survives_it() {
        let dir = scratch();
        let fake = text();
        let mut engine = Engine::new(&dir, &PanicGpu, &fake).expect("engine");

        let mut queued = Job::new(Mode::Transcribe);
        queued.source = Some(dir.join("song.mp3"));
        std::fs::write(dir.join("song.mp3"), b"ID3").expect("song");
        engine.submit(queued);
        // The bomb is taken off the queue, as `run_forever` does, so whatever runs
        // next really is the job submitted after it.
        let mut job = engine.registry.pop().expect("the bomb");
        engine.execute_caught(&mut job);

        assert_eq!(job.stage, Stage::Failed);
        assert_eq!(job.error, "Panic: the decoder exploded");
        // The registry holds the failure, so a poll sees it rather than a job that
        // stayed `queued` forever.
        let published = engine.get(&job.id).expect("published");
        assert_eq!(published.stage, Stage::Failed);

        // And the loop still runs the next job: a romaji job touches no GPU.
        let after = engine
            .submit(Job {
                lyrics_path: Some(dir.join("a.lrc")),
                ..Job::new(Mode::Romaji)
            })
            .id;
        assert_eq!(engine.registry.pop().expect("the next job").id, after);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The queue runs in order, and `run_next` on an empty queue is not an error.
    #[test]
    fn the_queue_runs_in_order_and_empties() {
        let dir = scratch();
        let fake = text();
        let mut engine = Engine::new(&dir, &NoGpu, &fake).expect("engine");
        assert_eq!(engine.run_next(), None);

        let mut first = Job::new(Mode::Romaji);
        first.lyrics_path = Some(dir.join("a.lrc"));
        let first_id = engine.submit(first).id;
        let mut second = Job::new(Mode::Romaji);
        second.lyrics_path = Some(dir.join("b.lrc"));
        let second_id = engine.submit(second).id;

        assert_eq!(engine.run_next(), Some(first_id.clone()));
        assert_eq!(engine.run_next(), Some(second_id));
        assert_eq!(engine.run_next(), None);
        assert_eq!(engine.pending(), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn percent_formats_as_a_rounded_whole_number() {
        assert_eq!(percent(1.0), "100%");
        assert_eq!(percent(0.8), "80%");
        // 0.805 is stored just below the tie, so Python formats it as 80% and so
        // does Rust's `{:.0}`: both are reading the same binary value.
        assert_eq!(percent(0.805), "80%");
        assert_eq!(percent(0.375), "38%");
        assert_eq!(percent(0.0), "0%");
    }

    /// A restart leaves uploads no job can reach, and only a restart may delete
    /// them. Pruning at `done` would silence a finished sheet: `/audio` streams
    /// `job.source` out of this very directory.
    #[test]
    fn sweep_uploads_removes_only_directories() {
        let dir = scratch();
        let engine_text = text();
        let engine = Engine::new(&dir, &NoGpu, &engine_text).expect("engine");
        let uploads = dir.join("uploads");
        let staged = uploads.join("0123456789ab");
        std::fs::create_dir_all(&staged).expect("staged dir");
        std::fs::write(staged.join("audio.mp3"), b"bytes").expect("staged file");
        // A stray file is not a staged upload, so it must survive.
        std::fs::write(uploads.join("README"), b"not ours").expect("stray file");

        engine.sweep_uploads();

        assert!(!staged.exists(), "a staged upload must go");
        assert!(
            uploads.join("README").exists(),
            "a plain file is not a staged upload"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// An export is written by `/download` and only a delete removes it, so a
    /// restart leaves one file per sheet ever downloaded. Only `.lrc` goes.
    #[test]
    fn sweep_exports_removes_only_lrc_files() {
        let dir = scratch();
        let engine_text = text();
        let engine = Engine::new(&dir, &NoGpu, &engine_text).expect("engine");
        let exports = dir.join("exports");
        std::fs::create_dir_all(&exports).expect("exports");
        std::fs::write(exports.join("0123456789ab.lrc"), b"[00:01.00]a").expect("export");
        std::fs::write(exports.join("UPPER.LRC"), b"[00:01.00]a").expect("export");
        // Not an export, so it is not ours to delete.
        std::fs::write(exports.join("notes.txt"), b"keep").expect("stray file");
        std::fs::create_dir_all(exports.join("subdir")).expect("subdir");

        engine.sweep_exports();

        assert!(!exports.join("0123456789ab.lrc").exists());
        assert!(!exports.join("UPPER.LRC").exists());
        assert!(exports.join("notes.txt").exists(), "a stray file stays");
        assert!(exports.join("subdir").exists(), "a directory stays");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod separation_tests {
    //! The `--no-separate` branch, and the one thing it must never do: silently
    //! transcribe the mix when separation was asked for.

    use super::*;
    use crate::Mode;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt2lrc-separation-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn song() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../app-fixtures/audio/tone.m4a")
    }

    /// A `Gpu` that decodes to a small WAV and always hears one word, so the only
    /// variable in these tests is the separator.
    struct Singer;

    impl Gpu for Singer {
        fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
            std::fs::write(target, b"wav").expect("a decoded song");
            Ok(target.to_path_buf())
        }
        fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
            Ok(("ja".to_string(), 1.0))
        }
        fn transcribe(
            &self,
            _: &Path,
            _: Option<&str>,
            _: &crate::Model,
            _: bool,
        ) -> Result<Vec<SpokenWord>, String> {
            Ok(vec![SpokenWord {
                text: "あのね".to_string(),
                start: 1.0,
                end: 1.9,
                probability: 1.0,
                segment: 0,
            }])
        }
    }

    /// A separator that writes a distinguishable stem and counts its calls.
    struct Demucs(std::sync::atomic::AtomicUsize);

    impl Separator for Demucs {
        fn separate(&self, _: &Path, workdir: &Path) -> Result<PathBuf, String> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::fs::create_dir_all(workdir).expect("workdir");
            let vocal = workdir.join("vocals.wav");
            std::fs::write(&vocal, b"vocals").expect("a stem");
            Ok(vocal)
        }
    }

    struct Plain;
    impl Text for Plain {
        fn needs_romaji(&self, _: &str) -> Result<bool, String> {
            Ok(false)
        }
        fn to_romaji(&self, text: &str) -> Result<String, String> {
            Ok(text.to_string())
        }
        fn split_pairs(&self, lines: &[String]) -> Result<Vec<(String, Option<String>)>, String> {
            Ok(lines.iter().map(|line| (line.clone(), None)).collect())
        }
        fn fill(&self, lines: &[(String, f64)], _: bool) -> Result<Vec<(String, f64)>, String> {
            Ok(lines.to_vec())
        }
        fn read_lrc(&self, _: &Path) -> Result<Vec<Line>, String> {
            Ok(Vec::new())
        }
        fn parse_lyrics(&self, _: &Path) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
    }

    fn job(separated: bool) -> Job {
        let mut job = Job::new(Mode::Transcribe);
        job.source = Some(song());
        job.separated = separated;
        job
    }

    /// The reach story's first half: no Demucs, and the sheet still comes out.
    #[test]
    fn no_separate_never_touches_the_separator() {
        let dir = scratch("none");
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let demucs = Demucs(calls);
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text)
            .expect("engine")
            .with_separator(&demucs);
        let id = engine.submit(job(false)).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(
            demucs.0.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "no separation was asked for"
        );
        assert_eq!(job.note, "no separation: transcribing the mix");
        // And the stem is cached under the raw name, so a later separated run of the
        // same upload cannot pick up the mix and call it a vocal.
        let key = crate::digest(&song()).expect("digest");
        assert!(dir.join("cache").join(&key[..2]).join(format!("{key}.raw.wav")).exists());
        assert!(!dir.join("cache").join(&key[..2]).join(format!("{key}.wav")).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_separated_run_uses_the_vocal_name_and_the_separator() {
        let dir = scratch("vocal");
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let demucs = Demucs(calls);
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text)
            .expect("engine")
            .with_separator(&demucs);
        let id = engine.submit(job(true)).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(demucs.0.load(std::sync::atomic::Ordering::SeqCst), 1);
        let key = crate::digest(&song()).expect("digest");
        assert!(dir.join("cache").join(&key[..2]).join(format!("{key}.wav")).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The failure this branch exists to prevent: a build with no separator that
    /// answers a separated job by transcribing the mix and saying nothing.
    #[test]
    fn asking_to_separate_without_a_separator_fails_with_a_reason() {
        let dir = scratch("missing");
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text).expect("engine");
        let id = engine.submit(job(true)).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert!(job.error.contains("no separator is available"), "{}", job.error);
        assert!(job.error.contains("--no-separate"), "{}", job.error);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// ADR-062: the note is the only place the trade is visible without measuring.
    #[test]
    fn a_small_model_says_so_in_the_note() {
        let dir = scratch("fast");
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text).expect("engine");
        let mut job = job(false);
        job.model = crate::Model::Small;
        let id = engine.submit(job).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert!(
            job.note.contains("fast mode: smaller model, rougher lines"),
            "{}",
            job.note
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// ADR-062, the detection half: the checkpoint the job asked for is the one
    /// detection loads.
    ///
    /// Detection used to call the sidecar with no model, so `_detect` fell back to
    /// `MODEL_ID` (`large-v3`). A GPU box hid it (it downloads what it needs); a
    /// CPU box caches only `small` and runs with `HF_HUB_OFFLINE=1`, so the Hub
    /// raised `LocalEntryNotFoundError` at stage `detecting` and nothing ever
    /// transcribed. The model id is now the job's, like `transcribe`'s.
    #[test]
    fn detection_asks_for_the_jobs_checkpoint() {
        struct Listening(std::sync::Mutex<Vec<String>>);
        impl Gpu for Listening {
            fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
                std::fs::write(target, b"wav").expect("a decoded song");
                Ok(target.to_path_buf())
            }
            fn detect_language(&self, _: &Path, model_id: &str) -> Result<(String, f64), String> {
                self.0.lock().expect("lock").push(model_id.to_string());
                Ok(("ja".to_string(), 1.0))
            }
            fn transcribe(
                &self,
                _: &Path,
                _: Option<&str>,
                _: &crate::Model,
                _: bool,
            ) -> Result<Vec<SpokenWord>, String> {
                Ok(vec![SpokenWord {
                    text: "あのね".to_string(),
                    start: 1.0,
                    end: 1.9,
                    probability: 1.0,
                    segment: 0,
                }])
            }
        }

        let dir = scratch("detect-model");
        let text = Plain;
        let listening = Listening(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(&dir, &listening, &text).expect("engine");
        let mut job = job(false);
        job.model = crate::Model::Small;
        // `auto` (and the empty string) is the decision to detect; `None` means
        // the same. The point is that the detect path runs at all.
        job.language = Some("auto".to_string());
        let id = engine.submit(job).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        let heard = listening.0.lock().expect("lock").clone();
        assert_eq!(heard, vec!["Systran/faster-whisper-small".to_string()]);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `medium` measured slower than `large-v3` on CPU, so it must not carry the fast
    /// mode note, even though the flag accepts it and its rows are just as rough.
    #[test]
    fn a_medium_model_does_not_claim_to_be_fast() {
        let dir = scratch("medium-note");
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text).expect("engine");
        let mut job = job(false);
        job.model = crate::Model::Medium;
        let id = engine.submit(job).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert!(
            !job.note.contains("fast mode"),
            "medium is the slow one: {}",
            job.note
        );
        // It must still say *what* ran; silence would hide the checkpoint entirely.
        assert!(job.note.contains("medium"), "{}", job.note);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// ADR-058: a slow result must say which provider it ran on.
    ///
    /// The default `device()` is `None`, so `Singer` above stays silent — that is the
    /// contract for a double. This one answers, and the note carries it after
    /// whatever else was set, so a fast-mode CPU run reads both facts.
    #[test]
    fn the_chosen_provider_is_appended_to_the_note() {
        struct NamedSinger;
        impl Gpu for NamedSinger {
            fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
                std::fs::write(target, b"wav").expect("a decoded song");
                Ok(target.to_path_buf())
            }
            fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
                Ok(("ja".to_string(), 1.0))
            }
            fn transcribe(
                &self,
                _: &Path,
                _: Option<&str>,
                _: &crate::Model,
                _: bool,
            ) -> Result<Vec<SpokenWord>, String> {
                Ok(vec![SpokenWord {
                    text: "あのね".to_string(),
                    start: 1.0,
                    end: 1.9,
                    probability: 1.0,
                    segment: 0,
                }])
            }
            fn device(&self) -> Option<String> {
                Some("cpu".to_string())
            }
        }

        let dir = scratch("ep");
        let text = Plain;
        let singer = NamedSinger;
        let mut engine = Engine::new(&dir, &singer, &text).expect("engine");
        let mut job = job(false);
        job.model = crate::Model::Small;
        let id = engine.submit(job).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        // Both facts, in the order they were learned: the model, then the provider.
        assert_eq!(
            job.note,
            "no separation: transcribing the mix; fast mode: smaller model, rougher lines; \
             ep: cpu"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A cache hit must still say *which* audio it is. A raw mix and a vocal stem of
    /// the same upload are separate files under separate names, and no reader sees
    /// the suffix — so a second `--no-separate` run used to be indistinguishable from
    /// a separated one in the note, which is the one place the difference shows.
    #[test]
    fn a_cached_mix_says_it_is_the_mix() {
        /// `Singer`'s decode writes 3 bytes, which never clears `MIN_STEM_BYTES`, so
        /// it can never produce a cache hit. This one writes enough to be believed.
        struct Bulk;
        impl Gpu for Bulk {
            fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
                std::fs::write(target, vec![0u8; 4096]).expect("a decoded song");
                Ok(target.to_path_buf())
            }
            fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
                Ok(("ja".to_string(), 1.0))
            }
            fn transcribe(
                &self,
                _: &Path,
                _: Option<&str>,
                _: &crate::Model,
                _: bool,
            ) -> Result<Vec<SpokenWord>, String> {
                Ok(vec![SpokenWord {
                    text: "あのね".to_string(),
                    start: 1.0,
                    end: 1.9,
                    probability: 1.0,
                    segment: 0,
                }])
            }
        }

        let dir = scratch("mixcache");
        let text = Plain;
        let bulk = Bulk;
        let mut engine = Engine::new(&dir, &bulk, &text).expect("engine");
        // First run decodes and populates the cache; the second is the hit under test.
        let first = engine.submit(job(false)).id;
        engine.run_all();
        let cold = engine.get(&first).expect("the job");
        assert_eq!(
            cold.note, "no separation: transcribing the mix",
            "the double has no provider opinion, so no ep line"
        );
        let second = engine.submit(job(false)).id;
        engine.run_all();
        let hit = engine.get(&second).expect("the job");
        assert_eq!(
            hit.note, "stem reused from cache: the mix, not a vocal",
            "{}",
            hit.note
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A double that does not know its provider says nothing, not `ep: unknown`.
    #[test]
    fn a_backend_with_no_opinion_adds_no_provider_line() {
        let dir = scratch("noep");
        let text = Plain;
        let mut engine = Engine::new(&dir, &Singer, &text).expect("engine");
        let id = engine.submit(job(false)).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.note, "no separation: transcribing the mix");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod remove_tests {
    use super::*;
    use crate::Mode;

    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt2lrc-remove-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// The staging directory is named by an id of its own, so a delete that joins
    /// the job id onto `uploads/` would free nothing. Found only through the job.
    #[test]
    fn removing_a_job_deletes_its_staging_directory() {
        let dir = scratch();
        let uploads = dir.join("uploads");
        let staging = uploads.join("abc123abc123");
        std::fs::create_dir_all(&staging).expect("staging");
        std::fs::write(staging.join("audio.mp3"), b"bytes").expect("audio");
        std::fs::write(staging.join("preview.mp3"), b"bytes").expect("preview");

        let registry = Registry::new();
        let mut job = Job::new(Mode::Transcribe);
        job.source = Some(staging.join("audio.mp3"));
        let id = job.id.clone();
        registry.submit(job);

        assert!(remove_job(&registry, &dir, &id));

        assert!(!staging.exists(), "the whole staging directory goes");
        assert!(registry.get(&id).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn removing_an_unknown_job_is_false_and_touches_nothing() {
        let dir = scratch();
        let registry = Registry::new();

        assert!(!remove_job(&registry, &dir, "nosuchjob"));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A `Job` pointed outside `uploads/` must lose the file, not the checkout.
    #[test]
    fn removing_a_job_never_deletes_a_directory_outside_uploads() {
        let dir = scratch();
        let outside = dir.join("checkout");
        std::fs::create_dir_all(&outside).expect("checkout");
        let song = outside.join("song.mp3");
        std::fs::write(&song, b"bytes").expect("song");

        let registry = Registry::new();
        let mut job = Job::new(Mode::Transcribe);
        job.source = Some(song.clone());
        let id = job.id.clone();
        registry.submit(job);

        assert!(remove_job(&registry, &dir, &id));

        assert!(!song.exists(), "the file it named goes");
        assert!(outside.is_dir(), "the directory it lived in stays");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn removing_a_job_drops_it_from_the_queue() {
        let dir = scratch();
        let registry = Registry::new();
        let job = Job::new(Mode::Romaji);
        let id = job.id.clone();
        registry.submit(job);

        assert_eq!(registry.pending(), 1);
        assert!(remove_job(&registry, &dir, &id));
        assert_eq!(registry.pending(), 0, "the worker must not pop a dead id");
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The lyric lookup's three answers, and the miss that must change nothing.
///
/// Driven through the real engine with a fake `Lyrics` and a `Gpu` that is a bug to
/// reach where the point is that it is *not* reached — which is the whole claim
/// ADR-044 makes about a synced hit.
#[cfg(test)]
mod lookup_tests {
    use super::*;

    /// One real, tagless file, so the query has a duration and a filename title.
    fn song() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../app-fixtures/audio/tone.m4a")
    }

    struct Found(Option<crate::lyrics::Found>);
    impl Lyrics for Found {
        fn lookup(&self, artist: &str, title: &str, duration: f64) -> Option<crate::lyrics::Found> {
            assert_eq!(artist, "", "no tags in the fixture");
            assert_eq!(title, "tone", "the filename, with no suffix");
            assert_eq!(duration, 1.0);
            self.0.clone()
        }
    }

    /// A CPU side: `decode` is the first thing a transcribe reaches.
    struct NeverGpu;
    impl Gpu for NeverGpu {
        fn decode(&self, _: &Path, _: &Path) -> Result<PathBuf, String> {
            Err("decode must not be reached".to_string())
        }
        fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
            Err("detect_language must not be reached".to_string())
        }
        fn transcribe(
            &self,
            _: &Path,
            _: Option<&str>,
            _: &crate::Model,
            _: bool,
        ) -> Result<Vec<SpokenWord>, String> {
            Err("transcribe must not be reached".to_string())
        }
    }

    struct FakeText;
    impl Text for FakeText {
        fn needs_romaji(&self, text: &str) -> Result<bool, String> {
            Ok(text.contains('あ'))
        }
        fn to_romaji(&self, text: &str) -> Result<String, String> {
            Ok(format!("romaji:{text}"))
        }
        fn split_pairs(&self, lines: &[String]) -> Result<Vec<(String, Option<String>)>, String> {
            Ok(lines.iter().map(|line| (line.clone(), None)).collect())
        }
        fn fill(&self, _: &[(String, f64)], _: bool) -> Result<Vec<(String, f64)>, String> {
            Ok(Vec::new())
        }
        fn read_lrc(&self, _: &Path) -> Result<Vec<Line>, String> {
            Ok(Vec::new())
        }
        /// The lyric file the lookup wrote, whichever path it landed at.
        fn parse_lyrics(&self, path: &Path) -> Result<Vec<String>, String> {
            let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
            Ok(text.lines().map(|line| line.to_string()).collect())
        }
    }

    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt2lrc-lookup-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn job() -> Job {
        let mut job = Job::new(Mode::Transcribe);
        job.source = Some(song());
        job
    }

    /// The point of the feature: a timed hit needs no GPU, and a Japanese line gets
    /// its romaji twin at the line's own stamp rather than a fresh time.
    #[test]
    fn a_synced_hit_composes_without_touching_the_gpu() {
        let dir = scratch();
        let found = Found(Some(crate::lyrics::Found::Synced(vec![
            Line::new(1.5, "あのね".to_string()),
            Line::new(3.0, "plain english".to_string()),
        ])));
        let mut engine =
            Engine::looking_up(&dir, &NeverGpu, &FakeText, Some(&found), Arc::new(Registry::new()))
                .expect("engine");
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(job.note, "lyrics: LRCLIB (synced)");
        assert_eq!(job.rows.len(), 3, "the twin sits under its own line");
        assert_eq!(job.rows[1].text, "romaji:あのね");
        assert_eq!(job.rows[1].time, 1.5);
        assert_eq!(job.output, lrc::compose(&job.rows, false).unwrap());
        assert_eq!(job.output, "[00:01.50]あのね\n[00:01.50]romaji:あのね\n[00:03.00]plain english");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The transcribe tab's toggle turns nothing else off: a synced LRCLIB hit with
    /// the box unticked is the community's lines alone, no romaji pass at all.
    #[test]
    fn a_synced_hit_with_romaji_off_is_the_lines_alone() {
        let dir = scratch();
        let found = Found(Some(crate::lyrics::Found::Synced(vec![
            Line::new(1.5, "あのね".to_string()),
            Line::new(3.0, "plain english".to_string()),
        ])));
        let mut engine = Engine::looking_up(
            &dir,
            &NeverGpu,
            &FakeText,
            Some(&found),
            Arc::new(Registry::new()),
        )
        .expect("engine");
        let mut unticked = job();
        unticked.with_romaji = false;
        let id = engine.submit(unticked).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(job.rows.len(), 2, "no twin, and no second line");
        assert_eq!(job.output, "[00:01.50]あのね\n[00:03.00]plain english");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A twin the user's own file supplied is their text, so unticking the box must
    /// not delete it: only the twin we would generate is optional.
    #[test]
    fn a_supplied_twin_survives_the_toggle() {
        let dir = scratch();
        struct Paired;
        impl Text for Paired {
            fn needs_romaji(&self, text: &str) -> Result<bool, String> {
                Ok(text.contains('あ'))
            }
            fn to_romaji(&self, text: &str) -> Result<String, String> {
                Ok(format!("generated:{text}"))
            }
            fn split_pairs(
                &self,
                lines: &[String],
            ) -> Result<Vec<(String, Option<String>)>, String> {
                Ok(lines
                    .chunks(2)
                    .map(|pair| {
                        (
                            pair[0].clone(),
                            pair.get(1).cloned().filter(|twin| !twin.is_empty()),
                        )
                    })
                    .collect())
            }
            fn fill(&self, _: &[(String, f64)], _: bool) -> Result<Vec<(String, f64)>, String> {
                Ok(Vec::new())
            }
            fn read_lrc(&self, _: &Path) -> Result<Vec<Line>, String> {
                Ok(Vec::new())
            }
            fn parse_lyrics(&self, _: &Path) -> Result<Vec<String>, String> {
                Ok(vec!["あのね".to_string(), "anone".to_string()])
            }
        }
        struct Sung;
        impl Gpu for Sung {
            fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
                std::fs::write(target, b"wav").expect("a stem");
                Ok(target.to_path_buf())
            }
            fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
                Ok(("ja".to_string(), 1.0))
            }
            fn transcribe(
                &self,
                _: &Path,
                _: Option<&str>,
                _: &crate::Model,
                _: bool,
            ) -> Result<Vec<SpokenWord>, String> {
                Ok(vec![SpokenWord {
                    text: "あのね".to_string(),
                    start: 1.0,
                    end: 1.9,
                    probability: 1.0,
                    segment: 0,
                }])
            }
        }
        impl Separator for Sung {
            fn separate(&self, wav: &Path, _: &Path) -> Result<PathBuf, String> {
                Ok(wav.to_path_buf())
            }
        }
        let mut engine = Engine::new(&dir, &Sung, &Paired)
            .expect("engine")
            .with_separator(&Sung);
        let mut job = Job::new(Mode::Align);
        std::fs::write(dir.join("song.mp3"), b"ID3+dummy bytes").expect("song");
        job.source = Some(dir.join("song.mp3"));
        job.lyrics_path = Some(dir.join("song.lrc"));
        job.with_romaji = false;
        let id = engine.submit(job).id;
        engine.run_all();
        let job = engine.get(&id).expect("the job");

        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        let texts: Vec<&str> = job.rows.iter().map(|row| row.text.as_str()).collect();
        assert_eq!(
            texts,
            ["あのね", "anone"],
            "the user's own twin is kept, and nothing is generated"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A song that sings "wait for me".
    struct Words;
    impl Gpu for Words {
        fn decode(&self, _: &Path, target: &Path) -> Result<PathBuf, String> {
            std::fs::write(target, b"wav").expect("a stem");
            Ok(target.to_path_buf())
        }
        fn detect_language(&self, _: &Path, _model_id: &str) -> Result<(String, f64), String> {
            Ok(("en".to_string(), 1.0))
        }
        fn transcribe(
            &self,
            _: &Path,
            _: Option<&str>,
            _: &crate::Model,
            _: bool,
        ) -> Result<Vec<SpokenWord>, String> {
            // Eight bytes clears `MIN_STEM_BYTES`' cousin on the stem; the engine
            // only checks the cached size, and this is a fresh directory.
            Ok(vec![
                SpokenWord {
                    text: "wait".to_string(),
                    start: 1.0,
                    end: 1.4,
                    probability: 1.0,
                    segment: 0,
                },
                SpokenWord {
                    text: "for".to_string(),
                    start: 1.4,
                    end: 1.6,
                    probability: 1.0,
                    segment: 0,
                },
                SpokenWord {
                    text: "me".to_string(),
                    start: 1.6,
                    end: 1.9,
                    probability: 1.0,
                    segment: 0,
                },
            ])
        }
    }

    impl Separator for Words {
        fn separate(&self, wav: &Path, _: &Path) -> Result<PathBuf, String> {
            Ok(wav.to_path_buf())
        }
    }

    /// Untimed words are the align half's job: the words are the community's, the
    /// timing is the song's, and the note says which.
    #[test]
    fn a_plain_hit_is_timed_by_the_song() {
        let dir = scratch();
        let found = Found(Some(crate::lyrics::Found::Plain(vec![
            "wait".to_string(),
            "for me".to_string(),
        ])));
        let mut engine =
            Engine::looking_up(&dir, &Words, &FakeText, Some(&found), Arc::new(Registry::new()))
                .expect("engine")
                .with_separator(&Words);
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(job.note, "lyrics: LRCLIB (plain), timing from the song");
        assert_eq!(
            job.rows.iter().map(|row| row.text.as_str()).collect::<Vec<_>>(),
            ["wait", "for me"],
            "the community's words, not Whisper's"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A same-length song with the same title is a wrong guess of the lookup's. The
    /// user supplied no lyrics, so it must not fail their job (ADR-070).
    #[test]
    fn a_plain_hit_that_does_not_fit_falls_back_to_the_transcription() {
        let dir = scratch();
        let found = Found(Some(crate::lyrics::Found::Plain(vec![
            "zzzz qqqq xxxx".to_string(),
            "kkkk vvvv jjjj".to_string(),
        ])));
        let mut engine =
            Engine::looking_up(&dir, &Words, &FakeText, Some(&found), Arc::new(Registry::new()))
                .expect("engine")
                .with_separator(&Words);
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Done, "{}", job.error);
        assert_eq!(
            job.note,
            "lyrics: transcribed, the LRCLIB match did not fit the song"
        );
        assert_eq!(
            job.rows.iter().map(|row| row.text.as_str()).collect::<Vec<_>>(),
            ["wait for me"],
            "Whisper's words, none of the other song's"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The fallback is for our guess only: the user's own file still fails loudly.
    #[test]
    fn a_lyric_file_of_the_users_that_does_not_fit_still_fails() {
        let dir = scratch();
        let mut engine = Engine::new(&dir, &Words, &FakeText)
            .expect("engine")
            .with_separator(&Words);
        let mut job = job();
        job.mode = Mode::Align;
        let path = dir.join("other.txt");
        std::fs::write(&path, "zzzz qqqq xxxx").expect("lyrics");
        job.lyrics_path = Some(path);
        let id = engine.submit(job).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert!(job.error.starts_with("NoMatchError"), "{}", job.error);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// An instrumental record fails before Demucs, and says why.
    #[test]
    fn an_instrumental_record_fails_with_its_own_reason() {
        let dir = scratch();
        let found = Found(Some(crate::lyrics::Found::Instrumental));
        let mut engine =
            Engine::looking_up(&dir, &NeverGpu, &FakeText, Some(&found), Arc::new(Registry::new()))
                .expect("engine");
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert_eq!(
            job.error,
            "LRCLIB lists this track as instrumental, so there are no lyrics to time"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A miss is invisible: the job runs exactly as it did before the feature.
    #[test]
    fn a_miss_leaves_the_original_path_alone() {
        let dir = scratch();
        let found = Found(None);
        let mut engine =
            Engine::looking_up(&dir, &NeverGpu, &FakeText, Some(&found), Arc::new(Registry::new()))
                .expect("engine");
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert_eq!(
            job.error, "decode must not be reached",
            "the original path, starting at decode"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The CLI's constructor must never ask: its recorded cases run with no network.
    #[test]
    fn the_default_engine_does_not_look_anything_up() {
        let dir = scratch();
        let mut engine = Engine::new(&dir, &NeverGpu, &FakeText).expect("engine");
        let id = engine.submit(job()).id;
        engine.run_all();

        let job = engine.get(&id).expect("the job");
        assert_eq!(job.stage, Stage::Failed);
        assert_eq!(job.error, "decode must not be reached");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A title the user typed is already a title; stripping a suffix off it turns
    /// `Mr. Brightside` into `Mr` and asks about a different song. The stem rule
    /// belongs to a filename, and only to a filename.
    #[test]
    fn a_typed_title_is_asked_as_typed() {
        let dir = scratch();
        struct Asker(std::sync::Mutex<Vec<String>>);
        impl Lyrics for Asker {
            fn lookup(&self, artist: &str, title: &str, _: f64) -> Option<crate::lyrics::Found> {
                self.0
                    .lock()
                    .expect("lock")
                    .push(format!("{title}|{artist}"));
                None
            }
        }
        let asker = Asker(std::sync::Mutex::new(Vec::new()));
        let mut engine =
            Engine::looking_up(&dir, &NeverGpu, &FakeText, Some(&asker), Arc::new(Registry::new()))
                .expect("engine");
        let mut typed = job();
        typed.title = "Mr. Brightside".to_string();
        let id = engine.submit(typed).id;
        engine.run_all();

        assert_eq!(
            asker.0.lock().expect("lock").first(),
            Some(&"Mr. Brightside|".to_string()),
            "the typed title, not its first dot-separated word"
        );
        assert_eq!(engine.get(&id).expect("the job").stage, Stage::Failed);
        let _ = std::fs::remove_dir_all(dir);
    }
}
