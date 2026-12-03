//! The CLI half of the front door: three modes over one engine.
//!
//! Port of `src/stt2lrc/cli.py`. The binary is also the server (ADR-018); `PORT` in
//! the environment selects that, so this module only ever sees the CLI case.
//!
//! # Why the argument parser is hand-written
//!
//! The original uses `argparse`, and 140 of the recorded cases exit 2. Not one of
//! them is argparse's own usage text: every exit-2 case is a `_die`, which the code
//! reaches *after* parsing. So the contract that is actually recorded is:
//!
//! * the flags, their spellings and which take a value;
//! * what `--romaji`/`--lyrics`/`-o` mean, and that `-o ''` is a real path (it
//!   becomes `.`, which is a directory, and that is a traceback case);
//! * the messages `_die` prints.
//!
//! clap's usage and error text is not argparse's, and nothing compares it, so
//! reimplementing the formatter would be work whose output no test reads. What is
//! reimplemented is the *parsing* behaviour that the cases do pin: `--flag value`,
//! `--flag=value` for the long forms that take one, `-o` with a value, and
//! last-one-wins for a repeated flag, which is argparse's default.
//!
//! # What the progress line is, and is not
//!
//! `_finish` polls the job and rewrites one line with a carriage return:
//! `\r<stage> <percent>%<padding>` then, on the next change, `\r` again. The
//! recorded stderr therefore holds whatever stage the job was in when the poll
//! landed — for the romaji cases that is a single `built` state, because the work
//! takes less than one 0.25 s sleep. That timing is not reproducible and the replay
//! config normalises it (`normalizers.progress`); what *is* reproducible, and what
//! this port must match exactly, is the clearing write and everything after it.

use std::ffi::OsString;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use jobs_rs::engine::Engine;
use jobs_rs::{Job, Mode, Model, Stage};
use lrc_rs::port as lrc;

use crate::backend::SidecarBackend;
use crate::config;

/// The suffixes `cli.py` accepts, exactly: `audio.AUDIO_SUFFIXES`.
const AUDIO_SUFFIXES: [&str; 14] = [
    ".mp3", ".m4a", ".mp4", ".aac", ".flac", ".wav", ".wv", ".dsf", ".dff", ".ogg", ".opus",
    ".aiff", ".aif", ".wma",
];

/// The lyric suffixes `_romaji_mode` accepts.
const LYRIC_SUFFIXES: [&str; 4] = [".lrc", ".txt", ".srt", ".text"];

/// The progress line's width. `f"\r{current:<24}"` and `"\r" + " " * 24 + "\r"`.
const PROGRESS_WIDTH: usize = 24;

/// The original's parser, as the fields the three modes read.
#[derive(Clone, Debug, Default)]
pub struct Args {
    pub audio: Option<PathBuf>,
    pub lyrics: Option<PathBuf>,
    pub romaji: Option<PathBuf>,
    pub replace: bool,
    pub out: Option<PathBuf>,
    pub lang: String,
    pub stdout: bool,
    pub json: bool,
    pub keep_rows: Option<PathBuf>,
    pub workdir: PathBuf,
    /// `--model`: the checkpoint this run asks for. `None` means "resolve it",
    /// which is `STT2LRC_MODEL`, then the config file, then `large-v3` (ADR-062).
    pub model: Option<Model>,
    /// `--no-separate`: transcribe the decoded song rather than a vocal stem.
    ///
    /// The reach story's first half (ADR-058): Demucs is the expensive stage, and a
    /// machine with no card can skip it and still get a sheet.
    pub no_separate: bool,
}

/// What the parser decided.
///
/// `Help` and `Bad` are the two cases where argparse writes to stderr itself.
/// Neither is recorded (see the module doc), so they carry argparse's own exit
/// codes and a message in its shape rather than its exact formatting.
pub enum Parsed {
    Args(Box<Args>),
    /// `--help`: the usage block was printed, exit 0.
    Help,
    /// A parser error: one line of message, exit 2.
    Bad(String),
}

/// Parse `argv` the way `cli.py`'s parser does for the inputs that are recorded.
///
/// The one behavioural rule worth naming: a positional argument is the song, and
/// argparse accepts it before, between or after the flags. So `-o out.lrc song.mp3`
/// and `song.mp3 -o out.lrc` are the same invocation, and a port that required the
/// song first would fail a quarter of the cases.
pub fn parse(argv: &[OsString]) -> Parsed {
    let mut args = Args {
        lang: "auto".to_string(),
        workdir: std::env::var_os("STT2LRC_WORK")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("./work")),
        ..Args::default()
    };
    let mut index = 0;
    while index < argv.len() {
        let word = argv[index].to_string_lossy().into_owned();
        // `--out=x` is argparse's spelling for the long forms; `-o=x` is not, so the
        // split is applied only when the word starts with `--`.
        let (flag, inline) = match word.split_once('=') {
            Some((head, tail)) if head.starts_with("--") => {
                (head.to_string(), Some(tail.to_string()))
            }
            _ => (word.clone(), None),
        };

        match flag.as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                return Parsed::Help;
            }
            "--lyrics" | "-l" => match value(argv, &mut index, &inline, &flag) {
                Ok(value) => args.lyrics = Some(as_path(value)),
                Err(message) => return Parsed::Bad(message),
            },
            "--romaji" => match value(argv, &mut index, &inline, &flag) {
                Ok(value) => args.romaji = Some(as_path(value)),
                Err(message) => return Parsed::Bad(message),
            },
            "--out" | "-o" => match value(argv, &mut index, &inline, &flag) {
                // `-o ''` is a real argument, and `Path('')` is `.`, which is a
                // directory. Three recorded cases depend on that reaching write_bytes
                // rather than being rejected here.
                Ok(value) => args.out = Some(as_path(value)),
                Err(message) => return Parsed::Bad(message),
            },
            "--lang" => match value(argv, &mut index, &inline, &flag) {
                // `choices=("ja", "en", "auto")`: anything else is argparse's own
                // error, which no case records.
                Ok(value) if matches!(value.as_str(), "ja" | "en" | "auto") => args.lang = value,
                Ok(value) => {
                    return Parsed::Bad(format!(
                        "argument --lang: invalid choice: '{value}' (choose from 'ja', 'en', 'auto')"
                    ));
                }
                Err(message) => return Parsed::Bad(message),
            },
            "--keep-rows" => match value(argv, &mut index, &inline, &flag) {
                Ok(value) => args.keep_rows = Some(as_path(value)),
                Err(message) => return Parsed::Bad(message),
            },
            "--workdir" => match value(argv, &mut index, &inline, &flag) {
                Ok(value) => args.workdir = as_path(value),
                Err(message) => return Parsed::Bad(message),
            },
            "--replace" => args.replace = true,
            "--stdout" => args.stdout = true,
            "--json" => args.json = true,
            "--no-separate" => args.no_separate = true,
            "--model" => match value(argv, &mut index, &inline, &flag) {
                Ok(value) => match Model::parse(&value) {
                    Some(model) => args.model = Some(model),
                    None => {
                        return Parsed::Bad(format!(
                            "argument --model: invalid choice: '{value}' (choose from 'small', 'medium', 'large-v3')"
                        ));
                    }
                },
                Err(message) => return Parsed::Bad(message),
            },
            other if other.starts_with('-') && other != "-" => {
                return Parsed::Bad(format!("unrecognized arguments: {other}"));
            }
            _ => {
                // A positional: the song. A second one is argparse's error, which no
                // case records; keeping the first is the safer reading, since the
                // original would have refused to run at all.
                if args.audio.is_none() {
                    args.audio = Some(as_path(word));
                }
            }
        }
        index += 1;
    }
    Parsed::Args(Box::new(args))
}

/// The value for a flag: the inline half of `--flag=value`, else the next word.
///
/// `*index` is advanced over the consumed word so the caller's loop does not see it
/// as a positional — which is the bug a naive implementation has on `-o out.lrc`.
fn value(
    argv: &[OsString],
    index: &mut usize,
    inline: &Option<String>,
    flag: &str,
) -> Result<String, String> {
    if let Some(value) = inline {
        return Ok(value.clone());
    }
    *index += 1;
    argv.get(*index)
        .map(|word| word.to_string_lossy().into_owned())
        .ok_or_else(|| missing_value(flag))
}

/// A path argument, the way `argparse` with `type=Path` builds one.
///
/// `Path("")` is `Path(".")` in Python — the empty string has no components, and
/// `PurePath` answers with the current directory. That matters twice: it is what
/// `-o ''` prints in an error message (`.`, not nothing), and it is why `-o ''`
/// raises `IsADirectoryError` rather than `FileNotFoundError`. Both are recorded.
fn as_path(value: String) -> PathBuf {
    if value.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(value)
    }
}

/// `error: argument --flag: expected one argument`, in argparse's wording.
fn missing_value(flag: &str) -> String {
    format!("argument {flag}: expected one argument")
}

/// `--help`, in the original's shape. Not compared by any case; it exists so the
/// flag does not silently do nothing.
fn usage() -> String {
    let mut out = String::new();
    out.push_str("usage: stt2lrc [-h] [-l LYRICS] [--romaji LRC] [--replace] [-o OUT]\n");
    out.push_str("               [--lang {ja,en,auto}] [--stdout] [--json]\n");
    out.push_str("               [--keep-rows KEEP_ROWS] [--workdir WORKDIR]\n");
    out.push_str("               [--model {small,medium,large-v3}] [--no-separate]\n");
    out.push_str("               [audio]\n\n");
    out.push_str(
        "Turn one audio file into a .lrc, or add romaji to a .lrc you already have.\n\n\
         positional arguments:\n\
         \x20 audio                 the song (mp3, m4a, flac, wav, wv, dsf, ...)\n\n\
         options:\n\
         \x20 -h, --help            show this help message and exit\n\
         \x20 -l LYRICS, --lyrics LYRICS\n\
         \x20                       a lyric file to align instead of transcribing\n\
         \x20                       (plain text, lrc or srt)\n\
         \x20 --romaji LRC          fill missing romaji into a .lrc that already has\n\
         \x20                       timestamps (no audio needed)\n\
         \x20 --replace             with --romaji, rewrite romaji lines the file already\n\
         \x20                       has\n\
         \x20 -o OUT, --out OUT     output .lrc path (default: alongside the input)\n\
         \x20 --lang {ja,en,auto}   force a language instead of detecting it (default:\n\
         \x20                       auto)\n\
         \x20 --stdout              print the .lrc instead of writing it\n\
         \x20 --json                print the job as JSON, rows included\n\
         \x20 --keep-rows KEEP_ROWS\n\
         \x20                       also save the rows as JSON\n\
         \x20 --workdir WORKDIR     scratch and cache directory (default: ./work)\n\
         \x20 --model {small,medium,large-v3}\n\
         \x20                       whisper checkpoint; small is the CPU fast mode,\n\
         \x20                       medium measured slower than large-v3 (ADR-062)\n\
         \x20                       (default: large-v3, or what `stt2lrc setup` stored)\n\
         \x20 --no-separate         transcribe the song itself instead of a vocal stem:\n\
         \x20                       skips Demucs, the slow stage on a machine with no card\n",
    );
    out
}

/// Run one CLI invocation. Returns the process exit code.
pub fn run(argv: Vec<OsString>) -> i32 {
    let args = match parse(&argv) {
        Parsed::Args(args) => args,
        // `--help` already printed its block and asks for exit 0; everything else is
        // one of argparse's own errors, which exit 2.
        Parsed::Help => return 0,
        Parsed::Bad(message) => return die(&message, 2),
    };

    if args.romaji.is_some() {
        return romaji_mode(&args);
    }

    let Some(audio) = args.audio.clone() else {
        return die("give me a song, or use --romaji on a lyric file", 2);
    };
    if !audio.is_file() {
        return die(&format!("no such file: {}", audio.display()), 2);
    }
    if !suffix_allowed(&audio, &AUDIO_SUFFIXES) {
        return die(
            &format!(
                "{} is not an audio format we handle",
                suffix_or_none(&audio)
            ),
            2,
        );
    }
    if let Some(lyrics) = args.lyrics.as_ref()
        && !lyrics.is_file()
    {
        return die(&format!("no such lyric file: {}", lyrics.display()), 2);
    }

    // `audio.probe` before the engine: it is the cheap check that turns an
    // undecodable upload into one line rather than a GPU run that fails later.
    let name = file_name(&audio);
    let info = match audio_rs::port::probe(&name, &audio.to_string_lossy()) {
        Ok(info) => info,
        Err(error) => return die(&error.0, 2),
    };
    eprintln!(
        "{}  {:.1} min  {}  {} Hz  {} ch",
        name,
        info.duration / 60.0,
        info.codec,
        info.sample_rate,
        info.channels
    );

    let mode = if args.lyrics.is_some() {
        Mode::Align
    } else {
        Mode::Transcribe
    };
    let backend = SidecarBackend::with_defaults();
    let mut engine = match Engine::new(&args.workdir, &backend, &backend) {
        Ok(engine) => {
            if args.no_separate {
                engine
            } else {
                engine.with_separator(&backend)
            }
        }
        Err(error) => {
            backend.stop();
            return die(&error.0, 2);
        }
    };
    let mut job = Job::new(mode);
    job.source = Some(audio.clone());
    job.lyrics_path = args.lyrics.clone();
    job.model = config::resolve(args.model.clone());
    job.separated = !args.no_separate;
    job.language = if args.lang == "auto" {
        None
    } else {
        Some(args.lang.clone())
    };
    // `title=args.audio.stem`: the export name comes from the song, not the file path.
    job.title = jobs_rs::py_stem(&audio);

    let code = finish(&args, &mut engine, job, &audio.with_extension("lrc"));
    backend.stop();
    code
}

/// `_romaji_mode`: add the missing twins to a lyric file that is already timed.
fn romaji_mode(args: &Args) -> i32 {
    let Some(path) = args.romaji.clone() else {
        return die("give me a song, or use --romaji on a lyric file", 2);
    };
    if !path.is_file() {
        return die(&format!("no such lyric file: {}", path.display()), 2);
    }
    if !suffix_allowed(&path, &LYRIC_SUFFIXES) {
        return die(&format!("{} is not a lyric file", suffix_or_none(&path)), 2);
    }

    let backend = SidecarBackend::with_defaults();
    let mut engine = match Engine::new(&args.workdir, &backend, &backend) {
        Ok(engine) => engine,
        Err(error) => {
            backend.stop();
            return die(&error.0, 2);
        }
    };
    let mut job = Job::new(Mode::Romaji);
    job.lyrics_path = Some(path.clone());
    job.title = jobs_rs::py_stem(&path);
    job.replace_romaji = args.replace;
    // Text only: no decode, no separation, and no checkpoint is loaded. Setting them
    // explicitly keeps the job honest about what it did rather than relying on the
    // constructor's defaults to be the right ones for this mode.
    job.separated = false;

    // Printed before the job runs: the note is about the arguments, not the result.
    if args.lyrics.is_some() {
        eprintln!("note: --lyrics is ignored with --romaji");
    }
    let code = finish(args, &mut engine, job, &path.with_extension("romaji.lrc"));
    backend.stop();
    code
}

/// `_finish`: wait, report, and write the result the same way for every mode.
///
/// `job` is moved into the engine by `submit`, so the id is what this function
/// polls. The progress line is written to stderr only when it is a terminal: the
/// recorded cases capture stderr (which is a pipe), and CPython's own `\r` chunks
/// are what they hold, so the port writes the same bytes either way. The terminal
/// check that matters is the opposite one — a pipe must still receive them, because
/// `_finish` does not guard on `isatty`.
fn finish(args: &Args, engine: &mut Engine, job: Job, fallback: &Path) -> i32 {
    let job_id = engine.submit(job).id;

    // One poll, then run. The original sleeps 0.25 s in a thread; here the work is
    // synchronous, so the line is emitted for the stage the job is in when it is
    // first observed and the clear follows the run. That is one progress chunk,
    // which is what the recorded romaji cases hold.
    let queued = engine
        .get(&job_id)
        .map(|job| job.stage)
        .unwrap_or(Stage::Queued);
    write_progress(queued);

    engine.run_all();

    // `print("\r" + " " * 24 + "\r", end="")`: the clear, byte for byte.
    eprint!("\r{}\r", " ".repeat(PROGRESS_WIDTH));

    let Some(job) = engine.get(&job_id) else {
        return die("unknown job", 2);
    };
    if job.stage == Stage::Failed {
        return die(&job.error, 2);
    }

    for warning in &job.warnings {
        eprintln!("warning: {warning}");
    }

    match lrc::validate(&job.rows) {
        Ok(problems) if !problems.is_empty() => {
            eprintln!(
                "note: {} format problem(s), first: {}",
                problems.len(),
                problems[0]
            );
        }
        _ => {}
    }
    if !job.detected_language.is_empty() {
        eprintln!(
            "language: {} ({:.0}%)",
            job.detected_language,
            job.language_probability * 100.0
        );
    }
    if !job.note.is_empty() {
        eprintln!("{}", job.note);
    }

    if args.json {
        println!("{}", jobs_rs::dump(&job));
    } else if args.stdout {
        // `print(job.output)` adds the newline the `.lrc` itself never carries.
        println!("{}", job.output);
    } else {
        let target = args.out.clone().unwrap_or_else(|| fallback.to_path_buf());
        // `target.write_bytes(...)`: an uncaught `IsADirectoryError` on a directory
        // path is a recorded case, so the failure is reported rather than swallowed.
        if let Err(error) = std::fs::write(&target, job.output.as_bytes()) {
            return uncaught_write(&target, &error);
        }
        eprintln!("{} lines -> {}", job.rows.len(), target.display());
    }

    if let Some(keep) = args.keep_rows.as_ref()
        && let Err(error) = std::fs::write(keep, jobs_rs::dump(&job).as_bytes())
    {
        return uncaught_write(keep, &error);
    }
    0
}

/// The `\r<stage> <percent>%` chunk, padded to the width the original pads to.
fn write_progress(stage: Stage) {
    let text = format!("{} {}%", stage.as_str(), stage.progress());
    eprint!("\r{text:<PROGRESS_WIDTH$}");
    let _ = std::io::stderr().flush();
}

/// An uncaught write failure, in the shape CPython produces.
///
/// The original does not catch this: `pathlib` raises `IsADirectoryError` and the
/// interpreter prints a traceback and exits 1. A Rust binary cannot print CPython's
/// frame list, so the traceback *block* is what the replay normaliser collapses
/// (`rust/app-cases/rust-anything.cli.json`); the exception line, which names the
/// errno and the path, is still compared byte for byte. Printing it in that form is
/// therefore the honest choice: it keeps the part a user reads.
fn uncaught_write(target: &Path, error: &std::io::Error) -> i32 {
    let errno = error.raw_os_error().unwrap_or(21);
    let kind = match error.kind() {
        std::io::ErrorKind::IsADirectory => "IsADirectoryError",
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        _ => "OSError",
    };
    // `Path('')` is `.`, and that is the path CPython names in the message.
    let shown = if target.as_os_str().is_empty() {
        ".".to_string()
    } else {
        target.display().to_string()
    };
    eprintln!("Traceback (most recent call last):");
    eprintln!("  File \"<stt2lrc>\", line 1, in <module>");
    eprintln!(
        "{kind}: [Errno {errno}] {}: '{shown}'",
        strerror_without_errno(error)
    );
    1
}

/// `strerror` without the errno suffix, which CPython formats itself.
fn strerror_without_errno(error: &std::io::Error) -> String {
    let text = error.to_string();
    // `std::io::Error`'s Display for an OS error is `"Is a directory (os error 21)"`.
    match text.rfind(" (os error ") {
        Some(index) => text[..index].to_string(),
        None => text,
    }
}

/// `print(f"error: {message}", file=sys.stderr)` and the exit code.
fn die(message: &str, code: i32) -> i32 {
    eprintln!("error: {message}");
    code
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `path.suffix.lower() in allowed`.
///
/// Python's `suffix` is `""` when there is none, and `"" not in (...)` is `False`,
/// so a file called `song` is rejected with "no extension is not an audio format".
fn suffix_allowed(path: &Path, allowed: &[&str]) -> bool {
    let suffix = python_suffix(path);
    if suffix.is_empty() {
        return false;
    }
    let lower = suffix.to_lowercase();
    allowed.iter().any(|candidate| *candidate == lower)
}

/// `Path.suffix` — `.gz` for `a.tar.gz`, `""` for `a` and for a trailing dot.
fn python_suffix(path: &Path) -> String {
    jobs_rs::py_suffix(path)
}

/// `f"{path.suffix or 'no extension'}"`.
fn suffix_or_none(path: &Path) -> String {
    let suffix = python_suffix(path);
    if suffix.is_empty() {
        "no extension".to_string()
    } else {
        suffix
    }
}

/// Whether this invocation is the server rather than the CLI.
pub fn is_server() -> bool {
    std::env::var_os("PORT").is_some()
}

/// The entry point `main` calls.
///
/// There is no kill switch and no fallback path (ADR-021, ADR-022): the CLI is
/// answered in Rust, so `RUST_ANYTHING_UNIT_CLI` and the console script it pointed
/// at are gone. The replay still counts fallbacks, because the harness needs a
/// build that reports *zero* rather than one that never says — but the only thing
/// that could write a line is a route that no longer exists.
pub fn dispatch(argv: Vec<OsString>) -> i32 {
    // A terminal check that changes nothing today, but records the intent: the
    // progress line is written whether or not stderr is a tty, because `_finish`
    // does not test for one and the recorded bytes include it.
    let _ = std::io::stderr().is_terminal();
    run(argv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_args(words: &[&str]) -> Args {
        let argv: Vec<OsString> = words.iter().map(|word| word.into()).collect();
        match parse(&argv) {
            Parsed::Args(args) => *args,
            _ => panic!("expected a parsed invocation: {words:?}"),
        }
    }

    #[test]
    fn the_new_flags_are_optional_and_default_to_the_old_behaviour() {
        let args = parse_args(&["song.mp3"]);
        assert_eq!(args.model, None, "resolution is the resolver's job");
        assert!(!args.no_separate, "separation stays on by default");
    }

    #[test]
    fn model_accepts_its_three_spellings_and_rejects_the_rest() {
        assert_eq!(parse_args(&["--model", "small", "s.mp3"]).model, Some(Model::Small));
        assert_eq!(parse_args(&["--model=medium", "s.mp3"]).model, Some(Model::Medium));
        assert_eq!(parse_args(&["--model", "large", "s.mp3"]).model, Some(Model::LargeV3));
        let argv: Vec<OsString> = ["--model", "enormous", "s.mp3"]
            .iter()
            .map(|word| word.into())
            .collect();
        match parse(&argv) {
            Parsed::Bad(message) => assert!(message.contains("invalid choice"), "{message}"),
            _ => panic!("an unknown size is a parser error"),
        }
    }

    /// `--no-separate` takes no value, so the word after it is the song.
    #[test]
    fn no_separate_does_not_swallow_the_song() {
        let args = parse_args(&["--no-separate", "song.mp3"]);
        assert!(args.no_separate);
        assert_eq!(args.audio, Some(PathBuf::from("song.mp3")));
    }

    /// The flags are new, so no recorded case pins them; the positional rule they
    /// must not break is the one the parser's doc names.
    #[test]
    fn the_song_may_still_come_first() {
        let args = parse_args(&["song.mp3", "--model", "small", "--no-separate"]);
        assert_eq!(args.audio, Some(PathBuf::from("song.mp3")));
        assert_eq!(args.model, Some(Model::Small));
        assert!(args.no_separate);
    }
}
