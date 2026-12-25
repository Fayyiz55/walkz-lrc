//! The recorded CLI cases, run by `cargo test`.
//!
//! `rust/app-cases/*.toml` is the 253-case recording of the Python CLI: argv, exit
//! code, stdout, stderr and the files a run writes. `rust-anything app replay` is
//! what produced and checks it, and it is the authoritative gate — this test exists
//! so CI that has nothing but `cargo` still runs the cases, which is what `app lift`
//! would have written (`lift.rs:cases_test_rs`).
//!
//! # Why this is not plain `trycmd`
//!
//! The recording is normalized, and two of the normalizers cannot run inside
//! trycmd:
//!
//! * `progress` rewrites `\r<stage> <pct>%<padding>` to `\r[..]`, because the stage
//!   a run lands on is a race between the job and a 0.25 s poll. The recorded
//!   `.stderr` files hold the normalized `\r[..]`, so a raw text compare fails on
//!   every case with a progress line.
//! * `timestamps` rewrites clock times, which appear in a handful of messages.
//! * `traceback` collapses `Traceback (most recent call last):` and the indented
//!   frames under it to `[..]`. The port prints its own frame text, so the block is
//!   compared as a shape both sides agree on rather than the original's frames.
//!
//! The comparison itself is trycmd's: `[..]` in a recorded line matches any text on
//! that line. It is not decoration — the recording uses it for a heap address inside
//! ffmpeg's message, the traceback block, and the progress stage.
//!
//! So this test applies the progress normalizer to the binary's stderr before
//! comparing. It is deliberately a *coarser* check than `app replay`: trycmd
//! compares line by line, so it cannot pin the carriage returns inside a line.
//! `app replay` stays the gate; this is the CI floor.

use std::path::{Path, PathBuf};

/// The repository root, from this crate's manifest directory.
fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the repository root")
}

const STAGES: [&str; 9] = [
    "queued",
    "decoding",
    "separating",
    "detecting",
    "transcribing",
    "aligning",
    "building",
    "done",
    "failed",
];

/// `\r<stage> <pct>%<padding>` → `\r[..]`, as the replay's `progress` normalizer.
fn normalize_progress(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < chars.len() {
        if chars[at] == '\r'
            && let Some(span) = stage_span(&chars[at + 1..])
        {
            out.push_str("\r[..]");
            at += 1 + span;
            continue;
        }
        out.push(chars[at]);
        at += 1;
    }
    out
}

/// The replay's `progress` and `traceback` normalizers, in that order.
fn normalize_stderr(text: &str) -> String {
    strip_traceback(&normalize_progress(text))
}

/// Replace `Traceback (most recent call last):` and every indented line under it
/// with `[..]`, as the replay's `traceback` normalizer does.
///
/// The normalizer's substitution is `[..]` for *every* pattern, so the block does
/// not vanish — it collapses to the same placeholder the progress line uses. The
/// newline after `[..]` is the one that terminated the last frame, which the
/// regex leaves in place (`[^\n]*` stops before it).
fn strip_traceback(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_frames = false;
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches('\n');
        if body == "Traceback (most recent call last):" {
            in_frames = true;
            out.push_str("[..]\n");
            continue;
        }
        if in_frames && (body.starts_with(' ') || body.starts_with('\t')) {
            continue;
        }
        in_frames = false;
        out.push_str(line);
    }
    out
}

/// The length of a `stage SP digits % SP*` run at the start of `rest`, if there is one.
fn stage_span(rest: &[char]) -> Option<usize> {
    for stage in STAGES {
        let word: Vec<char> = stage.chars().collect();
        if rest.len() < word.len() + 1 || rest[..word.len()] != word[..] {
            continue;
        }
        let mut at = word.len();
        if rest[at] != ' ' {
            continue;
        }
        at += 1;
        let digits = rest[at..].iter().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 {
            continue;
        }
        at += digits;
        if rest.get(at) != Some(&'%') {
            continue;
        }
        at += 1;
        at += rest[at..].iter().take_while(|c| **c == ' ').count();
        return Some(at);
    }
    None
}

#[test]
fn recorded_cases() {
    let cases = repo().join("rust/app-cases");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&cases)
        .expect("the cases directory")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("toml"))
        .collect();
    paths.sort();

    let total = paths.len();

    // Each case is its own process in its own directory, so they run side by side;
    // one at a time took over six minutes on an M4. Half the cores, because a romaji
    // case is two processes: the binary and its sidecar.
    let workers = std::thread::available_parallelism()
        .map_or(1, |cores| cores.get() / 2)
        .clamp(1, 6);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut failures = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(path) = paths.get(at) else {
                            return failures;
                        };
                        failures.extend(run_case(&cases, path));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a worker"))
            .collect()
    });

    assert!(
        failures.is_empty(),
        "{} of {total} recorded cases differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Run one recorded case and describe every way it differs from the recording.
fn run_case(cases: &Path, path: &Path) -> Vec<String> {
    let mut failures = Vec::new();
    let name = path.file_stem().unwrap().to_string_lossy().into_owned();
    let text = std::fs::read_to_string(path).expect("the case file");
    let args = parse_args(&text);
    let expected_code: i32 = text
        .lines()
        .find_map(|line| line.strip_prefix("status.code = "))
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(0);

    // `fs.base` names the input directory the run may write to; without it the
    // run starts in an empty sandbox.
    let base = text
        .lines()
        .find_map(|line| line.strip_prefix("fs.base = "))
        .map(|value| value.trim().trim_matches('"').to_string());

    let scratch = std::env::temp_dir().join(format!("stt2lrc-case-{name}"));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).expect("the sandbox");
    if let Some(base) = &base {
        copy_tree(&cases.join(base), &scratch);
    }

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_stt2lrc"))
        .args(&args)
        .current_dir(&scratch)
        .output()
        .expect("running the binary");

    let code = output.status.code().unwrap_or(-1);
    let stderr = normalize_stderr(&String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    // The recorded file holds the original's own frames; the replay normalizes
    // both sides, so this does too.
    let recorded_err = normalize_stderr(
        &std::fs::read_to_string(path.with_extension("stderr")).unwrap_or_default(),
    );
    let recorded_out = std::fs::read_to_string(path.with_extension("stdout")).unwrap_or_default();

    if code != expected_code {
        failures.push(format!("{name}: exit {code}, expected {expected_code}"));
    }
    if !text_matches(&recorded_err, &stderr) {
        failures.push(format!(
            "{name}: stderr differs\n  want: {:?}\n  got:  {:?}",
            trim_trailing(&recorded_err),
            trim_trailing(&stderr)
        ));
    }
    if !text_matches(&recorded_out, &stdout) {
        failures.push(format!("{name}: stdout differs"));
    }
    // A recorded `.out` directory is the file set the run wrote: compare each.
    let out_dir = path.with_extension("out");
    if out_dir.is_dir() {
        for entry in std::fs::read_dir(&out_dir).expect("the out dir").flatten() {
            let file = entry.path();
            let want = std::fs::read(&file).expect("the recorded file");
            let got_path = scratch.join(file.file_name().unwrap());
            match std::fs::read(&got_path) {
                Ok(got) if got == want => {}
                Ok(_) => failures.push(format!(
                    "{name}: {} differs from the recording",
                    file.file_name().unwrap().to_string_lossy()
                )),
                Err(_) => failures.push(format!(
                    "{name}: did not write {}",
                    file.file_name().unwrap().to_string_lossy()
                )),
            }
        }
    }

    let _ = std::fs::remove_dir_all(&scratch);
    failures
}

/// The `args = [...]` array from a case file.
fn parse_args(text: &str) -> Vec<String> {
    let line = text
        .lines()
        .find(|line| line.starts_with("args = ["))
        .unwrap_or("args = []");
    let inner = line.trim_start_matches("args = [").trim_end_matches(']');
    let mut args = Vec::new();
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '"' {
            continue;
        }
        let mut word = String::new();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => {
                    if let Some(escaped) = chars.next() {
                        word.push(escaped);
                    }
                }
                other => word.push(other),
            }
        }
        args.push(word);
    }
    args
}

/// Compare as the replay does: whitespace at the very end is not part of the contract.
fn trim_trailing(text: &str) -> &str {
    text.trim_end_matches(['\n', '\r', ' '])
}

/// trycmd's matching, which is what the replay compares with: `[..]` inside a line
/// matches any text, and a line that is exactly `...` matches any number of lines.
///
/// The recorded files use `[..]` for things that cannot be pinned — a heap address
/// inside ffmpeg's message, the frames of a traceback, the stage a progress poll
/// landed on — so an exact compare here fails 200 of the 253 for reasons that are
/// the recording's own design. `[..]` is therefore not text to match literally.
fn text_matches(expected: &str, actual: &str) -> bool {
    let e: Vec<&str> = trim_trailing(expected).lines().collect();
    let a: Vec<&str> = trim_trailing(actual).lines().collect();
    let m = a.len();
    let mut next = vec![false; m + 1];
    next[m] = true;
    for line in e.iter().rev() {
        let mut cur = vec![false; m + 1];
        for j in (0..=m).rev() {
            cur[j] = if *line == "..." {
                next[j] || (j < m && cur[j + 1])
            } else {
                j < m && line_matches(line, a[j]) && next[j + 1]
            };
        }
        next = cur;
    }
    next[0]
}

/// One line: split the expected text on `[..]` and require the pieces in order.
fn line_matches(expected: &str, actual: &str) -> bool {
    if !expected.contains("[..]") {
        return expected == actual;
    }
    let parts: Vec<&str> = expected.split("[..]").collect();
    let Some(rest) = actual.strip_prefix(parts[0]) else {
        return false;
    };
    let Some(mut rest) = rest.strip_suffix(parts[parts.len() - 1]) else {
        return false;
    };
    for mid in &parts[1..parts.len() - 1] {
        match rest.find(mid) {
            Some(at) => rest = &rest[at + mid.len()..],
            None => return false,
        }
    }
    true
}

fn copy_tree(from: &Path, to: &Path) {
    let Ok(entries) = std::fs::read_dir(from) else {
        return;
    };
    for entry in entries.flatten() {
        let src = entry.path();
        let dst = to.join(entry.file_name());
        if src.is_dir() {
            std::fs::create_dir_all(&dst).unwrap();
            copy_tree(&src, &dst);
        } else {
            let _ = std::fs::copy(&src, &dst);
        }
    }
}
