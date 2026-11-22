//! LRCLIB: a community lyric database, asked before the GPU is spent.
//!
//! Whisper's ceiling is what it manages to hear — a stanza it misses cannot be
//! timed by any aligner — so published lyrics are better input than a machine's
//! hearing. LRCLIB (`lrclib.net`) hands them over without a key.
//!
//! Two things about the shape of the call are not obvious:
//!
//! * **`/api/search`, never `/api/get`.** `get` wants an exact track *and* artist
//!   and 404s on real tags: this repo's own `samples/m2-ja` is tagged
//!   `Leo/need` / `Tale of the Deep-sea Lily (feat. …)` and `get` finds nothing,
//!   while `search` with the title cut at its bracket finds exactly the right
//!   record. Search is a substring match, which is the tolerance tags need.
//! * **Nothing here may fail.** Offline, a timeout, a 404, a 429 and a garbled
//!   body all answer `None`, and the job carries on down its original path. The
//!   lookup is an optimisation; it must never fail or stall a song.

use std::path::Path;
use std::time::Duration;

use lrc_rs::port::{self as lrc, Line};

/// What a lookup found.
#[derive(Clone, Debug, PartialEq)]
pub enum Found {
    /// Timed lines, ready to compose as they are.
    Synced(Vec<Line>),
    /// Untimed words: the align pipeline supplies the timing.
    Plain(Vec<String>),
    /// The record says the track carries no vocals.
    Instrumental,
}

/// The seam, so both hit paths are testable without a network.
pub trait Lyrics: Send + Sync {
    /// `None` when there is no usable record: no match, or any failure at all.
    fn lookup(&self, artist: &str, title: &str, duration: f64) -> Option<Found>;
}

impl std::fmt::Debug for dyn Lyrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<Lyrics>")
    }
}

/// How far a record's duration may be from the file's before it is a different
/// version. LRCLIB documents ±2 s itself, and the row editor is the backstop.
const WINDOW: f64 = 2.0;

/// Long enough for a slow connection, short enough that a job waits no more than
/// a few seconds on a lookup that will not happen.
const TIMEOUT: Duration = Duration::from_secs(6);

/// LRCLIB asks clients to identify themselves.
const AGENT: &str = "stt2lrc/0.1";

const ENDPOINT: &str = "https://lrclib.net/api/search";

/// The real client. Zero-sized: the agent is built per call, which costs a TLS
/// handshake against a transcription that costs minutes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lrclib;

/// The one shared instance, so a caller can write `&LRCLIB` without a local.
pub static LRCLIB: Lrclib = Lrclib;

impl Lyrics for Lrclib {
    fn lookup(&self, artist: &str, title: &str, duration: f64) -> Option<Found> {
        find(search, artist, title, duration)
    }
}

/// The attempt ladder, with the searcher passed in so it can be tested.
///
/// Two attempts, in this order, and the second only runs when the first *answered*
/// with no usable record: real tags carry feature credits and an artist spelling
/// LRCLIB does not, and cutting both is what turns a findable song into an empty
/// result. A first search whose records are all the wrong version must fall through
/// too — that is a miss, not an answer.
///
/// `None` from the searcher is a transport failure (offline, timeout, 404, 429),
/// and it ends the ladder rather than doubling the wait: retrying a dead network
/// would make each job pay the six-second budget twice.
fn find(
    search: impl Fn(&str, &str) -> Option<Vec<Record>>,
    artist: &str,
    title: &str,
    duration: f64,
) -> Option<Found> {
    let cut = cut_at_bracket(title);
    let mut attempts = vec![(title.to_string(), artist.to_string())];
    if cut != title || !artist.is_empty() {
        attempts.push((cut, String::new()));
    }
    for (track, who) in attempts {
        let records = search(&track, &who)?;
        if let Some(found) = pick(records, duration) {
            return Some(found);
        }
    }
    None
}

/// A tag title with its credits cut off: `(feat. …)`, `[Remastered]`, `(Live)`.
fn cut_at_bracket(title: &str) -> String {
    match title.find(['(', '[']) {
        Some(end) => title[..end].trim().to_string(),
        None => title.trim().to_string(),
    }
}

/// The metadata a lookup is asked about.
pub struct Query {
    pub artist: String,
    pub title: String,
    pub duration: f64,
}

/// Tags first, then the name the file was uploaded under.
///
/// `named` is the song's stem, without a suffix — for a transcribe job that is the
/// uploaded filename's, so `Artist - Title.mp3` is read the way music players do.
pub fn query(source: &Path, named: &str) -> Query {
    let tags = audio_rs::port::tags(&source.to_string_lossy());
    let (artist, title) = match named.split_once(" - ") {
        Some((artist, rest)) => (artist.trim().to_string(), rest.trim().to_string()),
        None => (String::new(), named.trim().to_string()),
    };
    let prefer = |tag: String, other: String| if tag.is_empty() { other } else { tag };
    Query {
        artist: prefer(tags.artist, artist),
        title: prefer(tags.title, title),
        duration: tags.duration,
    }
}

/// One record, as much of it as this needs.
#[derive(serde::Deserialize)]
struct Record {
    #[serde(default)]
    instrumental: bool,
    /// `null` on some records; treated as "no evidence of which version".
    duration: Option<f64>,
    #[serde(rename = "plainLyrics")]
    plain: Option<String>,
    #[serde(rename = "syncedLyrics")]
    synced: Option<String>,
}

fn search(track: &str, artist: &str) -> Option<Vec<Record>> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(TIMEOUT))
        .user_agent(AGENT)
        // A 404 or a 429 is an answer, not a transport failure.
        .http_status_as_error(false)
        .build()
        .new_agent();
    let mut request = agent.get(ENDPOINT).query("track_name", track);
    if !artist.is_empty() {
        request = request.query("artist_name", artist);
    }
    let mut response = request.call().ok()?;
    if response.status().as_u16() != 200 {
        return None;
    }
    let body = response.body_mut().read_to_string().ok()?;
    serde_json::from_str(&body).ok()
}

/// Closest duration inside the window wins; a timed record breaks an exact tie.
fn pick(records: Vec<Record>, duration: f64) -> Option<Found> {
    let mut near: Vec<Record> = records
        .into_iter()
        .filter(|record| record.duration.is_some_and(|at| (at - duration).abs() <= WINDOW))
        .collect();
    near.sort_by(|a, b| {
        let left = (a.duration.unwrap_or_default() - duration).abs();
        let right = (b.duration.unwrap_or_default() - duration).abs();
        left.partial_cmp(&right)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.synced.is_some().cmp(&a.synced.is_some()))
    });
    near.into_iter().find_map(found_of)
}

fn found_of(record: Record) -> Option<Found> {
    if record.instrumental {
        return Some(Found::Instrumental);
    }
    if let Some(text) = record.synced.as_deref() {
        // Real bodies carry `[00:10.40] ` — a tag and one space — which parses to
        // an empty line that would compose as a bare timestamp.
        let lines: Vec<Line> = lrc::parse(text)
            .into_iter()
            .filter(|line| !line.text.trim().is_empty())
            .collect();
        if !lines.is_empty() {
            return Some(Found::Synced(lines));
        }
    }
    let plain: Vec<String> = record
        .plain
        .as_deref()
        .map(|text| {
            text.lines()
                .map(|line| line.trim().to_string())
                .filter(|line| !line.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if plain.is_empty() { None } else { Some(Found::Plain(plain)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(json: &str) -> Record {
        serde_json::from_str(json).expect("a record")
    }

    #[test]
    fn a_title_loses_its_credits_and_nothing_else() {
        assert_eq!(
            cut_at_bracket("Tale of the Deep-sea Lily (feat. 星乃一歌 & Hatsune Miku)"),
            "Tale of the Deep-sea Lily"
        );
        assert_eq!(cut_at_bracket("Song [Remastered]"), "Song");
        assert_eq!(cut_at_bracket("  Plain Title  "), "Plain Title");
        // A bracket at the front would cut everything; the trim is the guard.
        assert_eq!(cut_at_bracket("(Intro)"), "");
    }

    /// The ladder must fall through when the first search *answers* but with the
    /// wrong version. Measured: the real tags return zero rows for the full title
    /// with the artist, and exactly one record for the title cut at its bracket.
    /// A `find_map` over `search(...).map(pick)` stops on the first *response*, not
    /// the first *hit*, which is the bug this pins.
    #[test]
    fn a_first_search_that_finds_another_version_still_tries_the_cut_title() {
        let asked = std::cell::RefCell::new(Vec::new());
        let found = find(
            |track, artist| {
                asked.borrow_mut().push(format!("{track}|{artist}"));
                match track {
                    t if t.contains("(feat.") => Some(vec![record(
                        r#"{"duration": 100.0, "syncedLyrics": "[00:01.00] wrong version"}"#,
                    )]),
                    _ => Some(vec![record(
                        r#"{"duration": 237.0, "syncedLyrics": "[00:02.00] right"}"#,
                    )]),
                }
            },
            "Leo/need",
            "Tale of the Deep-sea Lily (feat. 星乃一歌)",
            236.8,
        );
        let Some(Found::Synced(lines)) = found else {
            panic!("the cut title's record should be the hit")
        };
        assert_eq!(lines[0].text, "right");
        assert_eq!(
            asked.borrow().as_slice(),
            [
                "Tale of the Deep-sea Lily (feat. 星乃一歌)|Leo/need",
                "Tale of the Deep-sea Lily|"
            ]
        );

        // A first attempt that does answer is not repeated.
        let once = std::cell::Cell::new(0);
        let hit = find(
            |_, _| {
                once.set(once.get() + 1);
                Some(vec![record(r#"{"duration": 237.0, "plainLyrics": "y"}"#)])
            },
            "Artist",
            "Song (Live)",
            236.8,
        );
        assert!(matches!(hit, Some(Found::Plain(_))));
        assert_eq!(once.get(), 1, "no second request after a hit");
    }

    /// The measured case: the tagged title does not match LRCLIB's, the cut one
    /// does, and the record is 0.2 s from ffprobe's duration.
    #[test]
    fn the_closest_record_inside_the_window_wins() {
        let records = vec![
            record(r#"{"duration": 259.0, "syncedLyrics": "[00:01.00] far"}"#),
            record(r#"{"duration": 236.8, "syncedLyrics": "[00:01.00] near"}"#),
            record(r#"{"duration": 237.0, "syncedLyrics": "[00:02.00] second"}"#),
        ];
        let Some(Found::Synced(lines)) = pick(records, 236.805) else {
            panic!("a timed record should win")
        };
        assert_eq!(lines[0].text, "near");
    }

    /// A record outside the window is a different version and is not a match at
    /// all — timing the wrong cut is worse than transcribing the right one.
    #[test]
    fn nothing_inside_the_window_is_no_match() {
        let records = vec![record(r#"{"duration": 300.0, "syncedLyrics": "[00:01.00] x"}"#)];
        assert!(pick(records, 236.8).is_none());
        // A null duration is no evidence, not zero.
        let unknown = vec![record(r#"{"duration": null, "plainLyrics": "x"}"#)];
        assert!(pick(unknown, 236.8).is_none());
    }

    /// An empty timed line is dropped rather than composed as a bare timestamp,
    /// and a record whose timing parses to nothing falls back to its plain text.
    #[test]
    fn blank_timed_lines_are_dropped() {
        let records = vec![record(
            r#"{"duration": 100.0, "syncedLyrics": "[00:10.40] \n[00:11.00] sung", "plainLyrics": "plain"}"#,
        )];
        let Some(Found::Synced(lines)) = pick(records, 100.0) else {
            panic!("synced")
        };
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "sung");

        let only_blank = vec![record(
            r#"{"duration": 100.0, "syncedLyrics": "[00:10.40] ", "plainLyrics": " a \n\n b "}"#,
        )];
        let Some(Found::Plain(lines)) = pick(only_blank, 100.0) else {
            panic!("falls back to plain")
        };
        assert_eq!(lines, ["a", "b"]);
    }

    /// Saying the track is instrumental is the useful answer: it stops the job
    /// before Demucs reports a silent vocal stem.
    #[test]
    fn an_instrumental_record_answers_instrumental() {
        let records = vec![record(r#"{"duration": 100.0, "instrumental": true}"#)];
        assert!(matches!(pick(records, 100.0), Some(Found::Instrumental)));
    }

    /// Tags outrank the filename, the filename is read the way players read it,
    /// and a file with neither still asks about something.
    #[test]
    fn the_query_prefers_tags_then_the_filename() {
        let nowhere = Path::new("/nonexistent/song.mp3");
        let named = query(nowhere, "Leo/need - Tale of the Deep-sea Lily (feat. X)");
        assert_eq!(named.artist, "Leo/need");
        assert_eq!(named.title, "Tale of the Deep-sea Lily (feat. X)");
        assert_eq!(named.duration, 0.0);

        let plain = query(nowhere, "just-a-name");
        assert_eq!(plain.artist, "");
        assert_eq!(plain.title, "just-a-name");
    }
}
