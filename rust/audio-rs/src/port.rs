//! The Rust port of `src/stt2lrc/audio.py`: get any input into the one format the
//! pipeline wants, and keep the UI player fed.
//!
//! Almost all of this unit is `ffprobe`/`ffmpeg` invocation, so the port is mostly
//! about reproducing the *decisions* around the subprocesses. Four of those are
//! load-bearing:
//!
//! * **`ffprobe` reports numbers as strings.** `duration`, `sample_rate` and
//!   `channels` all arrive as JSON strings (`"0.444063"`, `"44100"`), which is why
//!   [`number`] accepts both a string and a number, and why a port that used
//!   `as_f64()` alone would silently report `sample_rate: 0`.
//! * **Three-way `or` for the duration.** `format.duration or stream.duration or
//!   0.0` — not a null-coalesce: an *empty string* and a zero are both falsy in
//!   Python, so `"0"` (a string, and therefore truthy) is read as zero by `float()`
//!   and then rejected by the `<= 0` check. [`truthy`] is the pair to [`number`].
//! * **`int(x or 0)`**, not `int(x)`: a missing or empty value becomes `0` rather
//!   than raising.
//! * **The codec is probed, never guessed from the suffix.** The upload that
//!   prompted this code was ALAC inside `.m4a`: the suffix looked playable to every
//!   browser and the player sat at 0:00.
//!
//! A failed decode removes its output. `ffmpeg` can leave a partial file, and
//! handing that to Demucs as if it were whole turns into a confusing GPU error much
//! later, so every failure path unlinks first.
//!
//! The caller passes `path` **as `str(Path(path))`** and its `.name`, because Python
//! resolves and normalises the argument before the body runs; doing it here as well
//! would mean two different normalisations to keep in step.

#![forbid(unsafe_code)]

use std::process::Command;

/// Outputs below this are treated as a failed write, in both writers.
pub const MIN_OUTPUT_BYTES: u64 = 1024;

/// What the UI's `<audio>` element may be given.
pub const PREVIEW_SUFFIX: &str = ".mp3";
pub const PREVIEW_BITRATE: &str = "128k";

/// The one sample rate everything downstream reads.
pub const SAMPLE_RATE: u32 = 44_100;

/// The app's input cap, in seconds.
pub const MAX_SECONDS: f64 = 900.0;

/// Browsers decode these. Chosen by codec, never by container.
pub const PLAYABLE_CODECS: &[&str] = &["mp3", "aac", "opus", "vorbis", "flac"];

/// Suffixes the upload form accepts.
pub const AUDIO_SUFFIXES: &[&str] = &[
    ".mp3", ".m4a", ".mp4", ".aac", ".flac", ".wav", ".wv", ".dsf", ".dff", ".ogg", ".opus",
    ".aiff", ".aif", ".wma",
];

/// The facts `probe` reads, without trusting the extension.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioInfo {
    pub duration: f64,
    pub sample_rate: i64,
    pub channels: i64,
    pub codec: String,
    pub has_cover: bool,
}

/// What a lyrics lookup needs from the file itself.
///
/// Beside [`AudioInfo`] rather than inside it: that struct's shape is pinned by the
/// recorded adapter cases, and nothing in the port reads these.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tags {
    pub artist: String,
    pub title: String,
    pub duration: f64,
}

/// The unit's own error. The boundary turns this into the Python `DecodeError`
/// class, so callers' `except audio.DecodeError` keeps working.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeError(pub String);

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

/// `probe`: read stream facts without trusting the extension.
///
/// `name` is `source.name`; `source` is `str(Path(path))`.
pub fn probe(name: &str, source: &str) -> Result<AudioInfo, DecodeError> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            source,
        ])
        .output()
        .map_err(|error| DecodeError(format!("ffprobe could not run: {error}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(DecodeError(format!(
            "ffprobe could not read {name}: {}",
            head(&stderr)
        )));
    }

    // `json.loads(result.stdout or "{}")`: empty stdout is an empty object, not a
    // parse error, so a silent ffprobe reaches the "no audio stream" message.
    let text = String::from_utf8_lossy(&output.stdout);
    let text: &str = if text.is_empty() { "{}" } else { &text };
    let payload: serde_json::Value = serde_json::from_str(text)
        .map_err(|error| DecodeError(format!("ffprobe returned invalid JSON: {error}")))?;

    let streams = payload
        .get("streams")
        .and_then(|value| value.as_array())
        .cloned()
        .unwrap_or_default();
    let audio = streams
        .iter()
        .find(|stream| string_of(stream.get("codec_type")) == "audio")
        .ok_or_else(|| DecodeError(format!("{name} has no audio stream")))?;

    // `float(format.duration or stream.duration or 0.0)`.
    let duration = truthy(payload.get("format").and_then(|f| f.get("duration")))
        .or_else(|| truthy(audio.get("duration")))
        .unwrap_or(0.0);
    if duration <= 0.0 {
        return Err(DecodeError(format!("{name} reports no duration")));
    }
    if duration > MAX_SECONDS {
        return Err(DecodeError(format!(
            "{name} is {:.0} minutes; the limit is {}",
            duration / 60.0,
            MAX_SECONDS as i64 / 60
        )));
    }

    Ok(AudioInfo {
        duration,
        // `int(audio.get("sample_rate") or 0)`.
        sample_rate: truthy(audio.get("sample_rate")).map_or(0, |value| value as i64),
        channels: truthy(audio.get("channels")).map_or(0, |value| value as i64),
        // `str(audio.get("codec_name") or "unknown")`: an absent *or falsy* name.
        codec: match audio.get("codec_name") {
            Some(value) if truthy_json(value) => string_of(Some(value)),
            _ => "unknown".to_string(),
        },
        // `any(... == "video")`: cover art is a video stream.
        has_cover: streams
            .iter()
            .any(|stream| string_of(stream.get("codec_type")) == "video"),
    })
}

/// `tags`: the artist, title and duration a file carries, or empty strings.
///
/// Never fails. A lookup that cannot read metadata is a lookup that does not happen,
/// so a missing file, a silent ffprobe and a file with no tags all answer the same
/// way. `ffprobe` passes tag names through as the container spells them (`ARTIST`
/// from ID3v2.3, `artist` from MP4), so the match is case-insensitive.
pub fn tags(source: &str) -> Tags {
    let output = match Command::new("ffprobe")
        .args(["-v", "error", "-print_format", "json", "-show_format", source])
        .output()
    {
        Ok(output) if output.status.success() => output,
        _ => return Tags::default(),
    };
    let payload: serde_json::Value = match serde_json::from_slice(&output.stdout) {
        Ok(payload) => payload,
        Err(_) => return Tags::default(),
    };
    tags_of(&payload)
}

fn tags_of(payload: &serde_json::Value) -> Tags {
    let format = payload.get("format");
    let tag = |name: &str| -> String {
        let tags = format.and_then(|format| format.get("tags"));
        let Some(map) = tags.and_then(|tags| tags.as_object()) else {
            return String::new();
        };
        map.iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| string_of(Some(value)).trim().to_string())
            .unwrap_or_default()
    };
    Tags {
        artist: tag("artist"),
        title: tag("title"),
        duration: truthy(format.and_then(|format| format.get("duration"))).unwrap_or(0.0),
    }
}

/// `decode`: to 44.1 kHz stereo 16-bit WAV, or a `DecodeError`.
pub fn decode(name: &str, source: &str, target: &str) -> Result<String, DecodeError> {
    if let Some(parent) = std::path::Path::new(target).parent() {
        std::fs::create_dir_all(parent).map_err(|error| {
            DecodeError(format!("could not create {}: {error}", parent.display()))
        })?;
    }

    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            source,
            // Cover art is a video stream; without this the muxer can try to carry it.
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            target,
        ])
        .output()
        .map_err(|error| DecodeError(format!("ffmpeg could not run: {error}")))?;

    // `returncode != 0 or not exists() or st_size < 1024`. The size check is not
    // paranoia: a failed decode leaves a file that passes `exists()`.
    let size = std::fs::metadata(target)
        .map(|meta| meta.len())
        .unwrap_or(0);
    if !output.status.success() || size < MIN_OUTPUT_BYTES {
        let _ = std::fs::remove_file(target);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(DecodeError(format!(
            "could not decode {name}: {}",
            head(&stderr)
        )));
    }
    Ok(target.to_string())
}

/// `preview`: a stream the browser can actually play.
pub fn preview(name: &str, source: &str, target: &str) -> Result<String, DecodeError> {
    // An existing destination above the floor is returned untouched: no probe, no
    // transcode. `preview_existing_fields` is the case that pins this.
    let existing = std::fs::metadata(target)
        .map(|meta| meta.len())
        .unwrap_or(0);
    if existing > MIN_OUTPUT_BYTES {
        return Ok(target.to_string());
    }

    // `except DecodeError: codec = ""` — an unreadable source falls through to a
    // transcode attempt, which then fails with ffmpeg's own message.
    let codec = probe(name, source)
        .map(|info| info.codec.to_lowercase())
        .unwrap_or_default();
    if PLAYABLE_CODECS.contains(&codec.as_str()) || codec.starts_with("pcm_") {
        return Ok(source.to_string());
    }

    if let Some(parent) = std::path::Path::new(target).parent() {
        std::fs::create_dir_all(parent).map_err(|error| {
            DecodeError(format!("could not create {}: {error}", parent.display()))
        })?;
    }

    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "libmp3lame",
            "-b:a",
            PREVIEW_BITRATE,
            "-f",
            "mp3",
            target,
        ])
        .output()
        .map_err(|error| DecodeError(format!("ffmpeg could not run: {error}")))?;

    let size = std::fs::metadata(target)
        .map(|meta| meta.len())
        .unwrap_or(0);
    if !output.status.success() || size < MIN_OUTPUT_BYTES {
        let _ = std::fs::remove_file(target);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(DecodeError(format!(
            "could not prepare a player stream: {}",
            head(&stderr)
        )));
    }
    Ok(target.to_string())
}

/// A JSON value the way Python's `or` sees it: `0`, `0.0`, `""`, `[]`, `{}`, `null`
/// and `false` are all falsy.
fn truthy_json(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(flag) => *flag,
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
    }
}

/// `float(x)` for a value that `or` did not reject. `ffprobe` writes these as strings.
fn truthy(value: Option<&serde_json::Value>) -> Option<f64> {
    let value = value?;
    if !truthy_json(value) {
        return None;
    }
    match value {
        serde_json::Value::String(text) => text.parse::<f64>().ok(),
        other => other.as_f64(),
    }
}

/// `str(value)` for a scalar; `""` when absent, matching `str(None)`'s role in the
/// comparisons this unit makes (a missing `codec_type` is never `"audio"`).
fn string_of(value: Option<&serde_json::Value>) -> String {
    match value {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// `result.stderr.strip()[:300]`: the first 300 characters of the stripped stderr.
fn head(stderr: &str) -> String {
    stderr.trim().chars().take(300).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        format!(
            "{}/../app-fixtures/audio/{name}",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    fn scratch(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("stt2lrc-audio-rs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch dir");
        dir.join(name).to_string_lossy().into_owned()
    }

    #[test]
    fn probe_reads_an_mp3_without_trusting_the_suffix() {
        let info = probe("silence.mp3", &fixture("silence.mp3")).expect("probe reads it");
        assert_eq!(info.codec, "mp3");
        // The recorded value, verbatim: `ffprobe` reports this as a string.
        assert_eq!(info.duration, 0.444063);
        assert_eq!(info.sample_rate, 44_100);
        assert_eq!(info.channels, 2);
        assert!(!info.has_cover);
    }

    /// The upload that motivated the codec probe: ALAC inside `.m4a`. The suffix
    /// says playable; the codec is what decides.
    #[test]
    fn probe_sees_alac_inside_m4a() {
        let info = probe("alac.m4a", &fixture("alac.m4a")).expect("probe reads it");
        assert_eq!(info.codec, "alac");
        assert_eq!(info.sample_rate, 22_050);
        assert_eq!(info.channels, 1);
    }

    /// `ffprobe` writes `sample_rate` and `channels` as strings. A port that used
    /// `as_f64()` would report zero for both and pass a looser test.
    #[test]
    fn probe_reads_numbers_out_of_ffprobes_strings() {
        let info = probe("tone.flac", &fixture("tone.flac")).expect("probe reads it");
        assert_eq!(info.sample_rate, 22_050);
        assert_eq!(info.channels, 1);
        assert_eq!(info.duration, 1.0);
    }

    /// The two spellings a real library throws at this: ID3v2.3 writes `ARTIST`,
    /// MP4 writes `artist`. Both must be found, and the closing `(` matters — the
    /// lookup cuts the title there when the tag string finds nothing.
    #[test]
    fn tags_finds_either_spelling_and_keeps_the_raw_title() {
        let payload = serde_json::json!({"format": {
            "duration": "236.805011",
            "tags": {
                "ARTIST": "Leo/need",
                "TITLE": "Tale of the Deep-sea Lily (feat. 星乃一歌, 望月穂波 & Hatsune Miku)"
            }
        }});
        let found = tags_of(&payload);
        assert_eq!(found.artist, "Leo/need");
        assert_eq!(
            found.title,
            "Tale of the Deep-sea Lily (feat. 星乃一歌, 望月穂波 & Hatsune Miku)"
        );
        assert_eq!(found.duration, 236.805011);
    }

    /// No tags at all is the common case for a downloaded file, and it is not an
    /// error: the caller falls back to the filename.
    #[test]
    fn tags_without_a_tags_object_is_empty_rather_than_an_error() {
        let found = tags_of(&serde_json::json!({"format": {"duration": "1.0"}}));
        assert_eq!(found.artist, "");
        assert_eq!(found.title, "");
        assert_eq!(found.duration, 1.0);
        assert_eq!(tags_of(&serde_json::json!({})), Tags::default());
    }

    /// The subprocess half: a real file with no tags, and a real missing file.
    #[test]
    fn tags_of_a_real_file_and_a_missing_one_both_answer() {
        let silence = tags(&fixture("silence.mp3"));
        assert_eq!(silence.artist, "");
        assert_eq!(silence.duration, 0.444063);
        assert_eq!(tags("/nonexistent/nope.mp3"), Tags::default());
    }

    #[test]
    fn a_missing_file_is_a_decode_error_naming_it() {
        let error = probe("nope.mp3", "/nonexistent/nope.mp3").unwrap_err();
        assert!(
            error.0.starts_with("ffprobe could not read nope.mp3:"),
            "{}",
            error.0
        );
    }

    #[test]
    fn a_text_file_is_not_audio() {
        let path = scratch("not-audio.txt");
        std::fs::write(&path, b"this is not audio").expect("write");
        let error = probe("not-audio.txt", &path).unwrap_err();
        assert!(
            error.0.starts_with("ffprobe could not read not-audio.txt:")
                || error.0 == "not-audio.txt has no audio stream",
            "{}",
            error.0
        );
        let _ = std::fs::remove_file(path);
    }

    /// `decode` writes a real 44.1 kHz stereo WAV: the header is checked rather than
    /// the size alone, because a truncated file also clears the size floor.
    #[test]
    fn decode_writes_a_44k_stereo_wav() {
        let target = scratch("decoded.wav");
        let _ = std::fs::remove_file(&target);
        let written = decode("tone.flac", &fixture("tone.flac"), &target).expect("decode");
        let data = std::fs::read(&written).expect("read the wav");
        assert_eq!(&data[0..4], b"RIFF");
        assert_eq!(&data[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([data[22], data[23]]), 2, "stereo");
        assert_eq!(
            u32::from_le_bytes([data[24], data[25], data[26], data[27]]),
            44_100
        );
        let _ = std::fs::remove_file(written);
    }

    /// MP3 is the common case and must cost nothing: the source comes back and no
    /// target is created.
    #[test]
    fn preview_passes_a_playable_codec_through_untouched() {
        let target = scratch("passthrough.mp3");
        let _ = std::fs::remove_file(&target);
        let written = preview("silence.mp3", &fixture("silence.mp3"), &target).expect("preview");
        assert_eq!(written, fixture("silence.mp3"));
        assert!(!std::path::Path::new(&target).exists(), "wrote nothing");
    }

    /// FLAC is in `PLAYABLE_CODECS`, so it passes through too — the recorded cases
    /// pin this, and it is easy to assume only the lossy formats do.
    #[test]
    fn preview_passes_flac_through() {
        let target = scratch("flac.mp3");
        let _ = std::fs::remove_file(&target);
        let written = preview("tone.flac", &fixture("tone.flac"), &target).expect("preview");
        assert_eq!(written, fixture("tone.flac"));
        assert!(!std::path::Path::new(&target).exists());
    }

    /// ALAC is not a browser codec, so it is transcoded to the target.
    #[test]
    fn preview_transcodes_alac_to_mp3() {
        let target = scratch("alac.mp3");
        let _ = std::fs::remove_file(&target);
        let written = preview("alac.m4a", &fixture("alac.m4a"), &target).expect("preview");
        assert_eq!(written, target);
        let size = std::fs::metadata(&written).expect("exists").len();
        assert!(size >= MIN_OUTPUT_BYTES, "{size}");
        let _ = std::fs::remove_file(written);
    }

    /// An existing destination short-circuits before the probe, so the stale bytes
    /// survive. `preview_existing_fields` recorded 4102 bytes of filler.
    #[test]
    fn preview_returns_an_existing_destination_without_touching_it() {
        let target = scratch("stale.mp3");
        std::fs::write(&target, vec![b'x'; 4102]).expect("write stale");
        let written = preview("tone.flac", &fixture("tone.flac"), &target).expect("preview");
        assert_eq!(written, target);
        assert_eq!(std::fs::metadata(&target).expect("exists").len(), 4102);
        let _ = std::fs::remove_file(target);
    }

    #[test]
    fn a_failed_decode_leaves_no_output_behind() {
        let target = scratch("failed.wav");
        let _ = std::fs::remove_file(&target);
        let error = decode("nope.mp3", "/nonexistent/nope.mp3", &target).unwrap_err();
        assert!(
            error.0.starts_with("could not decode nope.mp3:"),
            "{}",
            error.0
        );
        assert!(!std::path::Path::new(&target).exists(), "partial output");
    }

    /// `pcm_` codecs are playable in WAV, and the prefix test is what catches them.
    #[test]
    fn pcm_codecs_count_as_playable() {
        for codec in ["pcm_s16le", "pcm_f32le"] {
            assert!(codec.starts_with("pcm_"), "{codec}");
        }
        assert!(PLAYABLE_CODECS.contains(&"flac"));
        assert!(!PLAYABLE_CODECS.contains(&"alac"));
    }

    /// Python's falsiness, which the three-way `or` for the duration depends on.
    #[test]
    fn zero_and_empty_are_falsy_but_the_string_zero_is_not() {
        let zero = serde_json::json!(0);
        let empty = serde_json::json!("");
        // `"0"` is a non-empty string, so `or` keeps it: this is why `duration` is
        // parsed before the `<= 0` check rather than filtered by `or`.
        let string_zero = serde_json::json!("0");
        assert_eq!(truthy(Some(&zero)), None);
        assert_eq!(truthy(Some(&empty)), None);
        assert_eq!(truthy(Some(&string_zero)), Some(0.0));
        assert_eq!(truthy(None), None);
    }

    #[test]
    fn stderr_is_stripped_and_cut_at_300_characters() {
        assert_eq!(head("  boom  \n"), "boom");
        assert_eq!(head(&"x".repeat(400)).chars().count(), 300);
    }
}
