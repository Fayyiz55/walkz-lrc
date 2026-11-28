//! The sidecar's reply types, field for field.
//!
//! Every name here is the JSON key the Python side writes, because the wire is the
//! contract between the two languages and renaming a field in Rust would mean the
//! two halves disagree about the protocol while both compile. `deny_unknown_fields`
//! is deliberately **not** used: the sidecar adds diagnostic fields over time
//! (`seed`, `device`, `elapsed_ms` already arrived after the first draft), and a
//! strict struct would turn an extra diagnostic into a hard failure.
//!
//! Only `result` payloads live here. Envelopes (`id`, `ok`, `error`, events) are
//! the client's business, in `client.rs`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// What `separate` reports about the stem it wrote.
///
/// `sha256` is the regression key: with ADR-013's seed, the same source must
/// produce the same bytes, so a digest change is a real behaviour change rather
/// than float noise.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Separated {
    pub stem: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub frames: u64,
    pub duration_s: f64,
    pub bytes: u64,
    pub sha256: String,
    pub device: String,
    /// `null` only when a caller asked for the old unseeded behaviour.
    pub seed: Option<i64>,
    pub elapsed_ms: u64,
}

/// One language-vote window. Diagnostic: the caller must not re-derive the vote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LanguageWindow {
    pub start: f64,
    pub end: f64,
    pub language: String,
    pub probability: f64,
}

/// Where the singing sits in the stem, in seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SungSpan {
    pub first: f64,
    pub last: f64,
}

/// The `detect_language` result.
///
/// `language`/`confidence` are the pair the original app uses; `windows` explains
/// them. The aggregation stays on the Python side because it is dict-order
/// sensitive on ties and re-deriving it in Rust would be a second implementation
/// of the same vote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectLanguage {
    pub language: String,
    pub confidence: f64,
    pub sung_span: SungSpan,
    pub duration_s: f64,
    pub profile_len: usize,
    pub windows: Vec<LanguageWindow>,
}

/// One transcribed word.
///
/// Times are seconds and unrounded: the `.lrc` writer owns centisecond rounding,
/// and rounding earlier moves line starts.
///
/// `segment` is the model segment the word came from: `lines` breaks a lyric line
/// where it changes, because the model's own segmentation is the only reliable
/// pause in a stream where 93% of inter-word gaps are 0.0 s. It defaults to 0 so a
/// reply from a sidecar that predates the field still deserialises, and every word
/// then landing in one segment is exactly the old behaviour.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscribedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
    #[serde(default)]
    pub segment: i64,
}

/// The `transcribe` result.
///
/// An empty `words` is a *successful* reply; deciding that the track is
/// instrumental is the app's job (`jobs.py:329-333`), not the sidecar's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transcribed {
    pub words: Vec<TranscribedWord>,
    pub language: String,
    pub language_probability: f64,
    pub elapsed_ms: u64,
}

/// The `romaji` result: the one text op `align` calls per word and per line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Romaji {
    pub romaji: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sidecar's own writer output, copied from a real reply. If this stops
    /// deserialising, the two halves have drifted.
    #[test]
    fn a_real_separate_reply_deserialises() {
        let raw = r#"{"stem":"/work/vocals.wav","sample_rate":44100,"channels":2,
            "frames":20342400,"duration_s":461.28,"bytes":162739200,
            "sha256":"fa6caeb4d3f0e3f0","device":"cuda","seed":0,"elapsed_ms":3211}"#;
        let reply: Separated = serde_json::from_str(raw).expect("a real reply");
        assert_eq!(reply.sample_rate, 44_100);
        assert_eq!(reply.sha256, "fa6caeb4d3f0e3f0");
        assert_eq!(reply.seed, Some(0));
    }

    #[test]
    fn an_unseeded_separate_reply_has_a_null_seed() {
        let raw = r#"{"stem":"/work/vocals.wav","sample_rate":44100,"channels":2,
            "frames":1,"duration_s":0.0,"bytes":2048,"sha256":"00",
            "device":"cpu","seed":null,"elapsed_ms":1}"#;
        let reply: Separated = serde_json::from_str(raw).expect("an unseeded reply");
        assert_eq!(reply.seed, None);
    }

    /// The one property that matters across languages: a float must arrive at the
    /// value Python wrote, not at a decimal approximation of it. Both sides emit
    /// shortest round-trip form, so the bits have to survive.
    #[test]
    fn floats_round_trip_bit_for_bit() {
        let raw = r#"{"words":[{"text":"君","start":0.7142857142857143,
            "end":1.0000000000000002,"probability":0.786}],
            "language":"ja","language_probability":0.87,"elapsed_ms":1400}"#;
        let reply: Transcribed = serde_json::from_str(raw).expect("a real reply");
        assert_eq!(reply.words[0].start, 0.714_285_714_285_714_3_f64);
        assert_eq!(reply.words[0].end, 1.000_000_000_000_000_2_f64);
        let again = serde_json::to_string(&reply).expect("re-encode");
        let copy: Transcribed = serde_json::from_str(&again).expect("round trip");
        assert_eq!(copy, reply);
    }

    #[test]
    fn an_empty_transcript_is_a_success_not_an_error() {
        let raw = r#"{"words":[],"language":"en","language_probability":0.5,"elapsed_ms":9}"#;
        let reply: Transcribed = serde_json::from_str(raw).expect("an empty reply");
        assert!(reply.words.is_empty());
    }

    /// An extra field must not break a client built before it existed: the
    /// sidecar grows diagnostics (`seed` was added after the first draft).
    #[test]
    fn an_unknown_diagnostic_field_is_ignored() {
        let raw = r#"{"romaji":"kimi","cached":true}"#;
        let reply: Romaji = serde_json::from_str(raw).expect("an extended reply");
        assert_eq!(reply.romaji, "kimi");
    }

    #[test]
    fn a_detect_reply_carries_its_windows() {
        let raw = r#"{"language":"ja","confidence":0.87,
            "sung_span":{"first":2.5,"last":210.0},"duration_s":461.28,
            "profile_len":440,
            "windows":[{"start":20.0,"end":50.0,"language":"ja","probability":0.87}]}"#;
        let reply: DetectLanguage = serde_json::from_str(raw).expect("a real reply");
        assert_eq!(reply.windows.len(), 1);
        assert_eq!(reply.sung_span.last, 210.0);
    }
}
