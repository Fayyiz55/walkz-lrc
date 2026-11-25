//! The Rust port of `src/stt2lrc/lrc.py`.
//!
//! The `.lrc` contract: UTF-8, no BOM, LF only, `[mm:ss.xx]` centiseconds zero padded, no
//! metadata tags written, **no trailing newline**. Japanese lines are two lines on one
//! timestamp; English-only lines are emitted once.
//!
//! Traps recorded and reproduced exactly here:
//!
//! * `_centiseconds` is `floor(x*100 + 0.5)` — half **up**, toward `+inf`, not half away from
//!   zero as the source docstring claims. `int(round(x*100))` is banker's rounding and differs
//!   at `0.005`, `0.025`, `0.125`, `0.625`, `2.625`, `10.125`, `60.005`.
//! * The rounded value is a Python **int of arbitrary size**. `format_timestamp(1e21)` is
//!   `[16666666666666665268:33.92]`, which no fixed-width Rust integer holds, so the value is
//!   carried as decimal digits and long-divided by 6000 and 100.
//! * `seconds * 100.0 + 0.5` that overflows to infinity raises
//!   `OverflowError: cannot convert float infinity to integer`, which is what Python's
//!   `math.floor` says; a non-finite input raises `ValueError` first.
//! * Python's `\d` is any Unicode decimal digit and `str.isspace()` is not Rust's
//!   `char::is_whitespace` (it also counts `\x1c`..`\x1f`), so both are spelled out here.
//!
//! The Python-object side — iteration, `.time`/`.text` access, `FileNotFoundError` — lives in
//! `lib.rs`, where the argument's real shape is visible; this file works on plain values.

#![forbid(unsafe_code)]

/// One rendered lyric line: a timestamp and the text shown at it.
///
/// `loose` is the editor's note that the aligner had to interpolate this line
/// instead of finding it in the audio, so the sheet can highlight it. It is not
/// part of the `.lrc` file, and `compose` ignores it — but it has to travel with
/// the line, not sit beside the row list as an index, because the editor re-sorts
/// and deletes rows and every index would then name a different line.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub time: f64,
    pub text: String,
    pub loose: bool,
}

impl Line {
    pub fn new(time: f64, text: String) -> Self {
        Self {
            time,
            text,
            loose: false,
        }
    }

    /// The same line, marked as placed by interpolation rather than by the audio.
    pub fn with_loose(self, loose: bool) -> Self {
        Self { loose, ..self }
    }
}

/// The first code point of each block of ten Unicode decimal digits (`Nd`), in order.
const DECIMAL_BLOCKS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

/// The value of a Unicode decimal digit, as Python's `int()` reads one. `\d` in a Python
/// regex matches these and nothing else, so `[١:٥]` is a valid tag.
fn decimal_value(ch: char) -> Option<u32> {
    let code = ch as u32;
    DECIMAL_BLOCKS
        .iter()
        .find(|&&start| code >= start && code < start + 10)
        .map(|&start| code - start)
}

/// Python's `str.isspace()`. Rust's `char::is_whitespace` is the Unicode `White_Space`
/// property and leaves out the four ASCII separators `\x1c`..`\x1f` that Python accepts.
fn py_is_space(ch: char) -> bool {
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

/// `str.lstrip()`: drop leading Python whitespace.
fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(py_is_space)
}

/// `str.strip()`: drop Python whitespace at both ends.
fn py_strip(text: &str) -> &str {
    text.trim_start_matches(py_is_space)
        .trim_end_matches(py_is_space)
}

/// A timestamp tag, as `_TAG` matches it: `[mm:ss]`, `[mm:ss.xx]` or `[mm:ss:xx]`.
struct Tag<'a> {
    end: usize,
    minutes: u32,
    whole: u32,
    fraction: Option<&'a str>,
}

/// Consume up to `max` Unicode decimal digits. `None` if there is not even one.
fn take_digits(text: &str, max: usize) -> Option<(u32, usize)> {
    let mut value = 0u32;
    let mut taken = 0;
    let mut end = 0;
    for (at, ch) in text.char_indices() {
        if taken == max {
            break;
        }
        let Some(digit) = decimal_value(ch) else {
            break;
        };
        value = value * 10 + digit;
        taken += 1;
        end = at + ch.len_utf8();
    }
    (taken > 0).then_some((value, end))
}

/// `[0-5]?\d`: greedy, so an ASCII digit `0`..`5` takes a second `\d` when one follows.
/// `[0-5]` is ASCII while `\d` is any decimal digit, so `٥` alone is one digit and `5٥` two.
fn take_seconds(text: &str) -> Option<(u32, usize)> {
    let mut chars = text.char_indices();
    if let Some((_, first)) = chars.next()
        && first.is_ascii_digit()
        && first <= '5'
        && let Some((at, second)) = chars.next()
        && let Some(value) = decimal_value(second)
    {
        return Some((
            (first as u32 - '0' as u32) * 10 + value,
            at + second.len_utf8(),
        ));
    }
    take_digits(text, 1)
}

/// `_TAG = r"\[(\d{1,3}):([0-5]?\d)(?:[.:](\d{1,3}))?\]"`, over characters rather than bytes
/// so a non-ASCII decimal digit counts as one.
fn match_tag(text: &str) -> Option<Tag<'_>> {
    let body = text.strip_prefix('[')?;
    let (minutes, at) = take_digits(body, 3)?;
    let body = body[at..].strip_prefix(':')?;
    let (whole, at) = take_seconds(body)?;
    let mut rest = &body[at..];
    let mut fraction = None;
    // A separator with no digits after it is not part of the tag; the group matches empty.
    if let Some(after) = rest.strip_prefix(['.', ':'])
        && let Some((_, digits_end)) = take_digits(after, 3)
    {
        fraction = Some(&after[..digits_end]);
        rest = &after[digits_end..];
    }
    let rest = rest.strip_prefix(']')?;
    Some(Tag {
        end: text.len() - rest.len(),
        minutes,
        whole,
        fraction,
    })
}

/// `_METADATA = r"\[[a-zA-Z]+:[^\]]*\]"`, greedy to the last `]` on the line.
fn match_metadata(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut index = 1;
    while index < bytes.len() && bytes[index].is_ascii_alphabetic() {
        index += 1;
    }
    if index == 1 || index >= bytes.len() || bytes[index] != b':' {
        return None;
    }
    text[index + 1..].rfind(']').map(|at| index + 1 + at + 1)
}

/// `_centiseconds`, as the decimal digits of the result.
///
/// `floor(seconds * 100.0 + 0.5)`, clamped at zero. The result is formatted as an exact
/// integer string because Python's integer is unbounded; `1e21` rounds to a 23-digit value
/// that no fixed-width Rust integer holds.
fn centiseconds(seconds: f64) -> Result<String, String> {
    if !seconds.is_finite() {
        // `math.isfinite` in the source, before any arithmetic.
        let shown = if seconds.is_nan() {
            "nan"
        } else if seconds > 0.0 {
            "inf"
        } else {
            "-inf"
        };
        return Err(format!("ValueError: timestamp is not finite: {shown}"));
    }
    let scaled = (seconds * 100.0 + 0.5).floor();
    if !scaled.is_finite() {
        // `math.floor(inf)`: the source's own arithmetic overflowed.
        return Err("OverflowError: cannot convert float infinity to integer".into());
    }
    // `{:.0}` prints every digit of an integral float, which is what `math.floor` returns.
    let digits = format!("{scaled:.0}");
    if digits.starts_with('-') {
        return Ok("0".into());
    }
    Ok(digits)
}

/// Long division of a decimal digit string: `(quotient, remainder)`.
fn divmod_decimal(digits: &str, divisor: u32) -> (String, u32) {
    let mut quotient = String::with_capacity(digits.len());
    let mut remainder: u64 = 0;
    for ch in digits.chars() {
        let digit = ch.to_digit(10).unwrap_or(0);
        let current = remainder * 10 + u64::from(digit);
        let part = current / u64::from(divisor);
        remainder = current % u64::from(divisor);
        if !quotient.is_empty() || part != 0 {
            quotient.push(char::from_digit(part as u32, 10).unwrap_or('0'));
        }
    }
    if quotient.is_empty() {
        quotient.push('0');
    }
    (quotient, remainder as u32)
}

/// Port of `format_timestamp` (`src/stt2lrc/lrc.py:60`).
pub fn format_timestamp(seconds: f64) -> Result<String, String> {
    let total = centiseconds(seconds)?;
    let (minutes, rest) = divmod_decimal(&total, 6000);
    let (whole, centis) = divmod_decimal(&rest.to_string(), 100);
    // Python's `{minutes:02d}` pads and never truncates.
    Ok(format!(
        "[{minutes:0>2}:{whole:0>2}.{centis:0>2}]",
        minutes = minutes,
        whole = whole,
        centis = centis
    ))
}

/// Port of `parse_timestamp` (`src/stt2lrc/lrc.py:67`).
pub fn parse_timestamp(text: &str) -> Option<f64> {
    let tag = match_tag(text)?;
    let seconds = f64::from(tag.minutes) * 60.0 + f64::from(tag.whole);
    match tag.fraction {
        None => Some(seconds),
        Some(digits) => {
            // 1 digit = tenths, 2 = centiseconds, 3 = milliseconds.
            let value: u32 = digits
                .chars()
                .filter_map(decimal_value)
                .fold(0, |sum, d| sum * 10 + d);
            let places = 10f64.powi(digits.chars().count() as i32);
            Some(seconds + f64::from(value) / places)
        }
    }
}

/// Port of `compose` (`src/stt2lrc/lrc.py:80`).
pub fn compose(lines: &[Line], trailing_newline: bool) -> Result<String, String> {
    let mut body = String::new();
    for (index, line) in lines.iter().enumerate() {
        if index > 0 {
            body.push('\n');
        }
        body.push_str(&format_timestamp(line.time)?);
        body.push_str(&line.text);
    }
    if trailing_newline && !body.is_empty() {
        body.push('\n');
    }
    Ok(body)
}

/// Port of `parse` (`src/stt2lrc/lrc.py:92`).
///
/// A line carrying several tags expands to one `Line` per tag, in file order. Metadata tags
/// and blank lines are ignored, and whitespace between the last tag and the text is dropped.
pub fn parse(text: &str) -> Vec<Line> {
    let mut out: Vec<Line> = Vec::new();
    for raw in text.split('\n') {
        // `raw.rstrip("\r").lstrip()`: trailing CRs and leading Python whitespace.
        let rest = py_lstrip(raw.trim_end_matches('\r'));
        if rest.is_empty() {
            continue;
        }
        let mut rest = rest;
        let mut times: Vec<f64> = Vec::new();
        loop {
            if let Some(end) = match_metadata(rest) {
                rest = &rest[end..];
                continue;
            }
            let Some(tag) = match_tag(rest) else {
                break;
            };
            if let Some(stamp) = parse_timestamp(rest) {
                times.push(stamp);
            }
            rest = &rest[tag.end..];
        }
        if times.is_empty() {
            continue; // free text or an unrecognised tag: not a lyric line
        }
        let line_text = py_lstrip(rest).to_string();
        for stamp in times {
            out.push(Line::new(stamp, line_text.clone()));
        }
    }
    out
}

/// Port of `read` (`src/stt2lrc/lrc.py:123`): decode `utf-8-sig` with `errors="replace"`.
pub fn read(bytes: &[u8]) -> Vec<Line> {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    parse(&String::from_utf8_lossy(bytes))
}

/// Port of `validate` (`src/stt2lrc/lrc.py:135`).
pub fn validate(lines: &[Line]) -> Result<Vec<String>, String> {
    let mut problems: Vec<String> = Vec::new();
    let mut previous: Option<&Line> = None;
    for (index, line) in lines.iter().enumerate() {
        // `where` is built first, so a non-finite time raises here and never reaches the
        // `bad time` branch — which is why the recorded messages say `nan`/`inf`.
        let where_ = format!("line {} {}", index + 1, format_timestamp(line.time)?);
        if py_strip(&line.text).is_empty() {
            problems.push(format!("{where_}: empty text"));
        } else if line.text != py_strip(&line.text) {
            problems.push(format!("{where_}: leading/trailing whitespace"));
        }
        if !line.time.is_finite() || line.time < 0.0 {
            problems.push(format!("{where_}: bad time {}", py_repr(line.time)));
        }
        if let Some(prev) = previous {
            if line.time < prev.time {
                problems.push(format!("{where_}: time goes backwards"));
            } else if line.time == prev.time && line.text == prev.text {
                problems.push(format!("{where_}: duplicate of previous line"));
            }
        }
        previous = Some(line);
    }
    Ok(problems)
}

/// `repr(float)`: Python prints `nan`, `inf`, `-inf` and integral values with `.0`.
fn py_repr(value: f64) -> String {
    if value.is_nan() {
        "nan".into()
    } else if value.is_infinite() {
        if value > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        }
    } else {
        let shown = format!("{value:?}");
        if shown.contains('.') || shown.contains('e') {
            shown
        } else {
            format!("{shown}.0")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(time: f64, text: &str) -> Line {
        Line::new(time, text.to_string())
    }

    #[test]
    fn timestamp_is_half_up_not_bankers() {
        // `int(round(x*100))` gives 12, 62, 262 and 1012 here.
        assert_eq!(format_timestamp(0.125).unwrap(), "[00:00.13]");
        assert_eq!(format_timestamp(0.625).unwrap(), "[00:00.63]");
        assert_eq!(format_timestamp(2.625).unwrap(), "[00:02.63]");
        assert_eq!(format_timestamp(10.125).unwrap(), "[00:10.13]");
    }

    #[test]
    fn timestamp_carries_instead_of_overflowing() {
        assert_eq!(format_timestamp(59.999).unwrap(), "[01:00.00]");
        assert_eq!(format_timestamp(60.005).unwrap(), "[01:00.01]");
        assert_eq!(format_timestamp(6005.0).unwrap(), "[100:05.00]");
    }

    #[test]
    fn timestamp_keeps_python_integer_width() {
        // A 23-digit centisecond count: no fixed-width integer holds it.
        assert_eq!(
            format_timestamp(1e21).unwrap(),
            "[16666666666666665268:33.92]"
        );
        assert_eq!(
            format_timestamp(9007199254740992.0).unwrap(),
            "[150119987579016:32.00]"
        );
        assert_eq!(format_timestamp(2147483648.0).unwrap(), "[35791394:08.00]");
    }

    #[test]
    fn timestamp_clamps_negative_and_rejects_non_finite() {
        assert_eq!(format_timestamp(-0.06).unwrap(), "[00:00.00]");
        assert_eq!(
            format_timestamp(f64::NAN).unwrap_err(),
            "ValueError: timestamp is not finite: nan"
        );
        assert_eq!(
            format_timestamp(f64::NEG_INFINITY).unwrap_err(),
            "ValueError: timestamp is not finite: -inf"
        );
        // Finite, but its own arithmetic overflows: Python's `math.floor` says OverflowError.
        assert_eq!(
            format_timestamp(f64::MAX).unwrap_err(),
            "OverflowError: cannot convert float infinity to integer"
        );
    }

    #[test]
    fn parse_accepts_all_four_shapes() {
        assert_eq!(parse_timestamp("[00:01]"), Some(1.0));
        assert_eq!(parse_timestamp("[00:01.5]"), Some(1.5));
        assert_eq!(parse_timestamp("[00:01.05]"), Some(1.05));
        assert_eq!(parse_timestamp("[00:01:005]"), Some(1.005));
        assert_eq!(parse_timestamp("text"), None);
        // `[00:60.00]` is not a tag: the seconds field is `[0-5]?\d`.
        assert_eq!(parse_timestamp("[00:60.00]"), None);
    }

    #[test]
    fn parse_reads_unicode_decimal_digits_as_python_does() {
        // `\d` is any `Nd`, and `int()` reads them: `[١:٥]` is 1 minute 5 seconds.
        assert_eq!(parse_timestamp("[\u{661}:\u{665}]"), Some(65.0));
        assert_eq!(parse_timestamp("[\u{1d7d9}:\u{1d7dd}]"), Some(65.0));
        // Three digits of minutes, then the seconds field must still start 0..5.
        assert_eq!(
            parse_timestamp("[\u{661}\u{662}\u{663}:\u{665}\u{669}]"),
            None
        );
    }

    #[test]
    fn parse_splits_multiple_tags_onto_one_text() {
        let lines = parse("[00:01.00][00:05.00]hello\n[00:09.00]bye");
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], line(1.0, "hello"));
        assert_eq!(lines[1], line(5.0, "hello"));
        assert_eq!(lines[2], line(9.0, "bye"));
    }

    #[test]
    fn compose_writes_no_trailing_newline_by_default() {
        let lines = [line(1.0, "a"), line(2.0, "b")];
        let text = compose(&lines, false).unwrap();
        assert_eq!(text, "[00:01.00]a\n[00:02.00]b");
        assert!(!text.ends_with('\n'));
        assert!(compose(&lines, true).unwrap().ends_with('\n'));
        // An empty body stays empty even with the trailing newline asked for.
        assert_eq!(compose(&[], true).unwrap(), "");
    }

    #[test]
    fn metadata_and_free_text_are_dropped() {
        let lines = parse("[ti:title]\njust text\n[00:01.00]kept");
        assert_eq!(lines, vec![line(1.0, "kept")]);
        // A metadata tag tolerates any bytes but `]`, greedily to the last one.
        assert_eq!(parse("[ar:a:b]x\n[00:01.00]y"), vec![line(1.0, "y")]);
    }

    #[test]
    fn validate_flags_the_problems_that_matter() {
        assert_eq!(
            validate(&[line(1.0, "待って"), line(1.0, "matte")]).unwrap(),
            Vec::<String>::new()
        );
        let problems = validate(&[line(2.0, "a"), line(1.0, "b"), line(1.0, "  ")]).unwrap();
        assert!(problems.iter().any(|p| p.ends_with("time goes backwards")));
        assert!(problems.iter().any(|p| p.ends_with("empty text")));
        // Duplicate consecutive lines are flagged; the same text at a new time is not.
        let dupes = validate(&[line(1.0, "a"), line(1.0, "a")]).unwrap();
        assert_eq!(dupes, vec!["line 2 [00:01.00]: duplicate of previous line"]);
    }

    #[test]
    fn validate_prints_bad_times_as_python_repr() {
        let problems = validate(&[line(-1.0, "a")]).unwrap();
        assert_eq!(problems, vec!["line 1 [00:00.00]: bad time -1.0"]);
        let problems = validate(&[line(-2.5, "a")]).unwrap();
        assert_eq!(problems, vec!["line 1 [00:00.00]: bad time -2.5"]);
    }

    #[test]
    fn read_drops_a_bom_and_replaces_bad_bytes() {
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(b"[00:01.00]a\r\n[00:02.00]b\r\n");
        assert_eq!(read(&bytes), vec![line(1.0, "a"), line(2.0, "b")]);
        // A lone invalid byte becomes U+FFFD rather than raising.
        assert_eq!(read(b"[00:01.00]\xff"), vec![line(1.0, "\u{fffd}")]);
    }

    #[test]
    fn whitespace_is_pythons_set_not_rusts() {
        // `\x1c` is whitespace to Python and not to Rust.
        assert!(py_is_space('\u{1c}'));
        assert!(!'\u{1c}'.is_whitespace());
        assert!(py_is_space('\u{3000}'));
        assert_eq!(py_lstrip("\u{3000}\u{1c}x"), "x");
    }
}
