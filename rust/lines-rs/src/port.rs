//! The Rust port of `src/stt2lrc/lines.py`: turning word timings into lyric lines.
//!
//! The model segments on acoustic pauses, which is not how lyrics are written: it breaks
//! mid-phrase on a breath and keeps running across a line break. Lines are built from the
//! word stream instead — on long pauses, on Japanese sentence-final punctuation, and on
//! length — then repaired: fragments under ~1.5 s merge into their neighbour, and a segment
//! the model looped is collapsed.
//!
//! Two things here are not obvious and are the reason this is more than a transliteration:
//!
//! * Every pattern uses Python's `\s`, which is `str.isspace()` — the Unicode `White_Space`
//!   property plus `\x1c`..=`\x1f`. The three Japanese-spacing substitutions use look-around,
//!   which the `regex` crate does not support, so they are hand-written scans. Each one drops
//!   a whitespace run, so scanning is the natural form anyway.
//! * `Word` and the segment a `collapse_repeats` call reads are **traits**, not structs. The
//!   source reads `.text`, `.start` and `.end` lazily, in the middle of the grouping logic,
//!   and which read fails first decides the error a caller sees. `build_lines(["a", 1])`
//!   raises on `.text` and `build_lines(["x"])` raises on `.end`, and both are recorded
//!   cases. A boundary that converted its input up front could not tell them apart.
//!
//! Every function is pure, and the result is always editable afterwards: this only has to be
//! a good starting point.

#![forbid(unsafe_code)]

/// A pause at least this long ends a line.
const PAUSE: f64 = 0.35;

/// A line longer than this is split even without a pause: the player scrolls a whole line
/// and a 60-character line cannot be read at song pace.
pub const MAX_CHARS: usize = 26;

/// Likewise, a line longer than this in seconds is split.
pub const MAX_SECONDS: f64 = 7.0;

/// Below this, a group is a blip rather than a line. Pauses and punctuation are respected
/// as boundaries; this only catches the single-word scraps left between them.
const MIN_SECONDS: f64 = 0.35;

/// `_MAX_REPEAT`: how many times a looped line may run.
const MAX_REPEAT: i64 = 1;

/// `_ENDERS`: characters that end a lyric line.
const ENDERS: &str = "、。！？…‥!?";

/// `_CLOSERS`: a closing bracket after an ender (`。」`) still ends the line.
const CLOSERS: &str = "」』）】〕》\"'";

/// Words read a line out of a group.
const MARKS: &str = "、。！？…」』）";

/// Opening brackets after which the model's space is noise.
const OPENERS: &str = "「『（";

/// One lyric line, the shape both functions return.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// What the grouping logic reads from a word, one attribute at a time.
pub trait Word {
    fn text(&self) -> Result<String, String>;
    fn start(&self) -> Result<f64, String>;
    fn end(&self) -> Result<f64, String>;
}

/// What `collapse_repeats` reads from a line.
pub trait Line {
    fn text(&self) -> Result<String, String>;
    fn start(&self) -> Result<f64, String>;
    fn end(&self) -> Result<f64, String>;
}

/// Python's `str.isspace()`, and so what `\s`, `.strip()` and `.rstrip()` mean here.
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

/// Port of `build_lines` (`src/stt2lrc/lines.py:46`).
///
/// `lead_in` defaults to `-0.2` in the source.
pub fn build_lines<W: Word>(words: &[W], lead_in: f64) -> Result<Vec<Segment>, String> {
    let groups = normalise(words, group(words)?)?;
    let mut segments = Vec::with_capacity(groups.len());
    for group in &groups {
        // `if _text(group)` runs before the element expression, so an empty line is skipped
        // before any timestamp is read.
        let text = text_of(words, group)?;
        if text.is_empty() {
            continue;
        }
        let mut start = words[group[0]].start()?;
        for &index in &group[1..] {
            start = py_min(start, words[index].start()?);
        }
        let start = py_max(start - lead_in, 0.0);
        let mut end = words[group[0]].end()?;
        for &index in &group[1..] {
            end = py_max(end, words[index].end()?);
        }
        segments.push(Segment { text, start, end });
    }
    Ok(segments)
}

/// `_group`: the natural boundaries — pauses, enders, and the length caps.
fn group<W: Word>(words: &[W]) -> Result<Vec<Vec<usize>>, String> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for index in 0..words.len() {
        if let Some(&previous) = current.last()
            && breaks(words, previous, index)?
        {
            groups.push(std::mem::take(&mut current));
        }
        current.push(index);
        // A word at the very end has no `following`, so its punctuation never splits.
        if index + 1 < words.len() && ends_line(&words[index])? {
            groups.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    let mut pieces = Vec::new();
    for group in groups {
        pieces.extend(split_long(words, &group)?);
    }
    Ok(pieces)
}

/// `_normalise`: glue single-word scraps onto a neighbour.
///
/// A group this short is a scrap — a trailing particle, a breath — not a line. It joins the
/// previous line so reading order is undisturbed.
fn normalise<W: Word>(words: &[W], groups: Vec<Vec<usize>>) -> Result<Vec<Vec<usize>>, String> {
    let mut result: Vec<Vec<usize>> = Vec::new();
    let mut carry: Vec<usize> = Vec::new();
    for group in groups {
        if duration(words, &group)? < MIN_SECONDS && (!result.is_empty() || !carry.is_empty()) {
            // A scrap joins whatever is already waiting for it. Without the `carry`
            // fallback, a second scrap arriving before any real line overwrote the
            // first and lost its words.
            match result.last_mut() {
                Some(last) => last.extend_from_slice(&group),
                None => carry.extend_from_slice(&group),
            }
            continue;
        }
        if duration(words, &group)? < MIN_SECONDS {
            carry = group;
            continue;
        }
        let mut merged = std::mem::take(&mut carry);
        merged.extend_from_slice(&group);
        result.push(merged);
    }
    if !carry.is_empty() {
        match result.last_mut() {
            Some(last) => last.extend_from_slice(&carry),
            None => result.push(carry),
        }
    }
    Ok(result)
}

/// `_breaks`: `word.start - previous.end >= PAUSE`.
fn breaks<W: Word>(words: &[W], previous: usize, word: usize) -> Result<bool, String> {
    Ok(words[word].start()? - words[previous].end()? >= PAUSE)
}

/// `_ends_line`.
fn ends_line<W: Word>(word: &W) -> Result<bool, String> {
    let text = word.text()?;
    let text = text.trim_end_matches(is_space);
    let Some(last) = text.chars().next_back() else {
        return Ok(false);
    };
    if ENDERS.contains(last) {
        return Ok(true);
    }
    if CLOSERS.contains(last) {
        // A closing bracket after an ender ends the line; the bracket arrives as its own
        // "word" often enough to matter.
        return Ok(ENDERS.chars().any(|end| text.contains(end)));
    }
    Ok(false)
}

/// `_text`: join, collapse whitespace, then drop the model's spaces inside Japanese.
fn text_of<W: Word>(words: &[W], group: &[usize]) -> Result<String, String> {
    let mut joined = String::new();
    for (position, &index) in group.iter().enumerate() {
        if position > 0 {
            joined.push(' ');
        }
        joined.push_str(&words[index].text()?);
    }
    let collapsed = collapse_spaces(&joined);
    let text = collapsed.trim_matches(is_space);
    let mut out = text.to_string();
    // Japanese has no inter-word space; the model's spaces between kanji blocks are noise,
    // so drop them unless the line is mostly Latin.
    if japanese_ratio(&out) > 0.3 {
        out = drop_between_wide(&out);
        out = drop_before_mark(&out);
        out = drop_after_open(&out);
    }
    Ok(out.trim_matches(is_space).to_string())
}

/// `re.sub(r"\s+", " ", text)`, over Python's `\s`.
fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for ch in text.chars() {
        if is_space(ch) {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            out.push(ch);
            in_run = false;
        }
    }
    out
}

/// `re.sub(r"(?<=[^\x00-\x7F])\s+(?=[^\x00-\x7F])", "", text)`.
fn drop_between_wide(text: &str) -> String {
    rewrite_runs(text, |chars, start, end| {
        let preceded = start > 0 && !chars[start - 1].is_ascii();
        let followed = end < chars.len() && !chars[end].is_ascii();
        preceded && followed
    })
}

/// `re.sub(r"\s+(?=[、。！？…」』）])", "", text)`.
fn drop_before_mark(text: &str) -> String {
    rewrite_runs(text, |chars, _, end| {
        end < chars.len() && MARKS.contains(chars[end])
    })
}

/// `re.sub(r"(?<=[「『（])\s+", "", text)`.
fn drop_after_open(text: &str) -> String {
    rewrite_runs(text, |chars, start, _| {
        start > 0 && OPENERS.contains(chars[start - 1])
    })
}

/// Drop every maximal whitespace run for which `drop` is true, keeping the rest.
///
/// This is what the three look-around substitutions above do, written as the scan they are.
fn rewrite_runs(text: &str, drop: impl Fn(&[char], usize, usize) -> bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        if !is_space(chars[index]) {
            out.push(chars[index]);
            index += 1;
            continue;
        }
        let start = index;
        while index < chars.len() && is_space(chars[index]) {
            index += 1;
        }
        if !drop(&chars, start, index) {
            out.extend(&chars[start..index]);
        }
    }
    out
}

/// `_japanese_ratio`: the share of characters in the kana and unified ideograph blocks.
fn japanese_ratio(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let mut count = 0usize;
    let mut total = 0usize;
    for ch in text.chars() {
        total += 1;
        if ('\u{3040}'..='\u{30ff}').contains(&ch) || ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            count += 1;
        }
    }
    count as f64 / total as f64
}

/// `_duration`: `group[-1].end - group[0].start`.
fn duration<W: Word>(words: &[W], group: &[usize]) -> Result<f64, String> {
    // INFALLIBLE: every group this is called with came from `_group` or `_split_long`, and
    // neither can produce an empty one.
    let last = *group.last().expect("groups are never empty");
    let first = group[0];
    Ok(words[last].end()? - words[first].start()?)
}

/// `_split_long`: cut an over-long group where the singer actually takes a breath.
///
/// Splitting on character count cuts mid-word (`笑わ` / `ないで`), which reads as a typo. The
/// widest internal word gap is the real break, falling back to the midpoint only when the
/// words run together.
fn split_long<W: Word>(words: &[W], group: &[usize]) -> Result<Vec<Vec<usize>>, String> {
    if group.len() < 2 {
        return Ok(vec![group.to_vec()]);
    }
    if text_of(words, group)?.chars().count() <= MAX_CHARS && duration(words, group)? <= MAX_SECONDS
    {
        return Ok(vec![group.to_vec()]);
    }
    let mid = group.len() / 2;
    // Python's `max` is stable and compares tuples left to right, so the first maximal split
    // wins. A NaN gap makes every comparison false, which keeps the earlier candidate: that
    // is what `partial_cmp` returning `None` must mean here.
    let mut best = 1usize;
    let mut best_key: Option<(bool, f64, i64)> = None;
    for index in 1..group.len() {
        let key = (
            ends_line(&words[group[index - 1]])?,
            words[group[index]].start()? - words[group[index - 1]].end()?,
            -((index as i64 - mid as i64).abs()),
        );
        let better = match &best_key {
            None => true,
            Some(current) => key_greater(&key, current),
        };
        if better {
            best = index;
            best_key = Some(key);
        }
    }
    let mut pieces = split_long(words, &group[..best])?;
    pieces.extend(split_long(words, &group[best..])?);
    Ok(pieces)
}

/// Whether `left` compares greater than `right` as Python compares these tuples.
fn key_greater(left: &(bool, f64, i64), right: &(bool, f64, i64)) -> bool {
    if left.0 != right.0 {
        return left.0;
    }
    match left.1.partial_cmp(&right.1) {
        Some(std::cmp::Ordering::Greater) => true,
        Some(std::cmp::Ordering::Less) => false,
        Some(std::cmp::Ordering::Equal) => left.2 > right.2,
        None => false,
    }
}

/// `max(a, b)` for floats: `b` wins only when it is strictly greater, so a NaN keeps `a`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `min`'s fold for floats: `next` wins only when it is strictly smaller.
fn py_min(current: f64, next: f64) -> f64 {
    if next < current { next } else { current }
}

/// One entry in `collapse_repeats`' output.
///
/// The source returns the objects it was given, except where it replaced one with a fresh
/// `Segment` to widen the end. Identity matters: a caller that passed its own objects gets
/// them back, and a returned `Given` is never re-read here, so a line whose `.start` would
/// raise still leaves the function in Python.
pub enum Kept {
    Given(usize),
    Made(Segment),
}

impl Kept {
    fn text<L: Line>(&self, lines: &[L]) -> Result<String, String> {
        match self {
            Self::Given(index) => lines[*index].text(),
            Self::Made(segment) => Ok(segment.text.clone()),
        }
    }

    fn start<L: Line>(&self, lines: &[L]) -> Result<f64, String> {
        match self {
            Self::Given(index) => lines[*index].start(),
            Self::Made(segment) => Ok(segment.start),
        }
    }

    fn end<L: Line>(&self, lines: &[L]) -> Result<f64, String> {
        match self {
            Self::Given(index) => lines[*index].end(),
            Self::Made(segment) => Ok(segment.end),
        }
    }
}

/// Port of `collapse_repeats` (`src/stt2lrc/lines.py:173`).
///
/// `limit` defaults to `_MAX_REPEAT` in the source.
pub fn collapse_repeats<L: Line>(lines: &[L], limit: i64) -> Result<Vec<Kept>, String> {
    let mut out: Vec<Kept> = Vec::new();
    let mut run: i64 = 0;
    for index in 0..lines.len() {
        // Python short-circuits on `out`, so the first line's `.text` is never read.
        let repeated = match out.last() {
            None => false,
            Some(kept) => lines[index].text()? == kept.text(lines)?,
        };
        if repeated {
            run += 1;
            if run >= limit {
                // Move the kept line's end out to cover the extra occurrences.
                // INFALLIBLE: `repeated` is only true when `out` is non-empty.
                let kept = out.last().expect("checked above");
                let text = kept.text(lines)?;
                let start = kept.start(lines)?;
                let end = py_max(kept.end(lines)?, lines[index].end()?);
                out.pop();
                out.push(Kept::Made(Segment { text, start, end }));
                continue;
            }
        } else {
            run = 0;
        }
        out.push(Kept::Given(index));
    }
    Ok(out)
}

/// The source's default for `limit`, for the boundary.
pub const DEFAULT_LIMIT: i64 = MAX_REPEAT;

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed {
        text: String,
        start: f64,
        end: f64,
    }

    impl Fixed {
        fn new(text: &str, start: f64, end: f64) -> Self {
            Self {
                text: text.to_string(),
                start,
                end,
            }
        }
    }

    impl Word for Fixed {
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

    impl Line for Fixed {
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

    fn lines(words: &[Fixed]) -> Vec<(String, f64, f64)> {
        build_lines(words, -0.2)
            .expect("fixed words never fail")
            .into_iter()
            .map(|s| (s.text, s.start, s.end))
            .collect()
    }

    #[test]
    fn a_pause_splits_and_lead_in_pulls_the_start_back() {
        let words = [Fixed::new("hello", 1.0, 1.4), Fixed::new("world", 2.0, 2.5)];
        assert_eq!(
            lines(&words),
            vec![
                ("hello".to_string(), 1.2, 1.4),
                ("world".to_string(), 2.2, 2.5),
            ]
        );
    }

    #[test]
    fn lead_in_shifts_the_start_and_never_goes_negative() {
        // The default `lead_in=-0.2` is subtracted, so a word at 0.05 starts at 0.25.
        let words = [Fixed::new("first", 0.05, 1.0)];
        assert_eq!(lines(&words)[0].1, 0.25);
        // A word early enough to cross zero is clamped at 0.0.
        let words = [Fixed::new("first", 0.1, 1.0)];
        assert_eq!(lines(&words)[0].1, 0.1 - -0.2);
        let words = [Fixed::new("first", -0.5, 1.0)];
        assert_eq!(lines(&words)[0].1, 0.0);
    }

    #[test]
    fn punctuation_ends_a_line_even_without_a_pause() {
        let words = [
            Fixed::new("待って。", 1.0, 1.5),
            Fixed::new("わかってよ", 1.6, 2.5),
        ];
        let out = lines(&words);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "待って。");
    }

    #[test]
    fn a_closing_bracket_after_an_ender_still_ends_the_line() {
        let words = [
            Fixed::new("「行く。」", 1.0, 1.5),
            Fixed::new("と", 1.6, 1.8),
            Fixed::new("言った", 1.9, 2.6),
        ];
        assert_eq!(lines(&words).len(), 2);
    }

    #[test]
    fn japanese_spaces_between_wide_characters_are_dropped() {
        let words = [
            Fixed::new("待って", 1.0, 1.5),
            Fixed::new("わかってよ", 1.5, 2.5),
        ];
        assert_eq!(lines(&words)[0].0, "待ってわかってよ");
    }

    #[test]
    fn a_second_scrap_before_any_line_keeps_the_first_scrap() {
        // `carry` holds a scrap while there is no line to glue it to. A second scrap
        // arriving then used to overwrite the carry and lose its words.
        let words = [
            Fixed::new("a", 0.0, 0.1),
            Fixed::new("b", 0.2, 0.3),
            Fixed::new("real words here", 1.0, 3.0),
        ];
        assert_eq!(lines(&words)[0].0, "a b real words here");
    }

    #[test]
    fn a_latin_line_keeps_its_single_spaces() {
        let words = [Fixed::new("hello", 1.0, 1.4), Fixed::new("world", 1.4, 1.9)];
        assert_eq!(lines(&words)[0].0, "hello world");
    }

    #[test]
    fn a_scrap_is_glued_onto_the_previous_line() {
        // The second word is a 0.2 s blip: under `MIN_SECONDS`, so it merges back.
        let words = [Fixed::new("hello", 1.0, 1.9), Fixed::new("ooh", 2.5, 2.7)];
        assert_eq!(lines(&words).len(), 1);
    }

    #[test]
    fn an_over_long_line_is_split_on_its_widest_gap() {
        let words = [
            Fixed::new("aaaaaaaaaa", 1.0, 1.4),
            Fixed::new("bbbbbbbbbb", 1.45, 1.9),
            Fixed::new("cccccccccc", 3.0, 3.4),
        ];
        let out = lines(&words);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "aaaaaaaaaa bbbbbbbbbb");
        assert_eq!(out[1].0, "cccccccccc");
    }

    #[test]
    fn a_loop_collapses_and_keeps_the_furthest_end() {
        let segs = [
            Fixed::new("chorus", 1.0, 2.0),
            Fixed::new("chorus", 2.5, 3.5),
            Fixed::new("verse", 4.0, 5.0),
        ];
        let out = collapse_repeats(&segs, DEFAULT_LIMIT).expect("fixed lines never fail");
        assert_eq!(out.len(), 2);
        let kept = out[0].text(&segs).expect("fixed lines never fail");
        assert_eq!(kept, "chorus");
        assert_eq!(out[0].start(&segs).expect("fixed"), 1.0);
        assert_eq!(out[0].end(&segs).expect("fixed"), 3.5);
    }

    #[test]
    fn a_hook_the_song_separates_is_not_collapsed() {
        let segs = [
            Fixed::new("hook", 1.0, 2.0),
            Fixed::new("other", 2.0, 3.0),
            Fixed::new("hook", 3.0, 4.0),
        ];
        let out = collapse_repeats(&segs, DEFAULT_LIMIT).expect("fixed lines never fail");
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn python_whitespace_includes_the_ascii_separators() {
        assert!(is_space('\u{1c}'));
        assert!(is_space('\u{3000}'));
        assert!(!is_space('\u{feff}'));
        assert_eq!(collapse_spaces("a\u{1c}\u{1f}b"), "a b");
    }
}
