//! The Rust port of `src/stt2lrc/align.py`: placing known lyrics on a known timeline.
//!
//! Align mode is not transcription: the words are already correct, so the only question is
//! *where* each line sits. It answers it by pushing both sides through one character stream
//! and finding a monotonic edit alignment between them; anything a line cannot anchor on is
//! interpolated between its anchored neighbours.
//!
//! Three things here are not a transliteration, and each is load-bearing:
//!
//! * **The sound form is injected.** `_sound` reads Japanese through `to_romaji`, which
//!   ADR-019 keeps in the Python sidecar because lindera cannot supply `feature.kana`. So
//!   `align` takes a [`Sound`] rather than importing one: the PyO3 boundary points it at
//!   the original module and the front door points it at the sidecar.
//! * **The costs are `i32`, the trace is `i8`, and that is only safe because of the guard.**
//!   `MAX_DP_CELLS` bounds `n * m`, which bounds the largest cell at `(n + m) * GAP`; that
//!   fits `i32` with ~14x headroom. Remove the guard and this must become `i64`.
//! * **`_map_with_blocks` needs `difflib`'s own algorithm.** `SequenceMatcher` is gestalt
//!   pattern matching, not an LCS, and no crate reproduces it; `align.py:447` passes
//!   `autojunk=False` with no junk function, so only the popularity filter and the junk
//!   extension loops are inert. The transcription below is CPython's, in order.
//!
//! Everything is pure, and the result is a proposal: `jobs` is free to edit the times.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use script_rs::port::{fold, has_japanese};

/// A substitution costs this; an insertion or deletion costs [`GAP`].
///
/// Substitution is cheaper than a pair of gaps on purpose: the same sung word may be
/// spelled with different kanji on the two sides, and keeping the position is worth more
/// than the spelling. Only exact matches count toward a line's confidence, so a freely
/// substituted line still cannot anchor itself.
pub const SUB: i32 = 10;

/// The cost of one inserted or deleted character.
pub const GAP: i32 = 12;

/// Product of stream lengths above which the vectorised DP is abandoned for `difflib`.
pub const MAX_DP_CELLS: usize = 12_000_000;

/// Two line starts are pushed at least this far apart.
pub const MIN_LINE_GAP: f64 = 0.02;

/// A line is never shorter than this, however little the model heard.
pub const MIN_DURATION: f64 = 0.35;

/// Runs closer together than this are the same continuous singing.
#[allow(dead_code)]
pub const CONTINUOUS: f64 = 0.5;

/// A single ASR word longer than this has probably swallowed a silence.
pub const LONG_WORD: f64 = 1.5;

/// Neighbouring matched clusters this close are the same sung line, not a break.
pub const EXTEND: f64 = 2.0;

/// `_run_coverage`'s `run=3`: how many consecutive exact matches make a real placement.
pub const COVERAGE_RUN: usize = 3;

/// One acoustic word: something the model heard, and when.
///
/// A trait, not a struct, for the same reason as in `lines-rs`: the source reads the three
/// attributes lazily and in a fixed order, and which read fails first is what a caller sees.
pub trait Word {
    fn text(&self) -> Result<String, String>;
    fn start(&self) -> Result<f64, String>;
    fn end(&self) -> Result<f64, String>;
}

/// The sound form of Japanese text, supplied by whoever can produce it.
///
/// This is the one thing `align` cannot do alone: `_sound` reads Japanese through romaji so
/// both sides of the alignment compare by pronunciation instead of by glyph.
pub trait Sound {
    fn romaji(&self, text: &str) -> Result<String, String>;
}

/// One placed line.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedLine {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub anchored: bool,
    pub confidence: f64,
}

/// The whole result.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    pub lines: Vec<AlignedLine>,
    pub anchored: usize,
    pub interpolated: usize,
    pub coverage: f64,
    pub asr_chars: usize,
    pub lyric_chars: usize,
}

impl Alignment {
    /// `total`: how many lines the result holds.
    pub fn total(&self) -> usize {
        self.lines.len()
    }
}

/// What one line's search found. `start`/`end` stay `None` when it could not anchor.
#[derive(Clone, Debug)]
struct Fit {
    start: Option<f64>,
    end: Option<f64>,
    confidence: f64,
    weight: usize,
    first_word: i64,
    last_word: i64,
}

impl Fit {
    fn new(weight: usize) -> Self {
        Self {
            start: None,
            end: None,
            confidence: 0.0,
            weight,
            first_word: -1,
            last_word: -1,
        }
    }
}

/// Port of `align` (`src/stt2lrc/align.py:91`).
///
/// `lead_in` defaults to `0.08`, `duration_lead` to `0.0` (matching Python, where the
/// service is what opts in), `min_confidence` to `0.35`, `min_coverage` to `0.4`.
pub fn align<W: Word>(
    words: &[W],
    lines: &[String],
    lead_in: f64,
    duration_lead: f64,
    min_confidence: f64,
    min_coverage: f64,
    sound: &dyn Sound,
) -> Result<Alignment, String> {
    // `if not lines` comes before anything touches `words`, so an empty sheet is answered
    // even when the audio side is nonsense.
    if lines.is_empty() {
        return Ok(Alignment {
            lines: Vec::new(),
            anchored: 0,
            interpolated: 0,
            coverage: 0.0,
            asr_chars: 0,
            lyric_chars: 0,
        });
    }

    let (asr, owners) = asr_stream(words, sound)?;
    if asr.is_empty() {
        return Err("NoMatchError: the audio produced no timed words".to_string());
    }
    let (lyric, ranges) = lyric_stream(lines, sound)?;
    let mapping = map_chars(&asr, &lyric);

    let mut fits: Vec<Fit> = Vec::with_capacity(ranges.len());
    for &(lo, hi) in &ranges {
        let weight = if hi - lo > 1 { hi - lo } else { 1 };
        let mut fit = Fit::new(weight);
        let length = hi - lo;
        if length > 0
            && let Some((run, begin, end)) =
                best_run(&mapping, &asr, &lyric, lo, hi, words, &owners)?
        {
            fit.confidence = run as f64 / length as f64;
            if fit.confidence >= min_confidence {
                let mut first = usize::MAX;
                let mut last = 0usize;
                for mapped in mapping[begin..=end].iter().flatten() {
                    let owner = owners[*mapped];
                    first = first.min(owner);
                    last = last.max(owner);
                }
                // The run that anchored the line can start mid-line: the model mishears
                // the opening, so those characters never match. If the opening's own
                // characters reach back over continuous singing, the sung line began
                // there and the run is a late anchor.
                first = reach_back(&mapping, &owners, words, lo, begin, first)?;
                let start = words[first].start()?;
                let end = py_max(words[last].end()?, start + MIN_DURATION);
                fit.start = Some(start);
                fit.end = Some(end);
                fit.first_word = first as i64;
                fit.last_word = last as i64;
            }
        }
        fits.push(fit);
    }

    if !fits.iter().any(|fit| fit.start.is_some()) {
        return Err(
            "NoMatchError: none of the uploaded lines could be located in the audio; \
             check that the lyric file matches this recording"
                .to_string(),
        );
    }

    release_borrowed_words(&mut fits);

    let coverage = run_coverage(&mapping, &asr, &lyric, COVERAGE_RUN);
    if coverage < min_coverage {
        return Err(format!(
            "NoMatchError: only {:.0}% of the uploaded lyrics were found in the audio; \
             the lyrics and the recording probably do not match",
            coverage * 100.0
        ));
    }

    let (starts, ends) = fill(&fits);

    let mut out: Vec<AlignedLine> = Vec::with_capacity(lines.len());
    let mut previous = -MIN_LINE_GAP;
    for (index, line) in lines.iter().enumerate() {
        let fit = &fits[index];
        let anchored = fit.start.is_some();
        let mut start = starts[index];
        let mut end = ends[index];
        if anchored {
            start -= lead_in;
            if duration_lead != 0.0 {
                // Same as `align.py`: the first covered word's own duration, added so a
                // long syllable is corrected more than a short one.
                let first_word = &words[fit.first_word as usize];
                start += duration_lead * (first_word.end()? - first_word.start()?);
            }
        }
        start = py_max(start, 0.0);
        if start < previous + MIN_LINE_GAP {
            let shift = previous + MIN_LINE_GAP - start;
            start += shift;
            end += shift;
        }
        end = py_max(end, start + 0.01);
        previous = start;
        out.push(AlignedLine {
            text: line.clone(),
            start,
            end,
            anchored,
            confidence: round_half_even(fit.confidence, 3),
        });
    }

    let anchored_count = out.iter().filter(|line| line.anchored).count();
    Ok(Alignment {
        interpolated: out.len() - anchored_count,
        anchored: anchored_count,
        lines: out,
        coverage: round_half_even(coverage, 4),
        asr_chars: asr.len(),
        lyric_chars: lyric.len(),
    })
}

/// `_release_borrowed_words`: un-anchor a line that only reused its neighbour's words.
///
/// Character alignment will happily map a line onto the characters of the line before it,
/// which anchors it on words already taken. A line keeps its anchor only if its span reaches
/// past the previous anchored span.
fn release_borrowed_words(fits: &mut [Fit]) {
    loop {
        let mut changed = false;
        for index in 1..fits.len() {
            if fits[index].start.is_none() {
                continue;
            }
            for other in (0..index).rev() {
                if fits[other].start.is_none() {
                    continue;
                }
                // A real line starts on words the previous line did not already use.
                if fits[index].first_word <= fits[other].last_word {
                    fits[index].start = None;
                    fits[index].end = None;
                    changed = true;
                }
                break;
            }
        }
        if !changed {
            return;
        }
    }
}

/// `_run_coverage`: share of the lyrics found in runs of `run` or more exact matches.
///
/// Plain match counting overstates a wrong lyric file: `待って` keeps a stray `t`, an `e`
/// and a second `t` in common with unrelated English. Requiring a run of exact matches is
/// what separates a real placement from coincidence.
fn run_coverage(mapping: &[Option<usize>], asr: &[char], lyric: &[char], run: usize) -> f64 {
    if lyric.is_empty() {
        return 0.0;
    }
    let mut matched = 0usize;
    let mut index = 0usize;
    while index < lyric.len() {
        let here = mapping[index];
        if let Some(position) = here
            && asr[position] == lyric[index]
        {
            let mut end = index;
            while end + 1 < lyric.len() {
                let (Some(next), Some(current)) = (mapping[end + 1], mapping[end]) else {
                    break;
                };
                if next != current + 1 || asr[next] != lyric[end + 1] {
                    break;
                }
                end += 1;
            }
            if end - index + 1 >= run {
                matched += end - index + 1;
            }
            index = end + 1;
        } else {
            index += 1;
        }
    }
    matched as f64 / lyric.len() as f64
}

/// `_asr_stream`: what the model heard, folded to the comparison alphabet.
fn asr_stream<W: Word>(words: &[W], sound: &dyn Sound) -> Result<(Vec<char>, Vec<usize>), String> {
    let mut chars: Vec<char> = Vec::new();
    let mut owners: Vec<usize> = Vec::new();
    for (index, word) in words.iter().enumerate() {
        let folded = fold(sound_form(&word.text()?, sound)?)?;
        if folded.is_empty() {
            continue;
        }
        let pieces: Vec<char> = folded.chars().collect();
        owners.extend(std::iter::repeat_n(index, pieces.len()));
        chars.extend(pieces);
    }
    Ok((chars, owners))
}

/// The folded sheet and the half-open character range each line occupies.
type LyricStream = (Vec<char>, Vec<(usize, usize)>);

/// `_lyric_stream`: the same fold for the sheet, plus where each line starts and ends.
fn lyric_stream(lines: &[String], sound: &dyn Sound) -> Result<LyricStream, String> {
    let mut parts: Vec<char> = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(lines.len());
    let mut cursor = 0usize;
    for line in lines {
        let folded = fold(sound_form(line, sound)?)?;
        let length = folded.chars().count();
        ranges.push((cursor, cursor + length));
        parts.extend(folded.chars());
        cursor += length;
    }
    Ok((parts, ranges))
}

/// `_sound`: comparable sound form. Japanese is read through romaji, Latin is left alone.
fn sound_form(text: &str, sound: &dyn Sound) -> Result<String, String> {
    if has_japanese(text.to_string())? {
        sound.romaji(text)
    } else {
        Ok(text.to_string())
    }
}

/// `_reach_back`: the word a line actually begins on, when its opening was misheard.
///
/// `best_run` anchors a line on the stretch that matched. A line the model misheard at the
/// start anchors *late*, on a word sung part-way through it: the opening characters are in
/// the sheet, they just have no exact match of their own. Character mapping still places
/// them against the ASR, so their earliest word is a real word with a real time — the line's
/// opening, not an estimate. Only continuous singing is followed (`CONTINUOUS`): a stray
/// mapped character across an instrumental break would otherwise drag the line back seconds.
fn reach_back<W: Word>(
    mapping: &[Option<usize>],
    owners: &[usize],
    words: &[W],
    lo: usize,
    begin: usize,
    anchor: usize,
) -> Result<usize, String> {
    let Some(opening) = mapping[lo..begin].iter().find_map(|mapped| *mapped) else {
        return Ok(anchor);
    };
    let first = owners[opening];
    if first >= anchor {
        return Ok(anchor);
    }
    let gap = words[anchor].start()? - words[first].end()?;
    Ok(if gap <= CONTINUOUS { first } else { anchor })
}

/// `_best_run`: the densest stretch of one line to anchor on.
///
/// Anchoring on the outermost matched character is what a short line, or a line the model
/// partly misheard, goes wrong with: one stray character pulls the timestamp back across a
/// whole instrumental break. Matches are therefore clustered at audio pauses and the densest
/// cluster wins, so evidence close together beats evidence spread out.
fn best_run<W: Word>(
    mapping: &[Option<usize>],
    asr: &[char],
    lyric: &[char],
    lo: usize,
    hi: usize,
    words: &[W],
    owners: &[usize],
) -> Result<Option<(usize, usize, usize)>, String> {
    let mut matched_at: Vec<usize> = Vec::new();
    for k in lo..hi {
        if let Some(position) = mapping[k]
            && asr[position] == lyric[k]
        {
            matched_at.push(k);
        }
    }
    if matched_at.is_empty() {
        return Ok(None);
    }

    // Split the line wherever the audio itself pauses, then keep the densest cluster rather
    // than the widest span.
    let mut clusters: Vec<(usize, usize)> = vec![(matched_at[0], matched_at[0])];
    for &k in &matched_at[1..] {
        let last = clusters[clusters.len() - 1].1;
        if gap_between(mapping, words, owners, last, k)? > LONG_WORD {
            clusters.push((k, k));
        } else {
            let index = clusters.len() - 1;
            clusters[index].1 = k;
        }
    }

    let mut position = 0usize;
    let mut best_key = density(mapping, words, owners, &matched_at, clusters[0])?;
    for (index, cluster) in clusters.iter().enumerate().skip(1) {
        let key = density(mapping, words, owners, &matched_at, *cluster)?;
        if key_is_greater(&key, &best_key) {
            position = index;
            best_key = key;
        }
    }

    let mut begin = clusters[position].0;
    let mut end = clusters[position].1;

    // Take in a neighbouring cluster when only a short breath separates them: a line sung
    // straight through can be split by a word the model got wrong, and half a line anchored
    // late is worse than the whole line anchored early.
    while position > 0
        && gap_between(mapping, words, owners, clusters[position - 1].1, begin)? <= EXTEND
    {
        begin = clusters[position - 1].0;
        position -= 1;
    }
    while position + 1 < clusters.len()
        && gap_between(mapping, words, owners, end, clusters[position + 1].0)? <= EXTEND
    {
        end = clusters[position + 1].1;
        position += 1;
    }

    // Then grow over the rest of the line while the characters keep matching — but not back
    // across a silence, which is what the clustering just removed.
    while end + 1 < hi
        && matches_at(mapping, asr, lyric, end + 1, 1)
        && gap_between(mapping, words, owners, end, end + 1)? <= LONG_WORD
    {
        end += 1;
    }
    while begin > lo
        && matches_at(mapping, asr, lyric, begin - 1, -1)
        && gap_between(mapping, words, owners, begin, begin - 1)? <= LONG_WORD
    {
        begin -= 1;
    }

    let matched = matched_at
        .iter()
        .filter(|&&k| begin <= k && k <= end)
        .count();
    Ok(Some((matched, begin, end)))
}

/// `_best_run`'s `density(cluster)` key: `(inside, -span)`.
fn density<W: Word>(
    mapping: &[Option<usize>],
    words: &[W],
    owners: &[usize],
    matched_at: &[usize],
    cluster: (usize, usize),
) -> Result<(usize, f64), String> {
    let inside = matched_at
        .iter()
        .filter(|&&k| cluster.0 <= k && k <= cluster.1)
        .count();
    let span = gap_between(mapping, words, owners, cluster.0, cluster.1)?;
    Ok((inside, -span))
}

/// Python's `max` over `(usize, f64)` keys: compare left to right, first maximum wins.
///
/// A NaN span makes every comparison false, which is what keeps the earlier candidate; that
/// is what `partial_cmp` returning `None` has to mean here.
fn key_is_greater(left: &(usize, f64), right: &(usize, f64)) -> bool {
    if left.0 != right.0 {
        return left.0 > right.0;
    }
    left.1 > right.1
}

/// `_gap_between`: seconds of audio between two mapped lyric characters.
fn gap_between<W: Word>(
    mapping: &[Option<usize>],
    words: &[W],
    owners: &[usize],
    first: usize,
    second: usize,
) -> Result<f64, String> {
    let (Some(a), Some(b)) = (mapping[first], mapping[second]) else {
        return Ok(0.0);
    };
    // The read order is the source's: `words[owners[b]].start - words[owners[a]].end`.
    Ok((words[owners[b]].start()? - words[owners[a]].end()?).abs())
}

/// `_matches`: an exact match that also stays contiguous with its neighbour, `gap` away.
fn matches_at(
    mapping: &[Option<usize>],
    asr: &[char],
    lyric: &[char],
    index: usize,
    gap: i64,
) -> bool {
    let here = mapping[index];
    let neighbour_index = index as i64 - gap;
    let neighbour = if neighbour_index >= 0 && (neighbour_index as usize) < mapping.len() {
        mapping[neighbour_index as usize]
    } else {
        None
    };
    match (here, neighbour) {
        (Some(here), Some(neighbour)) => {
            here as i64 == neighbour as i64 + gap && asr[here] == lyric[index]
        }
        _ => false,
    }
}

/// `_map_chars`: monotonic map from lyric character index to ASR character index.
fn map_chars(asr: &[char], lyric: &[char]) -> Vec<Option<usize>> {
    if asr.is_empty() || lyric.is_empty() {
        return vec![None; lyric.len()];
    }
    let cells = (asr.len() as u128) * (lyric.len() as u128);
    if cells <= MAX_DP_CELLS as u128 {
        map_with_dp(asr, lyric)
    } else {
        map_with_blocks(asr, lyric)
    }
}

/// `_map_with_dp`: global edit-distance alignment, one row at a time.
///
/// Costs: exact match 0, substitution [`SUB`], gap [`GAP`]. The left-gap transition is folded
/// into a running minimum over `best[j] - j * GAP` (the source's `np.minimum.accumulate`),
/// which turns a three-way recurrence into two vector operations. `i32` is safe only because
/// [`MAX_DP_CELLS`] bounds the largest cell at `(n + m) * GAP`.
fn map_with_dp(asr: &[char], lyric: &[char]) -> Vec<Option<usize>> {
    let n = asr.len();
    let m = lyric.len();
    let stride = m + 1;
    let mut trace = vec![0i8; (n + 1) * stride];
    for slot in trace.iter_mut().take(m + 1) {
        *slot = 2; // consume a lyric character
    }
    for i in 1..=n {
        trace[i * stride] = 1; // consume an ASR character
    }

    let mut previous: Vec<i32> = (0..=m).map(|j| j as i32 * GAP).collect();
    let mut best = vec![0i32; m];
    let mut direction = vec![0i8; m];
    for i in 1..=n {
        let code = asr[i - 1];
        for j in 0..m {
            let diagonal = previous[j] + if code == lyric[j] { 0 } else { SUB };
            let upward = previous[j + 1] + GAP;
            best[j] = diagonal.min(upward);
            direction[j] = if diagonal <= upward { 0 } else { 1 };
        }
        let mut running = i32::MAX;
        for j in 0..m {
            let column = j as i32 + 1;
            let shifted = best[j] - column * GAP;
            running = running.min(shifted);
            if running < shifted {
                direction[j] = 2;
            }
            previous[j + 1] = running + column * GAP;
        }
        previous[0] = i as i32 * GAP;
        trace[i * stride + 1..i * stride + 1 + m].copy_from_slice(&direction);
    }

    let mut mapping: Vec<Option<usize>> = vec![None; m];
    let mut i = n;
    let mut j = m;
    while i > 0 || j > 0 {
        let step = trace[i * stride + j];
        if step == 0 && i > 0 && j > 0 {
            mapping[j - 1] = Some(i - 1);
            i -= 1;
            j -= 1;
        } else if step == 1 && i > 0 {
            i -= 1;
        } else if j > 0 {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    mapping
}

/// `_map_with_blocks`: `difflib`'s longest-matching-blocks fallback, still monotonic.
///
/// `SequenceMatcher(None, lyric, asr, autojunk=False)`: note the argument order, which is
/// what makes `asr` the second sequence — the one the popularity filter would have counted.
fn map_with_blocks(asr: &[char], lyric: &[char]) -> Vec<Option<usize>> {
    let mut mapping: Vec<Option<usize>> = vec![None; lyric.len()];
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (index, &ch) in asr.iter().enumerate() {
        b2j.entry(ch).or_default().push(index);
    }
    for (a, b, size) in matching_blocks(lyric, asr, &b2j) {
        for offset in 0..size {
            mapping[a + offset] = Some(b + offset);
        }
    }
    mapping
}

/// `SequenceMatcher.get_matching_blocks`, for `isjunk=None` and `autojunk=False`.
fn matching_blocks(
    a: &[char],
    b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
) -> Vec<(usize, usize, usize)> {
    let (la, lb) = (a.len(), b.len());
    let mut queue = vec![(0usize, la, 0usize, lb)];
    let mut found: Vec<(usize, usize, usize)> = Vec::new();
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = find_longest_match(a, b, b2j, alo, ahi, blo, bhi);
        if k > 0 {
            found.push((i, j, k));
            // LIFO, so the right fragment is processed first; the sort below makes that
            // immaterial, exactly as it does in `difflib`.
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    found.sort_unstable();

    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let (mut i1, mut j1, mut k1) = (0usize, 0usize, 0usize);
    for (i2, j2, k2) in found {
        if i1 + k1 == i2 && j1 + k1 == j2 {
            k1 += k2;
        } else {
            if k1 > 0 {
                out.push((i1, j1, k1));
            }
            i1 = i2;
            j1 = j2;
            k1 = k2;
        }
    }
    if k1 > 0 {
        out.push((i1, j1, k1));
    }
    // The source appends a zero-size sentinel; `align.py:449` relies on it being harmless.
    out.push((la, lb, 0));
    out
}

/// `SequenceMatcher.find_longest_match`, minus the junk loops that cannot fire.
///
/// `isjunk` is `None`, so `bjunk` is empty: the two junk-inclusive extension loops never run
/// and the two non-junk ones are the whole of the extension. `>` is strict, so the first
/// maximal block wins — `>=` would shift every downstream index.
fn find_longest_match(
    a: &[char],
    b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
    let mut j2len = vec![0usize; bhi.max(1)];
    for (i, &element) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut newj2len = vec![0usize; bhi.max(1)];
        if let Some(indices) = b2j.get(&element) {
            for &j in indices {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let run = if j == 0 { 0 } else { j2len[j - 1] } + 1;
                newj2len[j] = run;
                if run > bestsize {
                    besti = i + 1 - run;
                    bestj = j + 1 - run;
                    bestsize = run;
                }
            }
        }
        j2len = newj2len;
    }
    while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
        besti -= 1;
        bestj -= 1;
        bestsize += 1;
    }
    while besti + bestsize < ahi
        && bestj + bestsize < bhi
        && a[besti + bestsize] == b[bestj + bestsize]
    {
        bestsize += 1;
    }
    (besti, bestj, bestsize)
}

/// `_fill`: a timeline for every line, anchored times kept and the rest interpolated.
fn fill(fits: &[Fit]) -> (Vec<f64>, Vec<f64>) {
    let count = fits.len();
    let mut starts = vec![0.0f64; count];
    let mut ends = vec![0.0f64; count];

    let anchors: Vec<usize> = (0..count)
        .filter(|&index| fits[index].start.is_some())
        .collect();
    // INFALLIBLE: `_fill` runs only after the caller confirmed at least one anchor exists.
    let first = anchors[0];
    let last = anchors[anchors.len() - 1];

    for &index in &anchors {
        starts[index] = fits[index].start.unwrap_or(0.0);
        ends[index] = fits[index].end.unwrap_or(0.0);
    }

    // Before the first anchor: work backwards from it at a sane reading pace.
    if first > 0 {
        let available = py_max(starts[first], 0.0);
        let mut spacing = if available > 0.0 {
            py_min(2.5, available / first as f64)
        } else {
            0.5
        };
        spacing = py_max(spacing, 0.5);
        for offset in 0..first {
            starts[offset] = py_max(starts[first] - spacing * (first - offset) as f64, 0.0);
            ends[offset] = starts[offset] + spacing;
        }
    }

    // Interior gaps: share the space by character count, each line at least 0.4 s.
    for pair in anchors.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        let gap = right as i64 - left as i64 - 1;
        if gap <= 0 {
            continue;
        }
        let mut span = starts[right] - ends[left];
        let weights: Vec<usize> = (left + 1..right).map(|index| fits[index].weight).collect();
        let sum: usize = weights.iter().sum();
        let total = if sum == 0 { 1 } else { sum };
        let origin = if span < 0.4 * gap as f64 {
            span = 0.4 * gap as f64;
            starts[right] - span
        } else {
            ends[left]
        };
        let mut cursor = origin;
        for (index, &weight) in (left + 1..right).zip(weights.iter()) {
            starts[index] = cursor;
            cursor += span * weight as f64 / total as f64;
            ends[index] = cursor;
        }
    }

    // After the last anchor: keep going at the same pace.
    if last < count - 1 {
        let mut cursor = ends[last];
        for index in last + 1..count {
            starts[index] = cursor;
            cursor += 2.5;
            ends[index] = cursor;
        }
    }

    (starts, ends)
}

/// Python's `round(x, digits)`: round half to even on the exact binary value.
///
/// Implemented through the formatter because both Rust's `{:.n}` and Python's `round` produce
/// the double nearest the correctly rounded decimal, which is the property that matters when
/// the value is compared exactly. A non-finite value is returned untouched.
fn round_half_even(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.digits$}").parse::<f64>().unwrap_or(value)
}

/// `max(a, b)` for floats: `b` wins only when it is strictly greater, so a NaN keeps `a`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `min(a, b)` for floats: `b` wins only when it is strictly smaller.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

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

    /// No Japanese in these tests, so this is never called.
    struct NoSound;

    impl Sound for NoSound {
        fn romaji(&self, text: &str) -> Result<String, String> {
            Ok(text.to_string())
        }
    }

    fn words_of(pairs: &[(&str, f64, f64)]) -> Vec<Fixed> {
        pairs
            .iter()
            .map(|&(text, start, end)| Fixed::new(text, start, end))
            .collect()
    }

    fn run(words: &[Fixed], lines: &[&str]) -> Result<Alignment, String> {
        let owned: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
        align(words, &owned, 0.08, 0.0, 0.35, 0.4, &NoSound)
    }

    #[test]
    fn an_empty_sheet_is_answered_before_the_audio_is_read() {
        // No words at all: nothing may be read from them.
        let result = run(&[], &[]).expect("an empty sheet always succeeds");
        assert!(result.lines.is_empty());
        assert_eq!(result.coverage, 0.0);
        assert_eq!(result.total(), 0);
    }

    #[test]
    fn audio_without_timed_words_is_its_own_error() {
        let error = run(&[], &["anything"]).unwrap_err();
        assert_eq!(error, "NoMatchError: the audio produced no timed words");
    }

    #[test]
    fn an_exact_line_is_anchored_and_pulled_back_by_lead_in() {
        let words = words_of(&[("hello", 1.0, 1.4), ("world", 1.5, 1.9)]);
        let result = run(&words, &["hello world"]).expect("an exact line anchors");
        assert_eq!(result.anchored, 1);
        assert_eq!(result.lines[0].start, 1.0 - 0.08);
        assert_eq!(result.lines[0].confidence, 1.0);
    }

    #[test]
    fn a_line_the_audio_never_says_cannot_be_placed() {
        let words = words_of(&[("hello", 1.0, 1.4)]);
        let error = run(&words, &["utterly unrelated lyrics"]).unwrap_err();
        assert!(
            error.starts_with("NoMatchError: none of the uploaded lines"),
            "{error}"
        );
    }

    #[test]
    fn a_partly_wrong_sheet_is_rejected_on_coverage() {
        // One line of the sheet is in the audio; the rest is not, so coverage falls under the
        // default 40% and the whole result is refused rather than half-placed.
        let words = words_of(&[("hello", 1.0, 1.4), ("world", 1.5, 1.9)]);
        let error = run(&words, &["hello world", "qqqqqqqqqqqq", "wwwwwwwwwwww"]).unwrap_err();
        assert!(
            error.contains("of the uploaded lyrics were found"),
            "{error}"
        );
    }

    #[test]
    fn unanchored_lines_are_interpolated_between_their_neighbours() {
        let words = words_of(&[
            ("first", 1.0, 1.4),
            ("second", 5.0, 5.4),
            ("fourth", 9.0, 9.4),
        ]);
        let result = run(&words, &["first", "second", "fourth"]).expect("all three match");
        assert_eq!(result.anchored, 3);
        // Lead-in is subtracted from every anchored start.
        assert_eq!(result.lines[0].start, 0.92);
        assert_eq!(result.lines[1].start, 4.92);
        assert_eq!(result.lines[2].start, 8.92);
    }

    #[test]
    fn two_lines_anchored_on_the_same_moment_are_pushed_apart() {
        // Both lines land on the same words, so both start at the same second. The second is
        // pushed clear by the minimum gap rather than sharing the time — which is the whole
        // point of the `previous + MIN_LINE_GAP` shift. The relaxed thresholds let the
        // two-character lines anchor at all; the default 40% coverage would refuse them.
        let words = words_of(&[("ab", 1.0, 1.4), ("cd", 1.0, 1.4)]);
        let lines = ["ab".to_string(), "cd".to_string()];
        let result = align(&words, &lines, 0.08, 0.0, 0.0, 0.0, &NoSound).expect("relaxed");
        assert_eq!(result.anchored, 2);
        assert_eq!(result.lines[0].start, 0.92);
        assert!((result.lines[1].start - (0.92 + MIN_LINE_GAP)).abs() < 1e-12);
        assert_eq!(result.lines[1].end, 1.4 + MIN_LINE_GAP);
    }

    #[test]
    fn a_misheard_opening_anchors_the_line_where_it_was_sung() {
        // ADR-043. The lyric is `あいそ` but the model heard two other syllables first, so
        // `あ` and `い` have no exact match and `best_run` can only anchor on `そ` — the third
        // word. Reaching back to the word the opening maps onto puts the line at 1.0 s, which
        // is where it was sung. Nothing is estimated: that word's own time is used.
        let words = words_of(&[("x", 1.0, 1.3), ("y", 1.35, 1.7), ("そ", 1.8, 2.2)]);
        let lines = ["あいそ".to_string()];
        let result = align(&words, &lines, 0.0, 0.0, 0.0, 0.0, &NoSound).expect("relaxed");
        assert_eq!(result.anchored, 1);
        assert_eq!(result.lines[0].start, 1.0);
        assert_eq!(result.lines[0].end, 2.2);
    }

    #[test]
    fn the_opening_is_only_followed_across_continuous_singing() {
        // Same words, same anchor, but the opening sits before an instrumental break. Reaching
        // back over that silence is the failure `best_run` exists to prevent, so the line keeps
        // the anchor it earned at 6.0 s instead of jumping to 1.0 s.
        let words = words_of(&[("x", 1.0, 1.3), ("y", 1.35, 1.7), ("そ", 6.0, 6.4)]);
        assert!(6.0 - 1.7 > CONTINUOUS);
        let lines = ["あいそ".to_string()];
        let result = align(&words, &lines, 0.0, 0.0, 0.0, 0.0, &NoSound).expect("relaxed");
        assert_eq!(result.lines[0].start, 6.0);
    }

    #[test]
    fn the_dp_maps_an_identical_pair_one_to_one() {
        let asr: Vec<char> = "abc".chars().collect();
        let mapping = map_with_dp(&asr, &asr);
        assert_eq!(mapping, vec![Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn the_dp_prefers_a_substitution_to_a_pair_of_gaps() {
        // `axc` against `abc`: substituting the middle character (10) beats deleting and
        // inserting (24), so every character keeps a position.
        let asr: Vec<char> = "abc".chars().collect();
        let lyric: Vec<char> = "axc".chars().collect();
        let mapping = map_with_dp(&asr, &lyric);
        assert_eq!(mapping, vec![Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn the_dp_leaves_a_deleted_character_unmapped() {
        let asr: Vec<char> = "ac".chars().collect();
        let lyric: Vec<char> = "abc".chars().collect();
        let mapping = map_with_dp(&asr, &lyric);
        assert_eq!(mapping, vec![Some(0), None, Some(1)]);
    }

    #[test]
    fn both_mappers_agree_when_no_character_needs_substituting() {
        // The block path is a fallback, and it is not the same algorithm: `difflib` reports
        // only matching blocks, so it leaves substitutions unmapped where the DP keeps the
        // position. On a pair that needs none, the two do agree, which is what this pins.
        let cases: [(&str, &str); 4] = [
            ("abc", "abc"),
            ("ac", "abc"),
            ("abcdef", "abcdef"),
            ("hello world", "hello world"),
        ];
        for (left, right) in cases {
            let asr: Vec<char> = left.chars().collect();
            let lyric: Vec<char> = right.chars().collect();
            assert_eq!(
                map_with_dp(&asr, &lyric),
                map_with_blocks(&asr, &lyric),
                "left={left:?} right={right:?}"
            );
        }
    }

    #[test]
    fn the_two_mappers_pick_a_different_one_of_a_repeated_run() {
        // A doubled space is a run the two algorithms break on opposite sides. The choice is
        // arbitrary for either, but it must be *theirs*: Python's DP maps the second space
        // and `difflib` the first. Copying the DP's answer here would be right by luck.
        let asr: Vec<char> = "hello world".chars().collect();
        let lyric: Vec<char> = "hello  world".chars().collect();
        assert_eq!(
            map_with_dp(&asr, &lyric),
            vec![
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                None,
                Some(5),
                Some(6),
                Some(7),
                Some(8),
                Some(9),
                Some(10)
            ]
        );
        assert_eq!(
            map_with_blocks(&asr, &lyric),
            vec![
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                None,
                Some(6),
                Some(7),
                Some(8),
                Some(9),
                Some(10)
            ]
        );
    }

    #[test]
    fn a_substitution_is_mapped_by_the_dp_and_left_alone_by_difflib() {
        // The one place the two disagree, asserted rather than assumed: the DP charges 10 for
        // a substitution and keeps the position; `SequenceMatcher` only finds exact blocks.
        // This is why `MAX_DP_CELLS` is a correctness boundary, not a speed knob.
        let asr: Vec<char> = "abc".chars().collect();
        let lyric: Vec<char> = "axc".chars().collect();
        assert_eq!(map_with_dp(&asr, &lyric), vec![Some(0), Some(1), Some(2)]);
        assert_eq!(map_with_blocks(&asr, &lyric), vec![Some(0), None, Some(2)]);
    }

    #[test]
    fn the_guard_sends_a_huge_pair_to_the_block_path() {
        // 4000 * 4000 is over `MAX_DP_CELLS`, so this is the branch that has to exist; the
        // point is only that it returns a monotonic map of the right length.
        let asr: Vec<char> = "a".repeat(4000).chars().collect();
        let lyric: Vec<char> = "a".repeat(4000).chars().collect();
        assert!(asr.len() * lyric.len() > MAX_DP_CELLS);
        let mapping = map_chars(&asr, &lyric);
        assert_eq!(mapping.len(), lyric.len());
        let mut last = None;
        for mapped in mapping.iter().flatten() {
            if let Some(previous) = last {
                assert!(*mapped > previous, "the map must be monotonic");
            }
            last = Some(*mapped);
        }
    }

    #[test]
    fn coverage_counts_only_runs_of_three_or_more() {
        // Two isolated matches and one run of three: only the run counts.
        let asr: Vec<char> = "abcdef".chars().collect();
        let lyric: Vec<char> = "abxxxx".chars().collect();
        let mut mapping: Vec<Option<usize>> = vec![None; lyric.len()];
        mapping[0] = Some(2); // isolated exact match
        mapping[1] = Some(3);
        let covered = run_coverage(&mapping, &asr, &lyric, COVERAGE_RUN);
        assert_eq!(covered, 0.0);
    }

    #[test]
    fn coverage_ignores_a_run_that_is_not_contiguous_in_the_audio() {
        // The lyric characters match, but they map to audio positions 1 and 3: not a run.
        let asr: Vec<char> = "abcdefg".chars().collect();
        let lyric: Vec<char> = "xxx".chars().collect();
        let mut mapping: Vec<Option<usize>> = vec![None; lyric.len()];
        mapping[0] = Some(0);
        mapping[1] = Some(2);
        mapping[2] = Some(4);
        assert_eq!(run_coverage(&mapping, &asr, &lyric, COVERAGE_RUN), 0.0);
    }

    #[test]
    fn rounding_is_half_even_and_matches_python() {
        // `round(0.0625, 3)` is 0.062 in Python: half to even, not half up.
        assert_eq!(round_half_even(0.0625, 3), 0.062);
        assert_eq!(round_half_even(0.1875, 3), 0.188);
        assert_eq!(round_half_even(0.4375, 3), 0.438);
        assert_eq!(round_half_even(0.9995, 3), 1.0);
        assert!(round_half_even(f64::NAN, 3).is_nan());
        assert_eq!(round_half_even(f64::INFINITY, 4), f64::INFINITY);
    }

    #[test]
    fn python_min_and_max_keep_the_first_value_at_a_nan() {
        // `1.0 > NaN` is false, so `py_max` keeps its first argument when it is the NaN.
        assert!(py_max(f64::NAN, 1.0).is_nan());
        assert_eq!(py_max(1.0, f64::NAN), 1.0);
        assert!(py_min(f64::NAN, 1.0).is_nan());
        assert_eq!(py_min(1.0, f64::NAN), 1.0);
    }

    #[test]
    fn a_line_borrowing_its_predecessors_words_is_un_anchored() {
        // Tested on the function rather than through `align`: reaching this state from a
        // clean input needs the character mapping to send two lines onto the same words,
        // which the recorded cases do only through NaN and infinity timings. The rule is
        // simple enough to state directly.
        let mut fits = vec![
            Fit {
                start: Some(1.0),
                end: Some(2.0),
                first_word: 0,
                last_word: 3,
                ..Fit::new(1)
            },
            Fit {
                start: Some(3.0),
                end: Some(4.0),
                first_word: 2, // starts inside the previous line's span
                last_word: 5,
                ..Fit::new(1)
            },
        ];
        release_borrowed_words(&mut fits);
        assert_eq!(fits[0].start, Some(1.0), "the first line keeps its anchor");
        assert_eq!(fits[1].start, None, "the borrower is released");
        assert_eq!(fits[1].end, None);
    }

    #[test]
    fn a_line_that_starts_after_its_predecessor_keeps_its_anchor() {
        let mut fits = vec![
            Fit {
                start: Some(1.0),
                end: Some(2.0),
                first_word: 0,
                last_word: 3,
                ..Fit::new(1)
            },
            Fit {
                start: Some(3.0),
                end: Some(4.0),
                first_word: 4, // past the previous line's last word
                last_word: 5,
                ..Fit::new(1)
            },
        ];
        release_borrowed_words(&mut fits);
        assert_eq!(fits[1].start, Some(3.0));
    }

    #[test]
    fn release_is_transitive_through_an_un_anchored_line() {
        // The middle line is released, so the third compares against the first — which is
        // why the loop repeats until nothing changes.
        let mut fits = vec![
            Fit {
                start: Some(1.0),
                end: Some(2.0),
                first_word: 0,
                last_word: 3,
                ..Fit::new(1)
            },
            Fit {
                start: Some(3.0),
                end: Some(4.0),
                first_word: 1,
                last_word: 2,
                ..Fit::new(1)
            },
            Fit {
                start: Some(5.0),
                end: Some(6.0),
                first_word: 2, // borrows from the first line too
                last_word: 7,
                ..Fit::new(1)
            },
        ];
        release_borrowed_words(&mut fits);
        assert_eq!(fits[0].start, Some(1.0));
        assert_eq!(fits[1].start, None);
        assert_eq!(fits[2].start, None);
    }

    #[test]
    fn japanese_asks_the_injected_sound_source() {
        use std::cell::RefCell;

        // A Japanese line only reaches the comparison stream through the sound source, so
        // recording the calls is how we know the injection actually happens.
        struct Recorder {
            seen: RefCell<Vec<String>>,
        }
        impl Sound for Recorder {
            fn romaji(&self, text: &str) -> Result<String, String> {
                self.seen.borrow_mut().push(text.to_string());
                Ok("kimi".to_string())
            }
        }
        let sound = Recorder {
            seen: RefCell::new(Vec::new()),
        };
        let result = align(
            &words_of(&[("kimi", 1.0, 1.4)]),
            &["君".to_string()],
            0.08,
            0.0,
            0.35,
            0.4,
            &sound,
        )
        .expect("both sides fold to `kimi`");
        assert_eq!(result.anchored, 1);
        assert_eq!(*sound.seen.borrow(), vec!["君".to_string()]);
    }

    #[test]
    fn a_sound_source_that_fails_is_reported_unchanged() {
        struct Broken;
        impl Sound for Broken {
            fn romaji(&self, _text: &str) -> Result<String, String> {
                Err("RuntimeError: sidecar is gone".to_string())
            }
        }
        let error = align(
            &words_of(&[("君", 1.0, 1.4)]),
            &["君".to_string()],
            0.08,
            0.0,
            0.35,
            0.4,
            &Broken,
        )
        .unwrap_err();
        assert_eq!(error, "RuntimeError: sidecar is gone");
    }
}
