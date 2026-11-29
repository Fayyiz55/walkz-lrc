"""Locating a known lyric file inside a song.

Align mode is a different problem from transcription: the text is already
correct, so nothing here writes lyrics. It runs the same ASR pass only to get
*acoustic* word times, then maps the uploaded lines onto those times with a
monotonic character alignment.

Why character alignment rather than forced alignment over phonemes:

* it tolerates the ASR being wrong about *which* words were sung, as long as
  the shape of the line is roughly right — the uploaded text wins, always;
* it needs no per-language acoustic model, no phoneme dictionary and no
  grapheme-to-phoneme step, so Japanese and English go through one path;
* it handles repeated choruses, because the alignment is global and monotonic,
  so the second chorus maps to the second occurrence.

A line is only *anchored* when enough of its characters match the ASR stream
exactly (``min_confidence``). Lines that cannot be anchored — skipped lines,
ad-libs, lines the model misheard into something else — are interpolated
between their nearest anchored neighbours, by character length, and flagged
``anchored=False`` so the editor can point at them.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from .romaji import to_romaji
from .script import fold, has_japanese

__all__ = ["Word", "AlignedLine", "Alignment", "align", "NoMatchError"]

GAP = 12
SUB = 10
MAX_DP_CELLS = 12_000_000
MIN_LINE_GAP = 0.02
MIN_DURATION = 0.35
# Runs closer together than this are the same continuous singing.
CONTINUOUS = 0.5
# A single ASR word longer than this has probably swallowed a silence.
LONG_WORD = 1.5
# Neighbouring matched clusters this close are the same sung line, not a break.
EXTEND = 2.0


class NoMatchError(ValueError):
    """The lyrics share too little with the audio to place even one line."""


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class AlignedLine:
    text: str
    start: float
    end: float
    anchored: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class Alignment:
    lines: list[AlignedLine]
    anchored: int
    interpolated: int
    coverage: float
    asr_chars: int = 0
    lyric_chars: int = 0

    @property
    def total(self) -> int:
        return len(self.lines)


@dataclass(slots=True)
class _Fit:
    start: float | None = None
    end: float | None = None
    confidence: float = 0.0
    weight: int = 1
    first_word: int = -1
    last_word: int = -1


def align(
    words: list[Word],
    lines: list[str],
    *,
    lead_in: float = 0.08,
    duration_lead: float = 0.0,
    min_confidence: float = 0.35,
    min_coverage: float = 0.4,
) -> Alignment:
    """Place ``lines`` on the timeline of ``words``.

    ``words`` must be acoustic word timings (faster-whisper ``word_timestamps``)
    taken from the vocal stem. ``lead_in`` is subtracted from every anchored
    start so the line appears just before the vocal.

    ``duration_lead`` adds that fraction of the anchored word's own duration to the
    start. Whisper reports a word's boundary at its *first* consonant, which on
    legato singing lands well before the syllable is heard, and the error grows with
    the syllable — so a constant `lead_in` cannot correct it. Measured on two
    references (ADR-041): 0.25 improves both, on held-out halves as well as in
    sample, and reaches 235/145 ms from 355/170 ms. It defaults to 0.0 so a caller
    that has not opted in keeps the old behaviour exactly.

    ``min_coverage`` is the share of the uploaded text that must be found in the
    audio before the result is trusted; below it :class:`NoMatchError` is raised,
    which is what catches a lyric file for a different song. Raise it when the
    lyrics are known to be exact, lower it for a very loose transcription.
    """
    if not lines:
        return Alignment([], 0, 0, 0.0)

    asr, owners = _asr_stream(words)
    if not asr:
        raise NoMatchError("the audio produced no timed words")

    lyric, ranges = _lyric_stream(lines)
    mapping = _map_chars(asr, lyric)

    fits: list[_Fit] = []
    for lo, hi in ranges:
        weight = max(hi - lo, 1)
        fit = _Fit(weight=weight)
        length = hi - lo
        if length:
            span = _best_run(mapping, asr, lyric, lo, hi, words, owners)
            if span is not None:
                run, begin, end = span
                fit.confidence = run / length
                if fit.confidence >= min_confidence:
                    covered = [
                        owners[mapping[k]]
                        for k in range(begin, end + 1)
                        if mapping[k] is not None
                    ]
                    # The run that anchored the line can start mid-line: the model
                    # mishears the opening, so those characters never match. If the
                    # opening's own characters reach back over continuous singing,
                    # the sung line began there and the run is a late anchor.
                    first = _reach_back(mapping, owners, words, lo, begin, min(covered))
                    fit.start = words[first].start
                    fit.end = max(words[max(covered)].end, fit.start + MIN_DURATION)
                    fit.first_word = first
                    fit.last_word = max(covered)
        fits.append(fit)

    if not any(fit.start is not None for fit in fits):
        raise NoMatchError(
            "none of the uploaded lines could be located in the audio; "
            "check that the lyric file matches this recording"
        )

    # A line that matched nothing of its own was invented by the mapping: drop it
    # back to interpolated so the editor can point at it.
    _release_borrowed_words(fits)

    coverage = _run_coverage(mapping, asr, lyric)
    if coverage < min_coverage:
        raise NoMatchError(
            f"only {coverage:.0%} of the uploaded lyrics were found in the audio; "
            "the lyrics and the recording probably do not match"
        )

    starts, ends = _fill(fits, words)
    out: list[AlignedLine] = []
    previous = -MIN_LINE_GAP
    for line, fit, start, end in zip(lines, fits, starts, ends):
        anchored = fit.start is not None
        if anchored:
            start -= lead_in
            if duration_lead:
                first = words[fit.first_word]
                start += duration_lead * (first.end - first.start)
        start = max(start, 0.0)
        if start < previous + MIN_LINE_GAP:
            shift = previous + MIN_LINE_GAP - start
            start += shift
            end += shift
        end = max(end, start + 0.01)
        previous = start
        out.append(
            AlignedLine(
                text=line,
                start=start,
                end=end,
                anchored=anchored,
                confidence=round(fit.confidence, 3),
            )
        )

    anchored_count = sum(1 for line in out if line.anchored)
    return Alignment(
        lines=out,
        anchored=anchored_count,
        interpolated=len(out) - anchored_count,
        coverage=round(coverage, 4),
        asr_chars=len(asr),
        lyric_chars=len(lyric),
    )


def _release_borrowed_words(fits: list[_Fit]) -> None:
    """Un-anchor a line that only reused its neighbour's words.

    Character alignment will happily map a line onto the characters of the line
    before it, which anchors it on words already taken. A line keeps its anchor
    only if its span reaches past the previous anchored span, or if it is the more
    confident of the two.
    """
    changed = True
    while changed:
        changed = False
        for index in range(1, len(fits)):
            fit = fits[index]
            if fit.start is None:
                continue
            for other in range(index - 1, -1, -1):
                neighbour = fits[other]
                if neighbour.start is None:
                    continue
                # A real line starts on words the previous line did not already use.
                if fit.first_word <= neighbour.last_word:
                    fit.start = fit.end = None
                    changed = True
                break


def _run_coverage(mapping: list[int | None], asr: str, lyric: str, *, run: int = 3) -> float:
    """Share of the lyrics found in runs of ``run`` or more consecutive matches.

    Plain match counting overstates a wrong lyric file: `待って` keeps a stray `t`,
    an `e` and a second `t` in common with unrelated English. Requiring a run of
    exact matches is what separates a real placement from coincidence.
    """
    if not lyric:
        return 0.0
    matched = 0
    index = 0
    while index < len(lyric):
        if mapping[index] is not None and asr[mapping[index]] == lyric[index]:  # type: ignore[index]
            end = index
            while (
                end + 1 < len(lyric)
                and mapping[end + 1] is not None
                and mapping[end + 1] == mapping[end] + 1  # type: ignore[operator]
                and asr[mapping[end + 1]] == lyric[end + 1]  # type: ignore[index]
            ):
                end += 1
            if end - index + 1 >= run:
                matched += end - index + 1
            index = end + 1
        else:
            index += 1
    return matched / len(lyric)


def _asr_stream(words: list[Word]) -> tuple[str, list[int]]:
    chars: list[str] = []
    owners: list[int] = []
    for index, word in enumerate(words):
        # Both sides are folded through romaji, so Japanese text is compared by
        # pronunciation. That also means a kanji mismatch (`波` read as `ha`
        # instead of `nami`) only costs one character instead of the whole word.
        folded = fold(_sound(word.text))
        if not folded:
            continue
        chars.append(folded)
        owners.extend([index] * len(folded))
    return "".join(chars), owners


def _lyric_stream(lines: list[str]) -> tuple[str, list[tuple[int, int]]]:
    parts: list[str] = []
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for line in lines:
        folded = fold(_sound(line))
        ranges.append((cursor, cursor + len(folded)))
        parts.append(folded)
        cursor += len(folded)
    return "".join(parts), ranges


def _sound(text: str) -> str:
    """Comparable sound form: Japanese read through romaji, Latin left as-is."""
    return to_romaji(text) if has_japanese(text) else text


def _reach_back(
    mapping: list[int | None],
    owners: list[int],
    words: list[Word],
    lo: int,
    begin: int,
    anchor: int,
) -> int:
    """The word a line actually begins on, when its opening was misheard.

    ``_best_run`` anchors a line on the stretch that matched. A line the model
    misheard at the start anchors *late*, on a word sung part-way through it: the
    opening characters are in the sheet, they just have no exact match of their
    own — ``_best_run`` can only cluster exact matches, so it never sees them.
    The character alignment still maps them, by substitution, onto the words the
    model did hear there, and those are real words with real times. Their earliest
    one is where the sung line began; it is not an estimated rate.

    Only continuous singing is followed (``CONTINUOUS``). A mapped character
    across an instrumental break would otherwise drag the line back seconds, which
    is the failure ``_best_run`` was written to prevent; the same gap that means
    "one misheard word inside a sung phrase" is the right line to draw here.
    """
    opening = [k for k in range(lo, begin) if mapping[k] is not None]
    if not opening:
        return anchor
    first = owners[mapping[opening[0]]]
    if first >= anchor:
        return anchor
    gap = words[anchor].start - words[first].end
    return first if gap <= CONTINUOUS else anchor


def _best_run(
    mapping: list[int | None],
    asr: str,
    lyric: str,
    lo: int,
    hi: int,
    words: list[Word],
    owners: list[int],
) -> tuple[int, int, int] | None:
    """Pick the best stretch of one line to anchor on.

    Anchoring on the outermost matched character is what a short line, or a line
    the model partly misheard, goes wrong with: one stray character pulls the
    timestamp back across a whole instrumental break.

    Matches are clustered at audio pauses and the densest cluster wins, so evidence
    that is close together beats evidence spread out. Clusters within ``EXTEND``
    are then rejoined, because the same line sung straight through can still be
    split by a word the model got wrong.
    """
    matched_at = [
        k for k in range(lo, hi)
        if mapping[k] is not None and asr[mapping[k]] == lyric[k]  # type: ignore[index]
    ]
    if not matched_at:
        return None

    # A run of matching characters is not enough on its own: the model can leave a
    # stray match 15 s before the line, right across an instrumental break, with
    # every character of the real line still matching after it. Split the line
    # wherever the audio itself pauses, then keep the densest cluster rather than
    # the widest span.
    clusters: list[list[int]] = [[matched_at[0], matched_at[0]]]
    for k in matched_at[1:]:
        if _gap_between(mapping, words, owners, clusters[-1][1], k) > LONG_WORD:
            clusters.append([k, k])
        else:
            clusters[-1][1] = k

    def density(cluster: list[int]) -> tuple[int, float]:
        inside = sum(1 for k in matched_at if cluster[0] <= k <= cluster[1])
        span = _gap_between(mapping, words, owners, cluster[0], cluster[1])
        return inside, -span

    begin, end = max(clusters, key=density)

    # Take in a neighbouring cluster when only a short breath separates them: a
    # line sung straight through can be split by a word the model got wrong, and
    # half a line anchored late is worse than the whole line anchored early.
    position = clusters.index([begin, end])
    while position > 0 and _gap_between(
        mapping, words, owners, clusters[position - 1][1], begin
    ) <= EXTEND:
        begin = clusters[position - 1][0]
        position -= 1
    while position + 1 < len(clusters) and _gap_between(
        mapping, words, owners, end, clusters[position + 1][0]
    ) <= EXTEND:
        end = clusters[position + 1][1]
        position += 1

    # Then grow over the rest of the line while the characters keep matching — but
    # not back across a silence, which is what the clustering just removed.
    while end + 1 < hi and _matches(mapping, asr, lyric, end + 1, gap=1) and _close(
        mapping, words, owners, end, end + 1
    ):
        end += 1
    while begin - 1 >= lo and _matches(mapping, asr, lyric, begin - 1, gap=-1) and _close(
        mapping, words, owners, begin, begin - 1
    ):
        begin -= 1

    matched = sum(1 for k in range(begin, end + 1) if k in matched_at)
    return matched, begin, end


def _gap_between(
    mapping: list[int | None], words: list[Word], owners: list[int], first: int, second: int
) -> float:
    """Seconds of audio between two mapped lyric characters."""
    a = mapping[first]
    b = mapping[second]
    if a is None or b is None:
        return 0.0
    return abs(words[owners[b]].start - words[owners[a]].end)


def _close(
    mapping: list[int | None], words: list[Word], owners: list[int], first: int, second: int
) -> bool:
    """Whether two mapped characters sit closer than a silence."""
    return _gap_between(mapping, words, owners, first, second) <= LONG_WORD


def _matches(mapping: list[int | None], asr: str, lyric: str, index: int, *, gap: int) -> bool:
    """Exact match that also stays contiguous with its neighbour, ``gap`` away."""
    here = mapping[index]
    neighbour = mapping[index - gap] if 0 <= index - gap < len(mapping) else None
    return (
        here is not None
        and neighbour is not None
        and here == neighbour + gap
        and asr[here] == lyric[index]
    )


def _map_chars(asr: str, lyric: str) -> list[int | None]:
    """Monotonic map from lyric character index to ASR character index."""
    if not asr or not lyric:
        return [None] * len(lyric)
    if len(asr) * len(lyric) <= MAX_DP_CELLS:
        return _map_with_dp(asr, lyric)
    return _map_with_blocks(asr, lyric)


def _map_with_dp(asr: str, lyric: str) -> list[int | None]:
    """Global edit-distance alignment, one vectorised row at a time.

    Costs: exact match 0, substitution 10, gap 12. Substitution is cheaper than
    a pair of gaps on purpose: two sides may spell the same sung word with
    different kanji, and keeping the position is worth more than the spelling.
    Only *exact* matches count toward a line's confidence, so a freely
    substituted line still cannot anchor itself.
    """
    import numpy as np

    n, m = len(asr), len(lyric)
    code = np.frombuffer(lyric.encode("utf-32-le"), dtype=np.uint32)
    columns = np.arange(1, m + 1, dtype=np.int32)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    trace[:, 0] = 1  # consume an ASR character
    trace[0, :] = 2  # consume a lyric character

    previous = np.arange(m + 1, dtype=np.int32) * GAP
    for i in range(1, n + 1):
        diagonal = previous[:-1] + np.where(code == ord(asr[i - 1]), 0, SUB).astype(np.int32)
        upward = previous[1:] + GAP
        best = np.minimum(diagonal, upward)
        shifted = best - columns * GAP
        running = np.minimum.accumulate(shifted)
        row = running + columns * GAP
        direction = np.where(diagonal <= upward, 0, 1).astype(np.int8)
        direction[running < shifted] = 2
        trace[i, 1:] = direction
        previous = np.concatenate((np.array([i * GAP], dtype=np.int32), row))

    mapping: list[int | None] = [None] * m
    i, j = n, m
    while i > 0 or j > 0:
        step = trace[i, j]
        if step == 0 and i > 0 and j > 0:
            mapping[j - 1] = i - 1
            i -= 1
            j -= 1
        elif step == 1 and i > 0:
            i -= 1
        elif j > 0:
            j -= 1
        else:
            i -= 1
    return mapping


def _map_with_blocks(asr: str, lyric: str) -> list[int | None]:
    """Fallback for very long inputs: longest matching blocks, still monotonic."""
    mapping: list[int | None] = [None] * len(lyric)
    matcher = difflib.SequenceMatcher(None, lyric, asr, autojunk=False)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.a + offset] = block.b + offset
    return mapping


def _fill(fits: list[_Fit], words: list[Word]) -> tuple[list[float], list[float]]:
    """Timeline for every line: anchored times kept, the rest interpolated."""
    starts: list[float] = [0.0] * len(fits)
    ends: list[float] = [0.0] * len(fits)

    anchors = [index for index, fit in enumerate(fits) if fit.start is not None]
    first, last = anchors[0], anchors[-1]

    for index in anchors:
        starts[index] = fits[index].start  # type: ignore[assignment]
        ends[index] = fits[index].end  # type: ignore[assignment]

    # Before the first anchor: work backwards from it at a sane reading pace.
    if first > 0:
        head = fits[:first]
        available = max(starts[first], 0.0)
        spacing = min(2.5, available / len(head)) if available > 0 else 0.5
        spacing = max(spacing, 0.5)
        for offset, index in enumerate(range(first)):
            starts[index] = max(starts[first] - spacing * (first - offset), 0.0)
            ends[index] = starts[index] + spacing

    # Interior gaps: share the space by character count, each line at least 0.4 s.
    for left, right in zip(anchors, anchors[1:]):
        gap = right - left - 1
        if gap <= 0:
            continue
        span = starts[right] - ends[left]
        weights = [fits[index].weight for index in range(left + 1, right)]
        total = sum(weights) or 1
        if span < 0.4 * gap:
            span = 0.4 * gap
            origin = starts[right] - span
        else:
            origin = ends[left]
        cursor = origin
        for index, weight in zip(range(left + 1, right), weights):
            starts[index] = cursor
            cursor += span * weight / total
            ends[index] = cursor

    # After the last anchor: keep going at the same pace.
    if last < len(fits) - 1:
        cursor = ends[last]
        for index in range(last + 1, len(fits)):
            starts[index] = cursor
            cursor += 2.5
            ends[index] = cursor

    return starts, ends
