"""Turning word timings into lyric lines.

The model already decides where a phrase ends: it emits its own segments. Those
boundaries are used as line boundaries, because they are the only place in the
word stream where the singer is known to have stopped — measured on
`samples/sample3`, 93% of inter-word gaps are exactly 0.0 s, so a pause threshold
almost never fires and `_split_long` was cutting by arithmetic instead. Long
segments are still split, on their widest internal gap; Japanese and Latin lines
get different caps because a wide glyph costs two columns.

Every function here is pure so the rules can be tested without a GPU, and the
result is always editable afterwards: this only has to be a good starting point.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from .transcribe import Word

__all__ = [
    "Segment",
    "build_lines",
    "collapse_repeats",
    "MAX_CHARS",
    "MAX_CHARS_LATIN",
    "MAX_SECONDS",
]

PAUSE = 0.35
# A line longer than this is split even without a pause, because the player
# scrolls a whole line and a long one cannot be read at song pace.
#
# Two caps, because a character count is not the same size in both scripts. The
# Gemini reference for `samples/sample3` has Japanese lines of at most 22 chars
# but Latin lines with a median of 25 and a maximum of 55: one 26-character cap
# cut every long English line in half. Measured against that reference, the
# per-script cap moves line-break F1 from 0.44 to 0.76.
MAX_CHARS = 26
MAX_CHARS_LATIN = 56
MAX_SECONDS = 7.0
# Below this, a group is a blip rather than a line. Pauses and punctuation are
# respected as boundaries; this only catches the single-word scraps the model
# leaves behind between them.
MIN_SECONDS = 0.35
_MAX_REPEAT = 1

_ENDERS = "、。！？…‥!?"
_CLOSERS = "」』）】〕》\"'"
_OPENER = re.compile(r"^[「『（【〔《\"']+")


@dataclass(frozen=True, slots=True)
class Segment:
    text: str
    start: float
    end: float


def build_lines(words: Sequence[Word], *, lead_in: float = -0.2) -> list[Segment]:
    """Group words into (timestamp, text) lyric lines."""
    groups = _group(words)
    groups = _normalise(groups)
    return [
        Segment(
            text=_text(group),
            start=max(min(word.start for word in group) - lead_in, 0.0),
            end=max(word.end for word in group),
        )
        for group in groups
        if _text(group)
    ]


def _group(words: Sequence[Word]) -> list[list[Word]]:
    """The natural boundaries: the model's own segments, then pauses, enders, length."""
    groups: list[list[Word]] = []
    for piece in _split_at(words, _segment_breaks(words)):
        groups.extend(_split_on_pauses(piece))
    return [piece for group in groups for piece in _split_long(group)]


def _segment_breaks(words: Sequence[Word]) -> list[int]:
    """The indices where the model started a new segment.

    The model's segmentation is an acoustic decision about where the singing
    stopped, and it is the only such signal in the stream: on `samples/sample3`,
    93% of inter-word gaps are exactly 0.0 s (256 of 276), so `PAUSE` fires 12
    times, and line breaks were being invented by midpoint arithmetic. Using the
    segments took line-break F1 from 0.44 to 0.76 against the reference.

    A word without a `segment` attribute (an older fixture's stand-in) has nothing
    to compare, so it never breaks the line — the same fallback the Rust port's
    `Word::segment` makes.
    """
    return [
        index
        for index in range(1, len(words))
        if getattr(words[index], "segment", None)
        != getattr(words[index - 1], "segment", None)
    ]


def _split_at(words: Sequence[Word], cuts: Sequence[int]) -> list[list[Word]]:
    """Slice the stream at `cuts`, keeping every word exactly once."""
    # Nothing to cut is the common case, and copying via `list(words[...])` there
    # would index the caller's sequence for no reason — a mapping passed by mistake
    # raised `KeyError: slice(...)` instead of failing on the word it cannot read.
    if not cuts:
        return [list(words)]
    pieces: list[list[Word]] = []
    start = 0
    for cut in cuts:
        if cut > start:
            pieces.append(list(words[start:cut]))
            start = cut
    if start < len(words):
        pieces.append(list(words[start:]))
    return pieces


def _split_on_pauses(words: Sequence[Word]) -> list[list[Word]]:
    """The pauses and sentence enders inside one segment."""
    groups: list[list[Word]] = []
    current: list[Word] = []
    for index, word in enumerate(words):
        if current and _breaks(current[-1], word):
            groups.append(current)
            current = []
        current.append(word)
        following = words[index + 1] if index + 1 < len(words) else None
        if following is not None and _ends_line(word):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def _normalise(groups: list[list[Word]]) -> list[list[Word]]:
    """Glue single-word scraps onto a neighbour.

    A group this short is a scrap — a trailing particle, a breath — not a line. It
    joins the previous line so reading order is undisturbed.
    """
    result: list[list[Word]] = []
    carry: list[Word] = []
    for group in groups:
        if _duration(group) < MIN_SECONDS and (result or carry):
            # A scrap joins whatever is already waiting for it. Without the `carry`
            # fallback, a second scrap arriving before any real line overwrote the
            # first and lost its words.
            if result:
                result[-1].extend(group)
            else:
                carry.extend(group)
            continue
        if _duration(group) < MIN_SECONDS:
            carry = list(group)
            continue
        result.append(carry + list(group))
        carry = []
    if carry:
        if result:
            result[-1].extend(carry)
        else:
            result.append(carry)
    return result


def _breaks(previous: Word, word: Word) -> bool:
    return word.start - previous.end >= PAUSE


def _ends_line(word: Word) -> bool:
    text = word.text.rstrip()
    if not text:
        return False
    if text[-1] in _ENDERS:
        return True
    # A closing bracket after an ender (`。」`) still ends the line; the bracket
    # arrives as its own "word" often enough to matter.
    if text[-1] in _CLOSERS:
        return any(end in text for end in _ENDERS)
    return False


def _text(group: Iterable[Word]) -> str:
    # Whisper puts the space at the *head* of a token: `" You"`, `" know"`, `" I"`,
    # `"'ll"`, `" b"`, `"usters"`. So a stream that carries boundary whitespace is
    # authoritative about its own word boundaries and must be joined raw — joining it
    # with `" "` is what produced `Let 's` and `b usters`. A stream with no boundary
    # whitespace at all is synthetic (tests, fixtures) and needs the space.
    pieces = [word.text for word in group if word.text]
    if any(piece != piece.strip() for piece in pieces):
        joined = "".join(pieces)
    else:
        joined = " ".join(pieces)
    text = re.sub(r"\s+", " ", joined).strip()
    # Japanese has no inter-word space; the model's spaces between kanji blocks
    # are noise, so drop them unless the line is mostly Latin.
    if _japanese_ratio(text) > 0.3:
        text = re.sub(r"(?<=[^\x00-\x7F])\s+(?=[^\x00-\x7F])", "", text)
        text = re.sub(r"\s+(?=[、。！？…」』）])", "", text)
        text = re.sub(r"(?<=[「『（])\s+", "", text)
    return text.strip()


def _japanese_ratio(text: str) -> float:
    if not text:
        return 0.0
    count = sum(1 for ch in text if "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff")
    return count / len(text)


def _duration(group: Sequence[Word]) -> float:
    return group[-1].end - group[0].start


def _cap(text: str) -> int:
    """The length a line of this script may reach before it is split.

    Measured in characters for both, not display columns: the two measurements
    scored identically on `samples/sample3` (F1 0.76), so the width table buys
    nothing. Japanese is capped short because a wide glyph reads twice as long.
    """
    return MAX_CHARS if _japanese_ratio(text) > 0.3 else MAX_CHARS_LATIN


def _split_long(group: list[Word]) -> Iterator[list[Word]]:
    """Cut an over-long group where the singer actually takes a breath.

    Splitting on character count cuts mid-word (`笑わ` / `ないで`), which reads as a
    typo. The widest internal word gap is the real break, falling back to the
    midpoint only when the words run together.
    """
    if len(group) < 2:
        yield group
        return
    text = _text(group)
    if len(text) <= _cap(text) and _duration(group) <= MAX_SECONDS:
        yield group
        return

    mid = len(group) // 2
    best = max(
        range(1, len(group)),
        key=lambda index: (
            _ends_line(group[index - 1]),
            group[index].start - group[index - 1].end,
            -abs(index - mid),
        ),
    )

    yield from _split_long(group[:best])
    yield from _split_long(group[best:])


def collapse_repeats(lines: Sequence[Segment], *, limit: int = _MAX_REPEAT) -> list[Segment]:
    """Stop a line the model looped from running more than ``limit`` times.

    Whisper loops on choruses: the same line is emitted ten or twenty times in a
    row. Only consecutive identical *text* runs collapse, so a real repeated hook
    that the song separates with other lines survives.
    """
    out: list[Segment] = []
    run = 0
    for line in lines:
        if out and line.text == out[-1].text:
            run += 1
            if run >= limit:
                # Move the kept line's end out to cover the extra occurrences.
                out[-1] = Segment(out[-1].text, out[-1].start, max(out[-1].end, line.end))
                continue
        else:
            run = 0
        out.append(line)
    return out
