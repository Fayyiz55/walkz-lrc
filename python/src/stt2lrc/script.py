"""Script handling shared by the matcher and the romaji writer.

One normalisation has to be identical on both sides of an alignment or the
match silently degrades: NFKC (so half-width katakana and full-width Latin
collapse), katakana folded to hiragana, lowercased, and stripped to letters and
digits. Japanese punctuation never survives folding, which is what makes
`「nante」` and `nante` comparable.
"""

from __future__ import annotations

import unicodedata

__all__ = ["has_japanese", "has_kana", "has_kanji", "is_latin_only", "fold", "to_hiragana"]

_KANA = ((0x3041, 0x309F), (0x30A1, 0x30FF), (0xFF66, 0xFF9F))
_KANJI = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))
_KATAKANA = range(0x30A1, 0x30F7)
_KATAKANA_TO_HIRAGANA = 0x30A1 - 0x3041


def _in(ch: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in ranges)


def has_kana(text: str) -> bool:
    """Kana, including the half-width block."""
    return any(_in(ch, _KANA) for ch in text)


def has_kanji(text: str) -> bool:
    """Kanji, including the compatibility ideographs and iteration marks."""
    return any(_in(ch, _KANJI) or ch in "々〆ヶ" for ch in text)


def has_japanese(text: str) -> bool:
    """True when the line must get a romaji twin."""
    return has_kana(text) or has_kanji(text)


def is_latin_only(text: str) -> bool:
    """Letters but no Japanese: an English line, emitted once and left alone."""
    return not has_japanese(text) and any(ch.isalpha() for ch in text)


def to_hiragana(text: str) -> str:
    return "".join(
        chr(ord(ch) - _KATAKANA_TO_HIRAGANA) if ord(ch) in _KATAKANA else ch for ch in text
    )


def fold(text: str) -> str:
    """The comparison stream: NFKC, hiragana, lowercase, alphanumeric only."""
    normalised = to_hiragana(unicodedata.normalize("NFKC", text))
    return "".join(ch for ch in normalised.lower() if ch.isalnum())
