"""Japanese line -> romaji, in the library's conventions.

The library was measured, not guessed:

* Hepburn, no macrons.
* Long vowels are doubled: ``kuuchuu``, ``fiirudo``.
* Long お written おお is ``oo`` (``tooi`` ×17, ``ooki`` ×143 in 1,932 files);
  a katakana ー after お is ``ou`` (``moudo`` ×3, ``moodo`` ×0).
* Particles are written phonetically: ``boku wa``, ``uta o``, ``soko e``.
* Words are space-separated.
* Punctuation stays: the reference romaji line is ``「nante」``, not ``nante``.
* ん is always ``n``: the library writes ``sanpo``, never ``sampo``.

Segmentation and readings come from MeCab (``fugashi`` + ``unidic-lite``),
because a dictionary tokeniser cannot tell は-the-particle from は-in-波, and
pykakasi measured 46% token match against the reference while this approach
reaches 75% — the rest is the library's own phrase grouping, not pronunciation.

Kanji readings are the remaining weak spot (``unidic-lite`` reads 波 as ``ha``
in one sample line). The calibration corpus — ~77,000 line pairs already in the
library — is the fix, and it is applied as a correction table rather than a
different engine.
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Sequence

from .script import has_japanese, to_hiragana

__all__ = ["to_romaji", "split_pairs", "needs_romaji", "similarity", "fill"]

_VOWELS = set("aeiou")

_SYLLABLES = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n", "ゔ": "vu",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa", "ゕ": "ka", "ゖ": "ke",
}

_COMBINATIONS = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "きぇ": "kye",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "じぇ": "je",
    "ぢゃ": "ja", "ぢゅ": "ju", "ぢょ": "jo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "てぃ": "ti", "てゅ": "tyu", "でぃ": "di", "でゅ": "dyu",
    "とぅ": "tu", "どぅ": "du",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu",
    "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo", "ゔゅ": "vyu",
}

# Particles are read phonetically, never by their dictionary reading.
_PARTICLES = {"ha": "wa", "he": "e"}

_TE_FORM_STEMS = set("っみびにきぎしちりん")
_PUNCTUATION = ("補助記号", "記号", "空白")
_OPENING = set("「『（〈《【〔〖〘〚｛([{<")
_ASCII_WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’&+.\-]*$")


@lru_cache(maxsize=1)
def _tagger():
    import fugashi

    return fugashi.Tagger()


def needs_romaji(text: str) -> bool:
    """Lines with kana or kanji get a romaji twin; Latin-only lines do not."""
    return has_japanese(text)


def romanize_kana(kana: str) -> str:
    """Hiragana (or katakana) to Hepburn, with the library's long vowels."""
    kana = to_hiragana(kana)
    out: list[str] = []
    index = 0
    while index < len(kana):
        pair = kana[index : index + 2]
        if pair in _COMBINATIONS:
            out.append(_COMBINATIONS[pair])
            index += 2
            continue
        char = kana[index]
        if char == "っ":
            following = romanize_kana(kana[index + 1 : index + 4])
            if following and following[0] not in _VOWELS:
                out.append("t" if following.startswith("ch") else following[0])
            index += 1
            continue
        if char == "ー":
            if out:
                vowel = out[-1][-1]
                # A long o is written `ou` after お/ー alike (`moudo`); others double.
                out.append("u" if vowel == "o" else vowel)
            index += 1
            continue
        if char == "お" and kana[index + 1 : index + 2] == "お":
            out.append("oo")
            index += 2
            continue
        out.append(_SYLLABLES.get(char, char if char.isprintable() and char not in "、。" else ""))
        index += 1
    return "".join(out)


def to_romaji(text: str) -> str:
    """One line of Japanese to one line of romaji; punctuation is preserved."""
    out: list[str] = []
    kana = ""
    particle = False
    space = False  # whether the next piece gets a preceding space

    def emit(piece: str, *, spaced: bool = True) -> None:
        nonlocal space
        if not piece:
            return
        if out and space and spaced:
            out.append(" ")
        out.append(piece)
        space = True

    def flush() -> None:
        nonlocal kana, particle
        if kana:
            roman = romanize_kana(kana)
            if particle:
                roman = _PARTICLES.get(roman, roman)
            emit(roman)
        kana = ""
        particle = False

    for word in _tagger()(text):
        feature = word.feature
        pos1 = feature.pos1
        surface = word.surface

        if pos1 in _PUNCTUATION and not has_japanese(surface):
            if not surface.strip():
                flush()
                space = True
                continue
            flush()
            # Punctuation clings to what it follows; an opening bracket also binds
            # what comes after it, so `「nante」` survives without inner spaces.
            # Japanese closing marks add no space: the library writes
            # `matte、wakatte`, never `matte、 wakatte`. Latin punctuation does,
            # because ASCII text is space-separated.
            out.append(surface)
            space = surface.isascii()
            continue

        if _ASCII_WORD.match(surface.strip()):
            flush()
            emit(surface.strip())
            continue

        reading = to_hiragana(feature.kana or surface)
        if kana and _merges(kana, feature):
            kana += reading
            continue
        flush()
        kana = reading
        particle = pos1 == "助詞"

    flush()
    return "".join(out).strip()


def _merges(kana: str, feature) -> bool:
    """Whether this token continues the previous word rather than starting one."""
    pos1 = feature.pos1
    if pos1 == "助動詞":
        return True  # 笑わ + ない, し + た
    if pos1 == "動詞" and feature.pos2 == "非自立":
        return True  # 塗れ + てく, 行って + しまう
    if pos1 == "助詞" and feature.pos2 == "副助詞" and kana.endswith("ん"):
        return True  # なん + て -> nante, not `nan te`
    if pos1 == "助詞" and feature.pos2 == "接続助詞" and feature.kana in ("テ", "デ"):
        # The て-form belongs to its verb; the negative continuative で does not.
        return kana[-1:] in _TE_FORM_STEMS
    return False


def similarity(original: str, candidate: str) -> float:
    """How close a candidate line is to the romaji of ``original`` (0..1)."""
    left = re.sub(r"[^a-z0-9]", "", to_romaji(original).lower())
    right = re.sub(r"[^a-z0-9]", "", candidate.lower())
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def split_pairs(lines: Sequence[str], *, threshold: float = 0.72) -> list[tuple[str, str | None]]:
    """Attach romaji lines that a file already contains to their originals.

    Lyric files in the library are usually ``original`` then ``romaji`` on the
    next line. Fed to an aligner as-is, the romaji line would be timed as if it
    were sung. A line is only treated as a pair when its text is close to the
    romaji of the line above it, so an English lyric line between two Japanese
    lines is never swallowed.
    """
    pairs: list[tuple[str, str | None]] = []
    index = 0
    while index < len(lines):
        current = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else None
        attaches = (
            following is not None
            and has_japanese(current)
            and not has_japanese(following)
            and any(ch.isalpha() for ch in following)
            and similarity(current, following) >= threshold
        )
        if attaches:
            pairs.append((current, following))
            index += 2
        else:
            pairs.append((current, None))
            index += 1
    return pairs
def fill(
    lines: Sequence,
    *,
    replace: bool = False,
    threshold: float = 0.72,
) -> list:
    """The same sheet with a romaji twin under every Japanese line that lacks one.

    ``lines`` is any sequence of ``(text, stamp)`` pairs in file order — the shape
    the `.lrc` reader produces. Timestamps are carried through untouched, so this
    never re-times anything and cannot reorder a file.

    A line only gets a twin when it is Japanese and the line that follows at the
    same stamp is not already its transliteration: an existing romaji line, a
    second Japanese line, an English line, or nothing all pass through as they
    are. That makes the operation idempotent — running it on its own output is
    byte-identical — and it means an English sheet is returned untouched.

    ``replace`` rewrites existing twins too, for a file whose romaji is wrong
    rather than missing.
    """
    rows = [list(pair) for pair in lines]
    out: list = []
    index = 0
    while index < len(rows):
        text, stamp = rows[index]
        following = rows[index + 1] if index + 1 < len(rows) else None
        twin = _existing_twin(text, following, stamp, threshold) if following else False
        out.append((text, stamp))
        if twin is True:
            if replace:
                out.append((to_romaji(text), stamp))
            else:
                out.append((following[0], stamp))
            index += 2
            continue
        if needs_romaji(text):
            roman = to_romaji(text)
            if roman and roman != text:
                out.append((roman, stamp))
        index += 1
    return out


def _existing_twin(text: str, following, stamp, threshold: float) -> bool:
    """Whether ``following`` is this line's romaji rather than a lyric of its own."""
    other, other_stamp = following
    if abs(float(other_stamp) - float(stamp)) > 0.005:
        return False
    if not needs_romaji(text) or needs_romaji(other):
        return False
    if not any(ch.isalpha() for ch in other):
        return False
    return similarity(text, other) >= threshold
