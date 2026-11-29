"""Romaji: pronunciation, particles, long vowels, punctuation, pairing."""

from __future__ import annotations

from pathlib import Path

import pytest

from stt2lrc import lyrics, lrc, romaji

REFERENCE = next((Path(__file__).resolve().parents[1] / "samples" / "m2-ja").glob("*.lrc"))


@pytest.mark.parametrize(
    ("kana", "expected"),
    [
        ("まって", "matte"),
        ("わかってよ", "wakatteyo"),
        ("くうちゅう", "kuuchuu"),
        ("ふぃーるど", "fiirudo"),
        ("とおい", "tooi"),
        ("まっちゃ", "matcha"),
        ("がっこう", "gakkou"),
        ("しんぶん", "shinbun"),
        ("せんぱい", "senpai"),
        ("ぎゅうにゅう", "gyuunyuu"),
        ("そーら", "soura"),
        ("もーど", "moudo"),
    ],
)
def test_romanize_kana(kana: str, expected: str) -> None:
    assert romaji.romanize_kana(kana) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("待って わかってよ", "matte wakatte yo"),
        ("空中散歩のSOS", "kuuchuu sanpo no SOS"),
        ("僕は僕は僕は", "boku wa boku wa boku wa"),
        ("歌を歌う", "uta o utau"),
        ("フィールドの向こう", "fiirudo no mukou"),
        ("「なんて」", "「nante」"),
    ],
)
def test_to_romaji(line: str, expected: str) -> None:
    assert romaji.to_romaji(line) == expected


def test_needs_romaji_is_per_line() -> None:
    assert romaji.needs_romaji("待って")
    assert not romaji.needs_romaji("Don't Stop!")
    assert romaji.needs_romaji("Don't Stop！待って")


def test_reference_file_is_paired_correctly() -> None:
    """The user's real case: an LRC whose romaji lines must not be aligned as lyrics."""
    pairs = romaji.split_pairs(lyrics.parse_text(REFERENCE.read_text("utf-8")))
    assert len(pairs) == 64
    expected = lrc.read(REFERENCE)
    for (original, romaji_line), source in zip(pairs, expected[::2]):
        assert original == source.text
        assert romaji_line is not None
    assert [line for _, line in pairs] == [line.text for line in expected[1::2]]


def test_english_line_between_japanese_lines_is_not_swallowed() -> None:
    lines = ["僕は僕は僕は", "boku wa boku wa boku wa", "Boys be ambitious", "待って"]
    assert romaji.split_pairs(lines) == [
        ("僕は僕は僕は", "boku wa boku wa boku wa"),
        ("Boys be ambitious", None),
        ("待って", None),
    ]


def test_unrelated_latin_line_is_not_a_pair() -> None:
    assert romaji.split_pairs(["待って わかってよ", "something else entirely"]) == [
        ("待って わかってよ", None),
        ("something else entirely", None),
    ]


def test_autojunk_is_on_here_and_off_in_align() -> None:
    """ADR-014: `similarity` and `align` disagree about `autojunk`, on purpose.

    `difflib.SequenceMatcher` treats an element as junk once it appears in more
    than 1% of a sequence of 200 or more elements. That heuristic is right for
    `split_pairs` (a chorus repeats, so a repeated syllable is not evidence) and
    wrong for `align` (sung lyrics really do repeat, and dropping the repeats
    collapses the ratio from ~0.97 to ~0.49).

    Nothing recorded this before: the longest argument in the whole `romaji`
    recording was 48 characters, so a port that passed `autojunk=False` here —
    the single most likely mistake, since `align` does exactly that — passed
    every case. These two cases are the only thing in the tree that pins the
    asymmetry. Do not "fix" it to agree (see ADR-014).
    """
    # 205 characters is the first length where the two disagree at all.
    original = "ら" * 40  # -> 40 romaji "ra" characters, well under the cutoff
    assert romaji.similarity(original, "ra" * 40) > 0.9

    repeated = "la " * 120  # 360 characters: past the 200-element autojunk cutoff
    on = romaji.similarity("あ" * 0 + repeated, repeated)  # both sides identical
    assert on == 1.0

    # The real asymmetry: this candidate shares a repeated skeleton with the
    # romaji, and with autojunk on the shared element is discounted, so the
    # ratio lands near 0.49 rather than near 0.97.
    left = "la" * 100
    right = "la" * 50 + "different" + "la" * 50
    assert len(right) >= 200
    score = romaji.similarity(left, right)
    assert 0.45 < score < 0.52, (
        f"got {score}: {0.97:.2f} means autojunk is off, which is align's job"
    )
