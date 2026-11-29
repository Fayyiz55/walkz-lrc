"""Align mode: placing a known lyric file on a song's timeline."""

from __future__ import annotations

import pytest

from stt2lrc.align import CONTINUOUS, NoMatchError, Word, align


def speech(text: str, start: float, rate: float = 0.22) -> list[Word]:
    """Fake ASR: one word per space, `rate` seconds apart."""
    words = []
    cursor = start
    for token in text.split():
        words.append(Word(token, cursor, cursor + rate * 0.9))
        cursor += rate
    return words


def test_lines_land_on_the_words_that_were_sung() -> None:
    words = speech("matte wakatte yo", 2.0) + speech("boku no uta o", 10.0)
    result = align(words, ["待って わかってよ", "僕の歌を"])

    assert result.anchored == 2
    assert result.interpolated == 0
    assert result.coverage == 1.0
    assert result.lines[0].start == pytest.approx(2.0 - 0.08)
    assert result.lines[1].start == pytest.approx(10.0 - 0.08)
    assert all(line.anchored for line in result.lines)


def test_lead_in_is_clamped_at_zero() -> None:
    result = align(speech("a i u", 0.03), ["あいう"], lead_in=0.08)
    assert result.lines[0].start == 0.0


def test_skipped_line_is_interpolated_and_flagged() -> None:
    words = speech("kimi ga toukuita", 5.0) + speech("boku wa", 20.0)
    lines = ["君が遠のいた", "（Woah）", "僕は"]
    result = align(words, lines)

    assert [line.anchored for line in result.lines] == [True, False, True]
    assert result.interpolated == 1
    middle = result.lines[1]
    assert result.lines[0].end <= middle.start < result.lines[2].start


def test_repeated_chorus_gets_its_own_occurrence() -> None:
    chorus = "nandomo nandomo utau"
    words = speech(chorus, 5.0) + speech("tsunagu", 12.0) + speech(chorus, 20.0)
    result = align(words, ["何度も何度も歌う", "繋ぐ", "何度も何度も歌う"])

    assert all(line.anchored for line in result.lines)
    assert result.lines[2].start == pytest.approx(20.0 - 0.08)
    assert result.lines[0].start == pytest.approx(5.0 - 0.08)


def test_leading_unmatched_lines_count_backwards() -> None:
    words = speech("boku wa utau", 30.0)
    result = align(words, ["君が遠のいた", "僕は歌う"], min_coverage=0.0)

    assert not result.lines[0].anchored
    assert result.lines[0].start < result.lines[1].start


def test_trailing_unmatched_lines_run_past_the_last_anchor() -> None:
    words = speech("boku wa utau", 10.0)
    result = align(words, ["僕は歌う", "まだ歌う", "ずっと"], min_coverage=0.0)

    assert [line.anchored for line in result.lines] == [True, False, False]
    assert result.lines[0].start < result.lines[1].start < result.lines[2].start


def test_times_never_go_backwards_or_collapse() -> None:
    words = speech("a i u e o ka ki ku", 1.0)
    result = align(words, ["あ", "い", "う", "え", "お", "か", "き", "く"], min_coverage=0.0)

    starts = [line.start for line in result.lines]
    assert starts == sorted(starts)
    for line in result.lines:
        assert line.end > line.start


def test_romaji_only_lines_still_align() -> None:
    words = speech("matte wakatte yo", 3.0)
    result = align(words, ["matte wakatte yo"])
    assert result.lines[0].anchored


def test_wrong_song_raises() -> None:
    words = speech("completely other words here", 1.0)
    with pytest.raises(NoMatchError):
        align(words, ["待って", "わかってよ"])


def test_silence_raises() -> None:
    with pytest.raises(NoMatchError):
        align([], ["待って"])


def test_no_lines_returns_empty() -> None:
    result = align(speech("a", 1.0), [])
    assert result.total == 0


def test_confidence_reports_how_much_matched() -> None:
    words = speech("nandemonai kara boku no uta o", 1.0)
    result = align(words, ["何でもないから僕の歌を笑わないで"])
    assert result.lines[0].anchored
    assert 0.2 < result.coverage <= 1.0


def test_a_stray_match_across_an_instrumental_break_is_ignored() -> None:
    """The model can leave one character on the far side of a long silence.

    `ただ` was emitted at 75.6 s before an instrumental, and the rest of the line
    sung at 93 s. Anchoring on the earliest match put the line 16 s early.
    """
    words = speech("tada", 75.6) + speech("tadaai ni nomareteku", 93.6)
    result = align(words, ["ただ藍に呑まれてく"], min_coverage=0.0)

    assert result.lines[0].anchored
    assert result.lines[0].start == pytest.approx(93.6, abs=0.3)


def test_a_line_split_by_a_misheard_word_keeps_both_halves() -> None:
    """`もっと` and `縋ってよ` stay one line even when the middle word is wrong."""
    words = speech("sotto", 10.0) + speech("zatteyo", 10.6)
    result = align(words, ["そっと縋ってよ"], min_coverage=0.0)

    assert result.lines[0].start == pytest.approx(10.0, abs=0.2)


def test_long_song_uses_the_block_fallback_with_autojunk_off() -> None:
    """ADR-014: the block fallback must pass `autojunk=False`.

    `_map_with_dp` handles short inputs, so `_map_with_blocks` only runs once
    `len(asr) * len(lyric) > MAX_DP_CELLS` (12,000,000). Nothing recorded ever
    got near that — the largest recorded case was 28,560 cells — so the fallback
    and its `autojunk` argument were entirely ungated. Flipping it to the default
    (`autojunk=True`) passed every recording.

    A song is exactly the input where it matters: a chorus repeats, so the
    repeated characters are `difflib`'s definition of junk once a sequence passes
    200 elements, and the matching blocks collapse to isolated fragments.
    """
    # Repetitive enough that autojunk treats the shared characters as junk, long
    # enough to force the fallback.
    verse, chorus = "la li", "matte wakatte yo"
    text = " ".join([verse] * 700 + [chorus] * 200)
    words = [Word(t, i * 0.22, i * 0.22 + 0.2) for i, t in enumerate(text.split())]
    lyrics = [verse] * 500 + [chorus] * 150

    result = align(words, lyrics)

    # With autojunk=False every line anchors; with the default, coverage falls to
    # ~0.49 and 150 lines are interpolated instead.
    assert result.coverage == 1.0
    assert result.anchored == result.total
    assert result.interpolated == 0


def test_duration_lead_scales_with_the_anchored_word() -> None:
    """ADR-041: the correction is proportional to the line's own first word.

    That is the whole claim, and a constant shift would pass any test built from
    equally long words. Line 1 starts on a 0.2 s word, line 2 on a 0.6 s one, so the
    two must move by different amounts.
    """
    words = [Word("a", 1.0, 1.2), Word("i", 1.3, 1.5), Word("u", 5.0, 5.6)]
    plain = align(words, ["あい", "う"], lead_in=0.0)
    shifted = align(words, ["あい", "う"], lead_in=0.0, duration_lead=0.5)

    moved = [b.start - a.start for a, b in zip(plain.lines, shifted.lines)]
    assert moved[0] == pytest.approx(0.5 * 0.2, abs=1e-9)
    assert moved[1] == pytest.approx(0.5 * 0.6, abs=1e-9)


def test_duration_lead_defaults_to_off() -> None:
    """A caller that has not opted in keeps the old timing exactly."""
    words = [Word("a", 1.0, 1.2), Word("i", 1.3, 1.5), Word("u", 5.0, 5.6)]
    default = align(words, ["ai", "u"], lead_in=0.0)
    explicit = align(words, ["ai", "u"], lead_in=0.0, duration_lead=0.0)
    assert [line.start for line in default.lines] == [
        line.start for line in explicit.lines
    ]


def test_duration_lead_never_inverts_a_line() -> None:
    """A shift far larger than the syllable must not invert or overlap a line."""
    words = [Word("a", 1.0, 1.2), Word("i", 1.3, 1.5), Word("u", 5.0, 5.6)]
    result = align(words, ["ai", "u"], lead_in=0.0, duration_lead=3.0)
    starts = [line.start for line in result.lines]
    assert starts == sorted(starts)
    for line in result.lines:
        assert line.end > line.start


def test_a_misheard_opening_anchors_the_line_where_it_was_sung() -> None:
    """ADR-043: the opening's own characters name a real word, not a rate.

    The lyric is `あいそ` but the model heard two other syllables first: `あ` and
    `い` have no exact match, so `_best_run` can only anchor on `そ` and the line
    lands on the third word. The opening still maps onto the words sung over it,
    and reaching back to the first of those is what puts the line where it was
    sung. Nothing is estimated — the word and its time already exist.
    """
    words = [Word("x", 1.0, 1.3), Word("y", 1.35, 1.7), Word("そ", 1.8, 2.2)]
    result = align(words, ["あいそ"], lead_in=0.0, min_confidence=0.0, min_coverage=0.0)
    assert result.lines[0].anchored
    assert result.lines[0].start == pytest.approx(1.0)
    assert result.lines[0].end == pytest.approx(2.2)


def test_the_opening_is_only_followed_across_continuous_singing() -> None:
    """A mapped opening across an instrumental break must not drag the line back.

    The same two words and the same anchor; only the silence before the anchor
    differs. Inside a sung phrase the line reaches back (the first case, above);
    across a break it must not, which is what keeps it from jumping seconds back —
    the failure `_best_run` exists to prevent.
    """
    apart = [Word("x", 1.0, 1.3), Word("y", 1.35, 1.7), Word("そ", 6.0, 6.4)]
    assert apart[2].start - apart[1].end > CONTINUOUS
    result = align(apart, ["あいそ"], lead_in=0.0, min_confidence=0.0, min_coverage=0.0)
    assert result.lines[0].start == pytest.approx(6.0)
