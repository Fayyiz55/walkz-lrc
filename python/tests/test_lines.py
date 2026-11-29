"""Line building from word timings."""

from __future__ import annotations

from stt2lrc import lines
from stt2lrc.transcribe import Word


def build(tokens: list[tuple[str, float, float]]) -> list[lines.Segment]:
    return lines.build_lines([Word(text, start, end) for text, start, end in tokens])


def test_pause_splits_a_line() -> None:
    result = build([("待って", 1.0, 1.4), ("わかってよ", 2.0, 2.8)])
    assert [segment.text for segment in result] == ["待って", "わかってよ"]


def test_short_pause_does_not_split() -> None:
    result = build([("待って", 1.0, 1.5), ("わかってよ", 1.7, 2.6)])
    assert len(result) == 1


def test_punctuation_ends_a_line() -> None:
    result = build([("待って、", 1.0, 1.5), ("わかってよ", 1.6, 2.4)])
    assert [segment.text for segment in result] == ["待って、", "わかってよ"]


def test_closing_bracket_after_ender_ends_a_line() -> None:
    result = build([("なんて。", 1.0, 1.6), ("」", 1.6, 1.7), ("僕は", 2.5, 3.2)])
    assert result[0].text == "なんて。」"


def test_lead_in_is_applied_and_clamped() -> None:
    # A positive lead moves the line earlier, a negative lead later.
    result = build([("待って", 0.05, 0.5)])
    assert result[0].start == 0.25

    result = lines.build_lines([Word("待って", 5.0, 5.5)], lead_in=0.2)
    assert result[0].start == 4.8


def test_tiny_fragment_is_absorbed() -> None:
    result = build([("僕は", 1.0, 1.3), ("歌う", 1.3, 1.5), ("よ", 2.2, 2.35)])
    assert len(result) == 1


def test_two_scraps_before_any_line_both_survive() -> None:
    """A second scrap used to overwrite the carry and lose its words."""
    result = build([("a", 0.0, 0.1), ("b", 0.2, 0.3), ("real words here", 1.0, 3.0)])

    assert len(result) == 1
    assert result[0].text == "a b real words here"


def test_japanese_inter_word_spaces_are_removed() -> None:
    result = build([("僕 は", 1.0, 1.5), ("歌う", 1.5, 2.4)])
    assert result[0].text == "僕は歌う"


def test_english_keeps_its_spaces() -> None:
    result = build([("Boys", 1.0, 1.3), ("be", 1.3, 1.4), ("ambitious", 1.4, 2.0)])
    assert result[0].text == "Boys be ambitious"


def test_long_line_is_split() -> None:
    words = "何でもないから 僕の歌を 笑わないでくれよ 本当に いつまでも ここにいるよ".split()
    tokens = [(word, 1.0 + index * 1.2, 1.0 + index * 1.2 + 1.0) for index, word in enumerate(words)]
    result = build(tokens)
    assert len(result) > 1
    assert all(len(segment.text) <= lines.MAX_CHARS for segment in result)


def test_a_latin_line_may_run_longer_than_a_japanese_one() -> None:
    """The caps differ by script: 56 Latin characters against 26 Japanese.

    Measured against the Gemini reference for `samples/sample3`, whose Latin lines
    have a median of 25 characters and a maximum of 55, while its Japanese lines
    never reach 23. One 26-character cap cut every long English line in half.
    """
    assert lines._cap("I wish we could stay together for a little longer") == lines.MAX_CHARS_LATIN
    assert lines._cap("待ってわかってよ") == lines.MAX_CHARS

    words = "何でもないから 僕の歌を 笑わないでくれよ 本当に いつまでも ここにいるよ".split()
    tokens = [(word, 1.0 + index * 1.2, 1.0 + index * 1.2 + 1.0) for index, word in enumerate(words)]
    japanese = build(tokens)
    assert len(japanese) > 1
    assert all(len(segment.text) <= lines.MAX_CHARS for segment in japanese)

    latin = "I wish we could stay together for a little longer".split()
    tokens = [(word, 1.0 + index * 0.4, 1.2 + index * 0.4) for index, word in enumerate(latin)]
    assert [segment.text for segment in build(tokens)] == [" ".join(latin)]


def test_the_models_own_segment_ends_a_line() -> None:
    """A segment boundary splits even when the gap between words is zero.

    On `samples/sample3` 93% of inter-word gaps are exactly 0.0 s, so the pause
    rule almost never fires and lines were being cut by midpoint arithmetic.
    """
    words = [
        Word("You know", 1.0, 1.5, 0.9, 0),
        Word("I'll be doing", 1.5, 2.2, 0.9, 0),
        Word("Let's show", 3.0, 3.5, 0.9, 1),
    ]
    result = lines.build_lines(words)

    assert [segment.text for segment in result] == ["You know I'll be doing", "Let's show"]


def test_a_segment_break_and_a_pause_do_not_double_count() -> None:
    """Both rules firing at the same word is still one break, not an empty line."""
    words = [
        Word("待って", 1.0, 1.5, 0.9, 0),
        Word("わかってよ", 3.0, 3.8, 0.9, 1),
    ]
    result = lines.build_lines(words)

    assert [segment.text for segment in result] == ["待って", "わかってよ"]


def test_a_word_carrying_its_own_space_is_not_double_spaced() -> None:
    """Whisper emits `" I"` and `"'ll"`; a plain join would give `I 'll`."""
    words = [
        Word(" You", 1.0, 1.2),
        Word(" know", 1.2, 1.4),
        Word(" I", 1.4, 1.5),
        Word("'ll", 1.5, 1.6),
        Word(" shoot", 1.6, 1.8),
        Word(" the", 1.8, 1.9),
        Word(" b", 1.9, 2.0),
        Word("usters", 2.0, 2.2),
    ]
    assert lines.build_lines(words)[0].text == "You know I'll shoot the busters"


def test_repeat_loop_is_collapsed() -> None:
    segments = [
        lines.Segment("何度も", 1.0, 2.0),
        lines.Segment("何度も", 2.0, 3.0),
        lines.Segment("何度も", 3.0, 4.0),
        lines.Segment("何度も", 4.0, 5.0),
        lines.Segment("何度も", 5.0, 6.0),
        lines.Segment("繋ぐ", 6.0, 7.0),
    ]
    collapsed = lines.collapse_repeats(segments)
    assert [segment.text for segment in collapsed] == ["何度も", "繋ぐ"]
    # The kept line stretches to cover the occurrences it swallowed.
    assert collapsed[0].end == 6.0


def test_repeat_separated_by_other_lines_survives() -> None:
    segments = [
        lines.Segment("A", 1.0, 2.0),
        lines.Segment("B", 2.0, 3.0),
        lines.Segment("A", 3.0, 4.0),
    ]
    assert len(lines.collapse_repeats(segments)) == 3


def test_long_line_splits_at_a_breath_not_mid_word() -> None:
    words = ["待ってわかってよ何でもないから", "僕の歌を笑わないで", "普通散歩の"]
    tokens = [(word, 1.0 + index * 2.0, 2.6 + index * 2.0) for index, word in enumerate(words)]
    result = build(tokens)

    assert len(result) > 1
    # Each piece is a whole phrase; nothing is cut inside one.
    assert "".join(segment.text for segment in result) == "".join(words)
    assert all(segment.text in words for segment in result)
