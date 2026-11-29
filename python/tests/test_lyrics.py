"""Reading the lyric file a user uploads for align mode."""

from __future__ import annotations

from stt2lrc import lyrics


def test_plain_text_keeps_order_and_drops_stanzas() -> None:
    text = """待って わかってよ

何でもないから僕の歌を笑わないで
"""
    assert lyrics.parse_text(text) == [
        "待って わかってよ",
        "何でもないから僕の歌を笑わないで",
    ]


def test_lrc_tags_and_metadata_are_stripped() -> None:
    text = "\n".join(
        [
            "[ti:Tale of the Deep-sea Lily]",
            "[ar:Leoneed]",
            "[00:02.40]待って わかってよ",
            "[00:02.40]matte wakatte yo",
            "[00:03.44][00:07.00]何でもないから僕の歌を笑わないで",
        ]
    )
    assert lyrics.parse_text(text) == [
        "待って わかってよ",
        "matte wakatte yo",
        "何でもないから僕の歌を笑わないで",
    ]


def test_srt_indices_and_cues_are_stripped() -> None:
    text = """1
00:00:02,400 --> 00:00:05,100
待って わかってよ

2
00:00:05,100 --> 00:00:08,000
何でもないから
"""
    assert lyrics.parse_text(text) == ["待って わかってよ", "何でもないから"]


def test_section_labels_go_but_real_bracketed_lyrics_stay() -> None:
    text = """[Chorus]
待って わかってよ
【サビ】
(I love you)
(Instrumental)
"""
    assert lyrics.parse_text(text) == ["待って わかってよ", "(I love you)"]


def test_bom_and_crlf_and_shift_jis() -> None:
    assert lyrics.parse_bytes("\ufeff待って\r\nわかってよ\r\n".encode("utf-8")) == [
        "待って",
        "わかってよ",
    ]
    encoded = "待って わかってよ".encode("cp932")
    assert lyrics.parse_bytes(encoded) == ["待って わかってよ"]


def test_lone_cr_is_a_line_break_not_whitespace() -> None:
    """An old-Mac file uses CR alone as its line ending.

    `parse_text` normalises CR and CRLF to LF before splitting, so a CR breaks
    the line. Without that step a CR survives into `re.sub(r"\\s+", " ", ...)`,
    which collapses it to a space and welds two lyric lines into one — silently,
    because the result is still a plausible line. Nothing in the recording caught
    this (rust/recording/mutation_audit.py, "lyrics: CRLF is not normalised").
    """
    assert lyrics.parse_text("待って\rわかってよ") == ["待って", "わかってよ"]
    assert lyrics.parse_text("one\rtwo\r\nthree") == ["one", "two", "three"]
    # A CR inside a line, not at its end, also breaks it — the whole file's line
    # endings are CR, so this is the same rule, not a special case.
    assert lyrics.parse_bytes(b"\x91\xd2\x82\xc1\x82\xc4\r\x82\xed\x82\xa9") == [
        "待って",
        "わか",
    ]


def test_whitespace_is_collapsed_but_words_survive() -> None:
    assert lyrics.parse_text("   待って   わかってよ  \n") == ["待って わかってよ"]
