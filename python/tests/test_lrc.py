"""M1 — the `.lrc` contract, tested against the library's own reference file."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from stt2lrc import lrc
from stt2lrc.lrc import Line

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "samples" / "m2-ja"
REFERENCE = next(SAMPLE_DIR.glob("*.lrc"))


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "[00:00.00]"),
        (0.004, "[00:00.00]"),
        (0.005, "[00:00.01]"),
        # Exactly half a centisecond, where the tie is broken upward. `round()`
        # in Python is banker's rounding, so these are the values that separate
        # `floor(x*100 + 0.5)` from `int(round(x*100))` — and the only recorded
        # cases that caught no mutation until they were added.
        (0.125, "[00:00.13]"),
        (0.625, "[00:00.63]"),
        (2.625, "[00:02.63]"),
        (10.125, "[00:10.13]"),
        (2.4, "[00:02.40]"),
        (3.44, "[00:03.44]"),
        (59.994, "[00:59.99]"),
        (59.995, "[01:00.00]"),
        (59.999, "[01:00.00]"),
        (60.0, "[01:00.00]"),
        (208.17, "[03:28.17]"),
        (236.8, "[03:56.80]"),
        (6005.0, "[100:05.00]"),
    ],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert lrc.format_timestamp(seconds) == expected


def test_format_timestamp_clamps_negative_lead_in() -> None:
    # A line at 0.02 s with a -80 ms lead-in must not emit [00:-0.06].
    assert lrc.format_timestamp(-0.06) == "[00:00.00]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[00:02.40]", 2.4),
        ("[00:02.4]", 2.4),
        ("[00:02.400]", 2.4),
        ("[00:02:40]", 2.4),
        ("[03:28.17]x", 208.17),
        ("[100:05.00]", 6005.0),
        ("[00:02]", 2.0),
        ("no tag here", None),
    ],
)
def test_parse_timestamp(text: str, expected: float | None) -> None:
    assert lrc.parse_timestamp(text) == expected


def test_reference_round_trips_byte_for_byte() -> None:
    """Parse then compose must reproduce the community file exactly.

    Stronger than the milestone's line-for-line target: the reference has no
    trailing newline, no BOM, no metadata, and we write none either.
    """
    original = REFERENCE.read_bytes()
    composed = lrc.compose(lrc.parse(original.decode("utf-8")))
    assert composed.encode("utf-8") == original


def test_reference_shape() -> None:
    lines = lrc.read(REFERENCE)
    assert len(lines) == 128
    assert len({line.time for line in lines}) == 64

    # Every Japanese line is immediately followed by its romaji twin.
    for original, romaji in zip(lines[::2], lines[1::2]):
        assert original.time == romaji.time
        assert _has_japanese(original.text)
        assert not _has_japanese(romaji.text)
        # The library keeps Japanese punctuation in romaji lines ("「nante」"),
        # so only letters and digits are guaranteed ASCII here.
        assert all(
            ch.isascii() or unicodedata.category(ch).startswith("P") for ch in romaji.text
        )

    assert lines[0] == Line(2.4, "待って わかってよ")
    assert lines[1] == Line(2.4, "matte wakatte yo")
    assert lines[-1] == Line(208.17, "ano sora ni oboreteiku")


def test_parse_expands_multiple_tags_and_skips_metadata() -> None:
    text = "[ti:Song]\n[ar:Someone]\n\n[00:01.00][00:05.50]same text\n[00:09.00]last\n"
    assert lrc.parse(text) == [
        Line(1.0, "same text"),
        Line(5.5, "same text"),
        Line(9.0, "last"),
    ]


def test_parse_drops_free_text_and_keeps_empty_lyric_lines() -> None:
    assert lrc.parse("plain words\n[00:03.00]\n") == [Line(3.0, "")]


def test_parse_accepts_crlf_and_bom(tmp_path: Path) -> None:
    target = tmp_path / "crlf.lrc"
    target.write_bytes("\ufeff[00:01.00]a\r\n[00:02.00]b\r\n".encode("utf-8"))
    assert lrc.read(target) == [Line(1.0, "a"), Line(2.0, "b")]


def test_validate_flags_the_problems_that_matter() -> None:
    clean = [Line(1.0, "待って"), Line(1.0, "matte"), Line(3.0, "boku wa")]
    assert lrc.validate(clean) == []

    problems = lrc.validate([Line(2.0, "a"), Line(1.0, "b"), Line(1.0, "  ")])
    assert any("backwards" in p for p in problems)
    assert any("empty text" in p for p in problems)


def test_write_emits_lf_utf8_without_bom_or_final_newline(tmp_path: Path) -> None:
    target = tmp_path / "out.lrc"
    lrc.write(target, [Line(2.4, "待って"), Line(2.4, "matte")])
    raw = target.read_bytes()
    assert raw == "[00:02.40]待って\n[00:02.40]matte".encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw


def _has_japanese(text: str) -> bool:
    return any(
        "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" or "\uff66" <= ch <= "\uff9f"
        for ch in text
    )
