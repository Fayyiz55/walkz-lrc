"""Reading the lyric file a user uploads for alignment.

The file may be any of the shapes people actually keep:

* plain text, one lyric line per line, stanzas separated by blank lines
* a `.lrc` with timestamps that are wrong, partial or missing
* an `.srt` with indices and cue timings
* Shift-JIS / EUC-JP, because Japanese lyric files off the internet often are

Everything here reduces to an ordered list of lyric lines with the timestamps
and furniture removed. Nothing is transliterated and nothing is reordered: the
line order *is* the alignment's only structural assumption.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["parse_text", "parse_bytes", "parse_path"]

_TIMING_LINE = re.compile(r"^\s*\d{1,3}:\d{2}(?::\d{2}[,.]\d{1,3})?\s*-->\s*")
_INDEX_LINE = re.compile(r"^\s*\d{1,4}\s*$")
_METADATA = re.compile(r"^\s*\[[a-zA-Z]+:[^\]]*\]\s*$")
_LABEL = re.compile(r"^\s*[\[\(（【]\s*([^\[\]\(\)（）【】]{0,24})\s*[\]\)）】]\s*$")
_SECTION = re.compile(
    r"(?i)^(intro|outro|verse|chorus|hook|bridge|refrain|pre[- ]?chorus|interlude"
    r"|instrumental|solo|ending|opening|サビ|イントロ|アウトロ|間奏|前奏|歌詞|lyrics)"
)
_MULTI_TAG = re.compile(r"^\s*(?:\[\d{1,3}:[0-5]?\d(?:[.:]\d{1,3})?\]\s*)+")


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp932", "euc-jp"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_bytes(data: bytes) -> list[str]:
    return parse_text(_decode(data))


def parse_path(path: str | Path) -> list[str]:
    return parse_bytes(Path(path).read_bytes())


def parse_text(text: str) -> list[str]:
    """Ordered lyric lines, with tags, SRT furniture, labels and blanks removed."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").split("\n")
    lines: list[str] = []
    for index, line in enumerate(raw):
        stripped = line.strip()
        if not stripped:
            continue
        if _TIMING_LINE.match(stripped):
            continue
        # An SRT index is a bare number on the line before its timing line.
        if _INDEX_LINE.match(stripped) and index + 1 < len(raw) and _TIMING_LINE.match(
            raw[index + 1].strip()
        ):
            continue
        if _METADATA.match(stripped):
            continue
        label = _LABEL.match(stripped)
        if label is not None and _SECTION.match(label.group(1)):
            continue
        if _MULTI_TAG.match(stripped):
            # Keep whatever text follows the leading timestamps.
            stripped = _MULTI_TAG.sub("", stripped, count=1).strip()
            if not stripped:
                continue
        collapsed = re.sub(r"\s+", " ", stripped).strip()
        if collapsed:
            lines.append(collapsed)
    return lines
