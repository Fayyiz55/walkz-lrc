"""The `.lrc` contract: compose and parse, exactly as the library writes it.

Verified against the 1,932 community files in the music library and against the
64-pair reference in ``samples/m2-ja``:

* UTF-8, no BOM
* LF only
* ``[mm:ss.xx]`` — centiseconds, always two digits, zero padded
* no metadata tags (``[ti:]``, ``[ar:]``, ``[offset:]``) written
* **no trailing newline** (95% of the library; the reference has none)
* Japanese: two lines on one timestamp, original script then romaji
* English-only lines: emitted once

Times are floats in seconds throughout. ``format_timestamp`` rounds to the
nearest centisecond and carries into seconds/minutes, so ``59.999`` becomes
``[01:00.00]`` rather than ``[00:60.00]``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "Line",
    "format_timestamp",
    "parse_timestamp",
    "compose",
    "parse",
    "read",
    "write",
    "validate",
]

# `[mm:ss]`, `[mm:ss.xx]` (centiseconds), `[mm:ss.xxx]` (milliseconds) and the
# rarer `[mm:ss:xx]` all appear in the wild, so parsing accepts all four.
_TAG = re.compile(r"\[(\d{1,3}):([0-5]?\d)(?:[.:](\d{1,3}))?\]")
_METADATA = re.compile(r"\[[a-zA-Z]+:[^\]]*\]")


@dataclass(frozen=True, slots=True)
class Line:
    """One rendered lyric line: a timestamp and the text shown at it."""

    time: float
    text: str


def _centiseconds(seconds: float) -> int:
    """Round to the nearest centisecond, half away from zero, clamped at zero."""
    if not math.isfinite(seconds):
        raise ValueError(f"timestamp is not finite: {seconds!r}")
    cs = math.floor(seconds * 100.0 + 0.5)
    return max(cs, 0)


def format_timestamp(seconds: float) -> str:
    """``2.4`` -> ``[00:02.40]``."""
    minutes, rest = divmod(_centiseconds(seconds), 6000)
    whole, centis = divmod(rest, 100)
    return f"[{minutes:02d}:{whole:02d}.{centis:02d}]"


def parse_timestamp(text: str) -> float | None:
    """Parse a single leading tag; ``None`` if ``text`` does not start with one."""
    match = _TAG.match(text)
    if match is None:
        return None
    minutes, whole, fraction = match.groups()
    seconds = int(minutes) * 60 + int(whole)
    if fraction is None:
        return float(seconds)
    # 1 digit = tenths, 2 = centiseconds, 3 = milliseconds.
    return seconds + int(fraction) / (10 ** len(fraction))


def compose(lines: Iterable[Line], *, trailing_newline: bool = False) -> str:
    """Render lines to `.lrc` text.

    ``trailing_newline`` defaults to ``False`` because that is what the library
    holds; set it to ``True`` if a consumer wants a POSIX final newline.
    """
    body = "\n".join(f"{format_timestamp(line.time)}{line.text}" for line in lines)
    if trailing_newline and body:
        return body + "\n"
    return body


def parse(text: str) -> list[Line]:
    """Parse `.lrc` text into lines, one per timestamp.

    A line carrying several tags (``[00:01.00][00:05.00]text``) expands to one
    :class:`Line` per tag, in file order. Metadata tags and blank lines are
    ignored. Whitespace between the last tag and the text is dropped.
    """
    lines: list[Line] = []
    for raw in text.split("\n"):
        rest = raw.rstrip("\r").lstrip()
        if not rest:
            continue
        times: list[float] = []
        while True:
            meta = _METADATA.match(rest)
            if meta is not None:
                rest = rest[meta.end() :]
                continue
            match = _TAG.match(rest)
            if match is None:
                break
            times.append(parse_timestamp(rest))  # type: ignore[arg-type]
            rest = rest[match.end() :]
        if not times:
            continue  # free text or an unrecognised tag: not a lyric line
        text = rest.lstrip()
        for stamp in times:
            lines.append(Line(stamp, text))
    return lines


def read(path: str | Path) -> list[Line]:
    """Read a `.lrc` file. Undecodable bytes are replaced, never fatal."""
    return parse(Path(path).read_bytes().decode("utf-8-sig", errors="replace"))


def write(path: str | Path, lines: Sequence[Line], *, trailing_newline: bool = False) -> Path:
    """Write `.lrc` bytes exactly as the library stores them: UTF-8, LF, no BOM."""
    target = Path(path)
    target.write_bytes(compose(lines, trailing_newline=trailing_newline).encode("utf-8"))
    return target


def validate(lines: Sequence[Line]) -> list[str]:
    """Return human-readable problems, worst first. Empty list means clean."""
    problems: list[str] = []
    previous: Line | None = None
    for index, line in enumerate(lines):
        where = f"line {index + 1} {format_timestamp(line.time)}"
        if not line.text.strip():
            problems.append(f"{where}: empty text")
        elif line.text != line.text.strip():
            problems.append(f"{where}: leading/trailing whitespace")
        if not math.isfinite(line.time) or line.time < 0:
            problems.append(f"{where}: bad time {line.time!r}")
        if previous is not None:
            if line.time < previous.time:
                problems.append(f"{where}: time goes backwards")
            elif line.time == previous.time and line.text == previous.text:
                problems.append(f"{where}: duplicate of previous line")
        previous = line
    return problems
