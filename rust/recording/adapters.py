"""Flat, JSON-shaped views of the units whose results are dataclasses.

Why this file exists: `rust-anything record` encodes a Python value by walking
`__dict__` (`harness_py.rs:230`). The result types this app returns are
`@dataclass(slots=True)` — `lines.Segment`, `align.AlignedLine`, `align.Alignment`,
`lrc.Line` — and a slots dataclass has no `__dict__`, so the encoder falls through
to `{"$repr": "Segment"}` and records the *type name* instead of the value.

Recorded that way the gate proves nothing: it passes as long as the Rust port
returns something the encoder also cannot read.

Only the functions that actually return a dataclass are wrapped here. Everything
else (`lrc.compose` → `str`, `lrc.validate` → `list[str]`, `script.*`, `romaji.*`,
`lyrics.*`, `audio.*`) returns values the encoder already reads exactly, so those
keep their own recordings — wrapping them would only replace the original's
error on a trap argument with an adapter-specific one.

Each wrapper forwards its arguments to the unit unchanged and converts only the
result, so a trap argument still raises the original's own exception and the
recorded error text stays the original's.

This is recording scaffolding, not app code: nothing imports it at runtime.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from stt2lrc import align as _align
from stt2lrc import audio as _audio
from stt2lrc import lines as _lines
from stt2lrc import lrc as _lrc


def _segment(value) -> dict:
    return {"text": value.text, "start": value.start, "end": value.end}


def _aligned_line(value) -> dict:
    return {
        "text": value.text,
        "start": value.start,
        "end": value.end,
        "anchored": value.anchored,
        "confidence": value.confidence,
    }


def _line(value) -> dict:
    return {"time": value.time, "text": value.text}


# -- lines ---------------------------------------------------------------


def build_lines_fields(words, lead_in=None):
    kwargs = {} if lead_in is None else {"lead_in": lead_in}
    return [_segment(s) for s in _lines.build_lines(words, **kwargs)]


def collapse_repeats_fields(segments, limit=1):
    return [_segment(s) for s in _lines.collapse_repeats(segments, limit=limit)]


# -- align ---------------------------------------------------------------


def align_fields(
    words, lines, lead_in=None, duration_lead=None, min_confidence=None, min_coverage=None
):
    # `align` has no `None` defaults; an omitted recording argument must keep the
    # original's value, so drop it rather than passing None through.
    kwargs = {
        name: value
        for name, value in (
            ("lead_in", lead_in),
            ("duration_lead", duration_lead),
            ("min_confidence", min_confidence),
            ("min_coverage", min_coverage),
        )
        if value is not None
    }
    result = _align.align(words, lines, **kwargs)
    return {
        "lines": [_aligned_line(line) for line in result.lines],
        "anchored": result.anchored,
        "interpolated": result.interpolated,
        "coverage": result.coverage,
        "asr_chars": result.asr_chars,
        "lyric_chars": result.lyric_chars,
    }


# -- lrc -----------------------------------------------------------------


def parse_fields(text):
    return [_line(line) for line in _lrc.parse(text)]


def read_fields(path):
    # `read` returns `list[Line]`, so its result is opaque to the encoder like
    # `parse`'s. The path also has to be absolute: the recorder runs inside the
    # crate directory, where a relative path picks up leftover files from an
    # earlier case and the recording changes between a clean and a dirty tree.
    return [_line(line) for line in _lrc.read(path)]


def write_fields(rows, path, trailing_newline=False):
    """Compose rows to a file and return what actually landed on disk."""
    lines = [_lrc.Line(row["time"], row["text"]) for row in rows]
    # The app writes into a work directory that already exists; this exists only
    # so the recording can target a fresh scratch directory each run.
    Path(str(path)).parent.mkdir(parents=True, exist_ok=True)
    target = _lrc.write(path, lines, trailing_newline=trailing_newline)
    data = Path(str(target)).read_bytes()
    return {
        "path": str(target),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


# -- audio ---------------------------------------------------------------


def probe_fields(path):
    info = _audio.probe(path)
    return {
        "duration": info.duration,
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "codec": info.codec,
        "has_cover": info.has_cover,
    }


def _written(target) -> dict:
    """The path a writer returned, plus the bytes it wrote.

    A `pathlib.Path` has no `__dict__`, so the raw result records as
    `{"$repr": "PosixPath"}` — the type, not the path. The digest matters more
    than the path: it is what proves the Rust port decoded the same samples.
    """
    path = Path(str(target))
    data = path.read_bytes() if path.is_file() else b""
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def decode_fields(path, target):
    # Clear the target first: `decode` overwrites, but the recording must not
    # depend on what an earlier run left behind.
    Path(str(target)).unlink(missing_ok=True)
    Path(str(target)).parent.mkdir(parents=True, exist_ok=True)
    result = _audio.decode(path, target)
    return _written(result)


def preview_fields(path, target):
    # `preview` returns the destination untouched when it already exists, so a
    # leftover file from a previous run would make this case pass without
    # transcoding anything. Clear it, and take a fresh digest of the source too:
    # for a playable codec the return value *is* the source, and comparing its
    # digest is what proves the pass-through actually happened.
    Path(str(target)).unlink(missing_ok=True)
    result = _audio.preview(path, target)
    written = _written(result)
    written["source"] = _written(path)
    written["passthrough"] = Path(str(result)).resolve() == Path(str(path)).resolve()
    return written


def preview_existing_fields(path, target, filler: int = 4096):
    """`preview` with a destination already in place: no probe, no transcode.

    The destination is filled with bytes no audio codec would ever produce, so the
    recorded digest proves the short-circuit returned it untouched. It is created
    here rather than checked in, because a checked-in file would be overwritten if
    the port ever took the transcode branch instead.
    """
    stale = Path(str(target))
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"stale preview " * (filler // 14 + 1))
    result = _audio.preview(path, target)
    return {
        "path": str(result),
        "untouched": Path(str(result)).resolve() == stale.resolve(),
        "existing": _written(stale),
    }
