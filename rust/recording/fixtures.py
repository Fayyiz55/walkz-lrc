"""Fixture paths and `$object` constructors for the adapter recordings.

`rust-anything record` runs with its own working directory, and a `write` case
leaves a file behind for the next `read` case to find. Recorded with relative
paths, the same case produces a different answer in a clean tree than in a dirty
one — measured: `lrc.read(":")` raised `FileNotFoundError` on a clean run and
returned `[Line]` on a dirty one. Every path in a recording is therefore
absolute, and every fixture is read-only.
"""

from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
LRC_FIXTURES = FIXTURES / "lrc"
AUDIO_FIXTURES = (Path(__file__).resolve().parents[1] / "app-fixtures" / "audio")

# `write` targets: the recorder empties this directory before every run.
OUT = Path("/tmp/opencode/stt2lrc-recording-out")


def lrc_fixture(name: str) -> str:
    return str(LRC_FIXTURES / name)


def audio_fixture(name: str) -> str:
    return str(AUDIO_FIXTURES / name)


def out(name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    return str(OUT / name)
