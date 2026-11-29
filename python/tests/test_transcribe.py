"""Language detection and transcription settings.

Both bugs these cover were invisible to the rest of the suite: the GPU stages are
stubbed everywhere else, so nothing ever exercised the real Whisper call or the
window picker. They were found by a lyric file being refused at 39% coverage on a
song it matched exactly.
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from stt2lrc import transcribe


def _write_wav(path: Path, seconds: float, loud: list[tuple[float, float]], rate: int = 8000) -> Path:
    """A mono 16-bit WAV, silent except for the given (start, end) loud spans."""
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        samples = bytearray()
        for index in range(frames):
            second = index / rate
            if any(lo <= second < hi for lo, hi in loud):
                samples += int(9000).to_bytes(2, "little", signed=True)
            else:
                samples += int(0).to_bytes(2, "little", signed=True)
        handle.writeframes(bytes(samples))
    return path


class _FakeModel:
    """Answers the language question per window, recording what it was asked."""

    def __init__(self, answers: dict[tuple[float, float], tuple[str, float]] | None = None):
        self.answers = answers or {}
        self.windows: list[tuple[float, float]] = []


def test_sung_span_ignores_leading_and_trailing_silence() -> None:
    # The 10 and the 5 are fades, not singing; only the two loud seconds count.
    profile = [0, 10, 900, 950, 5, 0]
    first, last = transcribe._sung_span(profile, 6.0)

    assert (first, last) == (2.0, 4.0)


def test_sung_span_falls_back_to_the_whole_file_when_everything_is_quiet() -> None:
    assert transcribe._sung_span([0, 0, 0], 3.0) == (0.0, 3.0)


def test_energy_profile_is_per_second(tmp_path: Path) -> None:
    stem = _write_wav(tmp_path / "stem.wav", 6.0, [(2.0, 4.0)])

    profile, duration = transcribe._energy_profile(stem)

    assert duration == pytest.approx(6.0, abs=0.01)
    assert len(profile) == 6
    assert profile[0] == 0 and profile[5] == 0
    assert profile[2] > 1000


def test_detection_windows_cover_the_whole_sung_region(tmp_path: Path, monkeypatch) -> None:
    """The bug was sampling one 20 s window; it must now spread across the song."""
    stem = _write_wav(tmp_path / "stem.wav", 240.0, [(20.0, 220.0)])
    asked: list[tuple[float, float]] = []

    def _read_mono(_stem, start, end):
        asked.append((start, end))
        return _FakeSamples(), 8000

    class _Model:
        def detect_language(self, *, audio, vad_filter=False):
            return "ja", 0.9, [("ja", 0.9)]

    monkeypatch.setattr(transcribe, "_read_mono", _read_mono)
    transcribe.detect_language(stem, model=_Model())

    assert len(asked) >= 3, "one window is what caused the misdetection"
    assert min(lo for lo, _ in asked) <= 25
    assert max(hi for _, hi in asked) >= 215
    # Every window inside the sung region, never in the silent intro/outro.
    assert all(lo >= 19 and hi <= 221 for lo, hi in asked)


class _FakeSamples:
    size = 1


def test_detection_votes_instead_of_taking_the_loudest_window(tmp_path: Path, monkeypatch) -> None:
    """Four windows say ja at 80%, one says en at 95% -> ja still wins.

    A single confused window must not be able to outvote a clear majority; the
    reference song read "en at 50%" from exactly one such window.
    """
    stem = _write_wav(tmp_path / "stem.wav", 240.0, [(20.0, 220.0)])
    replies = iter(
        [
            ("ja", 0.8, []),
            ("ja", 0.8, []),
            ("en", 0.95, []),
            ("ja", 0.8, []),
            ("ja", 0.8, []),
        ]
    )

    class _Model:
        def detect_language(self, *, audio, vad_filter=False):
            return next(replies)

    monkeypatch.setattr(transcribe, "_read_mono", lambda *_: (_FakeSamples(), 8000))
    language, confidence = transcribe.detect_language(stem, model=_Model())

    assert language == "ja"
    assert confidence == pytest.approx(0.8)


def test_detection_uses_the_dedicated_classifier_not_a_full_transcription() -> None:
    """`transcribe()` guesses a language as a side effect; `detect_language` does not.

    Reading `info.language` off a transcribe call was the older path and is what
    made the confidence meaningless. Model the page's own API: `transcribe` must
    not be reachable from the detector.
    """
    import inspect

    source = inspect.getsource(transcribe.detect_language)
    assert "detect_language(" in source
    assert ".transcribe(" not in source


def test_transcription_disables_vad() -> None:
    """Silero's speech VAD deletes sung audio: 172 s of a 237 s song survived.

    Verified on the reference song: VAD on gave 275 words to 172.3 s and align
    refused its exact lyric file at 39% coverage; VAD off gave 473 words to
    221.5 s and placed all 46 lines.
    """
    import inspect

    source = inspect.getsource(transcribe.transcribe)
    assert "vad_filter=False" in source, "the VAD filter must stay off for sung audio"
    assert "vad_filter=True" not in source
