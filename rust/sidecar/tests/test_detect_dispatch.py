"""`op_detect_language` dispatch: the job's checkpoint reaches the classifier.

Same rule as `op_transcribe` (`test_transcribe_dispatch.py`): the checkpoint is a
property of the job, so it has to travel on every call. `detect_language` used to
call `_detect(stem)` with no model, and `_detect` filled the gap with
`_model()`'s default of `MODEL_ID` (`large-v3`). On a GPU box that is invisible —
it downloads what it needs. On a CPU box it is fatal: `stt2lrc setup` recommends
`small` (ADR-062), the box caches only `small`, the sidecar runs with
`HF_HUB_OFFLINE=1`, and asking the Hub for `large-v3` raises
`LocalEntryNotFoundError` at stage `detecting`. No job ever transcribes.

A caller that sends no `model_id` must still resolve to `MODEL_ID` — never an
exception — because older clients do not send the field.
"""

from __future__ import annotations

import wave

import numpy as np
import pytest

from stt2lrc_sidecar import ops


@pytest.fixture(autouse=True)
def clear_models(monkeypatch):
    """`_MODELS` is module-level; a cached entry would hide a `_model` call."""
    monkeypatch.setattr(ops, "_MODELS", {})


def test_the_requested_checkpoint_reaches_the_classifier(monkeypatch) -> None:
    """A request for `small` must load `small`, not the sidecar's default."""
    loaded: list[str] = []
    seen: list[tuple] = []

    def fake_model(model_id=ops.MODEL_ID):
        loaded.append(model_id)
        return f"model:{model_id}"

    def fake_detect(stem, model=None):
        seen.append((stem, model))
        return {"language": "ja", "confidence": 0.9, "windows": []}

    monkeypatch.setattr(ops, "_model", fake_model)
    monkeypatch.setattr(ops, "_detect", fake_detect)

    reply = ops.op_detect_language(
        {"stem": "/tmp/song.wav", "model_id": "Systran/faster-whisper-small"}
    )

    assert loaded == ["Systran/faster-whisper-small"]
    assert seen == [("/tmp/song.wav", "model:Systran/faster-whisper-small")]
    assert reply["language"] == "ja"
    assert reply["confidence"] == 0.9


def test_a_missing_model_id_resolves_to_the_pinned_default(monkeypatch) -> None:
    """An older caller sends no id: it gets `MODEL_ID`, and no exception."""
    loaded: list[str] = []
    seen: list[tuple] = []

    def fake_model(model_id=ops.MODEL_ID):
        loaded.append(model_id)
        return "default"

    def fake_detect(stem, model=None):
        seen.append((stem, model))
        return {"language": "en", "confidence": 0.5, "windows": []}

    monkeypatch.setattr(ops, "_model", fake_model)
    monkeypatch.setattr(ops, "_detect", fake_detect)

    ops.op_detect_language({"stem": "/tmp/song.wav"})

    assert loaded == [ops.MODEL_ID]
    assert seen == [("/tmp/song.wav", "default")]


# ── the vote itself (ADR-069) ───────────────────────────────────────────────


def _tone(path, seconds: int, rate: int = 44_100, hz: int = 1000):
    wave_form = np.sin(2 * np.pi * hz * np.arange(seconds * rate) / rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((wave_form * 16000).astype("<i2").tobytes())
    return path


class Whisper:
    """Answers each window from a list of score tables, and keeps the audio."""

    def __init__(self, *answers: dict[str, float]) -> None:
        self.answers = answers
        self.heard: list = []

    def detect_language(self, *, audio, vad_filter=False):
        scores = self.answers[len(self.heard) % len(self.answers)]
        self.heard.append(audio)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        return ranked[0][0], ranked[0][1], ranked


def test_whisper_hears_the_song_at_its_real_speed(tmp_path) -> None:
    """A 1 kHz tone must still be 1 kHz at 16,000 samples per second."""
    model = Whisper({"ja": 0.9})
    ops._detect(_tone(tmp_path / "tone.wav", 10), model)

    (audio,) = model.heard
    assert abs(len(audio) - 10 * 16_000) < 200
    peak = np.abs(np.fft.rfft(audio)).argmax() * 16_000 / len(audio)
    assert abs(peak - 1000) < 5


@pytest.mark.parametrize("winner, other", [("ja", "en"), ("en", "ja")])
def test_only_japanese_or_english_can_win(tmp_path, winner, other) -> None:
    model = Whisper({"la": 0.60, winner: 0.30, other: 0.02})
    result = ops._detect(_tone(tmp_path / "tone.wav", 10), model)
    assert result["language"] == winner
    assert result["confidence"] == pytest.approx(0.30 / 0.32)


def test_a_window_that_sounds_like_neither_barely_counts(tmp_path) -> None:
    clear, unclear = {"ja": 0.90, "en": 0.01}, {"la": 0.95, "en": 0.02, "ja": 0.001}
    model = Whisper(clear, unclear, unclear, unclear, unclear)
    result = ops._detect(_tone(tmp_path / "tone.wav", 60), model)
    assert len(model.heard) == 5
    assert result["language"] == "ja"
    assert result["confidence"] > ops.CONFIDENCE_GATE


def test_an_even_split_stays_under_the_gate(tmp_path) -> None:
    model = Whisper({"ja": 0.4, "en": 0.4})
    result = ops._detect(_tone(tmp_path / "tone.wav", 10), model)
    assert (result["language"], result["confidence"]) == ("ja", 0.5)


def test_neither_language_at_all_is_zero_confidence(tmp_path) -> None:
    result = ops._detect(_tone(tmp_path / "tone.wav", 10), Whisper({"la": 1.0}))
    assert (result["language"], result["confidence"]) == ("ja", 0.0)
