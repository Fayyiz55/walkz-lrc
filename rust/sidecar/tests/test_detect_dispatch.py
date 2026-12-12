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
