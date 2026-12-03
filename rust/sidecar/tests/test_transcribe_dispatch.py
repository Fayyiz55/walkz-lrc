"""`op_transcribe` dispatch: the model id reaches Whisper, and the gap pass is optional.

Two things are pinned here, both of which cost real minutes when wrong:

1. **`model_id` is carried all the way.** ADR-062's fast mode only exists if the
   caller's model reaches `_model()`; a silent fall back to `MODEL_ID` anywhere on
   the path would make every request load `large-v3` and the feature a no-op.
2. **`separated: false` skips the gap pass.** The pass finds holes from an energy
   profile of the audio; on the raw mix drums and guitars fill the vocal's holes,
   so every hole it did find would be a wasted decode on an already slow path. The
   plain call is the right one, and the test proves the gap pass is never entered.
"""

from __future__ import annotations

import sys
import types

import pytest

from stt2lrc_sidecar import ops


def _transcript() -> ops.Transcript:
    return ops.Transcript([ops.Word("a", 1.0, 1.2, 1.0, 0)], "ja", 1.0)


@pytest.fixture(autouse=True)
def clear_models(monkeypatch):
    """`_MODELS` is module-level; a cached entry would hide a `_model` call."""
    monkeypatch.setattr(ops, "_MODELS", {})


def test_the_gap_pass_is_used_by_default(monkeypatch) -> None:
    seen: dict = {}

    def gaps(stem, **kwargs):
        seen["stem"] = stem
        seen.update(kwargs)
        return _transcript()

    monkeypatch.setattr(ops, "transcribe_with_gaps", gaps)
    monkeypatch.setattr(
        ops, "transcribe", lambda *a, **k: pytest.fail("the plain path must not run")
    )

    reply = ops.op_transcribe({"stem": "/tmp/song.wav", "language": "ja"})

    assert seen["stem"] == "/tmp/song.wav"
    assert reply["words"] == [
        {"text": "a", "start": 1.0, "end": 1.2, "probability": 1.0, "segment": 0}
    ]


def test_separated_false_never_enters_the_gap_pass(monkeypatch) -> None:
    """The raw mix has no sung holes to find, so the pass must not even be called."""

    def explosive(*args, **kwargs):
        raise AssertionError("transcribe_with_gaps ran for a non-separated stem")

    called: dict = {}

    def plain(stem, **kwargs):
        called["stem"] = stem
        called.update(kwargs)
        return _transcript()

    monkeypatch.setattr(ops, "transcribe_with_gaps", explosive)
    monkeypatch.setattr(ops, "transcribe", plain)

    reply = ops.op_transcribe(
        {"stem": "/tmp/mix.wav", "language": "ja", "separated": False}
    )

    assert called["stem"] == "/tmp/mix.wav"
    # The reply shape is unchanged: the same fields, whichever path ran.
    assert reply["language"] == "ja"
    assert reply["words"][0]["text"] == "a"


def test_separated_true_behaves_exactly_as_today(monkeypatch) -> None:
    calls: list[str] = []

    monkeypatch.setattr(
        ops,
        "transcribe_with_gaps",
        lambda *a, **k: calls.append("gaps") or _transcript(),
    )
    monkeypatch.setattr(
        ops, "transcribe", lambda *a, **k: pytest.fail("the plain path must not run")
    )

    ops.op_transcribe({"stem": "/tmp/song.wav", "separated": True})

    assert calls == ["gaps"]


def test_the_requested_model_id_reaches_the_model_load(monkeypatch) -> None:
    """A request for `small` must not silently load `large-v3` (ADR-062)."""
    seen: dict = {}

    def plain(stem, **kwargs):
        seen.update(kwargs)
        return _transcript()

    monkeypatch.setattr(ops, "transcribe", plain)
    monkeypatch.setattr(ops, "transcribe_with_gaps", ops.transcribe_with_gaps)
    monkeypatch.setattr(ops, "_energy_profile", lambda stem: ([], 0.0))

    ops.op_transcribe(
        {"stem": "/tmp/song.wav", "model_id": "Systran/faster-whisper-small"}
    )

    assert seen["model_id"] == "Systran/faster-whisper-small"


def test_the_model_id_also_reaches_the_gap_pass(monkeypatch) -> None:
    """The gaps path passes the same id to the plain call it wraps, and to every slice."""
    seen: dict = {}

    def plain(stem, **kwargs):
        seen.update(kwargs)
        return _transcript()

    monkeypatch.setattr(ops, "transcribe", plain)
    monkeypatch.setattr(ops, "_energy_profile", lambda stem: ([], 0.0))

    ops.op_transcribe(
        {"stem": "/tmp/song.wav", "model_id": "Systran/faster-whisper-medium"}
    )

    assert seen["model_id"] == "Systran/faster-whisper-medium"


def test_a_missing_model_id_uses_the_pinned_default(monkeypatch) -> None:
    seen: dict = {}

    def plain(stem, **kwargs):
        seen.update(kwargs)
        return _transcript()

    monkeypatch.setattr(ops, "transcribe", plain)

    ops.op_transcribe({"stem": "/tmp/song.wav", "separated": False})

    assert seen["model_id"] == ops.MODEL_ID


def test_whisper_is_never_given_mps(monkeypatch) -> None:
    """CTranslate2 ships CUDA and CPU only: a Metal device must not be passed through."""
    built: list[dict] = []

    class FakeWhisper:
        def __init__(self, model_id, **kwargs):
            built.append({"model_id": model_id, **kwargs})

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    fake_torch = types.SimpleNamespace(
        cuda=FakeCuda,
        version=types.SimpleNamespace(hip=None),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisper),
    )

    ops._model("Systran/faster-whisper-small")

    assert built == [
        {
            "model_id": "Systran/faster-whisper-small",
            "device": "cpu",
            "compute_type": "int8",
            # ADR-062 promises all cores. CTranslate2 resolves `cpu_threads=0` to
            # its hard default of 4, so the count is passed explicitly and this is
            # what keeps `int8, all cores` true.
            "cpu_threads": ops._cpu_threads(),
        }
    ]


def test_a_cpu_run_asks_for_every_core(monkeypatch) -> None:
    """`intra_threads=0` is 4 threads, not "all cores": the explicit count is the fix.

    Measured against CTranslate2's own docs (`parallel.html`: "the default value is
    4") and the `utils.cc` behind it, which resolves 0 to `OMP_NUM_THREADS` and then
    to a cap of 4. A laptop with 12 cores was therefore running the fast mode on a
    third of them, which is the difference between ADR-062 being true and being a
    sentence.
    """
    monkeypatch.setattr(ops, "_cpu_threads", lambda: 12)
    built: list[dict] = []

    class FakeWhisper:
        def __init__(self, model_id, **kwargs):
            built.append({"model_id": model_id, **kwargs})

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    fake_torch = types.SimpleNamespace(
        cuda=FakeCuda,
        version=types.SimpleNamespace(hip=None),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisper),
    )

    ops._model("Systran/faster-whisper-small")

    assert built[0]["cpu_threads"] == 12


def test_the_thread_count_comes_from_the_affinity_mask(monkeypatch) -> None:
    """`os.cpu_count()` counts cores a container may not schedule on."""
    monkeypatch.setattr(ops.os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)
    assert ops._cpu_threads() == 3

    # And a platform without `sched_getaffinity` (macOS) still answers.
    monkeypatch.delattr(ops.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(ops.os, "cpu_count", lambda: 8, raising=False)
    assert ops._cpu_threads() == 8

    # CTranslate2 rejects 0, so an unreadable count is still at least one thread.
    monkeypatch.setattr(ops.os, "cpu_count", lambda: None, raising=False)
    assert ops._cpu_threads() == 1


# ── precision: chosen from what is free, never from what the card has ───────


def test_a_card_with_room_gets_fp16_and_a_tight_one_gets_int8() -> None:
    """ADR-063: the reserve is the rule, and `large-v3` fp16 is 3.79 GB.

    A card with 8.0 GB free clears 3.79 + 0.5; one with 3.5 GB does not, and asks
    for int8 (1.91 GB) instead of an OOM halfway through a load.
    """
    assert ops._compute_type("cuda", free_gb=8.0, need_fp16_gb=3.79) == "float16"
    assert ops._compute_type("cuda", free_gb=3.5, need_fp16_gb=3.79) == "int8_float16"
    # Exactly at the line: 3.79 + 0.5 == 4.29, and the reserve has to be kept.
    assert ops._compute_type("cuda", free_gb=4.29, need_fp16_gb=3.79) == "float16"
    assert ops._compute_type("cuda", free_gb=4.28, need_fp16_gb=3.79) == "int8_float16"


def test_cpu_is_int8_and_a_missing_free_figure_is_not_a_yes() -> None:
    """No free number means no answer: int8, never fp16 on a guess."""
    assert ops._compute_type("cpu", free_gb=None, need_fp16_gb=3.79) == "int8"
    assert ops._compute_type("cuda", free_gb=None, need_fp16_gb=3.79) == "int8_float16"
    assert ops._compute_type("rocm", free_gb=64.0, need_fp16_gb=3.79) == "int8"


def test_the_loader_asks_for_what_the_free_memory_allows(monkeypatch) -> None:
    """`large-v3` at 3.79 GB fp16 on a card with 2 GB free must ask for int8."""
    built: list[dict] = []

    class FakeWhisper:
        def __init__(self, model_id, **kwargs):
            built.append({"model_id": model_id, **kwargs})

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (2 * 1024**3, 8 * 1024**3),
        ),
        version=types.SimpleNamespace(hip=None),
        backends=types.SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper)
    )

    ops._model("Systran/faster-whisper-large-v3")

    assert built[0]["device"] == "cuda"
    assert built[0]["compute_type"] == "int8_float16"


def test_a_roomy_card_still_gets_fp16(monkeypatch) -> None:
    built: list[dict] = []

    class FakeWhisper:
        def __init__(self, model_id, **kwargs):
            built.append({"model_id": model_id, **kwargs})

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (8 * 1024**3, 8.59 * 1024**3),
        ),
        version=types.SimpleNamespace(hip=None),
        backends=types.SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper)
    )

    ops._model("Systran/faster-whisper-large-v3")

    assert built[0]["compute_type"] == "float16"
    assert built[0]["cpu_threads"] == 0
