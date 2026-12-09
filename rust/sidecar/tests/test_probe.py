"""The one-shot probe (ADR-065): the `ready` facts without the daemon.

Two claims are load-bearing:

* It answers the same shape the handshake does, with the same cache facts. A
  drift would make the panel mark a checkpoint missing in one read and cached in
  the next.
* It never needs a GPU, torch or a card-specific library to answer. A machine
  with no NVIDIA driver has fewer keys, not an exception, because `/api/settings`
  must still list the checkpoints on a laptop.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from stt2lrc_sidecar import cache, probe


def test_the_probe_prints_one_ready_object() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "stt2lrc_sidecar.probe"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, "the probe prints one line"
    facts = json.loads(lines[0])
    for key in ("protocol", "python", "device", "models_cached", "cores", "ram_gb"):
        assert key in facts, key
    assert facts["protocol"] == 1
    # The cache answer is the shared one, not a second copy of the check.
    assert facts["models_cached"] == cache.models_cached()
    assert facts["device"] in ("cuda", "cpu")


def test_no_ctranslate2_is_cpu_not_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert probe.asr_device() == "cpu"


def test_no_nvml_is_an_empty_answer_not_a_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing driver must not become `vram_free_gb = 0`.

    Zero reads as "the card is full" and marks every checkpoint too large, so the
    absence has to stay an absence.
    """

    def missing(*_args, **_kwargs):
        raise OSError("no driver")

    import ctypes

    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert probe.nvml_facts() == {}


def test_the_probe_names_the_asr_device_from_ctranslate2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.SimpleNamespace(get_cuda_device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake)
    assert probe.asr_device() == "cuda"


def test_facts_merge_the_two_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "nvml_facts", lambda: {"gpu": "x", "vram_gb": 8.0})
    monkeypatch.setattr(probe, "asr_device", lambda: "cpu")
    monkeypatch.setattr(probe, "ram_gb", lambda: 31.0)
    monkeypatch.setattr(cache, "models_cached", lambda: {"asr": True})
    facts = probe.facts()
    assert facts["device"] == "cpu"
    assert facts["gpu"] == "x"
    assert facts["vram_gb"] == 8.0
    assert facts["ram_gb"] == 31.0
    assert facts["models_cached"] == {"asr": True}
