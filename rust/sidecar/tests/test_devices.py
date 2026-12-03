"""Device detection, without a GPU of any kind.

`_device()` decides what the ready handshake tells Rust, and the `setup` table
(ADR-062) keys its recommendation on that string. Only `cuda` can be exercised
honestly on this machine, so the ROCm and MPS rungs are driven through a fake
`torch` — the rungs that a real macOS or AMD box would take and that nothing here
could otherwise reach.

The defensiveness matters as much as the order: an old torch has no
`torch.backends.mps`, and a CPU wheel's `torch.version.hip` is `None` rather than
missing. A probe that raises there would fail the handshake and the app would see
a dead sidecar on a perfectly working CPU machine.
"""

from __future__ import annotations

import sys
import types

import pytest

from stt2lrc_sidecar import __main__ as daemon
from stt2lrc_sidecar import ops


class FakeCuda:
    def __init__(self, available: bool, free: int = 2 * 1024**3) -> None:
        self.available = available
        self.free = free

    def is_available(self) -> bool:
        return self.available

    def get_device_name(self, index: int) -> str:
        return "Fake Card"

    def get_device_properties(self, index: int):
        return types.SimpleNamespace(total_memory=8 * 1024**3)


class FakeCudaWithMemInfo(FakeCuda):
    """A build new enough to answer `mem_get_info`; the older shape lacks it."""

    def mem_get_info(self):
        """`(free, total)`. Real torch answers this on a CUDA build only."""
        return (self.free, 8 * 1024**3)


class FakeMps:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available


def fake_torch(
    *,
    cuda: bool = False,
    hip: str | None = None,
    mps: bool | None = False,
    free: int | None = 2 * 1024**3,
) -> types.SimpleNamespace:
    """A torch stand-in. `mps=None` means the attribute is absent, as on old torch.

    `free=None` keeps `cuda.mem_get_info` off the fake, which is what an older
    build looks like and is why the reader has to tolerate its absence.
    """
    cuda_module = (
        FakeCudaWithMemInfo(cuda, free)
        if free is not None
        else FakeCuda(cuda)
    )
    module = types.SimpleNamespace(
        cuda=cuda_module,
        version=types.SimpleNamespace(hip=hip),
        backends=types.SimpleNamespace(),
    )
    if mps is not None:
        module.backends.mps = FakeMps(mps)
    return module


@pytest.fixture
def install(monkeypatch):
    """Put a fake `torch` in `sys.modules`; `_device` imports it lazily."""

    def put(module) -> None:
        monkeypatch.setitem(sys.modules, "torch", module)

    return put


# ── the ladder ─────────────────────────────────────────────────────────────


def test_a_cuda_card_is_reported_as_cuda(install) -> None:
    install(fake_torch(cuda=True))
    assert ops._device() == "cuda"


def test_rocm_is_reported_as_rocm(install) -> None:
    """`torch.version.hip` is the ROCm discriminator, and it is asked on its own."""
    install(fake_torch(cuda=False, hip="6.2.41133"))
    assert ops._device() == "rocm"


def test_a_real_rocm_build_reports_rocm_not_cuda(install) -> None:
    """The case that made this a bug rather than a naming preference.

    ROCm's torch presents AMD cards through `torch.cuda`, so `is_available()` is
    `True` on AMD hardware. A `cuda → rocm` order would therefore report every AMD
    machine as `cuda`, and ADR-058's promise that the handshake names the provider
    would be false on the one platform it was written for. HIP is what separates
    them, so the first rung reports whichever of the two names applies.
    """
    install(fake_torch(cuda=True, hip="6.2.41133"))
    assert ops._device() == "rocm"


def test_an_nvidia_card_is_still_cuda(install) -> None:
    """The fix must not rename every CUDA machine: `version.hip` is None there."""
    install(fake_torch(cuda=True, hip=None))
    assert ops._device() == "cuda"


def test_metal_is_reported_as_mps(install) -> None:
    install(fake_torch(cuda=False, hip=None, mps=True))
    assert ops._device() == "mps"


def test_a_cuda_card_wins_over_metal(install) -> None:
    install(fake_torch(cuda=True, hip=None, mps=True))
    assert ops._device() == "cuda"


def test_nothing_available_is_cpu(install) -> None:
    install(fake_torch(cuda=False, hip=None, mps=False))
    assert ops._device() == "cpu"


def test_an_old_torch_without_an_mps_backend_is_cpu(install) -> None:
    """`torch.backends.mps` did not always exist; its absence must not raise."""
    install(fake_torch(cuda=False, hip=None, mps=None))
    assert ops._device() == "cpu"


def test_a_torch_without_version_hip_does_not_raise(install) -> None:
    """A CPU wheel still has `version.hip` (None), but a stripped build may not."""
    module = fake_torch(cuda=False, hip=None, mps=False)
    del module.version
    install(module)
    assert ops._device() == "cpu"


def test_no_torch_at_all_is_cpu(monkeypatch) -> None:
    """Importing the module must succeed on a box where torch was never installed."""
    monkeypatch.setitem(sys.modules, "torch", None)
    assert ops._device() == "cpu"


# ── the separator's own ladder ─────────────────────────────────────────────


def test_the_separator_uses_metal_when_torch_offers_it(install) -> None:
    """demucs is plain torch, so a Mac separates on the GPU even though Whisper cannot."""
    install(fake_torch(cuda=False, hip=None, mps=True))
    assert ops._separator_device() == "mps"


def test_the_separator_prefers_cuda(install) -> None:
    install(fake_torch(cuda=True, hip=None, mps=True))
    assert ops._separator_device() == "cuda"


def test_the_separator_without_a_backend_is_cpu(install) -> None:
    install(fake_torch(cuda=False, hip=None, mps=False))
    assert ops._separator_device() == "cpu"


# ── the handshake ──────────────────────────────────────────────────────────


def test_the_handshake_keeps_its_keys_and_adds_cores_and_ram(install) -> None:
    """Rust deserialises `device`, `gpu` and `vram_gb`; cores/ram feed `setup`."""
    install(fake_torch(cuda=False, hip=None, mps=False))

    facts = daemon._devices()

    assert facts["device"] == "cpu"
    assert facts["cores"] == daemon.os.cpu_count()
    # Linux only; this machine has it, so it must be a number here.
    assert isinstance(facts["ram_gb"], float) or facts["ram_gb"] is None
    # No CUDA card, so the two card facts stay absent rather than lying.
    assert "gpu" not in facts
    assert "vram_gb" not in facts


def test_the_handshake_reports_a_cuda_card_name(install) -> None:
    install(fake_torch(cuda=True, hip=None, mps=False))

    facts = daemon._devices()

    assert facts["device"] == "cuda"
    assert facts["gpu"] == "Fake Card"
    assert facts["vram_gb"] == 8.0


# ── free VRAM, which is the only figure a fit can be judged from ───────────


def test_the_handshake_reports_free_vram_beside_the_total(install) -> None:
    """ADR-063: the mark is computed from what is free now, not what the card has.

    A total-VRAM answer says `large-v3` fits every 8 GB card, including one that is
    already holding 7 GB of something else.
    """
    install(fake_torch(cuda=True, free=2 * 1024**3))

    facts = daemon._devices()

    assert facts["vram_gb"] == 8.0
    assert facts["vram_free_gb"] == 2.0
    assert facts["vram_free_gb"] <= facts["vram_gb"]


def test_free_vram_is_absent_when_torch_cannot_answer(install) -> None:
    """An older build without `mem_get_info` must report nothing, not zero.

    Zero would read as "the card is full" and mark every checkpoint too large.
    """
    install(fake_torch(cuda=True, free=None))

    facts = daemon._devices()

    assert facts["vram_gb"] == 8.0
    assert "vram_free_gb" not in facts


def test_a_cpu_machine_has_no_vram_figures_at_all(install) -> None:
    install(fake_torch(cuda=False, hip=None, mps=False))

    facts = daemon._devices()

    assert "vram_gb" not in facts
    assert "vram_free_gb" not in facts
