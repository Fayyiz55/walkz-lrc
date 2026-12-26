"""The one-shot probe: the `ready` facts, without the daemon.

`python -m stt2lrc_sidecar.probe` prints one JSON object on stdout and exits.
It exists because reading the settings must not start the GPU process (ADR-065):
the daemon imports torch, creates a CUDA context and stays warm, and a reader who
only looks at the panel should not pay that.

Nothing heavy is imported at module level, and the two expensive answers are
taken in the honest order:

* **NVML first.** `libnvidia-ml.so.1` through `ctypes` costs about 30 ms and sees
  the card with no context on it. Measured 0.31 s and 59 MB for the whole probe.
* **CTranslate2 second.** Importing it creates no CUDA context on this machine
  (the free figure is identical before and after, measured), but the order keeps
  the figure honest on a build where the import does allocate.

The device answered here is the *ASR's*: `cuda` when CTranslate2 can see an
NVIDIA device, `mps` when it can use Metal (ADR-068), otherwise `cpu`.
`ops._device()` also names `rocm`, but that accelerates the separator and still
runs Whisper on CPU (ADR-058), so a fit computed from it would be a lie. `stt2lrc setup` keeps the real handshake for
that reason.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys

from . import cache
from .protocol import PROTOCOL

# The name NVML is loaded under. The versioned soname is what the driver
# installs; the plain name is a development symlink that some images have.
_NVML_NAMES = ("libnvidia-ml.so.1", "libnvidia-ml.so")


class _Memory(ctypes.Structure):
    """`nvmlMemory_t`: three `unsigned long long`, in this order."""

    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def ram_gb() -> float | None:
    """Total physical RAM in GiB, or `None` when the platform will not say.

    `/proc/meminfo` on Linux, `sysconf` elsewhere: macOS has no `/proc`, and
    answering `None` there made `setup` print "unknown" on every Mac.

    Shared with the daemon's handshake so the two answers cannot drift: `setup`
    keys its recommendation on this number, and "probe says 16 GB, handshake says
    15" would make the same machine recommend twice.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024**2), 2)
    except OSError:
        pass
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):  # no sysconf, or no such name
        return None
    return round(total / (1024**3), 2) if total > 0 else None


def nvml_facts() -> dict:
    """The card's name, total and free memory, or `{}` when NVML cannot answer.

    Absent must not become zero: a zero free figure reads as "the card is full"
    and would mark every checkpoint too large. Nothing here raises: a machine with
    no NVIDIA driver simply has no keys.
    """
    lib = None
    for name in _NVML_NAMES:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        return {}
    initialized = False
    try:
        lib.nvmlInit_v2()
        initialized = True
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
            return {}
        memory = _Memory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
            return {}
        out = {
            "vram_gb": round(memory.total / (1024**3), 2),
            "vram_free_gb": round(memory.free / (1024**3), 2),
        }
        buffer = ctypes.create_string_buffer(96)
        if lib.nvmlDeviceGetName(handle, buffer, ctypes.c_uint(96)) == 0:
            out["gpu"] = buffer.value.decode("utf-8", "replace")
        return out
    except Exception:  # noqa: BLE001 — a probe must not fail the read
        return {}
    finally:
        if initialized:
            try:
                lib.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass


def asr_forced_to_cpu() -> bool:
    """`STT2LRC_ASR=cpu`: the way out when a GPU backend misbehaves."""
    return os.environ.get("STT2LRC_ASR", "").strip().lower() == "cpu"


def metal_asr() -> bool:
    """Whether Whisper can run on Metal here (ADR-068).

    CTranslate2 is asked rather than its version compared: a build without the
    backend raises on the device name, and that is simply "no".
    """
    if sys.platform != "darwin" or asr_forced_to_cpu():
        return False
    try:
        import ctranslate2

        return "float16" in ctranslate2.get_supported_compute_types("mps")
    except Exception:  # noqa: BLE001 — no backend, or no CTranslate2
        return False


def asr_device() -> str:
    """`cuda` when CTranslate2 can see an NVIDIA device, `mps` on Metal, else `cpu`.

    CTranslate2, not torch, because it is what runs Whisper. A CUDA torch build
    with a CPU-only CTranslate2 would otherwise announce a card the ASR cannot
    reach.
    """
    if asr_forced_to_cpu():
        return "cpu"
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:  # noqa: BLE001 — no CTranslate2 means no GPU ASR
        return "cpu"
    return "mps" if metal_asr() else "cpu"


def facts() -> dict:
    """The same object the `ready` event carries, built without the daemon."""
    # NVML before CTranslate2: see the module docstring.
    nvml = nvml_facts()
    device = asr_device()
    out = {
        "protocol": PROTOCOL,
        "python": platform.python_version(),
        "device": device,
        "models_cached": cache.models_cached(),
        "cores": os.cpu_count(),
        "ram_gb": ram_gb(),
    }
    out.update(nvml)
    return out


def main() -> int:
    # One line, no guard: nothing heavy runs in this process, so a stray print
    # does not exist to protect against. `sort_keys` is not used because the
    # client parses keys, not order.
    sys.stdout.write(json.dumps(facts()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
