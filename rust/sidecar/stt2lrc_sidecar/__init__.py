"""The stt2lrc ML sidecar: Demucs and faster-whisper behind a JSON-Lines pipe.

This package owns the two GPU stages and nothing else. The app is Rust; the sidecar
exists because there is no maintained Rust Demucs or faster-whisper, and a
reimplementation would not reproduce the models' output (ADR-001, ADR-002).

It is installed into its own venv so the 7.6 GB development environment stays out
of the deployment path: the sidecar needs torch, demucs, faster-whisper, av and
numpy, and nothing else. See `requirements.txt` (CUDA torch) or
`requirements-cpu.txt` (CPU/MPS torch), which carry the same pins.

    python -m stt2lrc_sidecar

The protocol is documented in `rust/research/sidecar-protocol.md` §5.
"""

from __future__ import annotations

from .ops import (
    CONFIDENCE_GATE,
    MODEL_ID,
    SeparationError,
    Transcript,
    Word,
    detect_language,
    separate,
    transcribe,
)

__all__ = [
    "CONFIDENCE_GATE",
    "MODEL_ID",
    "SeparationError",
    "Transcript",
    "Word",
    "detect_language",
    "separate",
    "transcribe",
]

__version__ = "0.1.0"
