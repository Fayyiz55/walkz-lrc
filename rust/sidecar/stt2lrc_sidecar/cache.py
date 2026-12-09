"""What is already on disk, for the ready handshake and the one-shot probe.

Both callers must tell the app the same thing about a checkpoint, so the check
lives here rather than in either entry point. A drift between them would say a
model is cached in one answer and missing in the other, and `setup` would warn
about the wrong file.
"""

from __future__ import annotations

from pathlib import Path


def models_cached() -> dict:
    """Whether each weight set is already on disk, for the ready handshake.

    Only the cache directory is inspected: `hf_hub_download` would phone home and
    the handshake has to arrive in about a second, before any model load. The
    check is for the *weights file* rather than for a non-empty directory, because
    a half-finished download leaves `models--…/blobs` populated with a partial
    file, and reporting that as cached would make the first request fail offline.

    All three checkpoints are reported, not just the pinned one, because
    `stt2lrc setup` recommends `small` on a machine with no card (never `medium`,
    which measured slower) and a reader who follows that advice on a fresh laptop
    then hits ADR-023's cold-cache error. Setup can only warn about that if the
    handshake says which one is missing.

    `asr`/`separator` keep their original meaning — the pair the pinned default
    needs — so a client that only understands those two keys still reads the truth.
    """
    try:
        import huggingface_hub.constants as hub

        cache = hub.HF_HUB_CACHE
    except Exception:
        return {"asr": None, "separator": None}
    return {
        "asr": blob_present(cache, "Systran--faster-whisper-large-v3", "model.bin"),
        "asr-small": blob_present(cache, "Systran--faster-whisper-small", "model.bin"),
        "asr-medium": blob_present(cache, "Systran--faster-whisper-medium", "model.bin"),
        "separator": blob_present(cache, "adefossez--HTDemucs", "955717e8.safetensors"),
    }


def blob_present(cache_root: str, repo: str, filename: str) -> bool:
    """Whether `filename` is fully downloaded in the hub's cache for `repo`.

    The hub stores each file as `blobs/<etag>` with a symlink from
    `snapshots/<commit>/<filename>`. Following the symlink is the check: an
    incomplete download has no snapshot entry yet, which is exactly the state
    that must not be reported as ready.
    """
    root = Path(cache_root) / f"models--{repo}" / "snapshots"
    if not root.is_dir():
        return False
    return any(
        (snapshot / filename).is_file()
        for snapshot in root.iterdir()
        if snapshot.is_dir()
    )
