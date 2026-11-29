"""Decode any input to the one format the rest of the pipeline wants.

Everything downstream reads 44.1 kHz stereo 16-bit WAV: Demucs was trained on it,
faster-whisper wants float32 mono from it, and ffmpeg is the only thing that
reliably opens the library's containers (ALAC in MP4, DSD, WavPack).

The decode is deliberate rather than incidental — handing an ALAC-in-MP4 file to
torchaudio's decoder is the exact case that fails — and it is also where the
duration and cover-art checks happen.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

__all__ = ["AudioInfo", "DecodeError", "probe", "decode", "preview", "AUDIO_SUFFIXES"]

# What the UI's <audio> element is allowed to touch. The pipeline reads ALAC, DSD,
# WavPack and friends happily, but Chromium plays none of them, so the player gets a
# transcode instead of the upload. MP3 is the widest bet: it is the one lossy format
# every browser decodes, including Safari on older macOS.
PREVIEW_SUFFIX = ".mp3"
PREVIEW_BITRATE = "128k"
# Codecs browsers actually decode. Chosen by codec, never by container: the failing
# upload was ALAC inside `.m4a`, and the suffix looked playable while the audio was not.
PLAYABLE_CODECS = frozenset({"mp3", "aac", "opus", "vorbis", "flac"})

AUDIO_SUFFIXES = frozenset(
    {".mp3", ".m4a", ".mp4", ".aac", ".flac", ".wav", ".wv", ".dsf", ".dff", ".ogg", ".opus", ".aiff", ".aif", ".wma"}
)

SAMPLE_RATE = 44_100
MAX_SECONDS = 15 * 60


class DecodeError(RuntimeError):
    """The input is not decodable audio, or is outside the supported range."""


@dataclass(frozen=True, slots=True)
class AudioInfo:
    duration: float
    sample_rate: int
    channels: int
    codec: str
    has_cover: bool


def probe(path: str | Path) -> AudioInfo:
    """Read stream facts without trusting the extension."""
    source = Path(path)
    command = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(source),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise DecodeError(f"ffprobe could not read {source.name}: {result.stderr.strip()[:300]}")

    payload = json.loads(result.stdout or "{}")
    streams = payload.get("streams", [])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise DecodeError(f"{source.name} has no audio stream")

    duration = float(payload.get("format", {}).get("duration") or audio.get("duration") or 0.0)
    if duration <= 0:
        raise DecodeError(f"{source.name} reports no duration")
    if duration > MAX_SECONDS:
        raise DecodeError(
            f"{source.name} is {duration / 60:.0f} minutes; the limit is {MAX_SECONDS // 60}"
        )

    return AudioInfo(
        duration=duration,
        sample_rate=int(audio.get("sample_rate") or 0),
        channels=int(audio.get("channels") or 0),
        codec=str(audio.get("codec_name") or "unknown"),
        has_cover=any(s.get("codec_type") == "video" for s in streams),
    )


def decode(path: str | Path, target: str | Path) -> Path:
    """Decode to 44.1 kHz stereo 16-bit WAV, raising :class:`DecodeError` on failure."""
    source = Path(path)
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-i", str(source),
        # Cover art is a video stream; without this the muxer can try to carry it.
        "-map", "0:a:0", "-vn",
        "-ac", "2", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16",
        "-f", "wav", str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not destination.exists() or destination.stat().st_size < 1024:
        destination.unlink(missing_ok=True)
        raise DecodeError(f"could not decode {source.name}: {result.stderr.strip()[:300]}")
    return destination


def preview(path: str | Path, target: str | Path) -> Path:
    """Transcode for the UI player, which cannot decode ALAC, DSD or WavPack.

    A file whose *codec* a browser decodes is passed through untouched, so MP3 —
    the common case — costs nothing. The codec is probed rather than guessed from
    the suffix: ALAC inside `.m4a` looked playable and left the player at 0:00.
    """
    source = Path(path)
    destination = Path(target)
    if destination.exists() and destination.stat().st_size > 1024:
        return destination
    try:
        codec = probe(source).codec.lower()
    except DecodeError:
        codec = ""
    if codec in PLAYABLE_CODECS or codec.startswith("pcm_"):
        return source
    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-i", str(source), "-map", "0:a:0", "-vn",
        "-ac", "2", "-ar", str(SAMPLE_RATE),
        "-c:a", "libmp3lame", "-b:a", PREVIEW_BITRATE,
        "-f", "mp3", str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not destination.exists() or destination.stat().st_size < 1024:
        destination.unlink(missing_ok=True)
        raise DecodeError(f"could not prepare a player stream: {result.stderr.strip()[:300]}")
    return destination
