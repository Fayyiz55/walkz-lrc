"""Are the two timed references genuine timing sheets, or this tool's own output?

Grading alignment against a sheet that Whisper produced would be circular: it would
confirm our word boundaries instead of testing them. This probe answers that, and it
has to answer it *honestly*, which rules out two tempting shortcuts:

*Trusting a small distance to an onset.* With a dense onset list almost any timestamp
is near one. The control is the same measurement on **shuffled** timestamps: if random
times land just as close, the number proves nothing. So both are printed side by side.

*Using a permissive detector.* An amplitude envelope with a low threshold finds ~5
onsets per second, which makes every sheet look accurate (it reported 50 ms medians).
A spectral-flux detector finds 1.1-1.5 per second, which is plausible for singing, and
gives the numbers below. The detector is stated so the numbers can be argued with.

    .venv/bin/python tools/reference_onsets.py

Needs the cached stems under `work/cache/`; `samples/**/*.m4a` is gitignored, so a
fresh clone cannot run this. It is a probe, not part of the scored gate.
"""

from __future__ import annotations

import statistics
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stt2lrc import lrc  # noqa: E402

# (label, reference .lrc, cached vocal stem)
CASES = [
    (
        "growth",
        "samples/test-sample-add-romaji/1-01 growth and mannerism.lrc",
        "work/cache/28/284737dce08282fe9a95e627991e7ab415acba491d38f2114bf154ec4d266484.wav",
    ),
    (
        "m2-ja",
        "samples/m2-ja/1-06 Tale of the Deep-sea Lily (feat. 星乃一歌, 望月穂波 & Hatsune Miku).lrc",
        "work/cache/38/388d049f574ca122b999324496d4af30a77caf5eaaee69609bd9e32087f6c25c.wav",
    ),
]


def reference_times(path: Path) -> list[float]:
    """The sheet's line starts, with romaji twins collapsed."""
    out: list[float] = []
    for line in lrc.parse(path.read_text("utf-8")):
        if not line.text.strip():
            continue
        if out and abs(out[-1] - line.time) < 0.005:
            continue
        out.append(line.time)
    return out


def _mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate, channels = handle.getframerate(), handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def onsets(path: Path, percentile: float = 97.0, gap: float = 0.05) -> np.ndarray:
    """Spectral-flux peaks: frames where the spectrum grows sharply.

    Onset detection rather than amplitude, because a sustained note has amplitude but
    no onset, and a syllable boundary is a spectral change.
    """
    audio, rate = _mono(path)
    hop, span = int(rate * 0.01), int(rate * 0.032)
    usable = 1 + (len(audio) - span) // hop
    frames = np.lib.stride_tricks.sliding_window_view(audio, span)[::hop][:usable]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(span), axis=1))
    flux = np.concatenate([[0.0], np.maximum(0.0, np.diff(spectra, axis=0)).sum(axis=1)])

    threshold = np.percentile(flux, percentile)
    peaks = [
        index
        for index in range(1, len(flux) - 1)
        if flux[index] >= threshold
        and flux[index] >= flux[index - 1]
        and flux[index] > flux[index + 1]
    ]
    kept: list[float] = []
    last = -1e9
    for index in peaks:
        at = index * 0.01
        if at - last >= gap:
            kept.append(at)
            last = at
    return np.asarray(kept)


def distances(times, found: np.ndarray) -> list[float]:
    return [float(np.min(np.abs(found - at))) for at in times]


def main() -> int:
    generator = np.random.default_rng(0)
    for label, sheet, stem in CASES:
        sheet_path, stem_path = ROOT / sheet, ROOT / stem
        if not stem_path.is_file():
            print(f"{label}: no cached stem at {stem}, skipping")
            continue
        starts = reference_times(sheet_path)
        found = onsets(stem_path)
        duration = len(_mono(stem_path)[0]) / _mono(stem_path)[1]

        real = distances(starts, found)
        # The control: the same count of timestamps drawn at random from the song.
        shuffled = [
            statistics.median(distances(generator.uniform(0, duration, len(starts)), found))
            for _ in range(200)
        ]

        print(f"\n{label}: {len(starts)} lines, {len(found)} onsets in {duration:.0f}s "
              f"({len(found) / duration:.1f}/s)")
        print(f"  reference  median {statistics.median(real) * 1000:5.0f} ms   "
              f"within 100 ms {sum(1 for d in real if d <= 0.10) / len(real):4.0%}")
        print(f"  shuffled   median {statistics.median(shuffled) * 1000:5.0f} ms   "
              f"(5-95%: {np.percentile(shuffled, 5) * 1000:.0f}-"
              f"{np.percentile(shuffled, 95) * 1000:.0f})")
        verdict = (
            "better than chance"
            if statistics.median(real) < float(np.percentile(shuffled, 5))
            else "NOT distinguishable from chance"
        )
        print(f"  -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
