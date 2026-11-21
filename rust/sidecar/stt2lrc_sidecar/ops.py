"""The GPU operations, moved out of the app unchanged.

This is `src/stt2lrc/transcribe.py:64-260` with the imports lifted out of the
function bodies and nothing else changed. Every trap listed in
`rust/research/sidecar-protocol.md` §8 is live here, so the shape of the code is
deliberate even where it looks odd:

* `detect_language` is fed 44.1 kHz samples and faster-whisper hears them as
  16 kHz (trap 1). That is a bug, and it is *reproduced*, because "fixing" it
  changes the vote, the gate, and the language forced into Whisper — a different
  `.lrc` for the same song.
* The five windows come from a per-second energy profile read from channel 0
  (traps 2, 4). One second of drift re-slices all five.
* The vote sums each language's probabilities and averages only the winner's
  (trap 3); a tie goes to the first-inserted key, which is what `max` on a dict
  does.
* `transcribe` must consume the generator it gets (trap 5). Returning `info`
  alone reports zero words with `ok: true`, and the app tells the user the song
  is instrumental.
* `separate` writes a fixed `vocals.wav` (trap 12), so two calls must never
  overlap. The Rust side serialises; the protocol also refuses a second request
  while one is in flight.
"""

from __future__ import annotations

import hashlib
import random
import time
import wave
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "Word",
    "Transcript",
    "SeparationError",
    "separate",
    "detect_language",
    "transcribe",
    "MODEL_ID",
    "CONFIDENCE_GATE",
]

MODEL_ID = "Systran/faster-whisper-large-v3"
CONFIDENCE_GATE = 0.8

# The sample rate everything downstream reads. Duplicated from `audio.py` rather
# than imported, so this package needs nothing from the app (it is installed into
# its own venv).
SAMPLE_RATE = 44_100

# `shifts` is an ensemble of the same model; `segment` stays at the model default
# (7.8 s): passing 8 exceeds what `htdemucs` was trained for and raises a shape
# error in demucs 4.1.0.
_DEMUCS_ARGS = {"shifts": 1, "overlap": 0.25, "split": True}

# The seed that makes a run reproducible. `demucs/apply.py:245` calls Python's
# `random.randint`, so this one line is all the seeding there is to do (ADR-013).
DEFAULT_SEED = 0


class SeparationError(RuntimeError):
    """No usable vocal stem came out of the separator."""


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 0.0


@dataclass(frozen=True, slots=True)
class Transcript:
    words: list[Word]
    language: str
    language_probability: float


def separate(
    source: str | Path,
    workdir: str | Path,
    seed: int | None = DEFAULT_SEED,
) -> Path:
    """Write the vocal stem and return its path.

    ``htdemucs --two-stems=vocals`` still writes both stems; the accompaniment is
    removed straight away so the cache only ever holds what is used.

    ``seed=None`` reproduces the old unseeded behaviour, for a side-by-side
    comparison. Everything else seeds first (ADR-013), which is what makes a
    re-run of the same song return the same ``.lrc``.
    """
    import torch
    from demucs.apply import apply_model
    from demucs.audio import AudioFile, save_audio
    from demucs.pretrained import get_model

    if seed is not None:
        # Must be before `apply_model`: the offset is drawn inside it.
        random.seed(seed)

    source = Path(source)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    model = get_model("htdemucs")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    audio = AudioFile(source).read(
        streams=0, samplerate=model.samplerate, channels=model.audio_channels
    )
    if audio.shape[0] < model.audio_channels:
        audio = audio.repeat(model.audio_channels, 1)
    elif audio.shape[0] > model.audio_channels:
        audio = audio[: model.audio_channels]
    reference = audio.mean(0)
    audio = (audio - reference.mean()) / (reference.std() + 1e-8)

    with torch.no_grad():
        sources = apply_model(
            model, audio[None], device=device, progress=False, **_DEMUCS_ARGS
        )[0]
    sources = sources * reference.std() + reference.mean()

    vocals = model.sources.index("vocals")
    stem = workdir / "vocals.wav"
    save_audio(sources[vocals].cpu(), str(stem), samplerate=model.samplerate)
    del sources, audio, model
    if device == "cuda":
        torch.cuda.empty_cache()

    if not stem.exists() or stem.stat().st_size < 2048:
        raise SeparationError("the separator produced no vocal stem")
    return stem


def _energy_profile(stem: str | Path) -> tuple[list[float], float]:
    """Mean amplitude per second of the stem, and the duration in seconds."""
    with wave.open(str(stem), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        channels = handle.getnchannels()
        step = max(int(rate), 1)
        profile: list[float] = []
        position = 0
        while position < frames:
            handle.setpos(position)
            chunk = handle.readframes(step)
            if not chunk:
                break
            # Every 4th frame is enough for an energy envelope and keeps this cheap.
            stride = width * channels * 4
            total = 0
            count = 0
            for i in range(0, len(chunk) - width + 1, stride):
                total += abs(int.from_bytes(chunk[i : i + width], "little", signed=True))
                count += 1
            profile.append(total / max(count, 1))
            position += step
    return profile, frames / rate


def _sung_span(profile: list[float], duration: float) -> tuple[float, float]:
    """First and last second that carry real vocal, ignoring fades and silence."""
    if not profile:
        return 0.0, duration
    ordered = sorted(profile)
    reference = ordered[int(len(ordered) * 0.95)] or ordered[-1] or 1.0
    floor = reference * 0.25
    loud = [index for index, value in enumerate(profile) if value >= floor]
    if not loud:
        return 0.0, duration
    return float(loud[0]), float(min(loud[-1] + 1, duration))


def _windows(first: float, last: float) -> list[tuple[float, float]]:
    """The detection windows, exactly as the source slices them (traps 2 and 4)."""
    span = 30.0
    if last - first <= span:
        return [(first, last)]
    # Evenly spaced, overlapping only where the song is shorter than the count.
    count = 5
    step = (last - first - span) / (count - 1)
    return [(first + step * i, first + step * i + span) for i in range(count)]


def _detect(stem: str | Path, model=None) -> dict:
    """One language-detection run: the vote, its confidence, and how it was reached.

    Everything the protocol reports comes from here, so the reply's `language`/
    `confidence` cannot drift from what `detect_language` returns.
    """
    model = model or _model()
    profile, duration = _energy_profile(stem)
    first, last = _sung_span(profile, duration)

    totals: dict[str, list[float]] = {}
    detail: list[dict] = []
    for lo, hi in _windows(first, last):
        samples, _ = _read_mono(stem, lo, hi)
        if not samples.size:
            continue
        # No resampling: `detect_language` truncates to 30 s at 16 kHz, so it hears
        # the first 10.884 s at 2.756x pitch (trap 1). Reproduced on purpose.
        language, probability, _ = model.detect_language(audio=samples, vad_filter=False)
        totals.setdefault(language, []).append(probability)
        detail.append(
            {"start": lo, "end": hi, "language": language, "probability": probability}
        )

    if not totals:
        raise SeparationError("could not read the vocal stem for language detection")

    # `max` on a dict: highest summed weight, ties to the first inserted key.
    winner = max(totals, key=lambda code: sum(totals[code]))
    return {
        "language": winner,
        "confidence": sum(totals[winner]) / len(totals[winner]),
        "sung_span": {"first": first, "last": last},
        "duration_s": duration,
        "profile_len": len(profile),
        "windows": detail,
    }


def detect_language(stem: str | Path, model=None) -> tuple[str, float]:
    """Vote over several windows spread across the whole sung vocal.

    One window is not enough. Sampling the single loudest half-second and reading
    the next 20 s picked 193-213 s of the reference song, where Whisper answered
    "en" at 50% for an unambiguously Japanese track. The same song reads "ja" at
    87% from 20-50 s. ``detect_language`` is the dedicated 30 s classifier and is
    far steadier than reading whatever language ``transcribe`` happened to pick.

    Each window votes once, weighted by its own probability, so a couple of
    confused windows cannot outvote a clear majority. The returned confidence is
    the winner's mean probability over the windows it won -- honest enough that
    the caller's gate still fires on genuinely mixed or ambiguous audio.
    """
    result = _detect(stem, model)
    return result["language"], result["confidence"]


def transcribe(
    stem: str | Path,
    *,
    language: str | None,
    model_id: str = MODEL_ID,
    beam_size: int = 5,
) -> Transcript:
    """Word-timestamped transcription. ``language=None`` lets Whisper decide."""
    model = _model(model_id)
    segments, info = model.transcribe(
        str(stem),
        language=language,
        beam_size=beam_size,
        word_timestamps=True,
        # No VAD. Silero's filter is trained on speech, and a sung vocal sits close
        # enough to its threshold that it deletes real stanzas: on the reference
        # song it kept 20.7-172.3 s of a 237 s track, dropping the last 65 s, and
        # align mode then refused a perfectly matching lyric file at 39% coverage.
        # Without it the same stem yields 473 words to 221.5 s and every line is
        # placed. Silence in a vocal stem is not worth the audio this costs.
        vad_filter=False,
        # Song lyrics repeat; conditioning on the previous line makes the model
        # loop the line it just wrote.
        condition_on_previous_text=False,
    )
    # The comprehension is the point: `segments` is a generator, and all the GPU
    # work happens here (trap 5).
    words = [
        Word(word.word.strip(), float(word.start), float(word.end), float(word.probability))
        for segment in segments
        for word in (segment.words or [])
        if word.word.strip()
    ]
    return Transcript(words, info.language, float(info.language_probability))


_MODELS: dict[str, object] = {}


def _model(model_id: str = MODEL_ID):
    """One cached fp16 model per id, so repeated jobs skip the ~1 GB load."""
    if model_id not in _MODELS:
        import torch
        from faster_whisper import WhisperModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODELS[model_id] = WhisperModel(
            model_id, device=device, compute_type="float16" if device == "cuda" else "int8"
        )
    return _MODELS[model_id]


def _read_mono(stem: str | Path, start: float, end: float):
    """Mono float32 samples from a WAV range, as numpy arrays for faster-whisper."""
    import numpy as np

    with wave.open(str(stem), "rb") as handle:
        rate = handle.getframerate()
        width = handle.getsampwidth()
        channels = handle.getnchannels()
        handle.setpos(int(start * rate))
        raw = handle.readframes(int((end - start) * rate))
    if width != 2:
        raise SeparationError("expected 16-bit audio")
    samples = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, SAMPLE_RATE if rate else rate


def _device() -> str:
    """`cuda` when torch can see a card, for the ready handshake."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _stem_facts(stem: Path) -> dict:
    """Facts about the written stem: its layout, size and digest.

    The digest is the regression key once a seed is set: two seeded runs must
    produce the same bytes, so a changed digest means the port moved something.
    """
    digest = hashlib.sha256()
    with stem.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    with wave.open(str(stem), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
        channels = handle.getnchannels()
    return {
        "stem": str(stem),
        "sample_rate": rate,
        "channels": channels,
        "frames": frames,
        "duration_s": frames / rate if rate else 0.0,
        "bytes": stem.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def op_separate(args: dict) -> dict:
    """`separate` over the protocol: the facts about the stem it wrote."""
    source = args["source"]
    workdir = args["workdir"]
    seed = args.get("seed", DEFAULT_SEED)
    started = time.monotonic()
    device = _device()
    stem = separate(source, workdir, seed=seed)
    facts = _stem_facts(stem)
    facts["device"] = device
    facts["seed"] = seed
    facts["elapsed_ms"] = int((time.monotonic() - started) * 1000)
    return facts


def op_detect_language(args: dict) -> dict:
    """`detect_language` over the protocol, with the windows that produced the vote.

    The aggregation stays here: it is dict-order-sensitive on ties, and Rust
    recomputing it would drift from this.
    """
    return _detect(args["stem"])


def op_transcribe(args: dict) -> dict:
    """`transcribe` over the protocol. No rounding: the writer owns centiseconds."""
    started = time.monotonic()
    transcript = transcribe(
        args["stem"],
        language=args.get("language"),
        beam_size=int(args.get("beam_size", 5)),
        model_id=args.get("model_id", MODEL_ID),
    )
    return {
        "words": [
            {
                "text": word.text,
                "start": word.start,
                "end": word.end,
                "probability": word.probability,
            }
            for word in transcript.words
        ],
        "language": transcript.language,
        "language_probability": transcript.language_probability,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
    }


# -- text ops: the ones that need MeCab but no GPU ------------------------


def op_romaji(args: dict) -> dict:
    """`to_romaji` over the protocol.

    This op exists because ADR-019 keeps `to_romaji` in Python: lindera cannot
    supply `feature.kana`, and the closest column changes vowel length in shipped
    text. Rust's `align` calls this for every word and every lyric line, so it is
    the one op on the hot path with no GPU behind it.
    """
    from .romaji import to_romaji

    return {"romaji": to_romaji(args["text"])}


def op_romaji_split(args: dict) -> dict:
    """`split_pairs` over the protocol: which lines carry a romaji twin."""
    from .romaji import split_pairs

    pairs = split_pairs(args["lines"], threshold=float(args.get("threshold", 0.72)))
    return {"pairs": [[text, twin] for text, twin in pairs]}


def op_romaji_fill(args: dict) -> dict:
    """`fill` over the protocol: the sheet with a twin under every bare line."""
    from .romaji import fill

    rows = [(text, stamp) for text, stamp in args["lines"]]
    out = fill(
        rows,
        replace=bool(args.get("replace", False)),
        threshold=float(args.get("threshold", 0.72)),
    )
    return {"lines": [[text, stamp] for text, stamp in out]}


def op_similarity(args: dict) -> dict:
    """`similarity` over the protocol, for the twin threshold."""
    from .romaji import similarity

    return {"similarity": similarity(args["original"], args["candidate"])}


def op_needs_romaji(args: dict) -> dict:
    """`needs_romaji` over the protocol. Pure, but it lives beside its siblings."""
    from .romaji import needs_romaji

    return {"needs": needs_romaji(args["text"])}
