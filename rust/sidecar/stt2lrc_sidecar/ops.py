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
    "transcribe_with_gaps",
    "sung_holes",
    "merge_words",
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


# -- the gap pass -----------------------------------------------------------
#
# Whisper's recall is not uniform. On `samples/m2-ja/1-06 Tale of the Deep-sea
# Lily` it emitted nothing between 158.4 s and 181.9 s while the vocal stem is
# singing at 174-176.5, 178-178.5 and 182-184.5: a whole stanza, gone. The aligner
# then had no words for four lines, interpolated three and anchored the fourth on a
# coincidental character match 7.8 s late.
#
# The hole is visible without a transcript: the stem is loud and no word covers it.
# Find those spans, transcribe each one again, and keep what comes back.

# One second of energy is enough to see a stanza and cheap enough to always pay for.
_ENERGY_STEP = 1.0
_HOLE_MINIMUM = 3.0   # a hole shorter than this is a breath, not a lost line
_HOLE_PAD = 1.5       # give the model a run-up; it needs context to decode
_SLICE_ATTEMPTS = 4   # a song with more holes than this is a broken stem, not recall

# `_energy_profile` reports mean absolute int16 amplitude, so full scale is 32768.
# On the reference stem the instrumental sits at 5-9 and the quietest sung second
# in the recovered stanza is 813 against a p95 of 4794. A floor of 40 is above any
# dither or tape noise and below anything that could be a voice, which is what
# keeps a uniformly quiet track from reading as one long hole.
_AUDIBLE_MEAN = 40.0
_LOUD_SHARE = 0.15    # of the p95; 0.25 called the stanza's first second "quiet"


def sung_holes(
    energy: list[float],
    words: list[Word] | tuple[Word, ...] = (),
    step: float = _ENERGY_STEP,
    *,
    minimum: float = _HOLE_MINIMUM,
    pad: float = _HOLE_PAD,
) -> list[tuple[float, float]]:
    """Spans where the stem is loud for longer than `minimum` and no word covers it.

    A window counts as *heard* when a word overlaps it, not when a word starts in
    it: a word that runs across three windows has covered all three. Quiet runs are
    a rest, and a run shorter than `minimum` is a breath, not a lost stanza.
    """
    if not energy:
        return []
    ordered = sorted(energy)
    reference = ordered[int(len(ordered) * 0.95)] or 0.0
    floor = max(_AUDIBLE_MEAN, reference * _LOUD_SHARE)

    def heard(start: float, end: float) -> bool:
        return any(word.start < end and word.end > start for word in words)

    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for index, value in enumerate(energy):
        missing = value >= floor and not heard(index * step, (index + 1) * step)
        if missing and run_start is None:
            run_start = index
        elif not missing and run_start is not None:
            runs.append((run_start, index))
            run_start = None
    if run_start is not None:
        runs.append((run_start, len(energy)))

    limit = len(energy) * step
    padded: list[tuple[float, float]] = []
    for start, end in runs:
        if (end - start) * step < minimum:
            continue
        span = (max(start * step - pad, 0.0), min(end * step + pad, limit))
        if padded and span[0] <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], span[1]))
        else:
            padded.append(span)
    return padded


def merge_words(
    original: list[Word], recovered: list[Word], *, spans: list[tuple[float, float]]
) -> list[Word]:
    """Put `recovered` into `spans`, replacing whatever was in those spans.

    A re-run is given padding, so it can overhear a word that is also in the
    original outside the span. Those duplicates are dropped: the transcript is a
    timeline, and the same syllable twice at the same second is not a lyric.
    """
    def inside(word: Word) -> bool:
        return any(start <= word.start < end for start, end in spans)

    kept = [word for word in original if not inside(word)]
    seen = {(word.text, round(word.start, 1)) for word in kept}
    for word in recovered:
        key = (word.text, round(word.start, 1))
        if key in seen:
            continue
        seen.add(key)
        kept.append(word)
    return sorted(kept, key=lambda word: word.start)


def transcribe_with_gaps(
    stem: str | Path,
    *,
    language: str | None,
    model_id: str = MODEL_ID,
    beam_size: int = 5,
    _words=None,
    _energy=None,
    _slice=None,
    _on_slice=None,
) -> Transcript:
    """`transcribe`, then a second pass over any loud span it left out.

    Returns the same `Transcript` the plain call would, with the recovered words
    merged in. The detected language is the first pass's: the gap pass looks for
    words, it does not re-decide what language the song is in.
    """
    words_of = _words or (lambda path, **kwargs: transcribe(path, **kwargs))
    energy_of = _energy or (lambda path: _energy_profile(path))
    slice_of = _slice or _slice_stem
    seen_slice = _on_slice or (lambda start, end: None)

    first = words_of(stem, language=language, model_id=model_id, beam_size=beam_size)
    try:
        profile, _duration = energy_of(stem)
    except Exception:  # noqa: BLE001 — a stem we cannot measure is not a lost transcript
        return first
    spans = sung_holes(profile, first.words)[:_SLICE_ATTEMPTS]
    if not spans:
        return first

    recovered: list[Word] = []
    for start, end in spans:
        seen_slice(start, end)
        try:
            slice_path = slice_of(stem, start, end)
            # The slice begins at `start`, so Whisper's times are relative to it.
            # Forgetting this offset is invisible in a unit test that never looks at
            # the numbers and fatal in practice: the stanza came back at 1.5 s.
            recovered.extend(
                Word(word.text, word.start + start, word.end + start, word.probability)
                for word in words_of(
                    slice_path, language=language, model_id=model_id, beam_size=beam_size
                ).words
            )
        except Exception:  # noqa: BLE001 — a failed slice must not lose the transcript
            continue
    if not recovered:
        return first
    return Transcript(
        merge_words(first.words, recovered, spans=spans),
        first.language,
        first.language_probability,
    )


def _slice_stem(stem: str | Path, start: float, end: float) -> Path:
    """A temporary 16 kHz mono slice of the stem, for one re-transcription."""
    import tempfile
    import wave

    import numpy as np

    samples, rate = _read_mono(stem, start, end)
    if rate != 16_000:
        target = int(round(len(samples) * 16_000 / rate))
        samples = np.interp(
            np.linspace(0, len(samples) - 1, target, dtype="float32"),
            np.arange(len(samples), dtype="float32"),
            samples,
        )
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    path = Path(handle.name)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16_000)
        out.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return path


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
    transcript = transcribe_with_gaps(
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
