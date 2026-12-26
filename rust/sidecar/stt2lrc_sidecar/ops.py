"""The GPU operations, moved out of the app unchanged.

This is `src/stt2lrc/transcribe.py:64-260` with the imports lifted out of the
function bodies and nothing else changed. Every trap listed in
`rust/research/sidecar-protocol.md` §8 is live here, so the shape of the code is
deliberate even where it looks odd:

* `detect_language` resamples to 16 kHz and chooses between Japanese and English
  only. The original did neither (trap 1); this is the one place the move departs
  from it on purpose (ADR-069).
* The five windows come from a per-second energy profile read from channel 0
  (traps 2, 4). One second of drift re-slices all five.
* `transcribe` must consume the generator it gets (trap 5). Returning `info`
  alone reports zero words with `ok: true`, and the app tells the user the song
  is instrumental.
* `separate` writes a fixed `vocals.wav` (trap 12), so two calls must never
  overlap. The Rust side serialises; the protocol also refuses a second request
  while one is in flight.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from . import probe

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
    "credits_only",
    "without_credits",
    "MODEL_ID",
    "CONFIDENCE_GATE",
]

MODEL_ID = "Systran/faster-whisper-large-v3"
CONFIDENCE_GATE = 0.8

# What detection may answer, and what the app offers. Japanese first: it wins ties.
LANGUAGES = ("ja", "en")

# The only rate Whisper's feature extractor understands.
_WHISPER_RATE = 16_000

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
    # Which model segment this word came from. `lines` uses a change of segment as a
    # line break, because the model's own segmentation is the only reliable pause in a
    # word stream where 93% of gaps are 0.0 s.
    segment: int = 0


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
    # The separator's own ladder: demucs is plain torch, so Metal is usable here
    # even though it is not usable for Whisper (ADR-058, see `_model`).
    device = _separator_device()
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
    elif device == "mps":
        # Not every torch build exposes this on the backends module; a missing
        # cache drop costs nothing, so it must never be the thing that fails a run.
        empty = getattr(getattr(torch, "mps", None), "empty_cache", None)
        if callable(empty):
            empty()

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
    from faster_whisper.audio import decode_audio

    model = model or _model()
    profile, duration = _energy_profile(stem)
    first, last = _sung_span(profile, duration)

    # 16 kHz, through the same decoder `transcribe` uses: an array handed to
    # `model.detect_language` is assumed to be 16 kHz and is never resampled.
    audio = decode_audio(str(stem), sampling_rate=_WHISPER_RATE)
    totals = dict.fromkeys(LANGUAGES, 0.0)
    detail: list[dict] = []
    for lo, hi in _windows(first, last):
        samples = audio[int(lo * _WHISPER_RATE) : int(hi * _WHISPER_RATE)]
        if not samples.size:
            continue
        _, _, scores = model.detect_language(audio=samples, vad_filter=False)
        shares = {code: dict(scores).get(code, 0.0) for code in LANGUAGES}
        for code, share in shares.items():
            totals[code] += share
        language = max(shares, key=shares.__getitem__)
        detail.append(
            {
                "start": lo,
                "end": hi,
                "language": language,
                "probability": shares[language],
            }
        )

    if not detail:
        raise SeparationError("could not read the vocal stem for language detection")

    # Ties go to the first of `LANGUAGES`, which is also the caller's fallback.
    winner = max(totals, key=totals.__getitem__)
    weight = sum(totals.values())
    return {
        "language": winner,
        "confidence": totals[winner] / weight if weight else 0.0,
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

    Only `LANGUAGES` can win (ADR-069). Every window adds the probability Whisper
    gave each of them, so a window that sounds like neither barely counts. The
    confidence is the winner's share of that total: near 0.5 means "could be
    either", which is what the caller's gate is for.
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
    import ctranslate2

    model = _model(model_id)
    # Whisper retries a window it is unsure of by *sampling*, and CTranslate2 seeds
    # that from the clock: the same stem gave a different `.lrc` from run to run, on
    # CPU and Metal alike. ADR-013 seeds Demucs for the same reason. Per call, so a
    # warm process and a fresh one agree.
    ctranslate2.set_random_seed(DEFAULT_SEED)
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
    # work happens here (trap 5). `word.word` is kept exactly as emitted, leading
    # space and all: the space is the only boundary information the stream carries,
    # and stripping it here makes `_text` unable to rebuild `Let's` from `Let` `'s`.
    words: list[Word] = []
    for segment_index, segment in enumerate(segments):
        for word in segment.words or []:
            if not word.word.strip():
                continue
            words.append(
                Word(
                    word.word,
                    float(word.start),
                    float(word.end),
                    float(word.probability),
                    segment_index,
                )
            )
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

# A slice with only 1.5 s of run-up makes Whisper answer with the end of a video,
# not the song. On `samples/sample3` the hole at 83.5-94.5 s came back as
# `ご視聴ありがとうございました`, a 73.0 s start as `おやすみなさい`, while a 71.5 s start
# recovers the real stanza (`Christmas for two` …). So confidence cannot tell a credit
# card from a lyric: these are the shapes a video rip carries and a song never does.
_CREDITS = (
    "ご視聴",
    "作詞",
    "作曲",
    "編曲",
    "チャンネル",
    "登録",
    "おやすみなさい",
    "ありがとうございました",
    "初音ミク",
)
# Everything a credit line is padded with once the words themselves are gone.
_CREDIT_FILLER = re.compile(r"[\s・、。,\.!！?？「」『』()（）\[\]【】\-–—~〜/|:：]")
# The pre-roll that got past the intro card on this song: 10.6 s worked, 8.6 s did
# not, so 12 s with room. One extra slice per hole, only when the narrow one failed.
_DEEP_PAD = 12.0
# Whisper's acoustic window. Asking for more than this is decoded as two windows with
# no shared context and the answer collapses: measured on `samples/sample3`, a 31.0 s
# ask returned the single word `me` at 113.5 s, while the same span asked as 30.0 s
# returned 86 words covering the stanza. Two guards follow: adjacent holes are not
# merged past this length, and a deep retry never asks for more than this.
_SLICE_WINDOW = 30.0


def credits_only(words: list[Word] | tuple[Word, ...]) -> bool:
    """Whether everything a segment said was a credit, not a lyric.

    The decision is made on the *whole* segment's text, not per word: Whisper splits a
    credit line into single-character tokens (`作` `詞` `・` `作` `曲` …), so a per-word
    substring test matches nothing and the phantom rows survive. Once punctuation and
    spaces are removed a credit segment is nothing *but* credit words and filler, so
    every remaining character has to come from the credit phrases themselves; one real
    word anywhere keeps the segment.

    An empty segment is not a credit line — it said nothing — so this is False for it
    and the caller decides what an empty decode means.
    """
    text = _CREDIT_FILLER.sub("", "".join(word.text for word in words))
    if not text:
        return False
    return any(credit in text for credit in _CREDITS) and all(
        character in "".join(_CREDITS) for character in text
    )


def without_credits(words: list[Word]) -> list[Word]:
    """Drop every run of words that came from a credit segment rather than a lyric.

    Whisper answers a video's outro card or title card with text like
    `ご視聴ありがとうございました` or `作詞・作曲・編曲初音ミク`, and on `samples/sample3` it did
    that over audio measured as plainly sung (energy 3341-5215).

    A *run* -- consecutive words sharing a segment id -- not a group gathered by id.
    Gathering by id would break the timeline whenever two decodes use the same ids,
    which they do: every slice numbers its segments from zero. Runs also keep the
    output in the order the words were heard.
    """
    kept: list[Word] = []
    run: list[Word] = []
    for word in words:
        if run and word.segment != run[-1].segment:
            if not credits_only(run):
                kept.extend(run)
            run = []
        run.append(word)
    if run and not credits_only(run):
        kept.extend(run)
    return kept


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
        # Never merge into an ask longer than Whisper's own window: it collapses the
        # decode instead of extending it. Measured on `samples/sample3`, the padded
        # 82-96 s and 96-116 s holes merge by touch into one 34 s span, and that ask
        # came back as the single word `me` while each half asked separately
        # recovered its own stanza.
        if padded and span[0] <= padded[-1][1] and span[1] - padded[-1][0] <= _SLICE_WINDOW:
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

    A slice whose answer is nothing usable — a credit line, a title card, or silence —
    is re-run once with a much longer run-up rather than trusted. On `samples/sample3`
    the 83.5-94.5 s hole answered `ご視聴ありがとうございました` with 1.5 s of lead and
    `おやすみなさい` at 73.0 s, while a 71.5 s start recovers the whole stanza
    (`Christmas for two` and the lines after it): tight padding locks onto the intro
    card, wide padding reaches back into real singing.
    """
    words_of = _words or (lambda path, **kwargs: transcribe(path, **kwargs))
    energy_of = _energy or (lambda path: _energy_profile(path))
    slice_of = _slice or _slice_stem
    seen_slice = _on_slice or (lambda start, end: None)

    def finish(kept: list[Word]) -> Transcript:
        """The transcript as it ships: no credit segment reaches the `.lrc`."""
        return Transcript(without_credits(kept), first.language, first.language_probability)

    first = words_of(stem, language=language, model_id=model_id, beam_size=beam_size)
    try:
        profile, _duration = energy_of(stem)
    except Exception:  # noqa: BLE001 — a stem we cannot measure is not a lost transcript
        return finish(first.words)
    spans = sung_holes(profile, first.words)[:_SLICE_ATTEMPTS]
    if not spans:
        return finish(first.words)

    recovered: list[Word] = []
    # Every slice numbers its own segments from zero, so a recovered word's id would
    # collide with the first pass's and grouping would interleave two parts of the
    # song. Ids are renumbered past everything already present, one range per capture.
    next_segment = max((word.segment for word in first.words), default=-1) + 1

    def decode(start: float, end: float) -> list[Word]:
        nonlocal next_segment
        # The slice begins at `start`, so Whisper's times are relative to it.
        # Forgetting this offset is invisible in a unit test that never looks at the
        # numbers and fatal in practice: the stanza came back at 1.5 s.
        slice_path = slice_of(stem, start, end)
        got = words_of(
            slice_path, language=language, model_id=model_id, beam_size=beam_size
        ).words
        base = next_segment
        next_segment += max((word.segment for word in got), default=-1) + 1
        return [
            Word(
                word.text,
                word.start + start,
                word.end + start,
                word.probability,
                base + word.segment,
            )
            for word in got
        ]

    def usable(decoded: list[Word]) -> list[Word]:
        """The words worth keeping: none of them credits, and not an empty answer."""
        return [] if not decoded or credits_only(decoded) else decoded

    for start, end in spans:
        seen_slice(start, end)
        try:
            got = usable(decode(start, end))
            if not got:
                # Reach back for a real run-up, but never past Whisper's window: a
                # longer ask is decoded as separate windows and collapses.
                wide_start = max(start - _DEEP_PAD, end - _SLICE_WINDOW, 0.0)
                seen_slice(wide_start, end)
                got = usable(decode(wide_start, end))
            if got:
                # A wider slice overhears the run-up too, and those words are already
                # in the first pass. Only the hole itself is being filled.
                recovered.extend(word for word in got if start <= word.start < end)
        except Exception:  # noqa: BLE001 — a failed slice must not lose the transcript
            continue
    # Credits are rejected last, not first: the model's own credit segment is what
    # separates the two holes on `samples/sample3`. Dropping it before hole-finding
    # joined the 82-96 s and 96-116 s holes into one 31 s run, and an ask that long is
    # decoded as two windows with no shared context: it collapsed to the single word
    # `me` and the whole stanza was lost. So the phantom rows come out of the finished
    # transcript, and the spans they occupied stay counted as heard.
    merged = first.words if not recovered else merge_words(
        first.words, recovered, spans=spans
    )
    return finish(merged)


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


def _torch_flag(read) -> bool:
    """Run one torch probe, treating any failure (or a missing probe) as `False`.

    Older torch builds lack `torch.backends.mps` and, on a CPU-only wheel,
    `torch.version.hip`. Neither absence is an error: it just means that backend
    is not there, and the ladder falls through to the next one (ADR-058).
    """
    try:
        return bool(read())
    except Exception:  # noqa: BLE001 — an absent backend is not a failure
        return False


def _device() -> str:
    """The acceleration torch offers, for the ready handshake: one of four names.

    `rocm` is asked *inside* the CUDA rung rather than after it, and that is not a
    reordering of ADR-058's ladder. ROCm's torch presents AMD cards through
    `torch.cuda` — `torch.cuda.is_available()` is `True` there too — so a literal
    `cuda → rocm` order would name every AMD machine `cuda` and the `rocm` rung would
    never be reached on real hardware. `torch.version.hip` is the only thing that
    tells the two apart, so it decides which of the two names the first rung reports.
    The provider *choice* is still one rung; only its label is resolved by HIP.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001 — no torch means CPU, not a crash
        return "cpu"

    def cuda() -> bool:
        return torch.cuda.is_available()

    def hip() -> bool:
        return torch.version.hip is not None

    def mps() -> bool:
        return torch.backends.mps.is_available()

    # A torch build is either a ROCm build or a CUDA build, never both, so asking HIP
    # first is not a reordering of ADR-058's `cuda → rocm` rung: it is how the one
    # rung learns its own name. Asking `cuda` first would name every AMD machine
    # `cuda`, because ROCm reaches the card through `torch.cuda` too.
    if _torch_flag(hip) or _torch_flag(cuda):
        return "rocm" if _torch_flag(hip) else "cuda"
    if _torch_flag(mps):
        return "mps"
    return "cpu"


def _separator_device() -> str:
    """The separator's device: `cuda`, else `mps`, else `cpu`.

    Deliberately *not* the same answer as `_device()`. demucs is plain torch, so
    Metal runs it whenever torch says so; Whisper is CTranslate2, which answers for
    its own Metal backend (`probe.metal_asr`, ADR-068). ROCm needs no branch: its torch answers
    `torch.cuda.is_available()`, so it lands in `cuda` here.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return "cpu"
    if _torch_flag(lambda: torch.cuda.is_available()):
        return "cuda"
    if _torch_flag(lambda: torch.backends.mps.is_available()):
        return "mps"
    return "cpu"


def _performance_cores() -> int | None:
    """The performance-core count on Apple silicon, `None` anywhere else.

    macOS has no affinity mask, and `os.cpu_count()` includes the efficiency
    cores. CTranslate2 splits work evenly, so every step then waits for the slow
    ones: on an M4 (4+6) a 30 s excerpt took 10-11 s on ten threads and 7 s on
    four (ADR-068).
    """
    if sys.platform != "darwin":
        return None
    try:
        done = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(done.stdout) or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None  # an Intel Mac has no performance levels


def _cpu_threads() -> int:
    """The thread count for a CPU Whisper run: every *fast* core we may use.

    `intra_threads=0` does not mean "all cores". CTranslate2 resolves 0 to
    `OMP_NUM_THREADS` and, absent that, to a hard default of **4** — verified
    against its own `parallel.html` and the `utils.cc` that implements it. ADR-062
    sells `int8` *and all cores*, so the number is passed explicitly.

    `sched_getaffinity` rather than `os.cpu_count()`: the latter counts cores the
    scheduler will not let us run on, which is exactly wrong in a container with a
    CPU quota. One is the floor because CTranslate2 rejects 0.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = _performance_cores() or os.cpu_count() or 1
    return max(1, count)


#: fp16 size in GiB of each checkpoint, measured in ADR-063. The Rust side keeps
#: the same three numbers (`setup::COSTS`); they are written twice on purpose,
#: because the loader must apply the rule at load time and the page must predict
#: it before that, and a round trip to ask would cost more than a comparison.
_FP16_GB: dict[str, float] = {"large-v3": 3.79, "medium": 1.88, "small": 0.60}

#: Room the load must leave on the card. A load that *just* fits is a load that
#: OOMs on the first decode, when faster-whisper adds its own scratch buffers.
VRAM_RESERVE_GB = 0.5


def _fp16_gb(model_id: str) -> float:
    """The fp16 size of a checkpoint id, or `large-v3`'s when it is unknown.

    The ids are `Systran/faster-whisper-<name>`, so the prefix has to go before
    the lookup; without that every checkpoint was sized as `large-v3`.
    """
    name = model_id.rsplit("/", 1)[-1].removeprefix("faster-whisper-")
    return _FP16_GB.get(name, _FP16_GB["large-v3"])


def _compute_type(device: str, free_gb: float | None, need_fp16_gb: float) -> str:
    """The compute type the card can actually hold, and int8 when in doubt.

    fp16 needs `need_fp16_gb` plus the reserve free *now*: a total-VRAM answer says
    `large-v3` (3.79 GB) fits every 8 GB card, including one already holding 7 GB.
    No free figure is not a yes — an older torch that cannot answer gets int8.
    Metal is always fp16: CTranslate2 resolves int8 to it there anyway. Anything
    else gets int8, because CTranslate2 has no fp16 CPU path.
    """
    if device == "mps":
        return "float16"
    if device != "cuda":
        return "int8"
    if free_gb is not None and need_fp16_gb + VRAM_RESERVE_GB <= free_gb:
        return "float16"
    return "int8_float16"


def _model(model_id: str = MODEL_ID):
    """One cached model per id, so repeated jobs skip the ~1 GB load.

    The precision is chosen from the card's free memory at load time rather than
    pinned to fp16: ADR-063 measured `large-v3` at 3.79 GB fp16, which does not
    fit an 8 GB card that anything else is using.
    """
    if model_id not in _MODELS:
        import torch
        from faster_whisper import WhisperModel

        def load(device: str):
            free_gb = _vram_free_gb() if device == "cuda" else None
            return WhisperModel(
                model_id,
                device=device,
                compute_type=_compute_type(device, free_gb, _fp16_gb(model_id)),
                # Ignored on the card, and the whole difference between ADR-062's
                # promise and four threads on a laptop when it is not.
                cpu_threads=0 if device == "cuda" else _cpu_threads(),
            )

        # torch's `mps` answer is not consulted: it speaks for the separator, and
        # only CTranslate2 knows whether *it* has a Metal backend (ADR-068).
        if not probe.asr_forced_to_cpu() and _torch_flag(torch.cuda.is_available):
            _MODELS[model_id] = load("cuda")
        elif probe.metal_asr():
            try:
                _MODELS[model_id] = load("mps")
            except Exception as error:  # noqa: BLE001 — the backend is experimental
                print(
                    f"Whisper could not load on Metal, using the CPU: {error}",
                    file=sys.stderr,
                )
                _MODELS[model_id] = load("cpu")
        else:
            _MODELS[model_id] = load("cpu")
    return _MODELS[model_id]


def _vram_free_gb() -> float | None:
    """Free VRAM in GiB, or `None` when torch cannot say.

    Absent must not become zero: zero reads as "the card is full" and would make
    every checkpoint too large to load.
    """
    try:
        import torch

        free, _total = torch.cuda.mem_get_info()
        return free / (1024**3)
    except Exception:
        return None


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
    # The label is the hardware name, not torch's device string: on ROCm this says
    # `rocm` even though torch reaches the card through its `cuda` alias.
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

    The checkpoint comes from the caller, like `transcribe`'s. Falling back to
    `_detect`'s own default would load `large-v3` on a CPU box that cached only
    `small` and runs with ``HF_HUB_OFFLINE=1``: the Hub raises
    ``LocalEntryNotFoundError`` and the job dies at stage ``detecting``.
    A caller that sends no id still gets ``MODEL_ID``, never an exception.
    """
    return _detect(args["stem"], _model(args.get("model_id", MODEL_ID)))


def op_transcribe(args: dict) -> dict:
    """`transcribe` over the protocol. No rounding: the writer owns centiseconds.

    ``separated`` defaults to true, the separated-stem path. When the caller hands
    over the raw mix (``separated: false``) the gap pass is skipped: its energy
    profile reads the mix, where drums and guitars fill every sung hole, so every
    hole would be a wasted decode on an already slow path.
    """
    started = time.monotonic()
    model_id = args.get("model_id", MODEL_ID)
    beam_size = int(args.get("beam_size", 5))
    if args.get("separated", True):
        transcript = transcribe_with_gaps(
            args["stem"],
            language=args.get("language"),
            beam_size=beam_size,
            model_id=model_id,
        )
    else:
        transcript = transcribe(
            args["stem"],
            language=args.get("language"),
            beam_size=beam_size,
            model_id=model_id,
        )
    return {
        "words": [
            {
                "text": word.text,
                "start": word.start,
                "end": word.end,
                "probability": word.probability,
                # The line builder breaks on a change of segment, so the reply has to
                # carry it: dropping it here would silently put every word in segment
                # 0 and undo the whole point of the field.
                "segment": word.segment,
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
