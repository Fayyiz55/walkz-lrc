"""Vocal separation and transcription.

Two GPU stages that must never overlap: 8 GB of VRAM takes Demucs at ~3-4 GB and
`large-v3` in fp16 at ~5 GB, and the machine has 5.6 GB of free RAM on top. Both
load one model, run, and free it.

Language is decided on the isolated vocal stem. That matters: Whisper's language
detection on a full mix mostly hears the backing track, and J-pop intros are
instrumental, so the naive "first 30 seconds" window is frequently silent. A
detected language below the confidence gate is reported rather than trusted,
because forcing `ja` on a mostly-English song makes `large-v3` write katakana
English, and that costs a full re-run to discover.
"""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path

from .audio import SAMPLE_RATE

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

# Demucs shifts are ensembles of the same model; 1 is enough here and keeps the
# wall clock near the plan's budget. `segment` stays at the model default (7.8 s):
# passing 8 exceeds what `htdemucs` was trained for and raises a shape error in
# demucs 4.1.0. Measured peak on this GPU is 0.72 GB, so the 8 GB card is not the
# constraint it was assumed to be.
_DEMUCS_ARGS = {"shifts": 1, "overlap": 0.25, "split": True}


class SeparationError(RuntimeError):
    """No usable vocal stem came out of the separator."""


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 0.0
    # Which model segment this word came from. The line builder uses a change of
    # segment as a line break, because the model's own segmentation is the only
    # reliable pause in a word stream where 93% of gaps are 0.0 s. Defaulted so
    # every existing constructor (tests, fixtures, the aligner) keeps its meaning.
    segment: int = 0


@dataclass(frozen=True, slots=True)
class Transcript:
    words: list[Word]
    language: str
    language_probability: float


def separate(source: str | Path, workdir: str | Path) -> Path:
    """Write the vocal stem and return its path.

    ``htdemucs --two-stems=vocals`` still writes both stems; the accompaniment is
    removed straight away so the cache only ever holds what is used.
    """
    import torch
    from demucs.apply import apply_model
    from demucs.audio import AudioFile, save_audio
    from demucs.pretrained import get_model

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


def detect_language(stem: str | Path, model=None) -> tuple[str, float]:
    """Vote over several windows spread across the whole sung vocal.

    One window is not enough. Sampling the single loudest half-second and reading
    the next 20 s picked 193-213 s of the reference song, where Whisper answered
    "en" at 50% for an unambiguously Japanese track. The same song reads "ja" at
    87% from 20-50 s. Crucially the old path called ``transcribe()`` and read the
    language it happened to pick, which is a guess about a guess; ``detect_language``
    is the dedicated 30 s classifier and is far steadier.

    Each window votes once, weighted by its own probability, so a couple of
    confused windows cannot outvote a clear majority. The returned confidence is
    the winner's mean probability over the windows it won -- honest enough that
    the caller's gate still fires on genuinely mixed or ambiguous audio.
    """
    model = model or _model()
    profile, duration = _energy_profile(stem)
    first, last = _sung_span(profile, duration)

    span = 30.0
    if last - first <= span:
        windows = [(first, last)]
    else:
        # Evenly spaced, overlapping only where the song is shorter than the count.
        count = 5
        step = (last - first - span) / (count - 1)
        windows = [(first + step * i, first + step * i + span) for i in range(count)]

    totals: dict[str, list[float]] = {}
    for lo, hi in windows:
        samples, _ = _read_mono(stem, lo, hi)
        if not samples.size:
            continue
        language, probability, _ = model.detect_language(audio=samples, vad_filter=False)
        totals.setdefault(language, []).append(probability)

    if not totals:
        raise SeparationError("could not read the vocal stem for language detection")

    winner = max(totals, key=lambda code: sum(totals[code]))
    return winner, sum(totals[winner]) / len(totals[winner])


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
    # `word.word` is kept exactly as the model emits it, leading space and all: the
    # space is the only boundary information the stream carries, and stripping it
    # here made `_text` unable to rebuild `Let's` or `busters` from `Let` `'s`
    # `b` `usters`. Empty tokens are still dropped.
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
    return Transcript(
        words, info.language, float(info.language_probability)
    )


def without_credits(words: Sequence[Word]) -> list[Word]:
    """Drop every run of words that came from a credit segment rather than a lyric.

    Whisper answers a video's outro card or title card with text like
    `ご視聴ありがとうございました` or `作詞・作曲・編曲初音ミク`, and on `samples/sample3` it did
    that over audio measured as plainly sung (energy 3341-5215). Such a segment is
    dropped so no phantom line reaches the `.lrc`.

    A *run* — consecutive words sharing a segment id — not a group gathered by id.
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


# ── the gap pass ───────────────────────────────────────────────────────────
#
# Whisper's recall is not uniform. On `samples/m2-ja/1-06 Tale of the Deep-sea
# Lily` it emitted nothing between 158.4 s and 181.9 s while the vocal stem is
# singing at 174-176.5, 178-178.5 and 182-184.5: a whole stanza, gone. The aligner
# then had no words for four lines, interpolated three of them and anchored the
# fourth on a coincidental character match 7.8 s late.
#
# The hole is visible without a transcript: the stem is loud and no word covers it.
# So the fix is mechanical — find those loud, wordless spans, transcribe each one
# again, and keep what comes back. Re-running the 168-186 s slice recovered the
# stanza on the first attempt and took the worst line from 7.8 s off to 0.85 s.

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
# `ご視聴ありがとうございました` at no_speech_prob 0.62 / avg_logprob -0.37 while the
# real stanza (`Christmas for two` …) needs a 10.6 s run-up and comes back *less*
# confident (0.66 / -0.54). So confidence cannot tell them apart — the text shape
# and the run-up both have to. These are the credit/outro lines a video rip
# carries, never lyrics.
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
# returned 86 words covering the stanza. So two things follow: a deep retry never asks
# for more than this, and `sung_holes` will not *pad-merge* two runs past it.
#
# The pad-merge cap cannot split a single contiguous quiet run that is already over the
# window. That is why the first pass keeps the model's credit segment: it is what keeps
# the 83.5-94.5 s and 97.5-114.5 s holes apart, and dropping it first made them one
# 31 s run, which collapsed.
_SLICE_WINDOW = 30.0


def sung_holes(
    energy: list[float],
    words: list[Word] | tuple[Word, ...] = (),
    step: float = _ENERGY_STEP,
    *,
    minimum: float = _HOLE_MINIMUM,
    pad: float = _HOLE_PAD,
) -> list[tuple[float, float]]:
    """Spans where the stem is loud for longer than `minimum` and no word covers it.

    `energy` is mean amplitude per `step` seconds. "Loud" is relative — a share of
    the 95th percentile — because a master's level is not knowable in advance, with
    an absolute floor so that noise on an otherwise silent track is not a stanza.

    A window counts as *heard* when a word overlaps it, not when a word starts in
    it: a word that runs across three windows has covered all three. Windows that
    are loud and unheard are the ones to re-transcribe; quiet ones are a rest, and
    a run shorter than `minimum` is a breath between phrases, not a lost stanza.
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

    # Pad each run, clamp to the track, then merge the ones the padding joined --
    # but never into an ask longer than Whisper's own window, which collapses the
    # decode instead of extending it. Measured on `samples/sample3`: keeping the
    # model's credit segment leaves the 83.5-94.5 s and 97.5-114.5 s holes separate
    # (11 s and 17 s) and each recovers its own passage; dropping that segment first
    # makes one contiguous 31 s run, which came back as the single word `me`.
    #
    # The cap below only guards the *padding* merge. It cannot split a single
    # contiguous run that is already over the window, so a hole this long is a reason
    # to keep the transcript's own words in place, not something this loop repairs.
    limit = len(energy) * step
    padded: list[tuple[float, float]] = []
    for start, end in runs:
        if (end - start) * step < minimum:
            continue
        span = (max(start * step - pad, 0.0), min(end * step + pad, limit))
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


def credits_only(words: Sequence[Word]) -> bool:
    """Whether everything a segment said was a credit, not a lyric.

    The decision is made on the *whole* segment's text, not per word: Whisper splits
    a credit line into single-character tokens (`作` `詞` `・` `作` `曲` …), so a
    per-word substring test matched nothing and two phantom rows survived a live run
    at 84.8 s and 94.7 s. Once punctuation and spaces are removed a credit segment is
    nothing *but* credit words and filler, so every remaining character has to come
    from the credit phrases themselves; one real word anywhere keeps the segment.

    An empty segment is not a credit line — it said nothing — so this is False for it
    and the caller decides what an empty decode means.

    Measured on `samples/sample3`: the 83.5 s slice said only
    `ご視聴ありがとうございました`, the model's own 93.4 s segment only
    `作詞・作曲・編曲初音ミク`, while the 71.5 s slice said six real lines.
    """
    text = _CREDIT_FILLER.sub("", "".join(word.text for word in words))
    if not text:
        return False
    return any(credit in text for credit in _CREDITS) and all(
        character in "".join(_CREDITS) for character in text
    )


def transcribe_with_gaps(
    stem: str | Path,
    *,
    language: str | None,
    model_id: str = MODEL_ID,
    beam_size: int = 5,
    _transcript=None,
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
    (`Christmas for two` …): tight padding locks onto the intro card, wide padding
    reaches back into real singing.

    The `_transcript`/`_energy`/`_slice` hooks exist for the tests: the claim this
    makes is about hole-finding and merging, and spending a GPU run to assert it
    would make the test suite unusable.
    """
    read = _transcript or (lambda path, **kwargs: transcribe(path, **kwargs))
    energy_of = _energy or (lambda path: _energy_profile(path))
    slice_of = _slice or _slice_stem
    seen_slice = _on_slice or (lambda start, end: None)

    def finish(words: Sequence[Word]) -> Transcript:
        """The transcript as it ships: no credit segment reaches the `.lrc`."""
        return Transcript(
            without_credits(words), first.language, first.language_probability
        )

    first = read(stem, language=language, model_id=model_id, beam_size=beam_size)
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
        # Forgetting this offset is invisible in a unit test that never looks at
        # the numbers and fatal in practice: the stanza came back at 1.5 s.
        slice_path = slice_of(stem, start, end)
        got = read(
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

    def usable(decoded: Sequence[Word]) -> list[Word]:
        """The words worth keeping: none of them credits, and not an empty answer."""
        return [] if not decoded or credits_only(decoded) else list(decoded)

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
                # A wider slice overhears the run-up as well, and those words are
                # already in the first pass. Only the hole itself is being filled.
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
    return Transcript(
        without_credits(merged), first.language, first.language_probability
    )


def _slice_stem(stem: str | Path, start: float, end: float) -> Path:
    """A temporary 16 kHz mono slice of the stem, for one re-transcription."""
    import tempfile
    import wave

    import numpy as np

    samples, rate = _read_mono(stem, start, end)
    # Whisper wants 16 kHz; the stem is already the right content, just resampled.
    if rate != SAMPLE_RATE:
        target = int(round(len(samples) * SAMPLE_RATE / rate))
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
        out.setframerate(SAMPLE_RATE)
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
