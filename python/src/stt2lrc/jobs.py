"""The job engine: one song, one queue, both modes.

Two modes share this pipeline and differ only in where the text comes from:

* ``transcribe`` — listen to the song and write the lines.
* ``align`` — take the lyric file the user already has and give it timings.

Both need the same expensive front half (decode, separate, word times), so both
go through the same stages and the same single worker. Serialising the work is not
a style choice: Demucs and `large-v3` together exceed the 8 GB of VRAM this machine
has, and there is 5.6 GB of free RAM.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from . import align as aligner
from . import audio, lines as linebuilder, lrc, lyrics, romaji, transcribe
from .lrc import Line, compose

__all__ = ["Mode", "Stage", "Job", "JobError", "JobLocked", "Engine"]


class Mode(str, Enum):
    TRANSCRIBE = "transcribe"
    ALIGN = "align"
    ROMAJI = "romaji"


class Stage(str, Enum):
    QUEUED = "queued"
    DECODING = "decoding"
    SEPARATING = "separating"
    DETECTING = "detecting"
    TRANSCRIBING = "transcribing"
    ALIGNING = "aligning"
    BUILDING = "building"
    DONE = "done"
    FAILED = "failed"


_STAGE_PROGRESS = {
    Stage.QUEUED: 0,
    Stage.DECODING: 6,
    Stage.SEPARATING: 14,
    Stage.DETECTING: 52,
    Stage.TRANSCRIBING: 58,
    Stage.ALIGNING: 82,
    Stage.BUILDING: 92,
    Stage.DONE: 100,
}


class JobError(RuntimeError):
    """A failure worth showing the user verbatim."""


class JobLocked(JobError):
    """The rows are not final yet, so an edit would be silently overwritten.

    A subclass rather than a flag, because the API answers it differently: 409, not
    400 — the request was well formed and the moment was wrong.
    """


def _locked_message(stage: Stage) -> str:
    """What an edit to a job that is not `done` is told, word for word in both
    implementations: the recorded HTTP cases compare the body."""
    if stage is Stage.BUILDING:
        return "the sheet is still being built; try again when the job is done"
    if stage is Stage.FAILED:
        return "this job failed, so there are no rows to edit"
    return f"this job is still {stage.value}; try again when it is done"


def new_id() -> str:
    """An opaque 12-hex-character job id."""
    return hashlib.sha256(os.urandom(16)).hexdigest()[:12]


@dataclass(slots=True)
class Job:
    # `source` is the song. The romaji mode reads a lyric file and needs no audio,
    # so it is optional there and `lyrics_path` becomes the required one.
    source: Path | None = None
    mode: Mode = Mode.TRANSCRIBE
    lyrics_path: Path | None = None
    language: str | None = None
    title: str = ""
    # Romaji mode only: rewrite twins the file already has instead of keeping them.
    replace_romaji: bool = False
    # Transcribe only: add a romaji line under each Japanese line. False keeps the
    # Japanese alone, for a sheet that is going to a reader which does not want the
    # romanisation. The other two modes are unaffected: align keeps the twins the
    # user's own file has, and romaji mode exists to add them.
    with_romaji: bool = True
    id: str = field(default_factory=lambda: new_id())
    stage: Stage = Stage.QUEUED
    error: str = ""
    note: str = ""
    detected_language: str = ""
    language_probability: float = 0.0
    rows: list[Line] = field(default_factory=list)
    # Row index -> True when the aligner had to interpolate that line instead of
    # finding it in the audio. Kept beside `rows` rather than inside `Line`, which
    # is the composer's type and is round-tripped exactly by the editor.
    loose: set[int] = field(default_factory=set)
    output: str = ""
    started: float = field(default_factory=time.monotonic)
    finished: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def export_name(self) -> str:
        """The `.lrc` filename to offer for download, taken from the song's name.

        The romaji mode has no song, so it names the file after the lyric file it
        was given — `1-01 Cat and Lily.lrc` in, the same name out.
        """
        stem = (self.title or (self.source or self.lyrics_path or Path("lyrics")).stem).strip()
        return stem + ".lrc"

    @property
    def progress(self) -> int:
        return _STAGE_PROGRESS.get(self.stage, 0)

    def as_dict(self, *, with_rows: bool = True) -> dict:
        payload = {
            "id": self.id,
            "title": self.title or (self.source or self.lyrics_path or Path("lyrics")).name,
            "filename": self.export_name,
            "mode": self.mode.value,
            "stage": self.stage.value,
            "progress": self.progress,
            "error": self.error,
            "note": self.note,
            "language": self.detected_language,
            "language_probability": round(self.language_probability, 3),
            "warnings": self.warnings,
            "row_count": len(self.rows),
            "locked": self.stage in {Stage.BUILDING, Stage.DONE},
            # The romaji mode reads a lyric file and has no song to play, so the UI
            # hides the transport instead of offering a player with nothing behind it.
            "plays_audio": self.mode in {Mode.TRANSCRIBE, Mode.ALIGN},
            "elapsed": round((self.finished or time.monotonic()) - self.started, 1),
        }
        if with_rows:
            loose = self.loose
            payload["rows"] = [
                (
                    {"start": round(row.time, 2), "text": row.text, "loose": True}
                    if index in loose
                    else {"start": round(row.time, 2), "text": row.text}
                )
                for index, row in enumerate(self.rows)
            ]
        return payload


class Engine:
    """Single-worker job runner with a disk cache of expensive stems."""

    def __init__(self, workdir: str | Path, *, cache_cap_gb: float = 5.0) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.workdir / "cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_cap = int(cache_cap_gb * 1_000_000_000)
        self._jobs: dict[str, Job] = {}
        self._queue: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._worker: threading.Thread | None = None

    # -- public ---------------------------------------------------------

    def submit(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            self._queue.append(job.id)
        self._ensure_worker()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def rows(self, job_id: str) -> list[Line] | None:
        job = self._jobs.get(job_id)
        return list(job.rows) if job else None

    def set_rows(self, job_id: str, rows: list[Line], *, loose: set[int] | None = None) -> Job:
        """Accept edited rows from the UI and recompose the output.

        `loose` is the editor's per-row "the tool could not place this line" mark,
        indexed into `rows` *before* the sort. It is rewritten alongside the sorted
        rows, because a stale index would highlight whatever line landed in that
        slot after the sort instead of the one the user could not trust.
        """
        job = self._jobs.get(job_id)
        if job is None:
            raise JobError("unknown job")
        # Only a finished job's rows are the reader's. `building` is the window that
        # matters: the worker has published the stage and is about to assign `rows`
        # and `output`, so an edit taken now would vanish under the next line.
        if job.stage is not Stage.DONE:
            raise JobLocked(_locked_message(job.stage))
        kept = [
            # One row is one lyric line: a newline would become a second, untimed
            # line in the `.lrc` and misplace every later timestamp.
            (index, Line(max(row.time, 0.0), row.text.strip().replace("\n", " ")))
            for index, row in enumerate(rows)
            if row.text.strip()
        ]
        kept.sort(key=lambda pair: pair[1].time)
        rows = [line for _, line in kept]
        if not rows:
            raise JobError("there is nothing left to export")
        job.rows = rows
        job.loose = {
            position for position, (source, _) in enumerate(kept) if source in (loose or set())
        }
        job.output = compose(rows)
        return job

    def remove(self, job_id: str) -> bool:
        """Forget a job and delete the bytes it owns. False when it was unknown.

        The upload directory is named by an id of its own (`create_job` calls
        `new_id()` a second time), so it can only be found through `job.source`
        or `job.lyrics_path` — never by joining the job id onto `uploads/`.

        A job that is still queued is dropped from the queue as well, or the worker
        would pick the id up and fail looking for a job that is no longer in the
        table. A job already running is *not* stopped: it holds its own reference
        and will run to the end, writing into an object nobody can reach any more.
        Stopping it would mean cancelling through Demucs and Whisper; the GPU time
        is wasted, which is the cheap half of this trade.

        The stem cache is deliberately untouched: it is content-addressed and
        shared between songs, and `_prune_cache` already bounds it.
        """
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is not None and job_id in self._queue:
                self._queue.remove(job_id)
        if job is None:
            return False
        for path in (job.source, job.lyrics_path):
            if path is None:
                continue
            # `source.parent` is the staging directory this upload created, and the
            # preview transcode is written beside it. Only remove it when it really
            # is one of ours, so a hand-made Job pointed at a checkout cannot delete
            # the checkout.
            staging = path.parent
            uploads = self.workdir / "uploads"
            if staging.parent == uploads:
                shutil.rmtree(staging, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        (self.workdir / "exports" / f"{job_id}.lrc").unlink(missing_ok=True)
        return True

    def wait(self, job_id: str, timeout: float = 900.0) -> Job:
        """Block until the job leaves the queue. Used by the CLI."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self._jobs[job_id]
            if job.stage in {Stage.DONE, Stage.FAILED}:
                return job
            time.sleep(0.2)
        raise JobError("timed out waiting for the job")

    # -- worker ---------------------------------------------------------

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._run_forever, daemon=True)
            self._worker.start()

    def _run_forever(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                job_id = self._queue.pop(0)
            # Hold the job itself, not its id. `remove` can drop a running job from
            # the table, and looking it up again would then raise KeyError inside
            # this thread — which is not a failed job but a dead worker, and every
            # job submitted afterwards would queue forever. The reference survives
            # the delete; the work is simply wasted.
            job = self._jobs.get(job_id)
            if job is None:
                continue
            try:
                self._process(job)
            except JobError as error:
                self._fail(job, str(error))
            except Exception as error:  # noqa: BLE001 - surfaced to the user
                self._fail(job, f"{type(error).__name__}: {error}")

    def _fail(self, job: Job, message: str) -> None:
        job.stage = Stage.FAILED
        job.error = message
        job.finished = time.monotonic()

    def _process(self, job: Job) -> None:
        # Romaji mode is pure text: it must not queue behind (or wait for) the GPU
        # stages, and it must never touch a song, so it branches before decoding.
        if job.mode is Mode.ROMAJI:
            self._romaji(job)
            job.stage = Stage.DONE
            job.finished = time.monotonic()
            return
        work = Path(tempfile.mkdtemp(dir=self.workdir, prefix="job-"))
        try:
            job.stage = Stage.DECODING
            stem = self._stem(job, work)
            job.rows = self._rows(job, stem)
            if job.rows:
                job.output = compose(job.rows)
            job.stage = Stage.DONE
            job.finished = time.monotonic()
        finally:
            shutil.rmtree(work, ignore_errors=True)
            self._prune_cache()

    def _romaji(self, job: Job) -> None:
        """Fill the missing romaji twins into a lyric file that is already timed."""
        assert job.lyrics_path is not None
        job.stage = Stage.BUILDING
        supplied = lrc.read(job.lyrics_path)
        if not supplied:
            raise JobError(
                "that file has no timestamps in it — use “Time my lyrics” to add them first"
            )
        japanese = sum(1 for line in supplied if romaji.needs_romaji(line.text))
        if not japanese:
            raise JobError(
                "no Japanese lines were found in that file, so there is no romaji to add"
            )
        source = [(line.text, line.time) for line in supplied]
        twins = romaji.fill(source, replace=job.replace_romaji)
        rows = [Line(stamp, text) for text, stamp in twins]
        job.rows = rows
        job.output = compose(rows)
        added = len(rows) - len(supplied)
        if job.replace_romaji:
            # With `replace` the line count never moves for a rewritten twin, so "0
            # added" would be a lie about a run that rewrote every one. Compare with
            # the keep-existing result: the difference is exactly what changed.
            kept = romaji.fill(source)
            changed = sum(1 for a, b in zip(kept, twins) if a[0] != b[0])
            parts = []
            if added:
                parts.append(f"{added} romaji line{'s' if added != 1 else ''} added")
            if changed:
                parts.append(f"{changed} rewritten")
            job.note = ", ".join(parts) if parts else "no romaji needed changing"
        else:
            job.note = (
                f"{added} romaji line{'s' if added != 1 else ''} added to {japanese} "
                f"Japanese line{'s' if japanese != 1 else ''}"
            )
            if added == 0:
                job.note = "every Japanese line already had romaji — nothing to add"
        job.detected_language = "ja"
        job.language_probability = 1.0

    # -- stages ---------------------------------------------------------

    def _stem(self, job: Job, work: Path) -> Path:
        key = _digest(job.source)
        cached = self.cache_dir / key[:2] / f"{key}.wav"
        if cached.exists() and cached.stat().st_size > 2048:
            stem = cached
        else:
            wav = audio.decode(job.source, work / "source.wav")
            job.stage = Stage.SEPARATING
            vocal = transcribe.separate(wav, work / "demucs")
            cached.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(vocal), cached)
            stem = cached
        job.note = "stem reused from cache" if stem == cached else ""
        return stem

    def _rows(self, job: Job, stem: Path) -> list[Line]:
        language = job.language
        if language in (None, "", "auto"):
            job.stage = Stage.DETECTING
            detected, confidence = transcribe.detect_language(stem)
            job.detected_language = detected
            job.language_probability = confidence
            language = detected if confidence >= transcribe.CONFIDENCE_GATE else "ja"
            if confidence < transcribe.CONFIDENCE_GATE:
                job.warnings.append(
                    f"language detected as {detected} at only {confidence:.0%}; used {language}"
                )
        else:
            job.detected_language = language
            job.language_probability = 1.0

        job.stage = Stage.TRANSCRIBING
        # The gap pass, not the plain call: Whisper dropped a whole stanza of the
        # reference song and the aligner had no words to place four lines on.
        transcript = transcribe.transcribe_with_gaps(stem, language=language)
        if not transcript.words:
            raise JobError(
                "no vocals were transcribed — the track may be instrumental, "
                "or the vocal stem is silent"
            )

        if job.mode is Mode.ALIGN:
            job.stage = Stage.ALIGNING
            return self._aligned(job, transcript)
        return self._transcribed(job, transcript)

    def _transcribed(self, job: Job, transcript: transcribe.Transcript) -> list[Line]:
        job.stage = Stage.BUILDING
        segments = linebuilder.collapse_repeats(
            linebuilder.build_lines(transcript.words, lead_in=_lead_in())
        )
        if not segments:
            raise JobError("nothing usable came out of the transcription")

        script_ratio = _latin_ratio("".join(segment.text for segment in segments))
        if job.language == "ja" and script_ratio > 0.8:
            job.warnings.append(
                f"{script_ratio:.0%} of the output is Latin script; retry with English if "
                "the song is not Japanese"
            )

        rows: list[Line] = []
        for segment in segments:
            rows.append(Line(segment.start, segment.text))
            # `with_romaji` is the reader's choice, not a property of the song: the
            # same Japanese line is wanted with its romanisation by one person and
            # without it by another, and only the twin is optional.
            if job.with_romaji and romaji.needs_romaji(segment.text):
                twin = romaji.to_romaji(segment.text)
                if twin and twin != segment.text:
                    rows.append(Line(segment.start, twin))
        return rows

    def _aligned(self, job: Job, transcript: transcribe.Transcript) -> list[Line]:
        assert job.lyrics_path is not None
        supplied = lyrics.parse_path(job.lyrics_path)
        if not supplied:
            raise JobError("the lyric file has no lines in it")

        pairs = romaji.split_pairs(supplied)
        job.stage = Stage.BUILDING
        try:
            result = aligner.align(
                [aligner.Word(w.text, w.start, w.end) for w in transcript.words],
                [original for original, _ in pairs],
                lead_in=_lead_in(),
                duration_lead=_duration_lead(),
            )
        except aligner.NoMatchError as error:
            raise JobError(str(error)) from error

        if result.interpolated:
            job.warnings.append(
                f"{result.interpolated} of {result.total} lines could not be located and were "
                "placed between their neighbours — check the highlighted rows"
            )

        rows: list[Line] = []
        loose: set[int] = set()
        for line, (original, provided) in zip(result.lines, pairs):
            if not line.anchored:
                loose.add(len(rows))
            rows.append(Line(line.start, original))
            if romaji.needs_romaji(original):
                # A twin the user's own file supplied is their text and stays
                # whatever the toggle says; only the twin we generate is optional.
                twin = provided or (romaji.to_romaji(original) if job.with_romaji else "")
                if twin:
                    # The twin shares its partner's timestamp, so it is just as
                    # uncertain; marking both keeps a pair highlighted as a pair.
                    if not line.anchored:
                        loose.add(len(rows))
                    rows.append(Line(line.start, twin))
        job.loose = loose
        return rows

    # -- cache ----------------------------------------------------------

    def _prune_cache(self) -> None:
        files = sorted(
            (path for path in self.cache_dir.rglob("*.wav") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
        )
        total = sum(path.stat().st_size for path in files)
        for path in files:
            if total <= self.cache_cap:
                break
            total -= path.stat().st_size
            path.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes()[:1_000_000])
    hasher.update(str(path.stat().st_size).encode())
    return hasher.hexdigest()


def _lead_in() -> float:
    # Whisper word starts lead the sung onset by ~200 ms; a negative lead corrects
    # it rather than pushing every line early.
    return float(os.environ.get("STT2LRC_LEAD_IN", "-0.2"))


def _duration_lead() -> float:
    # `lead_in` is one constant for every line, but the error it corrects is not
    # constant: it grows with the syllable being sung. `duration_lead` adds this
    # fraction of the line's own first word on top, which is what actually lands the
    # line on the vowel. Measured on both timed references (ADR-041); 0.5 is the best
    # worst-song value and is near the physical middle of a syllable.
    return float(os.environ.get("STT2LRC_DURATION_LEAD", "0.5"))


def _latin_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ch.isascii()) / len(letters)


def dump(job: Job) -> str:
    return json.dumps(job.as_dict(), ensure_ascii=False, indent=2)
