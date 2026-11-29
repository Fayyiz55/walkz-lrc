"""Local HTTP API. Two upload shapes, one job queue, one download."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import audio, jobs, lrc

WORKDIR = Path(os.environ.get("STT2LRC_WORK", "./work"))
MAX_UPLOAD = int(os.environ.get("STT2LRC_MAX_UPLOAD_MB", "80")) * 1_000_000
LYRIC_SUFFIXES = {".lrc", ".txt", ".srt", ".text", ""}

app = FastAPI(title="stt2lrc", docs_url=None, redoc_url=None)
engine = jobs.Engine(WORKDIR)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    # Works from a checkout (`web/` beside `src/`) and from a wheel (copied inside
    # the package by the force-include above).
    for candidate in (
        Path(__file__).resolve().parent / "web" / "index.html",
        Path(__file__).resolve().parents[2] / "web" / "index.html",
    ):
        if candidate.is_file():
            return HTMLResponse(candidate.read_text("utf-8"))
    raise HTTPException(500, "the UI file is missing from this install")


class RowModel(BaseModel):
    start: float = Field(ge=0)
    text: str
    # The editor's own "the tool could not place this line" mark, so a re-sort keeps
    # it attached to its row. Not part of the .lrc file.
    loose: bool = False


class RowsPayload(BaseModel):
    rows: list[RowModel]


def _save(upload: UploadFile, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with target.open("wb") as handle:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(413, f"{upload.filename} is over {MAX_UPLOAD // 1_000_000} MB")
            handle.write(chunk)
    return target


@app.post("/api/jobs")
async def create_job(
    audio_file: UploadFile | None = File(None, alias="audio"),
    lyrics_file: UploadFile | None = File(None, alias="lyrics"),
    language: str = Form("auto"),
    title: str = Form(""),
    mode: str = Form(""),
    replace: bool = Form(False),
    romaji: bool = Form(True),
) -> JSONResponse:
    """One endpoint, three shapes: song alone, song + lyric file, lyric file alone.

    The romaji mode is inferred from a lyric file arriving without audio, and the
    explicit `mode` field wins when the page sends it, so a lyric file that is not
    yet timed is not quietly sent down the align path.

    `romaji` is the transcribe tab's toggle: it decides whether the transcription
    gets a romanisation line under each Japanese line. It defaults to true — the
    behaviour every older client and recorded case expects — and only a transcribe
    job ever sends false. Align keeps the twins the user's own file supplied, and
    romaji mode exists to add them; neither is turned off by this field.
    """
    if language not in ("ja", "en", "auto"):
        raise HTTPException(400, "language must be ja, en or auto")
    if mode not in ("", "transcribe", "align", "romaji"):
        raise HTTPException(400, "mode must be transcribe, align or romaji")

    has_audio = audio_file is not None and bool(audio_file.filename)
    has_lyrics = lyrics_file is not None and bool(lyrics_file.filename)
    if not has_audio and not has_lyrics:
        raise HTTPException(400, "no file was sent")

    # Everything from here until the job is submitted can refuse the upload, and
    # each refusal has to take the bytes with it. The `try` is the guard: the two
    # paths that used to clean up by hand (lyric suffix refused, probe failed) each
    # removed one file, so the *other* part stayed behind when it was the one that
    # had already saved. That is 80 MB a refused request in the worst case.
    staging = WORKDIR / "uploads" / jobs.new_id()
    job: jobs.Job | None = None
    try:
        source: Path | None = None
        lyrics_path: Path | None = None

        if has_audio:
            assert audio_file is not None
            suffix = Path(audio_file.filename).suffix.lower()
            if suffix not in audio.AUDIO_SUFFIXES:
                raise HTTPException(
                    400, f"{suffix or 'that file'} is not an audio format we handle"
                )
            source = _save(audio_file, staging / f"audio{suffix}")

        if has_lyrics:
            assert lyrics_file is not None
            lyric_suffix = Path(lyrics_file.filename).suffix.lower()
            if lyric_suffix not in LYRIC_SUFFIXES:
                raise HTTPException(400, "the lyric file must be .lrc, .txt or .srt")
            lyrics_path = _save(lyrics_file, staging / f"lyrics{lyric_suffix or '.txt'}")

        if mode == "romaji" or (mode == "" and has_lyrics and not has_audio):
            chosen = jobs.Mode.ROMAJI
        elif has_lyrics:
            chosen = jobs.Mode.ALIGN
        else:
            chosen = jobs.Mode.TRANSCRIBE
        if chosen is jobs.Mode.ROMAJI and not has_lyrics:
            raise HTTPException(400, "the romaji mode needs a lyric file with timestamps")

        if source is not None:
            try:
                audio.probe(source)
            except audio.DecodeError as error:
                raise HTTPException(400, str(error)) from error

        # Named after what the user uploaded, never the staged copy on disk
        # (`audio.mp3`), which is how a song called "song" once came back as
        # `audio.lrc`. The romaji mode takes the lyric file's name.
        # `Path(...).name` strips any directory the browser sent; `.stem` drops the suffix.
        uploaded = (audio_file.filename if has_audio else lyrics_file.filename) or ""
        job = engine.submit(
            jobs.Job(
                source=source,
                mode=chosen,
                lyrics_path=lyrics_path,
                language=None if language == "auto" else language,
                title=(title or Path(Path(uploaded).name).stem).strip(),
                replace_romaji=replace,
                with_romaji=romaji,
            )
        )
    except BaseException:
        # The job owns the directory from `submit` onward: `/audio` streams from it.
        if job is None:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return JSONResponse(job.as_dict(with_rows=False), status_code=202)


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str) -> JSONResponse:
    job = engine.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return JSONResponse(job.as_dict())


@app.put("/api/jobs/{job_id}/rows")
def update_rows(job_id: str, payload: RowsPayload) -> JSONResponse:
    try:
        job = engine.set_rows(
            job_id,
            [lrc.Line(row.start, row.text) for row in payload.rows],
            loose={index for index, row in enumerate(payload.rows) if row.loose},
        )
    except jobs.JobLocked as error:
        # 409: the request was fine, the moment was not. The page retries nothing;
        # it shows the line under the sheet.
        raise HTTPException(409, str(error)) from error
    except jobs.JobError as error:
        raise HTTPException(400, str(error)) from error
    return JSONResponse(job.as_dict())


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str) -> None:
    """Forget a job and free the bytes it owns.

    The page calls this when a sheet is cleared. The job table has always been
    in memory and only repaired by a restart, so before this the 30 MB an upload
    keeps (`audio.m4a` plus its `preview.mp3`) outlived the sheet for as long as
    the process ran.

    A job that is still running is not interrupted — it finishes into an object
    nothing can reach, and its staging directory goes with it.
    """
    if not engine.remove(job_id):
        raise HTTPException(404, "unknown job")


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str) -> FileResponse:
    """The song as the browser can play it.

    The upload itself may be ALAC, DSD or WavPack — formats the pipeline decodes but
    no browser does, which is why the player sat at ``0:00 / 0:00`` for the ALAC
    upload. This serves a transcode (or the original when it is already playable).
    """
    job = engine.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.source is None:
        raise HTTPException(404, "this job has no audio")
    try:
        target = audio.preview(job.source, job.source.with_name("preview" + audio.PREVIEW_SUFFIX))
    except audio.DecodeError as error:
        raise HTTPException(500, str(error)) from error
    media = "audio/mpeg" if target.suffix.lower() == ".mp3" else None
    return FileResponse(target, media_type=media)


@app.get("/api/jobs/{job_id}/lrc", response_class=PlainTextResponse)
def preview_lrc(job_id: str) -> PlainTextResponse:
    job = engine.get(job_id)
    if job is None or not job.output:
        raise HTTPException(404, "nothing to show yet")
    return PlainTextResponse(job.output)


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str) -> FileResponse:
    job = engine.get(job_id)
    if job is None or not job.output:
        raise HTTPException(404, "nothing to download yet")
    target = WORKDIR / "exports" / f"{job_id}.lrc"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(job.output.encode("utf-8"))
    return FileResponse(
        target, media_type="text/plain; charset=utf-8", filename=job.export_name
    )


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "queue": len(engine._queue)}
