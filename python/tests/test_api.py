"""The HTTP surface: upload shapes, job lifecycle, edit-and-download.

The engine is stubbed so no GPU is touched. What is checked here is the contract
the UI depends on — validation messages, the two upload shapes, the 400s, and
that an edited row set comes back as valid `.lrc` bytes with no trailing newline.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stt2lrc import api, jobs, lrc
from stt2lrc.lrc import Line

AUDIO = ("song.mp3", b"ID3" + b"\0" * 2000, "audio/mpeg")
LYRICS = ("words.txt", "待って わかってよ\n僕の歌を\n".encode(), "text/plain")


@pytest.fixture()
def client(tmp_path, monkeypatch) -> TestClient:
    engine = jobs.Engine(tmp_path / "work")
    monkeypatch.setattr(api, "engine", engine)
    monkeypatch.setattr(api, "WORKDIR", tmp_path / "work")
    monkeypatch.setattr(api.audio, "probe", lambda _: api.audio.AudioInfo(120.0, 44100, 2, "mp3", False))
    return TestClient(api.app)


def _finish(engine: jobs.Engine, job_id: str, rows: list[Line]) -> None:
    job = engine.get(job_id)
    assert job is not None
    job.rows = rows
    job.output = lrc.compose(rows)
    job.stage = jobs.Stage.DONE


def test_health(client: TestClient) -> None:
    assert client.get("/api/health").json()["ok"] is True


def test_index_is_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Time my lyrics" in page.text


def test_transcribe_upload_creates_a_job(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"audio": AUDIO}, data={"language": "ja"})
    assert response.status_code == 202
    body = response.json()
    assert body["mode"] == "transcribe"
    assert body["stage"] in {"queued", "decoding", "separating", "detecting", "transcribing"}
    assert body["filename"] == "song.lrc"


def test_the_romaji_toggle_reaches_the_job(client: TestClient) -> None:
    off = client.post(
        "/api/jobs", files={"audio": AUDIO}, data={"language": "ja", "romaji": "false"}
    )
    assert off.status_code == 202
    assert api.engine.get(off.json()["id"]).with_romaji is False

    # Absent is the recorded behaviour every older client has: twins are on.
    default = client.post("/api/jobs", files={"audio": AUDIO}, data={"language": "ja"})
    assert api.engine.get(default.json()["id"]).with_romaji is True


def test_a_romaji_value_that_is_not_a_boolean_is_a_422(client: TestClient) -> None:
    response = client.post(
        "/api/jobs", files={"audio": AUDIO}, data={"language": "ja", "romaji": "maybe"}
    )
    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["type"] == "bool_parsing"
    assert detail["loc"] == ["body", "romaji"]


def test_lyrics_upload_switches_to_align(client: TestClient) -> None:
    response = client.post(
        "/api/jobs", files={"audio": AUDIO, "lyrics": LYRICS}, data={"language": "auto"}
    )
    assert response.status_code == 202
    assert response.json()["mode"] == "align"


def test_non_audio_extension_is_rejected(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"audio": ("notes.docx", b"x", "application/msword")})
    assert response.status_code == 400
    assert "audio format" in response.json()["detail"]


def test_bad_language_is_rejected(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"audio": AUDIO}, data={"language": "fr"})
    assert response.status_code == 400


def test_bad_lyric_extension_is_rejected_and_staging_removed(client: TestClient) -> None:
    response = client.post(
        "/api/jobs", files={"audio": AUDIO, "lyrics": ("words.pdf", b"x", "application/pdf")}
    )
    assert response.status_code == 400
    assert "must be .lrc, .txt or .srt" in response.json()["detail"]
    # The audio part saved before the lyric part was refused; it must not stay.
    assert not list((api.WORKDIR / "uploads").rglob("*"))


def test_an_oversized_lyric_part_takes_the_saved_audio_with_it(
    client: TestClient, monkeypatch
) -> None:
    """The 413 names the part that tripped the cap, and the earlier part goes too."""
    monkeypatch.setattr(api, "MAX_UPLOAD", 1000)

    response = client.post(
        "/api/jobs",
        files={
            "audio": ("song.mp3", b"ID3", "audio/mpeg"),
            "lyrics": ("words.txt", b"x" * 5000, "text/plain"),
        },
    )

    assert response.status_code == 413
    assert "words.txt is over 0 MB" in response.json()["detail"]
    assert not list((api.WORKDIR / "uploads").rglob("*")), "the audio stayed on disk"


def test_undecodable_audio_is_rejected(client: TestClient, monkeypatch) -> None:
    def boom(_: object) -> None:
        raise api.audio.DecodeError("ffprobe could not read it")

    monkeypatch.setattr(api.audio, "probe", boom)
    response = client.post("/api/jobs", files={"audio": AUDIO})
    assert response.status_code == 400
    assert "ffprobe" in response.json()["detail"]


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/api/jobs/nope").status_code == 404


def test_edits_round_trip_to_lrc_bytes(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って"), Line(1.0, "matte")])

    response = client.put(
        f"/api/jobs/{job_id}/rows",
        json={"rows": [{"start": 2.5, "text": " matte "}, {"start": 1.25, "text": "待って"}]},
    )
    assert response.status_code == 200
    assert response.json()["rows"] == [
        {"start": 1.25, "text": "待って"},
        {"start": 2.5, "text": "matte"},
    ]

    body = client.get(f"/api/jobs/{job_id}/lrc").text
    assert body == "[00:01.25]待って\n[00:02.50]matte"
    assert not body.endswith("\n")


def test_a_loose_row_keeps_its_mark_through_an_edit(client: TestClient) -> None:
    """The page sends the flag back; the server must not drop or re-slot it."""
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って")])

    response = client.put(
        f"/api/jobs/{job_id}/rows",
        json={
            "rows": [
                {"start": 2.5, "text": "matte", "loose": True},
                {"start": 1.25, "text": "待って"},
            ]
        },
    )
    assert response.status_code == 200
    # Sorted by start, so `matte` moved from input index 0 to output index 1 and the
    # mark had to follow it.
    assert response.json()["rows"] == [
        {"start": 1.25, "text": "待って"},
        {"start": 2.5, "text": "matte", "loose": True},
    ]


def test_an_edit_to_a_running_job_is_a_409(client: TestClient) -> None:
    """A job mid-pipeline has no sheet yet, and taking an edit would lose it."""
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    job = api.engine.get(job_id)
    assert job is not None
    job.stage = jobs.Stage.TRANSCRIBING

    response = client.put(
        f"/api/jobs/{job_id}/rows", json={"rows": [{"start": 1.0, "text": "a"}]}
    )
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "this job is still transcribing; try again when it is done"
    )
    assert job.rows == []


def test_an_edit_while_building_names_the_sheet(client: TestClient) -> None:
    """`building` is the window that matters: the worker assigns rows right after
    publishing the stage, so an edit taken here would be overwritten unseen."""
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    job = api.engine.get(job_id)
    assert job is not None
    job.stage = jobs.Stage.BUILDING

    response = client.put(
        f"/api/jobs/{job_id}/rows", json={"rows": [{"start": 1.0, "text": "a"}]}
    )
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "the sheet is still being built; try again when the job is done"
    )
    assert job.rows == []


def test_empty_row_set_is_a_400(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って")])
    response = client.put(f"/api/jobs/{job_id}/rows", json={"rows": [{"start": 1.0, "text": "   "}]})
    assert response.status_code == 400


def test_download_names_the_file_after_the_song(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って")])
    response = client.get(f"/api/jobs/{job_id}/download")
    assert response.status_code == 200
    assert "song.lrc" in response.headers["content-disposition"]
    assert response.content == b"[00:01.00]\xe5\xbe\x85\xe3\x81\xa3\xe3\x81\xa6"


# -- the romaji mode's upload shape --------------------------------------


def test_a_lyric_file_alone_is_the_romaji_mode(client: TestClient) -> None:
    response = client.post(
        "/api/jobs",
        files={"lyrics": ("song.lrc", "[00:01.00]待って".encode(), "text/plain")},
        data={"mode": "romaji"},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["mode"] == "romaji"
    assert body["plays_audio"] is False
    assert body["filename"] == "song.lrc"


def test_a_lyric_file_without_a_mode_is_still_read_as_romaji(client: TestClient) -> None:
    """Older callers send no `mode`; a lyric file with no song can only mean this."""
    response = client.post(
        "/api/jobs", files={"lyrics": ("song.lrc", "[00:01.00]待って".encode(), "text/plain")}
    )
    assert response.status_code == 202
    assert response.json()["mode"] == "romaji"


def test_romaji_mode_without_a_lyric_file_is_a_400(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"audio": AUDIO}, data={"mode": "romaji"})
    assert response.status_code == 400
    assert "lyric file" in response.json()["detail"]


def test_no_file_at_all_is_a_400(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"mode": "romaji"})
    assert response.status_code == 400


def test_a_bad_mode_is_a_400(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"audio": AUDIO}, data={"mode": "karaoke"})
    assert response.status_code == 400


def test_romaji_mode_has_no_audio_route(client: TestClient) -> None:
    """Its job carries no `source`, so the streaming route must 404 rather than
    hand `None` to ffprobe."""
    job_id = client.post(
        "/api/jobs",
        files={"lyrics": ("song.lrc", "[00:01.00]待って".encode(), "text/plain")},
        data={"mode": "romaji"},
    ).json()["id"]
    response = client.get(f"/api/jobs/{job_id}/audio")
    assert response.status_code == 404
    assert "no audio" in response.json()["detail"]


def test_romaji_mode_downloads_under_the_lyric_files_name(client: TestClient) -> None:
    job_id = client.post(
        "/api/jobs",
        files={"lyrics": ("Cat and Lily.lrc", "[00:01.00]待って".encode(), "text/plain")},
        data={"mode": "romaji"},
    ).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って"), Line(1.0, "matte")])

    response = client.get(f"/api/jobs/{job_id}/download")
    assert response.status_code == 200
    # FastAPI percent-encodes a filename with spaces into `filename*=utf-8''`.
    assert "Cat%20and%20Lily.lrc" in response.headers["content-disposition"]


# ── Delete: free the bytes an upload owns ──────────────────────────────────────
# The page clears a finished sheet with this, and before it existed the ~30 MB an
# upload keeps (the song plus its preview transcode) outlived the sheet until a
# restart. The directory is named by an id of its own, so deleting by joining the
# job id onto `uploads/` would remove nothing at all — that is what these pin.


def _staging_of(job_id: str) -> Path:
    job = api.engine.get(job_id)
    assert job is not None
    return Path(job.source or job.lyrics_path).parent


def test_delete_forgets_the_job(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]

    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert api.engine.get(job_id) is None
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_delete_removes_the_upload_directory(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO, "lyrics": LYRICS}).json()["id"]
    staging = _staging_of(job_id)
    assert staging.is_dir()

    client.delete(f"/api/jobs/{job_id}")

    # The whole directory, not just the song: the preview transcode is written
    # beside it, and both are worthless once the sheet is gone.
    assert not staging.exists()


def test_delete_removes_the_export(client: TestClient) -> None:
    job_id = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    _finish(api.engine, job_id, [Line(1.0, "待って")])
    export = api.WORKDIR / "exports" / f"{job_id}.lrc"
    client.get(f"/api/jobs/{job_id}/download")
    assert export.is_file()

    client.delete(f"/api/jobs/{job_id}")

    assert not export.exists()


def test_delete_drops_a_queued_job_from_the_queue(tmp_path) -> None:
    """Otherwise the worker pops an id that is no longer in the table.

    Built without `submit`, which starts the worker thread: going through the HTTP
    route would race the worker to the queue and the assertion would only pass on a
    slow machine, which is the same as not testing it.
    """
    engine = jobs.Engine(tmp_path / "work")
    job = jobs.Job()
    engine._jobs[job.id] = job
    engine._queue.append(job.id)

    assert engine.remove(job.id) is True

    assert job.id not in engine._queue
    assert engine.get(job.id) is None


def test_delete_an_unknown_job_is_404(client: TestClient) -> None:
    response = client.delete("/api/jobs/nosuchjob")

    assert response.status_code == 404
    assert response.json() == {"detail": "unknown job"}


def test_delete_leaves_a_sibling_job_alone(client: TestClient) -> None:
    keep = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    drop = client.post("/api/jobs", files={"audio": AUDIO}).json()["id"]
    kept_staging = _staging_of(keep)

    client.delete(f"/api/jobs/{drop}")

    assert api.engine.get(keep) is not None
    assert kept_staging.is_dir()


def test_delete_never_removes_a_directory_outside_uploads(client: TestClient) -> None:
    """A `Job` pointed at a checkout must lose the file, not the checkout.

    The staging branch is `rmtree` on `path.parent`, which is only safe because it
    is guarded on that parent being exactly `workdir/uploads`.
    """
    outside = api.WORKDIR / "somewhere"
    outside.mkdir(parents=True)
    song = outside / "song.mp3"
    song.write_bytes(b"ID3")
    job = jobs.Job(source=song, title="somewhere")
    api.engine.submit(job)
    job.stage = jobs.Stage.DONE

    client.delete(f"/api/jobs/{job.id}")

    assert not song.exists()
    assert outside.is_dir()


def test_a_running_job_deleted_mid_run_does_not_kill_the_worker(tmp_path) -> None:
    """The bug this pins is not the deleted job, it is the one queued behind it.

    Clearing a running sheet deletes its staging directory, so the decode in flight
    fails. `_run_forever` then called `self._fail(self._jobs[job_id], ...)` — an
    index into a table the delete had already emptied. That KeyError is raised
    inside the worker thread, so it is not a failed job: the thread dies and any
    job still queued sits there until some later submit happens to respawn it.
    The worker must hold its own reference instead.
    """
    engine = jobs.Engine(tmp_path / "work")
    started = threading.Event()
    release = threading.Event()
    doomed_id = ""

    def process(job: jobs.Job) -> None:
        if job.id == doomed_id:
            started.set()
            release.wait(5.0)
            # What a decode does once its upload directory is gone.
            raise jobs.JobError("could not decode audio.mp3")
        job.stage = jobs.Stage.DONE

    engine._process = process  # type: ignore[method-assign]
    doomed = engine.submit(jobs.Job())
    doomed_id = doomed.id
    assert started.wait(5.0)

    # Queued behind it — this is the job that used to be stranded.
    after = engine.submit(jobs.Job())
    assert engine.remove(doomed.id) is True
    release.set()

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and after.stage is jobs.Stage.QUEUED:
        time.sleep(0.02)
    assert after.stage is jobs.Stage.DONE
