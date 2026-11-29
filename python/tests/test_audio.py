"""The player stream.

The failing upload was ALAC inside `.m4a`. The pipeline decodes it fine, so every
stage worked and the lyrics aligned — but Chromium cannot decode ALAC, so the
`<audio>` element sat at `0:00 / 0:00` while the table below it was correct. The
UI now streams `/api/jobs/<id>/audio`, which must hand the browser something it
can actually play.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stt2lrc import api, audio


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


@pytest.fixture
def tone(tmp_path: Path) -> Path:
    wav = tmp_path / "tone.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-ac", "2", str(wav))
    return wav


@pytest.fixture
def alac(tmp_path: Path, tone: Path) -> Path:
    """ALAC inside .m4a — the exact shape that broke the player."""
    target = tmp_path / "song.m4a"
    _ffmpeg("-i", str(tone), "-c:a", "alac", str(target))
    return target


def test_alac_is_not_mistaken_for_a_playable_m4a(alac: Path) -> None:
    """The suffix said m4a; the codec is what matters."""
    assert audio.probe(alac).codec == "alac"
    assert "alac" not in audio.PLAYABLE_CODECS


def test_alac_gets_a_playable_transcode(alac: Path, tmp_path: Path) -> None:
    target = audio.preview(alac, tmp_path / "preview.mp3")

    assert target == tmp_path / "preview.mp3"
    assert target.stat().st_size > 1024
    assert audio.probe(target).codec == "mp3"


def test_a_native_mp3_is_passed_through_untouched(tone: Path, tmp_path: Path) -> None:
    """No re-encode: the common case must not cost a transcode."""
    source = tmp_path / "song.mp3"
    _ffmpeg("-i", str(tone), "-c:a", "libmp3lame", str(source))

    assert audio.preview(source, tmp_path / "preview.mp3") == source
    assert not (tmp_path / "preview.mp3").exists()


def test_a_wav_is_passed_through_untouched(tone: Path, tmp_path: Path) -> None:
    assert audio.preview(tone, tmp_path / "preview.mp3") == tone


def test_the_transcode_keeps_the_whole_song(tone: Path, tmp_path: Path) -> None:
    """A truncated preview would leave the player unable to seek past the cut."""
    alac = tmp_path / "song.m4a"
    _ffmpeg("-i", str(tone), "-c:a", "alac", str(alac))

    target = audio.preview(alac, tmp_path / "preview.mp3")

    assert audio.probe(target).duration == pytest.approx(3.0, abs=0.2)


def test_the_audio_route_serves_mpeg_for_an_alac_upload(
    alac: Path, tmp_path: Path, monkeypatch
) -> None:
    staging = tmp_path / "uploads" / "abc"
    staging.mkdir(parents=True)
    source = staging / "audio.m4a"
    source.write_bytes(alac.read_bytes())

    job = api.jobs.Job(source=source)
    monkeypatch.setattr(api.engine, "get", lambda job_id: job if job_id == job.id else None)

    with TestClient(api.app) as client:
        response = client.get(f"/api/jobs/{job.id}/audio")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert len(response.content) > 1024


def test_the_audio_route_supports_range_requests(
    alac: Path, tmp_path: Path, monkeypatch
) -> None:
    """An `<audio>` element seeks with byte ranges; without 206, scrubbing stalls."""
    staging = tmp_path / "uploads" / "def"
    staging.mkdir(parents=True)
    source = staging / "audio.m4a"
    source.write_bytes(alac.read_bytes())

    job = api.jobs.Job(source=source)
    monkeypatch.setattr(api.engine, "get", lambda job_id: job if job_id == job.id else None)

    with TestClient(api.app) as client:
        response = client.get(
            f"/api/jobs/{job.id}/audio", headers={"range": "bytes=0-99"}
        )

    assert response.status_code == 206
    assert len(response.content) == 100


def test_the_audio_route_404s_for_an_unknown_job() -> None:
    with TestClient(api.app) as client:
        assert client.get("/api/jobs/deadbeef0000/audio").status_code == 404


def test_the_player_streams_the_server_not_the_local_object_url() -> None:
    """A local `URL.createObjectURL(upload)` cannot help when the browser can't decode it."""
    page = api.index().body.decode("utf-8")
    # The assignment moved into `attachAudio` when the two tabs started sharing one
    # player, so the check covers the whole page rather than one function.
    assert "/api/jobs/${job.id}/audio" in page
    assert "createObjectURL" not in page
