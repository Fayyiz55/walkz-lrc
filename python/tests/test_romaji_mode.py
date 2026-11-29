"""Adding romaji to a sheet that already has timestamps.

This mode is pure text: no song, no Demucs, no Whisper. What matters is that it
never invents or moves a timestamp, never touches an English line, keeps romaji
the user already wrote, and is idempotent — running it twice must not double the
twins or rewrite them.
"""

from __future__ import annotations

import pytest

from stt2lrc import jobs, lrc, romaji
from stt2lrc.lrc import Line


def _write(tmp_path, text: str):
    path = tmp_path / "song.lrc"
    path.write_bytes(text.encode("utf-8"))
    return path


def _run(tmp_path, text: str, **kwargs) -> jobs.Job:
    engine = jobs.Engine(tmp_path / "work")
    job = engine.submit(
        jobs.Job(mode=jobs.Mode.ROMAJI, lyrics_path=_write(tmp_path, text), title="song", **kwargs)
    )
    done = engine.wait(job.id, timeout=30)
    assert done.stage is jobs.Stage.DONE, done.error
    return done


# -- fill() itself --------------------------------------------------------


def test_a_japanese_line_gets_one_twin_at_the_same_time() -> None:
    out = romaji.fill([("待って", 1.0), ("わかってよ", 2.5)])

    assert out == [("待って", 1.0), ("matte", 1.0), ("わかってよ", 2.5), ("wakatte yo", 2.5)]


def test_an_english_line_is_left_alone() -> None:
    out = romaji.fill([("Boys back in town", 1.0), ("待って", 2.0)])

    assert out == [("Boys back in town", 1.0), ("待って", 2.0), ("matte", 2.0)]


def test_romaji_already_in_the_file_is_kept_as_written() -> None:
    """The file may spell a reading its own way; a second opinion is not wanted."""
    out = romaji.fill([("波の狭間で", 1.0), ("nami no hazama de", 1.0)])

    assert out == [("波の狭間で", 1.0), ("nami no hazama de", 1.0)]


def test_replace_rewrites_an_existing_twin() -> None:
    rows = [("波の狭間で", 1.0), ("nami no hazama de", 1.0)]
    out = romaji.fill(rows, replace=True)

    assert out[0] == rows[0]
    assert out[1][0] == romaji.to_romaji("波の狭間で")
    assert len(out) == 2


def test_running_it_twice_changes_nothing() -> None:
    once = romaji.fill([("待って", 1.0), ("Boys", 2.0), ("僕の歌", 3.0)])
    twice = romaji.fill(once)

    assert twice == once


def test_a_second_japanese_line_is_a_lyric_not_a_twin() -> None:
    """Two Japanese lines can share a timestamp; neither is the other's romaji."""
    out = romaji.fill([("待って", 1.0), ("わかってよ", 1.0)])

    assert out == [
        ("待って", 1.0), ("matte", 1.0),
        ("わかってよ", 1.0), ("wakatte yo", 1.0),
    ]


def test_a_twin_at_a_different_time_is_not_attached() -> None:
    """Matching text at the wrong timestamp is a coincidence, not a pair."""
    out = romaji.fill([("待って", 1.0), ("matte", 9.0)])

    assert out == [("待って", 1.0), ("matte", 1.0), ("matte", 9.0)]


# -- the job -------------------------------------------------------------


def test_the_job_keeps_every_timestamp_and_adds_twins(tmp_path) -> None:
    job = _run(tmp_path, "[00:01.00]待って\n[00:03.50]Boys back\n[00:07.00]僕の歌を笑わないで\n")

    assert [(row.time, row.text) for row in job.rows] == [
        (1.0, "待って"), (1.0, "matte"),
        (3.5, "Boys back"),
        (7.0, "僕の歌を笑わないで"), (7.0, romaji.to_romaji("僕の歌を笑わないで")),
    ]


def test_the_output_is_library_formatted(tmp_path) -> None:
    job = _run(tmp_path, "[00:01.0]待って\n")

    assert job.output == "[00:01.00]待って\n[00:01.00]matte"
    assert not job.output.endswith("\n")
    assert job.export_name == "song.lrc"


def test_a_file_with_no_timestamps_is_refused_with_a_pointer(tmp_path) -> None:
    engine = jobs.Engine(tmp_path / "work")
    path = tmp_path / "plain.txt"
    path.write_bytes("待って\nわかってよ\n".encode("utf-8"))
    job = engine.submit(jobs.Job(mode=jobs.Mode.ROMAJI, lyrics_path=path, title="plain"))
    done = engine.wait(job.id, timeout=30)

    assert done.stage is jobs.Stage.FAILED
    assert "Time my lyrics" in done.error


def test_a_file_without_japanese_is_refused(tmp_path) -> None:
    engine = jobs.Engine(tmp_path / "work")
    path = tmp_path / "song.lrc"
    path.write_bytes("[00:01.00]Boys back\n[00:05.00]in town\n".encode("utf-8"))
    job = engine.submit(jobs.Job(mode=jobs.Mode.ROMAJI, lyrics_path=path, title="song"))
    done = engine.wait(job.id, timeout=30)

    assert done.stage is jobs.Stage.FAILED
    assert "no Japanese lines" in done.error


def test_it_says_what_it_did(tmp_path) -> None:
    job = _run(tmp_path, "[00:01.00]待って\n[00:05.00]Boys\n")

    assert job.note == "1 romaji line added to 1 Japanese line"


def test_a_fully_paired_file_says_there_was_nothing_to_do(tmp_path) -> None:
    job = _run(tmp_path, "[00:01.00]待って\n[00:01.00]matte\n")

    assert job.note == "every Japanese line already had romaji — nothing to add"


def test_the_job_says_it_has_no_audio(tmp_path) -> None:
    job = _run(tmp_path, "[00:01.00]待って\n")

    assert job.as_dict()["plays_audio"] is False
    assert jobs.Job(source=tmp_path / "a.mp3").as_dict(with_rows=False)["plays_audio"] is True


def test_the_song_pipeline_is_never_touched(tmp_path, monkeypatch) -> None:
    """No decode, no stem, no GPU: the text mode must not wait for the queue's music."""

    def boom(*args, **kwargs):
        raise AssertionError("the romaji mode must not decode or separate audio")

    monkeypatch.setattr(jobs.audio, "decode", boom)
    monkeypatch.setattr(jobs.transcribe, "separate", boom)

    job = _run(tmp_path, "[00:01.00]待って\n")

    assert job.stage is jobs.Stage.DONE


def test_replace_says_what_it_rewrote(tmp_path) -> None:
    """The line count does not move when a twin is rewritten, so a bare "0 added"
    described a run that had changed every twin."""
    job = _run(
        tmp_path,
        "[00:03.44]何でもないから僕の歌を笑わないで\n"
        "[00:03.44]nandemonai kara boku no uta o warawanai de\n",
        replace_romaji=True,
    )

    assert job.note == "1 rewritten"
    assert job.rows[-1].text == romaji.to_romaji("何でもないから僕の歌を笑わないで")


def test_replace_also_adds_the_twins_that_were_missing(tmp_path) -> None:
    """`replace` is not "leave missing lines alone" — it still fills the gaps."""
    job = _run(
        tmp_path,
        "[00:03.44]何でもないから僕の歌を笑わないで\n"
        "[00:03.44]nandemonai kara boku no uta o warawanai de\n"
        "[00:09.00]僕の歌\n",
        replace_romaji=True,
    )

    assert job.note == "1 romaji line added, 1 rewritten"
    assert [row.text for row in job.rows][-2:] == ["僕の歌", "boku no uta"]


def test_replace_with_nothing_to_do_says_so(tmp_path) -> None:
    """A Japanese line whose twin the generator already agrees with: nothing changes,
    and the note must not claim otherwise."""
    job = _run(tmp_path, "[00:01.00]待って\n[00:01.00]matte\n", replace_romaji=True)

    assert job.note == "no romaji needed changing"
