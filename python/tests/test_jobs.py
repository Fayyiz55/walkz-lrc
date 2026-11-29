"""Engine behaviour: stage sequencing, failure messages, caching, output.

GPU stages are stubbed. What matters here is that failures surface as messages
rather than tracebacks, an empty result never becomes a file, the vocal stem is
reused between runs, and the cache stays under its cap.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stt2lrc import jobs, transcribe
from stt2lrc.lrc import Line
from stt2lrc.transcribe import Transcript, Word

SONG = b"ID3" + b"\0" * 4096


@pytest.fixture()
def engine(tmp_path, monkeypatch) -> jobs.Engine:
    monkeypatch.setattr(jobs.audio, "probe", lambda _: jobs.audio.AudioInfo(120.0, 44100, 2, "mp3", False))
    monkeypatch.setattr(jobs.audio, "decode", lambda source, target: _touch(target))

    def _separate(source: Path, workdir: Path) -> Path:
        return _touch(Path(workdir).parent / "vocals.wav")

    monkeypatch.setattr(jobs.transcribe, "separate", _separate)
    monkeypatch.setattr(jobs.transcribe, "detect_language", lambda _: ("ja", 0.99))
    return jobs.Engine(tmp_path / "work")


def _touch(path: Path, size: int = 4096) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def _song(tmp_path: Path, name: str = "song.mp3") -> Path:
    return _touch(tmp_path / name, 512)


def _message(engine: jobs.Engine, job: jobs.Job) -> str:
    engine.submit(job)
    done = engine.wait(job.id)
    assert done.stage is jobs.Stage.FAILED
    return done.error


def test_transcribe_builds_romaji_twins(engine, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        # 0.1 s apart, so the two words stay on one line.
        lambda *_, **__: Transcript(
            [Word(text, 1.0 + index * 0.1, 1.1 + index * 0.1) for index, text in enumerate(
                "待って わかってよ".split()
            )],
            "ja",
            0.99,
        ),
    )
    job = engine.submit(jobs.Job(source=_song(tmp_path), language="ja"))
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    assert [row.text for row in done.rows] == ["待ってわかってよ", "matte wakatte yo"]
    assert done.rows[0].time == done.rows[1].time
    assert done.output.endswith(done.rows[-1].text)
    assert not done.output.endswith("\n")


def test_a_transcription_can_leave_the_romaji_out(engine, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript(
            [Word(text, 1.0 + index * 0.1, 1.1 + index * 0.1) for index, text in enumerate(
                "待って わかってよ".split()
            )],
            "ja",
            0.99,
        ),
    )
    job = engine.submit(
        jobs.Job(source=_song(tmp_path), language="ja", with_romaji=False)
    )
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    assert [row.text for row in done.rows] == ["待ってわかってよ"]


def test_english_lines_are_emitted_once(engine, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript(
            [Word("Boys", 1.0, 1.4), Word("be", 1.4, 1.6), Word("ambitious", 1.6, 2.4)],
            "en",
            0.99,
        ),
    )
    job = engine.submit(jobs.Job(source=_song(tmp_path), language="en"))
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    assert [row.text for row in done.rows] == ["Boys be ambitious"]


def test_no_vocals_is_a_message_not_a_traceback(engine, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        jobs.transcribe, "transcribe", lambda *_, **__: Transcript([], "ja", 0.99)
    )
    message = _message(engine, jobs.Job(source=_song(tmp_path), language="ja"))

    assert "no vocals" in message
    assert engine.get(next(iter(engine._jobs))).output == ""


def test_low_confidence_language_is_reported(engine, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(jobs.transcribe, "detect_language", lambda _: ("en", 0.4))
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript([Word("待って", 1.0, 1.5)], "ja", 0.9),
    )
    job = engine.submit(jobs.Job(source=_song(tmp_path)))
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    assert any("used ja" in warning for warning in done.warnings)


def test_the_vocal_stem_is_reused(engine, tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        jobs.transcribe,
        "separate",
        lambda source, workdir: (calls.append(1), _touch(Path(workdir).parent / "vocals.wav"))[1],
    )
    monkeypatch.setattr(
        jobs.transcribe, "transcribe", lambda *_, **__: Transcript([Word("待って", 1.0, 1.5)], "ja", 0.9)
    )

    for _ in range(2):
        job = engine.submit(jobs.Job(source=_song(tmp_path), language="ja"))
        engine.wait(job.id)

    assert len(calls) == 1
    assert any(job.note for job in engine._jobs.values())


def test_cache_is_pruned_to_its_cap(engine, tmp_path, monkeypatch) -> None:
    engine.cache_cap = 5000
    monkeypatch.setattr(
        jobs.transcribe, "transcribe", lambda *_, **__: Transcript([Word("待って", 1.0, 1.5)], "ja", 0.9)
    )
    for index in range(3):
        job = engine.submit(jobs.Job(source=_song(tmp_path, f"a{index}.mp3"), language="ja"))
        engine.wait(job.id)

    total = sum(path.stat().st_size for path in engine.cache_dir.rglob("*.wav"))
    assert total <= engine.cache_cap + 4096


def test_align_keeps_the_supplied_text(engine, tmp_path, monkeypatch) -> None:
    lyrics = _touch(tmp_path / "words.txt", 0)
    lyrics.write_text("待って わかってよ\n僕の歌を\n", encoding="utf-8")
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript(
            [Word(text, 1.0 + index * 0.3, 1.3 + index * 0.3) for index, text in enumerate(
                "matte wakatte yo boku no uta o".split()
            )],
            "ja",
            0.99,
        ),
    )
    job = engine.submit(
        jobs.Job(source=_song(tmp_path), mode=jobs.Mode.ALIGN, lyrics_path=lyrics, language="ja")
    )
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    assert [row.text for row in done.rows if not row.text.isascii()] == ["待って わかってよ", "僕の歌を"]


def test_align_keeps_a_supplied_twin_when_romaji_is_off(engine, tmp_path, monkeypatch) -> None:
    lyrics = _touch(tmp_path / "words.txt", 0)
    lyrics.write_text("待って わかってよ\nmatte wakatte yo\n", encoding="utf-8")
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript(
            [Word(text, 1.0 + index * 0.3, 1.3 + index * 0.3) for index, text in enumerate(
                "matte wakatte yo".split()
            )],
            "ja",
            0.99,
        ),
    )
    job = engine.submit(
        jobs.Job(
            source=_song(tmp_path),
            mode=jobs.Mode.ALIGN,
            lyrics_path=lyrics,
            language="ja",
            with_romaji=False,
        )
    )
    done = engine.wait(job.id)

    assert done.stage is jobs.Stage.DONE
    # The user's own twin is their text; only the one we would generate is optional.
    assert [row.text for row in done.rows][-1] == "matte wakatte yo"


def test_a_wrong_lyric_file_is_a_message(engine, tmp_path, monkeypatch) -> None:
    lyrics = _touch(tmp_path / "words.txt", 0)
    lyrics.write_text("まったく別の歌詞\n", encoding="utf-8")
    monkeypatch.setattr(
        jobs.transcribe,
        "transcribe",
        lambda *_, **__: Transcript([Word("completely", 1.0, 2.0)], "en", 0.9),
    )
    job = jobs.Job(source=_song(tmp_path), mode=jobs.Mode.ALIGN, lyrics_path=lyrics, language="en")
    message = _message(engine, job)

    assert "could be located" in message


def _done_job(engine: jobs.Engine, tmp_path: Path, rows: list[Line]) -> jobs.Job:
    """A job whose rows are final — the only kind `set_rows` accepts now."""
    job = jobs.Job(source=_song(tmp_path), language="ja")
    job.rows = rows
    job.output = jobs.compose(rows)
    job.stage = jobs.Stage.DONE
    engine._jobs[job.id] = job
    return job


def test_set_rows_sorts_strips_and_recomposes(engine, tmp_path) -> None:
    job = _done_job(engine, tmp_path, [Line(1.0, "a")])

    engine.set_rows(job.id, [Line(5.0, "  b  "), Line(1.0, "a")])
    assert job.output == "[00:01.00]a\n[00:05.00]b"


def test_set_rows_keeps_one_row_to_one_timed_line(engine, tmp_path) -> None:
    """A newline in a row would become a second, untimed line in the export."""
    job = _done_job(engine, tmp_path, [Line(1.0, "a")])

    engine.set_rows(job.id, [Line(1.0, "line1\nline2")])

    assert job.output == "[00:01.00]line1 line2"
    assert "\n" not in job.rows[0].text


def test_set_rows_moves_the_loose_mark_with_its_row(engine, tmp_path) -> None:
    """The mark names a line, not a slot: a re-sort must carry it along."""
    job = _done_job(engine, tmp_path, [Line(1.0, "a")])

    # Input order is b, a; `b` (input index 0) is the loose one. After the sort it
    # lands second, so the mark has to become {1} rather than stay {0}.
    engine.set_rows(job.id, [Line(5.0, "b"), Line(1.0, "a")], loose={0})
    assert [row.text for row in job.rows] == ["a", "b"]
    assert job.loose == {1}, "`b` was loose and it moved to index 1"


def test_set_rows_rejects_an_empty_result(engine, tmp_path) -> None:
    job = _done_job(engine, tmp_path, [Line(1.0, "a")])

    with pytest.raises(jobs.JobError, match="nothing left"):
        engine.set_rows(job.id, [Line(1.0, "  ")])


def test_set_rows_refuses_a_job_that_is_still_building(engine, tmp_path) -> None:
    """The worker owns the sheet until it is done, so the edit must not land."""
    job = jobs.Job(source=_song(tmp_path), language="ja")
    job.stage = jobs.Stage.BUILDING
    engine._jobs[job.id] = job

    with pytest.raises(jobs.JobLocked, match="still being built"):
        engine.set_rows(job.id, [Line(1.0, "a")])
    assert job.rows == [], "nothing was taken"


def test_set_rows_refuses_a_failed_job(engine) -> None:
    job = jobs.Job()
    job.stage = jobs.Stage.FAILED
    engine._jobs[job.id] = job

    with pytest.raises(jobs.JobLocked, match="this job failed"):
        engine.set_rows(job.id, [Line(1.0, "a")])


def test_export_name_prefers_the_title(engine, tmp_path) -> None:
    job = engine.submit(jobs.Job(source=_song(tmp_path), title="Tale of the Lily"))
    assert job.export_name == "Tale of the Lily.lrc"

    untitled = jobs.Job(source=Path("/music/some song.m4a"))
    assert untitled.export_name == "some song.lrc"
