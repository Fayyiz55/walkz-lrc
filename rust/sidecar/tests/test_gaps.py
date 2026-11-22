"""The gap pass, in the sidecar, where the canonical server actually runs.

`src/stt2lrc/transcribe.py` has the same tests. They are duplicated here on
purpose: ADR-034's consequence is that **two** implementations carry this pass, and
the harness scores whatever server is listening. A test that only guards the Python
copy would stay green while the Rust host — the one on `127.0.0.1:8000` — served
word timings with the stanza still missing.

These use the fakes, so they need no model, no GPU and no stem.
"""

from __future__ import annotations

import pytest

from stt2lrc_sidecar import ops

# `_energy_profile` reports mean absolute int16 amplitude, so these are real units:
# on the reference stem the instrumental sits at 5-9 and the quietest sung second
# is 813.
LOUD, QUIET = 3000.0, 8.0


def _w(text: str, start: float, end: float | None = None) -> ops.Word:
    return ops.Word(text, start, start + 0.2 if end is None else end)


# ── the hole finder ────────────────────────────────────────────────────────


def test_a_loud_span_with_no_words_is_a_hole() -> None:
    """Loud from 0 to 3 s, and the transcript heard only the first 1.5 s of it."""
    energy = [LOUD] * 6 + [QUIET] * 4
    words = [_w("a", 0.0, 1.5)]

    holes = ops.sung_holes(energy, words, step=0.5, minimum=1.0, pad=0.5)

    assert len(holes) == 1
    start, end = holes[0]
    assert start == pytest.approx(1.0)  # 1.5 s unheard, padded back half a second
    assert end == pytest.approx(3.5)    # to the end of the loud run, padded


def test_a_loud_span_with_words_is_not_a_hole() -> None:
    """The ordinary case: the model heard it, so there is nothing to re-run."""
    energy = [LOUD] * 6
    words = [_w("a", 0.0, 2.0), _w("b", 2.0, 4.0), _w("c", 4.0, 6.0)]

    assert ops.sung_holes(energy, words, step=0.5) == []


def test_a_word_running_across_windows_covers_all_of_them() -> None:
    """Coverage is overlap, not "a word starts here"."""
    energy = [LOUD] * 6

    assert ops.sung_holes(energy, [_w("long", 0.5, 5.5)], step=0.5, minimum=1.0) == []


def test_a_quiet_span_is_a_rest_not_a_hole() -> None:
    """An instrumental must not be re-transcribed: there are no words in it."""
    assert ops.sung_holes([QUIET] * 26, [], step=1.0, minimum=1.0) == []


def test_nothing_above_the_audible_floor_is_ever_a_hole() -> None:
    """Dither on a silent track must not read as a stanza, however relatively loud."""
    energy = [2.0] * 5 + [20.0] * 3  # p95 = 20, below the absolute floor

    assert ops.sung_holes(energy, [], step=1.0, minimum=1.0) == []


def test_a_hole_shorter_than_the_floor_is_a_breath() -> None:
    """Two loud seconds with no words between phrases is not a lost stanza."""
    assert ops.sung_holes([LOUD] * 2, [], step=1.0, minimum=3.0) == []


def test_a_hole_is_padded_on_both_sides() -> None:
    """The model needs a run-up, so the slice is larger than the hole."""
    energy = [QUIET] * 10 + [LOUD] * 2 + [QUIET] * 10

    holes = ops.sung_holes(energy, [], step=1.0, minimum=1.5, pad=1.0)

    assert len(holes) == 1
    assert holes[0] == (pytest.approx(9.0), pytest.approx(13.0))


def test_a_hole_at_the_track_edges_is_clamped() -> None:
    """Padding must not ask for audio before 0 s or past the end."""
    energy = [LOUD] * 2 + [QUIET] * 10 + [LOUD] * 2

    holes = ops.sung_holes(energy, [], step=1.0, minimum=1.5, pad=2.0)

    assert len(holes) == 2
    assert holes[0][0] == pytest.approx(0.0)    # was -2.0
    assert holes[-1][1] == pytest.approx(14.0)  # was 16.0


def test_runs_that_padding_joins_come_back_as_one() -> None:
    """Two phrases split by a breath are one repair, not two overlapping slices."""
    energy = [LOUD] * 2 + [QUIET] * 2 + [LOUD] * 2

    holes = ops.sung_holes(energy, [], step=1.0, minimum=1.5, pad=1.5)

    assert len(holes) == 1
    assert holes[0] == (pytest.approx(0.0), pytest.approx(6.0))


# ── the merge ──────────────────────────────────────────────────────────────


def test_a_gap_fill_replaces_the_hole_and_keeps_the_rest() -> None:
    original = [_w("a", 1.0), _w("b", 2.0), _w("c", 30.0), _w("d", 31.0)]
    recovered = [_w("x", 12.0), _w("y", 13.0)]

    merged = ops.merge_words(original, recovered, spans=[(10.0, 20.0)])

    assert [w.text for w in merged] == ["a", "b", "x", "y", "c", "d"]


def test_a_gap_fill_never_duplicates_a_word_already_heard() -> None:
    """Whisper's slice carries a little context; the overlap must not double up."""
    original = [_w("a", 9.0), _w("b", 11.0), _w("c", 31.0)]
    recovered = [_w("b", 11.0), _w("x", 13.0)]

    merged = ops.merge_words(original, recovered, spans=[(10.0, 20.0)])

    assert [w.text for w in merged] == ["a", "b", "x", "c"]


def test_a_gap_fill_keeps_the_result_ordered() -> None:
    original = [_w("a", 1.0), _w("z", 40.0)]
    recovered = [_w("y", 13.0), _w("x", 12.0)]

    merged = ops.merge_words(original, recovered, spans=[(10.0, 20.0)])

    starts = [w.start for w in merged]
    assert starts == sorted(starts)


# ── the whole pass ─────────────────────────────────────────────────────────


def test_no_holes_means_no_second_pass() -> None:
    """The whole point is that a good transcript costs exactly one run."""
    calls: list[str] = []

    def fake(stem, *, language, **kwargs):
        calls.append("call")
        return ops.Transcript([_w("a", 1.0)], "ja", 1.0)

    got = ops.transcribe_with_gaps(
        "/tmp/does-not-exist.wav",
        language="ja",
        _words=fake,
        _energy=lambda stem: ([LOUD] * 4, 4.0),
    )

    assert len(calls) == 1
    assert [w.text for w in got.words] == ["a"]


def test_a_dropped_stanza_costs_one_extra_run_and_comes_back() -> None:
    """The regression, with the offset that made it look fixed while it was not."""
    spans: list[tuple[float, float]] = []

    def fake(stem, *, language, **kwargs):
        if "slice" in stem:
            # A slice's transcript starts at 0; the pass must offset it.
            return ops.Transcript([_w("recovered", 0.5)], "ja", 1.0)
        return ops.Transcript([_w("a", 1.0), _w("z", 30.0)], "ja", 1.0)

    def energy(stem):
        return ([LOUD] * 2 + [QUIET] * 8 + [LOUD] * 10 + [QUIET] * 10, 30.0)

    got = ops.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _words=fake,
        _energy=energy,
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
        _on_slice=lambda start, end: spans.append((start, end)),
    )

    assert len(spans) == 1
    start, _end = spans[0]
    assert [w.text for w in got.words] == ["a", "recovered", "z"]
    assert got.words[1].start == pytest.approx(start + 0.5)
    # The language is the first pass's; the repair does not re-detect.
    assert got.language == "ja"


def test_a_failed_slice_does_not_lose_the_transcript() -> None:
    """A repair pass must never be able to make a job worse."""
    def fake(stem, *, language, **kwargs):
        if "slice" in stem:
            raise RuntimeError("ffmpeg died")
        return ops.Transcript([_w("a", 1.0)], "ja", 1.0)

    got = ops.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _words=fake,
        _energy=lambda stem: ([LOUD] * 10, 10.0),
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
    )

    assert [w.text for w in got.words] == ["a"]


def test_an_unreadable_stem_does_not_lose_the_transcript() -> None:
    def fake(stem, *, language, **kwargs):
        return ops.Transcript([_w("a", 1.0)], "ja", 1.0)

    def energy(stem):
        raise FileNotFoundError("not a wav")

    got = ops.transcribe_with_gaps(
        "/tmp/song.wav", language="ja", _words=fake, _energy=energy
    )

    assert [w.text for w in got.words] == ["a"]
