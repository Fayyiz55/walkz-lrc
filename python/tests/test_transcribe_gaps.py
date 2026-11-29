"""A stanza Whisper dropped must be transcribed again, not interpolated.

The aligner is only as good as its word timings, and Whisper's recall is not
uniform: on `samples/m2-ja/1-06 Tale of the Deep-sea Lily` it emitted **nothing**
between 158.4 s and 181.9 s, while the vocal stem is plainly singing at 174-176.5,
178-178.5 and 182-184.5. Four lyrics live in that hole. Three were interpolated
between the neighbouring anchors, and the fourth (`もっと縋ってよ`) anchored on a
coincidental `そっと`/`もっと` match at 181.9 s — 7.8 s late.

The fix is not in the aligner. It is to look for holes in the transcript where the
stem is loud, transcribe *those ranges again*, and keep the words that come back.
Re-running Whisper on the 168-186 s slice recovers the stanza on the first try.

These tests use a fake transcriber, so they need no model and no GPU: the claim is
about the hole-finding and the merging, which is all this module adds.
"""

from __future__ import annotations

import pytest

from stt2lrc import transcribe

# ── the hole finder ────────────────────────────────────────────────────────

# `_energy_profile` reports mean absolute int16 amplitude, so these are real units:
# on the reference stem the instrumental sits at 5-9 and the quietest sung second
# is 813. Tests use the same units so the floors mean the same thing here as there.
LOUD, QUIET = 3000.0, 8.0


def _w(text: str, start: float, end: float | None = None) -> transcribe.Word:
    return transcribe.Word(text, start, start + 0.2 if end is None else end)


def test_a_loud_span_with_no_words_is_a_hole() -> None:
    """Loud from 0 to 3 s, and the transcript heard only the first 1.5 s of it."""
    energy = [LOUD] * 6 + [QUIET] * 4
    words = [_w("a", 0.0, 1.5)]

    holes = transcribe.sung_holes(energy, words, step=0.5, minimum=1.0, pad=0.5)

    assert len(holes) == 1
    start, end = holes[0]
    assert start == pytest.approx(1.0)  # 1.5 s unheard, padded back half a second
    assert end == pytest.approx(3.5)    # to the end of the loud run, padded


def test_a_loud_span_with_words_is_not_a_hole() -> None:
    """The ordinary case: the model heard it, so there is nothing to re-run."""
    energy = [LOUD] * 6
    words = [_w("a", 0.0, 2.0), _w("b", 2.0, 4.0), _w("c", 4.0, 6.0)]

    assert transcribe.sung_holes(energy, words, step=0.5) == []


def test_a_word_running_across_windows_covers_all_of_them() -> None:
    """Coverage is overlap, not "a word starts here"."""
    energy = [LOUD] * 6
    words = [_w("long", 0.5, 5.5)]

    assert transcribe.sung_holes(energy, words, step=0.5, minimum=1.0) == []


def test_a_quiet_span_is_a_rest_not_a_hole() -> None:
    """An instrumental must not be re-transcribed: there are no words in it."""
    energy = [QUIET] * 26

    assert transcribe.sung_holes(energy, [], step=1.0, minimum=1.0) == []


def test_nothing_above_the_audible_floor_is_ever_a_hole() -> None:
    """Dither on a silent track must not read as a stanza, however relatively loud."""
    energy = [2.0] * 5 + [20.0] * 3  # p95 = 20, which is below the absolute floor

    assert transcribe.sung_holes(energy, [], step=1.0, minimum=1.0) == []


def test_a_hole_shorter_than_the_floor_is_a_breath() -> None:
    """Two loud seconds with no words between phrases is not a lost stanza."""
    energy = [LOUD] * 2

    assert transcribe.sung_holes(energy, [], step=1.0, minimum=3.0) == []


def test_a_hole_is_padded_on_both_sides() -> None:
    """The model needs a run-up, so the slice is larger than the hole."""
    energy = [QUIET] * 10 + [LOUD] * 2 + [QUIET] * 10

    holes = transcribe.sung_holes(energy, [], step=1.0, minimum=1.5, pad=1.0)

    assert len(holes) == 1
    assert holes[0] == (pytest.approx(9.0), pytest.approx(13.0))


def test_a_hole_at_the_track_edges_is_clamped() -> None:
    """Padding must not ask for audio before 0 s or past the end."""
    energy = [LOUD] * 2 + [QUIET] * 10 + [LOUD] * 2

    holes = transcribe.sung_holes(energy, [], step=1.0, minimum=1.5, pad=2.0)

    assert len(holes) == 2
    assert holes[0][0] == pytest.approx(0.0)    # was -2.0
    assert holes[-1][1] == pytest.approx(14.0)  # was 16.0


def test_runs_that_padding_joins_come_back_as_one() -> None:
    """Two phrases split by a breath are one repair, not two overlapping slices."""
    energy = [LOUD] * 2 + [QUIET] * 2 + [LOUD] * 2

    holes = transcribe.sung_holes(energy, [], step=1.0, minimum=1.5, pad=1.5)

    assert len(holes) == 1
    assert holes[0] == pytest.approx((0.0, 6.0))


# ── the merge ──────────────────────────────────────────────────────────────


def test_a_gap_fill_replaces_the_hole_and_keeps_the_rest() -> None:
    """Recovered words go in the hole; the untouched spans stay as they were."""
    original = [_w("a", 1.0), _w("b", 2.0), _w("c", 30.0), _w("d", 31.0)]
    recovered = [_w("x", 12.0), _w("y", 13.0)]

    merged = transcribe.merge_words(original, recovered, spans=[(10.0, 20.0)])

    assert [w.text for w in merged] == ["a", "b", "x", "y", "c", "d"]
    assert [w.start for w in merged] == [1.0, 2.0, 12.0, 13.0, 30.0, 31.0]


def test_a_gap_fill_never_duplicates_a_word_already_heard() -> None:
    """Whisper's slice carries a little context; the overlap must not double up."""
    original = [_w("a", 9.0), _w("b", 11.0), _w("c", 31.0)]
    recovered = [_w("b", 11.0), _w("x", 13.0)]  # overheard "b" at the slice start

    merged = transcribe.merge_words(original, recovered, spans=[(10.0, 20.0)])

    assert [w.text for w in merged] == ["a", "b", "x", "c"]


def test_a_gap_fill_keeps_the_result_ordered() -> None:
    """Everything downstream assumes a timeline; a merge must not break that."""
    original = [_w("a", 1.0), _w("z", 40.0)]
    recovered = [_w("y", 13.0), _w("x", 12.0)]  # out of order on purpose

    merged = transcribe.merge_words(original, recovered, spans=[(10.0, 20.0)])

    starts = [w.start for w in merged]
    assert starts == sorted(starts)


# ── the whole pass ─────────────────────────────────────────────────────────


def test_no_holes_means_no_second_pass() -> None:
    """The whole point is that a good transcript costs exactly one run."""
    calls: list[str] = []

    def fake_words(stem, *, language, **kwargs):
        calls.append("call")
        return transcribe.Transcript([_w("a", 1.0)], "ja", 1.0)

    got = transcribe.transcribe_with_gaps(
        "/tmp/does-not-exist.wav",
        language="ja",
        _transcript=fake_words,
        _energy=lambda stem: ([LOUD] * 4, 4.0),
    )

    assert len(calls) == 1
    assert [w.text for w in got.words] == ["a"]


def test_a_dropped_stanza_costs_one_extra_run_and_comes_back() -> None:
    """The regression: loud audio, no words, and the re-run finds them."""
    spans: list[tuple[float, float]] = []

    def fake_words(stem, *, language, **kwargs):
        if "slice" in stem:
            # A slice's transcript starts at 0. The pass must offset it or every
            # recovered word lands at the head of the song.
            return transcribe.Transcript([_w("recovered", 0.5)], "ja", 1.0)
        return transcribe.Transcript([_w("a", 1.0), _w("z", 30.0)], "ja", 1.0)

    def fake_energy(stem):
        # 30 s: loud 0-2 (heard), quiet 2-10, loud 10-20 (unheard), quiet after.
        seconds = [LOUD] * 2 + [QUIET] * 8 + [LOUD] * 10 + [QUIET] * 10
        return (seconds, 30.0)

    got = transcribe.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _transcript=fake_words,
        _energy=fake_energy,
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
        _on_slice=lambda start, end: spans.append((start, end)),
    )

    assert len(spans) == 1
    start, _end = spans[0]
    assert [w.text for w in got.words] == ["a", "recovered", "z"]
    # 0.5 s into the slice, plus where the slice began on the song.
    assert got.words[1].start == pytest.approx(start + 0.5)


def test_a_failed_slice_does_not_lose_the_transcript() -> None:
    """A decode error on one slice must degrade to the first-pass result."""

    def fake_words(stem, *, language, **kwargs):
        if "slice" in stem:
            raise RuntimeError("ffmpeg died")
        return transcribe.Transcript([_w("a", 1.0)], "ja", 1.0)

    def fake_energy(stem):
        return ([LOUD] * 10, 10.0)

    got = transcribe.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _transcript=fake_words,
        _energy=fake_energy,
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
    )

    assert [w.text for w in got.words] == ["a"]


# ── credits are not lyrics ─────────────────────────────────────────────────


def _credit(word: str, start: float = 90.0) -> transcribe.Word:
    return transcribe.Word(word, start, start + 0.2)


def test_a_credit_line_split_into_characters_is_recognised() -> None:
    """Whisper splits `作詞・作曲・編曲初音ミク` into single characters and a bullet.

    Measured on `samples/sample3`: the model emitted exactly this at 93.4-99.0 s over
    plainly sung audio. A per-word substring test found nothing, so the phantom row
    survived; the shape of the whole segment is what identifies it.
    """
    words = [_credit(c) for c in "作詞・作曲・編曲"]
    words += [_credit(" 初"), _credit("音"), _credit("ミ"), _credit("ク")]

    assert transcribe.credits_only(words)


def test_an_outro_phrase_is_recognised_at_word_granularity() -> None:
    """The 83.5 s slice answered with this, and it is not a lyric either."""
    words = [_credit("ご"), _credit("視"), _credit("聴"), _credit("ありがとう"), _credit("ございました")]

    assert transcribe.credits_only(words)


def test_a_segment_with_one_real_word_is_kept() -> None:
    """The filter is about a whole segment: a real line mentioning 作曲 stays."""
    words = [_credit("作"), _credit("曲"), _credit("I"), _credit(" love"), _credit(" you")]

    assert not transcribe.credits_only(words)


def test_silence_is_not_a_credit_line() -> None:
    """An empty answer said nothing; the caller decides what that means."""
    assert not transcribe.credits_only([])
    assert not transcribe.credits_only([transcribe.Word("", 1.0, 1.0)])


def test_credits_are_dropped_from_the_finished_transcript() -> None:
    """The model's own credit segment never reaches the `.lrc`."""

    def fake_words(stem, *, language, **kwargs):
        return transcribe.Transcript(
            [
                transcribe.Word("a", 1.0, 1.2, 1.0, 0),
                transcribe.Word("作", 90.0, 90.2, 1.0, 1),
                transcribe.Word("詞", 90.2, 90.4, 1.0, 1),
                transcribe.Word("z", 120.0, 120.2, 1.0, 2),
            ],
            "ja",
            1.0,
        )

    got = transcribe.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _transcript=fake_words,
        _energy=lambda stem: ([LOUD] * 1, 1.0),
    )

    assert [w.text for w in got.words] == ["a", "z"]


def test_a_credit_segment_still_separates_two_holes() -> None:
    """Rejecting first, not last, is measured to lose the whole stanza.

    On `samples/sample3` the credit segment sat between the 82-96 s and 96-116 s
    holes. Removing it before hole-finding joined them into one 31 s run, and a slice
    that long is decoded as two windows with no shared context: it came back as the
    single word `me`. A credit word still *overlaps* its window, so it keeps the two
    holes apart while being rejected from the output.
    """
    energy = [LOUD] * 30
    without = [_w("a", 0.0, 1.0), _w("z", 29.0, 30.0)]
    with_credit = without[:1] + [transcribe.Word("作", 14.9, 15.1)] + without[1:]

    joined = transcribe.sung_holes(energy, without, step=1.0, minimum=1.5, pad=0.5)
    split = transcribe.sung_holes(energy, with_credit, step=1.0, minimum=1.5, pad=0.5)

    assert len(joined) == 1, "nothing heard between the two words"
    assert len(split) == 2, "the credit word is what keeps the two holes apart"


def test_a_hole_is_never_asked_for_more_than_whispers_window() -> None:
    """A longer ask collapses the decode, so adjacent holes are not merged past it.

    Measured on `samples/sample3`: a 31.0 s ask returned the single word `me` at
    113.5 s while the same span asked as 30.0 s returned 86 words.
    """
    # 40 s: loud except a two-second rest at 20 s, so padding joins two runs.
    energy = [LOUD] * 20 + [QUIET] * 2 + [LOUD] * 18

    holes = transcribe.sung_holes(energy, [], step=1.0, minimum=1.5, pad=1.5)

    assert holes, "the span is still a hole"
    assert all(end - start <= transcribe._SLICE_WINDOW for start, end in holes)


def test_a_credit_answer_is_retried_with_a_deep_pre_roll() -> None:
    """The narrow slice says credits, the wide one finds the stanza."""
    slices: list[tuple[float, float]] = []

    def fake_words(stem, *, language, **kwargs):
        if "slice" in stem:
            if "slice-8-" in stem:  # the narrow ask
                return transcribe.Transcript(
                    [_credit(c) for c in "ご視聴"], "ja", 1.0
                )
            # The wide ask reaches back to 0, so the stanza sits ~9 s into it.
            return transcribe.Transcript([transcribe.Word("recovered", 9.2, 9.4)], "ja", 1.0)
        return transcribe.Transcript([_w("a", 1.0), _w("z", 30.0)], "ja", 1.0)

    def fake_energy(stem):
        return ([LOUD] * 2 + [QUIET] * 8 + [LOUD] * 10 + [QUIET] * 10, 30.0)

    got = transcribe.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _transcript=fake_words,
        _energy=fake_energy,
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
        _on_slice=lambda start, end: slices.append((round(start), round(end))),
    )

    assert len(slices) == 2, "the narrow ask was not believed"
    assert slices[1][0] < slices[0][0], "the retry reaches further back"
    assert slices[1][1] - slices[1][0] <= transcribe._SLICE_WINDOW
    assert "recovered" in [w.text for w in got.words]
    assert not any(w.text in ("ご", "視", "聴") for w in got.words)


def test_a_recovered_word_is_renumbered_past_the_first_pass() -> None:
    """Every slice numbers its segments from zero, so ids must be shifted on merge.

    Without the shift a recovered word's id collides with the first pass's, grouping
    interleaves two parts of the song, and the live run printed the 84 s stanza above
    the 6 s line.
    """

    def fake_words(stem, *, language, **kwargs):
        if "slice" in stem:
            return transcribe.Transcript(
                [
                    transcribe.Word("recovered", 0.5, 0.7, 1.0, 0),
                    transcribe.Word("word", 0.7, 0.9, 1.0, 1),
                ],
                "ja",
                1.0,
            )
        return transcribe.Transcript(
            [
                transcribe.Word("a", 1.0, 1.2, 1.0, 0),
                transcribe.Word("z", 30.0, 30.2, 1.0, 1),
            ],
            "ja",
            1.0,
        )

    got = transcribe.transcribe_with_gaps(
        "/tmp/song.wav",
        language="ja",
        _transcript=fake_words,
        _energy=lambda stem: ([LOUD] * 2 + [QUIET] * 8 + [LOUD] * 10 + [QUIET] * 10, 30.0),
        _slice=lambda stem, start, end: f"/tmp/slice-{start:.0f}-{end:.0f}.wav",
    )

    # The recovered words sit between the two the first pass heard, so their ids
    # must be past `1` rather than restarting at `0` and colliding with the first.
    assert [w.text for w in got.words] == ["a", "recovered", "word", "z"]
    assert [w.segment for w in got.words] == [0, 2, 3, 1]
    assert len({w.segment for w in got.words}) == 4
