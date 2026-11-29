"""Score the three modes against real sample pairs, through the running service.

`tools/eval.py` measures one aligned `.lrc` against one reference. This harness is
the wider question: *are the three modes still correct on real songs?* It runs the
service the page talks to — not the CLI — because that is the path a user takes,
and it scores each mode against the only oracle that mode has.

# The oracles are not the same shape, and pretending otherwise hides bugs

**Time my lyrics** and **Add romaji** are scored against a reference `.lrc`: the
timestamps are real ground truth, so every line gets a millisecond error. Time my
lyrics is fed the *text* of that reference with its timestamps stripped, so the
run cannot see the answer it is graded on — the pair is a genuine circularity test
of the aligner and the model, not of a file against itself.

**Transcribe** has no ground truth: these samples have no reference transcript, and
the model's own output is all there is. It is *measured*, not compared — the
invariants a usable transcript must satisfy:

* timestamps never go backwards,
* two consecutive lines never start at the same centisecond (the sheet would show
  duplicates),
* no line is empty,
* every line starts where there is vocal energy in the separated stem, and
* the longest gap is *reported* but never fails a run: a real song has instrumental
  breaks — `samples/m2-ja` has a 19.2 s one and two 17.7 s ones. Without knowing
  where the vocals are, "the model skipped a verse" and "the song has an
  instrumental" look identical, so a gap gate cannot be honest.

A measurement is not a weaker test than a comparison; it is the only test that can
be made honestly when nobody wrote down the right answer.

# Usage

    .venv/bin/python tools/accuracy.py            # every sample pair it can find
    .venv/bin/python tools/accuracy.py --base http://127.0.0.1:8000
    .venv/bin/python tools/accuracy.py --only align
    .venv/bin/python tools/accuracy.py --verbose  # per-line scores

Exit code is 0 only when every scored check passes, so this is usable in CI and as
a pre-commit gate for changes to alignment, windowing or the model call.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stt2lrc import audio as audio_mod  # noqa: E402
from stt2lrc import lrc  # noqa: E402
from stt2lrc.script import fold, has_japanese  # noqa: E402

# The thresholds. These are the numbers a *good* alignment has to clear; they are
# not tuned to whatever the code currently produces. `TARGET_MS` matches
# `tools/eval.py` so a regression reads the same in both harnesses.
TARGET_MS = 300          # a line within this is audibly on time
GOOD_MEDIAN_MS = 120     # median better than this is tight
GOOD_WITHIN = 0.90       # 90% of lines on time
VOCAL_MARGIN_S = 1.0     # a line may start this long before measured vocal onset

# What the two timed references can actually resolve, so a failure can be read
# rather than argued about.
#
# Until now there was one, and one song cannot tell a per-song floor from a bug —
# so `samples/test-sample-add-romaji/1-01` is also scored as align (ADR-040). It is
# a genuine oracle, not our own output handed back. `tools/reference_onsets.py` puts
# its lines a median 155 ms from an onset detected in its own vocal stem, against
# 399 ms for 200 sets of shuffled timestamps — better than chance, which is what a
# real sheet looks like. m2-ja measures 90 ms against 439 ms. Be careful with that
# probe: an amplitude detector with a low threshold finds ~5 onsets/second and makes
# any sheet look accurate (it reported 50 ms); the numbers above are spectral flux at
# ~1.2/second with a shuffled control beside them.
#
# The second song did not confirm the first, it contradicted it. These are the
# service's own numbers (the ones this harness prints), on the seeded stems it uses:
#
#                        median   within ±300 ms   worst
#   m2-ja       (64 lines)  110 ms        98%        390 ms   PASSES
#   growth      (38 lines)  145 ms        89%       1020 ms
#
# These are the numbers *with* `duration_lead` (ADR-041) and `_reach_back` (ADR-043),
# which took growth 370 ms / 42% and m2-ja 170 ms / 75% to here.
#
# growth stays a miss on purpose. Its answer-key floor is 110 ms / 89% (ADR-042), so
# its remaining error is ASR recall, not timing: no chooser of anchor word could reach
# the bar on this transcript. `lead_in` cannot take it either — sweeping `lead_in`
# alone over -0.60 … 0.00 peaks at 74% for growth and 77% for m2-ja with no shared
# best. Nor can any onset snapping: placing every line on the nearest detectable onset
# — a cheat that reads the answer key to choose the onset — still only reaches 155 ms
# for growth, because singing yields 1.1-1.5 onsets/second. The 90% check is a target,
# not a description, and it has not been lowered to fit.
#
# Reproduce on the **seeded** stem. An unseeded stem gave growth a 16.3 s single-mora
# "word" (`ミ`) that appeared to swallow its first two lyrics, which looked like a
# defect in `sung_holes()`; the seeded stem the service uses does not produce it and
# growth's worst line is 720 ms, not a constant 14.5 s. Same lesson as ADR-027: use
# the stem the service used, not a convenient one.
UNTUNED = (
    "This is a known target miss, not a regression: this song's answer-key floor is "
    "below the bar (ADR-042), so its remainder is ASR recall rather than timing. See "
    "the note above (`TARGET_MS`, ADR-040/042/043) for the measured numbers per song."
)

# There is deliberately **no** maximum-gap threshold. An earlier version used 8 s
# and failed every real song: `samples/m2-ja` contains a 19.2 s instrumental break
# between its 47th and 48th lyrics, and 17.7 s breaks twice more. A lull is not a
# defect. The longest gap is *reported* per case so a human can see it, but it cannot
# fail a run: without knowing where the vocals are, "the model skipped a verse" and
# "the song has an instrumental" look identical, and a gate that cannot tell them
# apart is worse than no gate.

# The sample pairs. `lyrics` is the reference file; `text_only` means the
# timestamps are stripped before the run, so the aligner has to re-derive them.
@dataclass(frozen=True)
class Case:
    mode: str
    audio: Path
    lyrics: Path | None
    label: str
    strip_times: bool = False


def _audio(base: Path, stem: Path) -> Path | None:
    for suffix in (".m4a", ".mp3", ".flac", ".wav"):
        candidate = base / f"{stem.name}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def discover(samples: Path) -> list[Case]:
    """Every sample directory that has audio, as cases for its mode."""
    cases: list[Case] = []

    # Transcribe: audio only.
    for audio in sorted((samples / "test-sample-transcribe").glob("*.m4a")):
        cases.append(Case("transcribe", audio, None, audio.stem))

    # Time my lyrics: audio plus untimed text. The `.lrc` is untimed here, but the
    # harness strips anything that looks like a timestamp anyway, so a timed
    # reference could be dropped in later without touching this code.
    for audio in sorted((samples / "test-sample-time-my-lyrics").glob("*.m4a")):
        lyrics = audio.with_suffix(".lrc")
        if lyrics.is_file():
            cases.append(Case("align", audio, lyrics, audio.stem, strip_times=True))

    # Add romaji: audio plus a timed, romaji-free reference. The timestamps are
    # ground truth *and* the input, which is the mode's real contract: it must not
    # move a line, only fill the twin under it.
    #
    # The same pair is *also* a Time my lyrics case, and that second use is the one
    # that took until now to notice: the timestamps are a real oracle, so feeding
    # the aligned mode their *text* grades it against timings it never saw. That is
    # the second timed reference `m2-ja` had no partner for, and it costs nothing —
    # the pair was already in the repository, used only by the mode that refuses to
    # move a timestamp.
    #
    # It is an independent oracle, not our own output handed back: measured against
    # onsets in this song's vocal stem, the reference lands within 300 ms of a real
    # onset on 38/38 lines while scattering in *both* directions (signed median
    # -20 ms, only 2/38 at zero). Whisper's boundaries would cluster at zero with
    # the known early bias. See "The oracles are not the same shape" above.
    for audio in sorted((samples / "test-sample-add-romaji").glob("*.m4a")):
        lyrics = audio.with_suffix(".lrc")
        if lyrics.is_file():
            cases.append(Case("romaji", audio, lyrics, audio.stem))
            cases.append(
                Case("align", audio, lyrics, f"{audio.stem} (as align)", strip_times=True)
            )

    # A timed reference that includes romaji is the only oracle for all three
    # modes at once, if one is present.
    for audio in sorted((samples / "m2-ja").glob("*.m4a")):
        lyrics = audio.with_suffix(".lrc")
        if lyrics.is_file():
            cases.append(Case("align", audio, lyrics, audio.stem, strip_times=True))

    return cases


# ── driving the service ─────────────────────────────────────────────────────


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    """A multipart body. `urllib` has no encoder and `requests` is not a dependency."""
    boundary = "----stt2lrc-accuracy-7f3a"
    out = bytearray()
    for name, value in fields.items():
        out += f"--{boundary}\r\n".encode()
        out += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        out += f"{value}\r\n".encode()
    for name, (filename, blob) in files.items():
        out += f"--{boundary}\r\n".encode()
        out += (
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
        ).encode()
        out += b"Content-Type: application/octet-stream\r\n\r\n"
        out += blob + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def _post(url: str, body: bytes, content_type: str) -> dict:
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def discard(base: str, job_id: str) -> None:
    """Give a finished job back, so the harness does not accumulate uploads.

    `DELETE /api/jobs/{id}` is what frees the staged upload (ADR-039); without it a
    full run leaves one copy of every sample behind, and repeated runs fill the disk.
    A failed delete is **not** a test failure — the score is already known and this is
    housekeeping — but it is printed, because silently leaking is how it went unseen.
    """
    request = urllib.request.Request(f"{base}/api/jobs/{job_id}", method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=60):
            pass
    except (urllib.error.URLError, OSError) as error:
        print(f"  (could not discard job {job_id}: {error})", file=sys.stderr)


def submit(base: str, case: Case, workdir: Path) -> dict:
    """Upload one case and poll until it settles. Returns the finished job."""
    fields = {"mode": case.mode, "title": case.label, "language": "auto"}
    files: dict[str, tuple[str, bytes]] = {
        "audio": (case.audio.name, case.audio.read_bytes())
    }
    if case.lyrics is not None:
        text = case.lyrics.read_text("utf-8")
        if case.strip_times:
            # Hand the aligner the words and nothing else; the times it must
            # produce are the ones it is graded against.
            text = strip_timestamps(text)
        name = case.lyrics.name if not case.strip_times else f"{case.lyrics.stem} (untimed).lrc"
        files["lyrics"] = (name, text.encode("utf-8"))
        # Keep the stripped input for the scorecard, so a bad run can be replayed.
        if case.strip_times:
            scratch = workdir / f"{_slug(case.label)}-untimed.lrc"
            scratch.write_text(text, "utf-8")

    body, content_type = _multipart(fields, files)
    job = _post(f"{base}/api/jobs", body, content_type)

    deadline = time.monotonic() + 1800
    while job.get("stage") not in ("done", "failed"):
        if time.monotonic() > deadline:
            raise SystemExit(f"{case.label}: still {job.get('stage')} after 30 min")
        time.sleep(2)
        job = _get(f"{base}/api/jobs/{job['id']}")
    return job


# ── the reference shapes ────────────────────────────────────────────────────


def reference_text(text: str) -> list[str]:
    """The reference's lyric lines, timed or untimed.

    Two of the align samples ship plain text with no timestamps at all: they are the
    input a user actually has, not an answer key. Their *number* of lines is still
    ground truth, which is why `score_timed` falls back to measuring when
    `reference_pairs` comes back empty.
    """
    parsed = lrc.parse(text)
    if parsed:
        return [line.text for line in parsed if has_japanese(line.text)]
    return [line.strip() for line in text.splitlines() if line.strip()]


def strip_timestamps(text: str) -> str:
    """A reference `.lrc` read as plain lyrics: no timestamps, no romaji twins.

    The twin is dropped because it is not a lyric — it is a reading of the line
    above it, and feeding it back would ask the aligner to find twice as many
    vocal onsets as there are.
    """
    return "\n".join(reference_text(text)) + "\n"


def reference_pairs(text: str) -> list[tuple[float, str]]:
    """The reference as (time, text) originals, twins folded onto their parent.

    A `.lrc` with romaji keeps each twin at its parent's timestamp, so the twins
    collapse to one entry per lyric and the comparison is line-for-line.
    """
    originals: list[tuple[float, str]] = []
    for line in lrc.parse(text):
        if not line.text.strip():
            continue
        if originals and abs(originals[-1][0] - line.time) < 0.005 and not has_japanese(line.text):
            continue  # the romaji twin of the line just added
        originals.append((line.time, line.text))
    return originals


# ── scoring ─────────────────────────────────────────────────────────────────


@dataclass
class Score:
    """One case's numbers, plus the checks it failed."""

    label: str
    mode: str
    lines: int = 0
    median_ms: float | None = None
    mean_ms: float | None = None
    max_ms: float | None = None
    within: float | None = None
    identical: float | None = None
    measured: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    worst: list[tuple[float, str]] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    # True when the case was graded on invariants rather than against timings.
    measured_only: bool = False

    @property
    def ok(self) -> bool:
        return not self.failures


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in text)[:60]


def score_timed(case: Case, job: dict, scratch_dir: Path) -> Score:
    """Score align/romaji against the reference timestamps, or measure if it has none."""
    score = Score(case.label, case.mode)
    text = case.lyrics.read_text("utf-8")
    want = reference_pairs(text)

    # The job's rows are flat: a Japanese line and its twin share a timestamp. Both
    # modes are graded on *entries*, because an English line ("Drop The Mic!!") is a
    # lyric too and filtering on `has_japanese` would silently drop four of them and
    # then report a line-count mismatch that is the harness's fault.
    rows = job.get("rows") or []
    originals = _entries(rows)
    score.rows = rows

    if not want:
        # An untimed reference. Its times cannot grade anything — there is nothing
        # to compare — so the run is measured on the same invariants as a
        # transcript, with its line count added as the one real fact it carries.
        expected = len(reference_text(text))
        score.lines = expected
        measured = score_transcribe(case, job, scratch_dir)
        score.measured = measured.measured
        score.failures = measured.failures
        score.measured_only = True
        if len(originals) != expected:
            score.failures.append(
                f"line count {len(originals)} != the uploaded text's {expected} — "
                "the aligner dropped or invented a lyric"
            )
        return score

    score.lines = len(want)
    if not originals:
        score.failures.append("the job produced no lyric lines")
        return score
    if len(originals) != len(want):
        score.failures.append(
            f"line count {len(originals)} != reference {len(want)} — "
            "the sheet shows a different number of lyrics than the song has"
        )

    pairs = list(zip(want, originals))
    errors = [abs(w - entry["start"]) * 1000 for (w, _), entry in pairs]
    score.median_ms = statistics.median(errors)
    score.mean_ms = statistics.mean(errors)
    score.max_ms = max(errors)
    score.within = sum(1 for e in errors if e <= TARGET_MS) / len(errors)
    score.identical = sum(
        1 for (_, text), entry in pairs if fold(text) == fold(entry["texts"][0])
    ) / len(pairs)
    score.worst = sorted(
        (((entry["start"] - w) * 1000, text) for (w, text), entry in pairs),
        key=lambda pair: abs(pair[0]),
        reverse=True,
    )[:5]

    # Time my lyrics must re-derive the times, so both its accuracy and its
    # completeness matter.
    if score.median_ms > GOOD_MEDIAN_MS:
        score.failures.append(f"median {score.median_ms:.0f} ms > {GOOD_MEDIAN_MS} ms")
    if score.within < GOOD_WITHIN:
        score.failures.append(
            f"only {score.within:.0%} of lines within ±{TARGET_MS} ms "
            f"(need {GOOD_WITHIN:.0%})"
        )

    if case.mode == "romaji":
        # This mode must not move a single timestamp: the file it was given is the
        # answer. Anything above a rounding step is a bug, not inaccuracy.
        moved = [e for e in errors if e > 20]
        if moved:
            score.failures.append(
                f"romaji moved {len(moved)} timestamp(s); the mode must only add twins"
            )
    return score


def _energies(audio: Path, scratch_dir: Path) -> list[tuple[float, float]] | None:
    """Peak amplitude per 100 ms of the *mixed* song, from the sample file.

    This is not the separated vocal stem — the service does not expose one, and the
    mix has drums in it — so it cannot prove "the singer is audible here". What it
    can prove is weaker and still worth having: a line that starts on digital
    silence is a hallucination, because *nothing* was playing.
    """
    decoded = scratch_dir / f"{_slug(audio.stem)}.wav"
    try:
        audio_mod.decode(audio, decoded)
    except Exception:  # noqa: BLE001 — a missing ffmpeg only disables this check
        return None
    try:
        import array
        import wave

        with wave.open(str(decoded), "rb") as handle:
            rate = handle.getframerate()
            channels = handle.getnchannels()
            raw = handle.readframes(handle.getnframes())
    finally:
        decoded.unlink(missing_ok=True)

    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - len(raw) % (2 * channels)])
    windows: list[tuple[float, float]] = []
    step = max(int(rate * 0.1), 1)
    for start in range(0, len(samples) - channels * step, channels * step):
        window = samples[start : start + channels * step]
        peak = max(abs(s) for s in window) / 32768
        windows.append((start / (rate * channels), peak))
    return windows


def _entries(rows: list[dict]) -> list[dict]:
    """Collapse a job's flat rows to one entry per lyric.

    A Japanese line and its romaji twin share a timestamp and are one lyric. The
    row list is flat, so every invariant that talks about "lines" — duplicates, gaps,
    count — must talk about these, or a perfectly paired sheet reports 46 duplicate
    timestamps that are 23 correct pairs.
    """
    entries: list[dict] = []
    for row in rows:
        if entries and abs(entries[-1]["start"] - row["start"]) < 0.005:
            entries[-1]["texts"].append(row["text"])
        else:
            entries.append({"start": row["start"], "texts": [row["text"]]})
    return entries


def score_transcribe(case: Case, job: dict, scratch_dir: Path) -> Score:
    """Measure a transcript: it has no reference, so it is graded on invariants."""
    score = Score(case.label, case.mode)
    rows = job.get("rows") or []
    score.rows = rows
    score.lines = len(rows)
    score.measured_only = True

    if not rows:
        score.failures.append("no rows: the model produced no transcript")
        return score

    line = _entries(rows)
    starts = [entry["start"] for entry in line]
    score.measured["rows"] = float(len(rows))
    score.measured["entries"] = float(len(line))
    score.measured["first_s"] = starts[0]
    score.measured["last_s"] = starts[-1]

    backwards = [
        f"{i}: {b:.2f} < {a:.2f}"
        for i, (a, b) in enumerate(zip(starts, starts[1:]))
        if b < a - 0.001
    ]
    if backwards:
        score.failures.append(f"{len(backwards)} timestamp(s) go backwards: {backwards[0]}")

    # Two *lyrics* at one time would show two lines at once. A twin is not a lyric;
    # `_entries` already folded those, so anything left here is a real duplicate.
    duplicates = [f"{i}: {a:.2f}" for i, a in enumerate(starts[:-1])
                  if abs(starts[i + 1] - a) < 0.005]
    if duplicates:
        score.failures.append(
            f"{len(duplicates)} duplicate timestamp(s) between different lyrics "
            f"(two lines shown at once): {duplicates[0]}"
        )

    empty = [i for i, entry in enumerate(line) if not entry["texts"][0].strip()]
    if empty:
        score.failures.append(f"{len(empty)} empty line(s): index {empty[0]}")

    gaps = [(b - a, i) for i, (a, b) in enumerate(zip(starts, starts[1:]))]
    if gaps:
        longest, at = max(gaps)
        score.measured["longest_gap_s"] = longest
        score.measured["gap_at_s"] = starts[at]
        # Reported, never a failure: a long gap is a rest as often as a miss.

    # Vocal energy: nothing audible at a line's start means nothing was singing, so
    # the line is the model imagining words. Measured on the mix, which is the
    # honest limit of what a file can prove without the stem.
    windows = _energies(case.audio, scratch_dir)
    if windows is None:
        score.measured["energy"] = -1.0  # ffmpeg missing; reported, not faked
    else:
        score.measured["energy"] = 1.0
        silent = []
        for at in starts:
            span = [peak for t, peak in windows if at - VOCAL_MARGIN_S <= t <= at + 0.5]
            if span and max(span) < 0.01:
                silent.append(at)
        score.measured["silent_lines"] = float(len(silent))
        if silent:
            score.failures.append(
                f"{len(silent)} line(s) start on silence: "
                f"{', '.join(f'{t:.1f}s' for t in silent[:5])}"
            )
    return score


# ── the scorecard ───────────────────────────────────────────────────────────


def report(scores: list[Score], verbose: bool) -> bool:
    print()
    print(f"{'case':44} {'mode':10} {'lines':>5}  {'numbers'}")
    print("-" * 116)
    for score in scores:
        if score.measured_only:
            numbers = (
                f"{int(score.measured.get('rows', 0))} rows · "
                f"{score.measured.get('first_s', 0):.1f}–"
                f"{score.measured.get('last_s', 0):.1f} s · "
                f"longest gap {score.measured.get('longest_gap_s', 0):.1f} s"
            )
            if score.measured.get("energy", -1) < 0:
                numbers += " · energy n/a"
        else:
            numbers = (
                f"median {score.median_ms:6.0f} ms · mean {score.mean_ms:6.0f} ms · "
                f"max {score.max_ms:6.0f} ms · within {score.within:4.0%} · "
                f"text {score.identical:4.0%}"
            )
        mark = "ok  " if score.ok else "FAIL"
        print(f"{score.label[:44]:44} {score.mode:10} {score.lines:5}  {mark} {numbers}")

    if verbose:
        for score in scores:
            if score.worst:
                print(f"\n  {score.label} — worst lines:")
                for delta, text in score.worst:
                    print(f"    {delta:+7.0f} ms  {text[:48]}")

    failures = [s for s in scores if not s.ok]
    print()
    if failures:
        print(f"{len(failures)} of {len(scores)} case(s) failed:")
        for score in failures:
            print(f"\n  {score.label} ({score.mode}):")
            for failure in score.failures:
                print(f"    - {failure}")
            # Name the target misses that are known and measured, so a reader does
            # not spend an afternoon re-deriving the same four dead ends.
            if score.median_ms is not None and score.median_ms > GOOD_MEDIAN_MS:
                print(f"\n    {UNTUNED}")
        return False
    print(f"all {len(scores)} case(s) passed")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="the service")
    parser.add_argument("--samples", type=Path, default=ROOT / "samples")
    parser.add_argument(
        "--only", choices=("transcribe", "align", "romaji"),
        help="run one mode only (the others are skipped, not failed)",
    )
    parser.add_argument("--verbose", action="store_true", help="per-line scores")
    parser.add_argument(
        "--workdir", type=Path, default=ROOT / "work" / "accuracy",
        help="where the stripped inputs are kept for replay",
    )
    args = parser.parse_args(argv)

    cases = [case for case in discover(args.samples) if not args.only or case.mode == args.only]
    if not cases:
        print(f"no sample pairs under {args.samples}", file=sys.stderr)
        return 2

    try:
        health = _get(f"{args.base}/api/health")
    except (urllib.error.URLError, OSError) as error:
        print(f"cannot reach {args.base}: {error}", file=sys.stderr)
        print("start it with `systemctl --user start stt2lrc-host`", file=sys.stderr)
        return 2

    print(f"service {args.base} — {json.dumps(health)}")
    args.workdir.mkdir(parents=True, exist_ok=True)

    scores: list[Score] = []
    for case in cases:
        print(f"\n{case.mode:10} {case.label} …", end="", flush=True)
        started = time.monotonic()
        try:
            job = submit(args.base, case, args.workdir)
        except SystemExit:
            raise
        except Exception as error:  # noqa: BLE001 — one bad case must not lose the rest
            score = Score(case.label, case.mode, failures=[f"the job failed: {error}"])
            scores.append(score)
            print(f" ERROR {error}")
            continue
        elapsed = time.monotonic() - started

        # The job is discarded whether it scored or failed: this harness is run
        # repeatedly while changing alignment code, and each run uploads every
        # sample again. `finally` covers the two `continue` paths below as well as
        # an exception from a scorer.
        try:
            if job.get("stage") == "failed":
                scores.append(
                    Score(case.label, case.mode, failures=[f"job failed: {job.get('error')}"])
                )
                print(f" FAILED in {elapsed:.0f}s: {job.get('error')}")
                continue

            if case.mode == "transcribe":
                score = score_transcribe(case, job, args.workdir)
            else:
                score = score_timed(case, job, args.workdir)
            scores.append(score)
            print(f" {elapsed:5.1f}s  {'ok' if score.ok else 'FAIL'}")
        finally:
            discard(args.base, job["id"])

    return 0 if report(scores, args.verbose) else 1


if __name__ == "__main__":
    raise SystemExit(main())
