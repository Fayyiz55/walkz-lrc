"""`tools/accuracy.py`'s case discovery, which is easy to get subtly wrong.

The harness is a gate, so what it *chooses to score* is part of the gate. The bug
these pin is one of omission rather than an error: a sample pair that exists and is
never scored reads exactly like a sample pair that passes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _accuracy():
    """The harness by path: it lives in `tools/`, not on the import path."""
    spec = importlib.util.spec_from_file_location(
        "accuracy_under_test", ROOT / "tools" / "accuracy.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["accuracy_under_test"] = module
    spec.loader.exec_module(module)
    return module


def _samples(tmp_path: Path) -> Path:
    """A tiny samples tree.

    Built rather than pointed at `samples/` because the audio there is gitignored:
    `discover` only yields a case when the `.m4a` is on disk, so a test against the
    real tree would pass here and fail on a fresh clone.
    """
    tree = tmp_path / "samples"
    for directory in (
        "test-sample-transcribe",
        "test-sample-time-my-lyrics",
        "test-sample-add-romaji",
        "m2-ja",
    ):
        (tree / directory).mkdir(parents=True)
    (tree / "test-sample-transcribe" / "a.m4a").write_bytes(b"x")
    (tree / "test-sample-time-my-lyrics" / "b.m4a").write_bytes(b"x")
    (tree / "test-sample-time-my-lyrics" / "b.lrc").write_text("[00:01.00]うた\n", "utf-8")
    (tree / "test-sample-add-romaji" / "c.m4a").write_bytes(b"x")
    (tree / "test-sample-add-romaji" / "c.lrc").write_text("[00:01.00]うた\n", "utf-8")
    (tree / "m2-ja" / "d.m4a").write_bytes(b"x")
    (tree / "m2-ja" / "d.lrc").write_text("[00:01.00]うた\n", "utf-8")
    return tree


def test_a_timed_reference_is_scored_by_align_as_well_as_by_romaji(tmp_path: Path) -> None:
    """The pair under `test-sample-add-romaji` is a real timing oracle.

    It was, until now, used only by the romaji case — the one mode whose contract is
    *never* to move a timestamp. So its timings were checked for stability and never
    once used to grade Time my lyrics, which is the mode that has to derive them.
    That made `m2-ja` look like the only timed reference when it was one of two, and
    a single song cannot tell a per-song floor from a bug.
    """
    accuracy = _accuracy()
    cases = accuracy.discover(_samples(tmp_path))

    c = [case for case in cases if case.label.startswith("c")]
    modes = sorted(case.mode for case in c)
    assert modes == ["align", "romaji"], f"expected both modes for one pair, got {modes}"

    aligned = next(case for case in c if case.mode == "align")
    # The align run must not see the timestamps it is graded on, or it would be a
    # file checked against itself. `strip_times` is what removes them at submit.
    assert aligned.strip_times is True
    assert aligned.lyrics is not None and aligned.lyrics.name == "c.lrc"


def test_both_timed_references_are_scored(tmp_path: Path) -> None:
    accuracy = _accuracy()
    cases = accuracy.discover(_samples(tmp_path))

    timed = [case for case in cases if case.mode == "align" and case.strip_times]
    labels = sorted(case.label for case in timed)
    # Two songs is the point: with one, a target miss cannot be told from the
    # sample's own character.
    assert any(label.startswith("c") for label in labels)
    assert any(label.startswith("d") for label in labels)
    assert len(timed) == 3, labels  # b (untimed input) + c + d (timed references)


def test_an_untimed_lyric_file_is_still_only_an_input(tmp_path: Path) -> None:
    """`b` ships plain text: it is what a user has, not an answer key."""
    accuracy = _accuracy()
    cases = accuracy.discover(_samples(tmp_path))

    b = [case for case in cases if case.label.startswith("b")]
    assert [case.mode for case in b] == ["align"]
    assert b[0].strip_times is True


def test_a_pair_without_audio_yields_no_case(tmp_path: Path) -> None:
    """An `.lrc` with no song beside it cannot be run, and must not look scored."""
    accuracy = _accuracy()
    tree = _samples(tmp_path)
    (tree / "test-sample-add-romaji" / "c.m4a").unlink()

    cases = accuracy.discover(tree)

    assert not [case for case in cases if case.label.startswith("c")]


def test_a_scored_case_gives_its_upload_back(monkeypatch, tmp_path: Path) -> None:
    """The harness must not accumulate uploads.

    It is run repeatedly while alignment code is being changed, and every run uploads
    every sample again. Without `DELETE /api/jobs/{id}` (ADR-039) a single full run
    left one copy of each song behind — 893 MB of orphans accumulated before anyone
    noticed, because a leak is invisible in a passing scorecard.
    """
    accuracy = _accuracy()
    deleted: list[str] = []

    # Stand in for the service: a job that is already done, and a DELETE that records.
    def fake_submit(base, case, workdir):
        return {"id": "job-1", "stage": "done"}

    def fake_score(case, job, workdir):
        return accuracy.Score(case.label, case.mode, failures=[])

    monkeypatch.setattr(accuracy, "submit", fake_submit)
    monkeypatch.setattr(accuracy, "score_timed", fake_score)
    monkeypatch.setattr(accuracy, "score_transcribe", fake_score)
    monkeypatch.setattr(accuracy, "_get", lambda url: {"ok": True})
    monkeypatch.setattr(accuracy, "discard", lambda base, job_id: deleted.append(job_id))
    monkeypatch.setattr(accuracy, "report", lambda scores, verbose: True)

    tree = _samples(tmp_path)
    accuracy.main(["--samples", str(tree), "--only", "align", "--workdir", str(tmp_path / "w")])

    assert deleted, "no DELETE was issued; the upload would leak"
    assert set(deleted) == {"job-1"}


def test_a_failed_case_still_gives_its_upload_back(monkeypatch, tmp_path: Path) -> None:
    """A case that errors is the likeliest place to leak, because it `continue`s."""
    accuracy = _accuracy()
    deleted: list[str] = []

    def fake_submit(base, case, workdir):
        return {"id": "job-2", "stage": "failed", "error": "boom"}

    monkeypatch.setattr(accuracy, "submit", fake_submit)
    monkeypatch.setattr(accuracy, "_get", lambda url: {"ok": True})
    monkeypatch.setattr(accuracy, "discard", lambda base, job_id: deleted.append(job_id))
    monkeypatch.setattr(accuracy, "report", lambda scores, verbose: True)

    tree = _samples(tmp_path)
    accuracy.main(["--samples", str(tree), "--only", "align", "--workdir", str(tmp_path / "w")])

    # Three align cases in the fixture tree, so three DELETEs — the point is that a
    # failed job gets one at all, not how many cases the tree happens to have.
    assert deleted and set(deleted) == {"job-2"}, "a failed job's upload must still be freed"


def test_the_second_reference_has_only_one_case(tmp_path: Path) -> None:
    """`m2-ja`'s pair is a grading reference, not a romaji fixture.

    Only `test-sample-add-romaji` is used by two modes; the timed-only pair supplies
    Time my lyrics alone. If a romaji case ever appears here it means discovery has
    started inventing cases, which is the failure mode the other tests guard.
    """
    accuracy = _accuracy()
    cases = accuracy.discover(_samples(tmp_path))

    d = [case for case in cases if case.label.startswith("d")]
    assert [case.mode for case in d] == ["align"]
    assert d[0].strip_times is True
