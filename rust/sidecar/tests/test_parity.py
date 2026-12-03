"""Parity: the sidecar against the app's own `transcribe.py`.

The sidecar is a *move*, not a rewrite, so the bar is that it produces the same
numbers as the module it came from. Three tests, the three things
`rust/research/sidecar-protocol.md` says are not implied by the signatures:

1. **Trap 1 pinned.** Detection is fed 44.1 kHz samples and faster-whisper hears
   them as 16 kHz. The test asserts the *unresampled* answer: if someone
   "fixes" the sample rate, the language, the confidence and the gate all change,
   and this test is what notices.
2. **A seeded golden run.** Trap 6 makes an unseeded comparison unrunnable, so the
   whole word stream is compared with the seed set.
3. **The lazy generator.** Returning `info` without consuming `segments` yields
   zero words with `ok: true` — the app then tells the user the song is
   instrumental. The test asserts non-zero words, which is the only way to see it.

Marked `slow`: they load 3 GB of weights and run on the GPU for a minute. Run with

    PYTHONPATH=. ../../.venv/bin/python -m pytest tests/test_parity.py -q

from `rust/sidecar`, or skip them with `-m "not slow"`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[3]
APP = REPO / "python" / "src" / "stt2lrc" / "transcribe.py"

# A 25 s clip with real vocals, already used by the HTTP fixtures. Separated once
# per session into /tmp/opencode/stem-cache and reused by every test here.
CLIP = REPO / "rust" / "app-fixtures" / "clip25.mp3"


def load_app_module():
    """Import the app's `transcribe.py` as a module, without importing the package.

    It only imports `stt2lrc.audio` for `SAMPLE_RATE`, and that module imports
    nothing heavy, so the package is importable with `src` on the path.
    """
    src = REPO / "python" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from stt2lrc import transcribe as app

    return app


@pytest.fixture(scope="module")
def app():
    return load_app_module()


@pytest.fixture(scope="module")
def sidecar():
    from stt2lrc_sidecar import ops

    return ops


@pytest.fixture(autouse=True)
def one_precision_for_both(monkeypatch, sidecar):
    """Pin the sidecar's precision to the app's fp16.

    The two implementations run in one process here, so the app's `large-v3`
    (3.79 GB) is resident when the sidecar loads its own and ADR-063's rule
    honestly answers int8 from the ~3 GB that are left. Parity is about the
    algorithm, not about which precision a shared card happens to allow, so the
    rule is pinned to the app's answer for the length of these tests.
    """
    monkeypatch.setattr(sidecar, "_compute_type", lambda *a, **k: "float16")


@pytest.fixture
def stem(tmp_path):
    """A short vocal stem, separated once per session and reused."""
    cache = Path("/tmp/opencode/stem-cache")
    cache.mkdir(parents=True, exist_ok=True)
    stem_path = cache / "vocals.wav"
    if stem_path.is_file() and stem_path.stat().st_size > 2048:
        return stem_path

    from stt2lrc_sidecar import separate

    if not CLIP.is_file():
        pytest.skip(f"no fixture at {CLIP}")
    # The clip is 25 s; decode it the way the app does, so the stem is the same.
    from stt2lrc import audio

    wav = audio.decode(CLIP, tmp_path / "source.wav")
    vocal = separate(wav, cache, seed=0)
    return vocal


def test_the_energy_profile_matches(app, sidecar, stem):
    """The profile decides the windows, and the windows decide the vote (trap 2)."""
    want_profile, want_duration = app._energy_profile(stem)
    got_profile, got_duration = sidecar._energy_profile(stem)
    assert got_duration == want_duration
    assert got_profile == want_profile


def test_the_windows_match(app, sidecar, stem):
    """One second of drift re-slices all five windows and can flip a 3-2 vote."""
    profile, duration = app._energy_profile(stem)
    first, last = app._sung_span(profile, duration)

    span = 30.0
    if last - first <= span:
        want = [(first, last)]
    else:
        step = (last - first - span) / 4
        want = [(first + step * i, first + step * i + span) for i in range(5)]

    assert sidecar._windows(first, last) == want


def test_detection_pins_the_unresampled_answer(app, sidecar, stem):
    """Trap 1: the vote is over 44.1 kHz samples read as 16 kHz.

    The interesting assertion is not that the two implementations agree — both
    would agree if both resampled — but that the *numbers* are the ones the app
    produces today. Resampling changes them (measured: `('jw', 0.587)` vs
    `('ja', 0.990)`), so this is the test that notices a "fix".
    """
    want = app.detect_language(stem)
    got = sidecar.detect_language(stem)
    assert got == want, (
        "language detection diverged from the app; if the sample-rate handling "
        "changed, the vote and the confidence gate change with it (trap 1)"
    )


def as_tuples(words):
    """Word objects from the two modules are different dataclasses.

    A dataclass compares equal only to its own class, so `got.words == want.words`
    is `False` even when every field matches. Compare the fields instead -- which
    is also the honest comparison, since `Word` is a carrier and nothing else.
    """
    return [(word.text, word.start, word.end, word.probability) for word in words]


def test_a_seeded_transcription_is_identical(app, sidecar, stem):
    """The whole word stream, because every field reaches the `.lrc`."""
    want = app.transcribe(stem, language="ja")
    got = sidecar.transcribe(stem, language="ja")
    assert got.language == want.language
    assert got.language_probability == want.language_probability
    assert as_tuples(got.words) == as_tuples(want.words), "the word stream diverged"
    assert len(got.words) > 0, "zero words: the generator was not consumed (trap 5)"


def test_a_non_japanese_language_is_passed_through(app, sidecar, stem):
    """`language` is not re-detected: forcing one is what the gate exists for."""
    want = app.transcribe(stem, language="en")
    got = sidecar.transcribe(stem, language="en")
    assert as_tuples(got.words) == as_tuples(want.words)
