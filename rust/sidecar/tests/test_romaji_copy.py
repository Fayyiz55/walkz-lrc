"""`romaji.py` and `script.py` are copied into the sidecar. Prove they have not drifted.

ADR-019 keeps `to_romaji` in Python, so the sidecar owns a copy of `romaji.py` and
its dependency `script.py`. Two copies of one module is exactly the kind of debt
that rots quietly: an edit to `python/src/stt2lrc/romaji.py` would improve the app and
leave the sidecar producing the old text, and the recorded romaji gate would still
pass because it only ever runs one of them.

Two checks, because they catch different mistakes:

* **Byte-identical** while the copy is a copy. Re-copy with `cp`, never by hand.
* **Behaviourally identical** against all 1406 recorded cases, so if the copy is
  ever deliberately edited (say, to drop an import the app needs), the check that
  matters still holds.

Marked `slow`? No: it needs the analyser but no GPU, and it is the guard that keeps
romaji mode honest, so it runs by default.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
APP_PACKAGE = REPO / "python" / "src" / "stt2lrc"
SIDECAR_PACKAGE = Path(__file__).resolve().parents[1] / "stt2lrc_sidecar"
CASES = REPO / "rust" / "recording" / "units" / "romaji" / "cases.jsonl"


@pytest.mark.parametrize("name", ["romaji.py", "script.py"])
def test_the_copy_is_byte_identical(name):
    """The copy is meant to be a copy. If this fails, re-copy it.

    Failing here is not necessarily wrong — a deliberate edit to the sidecar copy
    is allowed — but it must be deliberate, and `test_the_recorded_cases_agree`
    then becomes the only guard.
    """
    app = (APP_PACKAGE / name).read_bytes()
    side = (SIDECAR_PACKAGE / name).read_bytes()
    assert app == side, (
        f"{name} has drifted from python/src/stt2lrc/{name}. If the change was intended "
        f"for the sidecar only, say so and delete this parametrisation; otherwise "
        f"`cp python/src/stt2lrc/{name} rust/sidecar/stt2lrc_sidecar/{name}`."
    )


def load_app_module(name):
    src = str(REPO / "python" / "src")
    if src not in sys.path:
        sys.path.insert(0, str(REPO / "python" / "src"))
    return __import__(f"stt2lrc.{name}", fromlist=[name])


@pytest.fixture(scope="module")
def modules():
    app = load_app_module("romaji")
    script = load_app_module("script")
    from stt2lrc_sidecar import romaji as side

    return app, script, side


def decode(value):
    """Undo the recording's encoding of values JSON cannot hold."""
    if isinstance(value, dict):
        if "$int" in value:
            return int(value["$int"])
        if "$float" in value:
            return float(value["$float"])
        if "$num" in value:
            return float(value["$num"])
        if "$bytes" in value:
            return value["$bytes"].encode()
        if "$tuple" in value:
            return tuple(decode(item) for item in value["$tuple"])
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def normalise(value):
    """Tuples in results compare equal to their list form after a JSON trip."""
    if isinstance(value, tuple):
        return [normalise(item) for item in value]
    if isinstance(value, list):
        return [normalise(item) for item in value]
    return value


def run(module, function, args, kwargs):
    try:
        return ("ok", normalise(getattr(module, function)(*args, **kwargs)))
    except Exception as error:  # noqa: BLE001 - the recorded error is the contract
        return ("error", f"{type(error).__name__}: {error}")


def test_the_recorded_cases_agree(modules):
    """All 1406 recorded romaji cases, against the sidecar's copy.

    This is the gate the sidecar actually needs: the recording was made from
    `src/`, so agreement here means the copy is doing the job the app does.
    """
    app, _script, side = modules
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").split("\n") if line]
    assert len(cases) > 1000, f"only {len(cases)} cases; the recording looks truncated"

    mismatches = []
    for case in cases:
        function = case["fn"]
        if not hasattr(side, function):
            # `romanize_kana` and friends are internal; the recording covers them
            # because the app's own test did, not because the protocol exposes them.
            mismatches.append((function, "not exported by the sidecar"))
            continue
        args = decode(case["args"])
        kwargs = decode(case.get("kwargs") or {})
        want = run(app, function, args, kwargs)
        got = run(side, function, args, kwargs)
        if want != got:
            mismatches.append((function, case["args"][:1], want, got))

    assert not mismatches, f"{len(mismatches)} of {len(cases)} cases disagree: {mismatches[:3]}"
