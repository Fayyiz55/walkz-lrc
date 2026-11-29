#!/usr/bin/env python3
"""Mutation audit for the recorded gates.

A recording only proves something if a *wrong* implementation fails it. Every
hole found in this project's gates so far was found by hand — `$repr` results,
`audio.preview`'s short-circuit, a recording made without `fugashi` — so this
asks the question mechanically: apply one plausible porting mistake to the
Python original and see whether the recordings notice.

It answers two things at once:

* whether `rust/recording/adapters.py` (hand-written, not `rust-anything`'s own
  recorder) really gates the four hardest units, or only proves the port returns
  *something* an adapter can read;
* whether the units that keep their own recording are sharp on their subtlest
  rules too.

Method: copy `src/` to a scratch tree, rewrite one line, replay the recorded
cases against the mutant. A mutation nothing catches is a hole in the gate.

Two rules keep the answer honest, and both were learned by being fooled:

* A baseline runs the unmutated original first. If it does not reproduce every
  case, the harness is broken and "caught" means nothing.
* Cases whose recorded result is `{"$repr": ...}` are excluded and counted. That
  result is the *type name*, not the value, so it passes against any
  implementation and would inflate the score. `lines` is 75% such cases.

    .venv/bin/python rust/recording/mutation_audit.py            # all mutations
    .venv/bin/python rust/recording/mutation_audit.py --list     # names only
    .venv/bin/python rust/recording/mutation_audit.py lead_in    # one, by substring

Exit code is the number of mutations the gate failed to catch.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UNITS = REPO / "rust" / "recording" / "units"
ADAPTERS = REPO / "rust" / "recording" / "adapters.py"

# Runs a whole recording in one interpreter inside the mutated tree. sys.modules
# is process-wide, so the mutant and the original cannot share one.
RUNNER = r'''
import importlib, json, sys

def decode(value):
    """Undo the recording's JSON encoding of values JSON cannot hold."""
    if isinstance(value, dict):
        if "$object" in value:
            cls = CLASSES[value["$object"]]
            return cls(**{k: decode(v) for k, v in value["attrs"].items()})
        if "$bytes" in value:
            return bytes(value["$bytes"])
        if "$tuple" in value:
            return tuple(decode(v) for v in value["$tuple"])
        if "$num" in value:
            return float(value["$num"])
        if "$float" in value:
            return float(value["$float"])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value

# Resolve the recorded dataclasses by name, the way the port must.
from stt2lrc import align, audio, lines, lrc, lyrics, romaji, script
CLASSES = {}
for mod in (align, audio, lines, lrc, lyrics, romaji, script):
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and hasattr(obj, "__dataclass_fields__"):
            CLASSES.setdefault(name, obj)

# Two kinds of recording: some call an adapter (rust/recording/adapters.py),
# others call the unit directly. Dispatch per case, so a unit recording is
# never quietly run through the adapter module.
import adapters as adapter_mod

# The whole suite arrives as a JSON array, one result line out per case.
for case in json.loads(sys.stdin.read()):
    args = decode(case.get("args", []))
    kwargs = decode(case.get("kwargs", {}))

    fn = None
    if hasattr(adapter_mod, case["fn"]):
        fn = getattr(adapter_mod, case["fn"])
    else:
        for mod in (align, audio, lines, lrc, script, romaji, lyrics):
            if hasattr(mod, case["fn"]):
                fn = getattr(mod, case["fn"])
                break
    if fn is None:
        print(json.dumps({"error": "NoSuchFunction: " + case["fn"]}))
        continue

    try:
        result = fn(*args, **kwargs)
        print(json.dumps({"ok": result}, default=str))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}))
'''

# (label, module, old source, new source, recording that must catch it)
MUTATIONS = [
    # --- lines -----------------------------------------------------------
    (
        "lines: lead_in rounded away instead of subtracted",
        "lines",
        "start=max(min(word.start for word in group) - lead_in, 0.0),",
        "start=max(round(min(word.start for word in group)) - lead_in, 0.0),",
        "adapters",
    ),
    (
        "lines: collapse_repeats off by one",
        "lines",
        "if run >= limit:",
        "if run > limit:",
        "adapters",
    ),
    (
        "lines: segment end stops being the group maximum",
        "lines",
        "end=max(word.end for word in group),",
        "end=group[-1].end,",
        "adapters",
    ),
    (
        "lines: the 0.0 floor is dropped, so lead_in can go negative",
        "lines",
        "start=max(min(word.start for word in group) - lead_in, 0.0),",
        "start=min(word.start for word in group) - lead_in,",
        "adapters",
    ),
    # --- units gated by their own recording, not by adapters --------------
    # These four return plain values the tool's encoder reads exactly, so their
    # own recordings are the gate. The audit must prove those have teeth too,
    # otherwise "the adapter layer is the weak spot" is only half a claim.
    (
        "script: NFKC folding removed",
        "script",
        'normalised = to_hiragana(unicodedata.normalize("NFKC", text))',
        "normalised = to_hiragana(text)",
        "script",
    ),
    (
        "lyrics: CRLF is not normalised before splitting",
        "lyrics",
        'raw = text.replace("\\r\\n", "\\n").replace("\\r", "\\n").lstrip("\\ufeff").split("\\n")',
        'raw = text.lstrip("\\ufeff").split("\\n")',
        "lyrics",
    ),
    # --- lrc -------------------------------------------------------------
    (
        "lrc: centiseconds rounds half-away-from-zero",
        "lrc",
        "cs = math.floor(seconds * 100.0 + 0.5)",
        "cs = int(round(seconds * 100.0))",
        "lrc adapters",
    ),
    (
        "lrc: compose emits CRLF",
        "lrc",
        'body = "\\n".join(',
        'body = "\\r\\n".join(',
        "adapters",
    ),
    (
        "align: autojunk flipped on (ADR-014 says align must pass autojunk=False)",
        "align",
        "difflib.SequenceMatcher(None, lyric, asr, autojunk=False)",
        "difflib.SequenceMatcher(None, lyric, asr)",
        "adapters",
    ),
    (
        "romaji: autojunk flipped off (ADR-014 says it uses the default True)",
        "romaji",
        "difflib.SequenceMatcher(None, left, right).ratio()",
        "difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()",
        "romaji",
    ),
    # --- align -----------------------------------------------------------
    (
        "align: coverage is not rounded to 4 places",
        "align",
        "coverage=round(coverage, 4),",
        "coverage=coverage,",
        "adapters",
    ),
]

VENV_BIN = REPO / "python" / ".venv" / "bin"


def case_env(tree: Path) -> dict:
    """The environment a recording needs: the venv's fugashi/numpy on PATH.

    Without this `romaji` records `ModuleNotFoundError: No module named
    'fugashi'` for every case and `align` loses numpy, which `replay.sh` treats as
    a hard failure for exactly this reason. The mutant tree shadows `stt2lrc`
    through PYTHONPATH; everything else comes from the venv.
    """
    return {
        "PYTHONPATH": str(tree),
        "PATH": f"{VENV_BIN}:/usr/bin:/bin",
        "HOME": "/tmp",
        "LD_LIBRARY_PATH": "",
    }


def load_cases(recording: str) -> list[dict]:
    path = UNITS / recording / "cases.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


def _canon(value):
    """Undo the recording's JSON encoding so it compares with a live result.

    The recorder cannot put a float that JSON rejects (`Infinity`, `-0`) in a
    case literally, and it prefers a string for a float that would round, so it
    writes `{"$num": "Infinity"}` and `{"$float": "1.0"}`. A live result comes
    back as a plain number. Canonicalise both sides to the same shape, or the
    comparison reports differences that are only encodings.
    """
    if isinstance(value, dict):
        if "$num" in value:
            return _canon(float(value["$num"]))
        if "$float" in value:
            return _canon(float(value["$float"]))
        if "$repr" in value:
            return {"$repr": value["$repr"]}
        if "$bytes" in value:
            return {"$bytes": [_canon(v) for v in value["$bytes"]]}
        if "$tuple" in value:
            # A recorded tuple is a list once it has been through JSON.
            return [_canon(v) for v in value["$tuple"]]
        return {k: _canon(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_canon(v) for v in value]
    # NaN != NaN, so two identical NaN results would read as a difference.
    # Compare it as the string it prints as; same for the infinities.
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return _nonfinite(value)
    if isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"):
        # `json.loads(..., parse_constant=str)` yields these spellings.
        return _nonfinite(float(value))
    return value


def _nonfinite(value: float) -> str:
    """One spelling for a non-finite float, whichever side it came from."""
    if value != value:
        return "nan"
    return "inf" if value > 0 else "-inf"


def expected(case: dict) -> dict | None:
    """What the recording says the answer is, or None if it says nothing.

    A case whose result contains `{"$repr": ...}` holds the type name, not the
    value: the recorder could not read the slots dataclass. Such a case passes
    against any implementation that returns *something*, so counting it as a
    reproduced case (or as a caught mutation) would inflate the result. Drop it.
    """
    if "error" in case:
        return {"error": case["error"]}
    if '"$repr"' in json.dumps(case.get("ok")):
        return None
    return {"ok": _canon(case["ok"])}


def run_cases(tree: Path, cases: list[dict], env: dict) -> list[str]:
    """Run a whole recording in one interpreter, one result line per case."""
    if not cases:
        return []
    proc = subprocess.run(
        [sys.executable, "-c", RUNNER],
        input=json.dumps(cases),
        capture_output=True, text=True, cwd=str(tree), env=env,
    )
    lines = [ln for ln in proc.stdout.split("\n") if ln.strip()]
    if len(lines) != len(cases):
        # A crash mid-run would silently shift every later result onto the wrong
        # case, so refuse rather than compare misaligned data.
        raise SystemExit(
            f"runner produced {len(lines)} results for {len(cases)} cases:"
            f"\n{proc.stderr[-2000:]}"
        )
    return lines


def same(got: str, want: dict | None) -> bool:
    """Did a run reproduce the recording? Compares data, not encodings."""
    if want is None:
        return True  # nothing to reproduce; excluded from the counts
    try:
        parsed = json.loads(got, parse_constant=str)
    except json.JSONDecodeError:
        return False
    return _canon(parsed) == want


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for label, *_ in MUTATIONS:
            print(label)
        return 0
    only = [a for a in argv if not a.startswith("-")]
    chosen = [m for m in MUTATIONS if not only or any(o in m[0] for o in only)]
    if not chosen:
        print(f"no mutation matches {only}")
        return 1

    failures = 0

    # Control: the unmutated original must reproduce every recording exactly.
    # Without this, "caught" could mean the harness is broken rather than the
    # gate being sharp, so a mutant is only believed if the baseline is clean.
    baseline = {}
    for recording in sorted({r for m in chosen for r in m[4].split()}):
        with tempfile.TemporaryDirectory(prefix="stt2lrc-base-") as tmp:
            tree = Path(tmp)
            shutil.copytree(REPO / "python" / "src" / "stt2lrc", tree / "stt2lrc")
            shutil.copy(ADAPTERS, tree / "adapters.py")
            env = case_env(tree)
            cases = load_cases(recording)
            comparable = [c for c in cases if expected(c) is not None]
            got = run_cases(tree, comparable, env)
            bad = sum(
                1 for case, out in zip(comparable, got)
                if not same(out, expected(case))
            )
            baseline[recording] = (bad, len(comparable), len(cases) - len(comparable))
            if bad:
                print(f"BASELINE BROKEN: {recording} {bad}/{len(comparable)} differ with no mutation")
                failures += 1
    for recording, (bad, total, vacuous) in baseline.items():
        note = f"  ({vacuous} $repr cases excluded)" if vacuous else ""
        print(f"baseline {recording}: {total - bad}/{total} reproduced{note}")
    print()

    print(f"{'result':7s} {'differed':>12s}  mutation")
    print("-" * 78)
    for label, module, old, new, recordings in chosen:
        total_differed = 0
        total_cases = 0
        skipped = False
        for recording in recordings.split():
            with tempfile.TemporaryDirectory(prefix="stt2lrc-mut-") as tmp:
                tree = Path(tmp)
                shutil.copytree(REPO / "python" / "src" / "stt2lrc", tree / "stt2lrc")
                shutil.copy(ADAPTERS, tree / "adapters.py")

                target = tree / "stt2lrc" / f"{module}.py"
                text = target.read_text("utf-8")
                if old not in text:
                    print(f"SKIP    {'-':>12s}  {label}\n        pattern not found (the original changed)")
                    skipped = True
                    failures += 1
                    break
                target.write_text(text.replace(old, new, 1), "utf-8")

                env = case_env(tree)
                cases = load_cases(recording)
                comparable = [c for c in cases if expected(c) is not None]
                total_cases += len(comparable)
                got = run_cases(tree, comparable, env)
                for case, out in zip(comparable, got):
                    if not same(out, expected(case)):
                        total_differed += 1
        if skipped:
            continue

        if total_differed:
            print(f"caught  {total_differed:>5d}/{total_cases:<6d}  {label}")
        else:
            print(f"MISSED  {0:>5d}/{total_cases:<6d}  {label}  <- gate has no teeth here")
            failures += 1

    print("-" * 78)
    print(f"{len(chosen) - failures}/{len(chosen)} mutations caught")
    return failures


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
