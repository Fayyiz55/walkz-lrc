#!/usr/bin/env python3
"""Replay a recorded gate against the Rust port instead of the Python original.

`rust-anything diff` gates whatever the crate itself recorded. For the units whose
results are `@dataclass(slots=True)` that is not enough (ADR-015): the recorder writes
`{"$repr": "Line"}` — a type name — so the crate's own recording cannot see the value.
Those units are gated by `rust/recording/adapters.py`, and nothing else compares that
recording to Rust.

This does. It imports the adapter module with the unit's Python package replaced by the
built PyO3 module, replays every recorded case, and prints the mismatches. The `$object`
markers a recording uses for its arguments are rebuilt into the *original* dataclasses,
so the port sees exactly the argument the original saw.

    rust/recording/check_rust.py lrc                 # one unit
    rust/recording/check_rust.py lrc --crate rust/lrc-rs
    rust/recording/check_rust.py --all

Exit code is the number of mismatches. Needs the venv.

Two limits, both deliberate:

* Only the units listed in UNITS can be checked this way; a unit that keeps its own
  sharp recording does not need it (see the hole table in `recording/README.md`).
* The adapter's *return* shape is what is compared, not the unit's raw result. That is
  the point: it is the shape the app consumes.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UNITS = REPO / "rust" / "recording" / "units"

# unit -> (module name inside stt2lrc, default crate directory, adapter fn prefixes)
#
# The prefixes matter: the recording holds every adapter case in one file, so without a
# filter each unit would report the whole file's total and a unit whose cases all failed
# would still look green behind another unit's passes.
UNITS_WITH_ADAPTER_GATE = {
    "lrc": ("lrc", "rust/lrc-rs", ("parse_fields", "read_fields", "write_fields")),
    "lines": ("lines", "rust/lines-rs", ("build_lines_fields", "collapse_repeats_fields")),
    "align": ("align", "rust/align-rs", ("align_fields",)),
    # `duration_fields` never existed; the adapters define these four. With the wrong
    # name the unit collected zero cases and reported "0/0 match", which is a pass.
    "audio": (
        "audio",
        "rust/audio-rs",
        ("probe_fields", "decode_fields", "preview_fields", "preview_existing_fields"),
    ),
}


def prefixes_of(unit: str) -> tuple[str, ...]:
    """The adapter function prefixes that belong to `unit`."""
    return UNITS_WITH_ADAPTER_GATE[unit][2]


BIG = 2**53


def enc(value):
    """Re-encode a Python value the way the recorder wrote it, for comparison.

    The recorder marks an integral float as `{"$float": "1.0"}` because JSON cannot tell
    `1.0` from `1`. Comparing raw JSON would then report a false mismatch on every whole
    number, so both sides go through this first.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value if -BIG <= value <= BIG else {"$int": str(value)}
    if isinstance(value, float):
        if math.isnan(value):
            return {"$num": "NaN"}
        if math.isinf(value):
            return {"$num": "Infinity" if value > 0 else "-Infinity"}
        if value == 0 and math.copysign(1, value) < 0:
            return {"$num": "-0"}
        return {"$float": repr(value)} if value.is_integer() else value
    if isinstance(value, list):
        return [enc(x) for x in value]
    if isinstance(value, tuple):
        return {"$tuple": [enc(x) for x in value]}
    if isinstance(value, (set, frozenset)):
        return {"$set": sorted((enc(x) for x in value), key=json.dumps)}
    if isinstance(value, (bytes, bytearray)):
        return {"$bytes": list(value)}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: enc(v) for k, v in value.items()}
        return {"$dict": [[enc(k), enc(v)] for k, v in value.items()]}
    if hasattr(value, "__dict__"):
        return {"$object": type(value).__name__, "attrs": enc(vars(value))}
    return {"$repr": type(value).__name__}


def decode(value, classes):
    """Undo the recorder's JSON encoding, building real dataclasses for `$object`."""
    if isinstance(value, list):
        return [decode(x, classes) for x in value]
    if not isinstance(value, dict):
        return value
    if "$object" in value:
        cls = classes.get(value["$object"])
        attrs = {k: decode(v, classes) for k, v in value["attrs"].items()}
        return cls(**attrs) if cls is not None else attrs
    if "$bytes" in value:
        return bytes(value["$bytes"])
    if "$tuple" in value:
        return tuple(decode(x, classes) for x in value["$tuple"])
    if "$num" in value:
        return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf, "-0": -0.0}[
            value["$num"]
        ]
    if "$float" in value:
        return float(value["$float"])
    if "$int" in value:
        return int(value["$int"])
    if "$dict" in value:
        return {decode(k, classes): decode(v, classes) for k, v in value["$dict"]}
    return {k: decode(v, classes) for k, v in value.items()}


def dataclasses_of():
    """Every dataclass the original package defines, by name."""
    import stt2lrc

    found = {}
    for path in sorted((REPO / "python" / "src" / "stt2lrc").glob("*.py")):
        module = importlib.import_module(f"stt2lrc.{path.stem}")
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and hasattr(obj, "__dataclass_fields__"):
                found.setdefault(name, obj)
    del stt2lrc
    return found


def install(unit: str, crate: Path) -> None:
    """Put the crate's package in place of `stt2lrc.<unit>`."""
    module_name = UNITS_WITH_ADAPTER_GATE[unit][0]
    python_dir = crate / "python"
    if not python_dir.is_dir():
        raise SystemExit(f"no built package at {python_dir}; run rust-anything build {crate}")
    sys.path.insert(0, str(python_dir))
    rust_module = importlib.import_module(f"{module_name}_rs")

    import stt2lrc

    sys.modules[f"stt2lrc.{module_name}"] = rust_module
    setattr(stt2lrc, module_name, rust_module)


def replay(unit: str, cases_path: Path, classes: dict) -> int:
    sys.path.insert(0, str(REPO / "rust" / "recording"))
    adapters = importlib.import_module("adapters")
    prefixes = prefixes_of(unit)

    failed = 0
    total = 0
    # Split only on "\n": `splitlines()` also splits on U+2028, U+0085 and \x1c..\x1f, which
    # appear *inside* recorded JSON strings.
    for line in cases_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        case = json.loads(line)
        if not case["fn"].startswith(prefixes):
            continue
        total += 1
        args = decode(case.get("args", []), classes)
        kwargs = decode(case.get("kwargs", {}), classes)
        fn = getattr(adapters, case["fn"], None)
        if fn is None:
            failed += 1
            print(f"- {case['fn']}: no such function in the adapter module")
            continue
        try:
            got = {"ok": enc(fn(*args, **kwargs))}
        except Exception as exc:  # noqa: BLE001 — the original's own error is the expectation
            got = {"error": f"{type(exc).__name__}: {exc}"}
        want = {"error": case["error"]} if "error" in case else {"ok": case.get("ok")}
        # Python's exception types are part of the contract; a message may differ.
        if "error" in want or "error" in got:
            same = (
                "error" in want
                and "error" in got
                and want["error"].split(":", 1)[0] == got["error"].split(":", 1)[0]
            )
        else:
            same = json.dumps(want["ok"], sort_keys=True) == json.dumps(
                got["ok"], sort_keys=True
            )
        if not same:
            failed += 1
            if failed <= 20:
                print(f"- {case['fn']}({json.dumps(case.get('args'))[:90]})")
                print(f"    want: {json.dumps(want, ensure_ascii=False)[:160]}")
                print(f"    got : {json.dumps(got, ensure_ascii=False)[:160]}")
    print(f"{total - failed}/{total} adapter cases match")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unit", nargs="?", help="unit to check")
    parser.add_argument("--crate", help="crate directory (default: rust/<unit>-rs)")
    parser.add_argument("--all", action="store_true", help="every unit with an adapter gate")
    args = parser.parse_args()

    if args.all:
        failed = 0
        for unit, (_, crate, _) in UNITS_WITH_ADAPTER_GATE.items():
            if not (REPO / crate).is_dir():
                print(f"{unit:9} no crate yet, skipped")
                continue
            code = subprocess_check(unit, REPO / crate)
            failed += code
        return failed

    if not args.unit:
        parser.error("give a unit, or --all")
    if args.unit not in UNITS_WITH_ADAPTER_GATE:
        parser.error(f"unknown unit {args.unit!r}; one of {sorted(UNITS_WITH_ADAPTER_GATE)}")
    crate = Path(args.crate) if args.crate else REPO / UNITS_WITH_ADAPTER_GATE[args.unit][1]
    return check(args.unit, crate)


def check(unit: str, crate: Path) -> int:
    classes = dataclasses_of()
    install(unit, crate)
    record = UNITS / "adapters" / "cases.jsonl"
    return replay(unit, record, classes)


def subprocess_check(unit: str, crate: Path) -> int:
    """A fresh interpreter per unit: the package swap is process-wide."""
    import subprocess

    result = subprocess.run(
        [sys.executable, __file__, unit, "--crate", str(crate)],
        cwd=REPO,
        check=False,
    )
    return 1 if result.returncode else 0


if __name__ == "__main__":
    if str(REPO / "python" / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "python" / "src"))
    raise SystemExit(main())
