"""Turn a unit's recorded arguments into `rust/recording/adapters.py` cases.

`align`, `lines` and `lrc.parse` return `@dataclass(slots=True)` values, which
`rust-anything record` encodes as a bare `{"$repr": "Segment"}` — the type name,
not the value. `rust/recording/adapters.py` wraps those results as plain dicts so
every field is recorded and compared.

This script reuses the *arguments* the unit recorder already collected (the
generated spread plus every call the pytest suite made), so switching to the
adapters changes only how the result is written down, never what was exercised.

Functions that already return plain values (`lrc.compose`, `lrc.validate`, …)
are left alone: they have their own recordings, which keep the original's own
exception text on a trap argument.

Normally `make-inputs.py` calls `rewrite_recordings()`; this CLI exists to inspect
what one recording contributes on its own.

    .venv/bin/python rust/recording/to-adapter-inputs.py \\
        --cases rust/recording/units/lines/cases.jsonl \\
        --out /tmp/opencode/lines-adapter.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# unit function -> the adapter that returns its result as plain data
#
# `lrc.read` and `lrc.write` are deliberately absent: their arguments are
# relative paths and `Line` objects from the generator, which is exactly what
# made the recording depend on leftover files in the crate directory. Both get
# hand-authored cases at absolute fixture paths in `make_inputs.py` instead.
FIELDS = {
    "build_lines": "build_lines_fields",
    "collapse_repeats": "collapse_repeats_fields",
    "align": "align_fields",
    "parse": "parse_fields",
}


def read_cases(path: Path) -> list[dict]:
    """Every case in a recording.

    `split("\\n")`, not `splitlines()`: a recorded string can itself hold a
    character `str.splitlines` treats as a break (U+2028, U+0085, \\x0b…), which
    would cut one JSON value in half.
    """
    out = []
    for line in path.read_text("utf-8").split("\n"):
        if line.strip():
            out.append(json.loads(line))
    return out


# The `$object` class each adapter expects its first argument to hold. A
# generated case can pass a plain string or number where a dataclass belongs
# (`build_lines(["a:b:c"])`), which the original rejects with a `TypeError` —
# that trap belongs to the unit's own recording, not to the adapter's, where
# every case would just repeat the same `AttributeError`.
FIRST_ARG = {
    "build_lines_fields": "Word",
    "collapse_repeats_fields": "Segment",
    "align_fields": "Word",
}


def accepts_shapes(case: dict) -> bool:
    """Whether a derived case passes the adapter arguments of the right shape."""
    name = case["fn"]
    args = case.get("args") or []
    want = FIRST_ARG.get(name)
    if want is None:
        return True
    if not args or not isinstance(args[0], list):
        return False
    objects = [a for a in args[0] if isinstance(a, dict) and "$object" in a]
    # An empty list is meaningful (`build_lines([])`), anything else must be objects.
    if not args[0]:
        return True
    if len(objects) != len(args[0]):
        return False
    if any(a.get("$object") != want for a in objects):
        return False
    if name == "align_fields":
        # `lines` is the second argument, and must be a list of strings
        if len(args) < 2 or not isinstance(args[1], list):
            return False
        if any(not isinstance(x, str) for x in args[1]):
            return False
    return True


def rewrite_recordings(paths, skipped: list[int] | None = None) -> list[dict]:
    """Adapter cases built from the arguments in `paths`, de-duplicated in order."""
    seen: set[str] = set()
    out: list[dict] = []
    left = 0
    for path in paths:
        for case in read_cases(Path(path)):
            adapter = FIELDS.get(case.get("fn"))
            if adapter is None:
                left += 1
                continue
            # Arguments cross unchanged: the adapter forwards them to the unit, so
            # a trap argument still raises the original's own exception.
            capped = {"fn": adapter, "args": case.get("args", [])}
            if case.get("kwargs"):
                capped["kwargs"] = case["kwargs"]
            if not accepts_shapes(capped):
                left += 1
                continue
            key = json.dumps(capped, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            out.append(capped)
    if skipped is not None:
        skipped.append(left)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", action="append", required=True)
    parser.add_argument("--out", required=True)
    opts = parser.parse_args()

    left: list[int] = []
    out = rewrite_recordings(opts.cases, left)
    if not out:
        raise SystemExit("no dataclass-returning calls found in the given recordings")

    Path(opts.out).write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in out) + "\n", "utf-8"
    )
    counts: dict[str, int] = {}
    for case in out:
        counts[case["fn"]] = counts.get(case["fn"], 0) + 1
    print(f"{len(out)} adapter cases -> {opts.out}")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    if left and left[0]:
        print(f"  ({left[0]} calls return plain values; left on their own recording)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
