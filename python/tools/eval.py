"""Measure an aligned `.lrc` against the reference: timing error and text drift.

Run it after any change to alignment, windowing or lead-in. Numbers, not vibes.

    python tools/eval.py reference.lrc candidate.lrc
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt2lrc import lrc  # noqa: E402
from stt2lrc.script import fold  # noqa: E402

TARGET_MS = 300


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--texts", action="store_true", help="diff the texts as well")
    args = parser.parse_args(argv)

    reference = lrc.read(args.reference)
    candidate = lrc.read(args.candidate)

    # Japanese originals only: romaji twins share their original's time, so they
    # would count every line twice.
    def originals(lines):
        return [line for line in lines if any(not ch.isascii() for ch in line.text)]

    ref = originals(reference)
    got = originals(candidate)
    print(f"reference {len(ref)} lines · candidate {len(got)} lines")

    if len(ref) != len(got):
        print(f"LINE COUNT DIFFERS by {len(got) - len(ref)}")

    pairs = list(zip(ref, got))
    errors = [abs(a.time - b.time) * 1000 for a, b in pairs]
    if not errors:
        print("nothing to compare")
        return 1

    within = sum(1 for error in errors if error <= TARGET_MS)
    print(
        f"timing  median {statistics.median(errors):.0f} ms · "
        f"mean {statistics.mean(errors):.0f} ms · "
        f"max {max(errors):.0f} ms"
    )
    print(f"within ±{TARGET_MS} ms: {within}/{len(errors)} = {within / len(errors):.0%}")

    worst = sorted(pairs, key=lambda pair: abs(pair[0].time - pair[1].time), reverse=True)[:10]
    print("\nworst lines:")
    for want, have in worst:
        delta = (have.time - want.time) * 1000
        print(f"  {delta:+7.0f} ms  want {lrc.format_timestamp(want.time)} {want.text[:34]}")

    if args.texts:
        hits = sum(1 for a, b in pairs if fold(a.text) == fold(b.text))
        print(f"\ntext identical: {hits}/{len(pairs)} = {hits / len(pairs):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
