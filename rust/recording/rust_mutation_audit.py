"""Does the alignment gate actually constrain the Rust port?

`mutation_audit.py` proves the *recordings* have teeth: it breaks the Python original and
checks that replaying catches it. That is half the claim. The other half is that a wrong
Rust port fails the gate, and a port can be wrong in ways the original never was — a
tie-break flipped, a guard off by one, a rounding rule guessed.

So this mutates `rust/align-rs/src/port.rs`, rebuilds, and runs **both** gates: the
adapter corpus (`check_rust.py`, the cases that compare *values* rather than `$repr`) and
the crate's own `cargo test`. Every mutation must be caught by one of them; a mutation
neither catches marks a rule the crate does not pin. Two entries are proven no-ops and
report as such instead of counting against the score (see `NO_OPS`).

Run it with the dev venv, which has numpy and fugashi:

    python/.venv/bin/python rust/recording/rust_mutation_audit.py

It edits the crate in place and restores it, so it must not run while another build is in
flight. Exit code is the number of mutations that survived.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CRATE = REPO / "rust" / "align-rs"

# The unmutated gate takes a few seconds; a run that outlives this is hung, which
# is a caught mutation (see `gate`).
GATE_TIMEOUT = 180.0

# A release build of the crate; a mutation that makes rustc loop is also caught.
BUILD_TIMEOUT = 600.0
PORT = CRATE / "src" / "port.rs"
CHECK = REPO / "rust" / "recording" / "check_rust.py"
VENV_BIN = REPO / "python" / ".venv" / "bin"

# The mutations that are no-ops: they cannot be caught by any recording, so they are
# reported as no-ops rather than as survivors, and the score is over the rest. Kept in
# the list so the measurement stays visible.
#
# * "confidence is rounded half away from zero" edits both arms with `+ 0.0` and adds
#   zero regardless of sign, so it is the identity function.
# * "the block path ignores the sentinel ordering (no sort)" is the identity *in this
#   codebase*: `found` is sorted only to drive the adjacent-block merge loop, and
#   `map_with_blocks` paints every `(a, b, size)` into `mapping` independently, so the
#   order of `found` cannot change the result. Verified two ways: 1,192,464 short pairs
#   and 20,000 random pairs up to 200 chars produced identical mappings unsorted, and
#   removing the sort from the Rust port still passed every adapter case of the time.
NO_OPS: set[str] = {
    "confidence is rounded half away from zero",
    "the block path ignores the sentinel ordering (no sort)",
}

# (label, old source, new source). Each must change at least one recorded case.
MUTATIONS: list[tuple[str, str, str]] = [
    (
        "substitution cost wrong (10 -> 11)",
        "pub const SUB: i32 = 10;",
        "pub const SUB: i32 = 11;",
    ),
    (
        "gap cost wrong (12 -> 10)",
        "pub const GAP: i32 = 12;",
        "pub const GAP: i32 = 10;",
    ),
    (
        "the coverage run length is 2 instead of 3",
        "pub const COVERAGE_RUN: usize = 3;",
        "pub const COVERAGE_RUN: usize = 2;",
    ),
    (
        "the DP guard is off by one row of cells",
        "if cells <= MAX_DP_CELLS as u128 {",
        "if cells < MAX_DP_CELLS as u128 {",
    ),
    (
        "a tie in the DP prefers the upward move",
        "direction[j] = if diagonal <= upward { 0 } else { 1 };",
        "direction[j] = if diagonal < upward { 0 } else { 1 };",
    ),
    (
        "the running minimum is exclusive instead of inclusive",
        "if running < shifted {",
        "if running <= shifted {",
    ),
    (
        "clusters are not rejoined across a short breath",
        "        && gap_between(mapping, words, owners, end, clusters[position + 1].0)? <= EXTEND",
        "        && gap_between(mapping, words, owners, end, clusters[position + 1].0)? > EXTEND",
    ),
    (
        "the densest cluster loses to the first one",
        "        if key_is_greater(&key, &best_key) {",
        "        if false && key_is_greater(&key, &best_key) {",
    ),
    # A no-op kept to record the measurement honestly: `+ 0.0` in both arms and a
    # branch that adds zero either way leaves the value identical, so this cannot be
    # caught by any case. It is excluded from the denominator rather than deleted,
    # because deleting it would turn the audit from a measurement into a scoreboard.
    (
        "confidence is rounded half away from zero",
        "    format!(\"{value:.digits$}\").parse::<f64>().unwrap_or(value)",
        "    format!(\"{value:.digits$}\").parse::<f64>().unwrap_or(value + 0.0) + if value > 0.0 { 0.0 } else { 0.0 }",
    ),
    (
        "coverage is reported to 3 places instead of 4",
        "coverage: round_half_even(coverage, 4),",
        "coverage: round_half_even(coverage, 3),",
    ),
    (
        "the lead-in is added instead of subtracted",
        "            start -= lead_in;",
        "            start += lead_in;",
    ),
    (
        "the minimum line gap is dropped",
        "        if start < previous + MIN_LINE_GAP {",
        "        if false {",
    ),
    (
        "a line's end no longer respects the minimum duration",
        "        let end = py_max(words[last].end()?, start + MIN_DURATION);",
        "        let end = words[last].end()?;",
    ),
    (
        # Disabling the condition, not the assignment: mutating the body while
        # leaving `changed = true` makes `release_borrowed_words`' outer loop spin
        # forever, which is a hang rather than a failing gate. `false &&` is the
        # same behavioural change with a terminating loop.
        "borrowed words are never released",
        "                if fits[index].first_word <= fits[other].last_word {",
        "                if false && fits[index].first_word <= fits[other].last_word {",
    ),
    (
        "an emptied sheet still reads the audio",
        "    if lines.is_empty() {\n        return Ok(Alignment {",
        "    if false {\n        return Ok(Alignment {",
    ),
    (
        "difflib's strict tie-break becomes non-strict",
        "                if run > bestsize {",
        "                if run >= bestsize {",
    ),
    (
        "the block path ignores the sentinel ordering (no sort)",
        "    found.sort_unstable();",
        "    // found.sort_unstable();",
    ),
    (
        "the lyric fold keeps Latin text unlowercased",
        "        let folded = fold(sound_form(line, sound)?)?;",
        "        let folded = sound_form(line, sound)?;",
    ),
]


def build() -> bool:
    """Rebuild the crate. Returns False when it does not compile, which is a caught mutation."""
    result = subprocess.run(
        ["rust-anything", "build", str(CRATE)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=BUILD_TIMEOUT,
    )
    return result.returncode == 0


def gate(timeout: float = GATE_TIMEOUT) -> tuple[bool, str]:
    """Run the real adapter gate in the dev venv. Returns (passed, output tail).

    The timeout is load-bearing, not tidiness. A mutation can turn a `for` loop's
    body into a no-op without removing the loop, and then the gate does not fail --
    it spins forever. That happened: the "borrowed words are never released"
    mutation rewrote `start = None` to `start = start` while still setting
    `changed = true`, `release_borrowed_words`' `loop { ... if !changed { return } }`
    never terminated, and the audit sat at 99.9% CPU for 25 minutes with no output.
    A hang is a caught mutation: the port does not reproduce the original, and it is
    reported as such rather than waited on.
    """
    try:
        result = subprocess.run(
            [str(VENV_BIN / "python"), str(CHECK), "align"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, [f"the gate did not finish within {timeout:.0f}s"]
    return result.returncode == 0, (result.stdout + result.stderr).strip().splitlines()[-1:]


def crate_tests(timeout: float = GATE_TIMEOUT) -> bool:
    """Run the crate's own `cargo test`. True when it passes.

    The adapter gate is not the only gate on this crate. Its unit tests pin rules
    that no recording can reach -- the empty-sheet guard, which `lib.rs` checks
    again before calling the port, and difflib's tie-break between two mappers
    whose outputs the recordings happen not to distinguish. Measuring only the
    adapter gate therefore reports a survivor where the rule is in fact pinned,
    just by a different gate. Both are run so the number describes the crate.
    """
    try:
        result = subprocess.run(
            ["cargo", "test", "--quiet"],
            cwd=CRATE,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def main() -> int:
    original = PORT.read_text("utf-8")
    backup = PORT.with_suffix(".rs.bak")
    shutil.copy2(PORT, backup)

    # The unmutated port must pass, or every result below is meaningless.
    if not build():
        print("the unmutated port does not build; fix that first")
        return 99
    passed, tail = gate()
    if not passed:
        print(f"the unmutated port fails its own gate: {tail}")
        return 99
    if not crate_tests():
        print("the unmutated port fails its own `cargo test`; fix that first")
        return 99
    print("baseline passes (adapter gate + crate tests)\n")

    survived = 0
    try:
        for index, (label, old, new) in enumerate(MUTATIONS, 1):
            text = original
            if old not in text:
                print(f"SKIP    {index:>2}. {label}")
                print("        pattern not found (port.rs changed)")
                survived += 1
                continue
            PORT.write_text(text.replace(old, new, 1), "utf-8")
            compiled = build()
            if not compiled:
                print(f"caught  {index:>2}. {label}   (does not compile)")
                continue
            passed, tail = gate()
            if passed:
                if label in NO_OPS:
                    print(f"NO-OP   {index:>2}. {label}   (cannot be caught; not scored)")
                elif not crate_tests():
                    print(
                        f"caught  {index:>2}. {label}"
                        "   (the adapter gate misses it; a crate unit test pins it)"
                    )
                else:
                    print(f"MISSED  {index:>2}. {label}   <- neither gate pins this")
                    survived += 1
            elif tail and "did not finish" in tail[0]:
                # A mutation that hangs the gate has changed behaviour; the port no
                # longer does what the original does, which is what the gate asks.
                print(f"caught  {index:>2}. {label}   (the gate hangs, so the behaviour changed)")
            else:
                print(f"caught  {index:>2}. {label}   {tail[0] if tail else ''}")
    finally:
        PORT.write_text(original, "utf-8")
        backup.unlink(missing_ok=True)
        build()

    scored = sum(1 for _, _, _ in [m for m in MUTATIONS if m[0] not in NO_OPS])
    print("-" * 78)
    print(f"{scored - survived}/{scored} Rust mutations caught"
          f"  ({len(MUTATIONS) - scored} no-op excluded)")
    return survived


if __name__ == "__main__":
    # Unbuffered: `python -u rust/recording/rust_mutation_audit.py` shows each
    # mutation as it is caught. Without it stdout is block-buffered into a log file
    # and nothing appears until exit, which is indistinguishable from a hang.
    raise SystemExit(main())
