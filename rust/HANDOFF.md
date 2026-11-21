# Handoff — Phase 0 complete, waiting on one answer

Written at the end of Phase 0. Read `MAP.md` first for the plan; this file is
only the state and what to do next.

## Where things stand

Phase 0 (ground truth) is done. Every gate a port must pass is recorded and green:

| Gate | Command | Result |
| --- | --- | --- |
| CLI | `./rust/app-cases/replay.sh` | 253/253 |
| HTTP | `./rust/app-cases/replay.sh` | 284/284 |
| Units | `./rust/recording/replay.sh` | 4,866 cases, all `unchanged` |
| Teeth | `.venv/bin/python rust/recording/mutation_audit.py` | 11/11 caught |

Nothing in `src/` has changed. `rust/app` does not exist yet.

The gate is not just green, it is *sharp*: ADR-016 records how that was
measured, and why a green recording was not enough to say so.

## The one open decision

**ADR-013** (in `DECISIONS.md`): Demucs is non-deterministic even at `shifts=1`,
because `demucs/apply.py:245` calls `random.randint(0, max_shift)` unseeded.
Measured: the same input file, same machine, 99.1% of samples differ between runs;
22.6% by more than 100/32768. CUDA, CPU, `use_deterministic_algorithms` and
single-thread runs all differ. `random.seed(0)` makes it bit-identical.

Whisper is stable: three runs on one fixed stem gave one hash and 474 words.

Two options: (a) seed it in the sidecar, so the whole app becomes reproducible;
(b) do not seed, keep GPU cases as one-shot fixtures, and scope the byte-for-byte
bar to the text pipeline. The recommendation is (a) — under (b) the app cannot
promise that running the same song twice gives the same `.lrc`, and that is a
defect on its own terms.

## What was learned that is not obvious

These cost real time and are written down where they belong; the list is so a
resuming session does not rediscover them.

- **`rust-anything` holds one recording config per repo** and `replay` branches on
  `config.http.is_some()`. A CLI+HTTP app cannot have both live. Solved by keeping
  `rust-anything.{cli,http}.json` and swapping them in `rust/app-cases/replay.sh`.
- **`--from-tests` replaces `--inputs` and the generated cases**, it does not add
  to them. Pass `--count` in the same invocation.
- **A slots dataclass records as its type name** (ADR-015). The whole `align`/
  `lines`/`lrc`/`audio` gate was vacuous until `rust/recording/adapters.py`.
- **Relative paths in a recording make it non-deterministic**, because `record`
  runs in the crate dir and a `write` case leaves a file behind for the next
  `read` case. All recorded paths are absolute now.
- **A recording made without `fugashi`/`numpy` still "succeeds"** and records
  `ModuleNotFoundError` as the answer for every case. `rust/recording/replay.sh`
  now fails on that string.
- **`lrc._centiseconds` is `floor(x*100 + 0.5)`** — half-up toward +∞, not
  half-away-from-zero as its docstring says. `[-00:01.00]` is accepted by the
  parser. Both are in `rust/research/align-semantics.md` §6 and recorded.
- **`autojunk` is inverted between call sites**: `align.py:447` passes
  `autojunk=False`, `romaji.py:217` uses the default `True`. Past 200 characters
  the ratio collapses 0.95 → 0.05. ADR-014 says copy it, do not fix it.
- **`100vw` was a real bug** in `web/index.html:1131`, now fixed. The Sakuga
  overlay was `width:100vw;height:100vh` while `size()` gives the bitmap
  `innerWidth × innerHeight`; on a classic 15px scrollbar the CSS box is 15px
  wider than the bitmap and every effect is scaled non-uniformly. Headless Chrome
  gives overlay scrollbars, so overflow probes passed and hid it. The glass bar
  uses `width: 100%` for the same reason.
- **A recording can be sharp on one rule and blind on the next**, and only a
  mutation audit shows which. `rust/recording/mutation_audit.py` found four
  holes, the worst being that ADR-014 had *no* case behind it at all; ADR-016
  has the method, the holes, and the rule that `caught 1/N` means "write a
  sharper case", not "gated".
- The Sakuga canvas overlay is `position: fixed; z-index: 2147483000`, so it paints
  **over** the glass bar. Its `paintedBoxes()`/`emptySpot()` use absolute page
  rects, so the sticky bar shifted lettering placement and that was not re-verified
  after the glass change.

## Local environment quirks

- `.venv` is 7.6 GB; `torch 2.6.0+cu124` sees the RTX 3070 even though there is no
  `nvidia-smi` and no `/dev/nvidia*`.
- Chrome is not on `PATH`. Use
  `CHROME=/home/faiz/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell`,
  write `.mjs` (not `.cjs`), and launch on a fixed port with `sleep 3` before
  connecting — the ports race.
- The dev server runs at `http://127.0.0.1:8123/`. Ad-hoc servers were also started
  on 8199 and 8211 during probing and may still be running.
- `web/index.html` has three protected JS blocks (`modes:`, `pairs:`, the head
  script). Two test files slice and execute them verbatim; they must stay
  byte-identical. The pre-glass snapshot for diffing is `/tmp/opencode/index.sakuga.html`.

## Next steps

1. Get the ADR-013 answer.
2. **Checkpoint 0**: present the Phase 0 results and get approval for Wave A.
3. Wave A: four subagents (`script`, `lrc`, `lyrics`, `lines`), each
   bridge → record → port `src/port.rs` → build → `diff` N/N → bench → `app wire`,
   with `replay.sh` after each. In parallel, one subagent builds the ML sidecar
   (it depends on nothing in Waves A/B and Wave C must not wait for it).
