# Handoff — Wave A and the ML sidecar done, next is wiring and Wave B

Read `MAP.md` first for the plan; this file is only the state, the traps that cost
time, and what to do next.

## Where things stand

Phase 0, Wave A and the ML sidecar are done. `rust/app` (the front door) exists and
replays every recorded case through the original; `rust/sidecar` owns the three GPU
ops.

| Gate | Command | Result |
| --- | --- | --- |
| CLI | `./rust/app-cases/replay.sh` | 253/253 |
| HTTP | `./rust/app-cases/replay.sh` | 284/284, fallback rate 100% |
| Units | `./rust/recording/replay.sh` | 4,866 cases, all `unchanged` |
| Teeth | `.venv/bin/python rust/recording/mutation_audit.py` | 11/11 caught |
| Sidecar | `cd rust/sidecar && PYTHONPATH=. .venv/bin/python -m pytest tests -q` | 27/27 |

Ported, gated and benchmarked:

| Unit | Crate gate | Adapter gate | Bench |
| --- | --- | --- | --- |
| `script` | 1009/1009 | — | 14.97x (6/6 functions) |
| `lrc` | 901/901 | 221/221 | 1.89x (5/5 functions) |
| `lyrics` | 345/345 | — (returns `list[str]`) | 1.89x (2/3) |
| `lines` | 323/323 | 287/287 | 1.40x (1/2) |

`lyrics` beyond its recording: 72,219 decode samples (every byte, every pair, the
real corpus, cp932/EUC-JP re-encodings and random mutations) against Python's
`parse_bytes`, 0 mismatches.

The ML sidecar (`rust/sidecar`) is a *move* of `transcribe.py`, not a rewrite:

| Fact | Value |
| --- | --- |
| Slim venv | 5.4 GB against the dev environment's 7.6 GB (~2.2 GB of unused wheels) |
| Parity | `separate`, `detect_language`, `transcribe` byte-identical to the dev venv |
| Seeded stem | `cbbabd04…` for `clip25.mp3` on both venvs, and on every rerun |
| Offline | all three ops run under `HF_HUB_OFFLINE=1`, cold start 1.5 s |
| Protocol tests | 27: framing, stdout guard, error types, daemon, heartbeat, busy |
| Parity tests | 5 `slow` tests against the app's own `transcribe.py` |

Nothing is wired into `rust/app` yet — every unit is still a PyO3 crate, and the
front door answers everything through the original. The sidecar has no Rust client
yet either.

## What to do next

1. **Sidecar client in Rust** — the other half of the pipe. Spawn
   `rust/sidecar/.venv/bin/python -m stt2lrc_sidecar`, wait for `ready`, keep the
   child warm, restart on 45 s of silence, serialise requests. `rust/research/
   sidecar-protocol.md` §6 is the client spec. No Rust type for the reply exists yet.
2. **Wave A wiring**: `rust-anything app wire . <unit> --route .../--command ...`
   for `script`, `lrc`, `lyrics`, `lines`; replay both halves after each.
3. **Wave B**: `align` (DP + difflib fallback; read `rust/research/align-semantics.md`)
   and `romaji` (lindera + UniDic; read `rust/research/lindera-unidic.md`). If the
   recorded romaji cases cannot be reproduced, stop and ask about ADR-003's sidecar
   fallback.
4. **Wave C**: `audio` → `jobs` → `cli` → `api`.
5. **Lift** (`rust-anything app lift`) once the fallback rate is 0 and every unit
   passes gate; then `rust/cutover.sh` (Podman).

## Traps that cost real time

These are the ones a resuming session would otherwise rediscover.

- **`rust-anything refresh` is destructive on a hand-written boundary.** It
  regenerates `src/lib.rs` *and* `python/<pkg>/__init__.py` from `port.rs`
  signatures. On `lrc-rs`, `lyrics-rs` and `lines-rs` that deletes `Line` /
  `Segment` / `write` / the marker-dict decoding. `gate`'s size check skips
  `lib.rs` (it is in the generator's `GENERATED` list), so only the recordings
  protect it. Never run `refresh` on those crates.
- **`rust-anything build` hard-fails when the `.so` is older than the sources** —
  "is older than the crate's sources, so diff would test the previous port". Build
  the crate before `build`.
- **`rust-anything diff` reads `cases.jsonl` from the crate dir**, not from
  `rust/recording/units/<unit>/`. Copy it in (`cp rust/recording/units/<u>/cases.jsonl
  rust/<u>-rs/cases.jsonl`) after re-recording.
- **`rust-anything` holds one recording config per repo** and `replay` branches on
  `config.http.is_some()`. A CLI+HTTP app cannot have both live. Solved by keeping
  `rust-anything.{cli,http}.json` and swapping them in `rust/app-cases/replay.sh`.
- **`--from-tests` replaces `--inputs` and the generated cases**, it does not add
  to them. Pass `--count` in the same invocation.
- **A slots dataclass records as its type name** (ADR-015), so a `$repr` case is
  non-probative by design. `rust/recording/check_rust.py` replays the adapter
  recording against the built module; that is the real value gate for `lrc` and
  `lines`. Its `UNITS_WITH_ADAPTER_GATE` entries carry function prefixes so one
  unit cannot pass behind another unit's cases.
- **Relative paths in a recording make it non-deterministic.** Worse: any leftover
  file at the repo root makes `parse_path("x")` succeed, which is why the recording
  left ~32 junk files there and `lyrics` diffed 317/345 until they were deleted.
- **Python's `\s` / `str.isspace()` includes `\x1c`–`\x1f`**, which the `regex`
  crate's `\s` (White_Space) does not. Every ported pattern spells
  `[\s\u{1c}-\u{1f}]` explicitly.
- **Python's `isalpha`/`isalnum` are general category `L*`/`L*+N*`**, not Rust's
  `Alphabetic` derived property. Devanagari `ि` (Mc) is the case that separates
  them; `unicode-general-category` is the fix. NFKC also decomposes `²`→`2` and
  `Ⅻ`→`xii` *before* the filter.
- **No crate reproduces Python's cp932/EUC-JP.** `encoding_rs` is WHATWG (wrong
  `a1c1`), the `encoding` crate matches the mapping but not the acceptance rules.
  Tables are generated from Python by `rust/lyrics-rs/tables.py` into
  `data/{cp932,euc_jp}.bin`. Row base is `PAIRS = 512 + 256`.
- **`gate`'s size check counts test code** (`rust <= 3.0 * python + 50`), and it is
  meant to. Don't move tests to escape it; fold duplication instead (the two
  `lyrics` decoders became one `tables::decode`).
- **`gate`'s panics check** flags `.unwrap()`/`.expect(`/`panic!`/`unreachable!`
  in `port.rs` for any function with a recorded error. Silence a genuine invariant
  with `// INFALLIBLE: <why>` on or directly above the line.
- **`harness_py.py` sends a dataclass argument as `{"$object", "attrs"}`** and the
  diff harness cannot rebuild the class, so it hands the marker over verbatim. A
  hand-written boundary must accept that shape itself (done in `lrc-rs` and
  `lines-rs`).
- **`check_rust.py` must split on `"\n"` only** — `str.splitlines()` also splits
  U+2028, U+0085 and `\x1c`–`\x1f`, which occur inside recorded JSON strings.
- **`lrc._centiseconds` is `floor(x*100 + 0.5)`** (half-up toward +∞, not
  half-away-from-zero as its docstring says); `format_timestamp(1e21)` needs
  decimal digits carried, not a fixed-width int.
- **`autojunk` is inverted between call sites**: `align.py:447` passes
  `autojunk=False`, `romaji.py:217` uses the default `True` (ADR-014).
- **A lock around the *work* silently kills the heartbeat.** The sidecar's reader
  thread must keep writing heartbeats while a worker runs inference; holding a
  shared lock across `handle_line` made the heartbeat block for the length of the
  song, and Rust reads 45 s of silence as a dead child. Serialise *writes*
  (`Writer.lock`), never the work.
- **Write the reply *after* clearing `busy`, not before.** A client sends its next
  request the instant it reads a reply; a reply written first leaves `busy` set in
  the window between, and the next request gets `Busy` at a genuinely idle moment.
  Build the reply, clear `busy`, then send. Found as a flaky 1-in-40 failure.
- **`select` on `sys.stdin` and `sys.stdin.readline()` disagree.** `readline()` may
  buffer a second line that `select` can no longer see (nothing left in the kernel),
  so a request arriving in the same pipe chunk is ignored until a later write wakes
  it. Read fd 0 with `os.read` and frame lines in the daemon.
- **`huggingface_hub.constants` needs `import huggingface_hub.constants`** —
  `import huggingface_hub` alone leaves it unbound. `faster_whisper.utils._download`
  is not importable in 1.2.1 either. Probe the cache by following
  `snapshots/<commit>/<filename>`, since a half-finished download has blobs but no
  snapshot entry.
- **The sidecar venv must be pinned at the patch level.** `av` 18.1.1 vs 18.1.0 is
  the decoder that produces the WAV both sides separate; numpy 2.5.5 vs 2.5.4 came
  in unpinned. With `av==18.1.0`/`numpy==2.5.4` the stem digest and every word match.
- **`100vw` was a real bug** in `web/index.html:1131`, now fixed. Headless Chrome
  gives overlay scrollbars, so overflow probes hid it.
- **`http-index-html` records `GET /` body = `web/index.html` verbatim**, so any
  page edit fails the HTTP gate 283/284 until re-recorded.
- Building the PyO3 `.so` for a Python-side check needs a manual copy:
  `cp rust/<u>-rs/target/debug/lib<u>_rs.so rust/<u>-rs/python/<u>_rs/_native$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")`.

## Local environment quirks

- `.venv` is 7.6 GB; `torch 2.6.0+cu124` sees the RTX 3070 even though there is no
  `nvidia-smi` and no `/dev/nvidia*`.
- Chrome is not on `PATH`. Use
  `CHROME=/home/faiz/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell`,
  write `.mjs` (not `.cjs`), and launch on a fixed port with `sleep 3` before
  connecting — the ports race.
- The dev server runs at `http://127.0.0.1:8123/`.
- `web/index.html` has three protected JS blocks (`modes:`, `pairs:`, the head
  script). Two test files slice and execute them verbatim; they must stay
  byte-identical.
- Recording needs `PATH=<venv>/bin:$PATH PYTHONPATH=<repo>/src`;
  `replay.sh` fails on `ModuleNotFoundError`.
