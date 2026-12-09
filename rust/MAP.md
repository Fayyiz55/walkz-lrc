# Port map — stt2lrc → Rust

A whole-app port of `stt2lrc`. This file is the plan and the claims; the measured
state lives in `PORT_MAP.md` (`rust-anything map --write`) and the last replay
report. Nothing here is copied from the other files — follow the links.

## Goal

One standalone Rust binary that owns the CLI, the HTTP API and the entire text
pipeline, with Demucs and faster-whisper isolated in a small Python sidecar. The
7.6 GB venv leaves the serving path; the sidecar keeps only what the GPU stages
need.

Method: `rust-anything` whole-app flow — `~/.config/opencode/skills/rust-anything/whole-app.md`.
Plan of record: `/home/faiz/.opencode/plan/stt2lrc-rust-port.md` (rev 2).

## Read first, in this order

1. `DECISIONS.md` — ADR-001..029, the source of truth for every choice.
2. `GLOSSARY.md` — the domain's words, so every unit names a thing the same way.
3. `ANALYZE.md` — the generated shape: 13 files, 2,136 lines, 2 units, dependency fit.
4. `research/` — read a topic before porting any unit it covers.
5. `recording/README.md` — how the gates were recorded, and the three ways a
   recording can silently prove nothing.
6. `HANDOFF.md` — only when resuming a stopped session.

## Index of decisions

| ADR | Subject |
| --- | --- |
| 001 | Target shape: Rust app + ML sidecar |
| 002 | ASR engine: faster-whisper stays |
| 003 | Romaji engine: lindera + UniDic in Rust |
| 004 | Equivalence bar: byte-for-byte `.lrc` |
| 005 | Scope: everything but ML stages and the UI file |
| 006 | Checkpoints: stop after each wave |
| 007 | Sidecar lifetime: warm daemon, 60 s idle exit (ADR-065) |
| 008 | On-disk compatibility: cache and upload paths |
| 009 | Whisper batching: opt-in, after cutover |
| 010 | Cutover: direct, Python kept as reference |
| 011 | numpy DP: hand-written in Rust, no `ndarray` |
| 012 | difflib: hand-transcribed `SequenceMatcher` |
| 013 | Demucs seeding: seeded with `random.seed(0)`, chosen at Checkpoint 0 |
| 014 | `autojunk` differs between `align` and `romaji`; copy it, do not fix it |
| 015 | Dataclass results are recorded through a plain-data adapter |
| 016 | Gate strength is proven by a mutation audit; Checkpoint 0 stands |
| 017 | Checkpoints are reported, not gated on approval |
| 018 | One binary, two entry points; pure units are library deps |
| 019 | `to_romaji` stays in the sidecar; `align` is pure Rust |
| 020 | The `align` gate is partial (9/17); `audio`'s gate was vacuous — score superseded by 024 |
| 021 | The lifted binary does not start, import, or proxy to Python |
| 022 | The lift is applied by hand, because `app lift` would rewrite the router |
| 023 | `Containerfile.rust` ships with `/models` as a volume, and a cold volume is a documented first-run step |
| 024 | The mutation audit measures both gates, and the real score is 16/16 |
| 025 | The server binds loopback by default; the container overrides it |
| 026 | The canonical server runs as a Podman quadlet, on the CPU image |
| 027 | CPU and GPU are separate output domains — whisper diverges too, not only Demucs |
| 028 | The align panel has one box per kind, and a second file is refused, not swapped in |
| 029 | The glass needs a static ground field; it is removed for reduced transparency and more contrast |
| 030 | The canonical server is the host binary on the CUDA venv, not the container (10.0x measured) |
| 031 | A job survives a refresh by remembering its id per tab, not by listing jobs |
| 032 | Server text is escaped before `innerHTML`, and both parsers bound their recursion |
| 033 | The tab strip gets its own edge tokens, and the selection capsule owes 3:1 |

## Units

State is `open` | `claimed by <session> <date>` | `done`. A session claims one unit
before starting and marks it done with its gate and replay results.

Every unit below already has its recording and a green replay; what is missing is
the Rust port. Gate column names the recording that actually decides it.

| Unit | Source | Lines | Wave | Gate | State | Notes |
| --- | --- | ---: | --- | --- | --- | --- |
| `script` | `python/src/stt2lrc/script.py` | 56 | A | `units/script` 1009 | done | NFKC, katakana fold, charset tests. 1009/1009, 14.97x |
| `lrc` | `python/src/stt2lrc/lrc.py` | 153 | A | `units/lrc` 897 + `units/adapters` 221 | done | Output contract; no trailing newline. 901/901 + 221/221, 1.89x |
| `lyrics` | `python/src/stt2lrc/lyrics.py` | 78 | A | `units/lyrics` 345 | done | cp932/EUC-JP, lrc/srt stripping. 345/345, 72,219-sample decode sweep |
| `lines` | `python/src/stt2lrc/lines.py` | 192 | A | `units/lines` 323 + `units/adapters` 287 | done | Grouping, split, collapse; pure. 323/323 + 287/287, 1.40x |
| `align` | `python/src/stt2lrc/align.py` | 553 | B | `units/adapters` 177 + `units/align` 190 | done, gate closed | DP + difflib fallback. 190/190 + 177/177, 18.44x. **Mutation audit 16/16** (ADR-024, was 9/17): every mutation is caught by the adapter gate or a crate test |
| `romaji` | `python/src/stt2lrc/romaji.py` | 301 | B | `units/romaji` 1406 | done (sidecar) | lindera has no `feature.kana`; ADR-019 keeps it in Python |
| `audio` | `python/src/stt2lrc/audio.py` | 137 | C | `units/adapters` 13 | done | ffprobe/ffmpeg subprocesses, `preview`. 13/13 byte-exact, 19 unit tests |
| `jobs` | `python/src/stt2lrc/jobs.py` | 440 | C | `app-cases` 537 | done | Engine, stages, cache, romaji branch. 46 unit tests, 28 path cases 0 mismatches |
| `cli` | `python/src/stt2lrc/cli.py` | 172 | C | `app-cases` 537 | done | Three modes. 253/253 CLI replay, 0% fallback |
| `api` | `python/src/stt2lrc/api.py` | 215 | C | `app-cases` 537 | done | axum; 10 routes, 3 upload shapes, DELETE frees the upload (ADR-039). 289/289 HTTP replay, 0% fallback |
| `transcribe` | `python/src/stt2lrc/transcribe.py` | 455 | — | sidecar 42 + 5 slow | done | Moved to `rust/sidecar`; JSON-Lines, seeded (ADR-013). **Gap pass lives in both copies** (ADR-034) |
| `web/index.html` | `web/index.html` | 2,198 | — | keep (asset) | — | Served unchanged by axum. Clear = tab reset + `forget` + DELETE (ADR-038/039) |
| `tools/eval.py` | `tools/eval.py` | 72 | — | keep (dev tool) | — | Stays Python |
| `tools/reference_onsets.py` | `tools/reference_onsets.py` | 143 | — | keep (dev tool) | — | Is each timed reference independent of our own output? Spectral flux plus a shuffled control; 155/90 ms against 399/439 ms (ADR-040/041) |
| `tools/accuracy.py` | `tools/accuracy.py` | 666 | — | keep (dev tool) | — | Three-mode scorecard against `samples/`; 4/6 at 165 ms on both references, target provably unreachable by snapping (ADR-041) |
| `tests/` | `tests/*.py` | — | — | keep (reference) | — | The recording source for every unit |

## Out of scope

- Any Rust reimplementation of Demucs, faster-whisper, CTranslate2 or torch.
- A Rust replacement for `web/index.html`; it is an asset, not code to port.
- Changing the `.lrc` contract, the cache layout, or any HTTP body.
- `tools/eval.py`; it validates the post-cutover `--batched` flag and stays Python.

## Gates

Three recordings, all green, all replayable from the tree:

| Gate | Command | Cases | Covers |
| --- | --- | ---: | --- |
| CLI | `./rust/app-cases/replay.sh` | 253 | The binary end to end, stdout/stderr/exit/files |
| HTTP | `./rust/app-cases/replay.sh` | 289 | Every route, status code and body |
| Units | `./rust/recording/replay.sh` | 4,874 | Each module's functions, value by value |

`rust-anything` keeps exactly one recording config per repo and the CLI and HTTP
halves need different `run` commands, so both live as
`rust/app-cases/rust-anything.{cli,http}.json` and `replay.sh` swaps the live
config in before each half.

**Pass `--build` to gate the Rust binary.** Without it the script uses the config as
committed, and the HTTP half's `run` is `rust/app-fixtures/serve.sh`, which starts the
*Python* app. A run that omits `--build` passes the same count against the original and proves
nothing about the port — it happened during this work, and the giveaway is one line in
the report:

```
Build: `rust/app-fixtures/serve.sh`
Fallback rate: not reported by this build
```

A real port run says `Build: rust/app/target/release/stt2lrc` and
`Fallback rate: 0.0% (0/289)`. Both halves also need port 8000 free, so stop the
quadlet first (`systemctl --user stop stt2lrc.service`) — the HTTP half starts its own
server there.

`tools/accuracy.py` scores whatever is listening on `127.0.0.1:8000`, and
`stt2lrc-host.service` keeps running the binary it started with. After a
`cargo build --release`, `systemctl --user restart stt2lrc-host.service` before scoring,
or the harness reports the *old* code's numbers against your new Python and looks green.
Check with `ps -o lstart= -p $(systemctl --user show -p MainPID --value stt2lrc-host.service)`
against the binary's mtime.

The unit recordings carry three known blind spots, all documented in
`recording/README.md`: a slots dataclass encodes as a type name (ADR-015), a
relative path makes a case depend on leftover files, and `audio.preview`'s
short-circuit passes if a target is already present. `./rust/recording/replay.sh`
now catches all three; a recording made without the venv is caught too, because
it is full of `ModuleNotFoundError`.

## Open questions

1. **Whisper model reuse in the sidecar.** The current Python frees the Demucs
   model and calls `torch.cuda.empty_cache()`, but caches the Whisper model in a
   module dict. Whether a single long-lived daemon can keep both resident on this
   card is unmeasured until the sidecar exists (`rust/research/sidecar-protocol.md`
   §7 has the VRAM numbers and recommends sequential load/unload). **Still open:**
   the sidecar reproduces today's behaviour exactly (Demucs freed, Whisper cached),
   so the resident-set question is unchanged by building it.
2. ~~**lindera normalisation.**~~ **Answered** in `rust/research/lindera-unidic.md`
   §4c: normalisation is off by default; the blocking finding is that
   `feature.kana` does not exist in lindera's UniDic at all (21 CSV columns vs
   `unidic-lite`'s 26 binary features). `details()[9]` (pron) is the substitute,
   87.3% identical; `details()[6]` must never be used because it breaks the
   テ/デ branch that decides whether a 接続助詞 merges. Two other real 6.2.0
   divergences need patches: ASCII runs split per character, and U+3000 is tagged
   名詞 rather than 空白.
3. **The m2-ja GPU recording** costs one real run (minutes). Its stem is already
   cached and hashed (`work/cache/38/388d…wav`) and Whisper is stable on it across
   three runs, so the only non-determinism is Demucs — which is what ADR-013 asks
   the user to settle.

## Where the port stands

**Phase 0** — ground truth: done. Four recordings, all green, gate sharpness proven
by `rust/recording/mutation_audit.py` (11/11).

**Wave A** — done. `script`, `lrc`, `lyrics` and `lines` are ported, gated, and
benchmarked, and wired into `rust/app` through `jobs-rs` (ADR-018: pure units are
library dependencies of `jobs`, not routes).

**Wave B** — `align` is ported, gated and benchmarked: 190/190 crate cases, 171/171
adapter cases, 18.44x, gate green on all 11 checks. Its `to_romaji` dependency is
taken as a trait, so the crate is pure and the boundary injects one. `romaji` itself
stays in Python (ADR-019): lindera's UniDic has no `feature.kana` column, and the
best substitute changes vowel length in shipped text — 3 of 244 recorded cases,
which is visible output rather than an internal detail. It lives in the sidecar as
five text ops. `rust/recording/rust_mutation_audit.py` is the companion check that
mutates `port.rs` itself: `mutation_audit.py` proves the *recordings* catch a broken
original, and this one proves the *gate* catches a wrong port.

**ML sidecar** — done. `rust/sidecar` is `transcribe.py` moved verbatim behind a
JSON-Lines protocol (ADR-001, ADR-013), with its own 5.4 GB venv and 27 protocol
tests plus 5 GPU parity tests, and five text ops for ADR-019. `rust/sidecar-client` is
its Rust half (below).

**Front door** — `rust/app` is hand-owned (ADR-018): one binary, `PORT` selects the
server, otherwise the CLI. Both halves are native: **253/253 CLI** and **289/289 HTTP
at 0.0% fallback**. The binary no longer starts the Python app; `lifecycle.rs` is down to
the replay's fallback-log handshake and the SIGTERM/Ctrl-C handler, and there is no CLI
kill switch left to reach Python with (`app/src/cli.rs` is just `run`).

**Sidecar client** — `rust/sidecar-client` is the Rust half of the pipe: lazy spawn,
`ready` handshake, one request in flight, a 45 s liveness window against the child's
15 s heartbeat, `killpg` on the child's own process group (Demucs leaves ffmpeg
behind otherwise), and a cap on respawns. 24 tests: 13 against a stand-in child, 5
against the real venv (skipped when it is not built), 6 on the reply types.

A plain Rust binary can call `align` natively through the `Sound` trait, checked by
building an out-of-tree binary against the crate — so wiring `align` does not need
Python in the process, only the client for `to_romaji`.

**Next** — done, and the app runs as a service. The cutover (`rust/cutover.sh`) and the
Rust container image are built and verified (`Containerfile.rust` + `.containerignore` at
the repo root): 2.24 GB, healthy, both halves answering, a recorded `.lrc` reproduced
byte for byte, and a full song transcribed end to end (ADR-023 has the cold-`/models`
trap). The lift's substance is done by hand and recorded as ADR-022: the kill switch and
`reqwest` are gone, the binary links no PyO3, and `rust/app/tests/app_cases.rs` runs the
recorded CLI cases under `cargo test`. ADR-024 closed ADR-020 at 16/16 (the 9/17 had
measured only one of the crate's two gates). The running service is the host unit
`stt2lrc-host.service` on the CUDA venv (ADR-030), published on loopback only
(ADR-025); the container that ADR-026 made canonical is now a CPU-only alternative,
its unit-file name moved aside so the quadlet generator stops producing it. A refresh
keeps a running job (ADR-031), and the request path is escaped and bounded (ADR-032).
See `HANDOFF.md` for the resumable state.
