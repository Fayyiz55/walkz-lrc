# Handoff — the port is complete and lifted; next is the cutover

Read `MAP.md` first for the plan; this file is only the state, the traps that cost
time, and what to do next.

## Where things stand

**Every unit is ported, gated and wired.** `rust/app` is a pure Rust binary: the CLI,
all nine HTTP routes, and the text pipeline. The only Python on the serving path is
the ML sidecar, which owns Demucs and faster-whisper (ADR-001) and the five romaji
text ops (ADR-019).

**A machine with no card is a supported target, not a broken one** (ADR-058). Three
things make that true and all three are gated:

* `--no-separate` skips Demucs; the decoded song is transcribed directly and cached
  under `<digest>.raw.wav`, so a later separated run of the same upload cannot pick
  up the mix and call it a vocal.
* `--model small|medium|large-v3` picks the checkpoint (ADR-062). `large-v3` is
  still the default and carries no note; `small` is the measured fast mode for a
  machine with no card and appends `fast mode: smaller model, rougher lines`.
  `medium` is accepted but measured slower than `large-v3` on CPU, so nothing
  recommends it and its note says so instead of claiming a fast mode. Precedence is
  `--model` > `STT2LRC_MODEL` > `config.toml` > `large-v3`, in one resolver
  (`rust/app/src/config.rs`).
  Measured on the 236.8 s reference song with all 12 cores: `small` 166.5 s / 120 rows,
  `large-v3` 192.8 s / 96 rows, `medium` 365.3 s / 122 rows. `small` is only ~15 %
  faster and recovers a quarter more lines, `medium` is twice the slow one — which is
  why the recommendation offers `small` on CPU and `medium` to nobody.
* `stt2lrc setup` prints the hardware, the table, and writes the choice. It never
  picks silently, and it works before the sidecar venv exists — the GPU-less laptop
  is exactly the machine that has no handshake to ask. It also says whether the
  checkpoint it recommended is already in the Hub cache, because ADR-023's cold-cache
  failure lands on the one run a fresh laptop was told to make.
* The job note ends with `ep: <provider>` (ADR-058), written by the engine from
  `Gpu::device()` and rendered as a small badge in the page. The page derives both the
  badge and the clean sentence from that one string, so the job dict keeps its recorded
  shape.

**The checkpoint is now a server setting, and the page can change it** (ADR-063).
`GET /api/settings` reports the effective model, which rung named it
(`env`/`file`/`default`), the device, the free VRAM, and one row per checkpoint with
its measured cost, the precision the loader will ask for, and a fit mark. `PUT` writes
`config.toml` and stops the sidecar, so the next job loads only the new checkpoint.

Three things about it are load-bearing:

* **A switch kills the child.** `_MODELS` in `ops.py` never shrinks, so two
  checkpoints asked for in one process stay resident together. Stopping the child is
  the unload; the next job pays ~6 s of import again. That is why the panel says so.
* **A switch is refused while a job runs**, with a 409 naming the stage. Writing the
  file under a running job would leave its note describing a checkpoint it did not
  use, and a queued switch reads as an ignored button for the length of a song.
* **Precision is not a control.** `float16` when the checkpoint fits the free VRAM
  minus a 0.5 GB reserve, else `int8_float16`; CPU stays `int8`. The panel's free
  figure is the probe's NVML reading less the 1.15 GB the load's CUDA context takes.
  On the RTX 3070 (8.59 GB) that is 6.94 GB free by NVML and 5.79 GB in the panel at
  idle; `large-v3` takes `float16` at 3.79 GB, and `int8` is 1.91 GB — which is what
  makes a 4 GB card possible at all. The rule lives twice, in
  `setup::precision_for` and the sidecar's `_compute_type`, and ADR-063 records
  that as accepted rather than pretending one owns it.
* **The theme stays in the browser.** `localStorage["stt2lrc.theme"]`, written by both
  the header button and the Settings panel, with "Follow OS" removing the key rather
  than storing a third value.

**Idle costs nothing, and the web asks first** (ADR-065). The panel, the page load and
the start-up log read one-shot probe facts (`stt2lrc_sidecar.probe`: NVML through
`ctypes`, then CTranslate2, ~0.3 s, no torch, no CUDA context); only `setup` still
spawns the daemon, because it needs the `rocm`/`mps` answer. The daemon's idle exit is
60 s: a batch stays warm, a song after a pause pays the measured 9-12 s of reload.
And `POST /api/jobs` with no `model` field while the resolver is on the bare default
answers `409 {"detail":"choose a local model in Settings first"}`; the page shows
`not chosen` (`"model": null` in `GET /api/settings`) and opens Settings on the
refusal. A romaji-only job is exempt, and the CLI keeps `large-v3`.

The sidecar's device ladder now reports `cuda`/`rocm`/`mps`/`cpu`. HIP decides
whether the card rung is named `rocm` or `cuda`, because ROCm's torch answers
`torch.cuda.is_available()` too — asking CUDA first would name every AMD machine
`cuda`. Whisper gets `mps` only when CTranslate2 itself reports a Metal backend, and
falls back to the CPU when the load fails (ADR-068); the separator uses torch's.

**A transcribe job asks LRCLIB first** (ADR-044). The server looks the song up by its
own tags before decoding: a timed community copy skips the GPU entirely (romaji is
the only thing still added), untimed words go through the align half, and an
instrumental record fails at once and says so. Misses and every network failure fall
through to the path below, unchanged. `STT2LRC_LRCLIB=off` turns it off; the CLI never
has it, because its recorded cases are replayed with no network.

| Gate | Command | Result |
| --- | --- | --- |
| CLI | `./rust/app-cases/replay.sh --build 'rust/app/target/release/stt2lrc'` | **253/253**, 0% fallback |
| HTTP | `./rust/app-cases/replay.sh --build 'rust/app/target/release/stt2lrc'` | **295/295**, **fallback rate 0.0%** |
| Units | `./rust/recording/replay.sh` | 4,883 cases, all `unchanged` |
| Teeth (recordings) | `.venv/bin/python rust/recording/mutation_audit.py` | 11/11 caught |
| Teeth (Rust port) | `.venv/bin/python -u rust/recording/rust_mutation_audit.py` | **16/16 caught, 0 survivors** — ADR-024; runs the adapter gate and `cargo test` |
| Sidecar | `cd rust/sidecar && PYTHONPATH=. .venv/bin/python -m pytest tests -q` | 91/91 (add `-m "not slow"` to skip the GPU parity set) |
| Lints | `cargo clippy --all-targets -- -D warnings` in each of the 9 crates | clean |
| App tests | `cd rust/app && cargo test` | 97 unit + 1 integration (253 recorded cases) |

Ported, gated and benchmarked:

| Unit | Crate gate | Adapter gate | Bench |
| --- | --- | --- | --- |
| `script` | 1009/1009 | — | 14.97x (6/6 functions) |
| `lrc` | 901/901 | 221/221 | 1.89x (5/5 functions) |
| `lyrics` | 345/345 | — (returns `list[str]`) | 1.89x (2/3) |
| `lines` | 323/323 | 287/287 | 1.40x (1/2) |
| `align` | 190/190 | 171/171 | 18.44x (1/1) |
| `audio` | — | 13/13 byte-exact | 19 unit tests |
| `jobs` | 46 unit tests | 537 app cases | 28 path cases, 0 mismatches |
| `cli` | — | 537 app cases | 253/253 replay |
| `api` | 44 app tests | 537 app cases | 295/295 replay |

`lyrics` beyond its recording: 72,219 decode samples (every byte, every pair, the
real corpus, cp932/EUC-JP re-encodings and random mutations) against Python's
`parse_bytes`, 0 mismatches.

`align`'s crate cases are partly non-probative — many successes record
`{"$repr": "Alignment"}` — which is why `align_fields` (171 cases, value by value) is
listed as the real gate, and why ADR-020 recorded the audit at 9/17 and ADR-024 corrected it to 16/16.

The ML sidecar (`rust/sidecar`) is a *move* of `transcribe.py`, not a rewrite:

| Fact | Value |
| --- | --- |
| Slim venv | 5.4 GB against the dev environment's 7.6 GB |
| Parity | `separate`, `transcribe` byte-identical to the dev venv when recorded; `detect_language` departs on purpose (ADR-069) |
| Seeded stem | `cbbabd04…` for `clip25.mp3` on both venvs, and on every rerun |
| Offline | all three ops run under `HF_HUB_OFFLINE=1`, cold start 1.5 s |
| Protocol tests | 79: framing, stdout guard, error types, daemon, heartbeat, busy, devices, gaps, dispatch, text ops, romaji-copy drift |
| Parity tests | 5 `slow` tests against the app's own `transcribe.py` |
| Text ops | `romaji`, `romaji_split`, `romaji_fill`, `similarity`, `needs_romaji` |
| Romaji parity | 1406/1406 recorded cases identical between `src/` and the sidecar copy |

`romaji` and `script` are **copied verbatim** into `rust/sidecar/stt2lrc_sidecar/`
rather than reimplemented: lindera's UniDic has no `feature.kana` column, and the
best substitute changes vowel length in shipped text (3 of 244 recorded cases).
Re-copy with `cp`, never by hand — `test_romaji_copy.py` enforces it.

## The HTTP port, and what it took

`api.py`'s 199 lines took longer than any other unit because the recorded 295 cases
pin behaviour that no framework reproduces by accident. What is now in `rust/app`:

| Piece | Where | What it reproduces |
| --- | --- | --- |
| Router | `units/mod.rs` | Starlette's 307 trailing slash, 405 + `allow` from registration order, percent-decoded paths, the 404 catch-all |
| YAML-free JSON | `pyjson.rs` | `json.loads` position/`msg`, duplicate keys, `Int`/`Float` split, Python float `repr`, `ensure_ascii=False` |
| Validators | `units/validate.rs` | Pydantic's `loc`/`input`/`ctx` envelope, its float and bool spellings, order of accumulated errors |
| Multipart | `multipart.rs` | python-multipart's state machine, byte for byte (687/687 fuzzed bodies) |
| Routes | `units/api.rs` | 9 handlers, 3 upload shapes, `FileResponse` headers |

**Why `multipart.rs` is a state machine and not a split**: a truncated body yields
*no* part in the reference, and `--boundary--junk` closes while `--boundaryjunk` is
data. Only a transcription of `_internal_write` reproduces both. It is diffed against
the real parser on 687 fuzzed bodies; if it is ever edited, re-run that comparison.

**The proxy is gone** (ADR-021). `original.rs` is now `lifecycle.rs` and holds only the
fallback-log handshake and the shutdown handler. Nothing spawns, imports or forwards to
Python from the server, so `Containerfile.rust` carries neither `src/` nor the web
stack — only the sidecar's venv.

## What to do next

1. **Lift — done by hand, not by `app lift`** (ADR-022). The tool refuses on this
   tree and would satisfy itself by regenerating `units/mod.rs` and `main.rs` from its
   own axum scaffold, discarding the Starlette-exact router that earns 295/295, then
   strip the pyo3 boundaries that the 698 adapter cases load their `.abi3.so` through.
   What it would have added has been done directly: the CLI kill switch is gone, so
   is `reqwest`, `original.rs` became `lifecycle.rs` (the fallback log handshake and
   the shutdown handler), and `rust/app/tests/app_cases.rs` runs the 253 CLI cases
   under `cargo test`. Do not re-run `app lift`.
2. **Cut over — the checks were run, and passed.** `sh rust/cutover.sh` with real Enter
   presses: all four prerequisites present, the CLI reproduced
   `romaji-missing-twins.out/out.lrc` byte for byte, and the server answered
   `{"ok":true,"queue":0}` on 8000 then shut down with no leaked listener. Exit 0. The
   rollback path was verified too: `.venv/bin/stt2lrc --romaji` on the same input writes
   a file `cmp`-identical to the recording, so step 5 works as printed.
   What is left is only the human part — `install -m755 ... /usr/local/bin/stt2lrc`,
   and the image rebuild (done; see 3).
3. **The Rust image — built and run, and now the way it runs.** `Containerfile.rust`
   and `.dockerignore` are at the repo root. Verified on this machine: 2.24 GB,
   `Up (healthy)`, `/api/health` and `/` answer, a `--romaji` run reproduces the
   recorded `.lrc` byte for byte, and a full `samples/m2-ja` song transcribes end to
   end. It now runs as the quadlet `~/.config/containers/systemd/stt2lrc.container`
   (ADR-026), published on `127.0.0.1:8000` only, restarting on boot and failure. The
   one operational trap is the cold `/models` volume (ADR-023); the quadlet sidesteps
   it by mounting the host's warm Hugging Face cache read-only. Measured cost of the
   CPU image on this GPU machine: 370 s vs 50 s for the same song (ADR-026,
   `CONTAINER-RUST.md`).
4. **ADR-020 is closed by ADR-024** — 16/16 caught, 0 survivors, after measuring the
   crate's own tests alongside the adapter corpus and adding three cases recorded from
   the Python original (a gap-vs-substitution sheet, a two-cluster sheet, and a sheet of
   exactly `MAX_DP_CELLS`). Two mutations are proven no-ops and excluded from the
   denominator. Nothing is pending here.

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
- **A stale `_native.cpython-*.so` silently shadows every fresh build.** The crates
  are `abi3-py39`, so a build writes `_native.abi3.so`; but Python prefers a
  platform-tagged `_native.cpython-312-x86_64-linux-gnu.so` whenever one exists, and
  an old interpreter-specific build left behind in `python/<pkg>/` wins over it
  forever. Every gate then tests code nobody edited. `rust_mutation_audit.py` scored
  **7/16** that way while the same tree at clean HEAD scored 16/16 — the audit was
  mutating a file nothing loaded. Symptom is exact: a mutation builds fine, the gate
  still says all cases match, and mutating an unrelated constant changes nothing.
  Check with `.venv/bin/python -c "import sys; sys.path.insert(0,'rust/<crate>/python');
  import <pkg>._native as m; print(m.__file__)"` and delete any
  `_native.cpython*.so` that is not `.abi3`. `lyrics-rs` and `lines-rs` carried the
  same leftovers.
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
- **Two crate-linked `#[pymodule]`s cannot share one extension module.** `align-rs`
  depends on `script-rs` for `fold`, and both generated a `PyInit__native`; the link
  failed with a duplicate symbol. Fixed by making `script-rs`'s `pyo3` an optional
  default feature (`default-features = false` from `align-rs`). Anything that links
  two ported crates needs the same split.
- **`align`'s boundary must not read `words` when `lines` is empty.** The source
  checks `if not lines` first, so `align(0, [])` returns an empty `Alignment`
  instead of dying on iteration. Converting the argument up front collapsed that
  into an error and lost 17 cases.
- **The DP and `difflib` are not interchangeable, and the difference is real output.**
  On `abc`/`axc` the DP keeps the substitution mapped; `SequenceMatcher` leaves it
  `None`. On a doubled space the two break the run on opposite sides
  (`[...,None,5,...]` vs `[...,5,None,...]`). `MAX_DP_CELLS` is therefore a
  correctness boundary, not just a speed knob — do not "unify" the two paths.
- **100vw was a real bug** in `web/index.html:1131`, now fixed. Headless Chrome
  gives overlay scrollbars, so overflow probes hid it.
- **Every response is `ensure_ascii=False`.** Starlette's `JSONResponse.render`
  passes it, so a non-ASCII character stays raw and only `< 0x20` becomes `\u00XX`.
  `trap-134` pins it: the 422 echoes `é` as two UTF-8 bytes, not `\u00e9`. Only
  `jobs.dump` (the on-disk `.json`) is a different call, and it is `indent=2`.
- **`POST /api/jobs` is a *form* endpoint, so JSON never produces `json_invalid`.**
  FastAPI takes the `is_body_form` branch (`body = await request.form()`), so any
  non-multipart, non-urlencoded Content-Type yields an empty form → 400
  `{"detail":"no file was sent"}`. `{bad`, `[]`, `null`, `\xff\xfe` under
  `application/json` all answer that, not a 422.
- **`/api/jobs/{id}/rows` is the *other* way round.** Its body is JSON, so a bad one
  is `json_invalid` at `loc: ["body", <e.pos>]` with `input: {}` — the `input` is an
  empty object, not the document.
- **Routing precedes validation.** `/api/héllo wörld/nosuchjob/rows` is a 404 even
  with a body that would fail validation (`trap-170`); only a path that matches
  reaches a 422.
- **`Form` precedence is last-part-wins across kinds** (Starlette's
  `ImmutableMultiDict._dict`), implemented as `Form::last`. An `audio` text field
  after an `audio` file gives the 422 `Expected UploadFile`, and the reverse gives
  the 400 ffprobe failure. A "first file" lookup answers the wrong one.
- **A `UploadFile` can be *absent* in three ways**: missing key, `""` field, and
  `filename == "" && size == 0` (`_is_empty_file_input`). All three take the field
  default, and defaults skip validation — that is why `replace=""` and `language=""`
  are accepted without complaint.
- **Part text decodes with the *form's* charset, not the part's** (`_user_safe_decode`),
  and an unknown name is `latin-1`. `multipart::resolve_charset` folds everything it
  does not recognise to `latin-1` for exactly that reason.
- **`jsonable_encoder(bytes)` is `bytes.decode()`**, strict UTF-8, so an invalid body
  on a `text/plain` `/rows` request is a `UnicodeDecodeError` → 500. `body_text`
  returns `Option<String>` to carry that.
- **A 422 that cannot be serialised is a 500** (`allow_nan=False`): a `start:NaN` in
  the echoed input makes `errors()` return `None` and the route answers 500. Both
  `NaN` and `-Infinity` are live-confirmed.
- **The fallback log is read as a line count.** A build prints `0/295 … match` only
  if it created the log and wrote nothing, so `report_fallbacks()` must run before
  the listener. Deleting it would make the next regression silently uncounted.
- **`replay.sh` without `--build` gates the Python app, not the port.** The HTTP half's
  `run` in `rust-anything.http.json` is `rust/app-fixtures/serve.sh`, which starts
  uvicorn. Such a run passes the same count and proves nothing; the tell is
  `Build: rust/app-fixtures/serve.sh` and `Fallback rate: not reported by this
  build` in `replay-report.md`. Always pass
  `--build 'rust/app/target/release/stt2lrc'`, and free port 8000 first.
- **`http-index-html` records `GET /` body = `web/index.html` verbatim**, so any
  page edit fails the HTTP gate until `rust/app-cases/http/http-index-html.body` is
  re-copied. `cmp python/web/index.html rust/app-cases/http/http-index-html.body`
  is the check.
- **The page is also a file in the Python repository, and nothing copies it there.**
  `walkz-lrc-python` was cut from the frozen tree, so its `web/index.html` stays
  where the cut left it; a clone of that repository serves the old interface until
  the app's page is copied over. After a page edit, copy
  `python/web/index.html` into a worktree of `upstream/main` at `web/index.html` and
  push it. The page hides the controls the reference cannot honour: a 404 from
  `/api/settings` turns off the model switch and the vocal-separation box, which
  the frozen app has no route or form field for (ADR-011, worktree ADR-0014).
- **`deploy/install.sh` rebuilds when the checkout is newer than the image.** It
  used to build only when `stt2lrc:cpu` did not exist, so a machine that installed
  once kept serving the page from that day even after pulling the repo; `--build`
  existed, but nobody runs a flag they do not know. It now compares the newest
  mtime of `Containerfile.rust`, `python/web`, `rust/sidecar` and
  `rust/*/{Cargo.toml,src}` with the image's `Created`.
- **`http-openapi-schema` is a body snapshot too, and it now describes the Rust
  app's form and routes, not the frozen reference's.** `units/openapi.rs` serves the
  FastAPI document plus `model` and `separated` (ADR-058/ADR-062) and the two
  `/api/settings` paths (ADR-063). The constant and the recorded `.body` must stay
  byte-identical (`the_document_still_describes_every_route` parses the constant and
  checks the routes and every form field). Editing only one of the two fails the gate.
  Regenerate it from the running binary: `curl -s $URL/openapi.json -o
  rust/app-cases/http/http-openapi-schema.body`.
- **A `/api/settings` reply is not recordable, and that is deliberate.** `GET`
  carries the free VRAM measured on this machine (6.93 GB of 8.59 GB at idle), so a
  pinned body would fail on every other card; the case pins status and media type
  only, and what the rows say is tested in `units::settings` from a `Ready` written
  by hand. The two first-use cases at the top of the HTTP half are the exception that
  keeps the rest deterministic: `http-aa-01` posts with no model chosen (409) and
  `http-aa-02` writes `small` to a throwaway file, so every later case resolves from
  it. `replay.sh` sets `STT2LRC_CONFIG=rust/app-cases/.replay-config.toml` for the
  HTTP half, removes it before the run and after it; without that, `~/.config` would
  decide the checkpoint and the gate would not be deterministic. The write is also
  covered by `units::settings::tests::a_put_writes_the_file_and_reports_it`, which
  hands the path in.
- **Write code that uploads to cleanup its own uploads.** `tools/accuracy.py` uploaded
  every sample and never deleted anything; 25 orphans, 893 MB, accumulated while its
  scorecard kept printing green. A leaking harness looks exactly like a passing one,
  which is why nothing caught it. `DELETE /api/jobs/{id}` (ADR-039) is the cleanup, and
  it must run on the failure path too. `work/cache/` is separate and shared — leave it.
- **Uploads may only be swept at start-up, never at `done`.** `/api/jobs/{id}/audio`
  serves `job.source` out of `work/uploads/<id>/` — the original itself when its
  codec is already playable, or a `preview.mp3` written beside it — so pruning a
  finished job's directory silences its player. The job table is in memory, so
  after a restart no job answers that id and the bytes are provably unreachable;
  `Engine::sweep_uploads` runs there and nowhere else.
- **A queued job's wait is read from `/api/health`, not the job.** The job JSON is
  compared byte-for-byte against recordings of the Python original, and `src/` is
  frozen, so a Rust-only `position` field would fail every polling case. `/api/health`
  already publishes `{"queue": N}`; the page subtracts one (its own entry) and
  renders `queued — 2 ahead of you`.
- **The glass bars need something behind them to read as glass.** They carry
  `backdrop-filter`, but a flat canvas returns the same flat colour, so the bar
  composited back to exactly `--canvas`. `body::before` adds two static washes
  (ink: blue .22 / aqua .16; cream: deep .07 / blue .05) and the blur finally has
  an edge to soften. Both `prefers-reduced-transparency` and `prefers-contrast`
  remove the field, since it exists only to feed the blur and it costs contrast.
- **The canonical server is the host unit on the CUDA venv, not the container.**
  `rust/stt2lrc-host.service` runs `rust/app/target/release/stt2lrc` with
  `STT2LRC_SIDECAR_PYTHON=rust/sidecar/.venv/bin/python` (torch 2.6.0+cu124). The
  quadlet's file was moved to `stt2lrc.container.disabled` so the generator stops
  producing `stt2lrc.service`; renaming it back re-arms the CPU deployment, and both
  want `:8000` (the host unit declares `Conflicts=stt2lrc.service`). Measured
  10.0x: 20.0 s vs 200.7 s on the same 75 s clip, both cold-stem (ADR-030).
- **The server says its device on startup.** `main.rs` prints
  `stt2lrc listening on <addr> — sidecar: cuda (3.12.14)` by pinging the sidecar
  early. A build that fell back to CPU reads `sidecar: cpu` and is otherwise
  indistinguishable from a fast one until someone times a song.
- **A refresh keeps a job because the page remembers its id, not because the server
  lists jobs.** `web/index.html` stores `stt2lrc.job.<mode>` and `stt2lrc.mode` and
  re-fetches `GET /api/jobs/{id}` on load. There is no `GET /api/jobs` (a recorded
  405), so do not "fix" this with a new route: it would break the Python contract.
  A server restart legitimately empties the table, and the 404 path drops the key.
  `tests/test_ui_resume.py` slices the `modes:` block and runs it under node.
- **Proving a refresh needs a real `Page.reload`, and the in-app browser tool cannot
  do one.** `browser.open` on an already-open URL reuses the tab without navigating,
  `browser.back` has no history to pop, and `browser.close` wipes the storage that is
  under test — all three look like a passing refresh while proving nothing. Drive
  headless Chrome over CDP instead: spawn
  `~/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell` with
  `--remote-debugging-port`, connect with Node's built-in `WebSocket`, and call
  `Page.reload`. Assert the document really went away (`window.__x` is `undefined`
  afterwards) before believing anything the restored page says.
- **`song.lrc` and `mid.m4a` are different songs; aligning them fails by design.**
  `NoMatchError: only 26% of the uploaded lyrics were found` is the correct answer,
  not a bug. For a passing align run, build lyrics from the audio's own transcript
  (`GET /api/jobs/{id}` rows, romaji lines dropped) — that matches by construction.
- **Server text goes through `innerHTML`, so it must be escaped.** `esc()` lives
  *inside* the `modes:` block because that block is extracted and run on its own —
  put it outside and `tests/test_ui_mode.py` fails with `esc is not defined`. The
  413 path really does echo the raw upload filename, so the escaping is load-bearing.
- **`pyjson::loads` has a depth cap and the body read has a ceiling.** Without them
  a deeply nested `PUT …/rows` aborted the process (taking the running job with it)
  and an oversize post was allocated before any check. The ceiling is
  `2 * max_upload + 1 MiB` in `answer()`. Re-prove with the 5000-level array and a
  382 MB body if either is touched again.
- **Do not build the PyO3 `.so` for a Python-side check without this copy:**
  `cp rust/<u>-rs/target/debug/lib<u>_rs.so rust/<u>-rs/python/<u>_rs/_native$(python -c "import sys;print(sysconfig.get_config_var('EXT_SUFFIX'))")`.
- **Whisper drops stanzas, and a slice's transcript is relative to its own start.**
  On `samples/m2-ja/1-06` the first pass emitted nothing for 158.4–181.9 s while the
  stem is singing there; ADR-034 adds a gap pass that re-transcribes loud, wordless
  spans. Two things will bite anyone touching it:
  (a) `_slice_stem` writes audio starting at 0, so **every recovered word must be
  shifted by the slice's start**. Forgetting it still *looks* fixed — the words
  arrive, the hole closes — while they all pile up at ~1.5 s. Assert
  `start + 0.5`, not just which words came back.
  (b) It exists **twice**: `python/src/stt2lrc/transcribe.py` (CLI, container fallback) and
  `rust/sidecar/stt2lrc_sidecar/ops.py` (the canonical Rust host on :8000). Fixing
  only the Python one makes `tools/accuracy.py` pass while the live service is
  unchanged — which is exactly how the first version looked green.
- **`tools/accuracy.py` scores 4/6, and one failure is a timed reference missing a
  target — not a regression.** m2-ja now **passes** at 110 ms / 98% after ADR-043;
  growth is 145 ms / 89% and still short, at its measured floor (110 ms / 89% with
  the answer key): its remaining error is ASR recall, not timing code (ADR-042).
  Two things are settled and should not be re-litigated without a new measurement:
  `lead_in` alone
  cannot take the remainder (it is not a constant, and the two songs want opposite
  corrections), and **onset snapping cannot either — provably**, because placing
  every line on its nearest detectable onset by reading the answer key still only
  reaches 155 ms for growth. Do not lower the threshold; the note above `TARGET_MS`
  records both songs' numbers and why the ceiling is where it is.
- **A misheard opening does not mean the line's start is lost; it means the anchor
  is late.** `_reach_back` (ADR-043) starts a line on the word its *unmatched
  opening* characters map onto, when that word is continuous with the anchor
  (`CONTINUOUS`, 0.5 s). `_best_run` only clusters **exact** matches, so a line whose
  opening the model misheard has no evidence there and anchors mid-line. The opening
  is always substitution-mapped — requiring an exact match on it never fires. Do not
  drop the `CONTINUOUS` guard: it is what stops growth's repeated chorus line being
  dragged 1.4 s back across an instrumental break.
- **`duration_lead` exists in both implementations and the service opts in at 0.5.**
  `align()` defaults it to `0.0` so callers and recordings keep the old timing; the
  service passes `STT2LRC_DURATION_LEAD`. It shifts **only `start`**, by a fraction
  of the line's own *first word's* duration — moving `end` too produced
  overlapping lines on both references. Since ADR-043 that first word may be the one
  `_reach_back` found, so the shift is measured on the word the line really starts
  on. If you touch it, measure on both references
  through the running binary: calling the aligner directly and rebuilding the server
  are different measurements, and only the second one is the shipped service.
- **Measure alignment on the *seeded* stem, not one you separated yourself.** An
  unseeded demucs run gave growth a 16.3 s single-mora word that appeared to swallow
  its first two lyrics; the seeded stem the service uses (ADR-013, `DEFAULT_SEED =
  0`) does not produce it, and growth's worst line is 720 ms, not a constant 14.5 s.
  The cached stem under `work/cache/` is the one to reuse. This nearly became a
  wrong bug report; it is ADR-027's lesson again.
- **Clear calls `DELETE /api/jobs/{id}` fire-and-forget, and clears the tab either
  way.** A failed request must not strand a finished sheet; a 404 is the ordinary
  case after a restart. `state.playerJob` needs resetting (else `attachAudio` skips
  a later job that reused the id) but only *after* `restore()`, because `stopAudio`
  returns early on a null `playerJob` and the song would keep playing.
- **A "clear" that only empties `#rows` is undone by the next refresh.** The page
  remembers the job id per tab (`stt2lrc.job.<mode>`, ADR-031), so `resume` finds it
  and paints the sheet back. `forget(mode)` is the clear (ADR-038). `clearTab` also
  has to stop three things that would repaint it: `state.timers[mode]` (a poll past
  its `await`), the 400 ms row save, and `state.sessions[mode]` (`switchMode`).
  Note `clearTab` reaches `cancelSave()` through `typeof`, because the `modes:` block
  is sliced and run on its own and never sees the `save:` block's `saveTimer`.
- **Deleting a job is not `rmtree(workdir/uploads/<job_id>)`.** `create_job` names
  the staging directory with a *second* `new_id()`, so it has a different id from
  the job. The bytes are reachable only through `job.source` / `job.lyrics_path`,
  and the directory also holds a `preview.mp3` written beside the song — remove the
  whole directory, not the one file. `remove_job` guards the `rmtree` on the parent
  being exactly `workdir/uploads`, or a `Job` pointed at a checkout deletes the
  checkout (ADR-039).
- **The worker must hold its own `Job`.** `_run_forever` used to index
  `self._jobs[job_id]` again *after* the run, so deleting a running job raised
  `KeyError` inside the worker thread and killed it — every later job then queued
  forever, because nothing respawns the worker except `submit`. The regression test
  for this fails against the old line (ADR-039).
- **The Clear button lives in `#work`, so it needs no visibility logic** — `#work` is
  `display:none` until a job paints a sheet, and `placeWork()` moves it between
  panels, so one button serves all three tabs. Focus must be moved to the drop zone
  afterwards, or it stays on a control that is now hidden.
- **Measure the stem, not the mix, before blaming the aligner.** On `m2-ja` every
  100 ms window of the *mix* peaks near 0.98, so it cannot adjudicate an onset; the
  *stem* shows 5–9 during the instrumental and 813–3568 in the disputed stanza. The
  harness's `_energies` uses the mix (no `/stem` route exists), so it can only prove
  "not digital silence".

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
