# Decisions — stt2lrc → Rust

One ADR per decision, numbered in order and **never renumbered**. A changed
decision gets a new ADR that supersedes the old one. Dates are the day the
decision was made.

---

## ADR-001: Rust app with a Python ML sidecar

Status: accepted (2026-11-20); the CUDA-only claim is superseded by ADR-058

**Context.** The app is ~2,430 lines of Python plus two GPU stages: Demucs
`htdemucs` for vocal separation and faster-whisper `large-v3` for word-timed
transcription. `rust-anything analyze --whole-app` reports `demucs`,
`faster-whisper` and `torch` with Rust fit `unknown` — there is no maintained
Rust crate that does either job (whisper.cpp is fast and well-kept, but it is a
different model and a different output distribution, not a drop-in for
faster-whisper's word timings). Two rejected shapes: a PyO3 hybrid (keeps the
7.6 GB venv and the interpreter in the serving path, which is the thing worth
removing) and a pure-Rust ASR (would change the output, and the equivalence bar
in ADR-004 forbids that).

**Decision.** Rust owns the front door — CLI, HTTP API, and the whole text
pipeline (lrc, lyrics, lines, align, romaji, script, jobs, cli, api, audio's
subprocess plumbing). Demucs and faster-whisper move to one small Python
sidecar process reached over JSON-over-stdio.

**Consequences.** The serving path loses the FastAPI/uvicorn/pydantic/fugashi
interpreter and their RAM. The sidecar venv still holds torch + torchaudio +
demucs + faster-whisper + CTranslate2 (~2.5 GB), so ~5 GB of the 7.6 GB leaves.
The GPU stages stay byte-identical because they stay the same library. Two
runtime pieces must be deployed instead of one; `rust/cutover.sh` handles that.

---

## ADR-002: Keep faster-whisper 1.2.1 as the ASR engine

Status: accepted (2026-11-20); the "ASR output is unchanged" claim is superseded for
the token text (leading spaces are now kept, not stripped) by the decision
"0010. The model's segments are the line breaks" in the worktree-decisions dir

**Context.** `pyproject.toml` pins `faster-whisper==1.2.1` and `av>=14,<19`
(av 19 removed the `metadata_errors` kwarg that 1.2.1 passes, which fails at
`open()`). `transcribe.py` depends on behaviours that are specific to this
implementation: `word_timestamps=True` word splitting, `condition_on_previous_text=False`
to stop chorus looping, `vad_filter=False` because Silero deletes real stanzas
from a sung vocal (kept 20.7–172.3 s of a 237 s track), and the dedicated
`detect_language` classifier rather than the language that `transcribe` happens
to pick.

**Decision.** The sidecar calls faster-whisper 1.2.1 with the same arguments.
whisper.cpp, or a quantised CTranslate2 model with different settings, is a
separate later experiment with its own recorded cases — not part of this port.

**Consequences.** The ASR output is unchanged by construction, which is what
makes the byte-for-byte bar reachable. The sidecar carries the download of
`Systran/faster-whisper-large-v3` (~3 GB in the HF cache) and the existing
`av<19` pin must be kept, or the pairing fails.

---

## ADR-003: lindera + UniDic replaces fugashi for romaji

Status: superseded by ADR-019 (lindera cannot supply `feature.kana`)

**Context.** `romaji.py` needs three things from the tokeniser: `word.surface`,
`word.feature.pos1`, `word.feature.pos2`, and `word.feature.kana` (the
katakana reading). `_merges()` reads only pos1, pos2 and the running kana, so
the surface/pos/kana triple is the entire dependency — nothing else from
MeCab's output reaches the result. `to_romaji` maps kana to Hepburn with the
library's own long-vowel conventions in pure code; the analyser only supplies
readings and word boundaries.

**Decision.** Port `romaji` to Rust with lindera and a UniDic dictionary. Record
the romaji cases first; they decide whether lindera is close enough. If the
recorded cases cannot pass, the decision escalates to the user at Checkpoint B
and the fallback is to call the Python sidecar for the `to_romaji` boundary.

**Consequences.** Romaji mode — the pure-text mode — becomes a Rust library with
no interpreter, no GPU and no Python in the path. The risk is real: segmentation
and kanji readings will differ from unidic-lite somewhere, and the gate is
recorded output, not similarity. `rust/research/lindera-unidic.md` carries the
feature-column mapping and the normalisation trap.

---

## ADR-004: Byte-for-byte equivalence

Status: accepted (2026-11-20)

**Context.** The `.lrc` is the product. The contract in `lrc.py` is measured
against 1,932 community files: UTF-8, no BOM, LF, `[mm:ss.xx]` with zero-padded
centiseconds, no metadata tags, **no trailing newline**. A "close enough"
timestamp is a wrong timestamp for a lyrics file's purpose.

**Decision.** The bar is byte-for-byte `.lrc` output, identical exit codes, and
identical HTTP status codes, headers that matter, and bodies. `stderr` wording
may be wildcarded — a progress line's spacing is not behaviour. Numeric
tolerance is zero unless a recorded case shows genuine noise.

**Consequences.** Faithful translation first: Python's `round` and `//` and
`str` indexing semantics must be reproduced, not improved on. `Vec<char>` for
every indexed string; hand-written DP instead of `ndarray` (ADR-011);
hand-written `SequenceMatcher` instead of a similar crate (ADR-012). Idiomatic
Rust comes only after replay is green.

---

## ADR-005: Scope — everything except the ML stages and the UI file

Status: accepted (2026-11-20)

**Context.** `analyze` groups the repo into two units: `python/src/stt2lrc/` (2,083
lines, blocked only because `fastapi` has no Rust equivalent — a false
blocker, since the app uses six routes and a form parser, not a framework) and
`tools/` (53 lines).

**Decision.** Port all of `python/src/stt2lrc/` and the parts of `tools/` that the app
needs. Keep out of Rust: `transcribe.py` (sidecar), `web/index.html` (served as
a static asset, unchanged), `tools/eval.py` (a dev tool that validates the
post-cutover `--batched` flag), and `tests/` (the recording source).

**Consequences.** The web page is untouched by the port, so the Liquid Glass
work in `web/index.html` survives as-is. `api.py`'s "blocked on fastapi" verdict
is overridden: axum plus `serde` covers what the file actually uses, and the
recorded HTTP cases prove it (ADR-001, ADR-004).

---

## ADR-006: Stop at each wave checkpoint

Status: superseded by ADR-017 in the "stop for approval" part; the reporting
requirement stands.

**Context.** The port is multi-session work: ten units, a sidecar, and a
behavioural bar that fails loudly. A wave that goes wrong is much cheaper to
catch before the next wave builds on it.

**Decision.** Stop for the user's explicit go-ahead at: **Checkpoint 0** (after
record/replay is at 100%), **Checkpoint A** (after Wave A + the sidecar demo),
**Checkpoint B** (after the two hard units), **Checkpoint C** (after Wave C, all
three modes in Rust). Write `rust/HANDOFF.md` at every stop.

**Consequences.** The work is interruptible at known-good points, and a fresh
session can resume from `MAP.md` + `HANDOFF.md` without re-deriving anything.

---

## ADR-007: Warm persistent sidecar

Status: accepted (2026-11-20); the idle window is superseded by ADR-065

**Context.** Loading `large-v3` in fp16 costs a model load on the order of the
first job's latency; loading it per job would make every job pay that again.
Demucs `htdemucs` is smaller but not free. The current Python process caches
the Whisper model in a module-level dict, so repeated jobs in one server process
already skip the load.

**Decision.** The sidecar is a daemon: spawned on first use, models loaded once
and kept warm, exits after ~10 minutes idle. One request at a time, matching
`jobs.Engine`'s single-worker serialisation, which exists because Demucs and
`large-v3` together exceed the card's VRAM.

**Consequences.** First job after a cold start pays the load; later jobs do not.
The Rust side must handle a dead child (detect, respawn, retry once) and must
not assume the daemon outlives an idle period. The protocol must keep model
download output and library warnings off stdout — `rust/research/sidecar-protocol.md`.

---

## ADR-008: Keep the on-disk layout identical

Status: accepted (2026-11-20)

**Context.** `jobs._digest` hashes the first 1 MB of the upload plus its size in
decimal bytes, and the cache lives at `work/cache/<first 2 hex>/<sha256>.wav`.
`work/uploads/<12-hex-id>/` holds staged uploads; `work/exports/<id>.lrc` holds
downloads. A user with a populated `work/` would otherwise re-run every song.

**Decision.** Reproduce the digest scheme, the two-character fan-out, the
`job-` temp prefix, the uploads layout and the exports path exactly. Cache
pruning keeps the same policy: sort by mtime, total ≤ 5 GB (`cache_cap_gb`).

**Consequences.** An existing `work/` stays valid across the cutover, which is
also the cheapest way to prove the port: the same song hits the same cached
stem on both sides. The romaji mode still writes nothing to `work/`.

---

## ADR-009: Whisper batching is opt-in, after cutover

Status: accepted (2026-11-20)

**Context.** faster-whisper's batched pipeline is materially faster but changes
word timing slightly, which would break the byte-for-byte bar.

**Decision.** Ship unbatched by default. Add `--batched` as an opt-in flag after
cutover, and validate it with `tools/eval.py` against the reference song before
anyone relies on it.

**Consequences.** The port keeps the current timing exactly. The speed win is
left on the table intentionally until it can be measured.

---

## ADR-010: Direct cutover, original kept as reference

Status: accepted (2026-11-20); where the reference lives is superseded by ADR-011
(it moves to `python/`, and the app is published as two repositories)

**Context.** The app is a local tool: one user, one machine, a Podman container,
a `work/` directory and a `/models` volume. Running two production paths side by
side would buy little.

**Decision.** Cut over at once when the lift passes. The Python app stays in the
repo as the reference implementation. `rust/cutover.sh` walks the user through
the steps only they can do: the new CLI on `PATH`, the Podman image rebuild, the
`/models` mount, and the way back.

**Consequences.** One runtime to operate afterwards. The rollback is the
untouched Python checkout plus the rebuilt old image, not a second live system.

---

## ADR-011: Hand-write the DP, no `ndarray`

Status: accepted (2026-11-20)

**Context.** `_map_with_dp` computes a global edit-distance row recurrence with
numpy: `int32` cost rows, `int8` traceback codes, `np.minimum.accumulate` for
the gap-in-lyric case, and `np.where(diagonal <= upward, 0, 1)` whose tie-break
is load-bearing (equal cost keeps the diagonal). The matrices are at most
12,000,000 cells (`MAX_DP_CELLS`) before falling back to block matching.

**Decision.** Write the recurrence as a plain Rust loop over `Vec<i32>` with a
`Vec<i8>` traceback, reproducing each vectorised step and its tie-break
literally. Do not reach for `ndarray`: the win from a matrix library here is
nothing, and the risk of a silent dtype or tie-break difference is the whole
bar.

**Consequences.** One loop to read and prove against the recorded cases. Cost is
within the same order as numpy for these sizes; the DP is not the hot path
(Demucs and Whisper are). `rust/research/align-semantics.md` lists the exact
semantics to reproduce.

---

## ADR-012: Hand-transcribe `SequenceMatcher`, no `similar`

Status: accepted (2026-11-20)

**Context.** `align._map_with_blocks` uses
`difflib.SequenceMatcher(None, lyric, asr, autojunk=False).get_matching_blocks()`,
and `romaji.similarity` uses `SequenceMatcher(None, left, right).ratio()`.
`autojunk` is off, so the 200-element popularity heuristic is disabled — but the
block-finding loop's tie-breaking is still Python's own. The `similar` crate
implements Myers and `strsim` implements other metrics; neither reproduces
`SequenceMatcher`'s opcodes.

**Decision.** Transcribe Python's `SequenceMatcher` (`get_matching_blocks`,
`find_longest_match`, `ratio`) into Rust as one small, tested module shared by
`align` and `romaji`. Prove it against recorded cases from both units.

**Consequences.** `similarity`'s 0.72 threshold and `split_pairs`' decisions stay
identical, which is what makes the romaji mode's idempotency invariant hold.
One more module to own, and a performance ceiling at Python's algorithm — which
is fine at lyric-file sizes.

---

## ADR-013: Seed the separator, or accept a first-run-only difference

Status: accepted 2026-11-21, option (a) — seed it. Supersedes the "proposed"
status; the options and the measurement below are unchanged. One inference — that
the cross-device spread comes only from Demucs — is superseded by ADR-027; the
decision itself is untouched.

**Context.** Measured on `rust/app-fixtures/clip25.mp3`, twice per configuration:

| Configuration | Stem sha256 (first 8) | Same? |
| --- | --- | --- |
| default, CUDA | `c15f364a` / `d15d3191` | no |
| default, CPU (`CUDA_VISIBLE_DEVICES=""`) | `39299eae` / `b49edf0e` | no |
| `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG` + cudnn.benchmark off | `698d81f0` / `76bfab8f` | no |
| 1 torch thread, deterministic algorithms | `0b78d7ed` / `b30e04e9` | no |
| `random.seed(0)` before `separate()` | `cbbabd04` / `cbbabd04` | **yes** |

The cause is in the library, not in this app: `demucs/apply.py:245` picks the
shift offset with `random.randint(0, max_shift)` and averages the shifted runs,
and `_DEMUCS_ARGS` passes `shifts: 1` — but `Model.apply`'s shift loop runs
whenever `shifts` is truthy, so every call draws a fresh random offset in
`[0, 22050)` and the output lands differently. The difference is not a rounding
crumb: over the 2,205,022 samples of the clip, **99.1%** of samples differ,
**22.6%** differ by more than 100 of 32768, and the mean absolute difference is
84.

Downstream this reaches the product: the same audio in two fresh work
directories produced `[00:17.96]…まみれてく…` and `[00:18.00]…まみれたく…` —
a different timestamp *and* a different word. Whisper itself is stable on a
fixed stem (three runs, one hash), so the whole spread comes from Demucs.

**Decision.** (a) Seed it: `random.seed(0)` at the top of `separate()` in the
sidecar, which is where `separate()` now lives. The original is deliberately left
unseeded; the reasoning is under **Consequences**, and it is the one place where
the port is not bit-identical to the Python it replaces.

- **(a) [chosen] Seed it.** `random.seed(0)` in the sidecar's `separate()`.
  `demucs/apply.py:245` calls Python's `random.randint`, not torch's generator, so
  this one line is all it takes. A re-run of the same song returns the same `.lrc`.
  Cost: the original echoes the sidecar's seeded output but does not reproduce it
  from scratch, so GPU output is compared from the cached stem onward, not
  run-for-run.
- **(b) Do not seed; scope the bar.** GPU output is recorded once into a stable
  fixture and the bar applies from the cached stem onward. A first run per song
  stays non-reproducible, exactly as it is today. Cost: no GPU case can be
  byte-for-byte, and "the same song twice" is not a promise the app can keep.

**Recommendation: (a).** A lyrics generator whose output changes between runs of
the same file is a defect on its own terms — the user proofreads and nudges a
sheet, re-runs, and gets different text. Seeding is one line, it preserves the
statistical intent of the shift trick (the offset is still arbitrary, just
fixed), and it is the only option under which the byte-for-byte bar (ADR-004)
can hold end to end.

**Consequences.** Under (a), every GPU *fixture* is reproducible and the sidecar
must seed identically. The existing `work/cache` digests still match because the
digest hashes the *upload*, not the stem, so a cached stem makes the original and
the sidecar agree regardless of seeding.

The cost is real and is recorded rather than hidden: **a cold Demucs run of the
original and a cold run of the sidecar will not match sample for sample**, so
those cases are compared after the stem cache, not before it. Every other gate in
the repo — CLI, HTTP, all four unit recordings — is byte-for-byte. ADR-004's bar
is therefore: byte-for-byte everywhere the recording is deterministic, and
stem-cache-onward for the two GPU stages. Under (b), GPU cases would live outside
`app-cases/` as fixtures anyway, so (b) buys nothing that (a) does not, and loses
the reproducibility promise.

## ADR-014: `SequenceMatcher` is called with `autojunk` off in `align`, on in `romaji`

**Status:** accepted. **Context.** `rust/research/align-semantics.md` §4 found
that the two call sites disagree, and it is not cosmetic.

`difflib.SequenceMatcher` treats an element as "popular" — junk, removed before
matching — once a sequence is longer than 200 items and the element occurs in more
than 1% of positions. `align.py:447` passes `autojunk=False`; `romaji.py:217` uses
the default, `True`. Above 200 characters the difference is not subtle: measured
ratio on the same pair collapses 0.95 → 0.05 once the popular-character filter
engages, because a Japanese line is mostly one or two repeated kana.

**Decision.** Reproduce the asymmetry. `align` builds its matcher with the junk
filter off, `romaji` with it on, exactly as the original does.

**Why not normalise.** Fixing "the bug" changes behaviour a user can see: a
`--romaji` run over a long line would begin matching that it currently rejects,
and `similarity()` feeds the twin-matching threshold (`0.72`) that decides whether
a romaji line is recognised as already present. Changing the filter would silently
start matching twins it currently leaves alone, i.e. change which lines get
rewritten — inside the byte-for-byte bar (ADR-004). It is a contract detail, not a
style choice, so the port copies it and `rust/GLOSSARY.md` names it.

**Consequences.** The hand-written `SequenceMatcher` (ADR-012) takes the junk
filter as a constructor flag rather than a global. The recorded `romaji` cases
cover lines long enough to cross the 200-item threshold, and the `align` recording
carries a 40-word Latin line whose anchoring depends on `autojunk=False`.

## ADR-015: Record dataclass-returning units through a plain-data adapter

**Status:** accepted. **Context.** `rust-anything record` writes a Python result by
walking `__dict__` (`harness_py.rs:230` of rust-anything 2.0.2). Every result type
this app returns is `@dataclass(slots=True)`, which has no `__dict__`. The encoder
falls through to `{"$repr": "Segment"}` — the *type name*, not the value.

Measured on the first recordings: `align` recorded 43/43 values as a bare type
name, `lines` 236/292, `lrc.parse` 4/177, `audio` 12/12. A gate built on those
passes as long as the Rust port also returns something the encoder cannot read,
which proves nothing about the port.

Two smaller defects in the same mechanism, both found while fixing it:

- Generated arguments are relative paths, and `record` runs inside its crate
  directory, so `lrc.read(":")` returned `[Line]` on a dirty tree and raised
  `FileNotFoundError` on a clean one. The recording depended on leftover files.
- `audio.preview` returns its destination untouched when a file over 1 KB already
  exists, so a leftover target made the case pass without transcoding anything.

**Decision.** Add `rust/recording/adapters.py`: thin wrappers that forward every
argument unchanged to the unit and convert only the result to plain dicts, lists
and digests. Trap arguments therefore still reach the original and still raise the
original's own exception, so error text stays authentic. Case inputs come from
`make_inputs.py`, which reuses the arguments the unit recordings already collected
(so the exercise set does not shrink) and adds hand-authored cases for what a
generator cannot invent. All paths in a recording are absolute.

**Consequences.** `align`, `lines`, `lrc` and `audio` are gated by
`rust/recording/units/adapters/cases.jsonl`, not by their own recordings; the unit
recordings remain as the argument source and as an error-text check.
`audio.decode`/`audio.preview` record the output file's size and SHA-256 rather
than a path, so the gate proves the same samples came out. `rust/recording/README.md`
documents the mechanism and `replay.sh` re-records from a clean crate and fails if
the tree copy drifted.

**Rejected alternative.** Patch the vendored `harness_py.rs` to read
`dataclasses.fields()`. It is the real bug and would fix every future Python port,
but it is a change to a released tool outside this repo, and the adapter is
self-contained, versionable with the recordings, and does not make the port depend
on a patched binary.

---

## ADR-016: The Phase 0 gate is justified by a mutation audit, not by the adapter

Status: accepted (2026-11-21); the `align` conclusion is superseded by ADR-020

**Context.** ADR-015 gates `align`, `lines`, `lrc` and `audio` through
`rust/recording/adapters.py`, a layer written by hand rather than by
`rust-anything`'s own recorder. Checkpoint 0 asked whether that arrangement is
strong enough to start Wave A, or whether it is self-referential: a gate that
only proves the port returns *something* the adapter can read would justify
nothing, because the four hardest units sit behind it.

The objection is fair in principle. It was answered by measurement, not argument.

**Decision.** The gate is accepted as sufficient for Wave A, on three properties
that are now checked rather than asserted:

1. **The adapter does not stand between the port and the behaviour.** Each wrapper
   forwards its arguments unchanged and converts only the result, so a trap
   argument still raises the *original's* exception and the recorded error text is
   the original's. Every recorded case therefore names real behaviour, not
   adapter behaviour.
2. **A wrong port fails the gate.** `rust/recording/mutation_audit.py` applies one
   plausible porting mistake at a time to the Python original and replays the
   recordings against the mutant. Eleven mutations, each caught; the ones aimed at
   `lines` are caught by tens of cases, not by one.
3. **The measurement is controlled.** A baseline runs the *unmutated* original
   first, and cases whose recorded result is only `{"$repr": ...}` are excluded
   and counted. Without the baseline, three bugs in the audit itself had produced
   a false 100% catch rate; without the exclusion, `lines` would have scored on
   242 vacuous cases (75% of that recording).

The audit found four real holes, all now closed:

- `lyrics.parse_text` had no case where a lone CR breaks a line, so dropping the
  normalisation welded two lyric lines into one and nothing objected.
- The `lrc` half-up rounding check had been aimed at `adapters`, when
  `format_timestamp` returns `str` and is gated by `lrc`. The recording also held
  no exact half-centisecond value, so the mutation was caught by 1 case in 1,585
  even once aimed correctly; the suite now pins `0.125`/`0.625`/`2.625`/`10.125`.
- **ADR-014 was entirely ungated.** `align` passes `autojunk=False` and `romaji`
  uses the default `True`, and nothing exercised the difference: `autojunk` only
  matters past 200 elements, and the longest argument in the whole `romaji`
  recording was 48 characters while the largest `align` case was 28,560 DP cells
  against a 12,000,000 switch-over to the block fallback. Flipping either one
  passed every gate. Both are now pinned by a targeted test each, and the `align`
  case reaches `_map_with_blocks` on purpose.
- `lines.collapse_repeats`'s off-by-one is caught by only 5 of 692 cases, and the
  `0.0` floor drop by 56 — thin but real.

**Consequences.** Checkpoint 0 stands, but with a named caveat: the gate is
strongest where a mutation is caught by tens of cases and weakest where it is
caught by one. The audit is a standing check, not a one-off — add a mutation
whenever a unit's subtlest rule is identified, and re-run it after any change to
`src/` or to an adapter. The ADR-014 finding is the reason: the most important
decision in the port had no case behind it at all, and only a mutation exposed
that. Treat a `caught 1/N` line as a signal to write a sharper case, not as
proof.

**Rejected alternatives.** (a) Trust the adapter on inspection — this is the
objection being answered, and inspection missed the CR hole. (b) Record every
unit twice, once raw and once adapted — doubles the recordings and still leaves
the `$repr` cases vacuous without the exclusion rule. (c) Require a Rust port of
one unit before trusting the gate — circular: the port's own failures would be
indistinguishable from gate failures until both are trustworthy.

---

## ADR-017: Checkpoints are reported, not gated on approval

Status: accepted (2026-11-21)

**Context.** ADR-006 stopped after each wave for a go-ahead. At Checkpoint 0 the
user answered "start all and finish it", which is a standing approval for the
whole port rather than for Wave A alone.

**Decision.** Port all waves in one session. Each checkpoint is still written up
(`MAP.md` state, gate and replay results, fallback rate) so the work is auditable
and resumable, but the port does not stop and wait for approval at them. The two
decisions that genuinely needed the user — ADR-013 (Demucs seeding) and ADR-003's
romaji fallback if lindera cannot reproduce the cases — are still asked when they
arise, because neither can be answered by measurement alone.

**Consequences.** ADR-006 is superseded in the "stop" part only; its requirement
that checkpoints be reported stands. If the romaji port fails its recorded cases,
work stops at that point and asks, because the fallback changes what the sidecar
must do.

**Rejected alternative.** Stop at each wave anyway — the user said to finish, and a
stop with nothing to decide wastes a round trip.

---

## ADR-018: One binary with two entry points; pure units are library calls, not routes

Status: accepted (2026-11-21)

**Context.** `stt2lrc` has two entry points in Python: `stt2lrc.cli:main` (the CLI,
`[project.scripts]`) and `stt2lrc.api:app` (uvicorn). `rust-anything app front-door`
scaffolds from *one* recording config and infers a single kind from it — it read
`rust-anything.http.json` and produced a server-only `rust/app`. The CLI half
therefore replays 0/253 (`timed out`, then `AddrInUse`), while the HTTP half is
284/284.

Separately, `app wire` hands a unit *commands* or *routes*. That fits `api` and
`cli`, which own those. It does not fit `script`, `lrc`, `lyrics` or `lines`:
they are pure text functions with no route and no argv, called from deep inside
`jobs`. Wiring them as `*` routes would be inventing an API the app does not have.

**Decision.** `rust/app` is hand-owned from here, not regenerated:

* **One binary, two entry points.** `stt2lrc` with arguments is the CLI; the same
  binary with no arguments and `PORT` set is the server. A bare invocation with
  neither prints the argparse error and exits 2, which is what the recorded
  `no-args` case expects.
* **Pure units are library dependencies of `jobs`, not routes.** `script`, `lrc`,
  `lyrics` and `lines` are called directly from the Rust `jobs` module. `api`
  owns the routes; `cli` owns the argv. `app wire` is used for those two only.
* `app lift` stays the finish line: fallback rate 0, every unit gated, then the
  proxy is removed.

**Consequences.** The front door can no longer be regenerated with
`app front-door` (it would overwrite `main.rs` and drop the CLI path); it is
tracked like the bridge crates, with its own hand-written boundary. `app wire` is
usable for `cli` and `api` only. The 284 HTTP cases stay measurable throughout;
the 253 CLI cases become measurable once the `cli` unit (Wave C) lands.

**Rejected alternatives.** (a) Two binaries — doubles the release artifact and
diverges from the one-binary goal in `MAP.md`. (b) Wire each pure unit as a
route — invents endpoints the original does not serve, so the HTTP recording
could not cover them and the route would be untested. (c) Scaffold from the CLI
recording instead — loses the 284 HTTP cases, which are the larger half.

---

## ADR-019: `to_romaji` stays in the sidecar; `align` is pure Rust

Status: accepted (2026-11-21). Supersedes ADR-003.

**Context.** ADR-003 said to port `romaji` to lindera and escalate if the recorded
cases could not pass. They cannot. `romaji.py` reads `feature.kana` from MeCab's 26
fields; lindera 6.2.0's UniDic has 21 columns and no `kana`
(`rust/research/lindera-unidic.md` §3c). The best substitute, `details()[9]`
(`pron`), was measured against this repo's own corpus before deciding:

| Measurement | Result |
| --- | --- |
| differing `kana`/`pron` tokens | 48 of 703 (6.8%) |
| `to_romaji` recording | 3 of 244 fail (4% of the 79 Japanese cases) |
| corpus lines changed | 8 of 348 (2.3%) |
| `align` timestamps changed | **none** — one confidence moves 0.714 → 0.786 |
| `align_fields` cases changed | 1 of 171 |

Every failure is vowel length: `遠のいた` → `tounoita` not `toonoita`; `一等星` →
`ichi tou see` not `ichi tou sei`. Expanding `ー` back to a preceding vowel was
tried as a recovery and rejected: it fixes 8 of 48 tokens and invents new errors
(`もう` → `もお`, which romanises to `moo`, not `mou`), because the mark does not
record which vowel it replaced. `details()[6]` is worse still — it is the lemma
reading, so `待っ` reads マツ.

**Decision.** `to_romaji` moves into the Python sidecar as a fourth op. `align`
is ported to Rust, calling `to_romaji` across the pipe. The user chose this over
accepting the deviation because romaji text reaches the `.lrc` verbatim, so a
vowel-length change is a visible output change rather than an internal detail.

**Consequences.**

* Romaji mode still needs a Python process, for pure text with no GPU. That is the
  cost the decision accepts: correctness of the shipped `.lrc` over independence
  from the interpreter.
* The sidecar grows a fourth op and its slim venv grows `fugashi` + `unidic-lite`
  (small: unidic-lite is ~50 MB, fugashi a few hundred KB).
* `align` depends on the sidecar for `_sound`, so `align` cannot be exercised
  without it. Its own gate stays whole: the recorded `align_fields` cases run
  against the sidecar's `to_romaji`, so both sides are compared end to end.
* The recorded `romaji` cases (1406) stay as the sidecar's gate. They are not
  re-recorded, because nothing about them changes.
* `rust/research/lindera-unidic.md` stays as the evidence, not as the plan. If a
  future lindera ships `kana` (the research notes `lindera-unidic-cwj` would, at
  ~1.2 GB and off crates.io), the port becomes available again.

**Rejected alternatives.** (a) Accept `pron` and re-baseline — cheaper and pure
Rust, but changes 3 recorded outputs and 2.3% of corpus lines, all in text the user
reads. (b) Leave `romaji` in Python *and* never port `align` — loses the gate for
`align`, which is the hardest unit in Wave B, for no gain. (c) Recover `kana` from
`pron` by expanding `ー` — measured above: 8 of 48, with new errors.

## ADR-020: The `align` gate is partial (9/18 caught), and `audio` had a vacuous gate

**Status.** Accepted. Recorded as a measurement, not a defect to wish away.

*Supersedes the gate-justification claim in ADR-016 as it applies to `align`:*
ADR-016's rule still stands, but its conclusion does not hold for this unit until
the audit reaches 17/17.

**Context.** ADR-016 says a gate is justified by a mutation audit rather than by the
adapter it runs behind. The recording audit is 11/11. The Rust audit
(`rust/recording/rust_mutation_audit.py`) was written for `align` and, on its first
honest run, caught **9 of 18** mutations. One of the 18 was a no-op I wrote by
mistake (it added `+ 0.0` in both branches), so the effective score is **9/17**.

Surviving mutations, in the order they matter:

| # | Mutation | Why it survives |
| ---: | --- | --- |
| 1 | `SUB` 10 → 11 | No recorded case has a matched pair adjacent to a substitution where the cost flip changes the chosen path. The DP is pinned on the *outcome*, not the weights. |
| 2 | `GAP` 12 → 10 | Same: the corpus has no case whose alignment hinges on gap-vs-substitution balance. |
| 4 | `cells <= MAX_DP_CELLS` → `<` | Only the 2000-word case is near the boundary, and its `n*m` is nowhere near `12_000_000`. |
| 8 | densest cluster loses to the first | Clusters in the corpus rarely tie on the key. |
| 14 | borrowed words never released | The `false &&` guard disables release, but no case has a line whose words overlap a previous line's after clustering. |
| 15 | emptied sheet still reads the audio | `align(0, [])` is recorded, but the short-circuit returns an empty `Alignment` that is *also* what the general path returns; nothing distinguishes them. |
| 16 | difflib strict tie-break → non-strict | `autojunk=False` is pinned (ADR-014), the `>` vs `>=` in `find_longest_match` is not. |
| 17 | the block path drops its `sort_unstable` | The single `_map_with_blocks` case's blocks are already in order. |

Also found and fixed while measuring, because a hanging gate reports as neither
pass nor fail:

* **A mutation that hangs the gate.** `start = None` → `start = start` while still
  setting `changed = true` made `release_borrowed_words`' outer loop spin forever.
  The audit sat at 99.9% CPU for 25 minutes on its *baseline* run. The audit now
  gives the gate a 180 s timeout and reports a hang as caught, and the mutation
  itself was rewritten to disable the condition instead of the assignment.

* **`audio`'s adapter gate was vacuous.** `UNITS_WITH_ADAPTER_GATE` named
  `duration_fields`, which the adapter module has never defined. The prefix filter
  therefore matched zero cases and the unit reported `0/0 adapter cases match` — a
  pass. The four real prefixes are `probe_fields`, `decode_fields`,
  `preview_fields`, `preview_existing_fields`; with them the unit is **13/13**.

**Decision.** Two things, both about honesty of the gate rather than new code:

1. The `align` claim in `MAP.md`/`HANDOFF.md` is stated as *190/190 + 171/171, and
   9/17 mutations caught*, with the surviving list in `rust/recording/README.md`.
   The gate is **not** described as complete again unless the audit says 17/17.
2. Closing the survivors needs **new recorded cases**, not adapter changes: a corpus
   built to sit on these edges (a substitution beside a gap, a near-`MAX_DP_CELLS`
   case, tied clusters, overlapping lines, a shuffled block case). That is a
   recording job, tracked as such, and it does not block Wave C.

**Rejected alternatives.**

* *Re-record the whole `align` corpus with random long sheets.* Recordings are
  inputs, not oracles: random sheets anchor or error, and neither exercises the
  weights. The eight survivors are each a specific configuration.
* *Drop the mutations that survive.* Turns the audit from a measurement into a
  scoreboard.
* *Treat the hang as a pass.* It would hide a permanent spin in shipped code.
* *Leave `audio`'s prefix as-is.* It was already reporting a pass on zero cases.

## ADR-021: The lifted binary does not start, import, or proxy to Python

**Status.** Accepted. Decided by the `api` port reaching 0.0% HTTP fallback, which
is the ADR-018 lift condition.

**Context.** Through Waves A–C, `rust/app` was a Rust front door in front of a
private Python uvicorn it started for itself (`rust/app-fixtures/serve.sh` through
`original.rs`). Every unported route answered from there, and
`RUST_ANYTHING_FALLBACK_LOG` counted each one so `app replay` could report the
rate. The shape was deliberate: it kept the replay honest per-route instead of
per-binary, and it meant a half-ported server still served rather than 404ing.

With all nine routes ported, that child process reached nothing. It still cost
a venv with FastAPI, uvicorn and python-multipart in the image, a 5–60 s start-up
race before the first request, and a second runtime in every container. A
mutation check made the cost concrete: deleting the route table changed nothing
the recording could see, because the 404 branch answered first.

**Decision.** Remove the proxy from `rust/app`: no `Original` state, no child
process, no `reqwest`. `original.rs` keeps exactly two things — the fallback-log
handshake (creating the file, writing nothing, which is how a 0 rate is
distinguishable from a build that does not count) and the SIGTERM/Ctrl-C handler.
The Python app stays in the tree, untouched, as the reference implementation and
the rollback path (ADR-010).

**Consequences.**

* The HTTP replay reports 0.0% (0/284) with no line written to the fallback log.
  The `record_fallback` function is kept and `#[expect(dead_code)]`ed: it is the
  harness's contract, so a future unported route is *counted* rather than silently
  invisible.
* `CONTAINER-RUST.md` loses `src/` and the FastAPI/uvicorn/multipart packages.
  `/app/.venv` stays because the sidecar needs it (ADR-001, ADR-019), so the image
  shrinks by the web stack, not to nothing.
* Server start-up no longer races a child process, so `PORT` binds immediately.
* A rollback is still one command (the venv's `stt2lrc` / `uvicorn`), because
  nothing in the Python tree was touched.

**Rejected alternatives.** (a) *Keep the proxy as a safety net.* It would keep
answering a route that a future refactor removed, turning a loud 404 into a silent
Python answer — and it would keep the whole web stack in the image for no request.
(b) *Keep the child but stop routing to it.* A process that answers nothing is a
leak with a start-up cost; it was removed rather than idled. (c) *Delete
`record_fallback` too.* Then a regression that reintroduces a fallback would be
uncounted, and `0/284` would mean "we did not look" instead of "there was none".

## ADR-022: The lift is applied by hand, because `app lift` would rewrite the router

**Status.** Accepted. Decided after `rust-anything app lift .` refused on two
structural preconditions and reading its source showed what satisfying them costs.
**A later session must not read this as "the lift is finished":** the sidecar child
survives on purpose and retires by ADR-061, after its own timed and quality gates.

**Context.** `app lift` is written for the scaffolded shape: `app front-door`
generates `rust/app/src/main.rs` and `units/mod.rs`, `app wire` records each unit's
routes in `rust/app/rust-anything.json`, and the lift then regenerates both files
from that state (`front_door_http.rs:units_rs`, `lift.rs:lift_app`). It refuses
before that with `no unit is wired yet` — our state file has `"units": []` — and
`src/main.rs was changed and still calls the original` — ours is hand-written and
calls `original::report_fallbacks()` and `original::shutdown_signal()`.

ADR-018 chose that hand-owned shape deliberately: the recorded 284 cases pin
Starlette's router, not axum's — the 307's absolute `Location`, a 405 whose `allow`
follows registration order, percent-decoded paths, and a 404 catch-all that answers
before a route-level 422. `api.rs`'s `dispatch` is that router. The lift's
`units_rs()` would replace it with `Router::new().route(...)` per recorded route and
regenerate `main.rs`, which throws away the reason the HTTP half is at 0.0%.

The lift's other half is `strip_unit` (`lift.rs:288`): it removes `crate-type`,
`pyo3`, and the generated `python/` package from every unit crate. Our unit gates run
*through* that boundary — `recording/check_rust.py:install` loads
`<crate>/python/<unit>_rs.abi3.so`, which only the pyo3 `cdylib` produces, and the
692 adapter cases plus `rust_mutation_audit.py` need it. Stripping it would delete the
gate while leaving the recording green, which is the failure mode ADR-016 exists to
prevent.

**Decision.** Do the lift's *substance* by hand and skip the command:

1. Delete the last kill switch (`RUST_ANYTHING_UNIT_CLI=original` and
   `cli::run_original` / `original_cli`), so the CLI has no path to Python.
2. Drop `reqwest` from `rust/app/Cargo.toml`; it was the proxy's client and nothing
   imports it.
3. Keep the pyo3 boundaries in the unit crates, with `default-features = false` at
   every consumer (already the case) so the shipped binary links none of them.
4. Leave `units/mod.rs` and `main.rs` hand-written, and point the probes at the
   binary: `app replay --build` stays the HTTP gate.

`rust/app` is already a pure Rust binary: `ldd target/release/stt2lrc` lists libc,
libm, libgcc and the loader, and no libpython. The only Python left on the serving
path is the sidecar child (ADR-001, ADR-019), which the app spawns rather than links.

**Consequences.**

* `app lift` stays unrunnable on this tree, and ADR-018's hand-owned shape survives
  with its 284/284. A future session should not try to satisfy the tool by
  scaffolding a front door: that would trade a measured gate for an unmeasured one.
* The unit crates keep their Python boundary and their `python/` build output, so
  the repository is larger and `cargo build` there still needs an interpreter
  available. That is the price of keeping 4,866 recorded cases and the mutation
  audit alive; it costs the *shipped* binary nothing.
* Making the units plain libraries becomes a separate, optional change, and it must
  move the adapter gate to Rust tests in the same commit that removes the boundary —
  never before, or the gate goes quiet.

**Rejected alternatives.** (a) *Run `app wire` for each unit, then lift.* Wire
rewrites `units/mod.rs` from `rust/app/rust-anything.json`, whose `routes` are the
recorded *paths* rather than the handlers; the Starlette semantics would be replaced
by axum's and the 284 would have to be re-earned against a different design.
(b) *Run lift and repair the two files afterwards.* The lift writes only when its
whole checklist passes, and its checklist includes the stripped-crate build, so the
repair would be applied to a tree whose gate no longer runs.
(c) *Strip the units but keep `python/` as a prebuilt artifact.* Then the gate loads
a stale `.so` unrelated to the `port.rs` it claims to test — worse than no gate.

## ADR-023: `Containerfile.rust` ships with `/models` as a volume, and a cold volume is a documented first-run step

**Status.** Accepted, after building and running the image end to end.

**Context.** The image mounts `/models` as a volume and sets `HF_HOME`/`TORCH_HOME` to it,
so a rebuild does not re-download the weights (ADR-008's shared layout). The sidecar then
sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing torch
(`protocol.py:configure_libraries`), because on a warm machine the two weight sets are
already cached and the offline path is faster and silent.

Those two choices are each right and together produce a bad first run: a fresh volume has
nothing in it, the sidecar refuses to fetch, and the job dies with

```
LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder ...
outgoing traffic has been disabled
```

which names neither the mount nor the offline switch. Measured on this machine with a
fresh `/models`: exit 2, no `.lrc`, after Demucs had already run.

**Decision.** Keep both. The image is CPU-by-default and the model cache is a volume
because 3.0 GB does not belong in a layer, and a sidecar that phones the Hub on every load
is the wrong default for the case that matters (a warm machine serving requests). What
changes is the documentation and the recipe: `rust/CONTAINER-RUST.md` carries the
first-run section, the `-e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0` command that
populates the volume, and the two-line error so it is greppable. `cutover.sh`'s step 4
points at the same file.

**Consequences.**

* A first run on a cold volume still fails, by design, but no longer silently: the
  failure is documented with its exact text and the one-command fix.
* A warm run is offline, silent and fast — the property the switch was added for.
* Seeding `/models` from a warm machine works unchanged, because the layout is HF's own
  and ADR-008 keeps it identical between the Python and Rust stacks.

**Rejected alternatives.** (a) *Default `HF_HUB_OFFLINE=0`.* Every start-up on a warm
machine would then take a Hub round trip, and an air-gapped deployment would break in a
different way. (b) *Bake the weights into the image.* 3 GB per layer, re-downloaded on
every rebuild, and the volume exists precisely to avoid that. (c) *Download the weights at
build time into `/models`.* A build step that reaches the network and writes into a volume
populated at run time does nothing: the volume shadows it.

## ADR-024: The mutation audit measures both gates, and the real score is 16/16

**Status.** Accepted. Supersedes ADR-020's score of 9/17; ADR-020's surviving-list
reasoning and its "no scoreboard" rule still stand.

**Context.** ADR-020 measured the `align` gate by running
`rust/recording/rust_mutation_audit.py`, which mutates `rust/align-rs/src/port.rs`
and re-runs `check_rust.py align` — the *adapter* gate, 171 recorded cases. It
reported 9/17 caught and listed eight survivors, and every document since has
repeated that number.

That measurement was incomplete in one direction only: the crate has a second
gate, its own `cargo test`. Probing the eight survivors against it showed four
were in fact pinned:

| Mutation | Pinned by |
| --- | --- |
| borrowed words never released | `port::tests::a_line_borrowing_its_predecessors_words_is_un_anchored`, `release_is_transitive_through_an_un_anchored_line` |
| emptied sheet still reads audio | `port::tests::an_empty_sheet_is_answered_before_the_audio_is_read` |
| difflib strict tie-break → non-strict | `port::tests::the_two_mappers_pick_a_different_one_of_a_repeated_run` |
| (and 9 is a no-op, already excluded) | — |

The empty-sheet mutation is the sharpest case, and it exposed a real structural
fact rather than a scoring error: the guard is written **twice**, once in
`port::align` and again in `lib.rs`'s `#[pyfunction]` wrapper, because the wrapper
must answer before it touches the `words` argument. So mutating `port.rs`'s copy is
invisible to the adapter gate *by construction* — the wrapper short-circuits first.
That is a correct wrapper (it reproduces `align.py:109` exactly) and an incomplete
gate, and only the crate's own test sees the copy that is actually under test.

**Decision.** Four things, in order of what they change:

1. The audit runs **both** gates for every mutation and reports which caught it. A
   mutation the adapter gate misses but `cargo test` pins is printed as
   `caught ... (the adapter gate misses it; a crate unit test pins it)`, not as a
   survivor. The baseline requires both gates to pass, so a broken suite cannot
   inflate the score either. This alone moved 9 → 12.
2. **Three new recorded cases** close mutations 2, 4 and 8 honestly. Each was found
   by searching for an input that separates the mutated port from the clean one,
   then recorded from the *Python original* (`replay.sh adapters`), never written
   from the port's own output:

   | Mutation | The case | Recorded size |
   | --- | --- | --- |
   | `GAP` 12 → 10 | `asr="aba"`, line `"bcab"`: one gap plus two matches must beat two substitutions; at `GAP=10` the line stops anchoring entirely | 3 words |
   | densest cluster | Two match clusters more than `LONG_WORD` apart, the later one denser: `max(clusters, key=density)` must take the second | 6 words |
   | `cells <=` → `<` | Exactly 12,000,000 cells (3750 × 3200), where the two conditions select different mappers; coverage 0.6553 vs 0.2188 | 1 word, 3,200-char line |

   That third case turned out to pin **two** mutations, which corrected a wrong
   conclusion reached earlier in this same piece of work. Before it was recorded,
   `SUB` 10 → 11 looked unfalsifiable: an exhaustive search over 64,516 binary and
   18,973 ternary pairs up to length 7 found no input whose mapping changed. The
   12-million-cell input does, because at that length the DP meets many positions
   where six substitutions tie five gaps, and the weight decides them. A failed
   search is evidence about the search, not about the code — the search space up to
   length 7 was simply too short.

3. **Two mutations are proven no-ops and excluded from the denominator**, the same
   way mutation 9 already was. `NO_OPS` now holds the confidence-rounding edit and
   the missing `sort_unstable`. The sort is a no-op *in this codebase* rather than
   in general: it exists to drive the adjacent-block merge loop, and
   `map_with_blocks` paints each `(a, b, size)` independently, so ordering cannot
   change the mapping. Verified two ways — 1,192,464 short pairs and 20,000 random
   pairs to 200 chars gave identical mappings unsorted, and deleting the sort from
   the Rust port still passed all 173 adapter cases of the time.
4. The score is **16/16 caught, 0 survivors**, exit 0, and `MAP.md`, `HANDOFF.md`
   and `rust/recording/README.md` say so.

**Consequences.**

* ADR-020's table is superseded entirely: of its eight survivors, three are pinned
  by crate tests, four by three new recorded cases, and one (`sort_unstable`) is a
  proven no-op.
* ADR-020's rule was "not complete below 17/17". The honest denominator is 16, not
  17, because mutation 9 was always a no-op — so the gate now meets that rule on
  its own terms, and the `align` gate can be described as complete for the first
  time since ADR-020 was written. **16/16 is not a claim that the port is perfect:**
  it is a claim that every mutation this audit knows how to make is caught by
  something, and the audit's mutation list is itself an authored artifact.
* The adapter corpus grew 171 → 174 in the process. All three additions were
  recorded from the Python original by `replay.sh adapters`; none was written from
  the port's output. Each re-recording was checked to carry over every existing
  case unchanged (692 → 694 → 695) before it was accepted, so an accidental drift
  in unrelated cases could not hide inside "two new cases".
* The audit is slightly slower (a `cargo test` per mutation) and much harder to
  misread: "MISSED" now means no gate in the crate pins the rule.

**Rejected alternatives.** (a) *Leave the score at 9/17 because that is what the
adapter gate sees.* It reports a false gap between the gate and the code, and
invites new recorded cases for rules a unit test already pins — work that would
prove nothing. (b) *Count the crate tests only and drop the adapter gate.* The
adapter gate is what ties the port to the Python original's recorded behaviour;
the unit tests only know what their author asserted. (c) *Move the empty-sheet
guard out of `lib.rs` so the adapter gate can see it.* That would break
`align(0, [])`, which must succeed without reading `words`; the duplication is the
correct behaviour, not the defect.

## ADR-025: The server binds loopback by default; the container overrides it

Status: accepted (2026-11-21)

**Context.** `rust/app/src/main.rs` bound `0.0.0.0` unconditionally, with no way to
change it. That was inherited from the Python *container's* `CMD`
(`--host 0.0.0.0`), but the Rust binary has no separate container CMD — one binary
is both entry points (ADR-018), so the container's requirement leaked onto bare
metal. On a laptop it meant the transcription UI was reachable from every device on
the LAN.

The Python app on bare metal does **not** behave that way: `README.md` starts it
with a plain `uvicorn stt2lrc.api:app --port 8000`, and `uvicorn`'s default host is
`127.0.0.1`. So the port onto bare metal was not only unsafe, it was also a
behaviour difference from the original — the exact kind the port is supposed to
avoid.

**Decision.** A `STT2LRC_HOST` variable, parsed with `ToSocketAddrs`:

* Unset or empty → `127.0.0.1`, matching `uvicorn`'s bare-metal default.
* Set → used as given, so `0.0.0.0` remains available deliberately.
* Unresolvable → `error: STT2LRC_HOST=… is not a usable host: …`, exit 2. It does
  **not** silently fall back, because binding somewhere the operator did not ask
  for is how a service becomes exposed by accident.

`Containerfile.rust` sets `STT2LRC_HOST=0.0.0.0`, since a published port
(`-p 8000:8000`) cannot reach a process bound to the container's own loopback. That
is the same reason the Python image passes `--host 0.0.0.0`.

The quadlet publishes on loopback regardless: `PublishPort=127.0.0.1:8000:8000`.
So "reachable from the LAN" now needs two deliberate changes, not zero.

**Consequences.** The HTTP gate had to be re-run, because the bind address is
start-up code shared by every route; 284/284 still passes. Bare-metal and container
now differ in exactly one variable, declared in the image, rather than in code.

**Rejected alternatives.** (a) *Keep `0.0.0.0` and document it.* A LAN-exposed
transcription UI with an 80 MB-per-upload cap is not a default worth documenting
past. (b) *Default to `0.0.0.0` and set `127.0.0.1` in the bare-metal start
command.* The safe value would then depend on remembering a flag, which is the
failure mode being fixed. (c) *Bind a Unix socket on bare metal.* Changes the
recorded HTTP behaviour and the Python app's contract, for a problem `STT2LRC_HOST`
already solves.

## ADR-026: The canonical server runs as a Podman quadlet, on the CPU image

Status: active for the container recipe; the *container-as-canonical-server*
part is superseded by ADR-030

**Context.** A working port is not a running service. After a reboot the
bare-metal server on 8000 was simply gone, and the two servers left running from
earlier smoke tests pointed at empty `/tmp` work directories (one had used 0 bytes)
and were running an executable the build had since replaced — both showed
`(deleted)` in `/proc/<pid>/exe`.

The user chose the container as the way to run it, over a systemd unit for the bare
binary. The image is CPU-only torch (`cuda: False` inside it) while this host has a
CUDA GPU, so that choice has a measured cost rather than an assumed one; the numbers
are in `CONTAINER-RUST.md`.

**Decision.** `~/.config/containers/systemd/stt2lrc.container` (a quadlet), which
generates `stt2lrc.service` and is enabled with `systemctl --user enable --now`.
It restarts on failure and on boot; the user already has lingering enabled, so it
runs without a login session.

* `PublishPort=127.0.0.1:8000:8000` — loopback on the host, per ADR-025.
* `Volume=…/work:/work` — the real work directory, not a throwaway.
* `Volume=~/.cache/huggingface:/models:ro` — read-only, because
  `HF_HUB_OFFLINE=1` means the sidecar only reads it; a read-only mount cannot
  corrupt 3 GB of weights on a bad write.
* No `:Z` relabel — this host has no SELinux.

**Consequences.** `localhost:8000` survives reboot. The bare-metal binary is still
the faster path for one-off CLI work and still the rollback; nothing forces CLI use
through the container. `podman build` must be re-run after any code change, which
is the standing cost of this choice.

**Rejected alternatives.** (a) *A systemd unit for the binary directly* — faster and
GPU-capable, but the user asked for the container, and the unit would need a
`PATH`/venv arrangement for the sidecar that the image already solves. (b) *`podman
generate systemd` from a running container* — the unit then records whatever flags
that container happened to have, and drifts when the image changes; a quadlet is
the source of truth. (c) *Restart the `/tmp` smoke servers properly* — they were
never the real thing; their work directories were empty.

## ADR-027: Cross-device output differs in whisper too, not only in Demucs

Status: accepted (2026-11-21)

**Context.** ADR-013 measured that the separator is not device-stable, and closed
with: "Whisper itself is stable on a fixed stem (three runs, one hash), so the
whole spread comes from Demucs." The first clause is true — on one device. The
second clause is what the port's own container run contradicted.

Two runs of the same song differed by 88 of 91 lines, and the container job's note
said `stem reused from cache`, so the comparison was confounded: the container had
reused an **older** stem written on Nov 16, not one it had just made. That made it
impossible to tell a Demucs difference from a whisper difference.

**Measurement.** One stem file, `388d049f…`, copied identically into two work
directories, so no decode and no Demucs runs in either (`stem reused from cache` in
both logs). Then only the device differs:

| Run | Device | Wall time | Output |
| --- | --- | --- | --- |
| container, pre-seeded stem | CPU (4 threads) | 234.6 s | 91 lines, `1367fae1` |
| bare metal, same pre-seeded stem | CUDA | 28.4 s | 93 lines, `35286e22` |

50 lines differ, and stripping the `[mm:ss.xx]` prefix still leaves 12 differences:

```
< をのみ干す夢を見たただ          > を飲み干す夢を見たただ
< 僕は君と僕は…                   > 僕は君の僕は…
< ご視聴                         > ご視 / 聴
```

So whisper's greedy decode itself diverges across devices: different kanji
(`のみ`/`飲み`), a different particle (`と`/`の`), and a different token split
(`ご視聴` as one line versus `ご視` + `聴`). This is a dependency-level property of
CUDA versus CPU kernels, not a defect in the port — the same whisper build is used
on both sides, and `rust/app-cases` never runs the ML stages, so no gate claims
otherwise.

**Decision.** Treat CPU and GPU as **separate output domains**, and record it rather
than promise parity:

* Each domain is internally reproducible: same stem, same device, same file. Proven
  twice per device (CPU `42a0308c` twice on a fresh stem; and the quadlet-served
  job `1367fae1` is byte-identical to a *separately launched* container CLI run on
  the same pre-seeded stem — 235 s each, different processes, different work dirs).
* Crossing domains is not reproducible and is not a bug to chase. A `.lrc` made on
  CPU is valid and format-correct; it is just not the file the GPU would have made.
* The stem cache is **device-contaminated by design**: it is keyed by upload digest
  only, so a stem that the GPU separated will be silently reused by a CPU run and
  vice versa. That is desirable for speed (a job after the other path is fast) and
  it does not create the divergence above, which persists on an identical stem.

**Consequences.** The container's ~7.3x slowdown and its different text are two
different costs of the same choice, and both are now documented (`CONTAINER-RUST.md`)
instead of only the timing. ADR-013's conclusion — seed `separate()` so a song is
repeatable — still stands and is unaffected; it was a statement about *one* device.

**Rejected alternatives.** (a) *Pin the container to a GPU image so both paths
match.* No `nvidia-ctk`/CDI on this host, so it would not run here at all; and it
would trade the container's whole reason for existing (deployability) for parity
that `rust/app-cases` does not require. (b) *Key the stem cache by device* so the
two can never share a stem. It would hide the divergence rather than fix it (the
divergence survives an identical stem), and it doubles Demucs work whenever the
same song is run through both paths. (c) *Amend ADR-013's sentence in place.* ADRs
are never rewritten; this supersedes only that one inference, and ADR-013's decision
is untouched.

## ADR-028: One file per box, split in the page only

**Context.** "Time my lyrics" had a single drop zone that sniffed each dropped
file's extension and filed it into `files.align.audio` or `files.align.lyrics`.
Its input carried `multiple`, and the handler looped, assigning into *one* slot
per kind. Dropping two songs therefore kept the last one and said nothing: the
wrong file was transcribed with no error. The API was never the problem —
`POST /api/jobs` already takes exactly one `audio` and one `lyrics` (Python
`api.py` and the Rust port alike). This is a UI correctness defect.

**Decision.** Split the align panel into two boxes, one per kind, and enforce one
file at both layers:

* `accept` on each input is the filter a *picker* can express.
* Drag-and-drop ignores `accept`, so `wireDrop` also takes a `kind`: a lyric
  dropped on the song box is refused, and a second file is refused rather than
  replacing the first. A refusal reuses the existing shake (`sttBeat`'s
  `ignored`), so there is no new animation.
* A filled box replaces its drop zone with the file name and a `×` that clears
  only that slot; `#go-a` re-disables while either slot is empty.
* Transcribe and Add romaji keep their single box, unchanged: their one box is
  already unambiguous. The `role="button"` a11y fix is applied to all three.

**Consequences.** The page and the gate move together: `http-index-html` records
`GET /` verbatim, so the body snapshot was re-recorded and the HTTP gate returned
to 284/284. `src/`, `tests/` and the API are untouched.

**Rejected alternatives.** (a) *Keep one box and auto-route two dropped files.*
It guesses, and the guess is invisible; strict matching is predictable and the
per-box `accept` already tells the user what belongs where. (b) *Add `position`
to the job JSON for the queue display.* The job body is compared byte-for-byte to
the Python original and `src/` is frozen, so a Rust-only field fails every
polling case; `/api/health` already publishes the count. (c) *Prune `work/uploads`
when a job finishes.* `/api/jobs/{id}/audio` streams `job.source` from that
directory, so it would silence a finished sheet. The job table is in memory, so
after a restart no id answers at all and those bytes are provably unreachable:
`Engine::sweep_uploads` runs at start-up and nowhere else.

## ADR-029: The glass needs a ground field, and both contrast modes remove it

**Context.** The glass bars carried `backdrop-filter: blur(24px) saturate(1.4)`
and were still invisible. That was not a CSS bug: `backdrop-filter` samples what
is *behind* the element, and the page's canvas was a flat `#161618`. Blurring a
flat colour returns that colour, and `saturate()` needs colours to saturate, so
the bar composited back to exactly `--canvas` and read as an opaque strip. The
material was present and had nothing to act on.

**Decision.** Keep the material and give it something to sample: one `body::before`
layer, `position: fixed`, `inset: 0`, `z-index: -1`, holding two large radial
washes in the existing 118deg blue/aqua family - ink: `#2E3E96` at .22 top-left and
`#35B3C4` at .16 bottom-right; cream: `#1B2456` at .07 and `#2E3E96` at .05. The
layer is **static**: no drift, no parallax, so `prefers-reduced-motion` needs
nothing. It is removed outright under `prefers-reduced-transparency` (with no blur
there is nothing to feed) and under `prefers-contrast: more` (the wash costs
contrast, and that query asks for it back).

**Consequences.** The blur finally has an edge: where a blob crosses a bar it
reads diffused, and on the open page it reads sharp. Measured contrast still
clears AA on both grounds - `--text` 14.19:1 on washed ink (from 15.78),
`--dim` 6.80:1 (from 7.56), `--dim` on cream 4.85:1 (from 5.51). Aqua stays at
artwork presence and never carries text; the accent still belongs to `.go` alone;
and the two-blur-region rule is unchanged (`body::before` is a paint layer, not a
`backdrop-filter`).

**Rejected alternatives.** (a) *Change nothing; the material shows when content
scrolls under it.* True, but with an empty page it is mathematically identical to
an opaque bar, which is what prompted the question. (b) *Put glass on the cards and
drop boxes.* Rejected in the conversion: content stays opaque, and a blur inside
the blurred bar would blur a blurred backdrop. (c) *An animated or parallaxed
gradient.* It would need a reduced-motion path of its own for a background nobody
is meant to watch.

## ADR-030: The canonical server is the host binary on the CUDA venv

**Context.** ADR-026 made the rootless quadlet the canonical server, publishing
`127.0.0.1:8000` from `stt2lrc-rust:latest`. That image is CPU by construction
(`Containerfile.rust` installs torch from `https://download.pytorch.org/whl/cpu`),
and this host cannot pass the GPU in anyway: there is no `nvidia-container-toolkit`
and no CDI spec, so `cuInit` inside a container returns 100
(`CUDA_ERROR_NO_DEVICE`) even with `/dev/dxg` and `/usr/lib/wsl` mounted. Verified
on this machine: the image's own interpreter reports `torch 2.6.0+cpu, cuda False`,
while `rust/sidecar/.venv` reports `2.6.0+cu124, cuda True, RTX 3070`.

The cost was measured rather than assumed, same 75 s clip, both cold-stem, one run
each on the same machine:

| Run | Device | Wall time |
| --- | --- | --- |
| host unit `stt2lrc-host.service` | CUDA | **20.0 s** |
| `stt2lrc-rust:latest` on `:8001` | CPU | **200.7 s** |

**10.0x**, and the earlier longer-song figure in CONTAINER-RUST.md (50.4 s CUDA vs
370.0 s CPU, 7.3x) points the same way. The user asked for the GPU by name.

**Decision.** `rust/stt2lrc-host.service` is the canonical server: a
`systemd --user` unit whose `ExecStart` is `rust/app/target/release/stt2lrc`,
`WorkingDirectory` at the checkout, `STT2LRC_SIDECAR_PYTHON` pointing at
`rust/sidecar/.venv/bin/python`. The quadlet is stopped, its unit-file name is
moved aside so the generator stops producing `stt2lrc.service`, and the host unit
declares `Conflicts=stt2lrc.service` so the two can never both hold `:8000`.

The unit is deliberately **not** called `stt2lrc.service`: the quadlet generator
owns that name, and a hand-written file with it is a collision rather than a
replacement.

**Consequences.** This supersedes the *container-as-canonical-server* half of
ADR-026 only; ADR-025's loopback default and ADR-023's warm-model rule still hold,
and the container remains a working CPU deployment for a machine with no GPU. The
CPU and GPU output domains stay separate (ADR-027) — a stem separated on CPU is
reused by a GPU run, so any timing comparison must clear `work/cache` first, and
switch deployments deliberately rather than comparing across them.

**Rejected alternatives.** (a) *Keep the container and install the toolkit.* It
still needs a ~5 GB CUDA wheel rebuild plus `nvidia-ctk` on WSL2, and the image's
torch index makes the current image unusable on GPU no matter what is passed in.
(b) *Run both and let the user pick a port.* Two deployments sharing one stem cache
across two device domains is exactly the ADR-027 trap, and it doubles what has to
be kept green. (c) *Leave the quadlet enabled and rely on `Conflicts=`.* Whichever
systemd resolves first would win, which is not a decision.

## ADR-031: A job survives a refresh by remembering its id per tab

**Context.** The server keeps a running job alive, but the page lost it: the URL is
always `/`, nothing on load asks the server what it has, and `GET /api/jobs` answers
`405 Method Not Allowed` — a recorded gate case, because the Python original does
the same. So a refresh during a long Demucs pass showed an empty panel while the
work continued.

**Decision.** `web/index.html` stores the last job id per mode under
`stt2lrc.job.<mode>` and the visible tab under `stt2lrc.mode` — the same
`localStorage` convention as `stt2lrc.theme`. On load, `restoreMode()` runs before
`resume()`, which asks `GET /api/jobs/{id}` (a route that already exists) for each
remembered id and reattaches through the already-tested `openJob` path.

The restore is deliberately quiet and follows the *job's* mode, never the mode it
was remembered under, so a background job is adopted into its own tab instead of
pulling the user across on load. A `404` forgets the key, and a job that failed
while the page was away forgets it too rather than painting an empty table with a
live Download button.

**Consequences.** No new route, no change to the job JSON, and no gate re-record
beyond the page body snapshot that any `web/index.html` edit needs. The honest
limit: the id is the *page's* memory, so a refresh on a different device cannot
find it — that would need `GET /api/jobs`, and therefore a Python change first.

**Rejected alternatives.** (a) *Add `GET /api/jobs`.* Refused: it breaks the
byte-for-byte contract with the Python original, the same trap that stopped a
`position` field. (b) *Put the id in the URL only (`?job=<id>`).* Survives a hard
refresh but not the common case of a reload with the address bar untouched, and it
makes the id a shared link to someone else's machine it cannot resolve on.
(c) *Keep the whole job in `localStorage`.* Rows are the server's truth and an
editable sheet would race the poll; only the id is safe to keep.

## ADR-032: Server text is escaped before markup, and both parsers bound recursion

**Context.** A read-only audit found three defects on the request path, two of
which are code the Python original does not share:

1. `paintStatus` and `start` wrote `job.error`, `job.note`, `job.warnings` and the
   upload's `detail` through `innerHTML`. The 413 path echoes the raw upload
   filename, so a file named `x.<img src=x onerror=…>.mp3` came back as live markup.
2. `POST /api/jobs` read the body with `to_bytes(body, usize::MAX)`, so a large
   post was an allocation before any size check ran. The Python original streams to
   a spooled temp file and caps while copying, so the two never agreed on this.
3. `pyjson::loads` recursed once per nesting level with no limit, where Python's
   `json.loads` raises `RecursionError` — a catchable exception — for the same
   input. Deep JSON aborted the Rust process and took the running job with it.

**Decision.** `esc()` escapes server text at the four `innerHTML` sinks; it lives
inside the `modes:` block because that block is extracted and run on its own by
`tests/test_ui_mode.py`. The body ceiling is `2 * max_upload + 1 MiB`, applied in
`answer()` where the buffering happens. `pyjson` counts depth and returns
`Recursion limit exceeded` past 128, which surfaces as a `422` like any other
decode error.

Proven, not assumed: the shipped `paintStatus` run under node emits
`&lt;img src=x onerror=alert(1)&gt;` and keeps its own `<div class="warn">`; a
5000-level array answers `422` with the server still up; a 382 MB body is refused
in 0.19 s with the process at 164 MB RSS.

**Consequences.** Four `esc()` calls and one depth counter; no recorded case moved,
because none of the gate cases carry a hostile filename, a deep body or an oversize
post. The escaping is deliberately at the sink rather than at the source: the
server still echoes the filename verbatim, which is what the recorded 413 body
expects, and the page is what stops it being markup.

**Rejected alternatives.** (a) *Strip the filename from the 413 message.* Cleaner,
but it changes a recorded response body for a bug the client can fix on its own.
(b) *Set a CSP and treat that as the fix.* Useful in depth, not a fix: the page has
one inline script and one inline style, so a policy strong enough to stop the
payload would need extracting both, for a file that ships as one page on purpose.
(c) *Rely on `DefaultBodyLimit`.* It does not apply to a manual `to_bytes`, and the
limit has to be the same number `_save` enforces.

## ADR-033: The tab strip gets its own edge tokens, and the capsule owes 3:1

**Context.** "I don't see any line between time my lyrics, maybe need to add a line
black so it feel visible." The report was about the selected tab, and it was
literally true. The capsule's fill is `--glass-2`, which is `--glass` at a higher
alpha — the same colour — so capsule against bar composited to **1.08:1** on both
grounds (cream `rgb(253,253,253)` against `rgb(243,244,244)`; ink identical). Its
border was `--glass-edge-hi`, `white .70`, which measures **1.01:1** on cream: a
white line inside a white fill. The strip's own frame, `--glass-edge`, was
1.36:1. Nothing about the strip was visible except the label's colour change.

**Decision.** Two dedicated tokens, rather than repurposing the bars' existing
`--glass-edge` / `--glass-edge-hi`:

- `--edge-frame: rgba(215,213,207,.16)` — the strip's outline, kept deliberately
  quiet so it frames without competing with the capsule.
- `--edge-sel: rgba(215,213,207,.46)` — the capsule's outline, the one that has to
  be seen.

Under `@supports (color: light-dark())` they become
`light-dark(rgba(27,36,86,.28), rgba(215,213,207,.16))` and
`light-dark(rgba(27,36,86,.55), rgba(215,213,207,.46))`, because a cream ground
needs navy and an ink ground needs the warm grey. The capsule keeps its lighter
fill; the *line* is what carries the selection.

`prefers-contrast: more` adds `.tabs { border-color: var(--text) }`. The frame is
the quietest hairline on the page by design, which is the wrong answer when the
query is asking for contrast back; both contrast modes already forced `.ind` to
`var(--line)` / `var(--text)`.

**Consequences.** Measured from the shipped CSS against the composited bar:
capsule **3.44:1 cream / 3.47:1 ink**, clearing WCAG 1.4.11's 3:1 for a control
boundary; frame 1.75 / 1.49, deliberately below it because it is a group boundary
and not a control. `--glass-edge` and `--glass-edge-hi` are untouched, so the bars
did not change. The capsule is still a fill and not a second `backdrop-filter` —
the existing reason for that holds and is unrelated to this fix.

**Rejected alternatives.** (a) *Repurpose `--glass-edge-hi` for the capsule.* It
would have raised the bars' edges too, and the report was not about the bars.
(b) *Give the capsule a solid `var(--line)` border everywhere.* Passes easily but
reads as a drawn box rather than glass, and the light-dark pair gets the right
weight on each ground without a second rule. (c) *Add a bottom rule under the tab
strip* (a literal "line between"). It would separate the strip from the panel,
which was never hard to see, and leave the actual defect — an invisible selection
— in place.

---

## ADR-034: A loud, wordless span in the vocal stem is transcribed again

Status: active; point 3's "padded runs that touch are merged into one slice" is
superseded by "0010. The model's segments are the line breaks" in the
worktree-decisions dir (a merge may not exceed Whisper's 30 s window)

**Context.** `tools/accuracy.py` scored the only timed reference,
`samples/m2-ja/1-06 Tale of the Deep-sea Lily`, at a 190 ms median but only 70% of
lines within ±300 ms and a **7790 ms** worst line. The worst four lines were all
`もっと縋ってよ` / `もういらないからさ` / `ねぇ` / `そっと塞いでよ`, crammed into
182.1–183.5 s against reference times of 174.31, 175.44, 178.11 and 182.43.

Three hypotheses were tested and killed. The aligner was not at fault: line 47 *was*
anchored, just on a coincidental `そっと`/`もっと` match. The reference was not at
fault: measuring the vocal stem second by second shows real singing at 174–176.5,
178–178.5 and 182–184.5 — exactly the reference times. Energy in the **mix** could
not adjudicate (every window peaks near 0.98), which is why the check had to be run
on the stem.

The root cause is Whisper's recall: the first pass emitted **nothing** between
158.4 s and 181.9 s. Re-transcribing only the 168–186 s slice recovered the stanza
on the first attempt (`そっと座ってよ` at 174.06, `もういらないからさ` at 175.32,
`ねぇ` at 177.88).

**Decision.** After the first pass, find spans where the stem is loud and no word
overlaps them, re-transcribe each span on its own, and merge the words back:
1. A window is *heard* when a word **overlaps** it, not when a word starts in it.
2. "Loud" is `0.15 × p95` with an absolute floor of 40 (mean absolute int16). The
   reference stem's instrumental sits at 5–9 and its quietest sung second at 813.
3. A run shorter than 3 s is a breath; padding is 1.5 s per side, clamped to the
   track, and padded runs that touch are merged into one slice.
4. At most 4 slices per song, and any failure (energy read, slice, decode) returns
   the first-pass transcript unchanged. A repair pass must never be able to make a
   job worse than not having it.

**The offset is the whole trap.** `_slice_stem` writes audio that starts at 0, so
Whisper's times are slice-relative and must be shifted by the slice's start. The
first implementation forgot this and appeared to work — the recovered words arrived,
the hole closed — while every one of them landed at ~1.5 s and the worst-line error
stayed at 7510 ms. A merge test that only checks *which* words came back cannot see
it; the test asserts `start + 0.5`.

**Result.** 7510 → **570 ms** worst line through the live GPU service, all four
lines anchor, and the score went 190 ms median / 70% within ±300 ms / 7790 ms worst
to **170 ms / 75% / 570 ms**.

**What is left, and why it is not tuned away.** Four levers were measured against
this reference and every one is already at its best:

* `lead_in`: -0.2 wins over -0.6 … +0.3 on both the whole reference and the
  high-confidence onsets, and the trend asks for *more* negative — so the residual
  is not a lead-in error. (This also re-confirms the `_lead_in()` default; it was
  already right.)
* Phrase-initial shifts: every variant (anchor after a gap, +0.15 … +0.3 s) scored
  worse than leaving it alone.
* Line length: no correlation — 200 ms for short lines, 120 ms for long ones.
* Stanza repair: that *was* real, and it is the part this ADR fixed.

Against the 11 lines where the reference agrees with the stem's own onset to within
150 ms, the reference scores 100% within ±300 ms and this aligner scores 55%, every
one of them **early**. The residual is in Whisper's word boundaries on legato
singing, where the stem is uniformly loud and there is no onset to snap to. The
90% target is left in place deliberately: reaching it on 64 lines of one song would
be fitting the sample, not fixing the aligner.

**Consequences.** Two implementations carry this, because the sidecar owns its own
copy: `python/src/stt2lrc/transcribe.py` (used by `jobs.py`, and by the container's Python
fallback) and `rust/sidecar/stt2lrc_sidecar/ops.py` (used by the canonical Rust
host). They must be changed together or the accuracy harness will pass against one
server and fail against the other — which is exactly how the Python-only version
looked fixed while the live service was unchanged. Costs one extra Whisper pass per
hole, roughly 1 s per slice; a song with no holes pays only the energy read.

**Rejected.** (a) *Raise the aligner's sampling or drop `min_confidence`.* The words
were not there to sample; a lower bar would have anchored more lines on noise.
(b) *Interpolate the missing lines better.* Three of the four were already
interpolated by character count and were up to 6.7 s off, because interpolation
cannot know where a stanza starts. (c) *Pass Silero VAD back in.* ADR-009's note
already records it deleting real stanzas; it would deepen this hole, not close it.
(d) *Re-run the whole song a second time and take the union.* Costs a full pass on
every song and still cannot say which output is right where the two disagree.

---

## ADR-035: The now-playing pane is a second scroll box that follows the audio

**Context.** The user asked for "another box with 10 lines of lyrics with another
scroll, so i can scroll this on box without using the main scroll", and then
"when i play the music, the lyrics will follow also". The `.lrc` table is the
authoritative sheet and is tall; reading along with playback meant the whole page
scrolling, which moves the player controls and the tab strip off screen.

**Decision.** A second pane (`#nowbox`) shows the same lines, at ~10 rows, with its
own `overflow-y: auto`, and highlights the line the audio is inside.

* The highlight is `.now` on the pane's `<li>` only. It **never** touches
  `state.sel`, so clicking a row in the main table keeps its selected state while
  the pane marks a different line — two independent meanings, two independent marks.
* Follow is driven by `timeupdate`, `seeked` and `play`, and only scrolls when the
  lit line has left the pane's view: a line already visible must not jitter.
* A manual `wheel` or `touchmove` in the pane turns follow off and shows
  `Follow: on/off`; pressing it re-arms and jumps to the current line.
* Hidden when `plays_audio` is false: a romaji-only job has no timeline to follow.
* `aria-live` stays **off**. A line changing every few seconds would flood a screen
  reader; the pane is a visual aid, and the table is the accessible document.

**The bug worth recording.** `.now` must keep `position: relative`. Without it,
`offsetTop` measured from the page (~1192 px) instead of the pane, so the scroll
target was computed against the wrong origin and the highlight never came into
view. No node-stub test can catch this — it is a computed-layout fact — so it is
pinned by a CSS assertion in `tests/test_ui_follow.py`, and the live check is
`litTop: 405` inside a pane with `scrollTop: 236`.

**Consequences.** The pane is deliberately `var(--surface)`, not glass, so
`prefers-reduced-transparency` has nothing to undo inside it. `#now-follow` joins
the 44 px phone hit-target rule. Under `prefers-contrast: more` the pane stops
dimming unplayed lines and strengthens the mark and border.

**Rejected.** (a) *One box, taller, with the page scroll locked.* That is the
problem being reported. (b) *Re-use the main table and scroll it with
`scrollIntoView`.* `scrollIntoView` walks up every scroll ancestor, so it would
drag the page down and undo exactly what the pane exists to prevent.

---

## ADR-036: An idle sidecar is respawned, not reported as a broken pipe

**Context.** ADR-007 has the sidecar exit after ~10 minutes idle. The client's
`ensure()` only checked that a child handle existed, so after an idle exit the next
job wrote to a dead pipe and failed with `broken pipe` — a user-visible error for
behaviour that was designed in.

**Decision.** `ensure()` calls `try_wait()` on the handle before using it and
respawns when the child has been reaped. `kill()` skips signalling a child that
`try_wait()` reports as already gone, because the pid may have been reused by an
unrelated process by then.

**Consequences.** Idle exit stays a resource saving instead of becoming a bug. Two
races are now covered by `an_idle_exit_is_respawned_instead_of_breaking_the_request`
plus the `idle` scenario in `tests/fake_sidecar.py`.

**Rejected.** (a) *Remove the idle exit.* Gives back the memory the rule exists to
release, on a machine that is also running the GPU. (b) *Have the app retry the
request.* Retrying hides the stale handle rather than fixing it, and doubles the
cost of a genuinely failed call.

## ADR-037: No `uv.lock` — the GPU torch wheel is installed by hand

**Status.** Active.

A `uv.lock` appeared in the repo root (113 KB, 1041 lines, 09:17 on 2026-11-22),
untracked and never committed. It was deleted and added to `.gitignore`.

**Why it cannot be trusted here.** `uv lock` resolves every package against the
index it is configured with, and this project has no `[tool.uv.sources]`. So it
resolved `torch` against plain PyPI and pinned **2.2.2**, while the README's
install path pulls **2.6.0+cu124** from `--index-url .../whl/cu124`, which is the
only torch on this machine that sees the RTX 3070. The lock is internally valid
(`uv lock --check` passes against `pyproject.toml`); it is simply not the truth
about how this project is installed.

`uv sync --dry-run` on it reported **"Would uninstall 79 packages"**, starting
with `torch==2.6.0+cu124`. Committing it would have made the next `uv sync`
silently remove the GPU build — the single thing ADR-027 and ADR-030 exist to
protect — and the failure would surface as a 10× slowdown, not an error.

**Decision.** No lockfile. `.gitignore` carries `uv.lock` with the reason inline.
The install procedure stays the README's two `pip` commands.

**Rejected.** (a) *Commit it as-is.* Ships a lockfile that uninstalls the GPU.
(b) *Adopt uv properly.* The honest version of this: add `[tool.uv.sources]`
pointing torch at the CUDA index, re-lock so it pins `2.6.0+cu124`, and make
`uv sync` the documented install. That is a real change to the install contract
and needs its own ADR — it is not a lockfile-cleanup side effect. Nothing is
broken today by not having it, so it does not earn that risk yet.

## ADR-038: Clear is a tab reset, and `forget` is what makes it stick

**Status.** Active.

Once a sheet is finished the page had no way back to an empty upload: the only
route to a new song was to reload and pick another file, which left the finished
sheet on screen underneath. A **Clear** button now sits in the footer, left of
*Download .lrc*.

**One button, three tabs.** The footer lives inside `#work`, which `placeWork()`
moves into whichever panel is showing, so a single control serves Transcribe,
Time my lyrics and Add romaji. It also cannot appear on an idle tab: `#work` is
`display:none` until a job paints a sheet. No new visibility logic was needed.

**Hiding the sheet is not clearing it.** This page remembers the job id per tab in
`localStorage` (`stt2lrc.job.<mode>`, ADR-031) so a refresh can resume it. A clear
that only emptied `#rows` was undone by the next reload, because `resume` found the
id, asked the server, and painted the sheet back. **`forget(mode)` is the clear**;
everything else is the visible half.

Three more things had to be stopped at the same moment, or one of them repaints the
cleared sheet:

* `state.timers[mode]` — an in-flight poll would `render()` after the clear. Deleting
  the session is enough: `poll` re-checks `state.sessions[mode] !== session` after
  its `await`.
* the pending row save (400 ms debounce) — it would `PUT /rows` into a job this tab
  no longer holds.
* `state.sessions[mode]` — `switchMode` → `restore()` would paint it again.

**The reset is `restore()`'s empty-tab branch, not a copy of it.** That branch
already hides `#work`, clears rows/count/preview, empties the now-playing pane and
pauses the audio, and it is the path `tests/test_ui_mode.py` covers. A second reset
routine here is where the two would drift. `clearTab` adds only what that branch
misses: the timers, `forget`, the chosen files, the status line (which `restore`
does *not* clear, so a "stem reused from cache" note would sit under an empty tab),
and moving focus off a button that is now hidden.

**Ask only when there is something to lose.** `confirm()` fires when the sheet has
rows. The rows are saved server-side, but forgetting the id makes them unreachable
from the page, so a mis-click is not undoable. An empty tab clears with no dialog.

**Client-side only.** The job stays in the server's in-memory table until a restart,
and **clearing frees no disk**: `work/uploads` was 398 MB across 13 songs at the time
of writing, and `sweep_uploads()` only runs at start-up. Deleting them needs
`DELETE /api/jobs/{id}` in Rust *and* Python plus new recorded HTTP cases, so it is
its own decision rather than a side effect of a button.

**Rejected.** (a) *A clear button beside the go button in each panel.* Three copies
of one action, and it scrolls out of view with the sheet it clears. (b) *Clear
silently, no confirm.* The sheet is recoverable only by keeping its id, which the
clear deletes. (c) *Wire `DELETE` now.* Right thing, different blast radius — two
implementations, a new route, and recorded cases.

## ADR-039: `DELETE /api/jobs/{id}` frees the upload, and the worker holds its own job

**Status.** Active.

The job table has always been in memory, and the only thing that ever pruned
`work/uploads/` was `sweep_uploads()` at start-up (ADR-038 deferred this). At the
time of writing that was **485 MB across 16 directories** — the cost of the hours
of testing in this session — and every one of them had been created *after* the
process started, so a restart was the only way to reclaim a byte. Clear now deletes
the upload too.

### The route

`DELETE /api/jobs/{id}` → `204` with no body, or `404 {"detail":"unknown job"}`.
Implemented in **both** implementations (Python `api.py` and the Rust front door),
because the canonical server is the Rust host (ADR-030) while the Python stack is
the reference and the rollback path.

**The staging directory is named by an id of its own.** `create_job` calls
`new_id()` a second time for `uploads/<id>/`, so it is *not* the job id. A delete
that joined the job id onto `uploads/` would free exactly nothing. It is found only
through `job.source` / `job.lyrics_path`, and the whole directory goes — the
`preview.mp3` transcode is written beside the song, so removing only the song would
leave 30 MB of preview behind.

**The containing directory is only removed when it is ours.** The branch is an
`rmtree` on `path.parent()`, so it is guarded on that parent being exactly
`workdir/uploads`. A `Job` pointed at a checkout loses the file it named, not the
checkout. Pinned by a test in both languages.

**The stem cache is untouched.** It is content-addressed and shared between songs,
so one cleared sheet must not take another's stems with it; `_prune_cache` already
bounds it.

### Two bugs the route exposed

**The worker looked its job up twice.** `_run_forever` popped an id, ran
`self._jobs[job_id]`, and then on failure called `self._fail(self._jobs[job_id], …)`.
Deleting a running job emptied that table, so the second index raised `KeyError`
*inside the worker thread* — which is not a failed job. The thread died and every
job submitted afterwards queued forever, because `_ensure_worker` only respawns on
`submit`. It now holds its own reference for the length of the run. The regression
test fails against the old code (verified by reverting just that line) and passes
against the fix.

**Clearing had to reset `state.playerJob`.** `attachAudio` returns early when
`state.playerJob === job.id`, so a later job that reused an id would never be
sourced. It must happen **after** `restore()`, never before: `stopAudio` returns
early when `playerJob` is null, so clearing it first would leave the song playing
under an empty tab.

### Consequences

* The page calls DELETE fire-and-forget. A network failure must not strand a
  finished sheet with no way to dismiss it, and a 404 is the ordinary case after a
  restart, when the job is already gone.
* Adding the route **did not** change the recorded 405 for `/api/jobs/{id}`, which
  names `GET`: Starlette reports the *first* route registered for a path. Three
  cases now pin that.
* `/openapi.json` gained one method and was recaptured from the original, not
  hand-edited — the fixture and `units/openapi.rs` both come from the same capture.
* Gate: **253/253 CLI, 289/289 HTTP** (284 + 5 new), 0.0% fallback.
  The new 404 case was checked against a deliberately broken handler (288/289) so
  its passing is not vacuous.

**Rejected.** (a) *Prune uploads when a job finishes.* `/api/jobs/{id}/audio`
streams `job.source`, so the player would go silent the moment the sheet appeared —
this is why `sweep_uploads` runs only at start-up. (b) *Cancel a running job on
delete.* Stopping through Demucs and Whisper means a cancellation path through both
GPU stages; the wasted GPU time is the cheaper half. (c) *Delete by job id.* Frees
nothing, because the directory has a different id. (d) *Also drop the stem cache.*
Content-addressed and shared; that would make one clear slow the next song.

## ADR-040: A second timed reference, and why it did not rescue the target

**Status.** Active. Does not change ADR-034; the target in `tools/accuracy.py` is
unchanged. The "no single `lead_in` serves both, so it stays missed" explanation is
**superseded by ADR-041**, which found the real mechanism (duration scaling) and
lifted both songs to 165 ms; the target itself is still missed, now with a proof that
onset snapping cannot reach it.

ADR-034 left one timed reference, `samples/m2-ja/1-06`, which cannot distinguish a
per-song floor from a bug. The suite was also carrying a second, unnoticed one:
`samples/test-sample-add-romaji/1-01 growth and mannerism` ships a **fully timed**
`.lrc` with its `.m4a`, and was used only by the *romaji* case — the one mode whose
contract is never to move a timestamp. So its timings were checked for stability and
never once used to grade Time my lyrics, the mode that has to derive them.

### It is a real oracle, not our own output

Before grading against it, it was checked against onsets detected in its own vocal
stem, with the same detector on both references **and a control beside each** — because
with a dense onset list almost any timestamp lands near one:

                            median |ref−onset|   shuffled   within 100 ms
    growth     (38)              155 ms            399 ms        39%
    m2-ja      (64)               90 ms            439 ms        55%

Both are better than chance, which is what a genuine timing sheet looks like and what
our own output would not: our alignment of growth sits 215 ms from a real onset against
the sheet's 155 ms.

That measurement was wrong twice before it was right, and both corrections are worth
keeping. An amplitude-envelope detector with a low threshold finds ~5 onsets per second
and reported **50 ms / 40 ms** — flattering every sheet, ours included. Omitting the
shuffled control made "the reference is near an onset" look like evidence when it was
partly geometry. The numbers above are spectral flux at ~1.2 onsets/second with the
control shown. `tools/reference_onsets.py` prints all of it.

It is now an `align` case beside its `romaji` case, with `strip_times` so the run
cannot see the answers.

### The second song contradicted the first

Measured through the running service, on the seeded stems it actually uses:

                        median   within ±300 ms   worst
    m2-ja       (64)     170 ms        75%         570 ms
    growth      (38)     370 ms        42%         720 ms

Cross-checked against stem onsets, both references are far better than chance (155 ms
and 90 ms against shuffled controls of 399 ms and 439 ms), so the miss is our output,
not the oracle.

**No single `lead_in` serves both.** Calling the aligner directly on the two cached
stems, they want opposite corrections — growth peaks at 74% around −0.55/−0.60,
m2-ja at 77% at −0.15 — and the best worst-song anywhere in the range −0.60 … 0.00 is
**64% at −0.45**, below both isolated peaks. A per-song
estimate from the stem scored *worse* on both (growth 24% at −0.03, m2-ja 64% at
−0.08), so the deviation is not a correctable constant either.

**Rejected.** (a) *Move `lead_in` to the joint optimum.* Below both peaks, and tuning
one constant to two songs without a mechanism. (b) *Estimate `lead_in` per song from
stem onsets.* Measured; worse on both. (c) *Fit a per-song correction from the
reference.* That is reading the answer key. (d) *Lower `GOOD_WITHIN` until it
passes.* The miss is a true description of the residual.

### A near-miss worth recording

Analysing growth on an **unseeded** stem produced a 16.3 s single-mora "word" (`ミ`)
said to cover the first two lyrics, which looked like a general defect in
`sung_holes()`: it counts a window as *heard* when any word overlaps it, so one
enormous word would hide real singing from the gap pass.

On the **seeded** stem the service uses (ADR-013, `DEFAULT_SEED = 0`) that word does
not exist — the gap pass recovered those lyrics at 23.88 s and growth's worst line is
720 ms, not a constant 14.5 s. The long words that do survive (`編` 5.76 s, `聴`
8.04 s) sit over non-vocal intro material and cost nothing.

So the suspected bug was a property of an unseeded stem, not of the shipped path. It
was nearly written up as a defect because the offline reproduction skipped seeding;
the service's own numbers and its cached stem are what disproved it. The lesson is
the same as ADR-027's: reproduce on the stem the service actually used, not on a
convenient one.

`m2-ja` does keep one word, `視`, over 26 s of near-silence (peak 0.029). It costs
nothing today — 0/64 lines interpolate and that song's worst line is 570 ms — so it
is noted, not fixed.

Gate: `tools/accuracy.py` now scores 6 cases (4 align: 2 untimed inputs and 2 timed
references). Both timed ones miss 120 ms/90% and print both songs' numbers instead of
a one-song excuse. 319 Python tests, 253/253 CLI, 289/289 HTTP, 0.0% fallback.

## ADR-041. The line's own word length corrects the lead, and the 120 ms target stays proven-unreachable

- Date: 2026-11-22
- Status: active

### Context

ADR-040 left the alignment target missed with a recommendation to try forced
alignment or onset snapping. Both were measured, and the measurements changed the
answer.

**Onset snapping cannot reach the target, even done perfectly.** The honest ceiling is
to place every line on its nearest detectable onset *chosen with the answer key* — a
cheat no service could perform. On the seeded stems that still gives growth 155 ms
median / 82% and m2-ja 90 ms / 73%. Singing produces 1.1–1.5 onsets per second, so
the nearest onset is simply not close enough. The 120 ms / 90% target is now
**provably unreachable by any post-processing against detectable onsets**, which is a
stronger statement than ADR-040 could make.

**The residual is one-sided, not symmetric.** Signed median −210 ms on growth
(29 early / 7 late). That pointed at a mechanism rather than a constant.

**The mechanism is word duration.** `lead_in` is one constant per line, but the error
it corrects is not constant — it grows with the syllable being sung, because Whisper
reports a word's boundary at its first consonant while the vowel that is actually
heard arrives later in a long syllable. Adding a fraction of the anchored word's own
duration corrects each line by its own amount.

Measured with `align(..., lead_in=-0.2, duration_lead=k)` on both references:

                k=0.0        k=0.35        k=0.5        k=0.6
    growth   355/47%       169/68%       165/82%      156/82%
    m2-ja    170/75%       136/88%       165/84%      171/84%
    worst       47%           68%           82%          82%

`k=0.5` is chosen because it is the best worst-song value **and** has a physical
reading: the voiced nucleus sits near the middle of a syllable. `k=0.6` scores the
same worst-song but is worse for m2-ja, and picking the best-fitting value over the
one with a mechanism is how two songs get fitted.

### Evidence that this is the mechanism, not two fitted numbers

- **Cross-song transfer, both directions.** Choosing `k` on growth and scoring m2-ja
  improves it 75% → 84%; choosing on m2-ja and scoring growth improves it 47% → 58%.
  A value fitted to one song helps the other.
- **Held-out halves.** Fit `k` on the first half of a song, score the second, and swap:
  all four splits improve (growth 300 → 200 ms, 420 → 315 ms; m2-ja 150 → 126 ms,
  190 → 171 ms).
- **Beats the best flat lead, which is the alternative explanation.** At `k=0.5` the
  mean shift is ≈260 ms on growth. A *flat* +260 ms scores 183 ms / 66% where the
  duration-scaled shift scores 155 ms / 82%; growth's best possible flat lead, swept
  over every value, is 180 ms. So this is not `lead_in` retuned.

### Decision

`align()` takes `duration_lead: float = 0.0` and shifts an anchored start by that
fraction of the **first covered word's** duration, after `lead_in`. It defaults to
`0.0` so no existing caller changes; the service opts in with
`STT2LRC_DURATION_LEAD`, default `0.5`, in both implementations.

`lead_in` stays. The two are not redundant and do not cancel: at `lead_in=0`,
`k=0.6` reaches only 68% worst-song against 82% for `−0.2` + `0.5`.

Only `start` moves, not `end`. `end` is not in the LRC output, and moving it
produced overlapping lines on both references where moving `start` alone produced
none.

### Effect on the shipped service

Measured through `tools/accuracy.py` against the rebuilt host binary — not by calling
the aligner directly:

    growth   370 ms / 42%  ->  165 ms / 82%
    m2-ja    170 ms / 75%  ->  165 ms / 84%

Cost: a uniform multiplier over-corrects unusually long words, so growth's worst line
rose 720 → 1020 ms. `end`-safe and monotonic, but it is a real trade and the reason
`k` is 0.5 rather than 0.6.

### Rejected

- *Onset snapping.* Measured to its cheat ceiling; cannot reach the target.
- *Fit `k` per song from the stem.* Self-selection by onset distance picks 0.5 for
  growth and 0.6 for m2-ja, i.e. it adds a detector to production for no gain and
  picks a worse value for m2-ja than the constant 0.5.
- *`k=0.6`, the best worst-song tie.* Worse for m2-ja and fitted rather than
  motivated.
- *Drop `lead_in` and keep only `duration_lead`.* Worse on the worst song (68% vs 82%).
- *Lower `GOOD_WITHIN` until the target passes.* The target stays 120 ms / 90% and
  stays missed; the ceiling above is why it should stay.

## ADR-042. Where the last 17% lives: one song is ASR recall, the other is fixable

- Date: 2026-11-22
- Status: active

### Context

ADR-041 left both references at 165 ms. Asking "is it fixable?" needed a measurement
of the *floor* rather than another guess, so the remaining error was decomposed.

**It is not the lead any more.** The signed residual is now +20 ms (growth) and
+130 ms (m2-ja) — no longer the one-sided −210 ms that `duration_lead` was built for.
Re-sweeping a single global `lead_in` with `duration_lead=0.5` still has its best
worst-song at −0.20, so there is nothing left to win there. (`−0.15` would take
m2-ja to 92%, but drops growth to 74%; that is the same "two songs want opposite
values" trap ADR-040 recorded.)

**The tail is anchoring, not timing.** Every line over 300 ms is now *late*
(+350 … +1020 ms) and nearly all of them sit where the transcript has a hole: the
aligner cannot anchor on a phrase Whisker never wrote down, so it anchors on the next
word it did. One growth line (+1020 ms) and m2-ja's +710 ms sit in loud holes (stem
RMS 1.53x and 1.08x average) — the singing is there and Whisper dropped it, which is
ADR-034's problem again.

**Tried and failed: let the gap pass see the holes.** `sung_holes()` has 1 s energy
resolution and a 3.0 s minimum, so sub-second holes are structurally invisible to it.
Lowering the minimum to 1.0 s changed growth from 165/82% to 165/82% and left the
+1020 ms line exactly where it was: the slice is too short for Whisper to decode
anything new. The 3.0 s minimum is not the bug.

### The floor, measured with the answer key

Best possible choice of anchor word, plus the best single global offset swept over
every value:

                      median   within ±300 ms   verdict
    growth             110 ms        89%         target UNREACHABLE
    m2-ja               80 ms        95%         target reachable

So the two failures are **different problems**, which the scorecard could not say
before:

- **growth is at the transcript's limit.** 89% is where a perfect chooser lands, one
  point under the 90% bar. It needs better ASR recall (`sung_holes`, a different
  model, forced alignment), not better timing code. Its 38 lines also give a coarse
  score: one line is 2.6 points.
- **m2-ja is genuinely fixable and is 6 points from passing.** Its words support 95%.
  What is missing is choosing the *right* word more often, which is exactly what
  forced alignment would buy.

### Decision

Record the decomposition, keep the target, keep both songs in the scorecard. The next
attempt at this target is a forced-alignment or better-recall experiment, measured
against this floor — not another constant.

### Rejected

- *Move `lead_in` to −0.15 to pass m2-ja.* Passes one song, drops the other to 74%,
  and is per-song tuning from the answer key.
- *Cap the `duration_lead` shift to repair the tail.* Measured: the max stays 1020 ms
  until the cap is tight enough to wreck the median (250 ms cap → growth 71%). The
  tail is not caused by an oversized shift.
- *Lower `_HOLE_MINIMUM`.* Tried; no change, and it would cost 7 extra model calls on
  growth for nothing.
- *Lower `GOOD_WITHIN`.* Growth's floor is 89%; lowering the bar to 0.85 would hide a
  real ASR-recall limit.

## ADR-043. A misheard opening anchors late, and its own words put it back

- Date: 2026-11-22
- Status: active

### Context

ADR-042 measured m2-ja's floor at 80 ms / 95% and named the cause: the aligner
anchors on the wrong word. The approved next step was forced alignment. Before
building one, the cheapest question was whether the right word is *already in hand*.

It is. `_best_run` clusters **exact** matches, so a line whose opening the model
misheard has no exact evidence there and anchors on its first clean run — a word
sung part-way through the line. But the character alignment has still mapped those
opening characters, by substitution, onto the words the model did hear over them.
Those are real words with real times. The signal is visible without the answer key:
late lines have 13–15% of their line unmatched before the anchor, on-time lines
0–3% (m2-ja 2.6 vs 0.1 characters).

### Decision

`_reach_back`: when a line's opening characters map to a word sung before the
anchored word, and the two are **continuous singing**, the line starts on that
earlier word. `lead_in` and `duration_lead` then apply to it, exactly as they do
today — one change, which word the line starts on, and nothing retuned.

`CONTINUOUS` (0.5 s) is the boundary, not a new constant. It already means "the same
continuous singing", and it is what separate the useful reach (gaps ≤0.34 s) from
the harmful one (growth's two regressions were 1.06 s apart, across a break).

Measured through the rebuilt host binary:

                    before            after
    growth       165 ms  82%      145 ms  89%   (floor 110 / 89%)
    m2-ja        165 ms  84%      110 ms  98%   (floor  80 / 95%)

**m2-ja passes the gate** — 110 ms median and 98% within ±300 ms against a 120 ms /
90% target. growth moves four points and stays short of the bar at its measured
floor, as ADR-042 predicted it must.

Per line, 12 lines changed on m2-ja and all 12 improved (9 late-by-340–710 ms became
within 220 ms). It is not a rescale: the correction differs per line because it is
that line's own opening.

### Rejected

- *Forced alignment (the approved plan).* Not needed to pass m2-ja, and this is
  strictly smaller: no phoneme model, no G2P, no new dependency, and it works on
  Japanese and English through the path that already exists. Kept as the answer for
  growth, whose floor requires better ASR recall rather than better choosing.
- *Estimate the opening's duration from the line's own singing rate.* Measured:
  same 98% but 130 ms median, because a rate is a guess where the word times are
  already known. It was the first hypothesis and it is worse than the truth.
- *Use the earliest mapped prefix character with no continuity guard.* Growth's
  repeated chorus line is dragged back 1.4 s by a stray match across a break
  (1230 ms worst, 84%).
- *Require an exact match on the prefix character.* Never fires: the opening is
  always substitution-mapped, by definition — it is the part with no exact match.
- *Require a run of ≥2 prefix matches.* Costs m2-ja 3 points to fix growth's break
  case, which `CONTINUOUS` handles for free.
- *Guard with `_release_borrowed_words`' rule instead.* Measured worse (145/82%):
  the harmful prefixes belong to the line's own preceding words often enough that
  "not the previous line's word" is the wrong test.

## ADR-044. A transcribe job asks LRCLIB before it spends the GPU

- Date: 2026-11-23
- Status: active

### Context

ADR-042 and ADR-043 measured where the remaining error lives: a line Whisper never
heard cannot be time anywhere, so the ceiling is ASR recall, not the aligner. Better
input text is therefore the accuracy lever, and published lyrics are better input
than a machine's hearing.

Checked live on 2026-11-23. LRCLIB (`lrclib.net`) is free, keyless, CORS-open and
returns `syncedLyrics`, `plainLyrics`, `instrumental`, artist, album and duration.
Musixmatch needs an account and paid plans for lyrics; Genius's API returns metadata
and annotations but never lyric text.

Two measurements fixed the shape of the call. `GET /api/get` requires an exact
`track_name` **and** `artist_name` — without the artist it is a 400 — and it 404s on
a file already in this repo: `samples/m2-ja`, tagged `artist=Leo/need`,
`title=Tale of the Deep-sea Lily (feat. 星乃一歌, 望月穂波 & Hatsune Miku)`. The same
strings on `GET /api/search` return 0 rows, but the title cut at its first bracket
returns exactly one record: 237.0 s against ffprobe's 236.805, carrying 60 timed
Japanese lines. The community copy is right; the tag string is the thing that is
wrong.

### Decision

`Mode::Transcribe` jobs with no lyric file consult LRCLIB before decoding, from
`jobs-rs/src/lyrics.rs`. Not `app/`, which was the first plan: the lookup is the
engine's own step, and a module in the front door would need a second seam so the
engine's tests could answer without a network. Beside `Gpu` and `Text` it costs one
trait and no new plumbing. Only transcribe: an align or romaji upload already
carries the user's words, and second-guessing that is not this feature's job.

**Search, never `get`.** One request, and a second with the title cut at its first
`(` or `[` and the artist dropped, but only when the first attempt *answered* with
no usable record. A transport failure ends the ladder: retrying a dead network
would make every job pay the six-second budget twice. `get`'s exact match is
exactly what real tags break, and both endpoints carry the same payload.

**Metadata from the file's own tags**, read by a new `audio_rs::port::tags()`;
`probe` and `AudioInfo` stay as recorded. `Artist - Title` in the filename is the
fallback when there are no tags.

**Ranking is local and dull.** Within ±2 s of the probed duration, closest first, a
`syncedLyrics` record breaking a tie. Duration is the discriminator LRCLIB itself
documents, and the row editor stays the backstop; there is no chooser.

`syncedLyrics` is parsed by `lrc_rs::port::parse`, blank rows are dropped (real
bodies contain `[00:10.40] ` — a tag and one space), romaji twins are added at the
line's own stamp and the result composed. **The GPU is never touched**, which is
minutes into seconds. A `plainLyrics`-only hit is written to a lyric file and handed
to the existing align pipeline: the community's words, Whisper's timing. An
`instrumental` record fails immediately and says so, rather than after Demucs
reports a silent stem.

**Fail open, always.** Offline, timeout, 404, 429 or a malformed body all mean "no
match": today's path runs and the job records a note. Six-second global timeout, and
`User-Agent: stt2lrc/0.1`, because LRCLIB asks to be identified. Nothing about the
network may fail, block or delay a job.

**On for the server, off for the CLI.** The CLI's 253 recorded cases are the port's
byte-for-byte contract and are replayed without a network, so the CLI builds a plain
`Engine::new` and never has a client at all; the server, the canonical entry point,
has the lookup on. `STT2LRC_LRCLIB=off` gives the server the same plain engine. Off
means no work rather than a client that answers "no": the tags are not read, the
`lookup` stage is never published, and a recording cannot become a live request by
accident.

`Stage::Lookup` (3%) is the visible half, for the runs that do ask. No recorded case
reaches a transcribe run today — the audio CLI cases are a missing file, a wrong
suffix and an undecodable one, and the HTTP 202s are lyrics-only — so the gate cannot
touch the network.

### Rejected

- *`/api/get` first, `search` on 404.* Two round trips against a ~90/min budget, and
  the measurement above says `get` misses the files we actually hold.
- *A new `lrclib-rs` crate.* A manifest, a `COPY` line and a crate boundary for one
  call that nothing outside the engine wants. The module is two hundred lines.
- *Putting the module in `app/`, where the front door lives.* The engine owns the
  hook, the stage and the tests, so a module there would still need the trait, plus
  a way for the engine's own tests to answer without a network.
- *Adding artist/title to `AudioInfo`.* Its shape is pinned by recorded
  adapter cases; a separate reader costs one function and moves no recorded output.
- *Dropping instrumental records silently.* Then an instrumental track runs Demucs
  and fails with a message about the vocal stem, which names the wrong cause.
- *A chooser UI among matches.* Wrong-version lyrics are the real risk and duration
  is the cheapest honest discriminator; a picker is a screen for a 1-in-20 case.

## ADR-045. `loose` travels on the line, not on a row index

- Date: 2026-11-26
- Status: active

### Context

The aligner interpolates a line it could not find in the audio and marks it so the
sheet can highlight it. Python kept that as `Job.loose: set[int]`, indices into
`rows`; the Rust port copied the shape. An index is only true until the row list
moves — and the editor's whole job is moving it: `PUT /rows` sorts by start and
drops blank rows, and it never rewrote `loose`. So a user who edited a sheet got
highlights on whichever line happened to land in that slot, or none at all. Python
had the same rot, which is why it is a behaviour fix on both sides rather than a
port-only tidy.

The reason it was beside `rows` at all is real: `lrc::compose` takes `Line` and the
comment said the type "must round-trip exactly". That is true for the `.lrc` bytes,
and `loose` is not in them — but it is not true for the type, since `compose` reads
only `time` and `text`.

### Decision

`lrc_rs::port::Line` gains `loose: bool`, defaulted to `false` by `new()` so every
existing call site keeps its signature, plus `with_loose(bool)` for the three places
that know better. `Job.loose` is deleted; `as_dict` reads the flag off the row.

Rust goes further than Python here on purpose. Python's `lrc.Line` is a frozen
two-field dataclass pinned by 897 recorded adapter cases and by the editor's
round-trip contract, so it cannot grow a field; Python instead rebuilds the set from
the request's per-row flags, tracking each row through the sort with its input index.
Rust has no such pin — its `Line` is the port's own type, not a pyo3 class — so the
flag belongs in it and the index set disappears entirely.

The pyo3 `Line` in `lrc-rs/src/lib.rs` stays `time`/`text`. It is the Python-facing
mirror of a frozen dataclass, and `line_list` drops the flag when crossing into
Python, which is correct: `compose` ignores it and no adapter case may see it.

### Rejected

- *Keeping `BTreeSet<usize>` and remapping it inside `set_rows`.* That is what Python
  does, and it works, but it needs a parallel permutation through the filter and the
  sort, and every future consumer has to remember the indices are positional. The
  bug being fixed is exactly that forgetfulness.
- *A third field on the pyo3 `Line`.* It changes a frozen dataclass's constructor,
  its `__eq__` and its `__repr__` — 897 recorded cases and the editor's round-trip
  would all have to move for a flag that never reaches a file.
- *A `(Line, bool)` pair in `Job.rows`.* Then `compose`, the editor's JSON and every
  recorded row shape grow a wrapper to carry one bit.
- *Dropping every mark on any save.* Simplest for the server, and tempting because
  the page already clears the mark of the row you type in — the flag means "check
  this one", and typing in it is the check. But a save carries the whole sheet, so
  editing one row would silently clear every other row's mark on the way past.

## ADR-046. An edit is refused with 409 unless the job is `done`

- Date: 2026-11-26
- Status: active

### Context

`PUT /api/jobs/{id}/rows` accepted an edit at any stage. The worker, meanwhile,
publishes `Stage::Building` and *then* assigns `rows` and `output`. A save landing
in that window was written, then overwritten by the worker's next assignment, with
no error and nothing in the response to say the edit was gone — the page had
already refreshed the preview and moved on. A `queued` or `failed` job was worse:
it has no rows, so the edit became the sheet, and the worker's own result then
replaced it.

`locked` was the obvious flag to reach for and the wrong one. It is
`Building | Done`, so keying on it would allow exactly the window that loses the
edit and forbid nothing else of value.

### Decision

A new `Stage::accepts_edits()` — `done` only — guards `Registry::set_rows` under
the job's own lock, checked once before the request's validation (so a running job
is told the truth regardless of what it sent) and again under the write lock (so
the check cannot race the worker's final publish). Both the check and the write
hold the same mutex the worker publishes under, so there is no interleaving in
which an edit lands between `Building` and the worker's rows.

Refusals carry a kind: `ErrorKind::Locked` answers **409**, "the request was fine,
the moment was not"; `ErrorKind::Refused` — unknown job, every row deleted —
stays **400**, which is what every existing recorded case pins. Python mirrors it
with `JobLocked(JobError)`, caught first in `api.py` and raised as `409`; the
message text is identical in both implementations, because the recorded HTTP cases
compare body bytes.

`failed` also answers 409 rather than 400: it has no rows to edit and no output to
recompose, so the request is not malformed, it is aimed at a job that cannot
answer it.

The page keys on `stage === "done"`, not `locked`, for the same reason: it makes
the textareas read-only while the sheet is not final, and `save()` returns early
rather than sending a request that would be refused. The page's guard is mostly
belt and braces — a running job's rows never reach the browser, since `poll` only
copies them at `done` — but it is the same rule in one place instead of two that
can drift.

### Rejected

- *Replaying the edit after the job finishes.* The rows the worker produces would
  have to be diffed against the edit to know which lines the user meant; the row
  indices in the edit name the sheet the user saw, which is not the sheet the
  worker is about to write.
- *Keying on `Stage::is_locked()`.* True in `Building`, which is the one stage
  where accepting the edit loses it silently. The flag exists for the UI's
  rendering rule, not for this.
- *A 400 with a "job is not finished" message.* It is a correct request against a
  temporarily wrong object; 409 is what that means, and it lets a client tell
  "retry later" apart from "your payload is wrong" without parsing prose.
- *Making the refusal depend on whether `rows` is empty.* That is true for every
  stage before `done` today and would silently allow the bug back the first time
  the worker publishes rows early.

## ADR-047. A `Range` on a file route is answered the way Starlette answers it

- Date: 2026-11-26
- Status: active

### Context

`GET /api/jobs/{id}/audio` and `/download` replied `200` with the whole file
whatever the request asked for, while advertising `accept-ranges: bytes` on every
response. The page's player is an `<audio>` element: seeking into a song asks for
a byte range, and getting the entire preview back means re-downloading every byte
of it — 30 MB on a long song — to move the playhead. The header said the server
could do something it could not.

The Python server had no bug here: `FileResponse` implements ranges, including
multi-range `multipart/byteranges`, `416` with `bytes */<size>`, and its own
`400` bodies.

### Decision

`file_response` reproduces `FileResponse`'s range handling, measured against
Starlette rather than read off its source: the parser is pinned as a table of
inputs and answers taken from `FileResponse._parse_range_header`, and the
multipart framing is compared byte for byte with `generate_multipart` for the
same ranges, boundary and content type. Ten end-to-end cases — whole file,
single range, open-ended, suffix, two disjoint ranges, past-the-end, backwards,
wrong unit, unparseable, `If-Range` — were compared over TCP against a Starlette
server serving the identical file, and agree on status, headers and body.

Signed arithmetic all the way through, because Python's `int` is: `bytes=5--9`
parses to `(5, -8)` and is refused as "start must be less than end" instead of
being widened to the end of the file. A number too large for `i128` saturates,
which is still past the end of any file, so it answers `416` as Python's bignum
does.

`If-Range` degrades to the whole file. Starlette matches it against the
`last-modified` and `etag` it derives from a `stat`; this port deliberately sends
neither (ADR-019: they cannot be stable across a re-record), so a client cannot
hold one of our validators and there is nothing to match.

Only the bytes a range names are read. `file_response` takes the size from a
`stat` first — so a `416`, the commonest thing a player asks for while probing a
file, costs no read at all — and then one `open`+`seek`+`read` per range, which is
what `FileResponse` does. Reading the whole file and slicing it was correct and
measurably wrong: six concurrent 1 KiB seeks on a 9.6 MiB file took peak RSS from
16.0 to 66.7 MiB. It is 16.0 after.

Python needed no change: this is a Rust-only gap.

### Rejected

- *Answering only single ranges and `416`, ignoring multipart.* Browsers do send
  multi-range requests (a media element can ask for the header and the tail in
  one go), and Starlette's answer is well defined. Half a `Range` implementation
  is a source of "works in Firefox, corrupts in Safari" reports.
- *`Accept-Ranges: none` instead of implementing ranges.* That is honest, but it
  gives up seeking for a feature the reference server already has and the player
  already uses.
- *Sending `etag`/`last-modified` so `If-Range` can match.* Two headers the
  recording cannot carry, added for a branch no client reaches: nothing has ever
  handed a browser one of our validators.
- *Reading the file per range with separate `seek`+`read` calls.* This was the
  first draft of the range work and the review caught the cost: the whole file was
  read to answer `bytes=0-1023`, and six concurrent seeks on a 9.6 MiB file took
  peak RSS from 16.0 to 66.7 MiB. `FileResponse` seeks once per range and reads
  only that span, in the order the multipart body needs; the eager read is what
  actually differed.
- *Streaming the whole-file reply through a `Body` implementation.* Correct, but a
  second change: it needs a `Stream` over a `tokio::fs::File` and a declared
  dependency for it, and the measured cost here is the *range* path, which the
  span read fixes without one. The whole-file `200` still buffers; that is item
  2.2 of the port brief, not this fix.

## ADR-048. A second scrap before any real line no longer overwrites the first

- Date: 2026-11-26
- Status: active

### Context

`_normalise` glues a too-short group ("scrap") onto the previous line. Before any
real line exists there is nothing to glue to, so the scrap is parked in `carry` and
prepended to the next group that qualifies. The condition guarding the glue was
`!result.is_empty() || !carry.is_empty()` — "there is somewhere to put it" — but the
body only knew one of those places: `if let Some(last) = result.last_mut()`. A second
scrap arriving while `carry` held the first therefore fell straight out of the loop
and its words vanished.

The bug is in the Python reference and was copied faithfully into `port.rs`, so this
is one of the cases the brief says must land in both. Nineteen of the 323 recorded
`lines-rs` cases lose words inside `_normalise` (mostly whitespace and control-char
fuzz); exactly one of them, the `1000000.0`/`-1.0` case, lost *every* word and
expected `[]`.

### Decision

The glue keeps both destinations: `result.last_mut()` when a line exists, `carry`
when it does not. One branch, no new behaviour beyond preserving the words, and the
scrap still joins the next real line exactly as a single scrap did.

The one recorded case that encoded the lossy answer was re-recorded by editing only
its `ok` field; re-running `rust-anything record` was rejected because it also
regenerates the fuzz corpus (416 cases instead of 323) and would bury this fix in
noise.

### Rejected options

- *Dropping the second scrap deliberately.* One word of a lyric is not noise, and
  the reader would see a line that skips a syllable with no indication why.
- *Merging `carry` into `result` as an empty-timed line before continuing.* That
  invents a line whose start nothing knows; prepending it to the next real line is
  what `carry` already existed to do.
- *Re-recording the whole corpus.* See above: a hundred unrelated case changes hide
  the one that matters.

## ADR-049. A refused upload takes its staged bytes with it, and a restart clears the exports

- Date: 2026-11-26
- Status: active

### Context

`create_job` spends the request writing two files and then makes a series of
decisions that can refuse it: the lyric suffix, the romaji-without-lyrics shape, and
`ffprobe`. Each refusal was responsible for deleting the staging directory by hand,
and the hand-written cleanups did not agree with each other. Measured against the
built binary with `STT2LRC_MAX_UPLOAD_MB=1` and a 3 MB lyric part: `413
{"detail":"words.txt is over 1 MB"}`, and `uploads/<id>/audio.mp3` stayed on disk.
The Python reference has the same hole in the same place — the audio is saved before
the lyric part is even looked at — so this is the pair the brief says must land in
both.

`exports/` had the matching leak. `/download` writes `exports/<job id>.lrc` on every
request, and the only thing that ever deletes one is `DELETE /api/jobs/{id}`. After a
restart the job table is empty, so every export ever written is unreachable and
nothing would ever remove it.

### Decision

Rust holds the directory in a `Staging` guard whose `Drop` removes it; the success
path calls `keep()`, and the four hand-written `remove_dir_all` calls are gone
because the guard covers every early return, including the two that forgot. Python
wraps the same region in `try/except BaseException` and deletes on any escape,
guarded on `job is None` so a `submit` that succeeded keeps its bytes.

Start-up now sweeps `exports/` alongside `uploads/` — the same argument as ADR-038:
the table is in memory, so a file whose id answers nothing is provably unreachable at
exactly that moment. Only `.lrc` files, and never a directory.

Both leaks are pinned by a test per language.

### Rejected options

- *Adding the missing `remove_dir_all` to the two paths that forgot.* That is the
  fix that failed the first time: nine return points, each remembering on its own.
  The next refusal added would forget again.
- *Writing uploads to a `tempfile`-managed directory and renaming it into place.*
  Python already uses a `SpooledTemporaryFile` inside Starlette for the body; the
  staging directory is the durable copy and `/audio` streams from it, so it must sit
  at its final path, not be renamed after the fact.
- *Sweeping `exports/` on a timer, or when a job finishes.* A finished job's export
  is what `/download` serves, exactly as its upload is what `/audio` serves; the
  restart is the only moment no id can reach it.

## ADR-050. One edited row is one timed line, so a newline becomes a space

- Date: 2026-11-26
- Status: active

### Context

`set_rows` accepted whatever text the editor sent, trimmed it, and handed it to
`compose`, which writes `[mm:ss.cc]` + text + `\n` per line. A row containing a
newline therefore produced

    [00:01.00]line1
    line2

— a second line with no timestamp. `.lrc` readers do not reject it (they treat it as
a continuation or skip it), so nothing failed; the line just lost its timing, and
every reader that counts lines rather than looking at each timestamp was now one off
for the rest of the file. The page's textarea is a single row per line, so the only
way in is a paste, which is exactly how a user would bring two lines of lyric in.

The Python reference does the same thing, so this is the shared-bug case: fixed in
both.

### Decision

A newline in a row is collapsed to a space at the point rows are accepted, next to
the `trim` that already normalises them: `row.text.trim().replace('\n', " ")` in
Rust, `.strip().replace("\n", " ")` in Python. One row in, one timed line out.

`compose` itself is untouched. It is a faithful port of `lrc.compose` and its input
contract is "one line per entry"; moving the normalisation there would make it
disagree with the Python function every `lrc-rs` case is recorded against.

### Rejected options

- *Rejecting the edit with a 400.* The user pasted two lines into one row; the
  useful answer is a line, not an error about a character most editors do not show.
- *Splitting the row into two rows, timing the second at the same instant.* That
  invents a timestamp the user did not give, and two lines at one time is worse than
  one long line.
- *Collapsing in `compose`.* See above: `compose` is compared byte for byte against
  Python, and `\r\n` would be a second case to get right.

## ADR-051. The worker survives a panic, and a poisoned sidecar lock is recovered

- Date: 2026-11-26
- Status: active

### Context

Two panics in the server had no guard, and both would have taken the process's
usefulness away rather than failing one request.

**The worker loop.** `Engine::run_forever` called `execute` directly. Python's
`_run_forever` wraps `_process` in `try/except Exception` and fails the job; Rust's
panic instead unwinds out of the loop, and the worker thread is the only one there
is. Every job queued afterwards would sit in `queued` forever, with no error printed
anywhere and `/api/health` still answering `{"ok": true}`.

**The sidecar lock.** `Sidecar::call` did `self.inner.lock().expect("the sidecar
mutex")` while every other call site in the crate (`ready`, `stop`, `ready_record`)
recovers a poisoned lock with `.ok()` or `into_inner()`. A panic anywhere under that
guard poisons it, so the `expect` would then panic on every later call too — the
client permanently unusable, from one transient bug.

### Decision

`run_forever` calls a new `execute_caught`, which wraps `execute` in
`catch_unwind` and on a payload publishes `Stage::Failed` with `Panic: <message>`,
the shape Python's `f"{type(error).__name__}: {error}"` gives every other failure.
The CLI's `run_next` deliberately does not catch: there a panic is a bug report, not
a job to retry, and hiding it in a `.lrc` would lose the stack.

`call` recovers the guard with `poisoned.into_inner()`, which is what the rest of the
crate already did. The request then proceeds normally; if the state really is
inconsistent, `ensure` reports that as `Unavailable` with the child's stderr tail.

Both are pinned by a test, and the sidecar one was checked to fail on the old line
(`panicked at src/client.rs:462`) and pass on the new.

### Rejected options

- *`abort` on panic in the release profile.* It makes the first bug a process exit
  that kills every request in flight, including ones already streaming.
- *Restarting the worker after a panic.* The engine owns the queue and the cache by
  value on that thread; recovering means a second engine sharing a registry the
  reader already holds, which is the arrangement ADR-039 warns about.
- *`catch_unwind` around the whole worker thread body.* Then one panic loses every
  job queued behind it and the loop still dies; the unit to fail is the job.

## ADR-052. The wire properties are tested over a socket the test serves itself

- Date: 2026-11-26
- Status: active

### Context

The recorded HTTP cases are `rust-anything` replays: one request in, one reply compared
for status, headers and body. They certify that the router answers `206` with a
`Content-Range` and that `DELETE` answers `204`, but not that a client sees those
things. Everything between the handler and the socket — Hyper's framing,
`Content-Length` versus a terminated body, whether a `416` really carries no body —
is invisible to a comparison of a captured reply.

Phase 2 asks for real `200`/`206`/`413`/`204` cases, and the harness cannot grow them:
its cases cannot reference an id created by an earlier case, so there is no way to
record "upload, then ask for a range of the download" as one replayable sequence.

### Decision

`rust/app/src/units/mod.rs` gains a `wire_tests` module. It binds a loopback
`TcpListener` on port 0, serves the real `units::router()` on it from a two-thread
Tokio runtime in a test-owned thread, and speaks HTTP/1.1 with `std::net::TcpStream`.
Nothing is a subprocess and no port is fixed, so the tests run in parallel and on any
machine.

Five properties are pinned: a plain download is a `200` with the whole body, a
`Content-Length` and `accept-ranges: bytes`; a `Range` gives exactly that span with
`206 bytes 0-3/20`; a range past the end is a `416` with `content-range: bytes */11`
and an empty body; `DELETE` is a `204` with no body and the job is a `404` afterwards;
and an oversized part is a `413` whose JSON detail names the file, even though the
client was still sending when the answer was cut.

Replies are read with `read_to_end` rather than a half-close: every request asks for
`Connection: close`, so the server ends the stream, and a `shutdown(Write)` sent
immediately races Hyper's parse of the request — which is exactly how the first
version of these tests failed.

### Rejected options

- *Recording them as `rust-anything` cases after all.* The mismatch is structural: a
  range needs the id an upload returns, and the harness has no cross-case substitution.
- *Starting the release binary as a subprocess.* It needs a fixed port, a work
  directory and a sidecar probe at start-up, and it makes the test a smoke test of the
  binary rather than of the route.
- *`Router::oneshot` in-process.* That is what the existing handler tests already do.
  It builds the request and calls the service directly, so it never exercises Hyper
  and cannot see a framing bug at all.

## ADR-053. A file response streams its chunks, so a download costs a buffer and not the file

- Date: 2026-11-26
- Status: active

### Context

`file_response` read the whole file into a `Vec<u8>` and handed it to
`Body::from`. Every listener of `/audio` or `/download` therefore held its own copy
of the entire song while it was sending: measured on a 33 MB, 14-minute preview with
`VmHWM` taken after the upload had been parsed, six concurrent whole-file downloads
took the process from 39.1 MiB to 203.8 MiB, **+161 MiB**. Nothing bounded it: the
count of listeners is whatever the browser and anyone else decides to open.

Starlette does not do this. `FileResponse` reads `chunk_size = 64 * 1024`, sends the
chunk, and reads the next, so its memory is the chunk plus the framing and nothing
else. The port read it correctly for a single range (`read_span`) but then buffered
that span, and for the whole file it buffered everything.

### Decision

`file_response` builds a list of [`Piece`]s — literal bytes for multipart framing, a
span of the file for the payload — and hands them to a `FileBody` implementing
`http_body::Body`, which reads each span in 64 KiB chunks as Hyper polls it. The
exact remaining length is reported through `size_hint`, so Hyper still sends a
`content-length` and a client's seek logic still sees one; there is no
`Transfer-Encoding: chunked` where there used to be a length.

The file is opened and seeked in the caller's blocking task, before the response is
returned, so a missing file is still the `500` it was and a seek error is not a
half-sent body. `tokio::fs::File::from_std` wraps the handle the pieces share. Only
the reads happen on the reactor.

Same measurement after: **+0 MiB** (39.0 → 39.0). Six single KiB range reads stay at
+0 either way, because `read_span` already only touched the span.

Two crates are named in `rust/app/Cargo.toml` for this: `http-body` (already axum's
own dependency, so nothing new is built or downloaded — it is declared only because
axum re-exports the `Body` trait and not the `Frame` a body must yield) and tokio's
`fs` feature. The brief's "no new dependencies" is about crates entering the build;
neither of these does — `http-body` is already compiled as axum's dependency and
tokio is already a dependency, so only a feature flag and a name change. The
lockfile proves it: the only diff is `"http-body"` added to `stt2lrc`'s own
dependency list, with no new package entry.

### Rejected options

- *`axum::body::Body::from_stream`.* It needs `futures-core`'s `Stream` and
  `TryStream` in scope, which is a crate declaration for a type only the signature
  needs, and it buys a `StreamBody` that does the same `poll_frame` this does.
- *`tokio_util::io::ReaderStream`.* A genuinely new crate, for one adapter.
- *Keeping the buffered path for ranges and streaming only whole files.* Ranges are
  where a player spends its time; a 40 MB preview seeks constantly and that is the
  path that must not allocate. Both paths now use the same body.
- *`Content-Length` from the stat and no `size_hint`.* Hyper would then need the
  header on the response; `size_hint` is the trait's way of saying the same thing and
  keeps one source of truth for the length.

## ADR-054. The ffprobe and the transcode run off the reactor

- Date: 2026-11-26
- Status: active

### Context

`ffprobe` and `ffmpeg` are subprocesses that run for seconds — a 15-minute ALAC
upload is an 8.7 s transcode — and both ran on the Tokio reactor thread: the probe
inside `create_job`, the transcode on the player's first request. While either ran,
nothing else was served. Measured with `TOKIO_WORKER_THREADS=1` and one such
transcode, `/api/health` took **8684 ms** to answer.

`TOKIO_WORKER_THREADS=1` is the point, not an artificial handicap: the default
twelve workers hide a single blocked thread, and a container with a small CPU quota
is exactly where the pool is one or two.

### Decision

`spawn_blocking` moves both off the reactor. The probe moves inside `create_job`;
the transcode is wrapped at the one call site in `answer`, so `api::audio` itself
and every recorded body it produces are unchanged. A join failure is the same `500`
the rest of the module answers.

Worst health RTT after: **18–97 ms** across repeated runs, on a shared machine with
`TOKIO_WORKER_THREADS=1` and one 15-minute transcode, against a median of 0.5 ms.
The single "18 ms" first recorded here was the fastest sample of that spread; the
claim worth keeping is the order of magnitude — under 100 ms, where it was 8684.

Python needed no change. FastAPI runs `def` endpoints on a threadpool, so `api.py`'s
probe and transcode never held the event loop in the first place.

### Rejected options

- *Raising the worker count.* It hides one blocked thread per worker and still
  stalls whenever the number of concurrent transcodes reaches the pool size.
- *`std::thread::spawn` per transcode.* Unbounded threads for a job whose cost is
  seconds; `spawn_blocking` is a bounded pool with the same escape from the reactor.
- *Making the handlers `async` and awaiting a child process.* The work is blocking
  library/`Command::output` code, not an async subprocess; it would need a rewrite
  of the whole call path to buy what `spawn_blocking` already gives.

## ADR-055. An oversized upload is a 413 that names the file, before the body ends

- Date: 2026-11-26
- Status: active

### Context

The upload body was buffered whole under a `max_upload * 2 + 1 MiB` ceiling, and
every failure became `400 unreadable request body`. A 30 MB song against a 5 MB cap
was therefore read into memory, measured, and reported as unreadable — naming
neither file and offering no way to know which was the problem. Peak RSS on that
upload was **+10.5 MiB**, and the buffered body was a second full copy of the song on
top of the part's own `Vec`.

The Python reference was already right here: `api.py` streams the body to a spooled
temp file and checks each part as it is written, so it answers 413 with the file's
name.

### Decision

`create_job` feeds request frames into the multipart parser as they arrive, the shape
`api.py` already had. The parser's data callback checks the part's live size, so the
refusal happens while the client is still uploading: `413 {"detail":"big30.mp3 is
over 5 MB"}` after 5 MB read, instead of `400` after 15.5 MB.

Peak RSS on the same upload: **+10.5 → +5.7 MiB**.

The total body cap stays as a backstop at `max_upload * 2 + 8 MiB`, because two
capped files plus multipart framing is the largest legitimate form; when it trips it
names the largest part seen. Every other route keeps the existing `to_bytes` ceiling
and its 400, because their bodies are JSON or nothing.

### Rejected options

- *Raising the ceiling and keeping the buffered read.* It answers 413 eventually but
  still buffers the whole thing first, so the memory cost and the late refusal stay.
- *A fixed 1 MiB streaming buffer with no total cap.* Two legitimate 5 MB files would
  trip it; the cap has to be derived from `max_upload`, not chosen.
- *Returning 413 for every route's oversized body.* The other routes take JSON, and
  the recorded cases pin their 400s; this fix is the form route's, where a user's
  file is involved.

## ADR-056. Each range opens its own handle, because a clone shares the cursor

- Date: 2026-11-26
- Status: active

### Context

ADR-053 built the streaming body from pieces, one `Piece::Span` per range, and
opened the spans with `File::try_clone` of a single handle. A clone shares the file
offset with its original — `dup(2)` semantics — so the pieces did not hold
independent cursors. For one range this is invisible. For two, the first span is
read to its end, which advances the shared offset, and the second span then starts
wherever the first stopped instead of at its own `start`.

Measured on a 12-byte file and `Range: bytes=0-1,8-9`: the first part came back
with bytes `89` (the second range's) and the second with nothing. A browser asking
for two ranges of a preview would get a corrupt body and no error at all.

No test caught it. The `multipart/byteranges` framing was pinned byte for byte, but
against a synthetic `spans: &[Vec<u8>]` that had already been sliced correctly, and
the wire tests all asked for a single range.

### Decision

`open_at` opens a fresh handle per span and seeks it, and `multipart_response` uses
it too. This is not quite `FileResponse`'s method — Starlette holds one handle and
seeks it before each span, which it can do because it reads the spans one at a time
in one coroutine. Here every span is a piece that the body may poll in any order
after the response is built, so each piece needs its own cursor. The cost is one
descriptor per range, bounded by `max_ranges` (100) and released when the response
drops.

`a_multi_range_download_carries_each_spans_own_bytes` asks for `bytes=0-1,8-9` over
the socket and asserts that each part carries its own bytes. It was checked against
the shared-handle version, where the first part comes back `89` and the test fails.

### Rejected options

- *Keeping the clone and seeking before each read from inside the body.* `poll_frame`
  would then need to seek on every chunk, and the seek is a blocking `lseek` inside a
  body polled on the reactor.
- *Reading each span in full when the pieces are built.* That is the buffering
  ADR-053 removed; it would make a multi-range seek allocate the sum of the ranges.
- *Relying on the byte-exact `multipart_body` test.* It proves the framing, not where
  the bytes came from, which is exactly the gap this bug fell through.

## ADR-057. The romaji twin is the reader's choice, so transcribe carries a `romaji` field

- Date: 2026-11-28
- Status: active

### Context

Transcribe has always emitted a romaji line under every Japanese line, with no way
to ask for the Japanese alone. The obvious case is a `.lrc` going to a karaoke
player, a lyrics display or a language learner's own sheet, where the romanisation
is noise: a Japanese reader reads the original and would rather not have a second
line on the same timestamp doubling the file and the scroll. The same song is
wanted both ways by different people, so this is not a property of the song and
cannot be a rule in the engine.

The page had nowhere to express it. `POST /api/jobs` took `replace` for the romaji
tab — the same kind of "how should the output be built" boolean — and no equivalent
for transcribe.

### Decision

`POST /api/jobs` takes `romaji: bool = Form(True)`, threaded onto `Job.with_romaji`
in both trees. `True` is the default and the existing behaviour, so every older
client, every recorded case and the CLI (which sends nothing) are unchanged; the
page sends `"true"`/`"false"` explicitly from a checkbox beside the Transcribe
button, in the same `if (mode === ...)` shape as `replace`.

The field gates only the *generated* twin, in the three places a transcribe job can
emit one: `transcribed`, the LRCLIB `syncedLyrics` hit (which returns before the GPU
and used `with_twins`), and `aligned` for the LRCLIB `plainLyrics` path, whose words
are timed by the song. In `aligned` a twin the user's own lyric file supplied is
their text and is kept whatever the flag says — only `to_romaji` is skipped. Align
and romaji mode are otherwise untouched: align exists to preserve the sheet the user
supplied, and romaji mode exists to add the twins, so a `false` there would mean
"do nothing" and is simply not how those tabs are reached.

### Rejected options

- *A CLI flag (`--no-romaji`).* The request is the upload page; the CLI's 253
  recorded cases are the port's byte-for-byte contract and adding a flag moves the
  usage block for a setting no recorded case exercises. The HTTP field is one
  substitution and no recorded output.
- *Encoding it in `mode` (a fourth `Mode`).* Then `Mode` stops meaning "which
  pipeline" and starts carrying an output preference, and the two modes that read a
  lyric file would need it spelled out too. A boolean on the job is the same bit with
  no new enum arm, no new `mode` string in the validation list, and no fourth tab.
- *Filtering the twins out of `rows` after the build.* By then the romaji converter
  has been called for every line, which is the slow part on a long song, and
  deciding "is this a twin" from the rows alone is guesswork — a Japanese line's
  romaji can be another line's text.
- *A per-line flag on `Line`, like `loose` (ADR-045).* `loose` is about one line and
  travels with it through the editor's sort; this is one choice for the whole sheet.
  A per-line flag would also have to be sent by the page for every row on every save.
- *Defaulting to `False`.* Every existing client would silently lose the twins it
  gets today, and the recorded 202 bodies would all have to be re-recorded to prove
  a change nobody asked for.

## ADR-058. The ladder is `coreml → cuda → directml → rocm → cpu`, and CPU is required

- Date: 2026-12-03
- Status: active; supersedes the CUDA-only claim of ADR-001

### Context

ADR-001 chose CUDA for the two GPU stages because the canonical server is a host
binary on a CUDA venv (ADR-030). That decision stands for *this machine*. It says
nothing about the others, and the others are now the requirement: a laptop with no
card, AMD iGPUs, Apple silicon.

The split upstream is not symmetric, and that decides the shape:

* **The separator is portable.** `htdemucs` is an ONNX graph away from any runtime;
  ONNX Runtime has CoreML, DirectML, ROCm and CPU execution providers, and
  `charon-audio` already runs htDEMUCS through them with the STFT, overlap-add and
  segmentation in Rust.
* **The ASR is not.** faster-whisper is CTranslate2, and CTranslate2 ships CUDA and
  CPU only — no Metal, no ROCm, no Vulkan. A Mac or AMD box gets CPU Whisper no
  matter what the separator does.

`_device()` in the sidecar is `cuda` else `cpu` (`ops.py:648`), so on every one of
those machines it reports `cpu` and the whole ladder is invisible.

### Decision

One order, resolved at run time, in `STT2LRC_EP` (`auto` by default):

```
coreml → cuda → directml → rocm → cpu
```

First provider that loads wins; **CPU is last, always present, and never an error**.
`auto` means "try in that order", not "require the first". The chosen provider goes
into the ready handshake, the job note and a small badge in the page, so a slow
result says `ep: cpu` instead of leaving the reader guessing.

The note is written by the engine from `Gpu::device()`, a defaulted trait method: a
test double answers `None` and says nothing rather than inventing a provider, and the
real backend reads the cached handshake (by the time a job is done the child has
answered, so a ping there would be a round trip on the result path). It is appended
last, after the cache and fast-mode lines, so a CPU run of `--model small` reads
`…; fast mode: smaller model, rougher lines; ep: cpu`.

The badge is derived from the note rather than sent as a second field: the job dict
keeps its recorded shape, and there is one source of truth for which provider ran.

The ASR keeps its own ladder in `STT2LRC_ASR`: `ct2rs@cuda → ct2rs@cpu (int8, threads
= cores)`. A Whisper runtime for Metal or ROCm is ADR-002's separate experiment and
is not part of this decision.

**CPU is a supported target, not a fallback that happens to work.** No install, log
line, doc sentence or code path may describe a GPU-less run as broken.

### Rejected options

- *CUDA-or-fail, and document the rest as unsupported.* The product is used by one
  person on several machines; that is the same statement as "unsupported".
- *`torch` device names (`cuda`/`mps`) as the ladder.* It names one library, and the
  separator will not be torch (ADR-060). ONNX Runtime's provider names are the
  vocabulary both halves can share.
- *Detecting only, with no declared order.* Then a machine with both CoreML and CUDA
  picks by import order, which changes between versions and is nobody's decision.
- *Making a provider failure fatal.* A broken CoreML install would take a working
  CPU machine offline. The ladder exists so a provider can be absent.

## ADR-059. Cross-device output is compared at a tolerance, not byte for byte

- Date: 2026-12-03
- Status: active; supersedes ADR-004's byte-for-byte claim **on the machine axis
  only**. Format conformance is unchanged and still exact.

### Context

ADR-004 made the `.lrc` byte-for-byte the bar, and ADR-027 then measured that the bar
already cannot hold across devices: one stem, 91 lines on CPU (`1367fae1`) against 93
on CUDA (`35286e22`), 12 lines differing once timestamps are stripped. That was two
providers. ADR-058 makes it up to five.

A byte-for-byte gate across five providers is not a gate. It fails on the first run
of a second machine and stays failed, which teaches everyone to ignore it.

### Decision

**Two bars, kept apart.**

*Format — exact, every provider, every run:* UTF-8, no BOM, LF, `[mm:ss.xx]` with
zero-padded centiseconds, no metadata tags, no trailing newline. A file that fails
this is wrong regardless of which card wrote it.

*Text — within tolerance, across providers; byte-exact within one provider:* same
line count ±2%, timestamps within ±165 ms, text compared after NFKC and whitespace
folding. Checked by a ~10-song set of TU-sized tracks (`clip25` plus the `samples/`
songs already used by the harness) and reported per provider.

165 ms is the harness's own resolution (ADR-004, ADR-006), not a new number.

**One provider's own output stays byte-identical to itself**, which is what ADR-013's
seed buys and what ADR-027's two runs per device proved. The tolerance is only for
crossing providers.

A provider that drifts past the tolerance gets its own ADR with its measured number.
The tolerance is never widened to make a mismatch disappear.

### Rejected options

- *Keeping one byte-strict bar and declaring non-CUDA unsupported.* Same as
  ADR-058's rejected option, one level up.
- *A single number for every field.* The line count is the thing a reader notices
  first and the timestamp is the thing the product is about; one blended score hides
  which of them moved.
- *Comparing only after stripping timestamps.* That is what ADR-027 did to prove the
  divergence, and it is not a quality measure: a file whose every line is 3 s late
  would pass.
- *No bar across providers because "it's a different card".* Then a separator that
  loses a stanza on CoreML ships as a rounding mark.

## ADR-060. `Separator` is its own trait, beside `Gpu`

- Date: 2026-12-03
- Status: active

### Context

`Gpu` (`jobs-rs/src/lib.rs:611`) carries four methods: `decode`, `separate`,
`detect_language`, `transcribe`. Two of them are ffmpeg and the ASR; `separate` is
the only stage whose runtime is about to change (ADR-058). Align mode and romaji mode
need `decode` and `transcribe` and never separate.

Bundling them means the new separator cannot be swapped in without changing the
object every test double (`NoGpu`, `PanicGpu`, `NeverGpu`, `Sung`, `Words`) and every
construction site implements.

### Decision

`Separator` is its own trait in `jobs-rs`: `separate(&self, wav, workdir) ->
Result<PathBuf, String>`. `Engine` takes it as a fourth dependency with a `None`
meaning "no separator available", which is both the `--no-separate` path and the
honest state on a machine where the ORT graph has not been fetched.

`Gpu` keeps `decode`, `detect_language`, `transcribe`. A `SidecarBackend` that can
separate implements both; a future `OrtSeparator` implements `Separator` alone and
can be paired with either ASR.

### Rejected options

- *A fifth method on `Gpu` with a `None`-returning default.* Then every existing
  double silently separates nothing, and the difference between "no separator" and
  "separator declined" is a swallowed error.
- *A second `Gpu` implementation for the ORT path.* It would have to answer
  `transcribe`, which has nothing to do with it, and the ASR choice would be decided
  by which separator loaded.
- *Waiting until the ASR is ported, then splitting once.* ADR-058's ladder needs the
  split now, and the port is gated on a spike that may say no.

## ADR-061. The sidecar retires when a timed and a quality gate are both green

- Date: 2026-12-03
- Status: active

### Context

ADR-001's sidecar is the only Python on the serving path, and ADR-022's hand lift left
it there deliberately. The port plan's end state (ADR-058) removes it. Deleting it on
the strength of "it works on my machine" would trade the recorded contract for a
claim.

The sidecar is also the *reference* the new runtimes are checked against; removing it
first removes the thing that says whether the replacement is right.

### Decision

The sidecar and its venv are deleted only when **both** are green, on the same
machine, recorded in the tree:

1. **Timed gate:** median wall time no worse than the sidecar on the harness songs,
   per provider, measured the way ADR-030 measured the host unit.
2. **Quality gate:** the tolerant comparison of ADR-059 against the sidecar's own
   output for the same stem.

Until both pass, the sidecar stays, and `STT2LRC_GPU`/`STT2LRC_ASR` choose which one
runs. `python/` the directory is not this decision: it moves to its own archived
repository (ADR-011) and leaves this one.

### Rejected options

- *Deleting on the first successful run.* One run is not a measurement, and the
  ADR-027 confound (a reused stem from another device) is exactly how a green run
  proves nothing.
- *Keeping the sidecar forever as a fallback.* Two runtimes to build, ship and keep
  in dependency order, for a path nobody exercises once the native one is green.
- *Deleting it before the ASR spike (ADR-058 step 12).* The spike's only reference is
  the sidecar's output.

## ADR-062. The model is a fast mode, and `setup` recommends it

- Date: 2026-12-03
- Status: active

### Context

`large-v3` is 3 GB and needs a card to be pleasant. On a laptop CPU, ADR-027 measured
234.6 s for the whisper half of one 237 s song. faster-whisper ships `small` and
`medium` at a fraction of the size, and `int8` is the only compute type that fits in a
laptop's memory. The protocol already carries `model_id` (`ops.py:264,710`), and
`SidecarBackend::transcribe` drops it (`backend.rs:120`), so the capability exists and
is unreachable from the CLI or the page.

Sizes are not free: on sung Japanese a smaller model mangles rare kanji and drops
grammar. That is a measured trade, not a preference.

The assumption that a smaller checkpoint is a faster run **did not survive the
measurement below**. It is kept here as the expectation the table corrected, because
the next reader will have the same one.

### Decision

**Fast mode, not a size feature.** `large-v3` stays the default and stays pinned.
`--model small|medium|large-v3` maps to a model plus a compute type
(`int8` and all cores on CPU). A `small` job's note reads
`fast mode: smaller model, rougher lines`; a `medium` job's reads
`model: medium; measured slower than large-v3 on CPU`.

The note is keyed on the checkpoint, not on "not the default". `small` measured faster,
so its note claims the fast mode. `medium` measured slower than `large-v3` (the table
below), so its note names the checkpoint and says it was the slower one — it is still
accepted by the flag, and it must still say what ran, but it must not advertise itself
as the fast one. This was caught by the measurement, not by review: the first
implementation labelled every non-default checkpoint "fast mode".

"All cores" is passed explicitly. CTranslate2's `intra_threads=0` resolves to
`OMP_NUM_THREADS` and then to a hard default of **4**, not to the core count, so
`cpu_threads` is set from `sched_getaffinity` (`os.cpu_count()` on a platform
without it). Without that, the CPU row of the table below would be a claim about a
third of the machine.

Precedence, one resolver, no caller inventing another order:

```
--model  >  STT2LRC_MODEL  >  config.toml  >  large-v3
```

`config.toml` lives at `$STT2LRC_CONFIG`, else `$XDG_CONFIG_HOME/stt2lrc/config.toml`,
else `~/.config/stt2lrc/config.toml`. It is written only by `stt2lrc setup`, never
created by a normal run (a read-only checkout must not start throwing).

**`stt2lrc setup` detects and recommends; it never silently picks.** It prints the
hardware it saw (`available_parallelism`, `/proc/meminfo`, the provider facts from the
ready handshake), prints the table below, offers one `clip25` run, and writes the
choice. Linux only for now; macOS and Windows land with ADR-058's build matrix.

The offer is a printed command, not a prompt: `setup` runs from install scripts and
has no recorded input, so it must not block on a keyboard, and a first run that
downloads 3 GB should be the reader's decision. It also reports whether the
recommended checkpoint is already in the Hub cache — a fresh laptop following the
recommendation otherwise meets ADR-023's cold-cache failure on the one run that
mattered.

| Detected | Offer |
| --- | --- |
| CUDA | `large-v3`, fp16 |
| ROCm / Metal (`mps`) | `small`, int8 — those separate the stem, Whisper cannot |
| CPU, ≥8 cores and ≥16 GB | `small`, int8, threads = cores |
| CPU, below | `small`, int8, fewer threads |

**Only a CUDA card changes the checkpoint.** Every other provider accelerates the
separator and nothing else, because Whisper is CTranslate2 and CTranslate2 has no
Metal or ROCm backend (ADR-058). A Metal or ROCm machine therefore runs the ASR on CPU
and takes the CPU row. The table names the two rungs the handshake can actually return
beside CUDA (`_device()` answers `cuda`, `rocm`, `mps` or `cpu`); ADR-058's DirectML
rung is a Python-side provider that has no device name here yet.

`medium` is offered to nobody. The measurement above made it the slowest CPU option on
this machine — twice `large-v3`, which is the model it was supposed to sit between — so
the flag accepts it and the recommendation does not make it. A machine that wants it
can still ask, and its note says what it got.

**The table is re-checked whenever the harness moves.** A stale recommendation points
at a slow or rougher checkpoint, and the recommendation is the only part of this
feature a reader trusts without measuring.

### Measured on the reference song

One song, `python/samples/m2-ja/1-06 Tale of the Deep-sea Lily` (236.8 s), vocal stem
pre-seeded so only the Whisper half runs. 12 cores, `int8`, `cpu_threads` = 12 (the
fix above), `CUDA_VISIBLE_DEVICES` empty so the card could not be picked. Wall time is
the whole job, the row count is what the `.lrc` came out with, and nothing else was
running on the machine during each run.

| Model | Weights | Wall time | Rows |
| --- | --- | --- | --- |
| `large-v3` | 2.9 GB | **192.8 s** | 96 |
| `small` | 461 MB | **166.5 s / 164.5 s** | 120 |
| `medium` | 1.4 GB | **365.3 s / 365.0 s** | 122 |

`small` and `medium` are warm repeats (two runs each, within 2 s of each other);
`large-v3` is a single run. Every row had the stem cached and nothing else on the
machine.

The pinned model is the *measurable* baseline, and this table says two things the ADR
did not expect:

* **`small` is only ~15 % faster than `large-v3`** (166.5 s against 192.8 s), not 15 %
  of the work. It produced 120 rows against 96, so the likely reading is that it
  leaves more holes for the gap pass to slice and re-decode — but that split is not
  instrumented, so it is an explanation that fits, not a measured attribution. The
  saving is real but modest, and the line count moves by a quarter, which is a
  different partition of the song rather than a speed knob (see below). Nobody should
  read "5× faster" out of a smaller checkpoint on this evidence.
* **`medium` is nearly twice as slow as `large-v3`** (365.3 s against 192.8 s) and
  produced 122 rows. A 1.4 GB checkpoint should not cost more compute than a 3 GB one.
  It is reproducible rather than noise: 358.0 s cold, 365.3 s warm, 365.0 s warm again.
  It is recorded here as measured and unexplained; the CPU rung offers `small`, not
  `medium`, so nothing recommends it.

**The row counts are not line counts.** `rows` carries the romaji twin under every
Japanese line (`with_twins`, `with_romaji` defaults on), and the pair shares a stamp.
Checked by running `small` on the reference song and reading the JSON: 120 rows is
exactly 60 Japanese lines and 60 romaji twins, so `large-v3`'s 96 rows is 48 Japanese
lines.

The comparison therefore says the models do not merely spell the song differently —
they cut it into a different number of lines, because the gap pass runs on the holes
each one leaves. A `small` `.lrc` is a different sheet, not the same sheet with
rougher kanji, and the note says the reader is trading for exactly that. Swapping
models is also not ADR-059's tolerance question: ±2% of 48 lines is one line, and this
moves by twelve.

ADR-027's 234.6 s was the same song's Whisper half on CPU with **4 threads** —
CTranslate2's default, and exactly what `cpu_threads` now overrides. That row and the
192.8 s above are not a clean A/B (different code version, container against bare
metal), so they are not used to claim a thread-speedup number; what they establish is
that the old figure was measured on four threads, so ADR-062's "all cores" had to be
implemented rather than assumed.

### The reach path, measured separately

`--no-separate` transcribes the **mix**, not the vocal stem, so those runs are not
interchangeable with the table above and are kept apart:

| Model | Input | Wall time | Rows |
| --- | --- | --- | --- |
| `small` | mix | 207.7 s / 217.3 s | 115 |
| `medium` | mix | 785.3 s | 120 |

`small` is two runs (207.7 s and 217.3 s, a 4.6% spread, wider than the separated
runs' 2 s); `medium` is one run. Both took longer than their separated
counterparts (`small` 166.5 s, `medium` 365.3 s) because a full mix gives Whisper far
more to chew on: more segments, more beats per segment, more chances to write
something. The `medium` figure is over twice its separated run and is not explained
here; it only reinforces the one conclusion this section needs, that `medium` is the
slow option on CPU. `small` on the mix at ~210 s is the number the GPU-less laptop
actually pays on a 237 s song.

The table is one machine and one song. It is the number that justifies the flag, not
a benchmark: a laptop with fewer cores sits nearer ADR-027's row, and the `setup`
table above is written for that machine, not this one.

### Rejected options

- *A flag only, undocumented.* Then the laptop has one setting, "slow", and the
  number that would justify another lives in nobody's notes.
- *Auto-selecting the model from detection.* The reader's song is the only thing that
  says whether `small` is enough; a silent downgrade is a wrong `.lrc` with no
  warning attached.
- *Changing the pinned model in ADR-002.* A size knob does not change the engine, and
  ADR-002 protects the engine. This is a per-run input.
- *`medium` as the CPU floor.* Measured slower than `large-v3` on this machine
  (365.3 s against 192.8 s) and 2.2× `small` (164.5 s), on the same 12 cores. It is
  the wrong direction for a laptop, and the recommendation never offers it.
- *`medium` on a non-CUDA provider.* Those providers accelerate the separator only;
  Whisper runs on CPU there (ADR-058), so the row was really another CPU row and the
  measured CPU answer is `small`.
- *A `uv`-managed or env-only config.* There is no lockfile here (ADR-001 in the
  worktree log) and quadlets and unit files already need something to read.

## ADR-063. The checkpoint is a server setting, its precision is not the reader's, and a switch unloads

- Date: 2026-12-03
- Status: active; where the free-VRAM figure comes from is superseded by ADR-065

### Context

ADR-062 gave the checkpoint three names and one resolver, and `stt2lrc setup` writes
the third rung of that chain (`config.toml`). The page could already override one job
through the `model` form field, but nothing let a reader see what the machine would
do, or change it for every later job. The page is the place they look.

Three measurements decided the shape, all on one RTX 3070 (8.59 GB) against the
cached vocal stem of the 237 s reference song:

| Checkpoint | VRAM at fp16 | VRAM at int8 | CPU, 12 cores | Card, fp16 |
| --- | --- | --- | --- | --- |
| `large-v3` | 3.79 GB | 1.91 GB | 192.8 s | ~38 s |
| `medium` | 1.88 GB | 0.97 GB | 365.3 s | 14.6 s |
| `small` | 0.60 GB | 0.30 GB | 166.5 s | 11.6 s |

The first is the one that mattered: `large-v3` at fp16 does not fit a card with
4 GB, and it fits this one only while nothing else holds memory. Precision was
hard-coded to fp16 on CUDA, so the app could ask for a load that cannot succeed.

The second: `_MODELS` in `ops.py` is a dict that is never cleared. Two checkpoints
asked for in one process stay resident together, so a reader who tries `large-v3`
and then `small` pays for both and learns nothing from the switch.

The third is the reverse of ADR-062's CPU table, on a different device. On the card,
`medium` is 2.6× faster than `large-v3`; on 12 CPU cores it is 1.9× slower. Neither
table predicts the other, so no recommendation may claim "the fast one" without
naming the device.

### Decision

**The model is a server setting; the theme is not.** `GET /api/settings` reports the
effective checkpoint, which rung decided it (`env`, `file`, `default`), the provider,
total and free VRAM, and one row per checkpoint with its measured cost and a
compatibility mark. `PUT /api/settings {"model": ...}` writes `config.toml` through
`config::store` and returns the same snapshot. The precedence of ADR-062 does not
move: `--model` and `STT2LRC_MODEL` still win, and the reply reports `source` so the
page can say the file will not decide. The theme stays in `localStorage`, because it
is the browser's.

**Precision is chosen by the machine, not offered as a control.** `float16` when the
checkpoint fits the free VRAM beside a 0.5 GB reserve, `int8_float16` otherwise, on
CUDA. CPU stays `int8`. The rule is written twice — `_compute_type` in `ops.py` and
`setup::precision_for` in Rust — because the loader must apply it at load time and the
page must predict it before that. They are two comparisons each and each has its own
unit test; a drift between them is the accepted cost of not adding a round trip.

**The compatibility mark is computed from free VRAM, per request.** `too large` when
the load exceeds free memory, `fits` when it clears the reserve, `tight` between. A
total-VRAM answer would say yes on a card that is already full.

**A switch unloads.** `PUT /api/settings` stops the sidecar child after a successful
write, so the next job loads only the new checkpoint. While a job is queued or
running the switch is refused with the job's stage in the detail, and the file is not
written: a queued switch would make the button look stuck, and a switch under a
running job would mix two checkpoints in one process.

### Rejected options

- *A browser-side model choice.* Then the CLI and the page disagree about the same
  machine, and `--model` has three things to lose to instead of two.
- *An in-process `unload` op.* It would have to unload one of N resident models by
  hand and then ask torch to give the memory back, which neither `_MODELS` nor the
  protocol can express today. Killing the child already has both behaviours, is
  tested, and costs ~6 s of import on the next job.
- *A reader-facing precision control.* Four (checkpoint, precision) pairs to explain
  for a setting whose only correct value is the one that fits. A wrong pick is an OOM
  at load, after the upload and the separator.
- *Queueing the switch until the job ends.* The button reads as broken for the length
  of a song, and the reader has no way to tell "queued" from "ignored".
- *Reporting `"fit": null` on a machine with no card.* A caller cannot distinguish
  "there is no VRAM" from "the probe failed", so the key is omitted instead.

---

## ADR-064. A remote provider is text-only: it never times a line

- Date: 2026-12-03
- Status: active

### Context

ADR-063 made the machine's limits visible and switchable. The open question after it
was whether a remote OpenAI-compatible transcription API could be a second "model" in
the same panel. It cannot be, and the reason is in the timings, not in the client.

A remote transcription API answers with **segments**: one start time and one end time
per utterance. This app's sheet is built from **word** times — `align` places every
line from the words inside it (ADR-009/ADR-010), and the `duration_lead` correction of
ADR-061 moves a line's start by a fraction of its own word length. A segment-only
source removes both inputs. The result would not be a cheaper transcription; it would
be a visibly worse sheet with a different failure mode, shipped under the same button.

The measured evidence is already in the repo: the aligner's errors are dominated by
ASR recall (ADR-044), which is a property of the local Whisper checkpoint, and the
second timed reference still misses its target (ADR-006/ADR-004). Adding a provider
whose output cannot enter that pipeline does not move any of it.

### Decision

**A remote provider may supply text, never timing.** It is a text provider beside
`to_romaji`, not a checkpoint beside `large-v3`, and it does not appear in the
checkpoint rows of `/api/settings`.

The capability it fills is the one the app already has a seam for: a line's words.
A remote model can translate a timed sheet, polish a misheard line, or supply the
community's words — all of which are text transformations over lines whose times
already exist. Every such use keeps the word times it was given.

Configured in `config.toml` under its own section, never in the checkpoint rung:

```toml
[remote]
base_url = "https://api.example.com/v1"   # OpenAI-compatible
api_key_env = "STT2LRC_REMOTE_KEY"        # the key is read from the env, not stored
model = "whisper-large-v3-turbo"
```

The key is **named, never stored**: `config.toml` is written by `setup` and read by
hand, and a secret in it would be a secret in a file the page can print. `api_key_env`
holds the variable *name*; the value stays in the environment where the operator put
it.

**It is off until configured.** No `[remote]` section means the feature does not
exist for that machine, exactly as `STT2LRC_LRCLIB=off` removes the lookup (ADR-044).
A transport failure degrades to the local result and says so in the note; it never
turns a job into an error.

`config.rs` is upgraded to the `toml` crate in the same change. Its own comment sets
the condition — "upgrade when the file grows a second key" — and this is that key. A
hand-rolled reader that had to accept a section, a URL, a variable name and a model
id would be a second grammar to keep in step with the writer.

### Rejected options

- *A remote checkpoint in the panel's model rows.* The row would promise the same
  sheet as `large-v3` and deliver segment-level times. The panel's whole premise
  (ADR-063) is that a row tells the truth about what the machine will do; a row whose
  output is a different shape of sheet cannot.
- *Requiring word timings from the provider.* Correct, and it is why the feature is
  text-only — but very few OpenAI-compatible APIs return word times, so "require
  them" shrinks the provider list to a handful and makes the setting mostly unusable.
  Text-only gets the useful half without pretending the other half exists.
- *Remote timing as a separate mode with its own tab.* A second way to make a sheet,
  with a second set of failure modes and a third timing quality, for a worse result.
- *Storing the API key in `config.toml`.* The file is written by `setup`, read by the
  hand-rolled reader, and its path is reported in error messages. A key belongs in
  the environment.
- *Sending the audio to a remote translator.* The text is what needs translating; the
  audio is the largest and most private part of the job, and it already has a local
  answer.

---

## ADR-065. Idle is free, and the web asks before it uses the GPU

- Date: 2026-12-09
- Status: active

### Context

ADR-063 made the machine's limits visible and switchable, and ADR-062 wrote
`large-v3` as the last rung of the resolver. Two behaviours followed that nobody
decided, and one stale figure came with them.

**Reads start the GPU process.** The startup log calls `device_line()`, the page's
`load()` fetches `/api/settings`, and opening Settings fetches it again. Each one
pings the sidecar, and a ping spawns a 502 MB child that imports torch, creates a
CUDA context (1.15 GB measured) and then lives for `IDLE_SECONDS = 600` after the
last request. A reader who only looked at the panel paid for a GPU process for ten
minutes.

**A web job with no chosen model silently used `large-v3`.** The third rung of the
resolver is a documented default, not a decision the reader made. On a card that
cannot hold 3.79 GB, the first song was an OOM after the upload and the separator.

**The free figure was stale.** `vram_free_gb` came from the child's startup
handshake, so reopening the panel ten minutes later printed the number from ten
minutes ago.

### Decision

**A read never starts the child.** `python -m stt2lrc_sidecar.probe` prints the
same object as the `ready` event and exits: CTranslate2 for the ASR device, NVML
through `ctypes` for the card's name, total and free memory, the Hub cache check,
cores and RAM. Measured 0.31 s and 59 MB transient, with no torch and no CUDA
context. The startup log and both `/api/settings` handlers use it. `stt2lrc setup`
keeps the real handshake because it also needs the `rocm`/`mps` name, and it stops
the child it started.

**The difference from `_device()` is deliberate.** The probe answers for
CTranslate2, which is the ASR: `cuda` when CTranslate2 can see an NVIDIA device,
otherwise `cpu`. `ops._device()` also names `rocm` and `mps`, but those accelerate
the separator and run Whisper on CPU (ADR-058), so the panel's fit marks must not
be computed from them.

**The fit subtracts the context the probe cannot see.** NVML reports a card with
no CUDA context; a load creates one, measured at 1.15 GB. The panel computes its
free figure and every row from `nvml_free - CUDA_CONTEXT_GB`. While a child is
already running this understates the free memory, because its context and weights
count as used and the allowance is subtracted again. Understating is the safe
direction, and a switch always spawns a fresh child.

**The child still serves, it just stops sooner.** `IDLE_SECONDS` goes from 600 to
60. A job starts the child; one minute after the last request it announces
`bye`/`idle` and exits. Back-to-back songs inside the minute stay warm; the next
one after a pause pays the measured 9-12 s import plus load. A cold card is worth
more than a warm batch.

**The web asks before it spends the GPU.** `POST /api/jobs` with no `model` field
and a model source of `default` (no `--model`, no `STT2LRC_MODEL`, no
`config.toml`) answers `409 {"detail":"choose a local model in Settings first"}`
once the request's shape is checked and before the upload is decoded. The page
shows "not chosen", and that 409 opens Settings. A romaji-only job is exempt: it
is a text op and needs no checkpoint.

**The CLI keeps `large-v3`.** ADR-062's precedence does not move. All 253 CLI
cases name no model, and the CLI is not the first-use surface; the page is.

**The panel's "not chosen" is a real state.** `GET /api/settings` prints
`"model": null` with `"source": "default"` when no rung named one, so no row
carries "in use". `PUT` is unchanged.

### Rejected options

- *Stop after every song.* The card is free the moment the sheet appears, but every
  song pays 9-12 s of import. The 60 s grace keeps a batch and still leaves the
  card cold a minute later.
- *Keep 600 s.* Measured idle cost was 502 MB and 1.2-1.9 GB of VRAM for ten
  minutes after one look at the panel.
- *Spawn the child for the probe, then stop it.* That is the same defect, only
  shorter: torch, a CUDA context, and the model load all happen.
- *`nvidia-smi` for the memory.* Not installed on the reference machine. NVML
  through `ctypes` needs no new dependency and reads in about 30 ms.
- *Ask torch, which knows `vram_free_gb` exactly.* Importing torch costs seconds
  and about 250 MB, and `torch.cuda` creates the context this probe exists to avoid.
- *Refuse in every caller, CLI included.* All 253 CLI cases name no model, and
  `large-v3` is the documented default.
- *Refuse in the browser only.* A direct API client would still get a 3 GB load it
  did not ask for. The server owns the model (ADR-063), so the server answers.
- *Show the raw NVML free figure.* It can say 4.5 GB free on a card that has
  3.35 GB left for a model, and mark `large-v3` fits where it cannot load.

## ADR-066. The container is the server install, and GHCR carries both device tags

- Date: 2026-12-11
- Status: active

### Context

A server deployment had no one command. The README gave a build, a venv install
and a `PORT=… stt2lrc` line, and the only service units were two hand-edited
files for this machine. There was no compose file, no file Docker could read as
an ignore list, and no way to get the image onto a server without a checkout and
a toolchain. The binary is not self-contained: the page is on disk, the sidecar
is a Python child, ffmpeg decodes, and the weights are about 3 GB. `cargo
install` cannot express any of that, so the container has to be the distribution
unit.

The user chose: publish to GHCR, keep the loopback bind, build both CPU and CUDA
tags, and take the weights from the host cache.

### Decision

**One image file, two tags.** `Containerfile.rust` gains
`ARG TORCH_INDEX`, defaulting to the CPU wheel. The `:cuda` tag passes
`https://download.pytorch.org/whl/cu124`; the pins are identical, so nothing else
changes. `.github/workflows/image.yml` builds both on a `v*` tag or from the
Actions tab and pushes `ghcr.io/fayyiz55/walkz-lrc:{cpu,cuda}`.

**The runtime stage creates `rust/app`.** The binary resolves the page through
`CARGO_MANIFEST_DIR/../../python/web/index.html`, and the kernel will not
traverse `..` through a directory that does not exist. Without it `/api/health`
stays green and `GET /` answers 500 — found when the first Docker build was
opened in a browser rather than probed.

**One ignore file.** `.containerignore` is renamed `.dockerignore`. Docker reads
only that name; Podman reads `.dockerignore` when `.containerignore` is absent,
so one file keeps the 15 GB context trap away from both engines.

**`compose.yaml` is engine-neutral.** `docker compose up -d --build` and
`podman compose up -d --build` run the same file. The healthcheck is repeated in
the compose file because Podman's OCI build can drop the image's own. `work/` is
a named volume, not a bind: rootful Docker would leave root-owned files.

**`deploy/install.sh` is the one command.** It detects Podman or Docker, builds
only when the image is missing (or `--build`), refuses a port that already
answers, starts the container, polls `/api/health` and prints the URL. It mounts
`${HF_CACHE:-$HOME/.cache/huggingface}` read-only at `/models`, exactly as the
quadlet does, and never downloads weights. `STT2LRC_MODEL` is pinned in the
command because the page's Settings choice lives inside the container and a
recreate forgets it (ADR-063).

**Loopback stays the default** (ADR-025). `--cuda` adds `--gpus all` (Docker) or
`--device nvidia.com/gpu=all` (Podman). No `:latest` tag: it would have to mean
one device or the other.

### Rejected options

- *`cargo install stt2lrc`.* The crate is `publish = false` with path
  dependencies, and the binary still needs the page, the sidecar, ffmpeg and the
  weights. A post-install hook does not exist to create any of them.
- *Publishing the crates and installing the binary.* Same missing pieces, plus
  nine crates to version and a Python runtime the user still installs by hand.
- *A second `Dockerfile` at the root.* A third copy of the same build next to
  `Containerfile.rust` and `python/Containerfile`; the compose file and the
  script name the real one instead.
- *Bind-mounting `work/`.* Under rootful Docker the exported `.lrc` files come
  out root-owned and the host user cannot clean them up.
- *Downloading the weights during install.* A silent 3 GB download on a deploy
  path is the failure ADR-023 documented; the installer stops with the recipe.
- *`podman generate systemd` for boot.* The quadlet in the repo is the tested
  Podman service and stays; the script is for the first run, not for boot.

## ADR-067. Detection names the job's checkpoint, and a missing id is still the default

- Date: 2026-12-13
- Status: active

### Context

ADR-062 made the checkpoint a per-job choice: `setup` recommends `small` on a CPU
box, and a job carries the model it was submitted with. `transcribe` took that id
on every call. `detect_language` did not: it sent `{stem}` and `_detect` filled the
gap with `_model()`'s default, `MODEL_ID` = `large-v3`.

On a GPU box that is invisible, because the Hub downloads whatever is asked. On a
CPU box it is fatal. The box caches only `small` and runs the sidecar with
`HF_HUB_OFFLINE=1`, so `from_pretrained` for `large-v3` raises
`LocalEntryNotFoundError` at stage `detecting` and no job ever reaches a note.
Detection runs before transcription, so this stopped every song, on the one setup
the ADR had just been written to serve.

### Decision

**Detection carries the checkpoint, like `transcribe`.** `Gpu::detect_language`
takes `model_id`, and `rows_for` passes `job.model.id()`. Detection is a step of
the job, so its model is the job's; the process default is never consulted while
a job is running.

**The id travels explicitly.** `sidecar_client::detect_language` sends
`{"stem": ..., "model_id": ...}`, and `SidecarBackend` forwards it. The sidecar is
stateless per request and cannot know the job.

**A missing `model_id` on the wire is still `MODEL_ID`.** `op_detect_language`
resolves `_model(args.get("model_id", MODEL_ID))`. The field is optional so an
older client — or `python/src/stt2lrc/jobs.py`, which calls the reference
`transcribe.detect_language(stem)` — keeps its old behaviour instead of raising
`KeyError` on a field that has a defined default. Optional means "the default",
not "the caller's problem".

**Detection still aggregates in Python.** The windows, the vote and the tie-break
stay in `_detect`; Rust only passes the id. Recomputing the aggregation in Rust
would drift on dict-order-sensitive ties.

**Both directions are pinned.** `test_detect_dispatch.py` asserts the requested id
reaches `_model` and `_detect`, and that an absent one resolves to `MODEL_ID`.
`detection_asks_for_the_jobs_checkpoint` runs a `Model::Small` job with language
`auto` to `Stage::Done` and asserts the `Gpu` heard
`Systran/faster-whisper-small` — not that the call merely happened.

The wire format in `rust/research/sidecar-protocol.md` and the example in
`rust/sidecar-client/README.md` described `{stem}` and are updated with this.

### Rejected options

- *Make `model_id` required.* It would reject an older client for omitting a
  field that has a valid default, turning a compatible change into a `KeyError`.
- *Have `_detect` keep its own fallback and leave Rust alone.* That is the defect:
  the fallback answers with a checkpoint the job did not ask for.
- *Send `large-v3` explicitly from the Rust client.* The same load, only louder,
  and wrong for a job that asked for `small`.
- *Default detection to `small` for everyone.* Wrong on a GPU box running
  `large-v3`, and it overrides the model the user chose in Settings.
- *Let the sidecar read the job.* It is a stateless request/response child; the
  job lives in Rust, and giving the child a job handle is a second source of truth.
- *Turn off `HF_HUB_OFFLINE` or fall back to a download.* The offline flag is the
  user's choice on a metered or air-gapped box; silently downloading contradicts it.

## ADR-068. Whisper runs on Metal when CTranslate2 offers it

- Date: 2026-12-25
- Status: active; supersedes ADR-058's and ADR-062's "Whisper has no Metal backend"

### Context

ADR-058 kept Whisper on the CPU of a Mac because CTranslate2 shipped CUDA and CPU
only. CTranslate2 4.9.5, which `faster-whisper==1.2.1` installs today, has a Metal
backend that it marks experimental.

This was the first run on a Mac: M4 (4 performance + 6 efficiency cores), 16 GB,
macOS 27. The ASR was measured alone on the vocal stem of one 198 s Japanese song.

| Whisper only | 30 s excerpt, CPU int8 | 30 s excerpt, Metal fp16 | Whole song, Metal |
| --- | --- | --- | --- |
| `small` | 6-7 s on 4 threads, 10-11 s on 10 | 2.5 s | 30 s |
| `large-v3` | 30 s on 6 threads | 12 s | 51 s |

On the excerpt the Metal and CPU text matched at 1.000 for `large-v3` and 0.984 for
`small`. Word starts differed by 0 ms at the median and 20 ms at p95.

### Decision

**CTranslate2 is asked, not torch.** `probe.metal_asr()` checks that it lists fp16 for
`mps`. The probe and the loader share that answer, so the panel and the job agree.

**A failed load is a CPU run.** The error goes to stderr. `STT2LRC_ASR=cpu` skips
every GPU backend for Whisper, for a failure that only shows up while decoding.

**`ctranslate2` is pinned on macOS only.** The backend is experimental, so a new
version should arrive on purpose. Linux keeps resolving it as before.

**A CPU run on Apple silicon uses the performance cores.** CTranslate2 splits work
evenly, so ten threads wait for the efficiency cores. Four beat ten in every run.

**`setup` still recommends `small` on a Mac** and says what `large-v3` costs. `mps`
does not say how much memory is free, and an 8 GB Mac was not measured.

### Consequences

**Whisper is seeded too.** Two runs of the same stem gave different files, on CPU as
well as Metal. Whisper retries an unsure window by sampling, and CTranslate2 seeds that
from the clock. `transcribe` now sets the seed on every call, as ADR-013 does for
Demucs. This changes nothing for a song that never needs a retry.

Scored against the lyrics embedded in that song, the whole `.lrc` matched 0.919-0.924
of the characters on Metal and 0.915-0.916 on CPU.

Metal and CPU are separate output domains, as ADR-027 found for CUDA: the text may
differ slightly. The recorded cases do not transcribe, so none of them moved.

### Rejected options

- *Compare version numbers.* A build can lack the backend at any version.
- *int8 on Metal.* CTranslate2 resolves it to fp16 itself and says int8 is slower.

## ADR-069. Detection hears the song at 16 kHz and answers Japanese or English

- Date: 2026-12-25
- Status: active; closes trap 1 of `research/sidecar-protocol.md`

### Context

The original app hands 44.1 kHz samples to a classifier that assumes 16 kHz, so Whisper
heard the vocal 2.756x slower and lower. The port reproduced that for parity. It also let
any of Whisper's languages win, though the app only offers Japanese and English. A
Japanese song came back as Latin at 42-47%. The 0.8 gate then fell back to `ja`, which was
right by luck: an English song under the gate would have been transcribed as Japanese.

### Decision

**The stem is decoded at 16 kHz** by `decode_audio`, which `transcribe` already uses.

**Only `ja` and `en` can win.** Each window adds the probability Whisper gave each one.
The confidence is the winner's share of the total, so the gate now asks "Japanese or
English?". A window that sounds like neither adds almost nothing.

The same song now reads `ja` at 0.994 with `small` and 0.995 with `large-v3`.

### Consequences

A song that was misdetected with `auto` can get a different `.lrc`. A song in a third
language is treated as whichever of the two it is closer to, where the original could
have transcribed it in its own language. `python/` keeps the old behaviour as the
reference, so `test_parity.py` no longer compares detection with it.

## ADR-070. Looked-up lyrics that do not fit fall back to the transcription

- Date: 2026-12-28
- Status: active; amends ADR-044

### Context

ADR-044 says nothing about the lookup may fail a job, but a wrong match did. An untagged
`lily.mp3` of 236.8 s matched "Lily (Lily Remix)" at 235.0 s, inside the 2 s window. Its
plain lyrics went to the align pipeline, which failed with "only 8% of the uploaded lyrics
were found" on a job that had uploaded none.

### Decision

When looked-up plain lyrics cannot be aligned, the job drops them and builds its lines from
the words Whisper already produced, as a miss would have. The note says so. It costs no
second GPU run. A lyric file from the user still fails with `NoMatchError`.

### Consequences

A wrong `syncedLyrics` match is still accepted: it never reaches the GPU, so there is
nothing to compare it with.
