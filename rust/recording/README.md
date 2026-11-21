# Unit recordings — the gate every ported unit must pass

Seven recordings, 4,849 cases. `rust-anything diff` replays one against a Rust
build and compares every result value by value. A unit is not ported until its
recording passes `N/N`.

## What is here

| Directory | Module | Cases | Recorded from |
| --- | --- | ---: | --- |
| `units/script/` | `src/stt2lrc/script.py` | 1009 | pytest `test_script.py` + generated spread |
| `units/lrc/` | `src/stt2lrc/lrc.py` | 897 | pytest `test_lrc.py` + generated spread |
| `units/lyrics/` | `src/stt2lrc/lyrics.py` | 341 | pytest `test_lyrics.py` + generated spread |
| `units/lines/` | `src/stt2lrc/lines.py` | 323 | pytest `test_lines.py` + generated spread |
| `units/align/` | `src/stt2lrc/align.py` | 189 | pytest `test_align.py` + generated spread |
| `units/romaji/` | `src/stt2lrc/romaji.py` | 1398 | pytest `test_romaji*.py` + generated spread |
| `units/adapters/` | `align`, `lines`, `lrc`, `audio` results | 692 | plain-data rewrites of those four |

Each directory holds `cases.jsonl` (the recording) and `manifest.json` (the
`rust-anything` bridge manifest: which functions the unit exports, and where).

Scripts:

- `replay.sh` — re-records every unit from a clean crate and fails if the tree
  copy drifted. Needs the venv.
- `make_inputs.py` → `inputs-fields.jsonl`, `inputs-audio.jsonl` (adapter inputs)
- `to_adapter_inputs.py` — rewrites one unit recording's arguments as adapter cases
- `fixtures.py` — absolute fixture paths
- `fixtures/lrc/` — 20 `.lrc` files covering every encoding and rounding edge

## Why `units/adapters/` exists

`rust-anything record` writes a Python result by walking `__dict__`
(`harness_py.rs:230`). Every result type this app returns is
`@dataclass(slots=True)` — `lines.Segment`, `align.AlignedLine`, `align.Alignment`,
`lrc.Line`, `audio.AudioInfo` — and a slots dataclass has no `__dict__`. The
encoder falls through to `{"$repr": "Segment"}`, so the recording holds the *type
name* instead of the value:

```json
{"fn": "build_lines", "args": [[{…}]], "ok": [{"$repr": "Segment"}]}
```

A gate built on that proves nothing: it passes as long as the Rust port also
returns something the encoder cannot read. Measured on the first recordings,
essentially every value those units produce was missing — `align` 43/43,
`lines` 236/292, `lrc.parse` 4/177, `audio` 12/12.

`adapters.py` wraps only the affected functions, forwarding arguments unchanged
so a trap argument still raises the original's own exception. `make_inputs.py`
builds its cases two ways: the arguments the unit recordings already collected
(so the exercise set does not shrink) and hand-authored cases for what a
generator cannot invent — sung lyric pairs, a line absent from the audio, an
autojunk-length Latin line, `preview`'s short-circuit branch.

Functions that already return plain values (`lrc.compose` → `str`,
`lrc.validate` → `list[str]`, all of `script`/`romaji`/`lyrics`) keep their own
recordings and are not wrapped.

### The consequence for the unit recordings

`align`, `lines`, `lrc` and `audio` keep their own recordings because those are
the argument source and still catch a port that crashes or changes an error
message. But **the adapters recording is what actually gates those four ports**;
their own `cases.jsonl` still contain `$repr` values and would pass vacuously.

`lrc.read` and `lrc.write` are dropped from the `lrc` recording entirely. They
take file paths, the generator invents relative ones, and a `write` case leaving
its file behind made the next `read` case answer differently on a dirty tree.
Both are covered at absolute paths in the adapters recording.

## Determinism

Every recording above replays byte-identical from a clean crate
(`./rust/recording/replay.sh`, exit 0). Three real bugs had to be fixed to get
there, and each is worth knowing about before recording anything else:

1. **Dirty working directories.** `record` runs inside the crate dir. `lrc.read(":")`
   raised `FileNotFoundError` on a clean tree and returned `[Line]` on a dirty one,
   because an earlier `write` case had created the file. All paths in a recording
   must be absolute.
2. **`audio.preview` short-circuit.** It returns the destination untouched when a
   file over 1 KB is already there, so a leftover target made the case pass without
   transcoding. The recording now deletes its target first, and a separate case
   covers the short-circuit on purpose.
3. **A recording made in a broken environment.** The first `romaji` recording had
   `ModuleNotFoundError: No module named 'fugashi'` for 82 cases and silently
   recorded `similarity`/`to_romaji` as errors. `replay.sh` now treats that string
   as a hard failure rather than comparing it.

## Recording, from scratch

`record` runs the original Python, so it needs the venv and `PYTHONPATH=src`.
`--from-tests` *replaces* the generated cases rather than adding to them, so pass
`--count` in the same invocation to keep the generated spread.

```sh
R=/home/faiz/project/stt-to-lrc
cd $R

# one unit, out of tree (a fresh directory: see "Dirty working directories")
rust-anything bridge . src/stt2lrc/lrc.py --force --name lrc-rs --out /tmp/u/lrc
( cd /tmp/u/lrc && PATH=$R/.venv/bin:$PATH PYTHONPATH=$R/src rust-anything record . \
    --count 150 --from-tests -- $R/.venv/bin/python -m pytest $R/tests/test_lrc.py -q )

# the adapters, from both input files
rust-anything bridge . rust/recording/adapters.py --force --name rec-adapters --out /tmp/u/ad
cat rust/recording/inputs-fields.jsonl rust/recording/inputs-audio.jsonl > /tmp/u/ad-all.jsonl
( cd /tmp/u/ad && PATH=$R/.venv/bin:$PATH PYTHONPATH=$R/src rust-anything record . \
    --count 0 --inputs /tmp/u/ad-all.jsonl )
```

`audio` has no recording of its own. Every generated path is fake, so all 92 throw,
and the four real files it needs live in `rust/app-fixtures/audio/` — MP3, FLAC,
AAC-in-MP4 and ALAC-in-MP4, the last of which is the container torchaudio cannot
open and `audio.decode` exists to handle. `decode`/`preview` record the output
file's size and SHA-256, not just its path, so the gate proves the same samples
came out.

## Replaying

```sh
rust-anything diff /tmp/u/lrc    # this unit's Rust port against its recording
```

## Known limits

- The romaji *idempotency* invariant (fill twice = byte-identical) is asserted by
  the CLI cases in `rust/app-cases/`, not here.
- The adapters recording binds to `/tmp/opencode/stt2lrc-recording-out/` for its
  `write`/`decode`/`preview` targets, so it expects that path to be writable. It
  creates it itself.
- `align`/`romaji` need `numpy` (the DP) and `fugashi` + UniDic (readings). Without
  them the recording is full of `ModuleNotFoundError` and gates nothing — which is
  why `replay.sh` fails on that string.
- Generated arguments are synthetic: unmatchable strings, absurd times, `NaN`. They
  catch crashes and type errors, not musical correctness. The CLI and HTTP cases in
  `rust/app-cases/` are what gate real behaviour end to end.

## Does the gate have teeth? (`mutation_audit.py`)

A recording only proves something if a *wrong* implementation fails it. Every
hole found so far was found by hand — `$repr` results, `audio.preview`'s
short-circuit, a recording made without `fugashi` — so the question "is this
gate actually sharp?" is asked mechanically:

```sh
.venv/bin/python rust/recording/mutation_audit.py            # all mutations
.venv/bin/python rust/recording/mutation_audit.py --list     # names only
.venv/bin/python rust/recording/mutation_audit.py lead_in    # one, by substring
```

It copies `src/` to a scratch tree, applies one small, plausible porting mistake,
and replays the affected recordings against the mutant. A mutation that nothing
catches is a hole, and the exit code is the number of holes.

Two rules make the result honest, and both were learned the hard way:

1. **A baseline runs first.** The unmutated original must reproduce every case
   exactly, or "caught" could just mean the harness is broken. This caught three
   bugs in the audit itself (float encodings, `NaN != NaN`, `$bytes`), each of
   which had shown a false 100% catch rate.
2. **`$repr` cases are excluded.** A case whose result holds the *type name* says
   nothing about the value, so it is neither reproduced nor caught. `lines` is
   75% such cases and `align` 32% — which is precisely why `adapters/` exists.
   The baseline prints how many it dropped per recording.

Point a mutation at every recording that must catch it, not just one. The `lrc`
rounding mutation originally read as MISSED because it was aimed at `adapters`:
`format_timestamp` returns `str`, so the `lrc` unit recording is what gates it.

### Holes it has found

| Found | Fix |
| --- | --- |
| `lyrics.parse_text` normalised CRLF but the recording had no lone-CR case, so dropping the `.replace("\r", "\n")` welded two lyric lines into one and nothing noticed | `tests/test_lyrics.py::test_lone_cr_is_a_line_break_not_whitespace`; the recording is now 345 cases |
| `lrc._centiseconds` half-up rounding — `0.125` → `13` vs `int(round())` → `12` — looked uncaught when the mutation was aimed at the wrong recording | mutation re-aimed at `lrc`; the recording had no exact half-centisecond, so `tests/test_lrc.py` now pins `0.125`/`0.625`/`2.625`/`10.125` and it is caught by 5 cases instead of 1 |
| **ADR-014 was ungated.** `align` passes `autojunk=False`, `romaji` uses the default `True`; flipping either passed every gate. The longest `romaji` argument was 48 chars (the cutoff is 200) and the largest `align` case was 28,560 DP cells against a 12,000,000 switch to the block fallback | one targeted case each: `tests/test_romaji.py::test_autojunk_is_on_here_and_off_in_align` and `tests/test_align.py::test_long_song_uses_the_block_fallback_with_autojunk_off`, the latter reaching `_map_with_blocks` on purpose |

That last row is the one to remember. A recording is only as sharp as its
arguments: 1,406 `romaji` cases gated nothing at all about the single most
important decision in the port, because none of them was long enough to reach the
code path where it matters.

## The Rust side's audit is partial: 9/17 (`rust_mutation_audit.py`)

`.venv/bin/python -u rust/recording/rust_mutation_audit.py` mutates
`rust/align-rs/src/port.rs` and re-runs `check_rust.py align` for each edit. On the
first honest run it caught 9 of 18; one of the 18 was a no-op, so the effective
score is **9/17**. ADR-020 records the decision not to describe the `align` gate as
complete until it is 17/17.

The eight survivors, and what each needs to be caught:

| Mutation | The case that would catch it |
| --- | --- |
| `SUB` 10 → 11 | Two matched lyric/ASR tokens whose best path changes when a substitution costs more than one gap |
| `GAP` 12 → 10 | A sheet where skipping one word beats substituting it — a dropped ASR token between two matches |
| `cells <= MAX_DP_CELLS` → `<` | A sheet whose `len(words) * len(lyrics)` is inside a hair of `12_000_000` |
| densest cluster loses to the first | Two clusters with equal key length, where the later one has better confidence |
| borrowed words never released | Two lyric lines where the second line's words begin before the first line's last word ends |
| emptied sheet still reads the audio | Impossible as recorded: `align(0, [])` returns the same empty `Alignment` either way, so only a panic-catching case distinguishes them |
| difflib strict tie-break → non-strict | A `SequenceMatcher` input with two equally long but differently placed matches |
| block path drops its `sort_unstable` | A `_map_with_blocks` input whose blocks arrive out of order |

Two things to keep in mind when adding these:

* The gate is `check_rust.py align`, which runs the **adapter** cases. A new case
  must be written by hand in `make_inputs.py` if it needs real `Word` objects —
  `record` writes them as `{"$repr": "Word"}` and the adapter rejects that.
* A mutation can **hang** rather than fail. `release_borrowed_words` spins forever
  if its `changed` flag is set without the body changing, which is what happened
  here at 99.9% CPU for 25 minutes. The audit now times the gate out at 180 s and
  reports a hang as caught; keep that timeout.
