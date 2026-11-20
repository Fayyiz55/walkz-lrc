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
