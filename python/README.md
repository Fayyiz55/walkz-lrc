# stt2lrc

> **Frozen reference.** This is the original pure-Python app, kept as the
> contract the Rust port (`../rust/`) is recorded against. It still runs, but it
> is not developed further; the maintained implementation is the Rust binary in
> the parent directory. See ADR-011 in `../rust/DECISIONS.md`.

One audio file in, one `.lrc` out — in the exact shape the rest of the library uses:

```
[00:02.36]待ってわかってよ何でもないから
[00:02.36]matte wakatte yo nan de mo nai kara
[00:04.56]僕の歌を笑わないで
[00:04.56]boku no uta o warawanai de
```

Japanese lines are followed by their romaji on **the same timestamp**. Lines that are
already English are written once, never duplicated, and are never romanised.

Three modes, one engine:

- **Transcribe** — no lyrics yet. The song is transcribed and the lines are timed.
- **Time my lyrics** — you already have the words but no timing. Your text is kept
  character for character; only timestamps are added. A file that already contains
  Japanese-then-romaji pairs is read as pairs, not as twice the lines.
- **Add romaji** — the words are timed but have no romaji. Only the `.lrc` is needed:
  a romaji line is inserted under every Japanese line, timestamps untouched. Romaji
  already in the file is kept as written (**Replace romaji that is already there**
  rewrites it), English lines are left alone, and a second pass changes nothing.

All run through the web UI or the CLI. One file per job; batch is deliberately out of
scope.

## Output contract

Measured against the library, not chosen by taste: UTF-8, no BOM, LF line endings,
`[mm:ss.xx]`, no metadata tags — and **no trailing newline** (382 of the library's 400
`.lrc` files have none). `stt2lrc.lrc.compose` is the only place that writes a file.

## Install

ffmpeg has to be on `PATH`; it decodes ALAC-in-MP4, DSD and WavPack, which the audio
libraries mostly get wrong.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[asr,web]"
```

GPU runs (CUDA 12.x) need a matching torch wheel installed first:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Use

```bash
# transcribe
.venv/bin/stt2lrc song.m4a

# align a lyric file you already have
.venv/bin/stt2lrc song.m4a --lyrics words.txt -o words.lrc

# add romaji to a .lrc that already has timestamps (no song needed)
.venv/bin/stt2lrc --romaji words.lrc -o words-romaji.lrc

# the web UI
.venv/bin/uvicorn stt2lrc.api:app --port 8000
```

`--lang ja|en|auto` forces the language; `auto` is the default. `--stdout` prints the
`.lrc` instead of writing it.

The UI adds a player, an editable table, per-line nudging, merge/split/delete, and a
download. Amber timestamps mark lines that could not be located in the audio — the
aligner places them between their neighbours and says how many. The page is silent by
default: a time click only seeks, and **Sound: on** is the one control that unmutes.

The three tabs own separate results. Each keeps its own job, table, selection and
playhead, and the result block (player, tools, table, download) belongs to the panel
that is showing it, so a sheet timed under **Time my lyrics** never appears under
**Transcribe**. A job finishing in the background keeps polling into its own tab
instead of repainting the one on screen, and a pending edit is saved to the job it was
typed into even if you switch tabs before it goes out.

**Add romaji** has no song, so its result carries no player, no **Play selected**, no
**Sound** and no playhead tools — buttons that would have nothing behind them. Its job
finishes in well under a poll interval (no decode, no Demucs, no Whisper), and a file
with no timestamps, or no Japanese, is refused with a message pointing at the tab that
handles it.

The readings are the honest limit of this mode: `unidic-lite` reads a kanji one way and
the library may sing another, so expect to proofread — the measured rate is under
*Accuracy*.

The player streams `/api/jobs/<id>/audio`, not the file you uploaded. That matters for
library formats: the pipeline decodes ALAC, DSD and WavPack, but Chromium plays none of
them, so an uploaded ALAC `.m4a` used to leave the player frozen at `0:00 / 0:00` while
the lyrics were correct. The route probes the codec, transcodes only when the browser
cannot play it (128 kbps MP3) and passes MP3, AAC, FLAC, Opus, Vorbis and WAV straight
through.

## Container

`Containerfile` builds a CPU image for Podman:

```bash
podman build -t stt2lrc .
podman run --rm -p 8000:8000 -v ./work:/work -v ./models:/models stt2lrc
```

Mount `/models` so the ~1.5 GB of weights survive a rebuild.

## How it works

1. Decode to 44.1 kHz stereo WAV with ffmpeg, whatever the input container was.
2. Separate the vocal stem with Demucs `htdemucs`. Transcription on a full mix mostly
   hears the backing track.
3. Detect the language by voting over five 30 s windows spread across the sung part of
   the **vocal stem** — not the first 30 s of the song (J-pop intros are instrumental)
   and not one window picked for being loudest (one such window reads an obviously
   Japanese song as English). Below 80% confidence it falls back to `ja` and warns.
4. Transcribe with `large-v3`, word timestamps, no conditioning on previous text (song
   lyrics repeat, and conditioning makes the model loop). **No VAD**: Silero's speech
   filter deletes sung audio — on the reference song it kept 172 s of 237 s and left
   align mode refusing an exactly matching lyric file.
5. Build lines on pauses ≥350 ms and Japanese sentence enders; merge scraps; drop loops.
6. Emit. Romaji only for lines that contain kana or kanji.

Align mode replaces steps 5–6: it aligns on folded romaji with a monotonic character DP,
anchors on consecutive-match runs, interpolates the rest, and refuses a lyric file that
covers too little of the audio.

## Accuracy

On the reference song: median 210 ms, **72% of lines within ±300 ms**, worst line 3.15 s.
Text preserved 100% in align mode. Romaji reaches 81.8% token match against the library;
kanji readings are the weak spot and a corpus calibration table is the planned fix.

For **Add romaji** the interesting number is different: given the reference song's
Japanese lines with its romaji stripped, 43 of 64 twins come back exactly as the library
wrote them (67%). The misses are the known ones — `nandemonai` becomes `nan de mo nai`,
`波` reads `ha` instead of `nami`, `笑わないで` splits wrongly. It is a proofreading aid,
not a button that makes the work disappear.

What it does not do is damage: fed the library's own 128-line file, which already has
every twin, it returns the file **byte for byte** — no twin added, moved or rewritten.

## Tests

```bash
.venv/bin/python -m pytest
```

GPU stages are stubbed in the tests, so the suite runs anywhere. `tools/eval.py` scores
a result against a reference `.lrc` (timing error and text drift) and is what the
accuracy numbers above come from.
