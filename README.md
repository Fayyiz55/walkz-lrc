# walkz-lrc

One audio file in, one `.lrc` out — Japanese lines with their romaji on the same
timestamp, English lines written once and never romanised.

This repository is the **Rust** implementation: one binary that owns the CLI, the
HTTP API and the whole text pipeline. Demucs and faster-whisper stay in a small
Python sidecar, because there is no maintained Rust crate that does either job.
The binary starts no interpreter; the sidecar is a child process reached over
JSON-over-stdio.

`python/` holds the original pure-Python app, frozen. It is the reference the
port's gates are recorded against, so the two trees are compared rather than
kept in sync. Its own README is `python/README.md`.

## Build

```bash
sudo apt install -y ffmpeg            # decodes ALAC, DSD and WavPack
cargo build --release --manifest-path rust/app/Cargo.toml
```

The CUDA venv for the sidecar is a hand install, and the GPU wheel has to come
from the CUDA index:

```bash
python3.12 -m venv rust/sidecar/.venv
rust/sidecar/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
rust/sidecar/.venv/bin/pip install -r rust/sidecar/requirements.txt
```

On a machine with no NVIDIA card, use the CPU wheel and the CPU pins instead. The
first install is what selects the build, so do not skip it:

```bash
python3.12 -m venv rust/sidecar/.venv
rust/sidecar/.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
rust/sidecar/.venv/bin/pip install -r rust/sidecar/requirements-cpu.txt
```

That venv also works on Apple silicon, where PyPI's default torch already carries
Metal. The separator will use it (`mps`); Whisper will not, because CTranslate2 has
no Metal backend, so the ASR runs on CPU there (ADR-058).

## Use

```bash
rust/app/target/release/stt2lrc song.m4a                  # transcribe
rust/app/target/release/stt2lrc song.m4a --lyrics w.txt   # time a lyric file
rust/app/target/release/stt2lrc --romaji words.lrc        # add romaji
rust/app/target/release/stt2lrc setup                     # detect, recommend, store
PORT=8000 rust/app/target/release/stt2lrc                 # the web UI
```

Both new flags exist for a machine without a card:

```bash
stt2lrc song.m4a --model small        # fast mode: smaller model, rougher lines
stt2lrc song.m4a --no-separate        # skip Demucs and transcribe the mix
```

`small` is not a dramatic speedup — measured on the 237 s reference song it is 166 s
against `large-v3`'s 193 s with all cores, and it recovers a quarter more lines.
`medium` measured *twice* as slow as `large-v3` on CPU, so `setup` never recommends it
(ADR-062 has the table). Those are CPU numbers, and they invert on a card: the
checkpoint has far more arithmetic to do there, so a smaller one wins by more.

Precision is chosen, never asked for: `float16` when the checkpoint fits the free
VRAM minus a 0.5 GB reserve, else `int8_float16`; CPU is always `int8`. On the RTX
3070 that means `large-v3` at 3.79 GB and its `int8` fallback at 1.91 GB, which is
what puts the best checkpoint on a 4 GB card (ADR-063).

`stt2lrc setup` prints the hardware it saw, the table it recommends from, and writes
the choice to `$XDG_CONFIG_HOME/stt2lrc/config.toml`. It never picks silently: `--model`
and `$STT2LRC_MODEL` both override the file, in that order (ADR-062).

The web page's **Settings** panel changes that file too. The checkpoint belongs to the
machine, not to one song, so the page does not keep its own copy.

The web page asks before the first song. With no `--model`, no `STT2LRC_MODEL` and no
`config.toml`, the Model line says `not chosen`, and a transcribe or align upload
answers `409 choose a local model in Settings first` before anything is decoded. The
page opens Settings on that answer. The CLI keeps `large-v3` as its documented
default, and `stt2lrc setup` writes a choice, so neither one is asked.

The sidecar is cold when nothing runs. Reading the Settings panel, opening the page
and starting the server answer from a one-shot probe (NVML and CTranslate2) that
prints the same facts in about 0.3 s and exits; none of them imports torch or holds
a CUDA context. A real job starts the sidecar, and it exits 60 s after the last
request, so back-to-back songs stay warm and an idle machine costs no GPU memory.

The panel shows one row for each checkpoint. A row gives the measured cost, the
precision that this machine will ask for, and a fit mark. The fit mark compares the
free VRAM with the cost plus a 0.5 GB reserve. The free figure is NVML's reading
minus the 1.15 GB the CUDA context takes at load, because NVML sees a card with no
context on it. If a checkpoint is too large, the row says `too large` and its button
is disabled. The panel does not hide the row.

A switch stops the sidecar. The sidecar keeps a checkpoint in memory and never
releases it, so the next song loads the checkpoint again in ~6 s. While a job is
queued or runs, the server refuses a switch with a 409 and the job is not stopped.

The theme control is also in the panel. The theme stays in `localStorage` and never
goes to the server.

`PORT` is what selects the server half. Working directory matters: the binary
resolves `python/web/index.html` and the sidecar from the checkout, so run it
from the repository root.

Deployment units are `rust/stt2lrc-host.service` (host, CUDA) and
`rust/stt2lrc.container` (Podman quadlet, CPU). Read `rust/CONTAINER-RUST.md`
before installing either. `sh rust/cutover.sh --yes` prints the cutover steps.

For a server with Docker or Podman, `sh deploy/install.sh` builds the image and
serves it on loopback; `DEPLOY.md` has the compose form, the GHCR pull one-liner
and the model-cache step.

## Tests

The gates are the reason this port can be trusted; they are also, for the most
part, Python-shaped, which is what `python/` is still here for.

| Gate | Command |
| --- | --- |
| CLI, 253 recorded cases | `./rust/app-cases/replay.sh --build rust/app/target/release/stt2lrc` |
| HTTP, 295 recorded cases | the same replay, HTTP half |
| Unit recordings, 4,883 cases | `./rust/recording/replay.sh` |
| Recording teeth, 11/11 | `python/.venv/bin/python rust/recording/mutation_audit.py` |
| Port teeth, 16/16 | `python/.venv/bin/python -u rust/recording/rust_mutation_audit.py` |
| Sidecar | `cd rust/sidecar && PYTHONPATH=. .venv/bin/python -m pytest tests -q` |
| App unit tests | `cd rust/app && cargo test` |

`rust/HANDOFF.md` carries the measured state, the traps that cost time, and
`rust/MAP.md` the plan and every ADR.

## License

MIT — see `LICENSE`.
