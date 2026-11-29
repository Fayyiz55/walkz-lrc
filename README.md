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

## Use

```bash
rust/app/target/release/stt2lrc song.m4a                  # transcribe
rust/app/target/release/stt2lrc song.m4a --lyrics w.txt   # time a lyric file
rust/app/target/release/stt2lrc --romaji words.lrc        # add romaji
PORT=8000 rust/app/target/release/stt2lrc                 # the web UI
```

`PORT` is what selects the server half. Working directory matters: the binary
resolves `python/web/index.html` and the sidecar from the checkout, so run it
from the repository root.

Deployment units are `rust/stt2lrc-host.service` (host, CUDA) and
`rust/stt2lrc.container` (Podman quadlet, CPU). Read `rust/CONTAINER-RUST.md`
before installing either. `sh rust/cutover.sh --yes` prints the cutover steps.

## Tests

The gates are the reason this port can be trusted; they are also, for the most
part, Python-shaped, which is what `python/` is still here for.

| Gate | Command |
| --- | --- |
| CLI, 253 recorded cases | `./rust/app-cases/replay.sh --build rust/app/target/release/stt2lrc` |
| HTTP, 289 recorded cases | the same replay, HTTP half |
| Unit recordings, 4,866 cases | `./rust/recording/replay.sh` |
| Recording teeth, 11/11 | `python/.venv/bin/python rust/recording/mutation_audit.py` |
| Port teeth, 16/16 | `python/.venv/bin/python -u rust/recording/rust_mutation_audit.py` |
| Sidecar | `cd rust/sidecar && PYTHONPATH=. .venv/bin/python -m pytest tests -q` |
| App unit tests | `cd rust/app && cargo test` |

`rust/HANDOFF.md` carries the measured state, the traps that cost time, and
`rust/MAP.md` the plan and every ADR.

## License

MIT — see `LICENSE`.
