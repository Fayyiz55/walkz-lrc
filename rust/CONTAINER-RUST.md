# Containerising the Rust stack

`Containerfile` at the repo root builds the Python app and stays untouched. This is a
second image, `Containerfile.rust`: the Rust binary plus the one Python piece it still
needs — the ML sidecar, which owns Demucs and faster-whisper (ADR-001). Every HTTP
route and every CLI mode is the Rust binary itself; nothing proxies to Python. Save the
block below at the repo root.

Two stages: `rust:1-bookworm` compiles, `python:3.12-slim-bookworm` runs. `/app` is
fixed in both because the binary bakes its build-time repo path into itself
(`CARGO_MANIFEST_DIR + "/../.."`, in `rust/app/src/original.rs` and
`rust/sidecar-client/src/client.rs`) and will not run from anywhere else.
```dockerfile
# Built for CPU by default. For a GPU machine, swap the CPU index line for a CUDA
# torch wheel from https://download.pytorch.org/whl/cu124 and drop the CPU-only
# index argument. The GPU variant is a separate build with its own tag.
FROM rust:1-bookworm AS build

WORKDIR /app
# pyo3 is here for abi3 extension modules; this binary is not one, so no interpreter.
ENV PYO3_NO_PYTHON=1

COPY rust/app/Cargo.toml rust/app/Cargo.lock rust/app/
COPY rust/app/src rust/app/src
COPY rust/audio-rs rust/audio-rs
COPY rust/align-rs rust/align-rs
COPY rust/jobs-rs rust/jobs-rs
COPY rust/lines-rs rust/lines-rs
COPY rust/lrc-rs rust/lrc-rs
COPY rust/lyrics-rs rust/lyrics-rs
COPY rust/script-rs rust/script-rs
COPY rust/sidecar-client rust/sidecar-client
RUN cargo build --release --manifest-path rust/app/Cargo.toml

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    STT2LRC_WORK=/work \
    HF_HOME=/models \
    TORCH_HOME=/models \
    STT2LRC_SIDECAR_PYTHON=/app/.venv/bin/python \
    PORT=8000

# ffmpeg decodes every container in the library (ALAC in MP4, DSD, WavPack);
# Demucs and faster-whisper need it too.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The venv is the sidecar's interpreter and nothing else: the Rust binary spawns
# `python -m stt2lrc_sidecar` with it (STT2LRC_SIDECAR_PYTHON), and no request ever
# reaches Python. torch first from the CPU index as the existing Containerfile does, so
# nvidia-* and triton are never pulled in. requirements.txt carries the same pins as
# rust/sidecar/pyproject.toml: demucs==4.1.0, faster-whisper==1.2.1, av==18.1.0,
# numpy==2.5.4, fugashi==1.5.2, unidic-lite==1.0.8.
COPY rust/sidecar/requirements.txt /tmp/sidecar-requirements.txt
# No fastapi/uvicorn/python-multipart: those were for the proxy's Python app, which
# the binary no longer starts. The sidecar is a JSON-Lines child process.
RUN python -m venv /app/.venv \
 && /app/.venv/bin/pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0" \
 && /app/.venv/bin/pip install --no-cache-dir -r /tmp/sidecar-requirements.txt

COPY --from=build /app/rust/app/target/release/stt2lrc /usr/local/bin/stt2lrc

# Started as `python -m stt2lrc_sidecar` with cwd here, so the package must sit at
# rust/sidecar/stt2lrc_sidecar. The package alone: not the host's .venv.
COPY rust/sidecar/stt2lrc_sidecar rust/sidecar/stt2lrc_sidecar
# Not a dependency, but the sidecar's cwd resolves through it: client.rs builds
# /app/rust/sidecar-client/../.. and the kernel must traverse that path. Without this
# dir the sidecar fails to spawn with "No such file or directory" — found by running it.
RUN mkdir -p rust/sidecar-client

# `src/` is not needed: the Rust binary serves `web/index.html` itself and imports no
# Python. `web/` is the page the `/` route reads from disk.
COPY web ./web

EXPOSE 8000
VOLUME ["/work", "/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

# PORT is set, so this is the server half rather than the CLI (ADR-018).
CMD ["stt2lrc"]
```

## Build and run (Podman)

```sh
podman build -f Containerfile.rust --format docker -t stt2lrc-rust .
podman run --rm -p 8000:8000 -v ./work:/work -v ./models:/models stt2lrc-rust
```

Build from the repo root: the context supplies `rust/`, `src/` and `web/`. There is no
`.containerignore`, so Podman tars the whole context — including the dev `.venv`
(7.6 GB) and every `rust/*/target`. `--format docker` is not decoration: Podman
defaults to OCI, which silently drops `HEALTHCHECK` (confirmed with `podman inspect`).

`PORT` doubles as the CLI switch (ADR-018), so `podman run ... stt2lrc --romaji x.lrc`
starts a second server and panics `AddrInUse`. A one-off CLI run needs
`--unsetenv PORT`:

```sh
podman run --rm -v ./work:/work --unsetenv PORT -v ./samples:/in stt2lrc-rust \
    stt2lrc /in/song.m4a -o /work/song.lrc
```

## Why CPU by default

The existing `Containerfile`'s header says it and the reasoning is unchanged: build for
CPU, and swap the one torch line for a `cu124` wheel on a GPU machine. It matters more
here because one venv serves both the sidecar and the Python app, so a CUDA torch drags
`nvidia-*` and `triton` into an image that is otherwise small on purpose. The GPU image
is a separate build with its own tag; torch picks its device at import.

## Verification status

**Built and run on this machine, but against a snapshot of the tree — not the live
checkout**, which another session was editing at the time. Two real bugs were found and
are fixed above: the missing `/app/rust/sidecar-client` directory, and the `PORT`
behaviour. Before those fixes the image served but the CLI failed.

Observed: both stages build; the image is 2.28 GB with CPU torch (`2.6.0+cpu`,
`cuda.is_available()` false), of which `/app/.venv` is 1.7 GB; `GET /api/health` returns
`{"ok":true,"queue":0}` and `GET /` returns 200 with the UI; a `--romaji` run in the
container reproduces the recorded output byte for byte.

Not established: nothing ran on a GPU and no song was transcribed end to end.

**Superseded by the lift.** The paragraph above described the state before every route
was native. As of the `api` port the HTTP gate replays 284/284 at 0% fallback and the
binary no longer spawns the Python app, so `src/` and the FastAPI/uvicorn packages are
gone from the image above. /app/.venv stays, because the sidecar needs it — that is the
only reason the image is not smaller still. Sizes are this machine's, not a promise.
