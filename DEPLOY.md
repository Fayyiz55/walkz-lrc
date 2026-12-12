# Deploying stt2lrc on a server

The container is the server install: one image carries the Rust binary, the
Python sidecar, ffmpeg and the page. There is no `cargo install`; the crate is
not published and the binary is not self-contained (ADR-066).

Two tags are built from `Containerfile.rust`:

| Tag | torch wheel | Use |
| --- | --- | --- |
| `:cpu` | `whl/cpu` | any server; 7–10x slower than CUDA |
| `:cuda` | `whl/cu124` | a host with NVIDIA + `nvidia-container-toolkit` |

## One command

```sh
sh deploy/install.sh                 # Podman if present, else Docker
ENGINE=docker sh deploy/install.sh
sh deploy/install.sh --cuda          # CUDA image + GPU device
sh deploy/install.sh --build         # rebuild even when the image looks current
```

It builds the image if it is missing or older than the files it is built from
(so a `git pull` followed by a plain run picks up a new page), starts the
container on `127.0.0.1:${PORT:-8000}`, waits for `/api/health`, and prints the
URL. It replaces an existing container named `stt2lrc`; it refuses a port that is
already serving, so it will not shadow `stt2lrc-host.service`.

Run it as yourself if you are in the `docker` group, or with `sudo`. With
`sudo`, it looks for the cache in the calling user's home; set
`HF_CACHE=/path/to/cache` if the cache is somewhere else.

## Compose (both engines)

```sh
docker compose up -d --build         # or: podman compose up -d --build
docker compose down
```

The port, image, model and cache path are `${PORT}`, `${IMAGE}`,
`${STT2LRC_MODEL}` and `${HF_CACHE}`. The default bind is loopback only.

## Pull from GHCR

`.github/workflows/image.yml` publishes both tags on a `v*` tag or from the
Actions tab, so the image a `pull` gets is the page at that tag. The package is
public, so no login is needed:

```sh
docker run -d --name stt2lrc --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/models:ro" \
  -v stt2lrc-work:/work \
  -e STT2LRC_MODEL=large-v3 \
  ghcr.io/fayyiz55/walkz-lrc:cpu
```

Use `podman run` with the same flags. For `:cuda`, add `--gpus all` (Docker) or
`--device nvidia.com/gpu=all` (Podman, CDI). If the package is made private,
run `echo TOKEN | docker login ghcr.io -u Fayyiz55 --password-stdin` first.

## Models are never downloaded by the install

The sidecar runs offline (ADR-023) and the installer mounts
`${HF_CACHE:-$HOME/.cache/huggingface}` read-only at `/models`. The server needs
a warm cache. Two ways to get one:

- Copy a warm `~/.cache/huggingface` from another machine. The layout is HF's own.
- Fetch once, explicitly, with the CPU image:

```sh
docker run --rm --entrypoint /app/.venv/bin/python \
  -v "$HOME/.cache/huggingface:/models" stt2lrc:cpu -c \
  "from faster_whisper.utils import download_model; download_model('large-v3'); from demucs.pretrained import get_model; get_model('htdemucs')"
```

Change `large-v3` to `small` or `medium` to match `STT2LRC_MODEL`. The script
warns, but does not fail, when the chosen checkpoint is absent.

On a Fedora or RHEL host with SELinux enforcing, add `:z` to the cache mount
(`-v "$HOME/.cache/huggingface:/models:ro,z"`, and the same in the compose
volume line). Without it the container cannot read the weights, and the first
job fails with `LocalEntryNotFoundError` that looks like a missing download.

## Access

The app has **no login**. The default is loopback, and the script prints the
tunnel:

```sh
ssh -L 8000:127.0.0.1:8000 user@server
# then browse http://127.0.0.1:8000
```

Do not publish `0.0.0.0:8000` without a proxy that adds TLS and auth; uploads are
capped at 80 MB and there is no rate limit.

## Keep it running

- Docker: `--restart unless-stopped` (the compose file already sets it).
- Podman: `--restart` handles crashes, but on boot use the quadlet in
  `rust/stt2lrc.container`; that is the tested service path on this machine.
- The host unit (`rust/stt2lrc-host.service`) is the CUDA bare-metal path and
  must not run at the same time on the same port.

## Limits

- The images are `linux/amd64`. Apple silicon is not tested.
- The CUDA tag is built and syntax-checked but not run here: this machine cannot
  pass the GPU into a container (ADR-030).
- A 4-minute song takes about 6 minutes on the CPU image and under 1 minute on
  the GPU host.
