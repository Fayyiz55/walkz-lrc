# Containerising the Rust stack

`python/Containerfile` builds the Python app and stays untouched. This is the
second image: `Containerfile.rust` at the repo root, which is the Rust binary plus the one
Python piece it still needs — the ML sidecar, which owns Demucs and faster-whisper
(ADR-001). Every HTTP route and every CLI mode is the Rust binary itself; nothing proxies
to Python (ADR-021).

For a server with Docker or Podman, `DEPLOY.md` and `sh deploy/install.sh` are the
portable path. The quadlet below is this machine's service unit.

Two stages: `rust:1-bookworm` compiles, `python:3.12-slim-bookworm` runs. `/app` is fixed
in both because the crates bake their build-time repo path into themselves
(`CARGO_MANIFEST_DIR + "/../.."`, in `rust/sidecar-client/src/client.rs` and the `web/`
lookup in `rust/app/src/units/api.rs`) and will not find the sidecar or the page from
anywhere else.

The file is at the repo root, not here, because Podman needs it beside the context it
builds. `.dockerignore` is beside it and is not optional: Podman ignores `.gitignore`,
and without it the context is ~15 GB — the dev `.venv` alone is 7.6 GB and the nine
`rust/*/target` directories are another 7 GB. Both directions were checked rather than
assumed: `COPY .venv/pyvenv.cfg` fails with `1 filtered out using .dockerignore`, and
every path the Containerfile does need (`rust/*/Cargo.toml`, `rust/sidecar/*`, `web/`)
copies normally.

## Build and run (Podman)

```sh
podman build -f Containerfile.rust --format docker -t stt2lrc-rust .
podman run --rm -p 8000:8000 -v ./work:/work -v ./models:/models stt2lrc-rust
```

`--format docker` is not decoration: Podman defaults to OCI, which silently drops
`HEALTHCHECK`. Verified with `podman image inspect`: the built image carries
`CMD-SHELL python -c "...urlopen('http://127.0.0.1:8000/api/health')" || exit 1`.

### Running it as a service: the quadlet

The container is the canonical way this app runs (ADR-026). The unit is kept in the
repo as `rust/stt2lrc.container` and installed to:

`~/.config/containers/systemd/stt2lrc.container`

```sh
cp rust/stt2lrc.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start stt2lrc.service     # start now
systemctl --user status stt2lrc.service    # is it up
podman logs -f stt2lrc                     # its output
systemctl --user stop stt2lrc.service      # stop
```

The installed copy is the one that runs, so edit the repo file and re-copy rather than
editing `~/.config/…` in place — otherwise the next copy silently reverts your change.
The file hardcodes this checkout's path (`/home/faiz/project/stt-to-lrc/work`) and this
user's model cache, which is why it is a template to install rather than something the
repo can activate by itself.

It is in `default.target` from the moment the quadlet exists, so it starts on boot and
restarts on failure. Do **not** try `systemctl --user enable`: the generator owns the
unit, and enable fails with "transient or generated". That failure is not a problem to
fix — the unit is already wanted by `default.target`, which is what enable would do.
Lingering is on for this user, so it runs with no login session.

Two things in it are deliberate:

* `PublishPort=127.0.0.1:8000:8000` — loopback on the host. The binary inside binds
  `0.0.0.0` (the image sets `STT2LRC_HOST`) so that publishing works at all, but nothing
  off this machine can reach it. See ADR-025.
* `Volume=~/.cache/huggingface:/models:ro` — read-only. `HF_HUB_OFFLINE=1` means the
  sidecar only reads it, and this keeps a bad write from corrupting 3 GB of weights.

`./models` is not used here. The bare-metal setup reads the Hugging Face cache, and
mounting that same directory keeps one warm copy of the weights for both paths instead
of a second 3 GB.

The image has no `USER` line, so the process is container root — but Podman is rootless
here and maps that to uid 1000, so the directories it creates in the mounted `work/`
come out owned by `faiz` and stay usable by the bare-metal binary. Checked rather than
assumed: `podman exec stt2lrc id` says `uid=0(root)`, and `ls -ln work/uploads` shows
`1000 1000`. Adding `--userns=keep-id` or a `User=` line would change that mapping and
is not needed.

**Rebuild after any code change**: the unit runs the image, not the checkout, so
`podman build` is the step that ships a fix. Then
`systemctl --user restart stt2lrc.service`.

`PORT` doubles as the CLI switch (ADR-018), so `podman run ... stt2lrc --romaji x.lrc`
starts a server and panics `AddrInUse`. A one-off CLI run needs the variable *unset*, not
empty — `PORT=` still counts as set and the binary still serves:

```sh
podman run --rm -v ./work:/work --unsetenv PORT -v ./samples:/in stt2lrc-rust \
    stt2lrc /in/song.m4a -o /work/song.lrc
```

Inside a running container the same thing is `env -u PORT stt2lrc ...`; `podman exec -e
PORT=` does not work.

## What the image contains

* `/usr/local/bin/stt2lrc` — the release binary, built in the first stage. `ldd` lists
  libc, libm, libgcc and the loader; no libpython.
* `/app/.venv` — the sidecar's interpreter, and nothing else. torch from the CPU index,
  then `rust/sidecar/requirements-cpu.txt` (the same pins as `requirements.txt`, for
  the CPU wheel this image installs). No fastapi, uvicorn, pydantic or
  python-multipart: those were the proxy's Python app, which the binary no longer starts.
* `/app/rust/sidecar/stt2lrc_sidecar` — the package the binary spawns with
  `python -m stt2lrc_sidecar`, cwd `rust/sidecar`.
* `/app/rust/sidecar-client` — an empty directory. The binary bakes
  `/app/rust/sidecar-client/../..` in at build time and the kernel has to traverse that
  path to reach the sidecar's cwd. Without it the spawn fails with
  `No such file or directory`. Found by running it.
* `/app/web/index.html` — the page the `/` route reads from disk. `src/` is not copied:
  the binary serves the page itself and imports no Python.

## First run needs the models, and the sidecar will not fetch them

The sidecar sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing torch
(`rust/sidecar/stt2lrc_sidecar/protocol.py:configure_libraries`), because both weight sets
are expected to be cached and offline loads skip the Hub round trip. That is right for a
warm machine and it is a trap on a **fresh `/models` volume**: the first song fails with

```
error: LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder for
the specified revision on the local disk and outgoing traffic has been disabled.
```

and nothing in that message mentions the mount. Two ways to get the weights in:

* **Fetch once, explicitly.** Run a job with the offline switch turned off, which is how
  this image was verified end to end:

  ```sh
  podman run --rm -v ./work:/work -v ./models:/models --unsetenv PORT \
      -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 stt2lrc-rust \
      stt2lrc /in/song.m4a -o /work/song.lrc
  ```

  That populates `./models` with `Systran/faster-whisper-large-v3` (~3.0 GB) and Demucs'
  `htdemucs` checkpoint. Subsequent runs work with the defaults.
* **Seed `./models` from a warm machine.** The layout is HF's own (`/models/hub/...`), so
  copying the directory is enough. ADR-008: the same directory works for the Python app
  and the Rust one.

`/models` is a volume for this reason — a rebuild must not re-download 3 GB — but a volume
is not the same as populated. Mount it, and populate it once.

If you use the quadlet, this section does not apply: it mounts the host's Hugging Face
cache, which on this machine is already warm (`~/.cache/huggingface/hub`, 3.0 GB), and
mounts it read-only. The trap is real for a `podman run` with a fresh `./models` volume.


The existing `Containerfile`'s header says it and the reasoning is unchanged: build for
CPU, and swap the one torch line for a `cu124` wheel on a GPU machine. The GPU image is a
separate build with its own tag; torch picks its device at import.

## Verification status

**Built and run end to end on this machine**, against the live checkout with the port
complete (not a snapshot).

Observed:

* Both stages build; the image is **2.24 GB** (`podman images`), CPU torch `2.6.0+cpu`.
* `podman run` reaches `Up (healthy)` — the `HEALTHCHECK` itself ran and passed.
* `GET /api/health` → `{"ok":true,"queue":0}`; `GET /` → 200, `text/html; charset=utf-8`,
  113,313 bytes.
* A `--romaji` run inside the container reproduces the recorded
  `rust/app-cases/romaji-missing-twins.out/out.lrc` **byte for byte** (md5
  `eb6ec4aa04f7cc1d30d9849be77e4906`).
* The sidecar spawns and works in the container: a full `samples/m2-ja` song runs Demucs
  at 300% CPU on the four threads `OMP_NUM_THREADS=4` asks for, downloads the 3.0 GB
  whisper weights, and finishes with `92 lines -> /tmp/song.lrc`, exit 0. The `.lrc` is
  UTF-8, `[mm:ss.xx]`, and has no trailing newline — the format contract, checked on
  the bytes (`tail -c 20 | od -c`) rather than by eye.
* On a fresh `/models` volume the first job fails with `LocalEntryNotFoundError` because
  the sidecar forces offline mode — see the section above. That is expected behaviour of
  a warm-machine design meeting a cold volume, not an image defect, but it is not
  self-explanatory from the error.

Not established: no run on a GPU. The image is CPU by construction and the GPU variant
is a different build with a different torch wheel.

The published `:cpu` tag was pulled from GHCR on 2026-12-11 and started with the
command in `DEPLOY.md`: `/api/health` → `{"ok":true,"queue":0}`, `GET /` → 200,
157,534 bytes, and `/app/.venv` imports `torch 2.6.0+cpu`, `demucs 4.1.0`,
`faster-whisper 1.2.1`. The `:cuda` tag builds on the runner but is still not
run anywhere.

Sizes are this machine's, not a promise.

## CPU image on this GPU machine: the measured cost

The image ships `torch==2.6.0+cpu`. This machine has a CUDA GPU and the bare-metal
binary uses it, so running the container trades speed and device-stable output for
deployability. Measured on `samples/m2-ja`, one 236.8 s song, cold stem each time:

| Run | Device | Wall time |
| --- | --- | --- |
| bare-metal binary | CUDA | **50.4 s** |
| container, same image | CPU (4 threads) | **370.0 s** |
| container, second run | CPU, *with a `podman build` running alongside* | 449.0 s |

**7.3x slower** on a clean machine, so a 4-minute song goes from under a minute to
about six. The third row is not a second speed measurement — it was taken while the
image rebuilt, and is listed only because that run is the one that proves the next
point.

The output is also not byte-identical across devices: 88 of 91 lines differ, mostly by
hundredths of a second (`[00:25.56]` vs `[00:25.54]`) and in where a line break falls.

An earlier version of this section said the spread "comes from Demucs", following
ADR-013. That is wrong, and the mistake is worth keeping visible. ADR-013 measured
whisper as stable on a fixed stem — on one device. This container's first run also
reused an **old** stem from the host cache, so the comparison mixed two variables.
Isolated properly — one stem file copied into both work directories, so no Demucs runs
at all — CPU and GPU still differ on the same 236.8 s stem: 50 changed lines, and 12 of
them differ in the text itself, not just the timing:

```
CPU: をのみ干す夢を見たただ        GPU: を飲み干す夢を見たただ
CPU: ご視聴                      GPU: ご視 / 聴
```

So whisper's own decode diverges across devices, on top of Demucs. ADR-027 has the
measurement. Neither is a defect in this image or a regression in the port: the same
whisper build runs on both sides, and `rust/app-cases` never runs the ML stages, so no
gate claims cross-device parity. The `.lrc` is still valid and still matches the format
contract; it is just not the file the GPU would have produced.

What the container *does* keep is run-to-run reproducibility on its own device, because
the sidecar seeds `random.seed(0)` (ADR-013). All four of these were run, not assumed:

| Same device, same stem | Result |
| --- | --- |
| container, two runs, fresh stem each | `42a0308c` twice |
| GPU binary, two runs, same seeded stem | `35286e22` twice |
| quadlet-served web job vs a separate `podman run` CLI | `1367fae1` twice |

The third row is the one that matters most: a job uploaded through the running service
produced the same bytes as a completely separate container process in a different work
directory. What is not reproducible is crossing between CPU and GPU — ADR-027.

Implication for ADR-026: the container is the right choice for a service that must
survive reboot, and the bare-metal binary remains the right choice when a long song
should finish quickly. Both share `work/`, and `work/cache` is keyed by the upload
digest, so a stem separated by one is reused by the other — which is also why a
container job after a GPU job of the same file is fast, and vice versa.
