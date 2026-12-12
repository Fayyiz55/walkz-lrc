# `sidecar-client`

The Rust half of the pipe to `rust/sidecar`. Spawns the Python child, waits for
its handshake, keeps it warm, serialises requests, and turns its JSON Lines into
typed Rust replies.

`rust/sidecar` is the other half: it owns the three GPU ops (`separate`,
`detect_language`, `transcribe`) and, since ADR-019, the five text ops
(`romaji`, `romaji_split`, `romaji_fill`, `similarity`, `needs_romaji`). The
protocol is specified in `rust/research/sidecar-protocol.md` §5–§6.

## Use

```rust
use sidecar_client::Sidecar;

let sidecar = Sidecar::with_defaults();   // spawns nothing yet
let romaji = sidecar.romaji("君のことが好きだ")?;
```

The handle is `Send + Sync` and clones share one child. It spawns on first use,
not at construction: romaji and read-only views never touch the GPU, and a live
child keeps ~5 GB of weights resident. Call `stop()` to release it.

The GPU ops are the long ones:

```rust
let stem = sidecar.separate(&wav, &workdir, None)?;        // None: the sidecar's seed
let vote = sidecar.detect_language(&stem.stem.into(), "Systran/faster-whisper-large-v3")?;
let words = sidecar.transcribe(&stem.stem.into(), None, "Systran/faster-whisper-large-v3", true)?;
```

`seed` is `Option<Option<i64>>` on purpose: `None` uses the sidecar's own default
(0, ADR-013), and `Some(None)` asks for the old unseeded behaviour, which exists
only for a side-by-side comparison.

## Errors

`SidecarError::to_port_string()` gives the port's `TypeName: message` form, so a
failure crosses into the app the way every other error does:

| Variant | Becomes |
| --- | --- |
| `Remote { kind, message }` | `"{kind}: {message}"` — the child's own Python type, e.g. `SeparationError` |
| `Died` | `SidecarDied: …` |
| `Unavailable` | `SidecarUnavailable: …` |
| `Timeout` | `SidecarTimeout: …` |
| `Protocol` | `SidecarProtocol: …` |

Only `Remote` is the child's own answer. The rest mean the pipe is gone, and a
caller must not retry blindly: a wedged GPU call may already have written a stem,
so a retry doubles VRAM.

## The rules this enforces

* **One request in flight.** The mutex is part of the protocol, not tidiness:
  `separate` writes a fixed `vocals.wav` into its workdir, so two concurrent
  calls would corrupt each other's stem.
* **Silence is death.** The child heartbeats every 15 s *during* inference, so 45 s
  with no line at all means a wedged process. The per-op timeout (300–900 s) is a
  separate, longer backstop.
* **Kill the group, not the process.** Demucs shells out to ffmpeg, which is a
  grandchild holding the audio file open. The child is spawned with
  `process_group(0)` and killed with `killpg`.
* **Respawns are capped.** Three spawns in 120 s means a retry will not help, and
  each attempt loads several gigabytes of weights.
* **Events are skipped, not parsed as replies.** Only a line carrying `id` is an
  answer.

## Tests

```bash
cargo test                       # 19: framing, failure modes, the real child
```

`tests/client.rs` runs `tests/fake_sidecar.py`, which speaks the protocol and takes
its behaviour from `SCENARIO` (set per child, so the tests run in parallel). It
covers the handshake, heartbeats outliving the liveness window, silence, a child
dying mid-request, remote error types, protocol breakage, the respawn cap and the
missing interpreter.

`tests/real.rs` runs the actual venv, and **skips** when `rust/sidecar/.venv` is
not built. It proves the crossing: the handshake is readable, `romaji` returns the
same string `src/stt2lrc/romaji.py` does, `needs_romaji` answers, and a stopped
child is replaced on the next call. It does not call the GPU ops — those cost
3–17 s each and `rust/sidecar/tests/test_parity.py` already compares them against
the dev venv byte for byte.

## Building the child

The install instructions live in `rust/sidecar/requirements.txt` (CUDA) and
`rust/sidecar/requirements-cpu.txt` (CPU and Apple silicon), whose headers carry
the torch index each one pairs with. In short, with `uv`:

```bash
cd rust/sidecar
uv venv --python 3.12 .venv
# CUDA card:
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt
# no card, or Apple silicon:
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-cpu.txt
```

`python3 -m venv` does not work on this machine (no `ensurepip`). If the venv lives
somewhere else, set `STT2LRC_SIDECAR_PYTHON` or pass a `Config`.
