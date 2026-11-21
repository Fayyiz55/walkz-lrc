"""The stdio protocol: JSON Lines in, JSON Lines out, and a guard on stdout.

The one rule that matters is that stdout is the wire. Every library in the GPU
stack *currently* writes its noise to stderr — tqdm (`tqdm/std.py:968-969`), the
Hugging Face warning, Demucs' `fatal` (`demucs/utils.py:88-91`) — but a single
future `print()` would inject a stray line and desynchronise the stream for the
rest of the process, and the failure would look like a protocol bug, not a stray
print.

So at startup, before torch is imported, stdout is duplicated to a private
descriptor, then fd 1 is pointed at stderr. The protocol writes to the duplicate.
Anything else in the process writes to fd 1 and lands on stderr, where it is
harmless noise. `sys.stdout` is rebound too, so Python-level `print()` follows.

The framing is one JSON object per line, UTF-8, `\\n`-terminated, with no embedded
newlines. `ensure_ascii=False` keeps the text as text; floats are written at
Python's shortest round-trip precision, never rounded, because the writer owns
the centisecond rounding and rounding earlier moves line starts (trap 17).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback

PROTOCOL = 1


def install_stdout_guard():
    """Send everything except the protocol to stderr. Call before importing torch.

    Returns the private descriptor the protocol writes to.
    """
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return protocol


def configure_libraries():
    """Silence the two libraries that phone home or draw bars before a model loads."""
    # The Hub prints "You are sending unauthenticated requests…" to stderr on every
    # `get_model`, and a progress bar is a stream of writes for no benefit here.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # Both weight sets are cached (3.09 GB + 84 MB), verified under
    # `HF_HUB_OFFLINE=1`; load drops from 3.26 s to 1.12 s and nothing phones home.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Writer:
    """Writes protocol lines to the private descriptor, one object per line.

    Thread-safe by its own lock, and that is load-bearing rather than tidy: the
    heartbeat fires from the reader thread while inference runs on a worker
    thread, so two threads write to one pipe. Without the lock, a heartbeat
    interleaving a reply mid-line produces a line that is neither, and Rust
    desynchronises on the next read.

    Keeping the lock *here* and not around the work is also deliberate: if the
    worker held a shared lock for the whole inference, the heartbeat would block
    on it and stop exactly when the app most needs to know the process is alive.
    """

    def __init__(self, stream) -> None:
        self.stream = stream
        self.lock = threading.Lock()

    def send(self, payload: dict) -> None:
        # `ensure_ascii=False` because the payload carries Japanese text, and a
        # `\uXXXX` escape round-trips but makes the wire unreadable by hand.
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if "\n" in line:  # pragma: no cover - json always escapes these
            raise ValueError("a protocol line may not contain a newline")
        with self.lock:
            self.stream.write(line + "\n")
            self.stream.flush()

    def event(self, name: str, **fields) -> None:
        self.send({"event": name, **fields})

    def reply(self, request_id, ok: bool, **fields) -> None:
        self.send({"id": request_id, "ok": ok, **fields})


def handle_line(line: str, ops: dict, writer: Writer) -> None:
    """Dispatch one request line and write the reply. Never raises: a bad line gets an error reply."""
    writer.send(reply_for(line, ops))


def reply_for(line: str, ops: dict) -> dict:
    """Turn one request line into the reply object, without writing it.

    Split out from `handle_line` because the daemon must clear its `busy` flag
    *before* the reply reaches the pipe. A client reads the reply and sends the
    next request immediately; if `busy` were still set at that moment, the next
    request would be refused as `Busy` even though nothing was running. That is a
    race the client cannot avoid, so the ordering is fixed here instead.
    """
    request_id = None
    try:
        request = json.loads(line)
        if not isinstance(request, dict):
            raise ValueError("a request must be a JSON object")
        request_id = request.get("id")
        if request_id is None:
            raise ValueError("a request must carry an integer id")
        op = request.get("op")
        function = ops.get(op)
        if function is None:
            return {
                "id": request_id,
                "ok": False,
                "error": {"type": "BadRequest", "message": f"unknown op {op!r}"},
            }
        args = request.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError("`args` must be an object")
        return {"id": request_id, "ok": True, "result": function(args)}
    except Exception as error:  # noqa: BLE001 - the wire must answer every line
        # The type name is part of the contract: Rust maps it back to its own
        # error enum, and `SeparationError` must stay distinguishable from a bug.
        # The traceback goes to stderr: it is the only way to debug a GPU failure
        # and it must not touch the wire.
        traceback.print_exc(file=sys.stderr)
        return {
            "id": request_id,
            "ok": False,
            "error": {"type": type(error).__name__, "message": str(error)},
        }
