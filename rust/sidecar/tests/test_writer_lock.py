"""Concurrent writes to one pipe must not interleave.

The heartbeat writes from the reader thread while a reply is written from the
worker thread. Python's `write` on a text-mode pipe is not atomic for strings
above the buffer size, so without a lock a heartbeat can land in the middle of a
reply line and produce two broken lines. Rust then desynchronises: every later
reply is attributed to the wrong request.

The test is a stress, not a proof -- races do not always fire -- so it makes the
window as wide as it can: a payload large enough to exceed the pipe buffer,
written many times from two threads, with the reader parsing every line it gets.
"""

from __future__ import annotations

import json
import threading

from stt2lrc_sidecar.protocol import Writer


class SlowPipe:
    """A stream that writes in small chunks, so a write is interruptible."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.lock = threading.Lock()

    def write(self, text: str) -> None:
        # Chunking is what makes an unlocked write interleave: a real pipe has a
        # buffer, and a string longer than it is handed over in pieces.
        for index in range(0, len(text), 64):
            with self.lock:
                self.chunks.append(text[index : index + 64])
            # Yield, so the other thread can slip in between the chunks.
            threading.Event().wait(0.00001)

    def flush(self) -> None:
        pass

    def text(self) -> str:
        return "".join(self.chunks)


def test_a_heartbeat_cannot_split_a_reply_line():
    pipe = SlowPipe()
    writer = Writer(pipe)

    # Long enough to be handed over in many chunks; the text is the marker we look
    # for afterwards, so a split inside it is visible.
    payload = {"id": 1, "ok": True, "result": {"text": "word " * 2000}}

    def reply():
        writer.send(payload)

    def beats():
        for index in range(200):
            writer.event("heartbeat", n=index)

    threads = [threading.Thread(target=reply), threading.Thread(target=beats)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = pipe.text().splitlines()
    # Every line must parse on its own. An interleaved write produces a line that
    # is two half-lines, which `json.loads` rejects.
    parsed = [json.loads(line) for line in lines]
    assert len(parsed) == 201, f"{len(parsed)} lines parsed, expected 201"
    assert sum(1 for message in parsed if message.get("event") == "heartbeat") == 200
    assert any(message.get("id") == 1 for message in parsed)

    # And the reply survived intact, not just parseable.
    reply_message = next(message for message in parsed if message.get("id") == 1)
    assert reply_message["result"]["text"] == "word " * 2000
