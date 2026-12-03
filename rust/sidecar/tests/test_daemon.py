"""The daemon, run as a real process: handshake, a reply, and a clean exit.

The other two test files check units — `handle_line` in isolation, the GPU ops
against the app's own module. Neither starts the thing Rust will actually spawn,
so neither would notice a broken `__main__`, a handshake that arrives too late, a
missing flush (the reply sits in a buffer until exit, and Rust times out), or a
stdin loop that never reaches EOF.

These run against the real entry point in a subprocess. No GPU work, so they are
fast enough to keep in the default run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def spawn():
    """Start `python -m stt2lrc_sidecar` with a pipe on both ends."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    return subprocess.Popen(
        [sys.executable, "-m", "stt2lrc_sidecar"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )


def read_event(process, timeout=30.0):
    """Read one protocol line, or fail with whatever stderr said."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = process.stdout.readline()
        if line:
            return json.loads(line)
        if process.poll() is not None:
            raise AssertionError(
                f"the sidecar died before answering:\n{process.stderr.read()}"
            )
    raise AssertionError(f"no protocol line within {timeout}s")


def test_the_handshake_arrives_before_any_model_load():
    """Rust waits for `ready` before sending work, and it must be quick.

    The handshake reports what is on disk rather than calling `hf_hub_download`,
    so it costs about a second. If it ever starts loading weights, the first
    request of every session pays for it and the ready timeout has to grow.
    """
    started = time.monotonic()
    process = spawn()
    try:
        ready = read_event(process)
        elapsed = time.monotonic() - started
    finally:
        process.kill()
        process.wait()

    assert ready["event"] == "ready", ready
    assert ready["protocol"] == 1
    assert isinstance(ready["python"], str)
    assert set(ready["models_cached"]) == {
        "asr",
        # The two fast-mode checkpoints, so `setup` can warn that the one it just
        # recommended is not on disk yet (ADR-023's cold-cache wall).
        "asr-small",
        "asr-medium",
        "separator",
    }
    # The four names the ladder can resolve to (ADR-058). This machine is CUDA,
    # but the assertion must not turn a Mac or an AMD box red.
    assert ready["device"] in ("cuda", "rocm", "mps", "cpu")
    # `setup`'s table (ADR-062) reads these two off the same handshake.
    assert isinstance(ready["cores"], int) and ready["cores"] > 0
    assert "ram_gb" in ready
    assert elapsed < 20.0, f"the handshake took {elapsed:.1f}s; it must not load models"


def test_a_request_is_answered_and_flushed_immediately():
    """The reply has to reach the pipe before the next request, not at exit."""
    process = spawn()
    try:
        read_event(process)
        process.stdin.write('{"id": 1, "op": "ping"}\n')
        process.stdin.flush()
        reply = read_event(process, timeout=10.0)
    finally:
        process.kill()
        process.wait()

    assert reply == {"id": 1, "ok": True, "result": {"pong": True}}


def test_requests_are_answered_in_order_with_matching_ids():
    """`id` is how Rust pairs a reply with its request; out-of-order breaks it."""
    process = spawn()
    try:
        read_event(process)
        for request_id in range(2, 6):
            process.stdin.write(f'{{"id": {request_id}, "op": "ping"}}\n')
            process.stdin.flush()
            reply = read_event(process, timeout=10.0)
            assert reply["id"] == request_id
            assert reply["ok"] is True
    finally:
        process.kill()
        process.wait()


def test_closing_stdin_ends_the_process():
    """Rust dropping the pipe is the shutdown signal; the sidecar must not linger."""
    process = spawn()
    try:
        read_event(process)
        process.stdin.close()
        code = process.wait(timeout=15.0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert code == 0, f"exited {code}"


def test_an_unknown_op_does_not_kill_the_daemon():
    """One bad request must not take down a warm process holding 3 GB of weights."""
    process = spawn()
    try:
        read_event(process)
        process.stdin.write('{"id": 9, "op": "no_such_op"}\n')
        process.stdin.flush()
        bad = read_event(process, timeout=10.0)
        assert bad["ok"] is False
        assert bad["error"]["type"] == "BadRequest"

        # Still serving: the model cache survived the bad request.
        process.stdin.write('{"id": 10, "op": "ping"}\n')
        process.stdin.flush()
        assert read_event(process, timeout=10.0)["ok"] is True
    finally:
        process.kill()
        process.wait()


def test_a_request_sent_immediately_after_a_reply_is_not_refused():
    """`busy` must be clear by the time the reply reaches the pipe.

    A client reads a reply and instantly writes the next request -- that is what
    Rust's loop does. If the daemon writes the reply first and clears `busy`
    afterwards, the next request lands in the window between the two and is
    answered with `Busy`, even though the process was idle. The client cannot
    avoid that race, so the ordering is what has to be right.

    Many round trips, because the window is narrow.
    """
    process = spawn()
    try:
        read_event(process)
        for request_id in range(100):
            process.stdin.write(f'{{"id": {request_id}, "op": "ping"}}\n')
            process.stdin.flush()
            reply = read_event(process, timeout=10.0)
            assert reply["id"] == request_id
            assert reply["ok"] is True, (
                f"request {request_id} was refused: {reply}; `busy` was still set "
                "when its reply was written"
            )
    finally:
        process.kill()
        process.wait()


def test_the_text_ops_answer_without_a_gpu():
    """`romaji` and friends are the one path that must work on a CPU-only box.

    ADR-019 puts them here, and `align` calls `romaji` for every word it sees, so
    a failure has no GPU to blame. The analyser is loaded lazily inside the op, so
    this also proves the process does not need torch resident to answer a line.
    """
    process = spawn()
    try:
        read_event(process)
        process.stdin.write(
            json.dumps(
                {"id": 1, "op": "romaji", "args": {"text": "君が遠のいただけ"}},
                ensure_ascii=False,
            )
            + "\n"
        )
        process.stdin.flush()
        reply = read_event(process, timeout=30.0)
    finally:
        process.kill()
        process.wait()

    assert reply["ok"] is True, reply
    # The vowel length is the whole point of ADR-019: `toonoita`, not `tounoita`.
    assert reply["result"]["romaji"] == "kimi ga toonoita dake"
