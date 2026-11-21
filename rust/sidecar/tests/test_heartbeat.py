"""The heartbeat must keep ticking *during* a request, not only between them.

This is the one part of the daemon that cannot be tested by sending a `ping`: a
fast reply proves nothing about a 3-minute transcription. The test therefore
runs the real `Server` with one deliberately slow op and watches the pipe while
it works.

The bug this pins: holding a lock around the work (or writing replies without a
separate write lock) makes the heartbeat block for the length of the job. Rust
reads 45 s of silence as a dead child and kills a perfectly healthy process --
and it does so on long songs, which is exactly when the work is worth keeping.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Runs the real `Server`, with `slow` standing in for a GPU op. It must not
# import torch: the point is the concurrency, not the models.
HARNESS = r"""
import sys, time
from stt2lrc_sidecar.protocol import Writer, install_stdout_guard
from stt2lrc_sidecar.__main__ import Server

stream = install_stdout_guard()
writer = Writer(stream)

def slow(_args):
    # Longer than the heartbeat interval under test, so at least one beat is due
    # while this runs. The daemon's real interval is 15 s; the test shortens it.
    time.sleep(120)
    return {"slept": True}

import stt2lrc_sidecar.__main__ as main_module
main_module.OPS = {"slow": slow, "ping": lambda _a: {"pong": True}}
main_module.IDLE_SECONDS = 10 ** 6
main_module.HEARTBEAT_SECONDS = 0.3

Server(writer).run()
"""


def test_a_heartbeat_arrives_while_a_request_is_in_flight():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    process = subprocess.Popen(
        [sys.executable, "-c", HARNESS],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        process.stdin.write('{"id": 1, "op": "slow"}\n')
        process.stdin.flush()

        beats = 0
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and beats < 2:
            line = process.stdout.readline()
            if not line:
                break
            message = json.loads(line)
            if message.get("event") == "heartbeat":
                # The heartbeat reports work in progress, which is its whole value
                # to whoever is watching the process.
                assert message["busy"] is True, message
                beats += 1
            else:
                raise AssertionError(f"unexpected line before a heartbeat: {message}")

        assert beats >= 2, (
            "no heartbeat arrived while a long request was running; Rust would "
            f"treat {beats} beats as a dead child. stderr:\n{process.stderr.read()}"
        )
    finally:
        process.kill()
        process.wait()


def test_the_idle_exit_does_not_fire_during_a_request():
    """A request longer than the idle window must finish, not be killed at it.

    `last_activity` is stamped when the request arrives. If the idle check did
    not also ask whether work is running, a job slower than the timeout would be
    terminated mid-inference -- and `bye` looks like a crash to Rust.
    """
    harness = HARNESS.replace("time.sleep(120)", "time.sleep(1.0)").replace(
        "main_module.IDLE_SECONDS = 10 ** 6", "main_module.IDLE_SECONDS = 0.1"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    process = subprocess.Popen(
        [sys.executable, "-c", harness],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        process.stdin.write('{"id": 1, "op": "slow"}\n')
        process.stdin.flush()

        answered = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            line = process.stdout.readline()
            if not line:
                break
            message = json.loads(line)
            if message.get("event") == "bye":
                raise AssertionError(
                    "the daemon exited while a request was still running"
                )
            if message.get("id") == 1:
                assert message["ok"] is True, message
                answered = True
                break
        assert answered, "the slow request never got a reply"
        # And afterwards it *can* idle out, so the fix did not disable the exit.
        bye_deadline = time.monotonic() + 10.0
        while time.monotonic() < bye_deadline:
            line = process.stdout.readline()
            if not line:
                break
            if json.loads(line).get("event") == "bye":
                assert json.loads(line)["reason"] == "idle"
                return
        raise AssertionError("the daemon never idled out after the request finished")
    finally:
        process.kill()
        process.wait()


def test_a_second_request_is_refused_not_queued():
    """`separate` writes a fixed `vocals.wav`, so two in one workdir corrupt each other.

    The protocol's job is to refuse loudly rather than queue silently: Rust
    serialises anyway, so a `Busy` here means a bug on the Rust side, and a crash
    is a better outcome than two separations overwriting one stem.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    process = subprocess.Popen(
        [sys.executable, "-c", HARNESS],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        # Both at once, so the second lands while the first is still sleeping.
        process.stdin.write('{"id": 1, "op": "slow"}\n{"id": 2, "op": "ping"}\n')
        process.stdin.flush()

        seen = {}
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and len(seen) < 2:
            line = process.stdout.readline()
            if not line:
                break
            message = json.loads(line)
            if "id" in message:
                seen[message["id"]] = message

        assert seen.get(2, {}).get("ok") is False, f"the second request was not refused: {seen}"
        assert seen[2]["error"]["type"] == "Busy"
        assert seen[2]["error"]["message"] == (
            "another request is in flight; serialise before sending"
        )
        # The first request is untouched by the refusal: still running, then okay.
        assert 1 not in seen, "the first request answered before the slow op finished"
    finally:
        process.kill()
        process.wait()
