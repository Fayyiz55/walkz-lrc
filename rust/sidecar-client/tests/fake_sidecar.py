#!/usr/bin/env python3
"""A stand-in sidecar, so the Rust client can be tested without the GPU.

It speaks the same JSON-Lines protocol and obeys the same rules that matter to a
client: heartbeat while it waits, a reply only after the request is read, `ok:
false` with a Python type name for a failure, and an idle `bye` before exiting.

What it deliberately does *not* do is load a model. The point of these tests is
the client's framing, timeouts and death handling — not parity, which
`rust/sidecar/tests/test_parity.py` owns with the real weights.

`SCENARIO` picks the behaviour, so one script covers every case:

* `normal`     — healthy: `ready`, heartbeats, echo replies.
* `fail`       — `raise` answers with a `SeparationError`.
* `silent`     — reads requests and never answers or beats (a wedged child).
* `dies`       — exits mid-request, after reading but before replying.
* `garbage`    — answers with a line that is not JSON.
* `slow`       — beats happily but answers only after `SCENARIO_DELAY` seconds.
* `badready`   — never announces `ready`.
* `idle`       — ready, answers once, then exits after `SCENARIO_IDLE` seconds of
                 being left alone, the way the real child does after its 10-minute
                 idle timeout. The client must notice before it writes.
"""

from __future__ import annotations

import json
import os
import sys
import time

SCENARIO = os.environ.get("SCENARIO", "normal")
DELAY = float(os.environ.get("SCENARIO_DELAY", "0"))
HEARTBEAT = float(os.environ.get("SCENARIO_HEARTBEAT", "0.5"))


def send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    if SCENARIO == "badready":
        # Alive, quiet, and never ready: the client must give up on its own.
        while True:
            time.sleep(1)

    send(
        {
            "event": "ready",
            "protocol": 1,
            "device": "cpu",
            "python": "3.12.14",
            "models_cached": {"asr": True, "separator": False},
        }
    )

    last_beat = time.monotonic()
    idle_deadline = None
    if SCENARIO == "idle":
        idle_deadline = time.monotonic() + float(os.environ.get("SCENARIO_IDLE", "0.5"))
    while True:
        if idle_deadline is not None:
            # The real child prints `bye` and exits when left alone. Do both, so a
            # client that only watches for a closed pipe is tested on the same path
            # as one that reads the farewell.
            if time.monotonic() >= idle_deadline:
                send({"event": "bye", "reason": "idle"})
                return 0
            # There is no request to block on, so poll the deadline and the pipe.
            # `select` would be tidier; a sleep is enough for a stand-in and keeps
            # the script dependency-free.
            time.sleep(0.05)
            import select  # noqa: PLC0415 — only this scenario needs it
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
        line = sys.stdin.readline()
        if not line:
            return 0
        request = json.loads(line)
        request_id = request.get("id")
        op = request.get("op")
        args = request.get("args") or {}

        if SCENARIO == "silent":
            # Read it, answer nothing, keep the process alive but not beating.
            continue
        if SCENARIO == "dies":
            return 0
        if SCENARIO == "garbage":
            sys.stdout.write("this is not json\n")
            sys.stdout.flush()
            continue
        if SCENARIO == "fail" and op == "raise":
            send(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {
                        "type": "SeparationError",
                        "message": "the separator produced no vocal stem",
                    },
                }
            )
            continue
        if op == "ping":
            send({"id": request_id, "ok": True, "result": {"pong": True}})
            continue
        if op == "romaji":
            send(
                {
                    "id": request_id,
                    "ok": True,
                    "result": {"romaji": "romaji:" + args.get("text", "")},
                }
            )
            continue
        if op == "unknown":
            send(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {"type": "BadRequest", "message": "unknown op 'unknown'"},
                }
            )
            continue

        if SCENARIO == "slow":
            # Beat while the "work" runs, exactly as the real child does.
            deadline = time.monotonic() + DELAY
            while time.monotonic() < deadline:
                time.sleep(max(0.0, min(HEARTBEAT, deadline - time.monotonic())))
                send({"event": "heartbeat", "t": time.time(), "busy": True})

        send({"id": request_id, "ok": True, "result": {"echo": args}})

        if time.monotonic() - last_beat > HEARTBEAT:
            send({"event": "heartbeat", "t": time.time(), "busy": False})
            last_beat = time.monotonic()


if __name__ == "__main__":
    raise SystemExit(main())
