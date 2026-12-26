#!/usr/bin/env python3
"""Replay the recorded HTTP cases with nothing but Python 3.11+.

`replay.sh` needs the `rust-anything` tool. This runs the same 295 cases in
`rust/app-cases/http` without it, so any machine and CI can check the HTTP half:

    python3 rust/app-cases/http_replay.py path/to/stt2lrc

It starts one server on a free port in a scratch directory, sends the cases in
name order (the two `http-aa-*` cases choose the checkpoint the rest rely on), and
compares status, recorded headers and body. `[..]` in a recording matches any text.
"""

from __future__ import annotations

import http.client
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

CASES = Path(__file__).resolve().parent / "http"
FIXTURES = CASES.parents[1] / "app-fixtures" / "http"


def matches(recorded: str, actual: str) -> bool:
    parts = [re.escape(part) for part in recorded.rstrip().split("[..]")]
    return re.fullmatch(".*?".join(parts), actual.rstrip(), re.DOTALL) is not None


def send(port: int, request: dict) -> tuple[int, dict, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request(
            request["method"],
            request["path"],
            body=request["body"].encode() if "body" in request else None,
            # The recording was made on port 8000, and redirects echo the host.
            headers={"Host": "127.0.0.1:8000", **request.get("headers", {})},
        )
        response = connection.getresponse()
        headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, headers, response.read().decode("utf-8", "replace")
    finally:
        connection.close()


def check(port: int, path: Path) -> list[str]:
    case = tomllib.loads(path.read_text(encoding="utf-8"))
    want = case["response"]
    status, headers, body = send(port, case["request"])
    problems = []
    if status != want["status"]:
        problems.append(f"status {status}, expected {want['status']}")
    for name, value in want.get("headers", {}).items():
        if not matches(value, headers.get(name.lower(), "")):
            problems.append(f"{name}: {headers.get(name.lower())!r}, expected {value!r}")
    recorded = path.with_suffix(".body")
    if recorded.exists() and not matches(recorded.read_bytes().decode(), body):
        problems.append(f"body {body[:300]!r}")
    return problems


def wait_until_up(server: subprocess.Popen, port: int) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"the server exited with {server.returncode}")
        try:
            send(port, {"method": "GET", "path": "/api/health"})
            return
        except OSError:
            time.sleep(0.1)
    raise SystemExit("the server did not answer within 60 s")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} path/to/stt2lrc", file=sys.stderr)
        return 2
    binary = Path(sys.argv[1]).resolve()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as scratch:
        cwd = Path(scratch) / "http"
        shutil.copytree(FIXTURES, cwd)
        env = {**os.environ, "PORT": str(port), "STT2LRC_LRCLIB": "off"}
        env["STT2LRC_CONFIG"] = str(Path(scratch) / "config.toml")
        for name in ("STT2LRC_MODEL", "STT2LRC_HOST", "STT2LRC_WORK"):
            env.pop(name, None)
        server = subprocess.Popen([binary], cwd=cwd, env=env, stderr=subprocess.DEVNULL)
        try:
            wait_until_up(server, port)
            cases = sorted(CASES.glob("*.toml"))
            failed = 0
            for path in cases:
                if problems := check(port, path):
                    failed += 1
                    print(f"{path.stem}: " + "; ".join(problems))
        finally:
            server.terminate()
            server.wait(timeout=30)
    print(f"{len(cases) - failed} of {len(cases)} HTTP cases match")
    return 1 if failed or not cases else 0


if __name__ == "__main__":
    raise SystemExit(main())
