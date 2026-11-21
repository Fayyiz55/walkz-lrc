"""Tests for the sidecar that need no GPU and no model.

The GPU ops are checked by `test_parity.py`, which needs the real models. These
cover the parts that decide whether the protocol can be trusted at all: framing,
the stdout guard, the error contract and the busy rule.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap

import pytest

from stt2lrc_sidecar import protocol
from stt2lrc_sidecar.protocol import Writer, handle_line


class Sink:
    """A Writer whose stream is a StringIO, so replies can be read back."""

    def __init__(self):
        self.stream = io.StringIO()
        self.writer = Writer(self.stream)

    def lines(self) -> list[dict]:
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]


def ops():
    return {
        "ping": lambda args: {"pong": True, "echo": args},
        "boom": lambda args: (_ for _ in ()).throw(RuntimeError("kaboom")),
        "raises": lambda args: (_ for _ in ()).throw(
            __import__("stt2lrc_sidecar.ops", fromlist=["SeparationError"]).SeparationError(
                "the separator produced no vocal stem"
            )
        ),
    }


def test_a_reply_is_one_line_of_json():
    sink = Sink()
    handle_line('{"id": 7, "op": "ping", "args": {"n": 1}}', ops(), sink.writer)
    raw = sink.stream.getvalue()
    assert raw.count("\n") == 1
    assert json.loads(raw) == {"id": 7, "ok": True, "result": {"pong": True, "echo": {"n": 1}}}


def test_japanese_stays_as_text_not_escapes():
    # `ensure_ascii=False` keeps the wire readable; both forms round-trip, but a
    # `\uXXXX` stream is much harder to debug by eye.
    sink = Sink()
    handle_line('{"id": 1, "op": "ping", "args": {"t": "日本語"}}', ops(), sink.writer)
    assert "日本語" in sink.stream.getvalue()


def test_a_float_is_not_rounded_in_transit():
    # The writer owns centisecond rounding (trap 17); rounding here moves lines.
    sink = Sink()
    handle_line('{"id": 1, "op": "ping", "args": {"t": 1.2345678901234567}}', ops(), sink.writer)
    assert sink.lines()[0]["result"]["echo"]["t"] == 1.2345678901234567


def test_a_known_error_keeps_its_type():
    # Rust maps `SeparationError` to its own enum, so the name is the contract.
    sink = Sink()
    handle_line('{"id": 3, "op": "raises"}', ops(), sink.writer)
    reply = sink.lines()[0]
    assert reply["ok"] is False
    assert reply["error"] == {
        "type": "SeparationError",
        "message": "the separator produced no vocal stem",
    }


def test_an_unexpected_error_still_answers():
    sink = Sink()
    handle_line('{"id": 4, "op": "boom"}', ops(), sink.writer)
    reply = sink.lines()[0]
    assert reply["id"] == 4
    assert reply["ok"] is False
    assert reply["error"]["type"] == "RuntimeError"
    assert reply["error"]["message"] == "kaboom"


def test_an_unknown_op_is_a_bad_request():
    sink = Sink()
    handle_line('{"id": 5, "op": "nope"}', ops(), sink.writer)
    assert sink.lines()[0]["error"]["type"] == "BadRequest"


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[]",
        '{"op": "ping"}',  # no id
        '{"id": 6, "op": "ping", "args": [1, 2]}',  # args not an object
    ],
)
def test_a_malformed_line_gets_an_answer_not_a_crash(line):
    sink = Sink()
    handle_line(line, ops(), sink.writer)
    replies = sink.lines()
    assert len(replies) == 1
    assert replies[0]["ok"] is False


def test_the_stdout_guard_moves_everything_else_to_stderr():
    """A stray `print()` must not be able to corrupt the wire.

    Run in a subprocess because the guard dups fd 1, which cannot be undone in the
    test process.
    """
    script = textwrap.dedent(
        """
        import json, sys
        from stt2lrc_sidecar.protocol import Writer, install_stdout_guard
        stream = install_stdout_guard()
        writer = Writer(stream)
        print("this is noise")
        sys.stdout.write("more noise\\n")
        writer.send({"id": 1, "ok": True})
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0
    # Exactly one line on stdout, and it is the protocol's.
    assert result.stdout.strip() == '{"id":1,"ok":true}'
    # The noise went to stderr instead of being lost, so it stays debuggable.
    assert "this is noise" in result.stderr
    assert "more noise" in result.stderr


def test_a_line_with_an_embedded_newline_is_refused():
    # json.dumps escapes newlines, so this cannot happen from a dict; the check is
    # there so a future hand-written line fails loudly instead of splitting.
    sink = Sink()
    writer = sink.writer
    original = protocol.json.dumps
    protocol.json.dumps = lambda *a, **k: "a\nb"
    try:
        with pytest.raises(ValueError, match="newline"):
            writer.send({"id": 1})
    finally:
        protocol.json.dumps = original
