#!/bin/sh
# Start the original FastAPI app the way `rust-anything app record --http` needs it:
# listening on $PORT, from an absolute interpreter, so it works when the harness
# gives the process a temporary working directory.
#
# The recording uses this instead of a bare `python -m uvicorn` because `--fresh`
# moves the server into a fresh copy of `rust/app-fixtures/http`, where the
# checkout is no longer the working directory and `stt2lrc` is not importable.
set -e
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
PYTHONPATH="$repo/python/src" exec "$repo/python/.venv/bin/python" -m uvicorn \
    stt2lrc.api:app --host 127.0.0.1 --port "${PORT:?PORT is not set}"
