#!/bin/sh
# Every check that needs no recording tool, on Linux or macOS.
#
#   sh rust/test.sh               # app, crates, sidecar, 253 CLI + 295 HTTP cases
#   sh rust/test.sh song.m4a      # the same, then transcribe a real song
#
# Needs cargo, ffmpeg and the sidecar venv with pytest in it. A venv kept outside
# the checkout is found through STT2LRC_SIDECAR_PYTHON. The song run needs the
# `small` weights. The exit code is 0 only when everything passed.
set -u
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
python=${STT2LRC_SIDECAR_PYTHON:-$repo/rust/sidecar/.venv/bin/python}
target=${CARGO_TARGET_DIR:-$repo/rust/app/target}
bin=$target/debug/stt2lrc

for tool in cargo ffmpeg ffprobe; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool is not on PATH" >&2; exit 2; }
done
[ -x "$python" ] || { echo "error: no sidecar venv at $python (see README)" >&2; exit 2; }
"$python" -c 'import pytest' 2>/dev/null || {
    echo "error: pytest is not in the sidecar venv: $python -m pip install pytest" >&2
    exit 2
}
[ $# -eq 0 ] || [ -f "$1" ] || { echo "error: no such file: $1" >&2; exit 2; }

# The tests choose their own settings; the caller's must not leak in.
unset PORT STT2LRC_MODEL STT2LRC_CONFIG STT2LRC_WORK STT2LRC_ASR
export STT2LRC_SIDECAR_PYTHON="$python" STT2LRC_TEST_PYTHON="$python"
export PYO3_PYTHON="$python" PYTHONDONTWRITEBYTECODE=1

logs=$(mktemp -d "${TMPDIR:-/tmp}/stt2lrc-test.XXXXXX")
trap 'rm -rf "$logs"' EXIT

app() { cd "$repo/rust/app" && cargo test; }
crates() {
    for crate in script lrc lyrics lines align audio jobs; do
        (cd "$repo/rust/$crate-rs" && cargo test) || return 1
    done
    cd "$repo/rust/sidecar-client" && cargo test
}
sidecar() {
    cd "$repo/rust/sidecar" &&
        PYTHONPATH=. "$python" -m pytest tests -q -m 'not slow' -p no:cacheprovider
}
http() { "$python" "$repo/rust/app-cases/http_replay.py" "$bin"; }
song() {
    "$bin" "$1" --model small --workdir "$logs/work" -o "$logs/song.lrc" &&
        grep -q '^\[[0-9][0-9]:[0-9][0-9]\.[0-9][0-9]\].' "$logs/song.lrc"
}

# Built once first, so the groups below do not wait on each other for it.
(cd "$repo/rust/app" && cargo build) || exit 1

failed=0
start() { name=$1; shift; ("$@") >"$logs/$name.log" 2>&1 & }
finish() {
    if wait "$2"; then
        echo "ok      $1"
    else
        echo "FAILED  $1"
        tail -60 "$logs/$1.log"
        failed=$((failed + 1))
    fi
}
start app app;         app_pid=$!
start crates crates;   crates_pid=$!
start sidecar sidecar; sidecar_pid=$!
start http http;       http_pid=$!
finish http "$http_pid"
finish sidecar "$sidecar_pid"
finish crates "$crates_pid"
finish app "$app_pid"

# After the others: it uses every fast core or the GPU, and they have timeouts.
if [ $# -gt 0 ]; then
    start song song "$1"
    finish song $!
    [ ! -f "$logs/song.lrc" ] || head -6 "$logs/song.lrc"
fi
exit "$failed"
