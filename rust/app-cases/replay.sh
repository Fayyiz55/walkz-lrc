#!/bin/sh
# Run `rust-anything app replay` against both halves of the app.
#
# stt2lrc is a CLI *and* an HTTP server, and `rust-anything` keeps exactly one
# recording config per repo (`rust/app-cases/rust-anything.json`). The two halves
# need different `run` commands, so both recordings live side by side as
# `rust-anything.cli.json` and `rust-anything.http.json`, and this script swaps the
# live config in before each replay.
#
#   ./rust/app-cases/replay.sh                     # both, the original
#   ./rust/app-cases/replay.sh --build 'rust/app/target/release/stt2lrc'
#
# The exit code is the number of halves that failed.
set -u
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo" || exit 1
dir=rust/app-cases
failed=0
# The HTTP half must be deterministic about the checkpoint. Two cases at the top
# of the run pin the first-use gate: one posts with no model chosen (409), the
# next chooses `small`, and every later case resolves from this file. It is
# removed before the run so the server starts in the "default" state, and again
# after so a crash does not leave a choice behind.
config="$dir/.replay-config.toml"
for half in cli http; do
    cp "$dir/rust-anything.$half.json" "$dir/rust-anything.json" || exit 1
    echo "--- $half"
    if [ "$half" = http ]; then
        rm -f "$config"
        STT2LRC_CONFIG="$repo/$config"
        export STT2LRC_CONFIG
    else
        unset STT2LRC_CONFIG
    fi
    if rust-anything app replay . "$@"; then
        :
    else
        failed=$((failed + 1))
        # The failing half's report is the one worth keeping.
        cp "$dir/replay-report.md" "$dir/replay-report.$half.md" 2>/dev/null
    fi
    rm -f "$config"
done
exit "$failed"
