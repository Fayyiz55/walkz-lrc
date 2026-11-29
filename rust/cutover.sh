#!/bin/sh
# Cut over from the Python app to the Rust one, one step at a time.
#
# ADR-010: the cutover is direct, and the Python checkout stays in the repo as the
# reference implementation. So nothing here deletes, moves or rewrites any part of
# it: this script only checks the Rust side, proves it on a recorded case, and
# prints the handful of things that only you can do.
#
# Usage:
#     sh rust/cutover.sh          # runs the checks, waiting for Enter between steps
#     sh rust/cutover.sh --yes    # dry run: prints every step, runs none of it
#
# --yes is for reading the cutover through before committing to it. It does not
# skip the checks in the real run: a cutover that did not compare the binary's
# output with the recorded one would prove nothing about the binary being installed.
#
# Nothing is installed or built here in either mode. A failing check stops the
# script, because switching in a binary that does not reproduce the recorded output
# is worse than staying on the old app.

set -eu

# ---------------------------------------------------------------------------
# Where we are. The script lives in rust/, so the repo root is one level up.
# Resolving it from $0 rather than from the caller's cwd is what lets this run
# from any directory.
# ---------------------------------------------------------------------------
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

BIN="$REPO/rust/app/target/release/stt2lrc"
SIDECAR_PYTHON="$REPO/rust/sidecar/.venv/bin/python"
CASE_IN="$REPO/rust/app-cases/romaji-missing-twins.in/mixed.lrc"
CASE_OUT="$REPO/rust/app-cases/romaji-missing-twins.out/out.lrc"

DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --yes) DRY_RUN=1 ;;
        -h|--help)
            echo "usage: sh rust/cutover.sh [--yes]"
            echo ""
            echo "  --yes   dry run: print the steps, run none of them"
            exit 0
            ;;
        *)
            echo "cutover: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Cleanup that must run on every exit path: the temp dirs, and the test server
# started in step 3. The trap is set before anything is created so an early
# failure (a missing prerequisite) cannot leak either.
# ---------------------------------------------------------------------------
SCRATCH=""
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
    if [ -n "$SCRATCH" ] && [ -d "$SCRATCH" ]; then
        rm -rf "$SCRATCH"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MISSING=0
say_ok() { printf '  ok       %s\n' "$1"; }
say_no() { printf '  MISSING  %s\n' "$1"; MISSING=$((MISSING + 1)); }
say_warn() { printf '  warning  %s\n' "$1"; }

# What the dry run prints instead of doing the work.
would() { printf '  would run: %s\n' "$1"; }

pause() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '\n'
        return 0
    fi
    printf 'Press Enter to continue... '
    if ! read -r _; then
        printf '\n(no input left; stopping before the next step)\n'
        exit 1
    fi
}

step() {
    printf '\n==================================================================\n'
    printf '%s\n' "$1"
    printf '==================================================================\n'
    printf '%s\n\n' "$2"
}

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'DRY RUN: printing all five steps. Nothing will be executed or changed.\n'
fi

# ===========================================================================
# Step 1 — prerequisites. Report only: this script never installs anything,
# because a silent install on the cutover path is exactly how a machine ends up
# in a state nobody can describe afterwards.
# ===========================================================================
step "Step 1 of 5 — check the prerequisites" \
"Four things have to be in place before the Rust binary can replace the Python
app: a Rust toolchain, ffmpeg, the sidecar's interpreter, and the release build
itself. This step only looks; it changes nothing."

if [ "$DRY_RUN" -eq 1 ]; then
    would "command -v cargo; command -v ffmpeg"
    would "$SIDECAR_PYTHON -c 'import stt2lrc_sidecar'   (from rust/sidecar)"
    would "test -x $BIN"
else
    if command -v cargo >/dev/null 2>&1; then
        say_ok "cargo: $(cargo --version 2>/dev/null | cut -d' ' -f2)"
    else
        say_no "cargo (install the Rust toolchain, then run this again)"
    fi

    if command -v ffmpeg >/dev/null 2>&1; then
        say_ok "ffmpeg: $(command -v ffmpeg)"
    else
        say_no "ffmpeg on PATH (Demucs and faster-whisper both decode through it)"
    fi

    # The sidecar's venv, not the reference .venv: this is the interpreter the Rust
    # binary spawns. `import stt2lrc_sidecar` is enough here — torch, demucs and
    # faster-whisper are imported lazily inside the ops, so a full import would cost
    # seconds on every run of this script and test nothing extra.
    if [ -x "$SIDECAR_PYTHON" ]; then
        if ( cd "$REPO/rust/sidecar" && PYTHONPATH=. "$SIDECAR_PYTHON" -c 'import stt2lrc_sidecar' ) >/dev/null 2>&1; then
            say_ok "sidecar interpreter: $SIDECAR_PYTHON (imports stt2lrc_sidecar)"
        else
            say_no "sidecar interpreter at $SIDECAR_PYTHON exists but cannot import its package"
        fi
    else
        say_no "sidecar interpreter: $SIDECAR_PYTHON (see rust/sidecar/requirements.txt)"
    fi

    if [ -x "$BIN" ]; then
        say_ok "release build: $BIN"
    else
        say_no "release build: $BIN (build it, see below)"
    fi

    if [ ! -e "$CASE_IN" ] || [ ! -e "$CASE_OUT" ]; then
        say_no "the recorded case (rust/app-cases/romaji-missing-twins.*) is missing"
    fi

    # Not one of the four, and never a failure: since ADR-021 the server half starts
    # no Python at all, so the reference venv is only needed to roll back (step 5).
    if [ -x "$REPO/python/.venv/bin/python" ]; then
        say_ok "reference .venv: $REPO/python/.venv/bin/python (rollback only, step 5)"
    else
        say_warn "no $REPO/python/.venv/bin/python: the Rust app does not need it, but step 5's rollback commands assume the reference venv is installed"
    fi

    if [ "$MISSING" -ne 0 ]; then
        printf '\n%d prerequisite(s) missing. Nothing was installed.\n' "$MISSING"
        printf 'Build the release binary with:\n\n'
        printf '    cargo build --release --manifest-path rust/app/Cargo.toml\n\n'
        printf 'Then run this script again.\n'
        exit 1
    fi

    printf '\nAll prerequisites are present.\n'
fi
pause

# ===========================================================================
# Step 2 — prove the CLI half before touching anything the user relies on.
# The case is one of the recorded ones: its input is copied into a temp dir so
# the checkout is not written to, and the result is compared with `cmp` because
# the bar is byte-for-byte, not "looks the same".
# ===========================================================================
step "Step 2 of 5 — smoke-test the CLI half" \
"Run the release binary on a recorded romaji case and compare its .lrc byte for
byte with the recorded output. This is the comparison the port's own gate makes,
done once against the build you are about to install.

If this step fails, DO NOT CONTINUE. A binary that cannot reproduce a recorded
.lrc is not a candidate for the cutover."

if [ "$DRY_RUN" -eq 1 ]; then
    would "cp $CASE_IN <tmp>/mixed.lrc"
    would "cd <tmp> && $BIN --romaji mixed.lrc -o out.lrc"
    would "cmp <tmp>/out.lrc $CASE_OUT   # stop with exit 1 if they differ"
else
    SCRATCH=$(mktemp -d)
    CLI_DIR="$SCRATCH/cli"
    mkdir -p "$CLI_DIR"
    cp "$CASE_IN" "$CLI_DIR/mixed.lrc"

    printf 'Running: %s --romaji mixed.lrc -o out.lrc\n\n' "$BIN"
    if ! ( cd "$CLI_DIR" && "$BIN" --romaji mixed.lrc -o out.lrc ); then
        printf '\nThe binary exited with an error. DO NOT CONTINUE.\n'
        exit 1
    fi

    if cmp -s "$CLI_DIR/out.lrc" "$CASE_OUT"; then
        printf '\n'
        say_ok "out.lrc is identical to the recorded rust/app-cases/romaji-missing-twins.out/out.lrc"
    else
        printf '\nThe .lrc this binary wrote differs from the recorded one. DO NOT CONTINUE.\n'
        printf 'Diff (recorded on the left, this build on the right):\n\n'
        diff -u "$CASE_OUT" "$CLI_DIR/out.lrc" || true
        printf '\nA difference here means the CLI half is not at parity on this build:\n'
        printf 'rebuild it from a clean tree before going any further.\n'
        exit 1
    fi
fi
pause

# ===========================================================================
# Step 3 — prove the server half. PORT is what turns the binary from a CLI into
# an HTTP server (ADR-018: one binary, two entry points). The health route is the
# cheapest thing that proves it is serving, and it is the same URL the container's
# HEALTHCHECK uses.
#
# This needs port 8000 free. The old Python app is very likely sitting there, so
# the check below is explicit and stops before starting a second listener: otherwise
# the poll would get an answer from the wrong process and "pass".
# ===========================================================================
step "Step 3 of 5 — smoke-test the server half" \
"Start the binary as a server on port 8000 with a throwaway work directory, poll
/api/health until it answers (up to 30 seconds), print the body, then stop it.

Port 8000 must be free. If the Python app is still running there, stop it first."

if [ "$DRY_RUN" -eq 1 ]; then
    would "test that nothing answers http://127.0.0.1:8000/api/health yet"
    would "PORT=8000 STT2LRC_WORK=<tmp> $BIN &   (killed on every exit path)"
    would "poll curl http://127.0.0.1:8000/api/health up to 30 times, once a second"
    would "print the body, kill the server, reap it"
else
    if ! command -v curl >/dev/null 2>&1; then
        printf 'curl is not on PATH and this step polls with it. Install curl, then rerun.\n'
        exit 1
    fi

    if curl -fsS --max-time 2 http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
        printf 'Something already answers /api/health on port 8000 - most likely the\n'
        printf 'Python app. Stop it, then run this script again: this test starts its own\n'
        printf 'server and needs the port to itself.\n'
        exit 1
    fi

    SERVER_WORK="$SCRATCH/server-work"
    mkdir -p "$SERVER_WORK"
    SERVER_LOG="$SCRATCH/server.log"

    printf 'Starting: PORT=8000 STT2LRC_WORK=%s %s\n\n' "$SERVER_WORK" "$BIN"
    PORT=8000 STT2LRC_WORK="$SERVER_WORK" "$BIN" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!

    BODY=""
    TRIES=0
    while [ "$TRIES" -lt 30 ]; do
        if BODY=$(curl -fsS --max-time 2 http://127.0.0.1:8000/api/health 2>/dev/null); then
            break
        fi
        # An exited process will never answer; report why rather than polling a
        # corpse for the full 30 seconds.
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            printf 'The server exited before answering. Last log lines:\n\n'
            tail -20 "$SERVER_LOG" 2>/dev/null || true
            printf '\nDO NOT CONTINUE: the CLI half may pass and the server half not.\n'
            exit 1
        fi
        TRIES=$((TRIES + 1))
        sleep 1
    done

    if [ -z "$BODY" ]; then
        printf 'No answer from http://127.0.0.1:8000/api/health after 30s.\n'
        printf 'Last log lines:\n\n'
        tail -20 "$SERVER_LOG" 2>/dev/null || true
        printf '\nDO NOT CONTINUE.\n'
        exit 1
    fi

    printf 'health: %s\n' "$BODY"

    # Stop it here rather than at the end: leaving a server on 8000 would change what
    # the next step's advice means (and the trap would only get it later anyway).
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""

    printf '\n'
    say_ok "the server half answered and shut down cleanly"
fi
pause

# ===========================================================================
# Step 4 — the part only the user can do. Printed, not executed: both actions are
# decisions (which `stt2lrc` wins, which image tag to keep), and neither can be
# undone by re-running this script.
# ===========================================================================
step "Step 4 of 5 — what you have to do yourself" \
"Two things cannot be scripted safely, so they are printed here with the exact
commands."

printf '1. Put the binary on PATH.\n\n'
printf '       install -m755 %s /usr/local/bin/stt2lrc\n\n' "$BIN"
printf '   Run that as root, or with sudo, or install into ~/.local/bin instead if\n'
printf '   you prefer not to touch the system prefix.\n\n'
printf '   There are now two different programs called `stt2lrc`:\n\n'
printf '     - this Rust binary, and\n'
printf '     - the Python console script that `pip install -e .` put at\n'
printf '       %s/python/.venv/bin/stt2lrc\n\n' "$REPO"
printf '   The one that wins is whichever directory comes first on PATH. Right now\n'
printf '   `command -v stt2lrc` says: %s\n\n' "$(command -v stt2lrc 2>/dev/null || echo '(not found)')"
printf '   You decide which one that should be. Installing into /usr/local/bin does\n'
printf '   not delete the venv copy, but it can shadow it, and an active venv has the\n'
printf '   opposite effect. Check it after installing with:\n\n'
printf '       command -v stt2lrc && stt2lrc --help\n\n'

printf '2. Rebuild the container image, if you use one.\n\n'
printf '   The existing Containerfile is the Python image and is untouched. The Rust\n'
printf '   image is the Containerfile.rust at the repo root, and .containerignore keeps\n'
printf '   the dev .venv and the target directories out of its context:\n\n'
printf '       podman build -f Containerfile.rust --format docker -t stt2lrc-rust .\n'
printf '       podman run --rm -p 8000:8000 -v ./work:/work -v ./models:/models stt2lrc-rust\n\n'
printf '   --format docker is not decoration: Podman defaults to OCI, which silently\n'
printf '   drops HEALTHCHECK. Keep the old image until one real song has gone through\n'
printf '   the new one. Mount /models: the weights are ~1.5 GB and do not belong\n'
printf '   inside the image.\n'
pause

# ===========================================================================
# Step 5 — the way back. Concrete, because "roll back" is not an instruction.
# ADR-008 is what makes this cheap: work/ and /models are laid out identically on
# both sides, so there is nothing to migrate in either direction.
# ===========================================================================
step "Step 5 of 5 — the way back" \
"The Python checkout was never modified, so rolling back means running it again,
not restoring anything."

printf 'If the Rust binary disappoints you:\n\n'
printf '  - with the repo venv already installed:\n\n'
printf '        ( cd %s/python && .venv/bin/stt2lrc song.m4a )\n\n' "$REPO"
printf '        ( cd %s/python && .venv/bin/uvicorn stt2lrc.api:app --port 8000 )\n\n' "$REPO"
printf '  - or rebuild the dev environment from scratch:\n\n'
printf '        python3.12 -m venv %s/python/.venv\n' "$REPO"
printf '        %s/python/.venv/bin/pip install -e "%s/python[asr,web]"\n' "$REPO" "$REPO"
printf '        %s/python/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124\n\n' "$REPO"
printf '  - and the old image, from the untouched Containerfile:\n\n'
printf '        podman build -t stt2lrc .\n\n'
printf '  Undo step 4 if you installed over something:\n\n'
printf '        rm /usr/local/bin/stt2lrc\n\n'
printf 'No data migration is needed in either direction. work/ (uploads, the stem\n'
printf 'cache, exports) and the /models cache use the same on-disk layout in the Rust\n'
printf 'port as in the Python app (ADR-008), so a populated work/ stays valid across\n'
printf 'the cutover and across a rollback. The cache digest is over the upload, not\n'
printf 'the stem, so the same song hits the same cached file on both sides.\n'

# ===========================================================================
# The honest end. This is the state of the port, not a caveat about this script:
# saying it here is cheaper than the user discovering it from a stack trace.
# ===========================================================================
printf '\n==================================================================\n'
printf 'What is NOT finished yet\n'
printf '==================================================================\n\n'
printf 'The whole app is Rust now, including every web request.\n\n'
printf 'All nine HTTP routes are answered by the Rust binary: the recorded HTTP gate\n'
printf 'replays 289 of 289 cases with a 0%% fallback rate, and the Python app is no\n'
printf 'longer started, imported or proxied to by the Rust binary. The CLI is Rust\n'
printf 'too (253 of 253), and the ML sidecar covers Demucs and faster-whisper.\n\n'
printf 'What that means in practice:\n\n'
printf '  - Transcribing, aligning and romaji from the command line are Rust, plus\n'
printf '    the ML sidecar for the GPU stages.\n'
printf '  - The web UI and every API call are served by the Rust binary alone.\n'
printf '  - `--romaji` (pure text, no GPU) still calls the sidecar for the readings,\n'
printf '    because lindera cannot supply the kana column unidic does (ADR-019).\n\n'
printf 'The Python stack is still in the tree and still works: it is the reference\n'
printf 'implementation that the recordings were made from and the rollback path in\n'
printf 'step 5. It is just no longer on the serving path.\n'
