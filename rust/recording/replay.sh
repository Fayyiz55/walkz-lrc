#!/bin/sh
# Re-record every unit recording and compare it to the copy in the tree.
#
# A recording is only a gate if the original still produces it. If someone
# changes the Python, re-runs `record`, and does not commit the new recording,
# the gate starts failing the Rust port for a change the port never made — or,
# worse, starts passing against stale expectations. This catches that.
#
#   ./rust/recording/replay.sh            # every recording
#   ./rust/recording/replay.sh romaji     # one
#
# Exit code is the number of recordings that drifted. Needs the venv (numpy,
# fugashi, ffmpeg); a recording made without them is all `ModuleNotFoundError`
# and this script reports that rather than calling it stable.
#
# Each `record` runs in a freshly bridged crate directory. That matters: `lrc`
# and `audio` write files, and `audio.preview` returns an existing target
# untouched, so recording in a dirty directory yields different cases.
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/../.." && pwd)
python=$repo/python/.venv/bin/python
[ -x "$python" ] || { echo "no venv python at $python" >&2; exit 1; }

work=${TMPDIR:-/tmp}/stt2lrc-replay
rm -rf "$work"
mkdir -p "$work"

# Which module a recording covers, and how to drive `record` for it.
#   from_tests <unit>   -> pytest files that call into the unit
#   inputs     <unit>   -> the explicit JSONL inputs
from_tests() {
    case $1 in
    script) echo "test_script.py" ;;
    lrc)    echo "test_lrc.py" ;;
    lyrics) echo "test_lyrics.py" ;;
    lines)  echo "test_lines.py" ;;
    align)  echo "test_align.py" ;;
    romaji) echo "test_romaji.py test_romaji_mode.py test_romaji_spec.py" ;;
    *) return 1 ;;
    esac
}

inputs() {
    case $1 in
    adapters) echo "$here/inputs-fields.jsonl $here/inputs-audio.jsonl" ;;
    *) return 1 ;;
    esac
}

target_of() {
    case $1 in
    adapters) echo "rust/recording/adapters.py" ;;
    *) echo "python/src/stt2lrc/$1.py" ;;
    esac
}

name_of() {
    case $1 in
    adapters) echo rec-adapters ;;
    *) echo "$1-rs" ;;
    esac
}

units=${*:-script lrc lyrics lines align romaji adapters}
failed=0
for unit in $units; do
    out=$work/$unit
    src=$here/units/$unit
    if [ ! -d "$src" ]; then
        echo "unknown recording: $unit" >&2
        failed=$((failed + 1))
        continue
    fi

    name=$(name_of "$unit")
    if ! rust-anything bridge "$repo" "$(target_of "$unit")" --force \
        --name "$name" --out "$out" >/dev/null 2>&1; then
        echo "$unit: bridge failed"
        failed=$((failed + 1))
        continue
    fi

    if files=$(from_tests "$unit"); then
        set -- --count 150 --from-tests -- "$python" -m pytest
        for f in $files; do set -- "$@" "$repo/python/tests/$f"; done
        set -- "$@" -q
        recorded=""
    else
        # Adapter and audio cases are explicit inputs; several files are concatenated.
        set -- --count 0 --inputs
        recorded=$work/$unit-inputs.jsonl
        cat $(inputs "$unit") > "$recorded"
        set -- "$@" "$recorded"
    fi

    if ! ( cd "$out" && PATH="$repo/python/.venv/bin:$PATH" PYTHONPATH="$repo/python/src" \
        rust-anything record . "$@" >/dev/null 2>&1 ); then
        echo "$unit: record failed"
        failed=$((failed + 1))
        continue
    fi

    if grep -q ModuleNotFoundError "$out/cases.jsonl" 2>/dev/null; then
        echo "$unit: recording has ModuleNotFoundError — wrong environment"
        failed=$((failed + 1))
        continue
    fi

    # `lrc.read`/`lrc.write` take file paths. The generator invents relative ones,
    # so those cases answer differently depending on whether an earlier case left
    # a file behind. Both functions are covered at absolute paths by the adapters
    # recording, so drop them here and in the tree copy.
    if [ "$unit" = lrc ]; then
        filter=$(cat <<'PY'
import json, sys
path = sys.argv[1]
kept = [l for l in open(path, encoding="utf-8") if l.strip()
        and json.loads(l)["fn"] not in ("read", "write")]
open(path, "w", encoding="utf-8").write("".join(kept))
PY
)
        "$python" -c "$filter" "$out/cases.jsonl"
    fi

    if cmp -s "$out/cases.jsonl" "$src/cases.jsonl"; then
        printf '%-10s %5s cases  unchanged\n' "$unit" "$(wc -l < "$out/cases.jsonl")"
    else
        printf '%-10s %5s cases  DRIFTED (tree has %s)\n' \
            "$unit" "$(wc -l < "$out/cases.jsonl")" "$(wc -l < "$src/cases.jsonl")"
        cp "$out/cases.jsonl" "$src/cases.jsonl.new"
        failed=$((failed + 1))
    fi
done

[ "$failed" -eq 0 ] || printf '\nDrifted recordings wrote cases.jsonl.new beside the old one.\n'
exit "$failed"
