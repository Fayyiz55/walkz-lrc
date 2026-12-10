#!/bin/sh
# One command for a server: build the image with Docker or Podman, then serve it
# on loopback. Examples:
#   sh deploy/install.sh
#   ENGINE=podman sh deploy/install.sh
#   sh deploy/install.sh --cuda
# It never downloads the model weights; DEPLOY.md has that recipe.
set -eu

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PORT=${PORT:-8000}
MODEL=${STT2LRC_MODEL:-large-v3}
CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
CUDA=0
FORCE=0
for arg in "$@"; do
    case $arg in
        --cuda) CUDA=1 ;;
        --build) FORCE=1 ;;
        *) echo "usage: $0 [--cuda] [--build]" >&2; exit 2 ;;
    esac
done

if [ "$CUDA" -eq 1 ]; then
    IMAGE=stt2lrc:cuda
    INDEX=https://download.pytorch.org/whl/cu124
else
    IMAGE=stt2lrc:cpu
    INDEX=https://download.pytorch.org/whl/cpu
fi

if [ -n "${ENGINE:-}" ]; then
    :
elif command -v podman >/dev/null 2>&1; then
    ENGINE=podman
elif command -v docker >/dev/null 2>&1; then
    ENGINE=docker
else
    echo "error: install Docker or Podman first" >&2
    exit 2
fi

command -v curl >/dev/null 2>&1 || { echo "error: curl is required" >&2; exit 2; }

# Under sudo, $HOME is root's but the warm cache is the invoking user's.
if [ ! -d "$CACHE/hub" ] && [ -n "${SUDO_USER:-}" ] && [ -z "${HF_CACHE:-}" ]; then
    CACHE=$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6)/.cache/huggingface
    [ -d "$CACHE/hub" ] || CACHE=$HOME/.cache/huggingface
fi

if [ ! -d "$CACHE/hub" ]; then
    echo "error: no model cache at $CACHE/hub." >&2
    echo "Copy a warm cache there or set HF_CACHE; DEPLOY.md has the fetch recipe." >&2
    exit 2
fi
for d in "models--Systran--faster-whisper-$MODEL" models--adefossez--HTDemucs; do
    [ -d "$CACHE/hub/$d" ] ||
        echo "warning: $d is not in $CACHE/hub; a job that needs it will fail." >&2
done

# A busy port is almost always the host unit; do not shadow it silently.
if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    echo "error: 127.0.0.1:$PORT is already serving (the host unit?)." >&2
    echo "Stop it, or run with PORT=8001." >&2
    exit 2
fi

if [ "$FORCE" -eq 1 ] || ! $ENGINE image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "building $IMAGE (first time: several minutes)"
    if [ "$ENGINE" = podman ]; then
        $ENGINE build --format docker -f Containerfile.rust \
            --build-arg "TORCH_INDEX=$INDEX" -t "$IMAGE" "$REPO"
    else
        $ENGINE build -f Containerfile.rust \
            --build-arg "TORCH_INDEX=$INDEX" -t "$IMAGE" "$REPO"
    fi
fi

GPU=
if [ "$CUDA" -eq 1 ]; then
    if [ "$ENGINE" = podman ]; then GPU="--device nvidia.com/gpu=all"; else GPU="--gpus all"; fi
fi

$ENGINE rm -f stt2lrc >/dev/null 2>&1 || true
# $GPU is deliberately unquoted: empty, or exactly one flag pair.
$ENGINE run -d --name stt2lrc --restart unless-stopped $GPU \
    -p "127.0.0.1:$PORT:8000" \
    -v "$CACHE:/models:ro" \
    -v stt2lrc-work:/work \
    -e "STT2LRC_MODEL=$MODEL" \
    "$IMAGE" >/dev/null

i=0
while [ "$i" -lt 30 ]; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
        echo "stt2lrc is up at http://127.0.0.1:$PORT   ($ENGINE, $IMAGE)"
        echo "From your computer: ssh -L $PORT:127.0.0.1:$PORT user@this-host"
        exit 0
    fi
    i=$((i + 1))
    sleep 1
done

echo "error: no answer on http://127.0.0.1:$PORT/api/health after 30 s" >&2
$ENGINE logs --tail 20 stt2lrc >&2 || true
exit 1
