#!/usr/bin/env bash
# Starts llama-server, then the bot; stops llama-server when the bot exits.
# Usage: ./start.sh [bot args, e.g. --transport webrtc]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$here/bin/llama-b12929}"
GGUF="${GGUF:-$here/models/qwen2.5-3b-instruct-q4_k_m.gguf}"
PORT="${LLAMA_PORT:-8081}"
PY="${PYTHON:-python}"

# Models are already on disk; never let a library fetch more.
export HF_HUB_OFFLINE=1
export LLAMA_URL="http://127.0.0.1:$PORT/v1"

LD_LIBRARY_PATH="$LLAMA_DIR" "$LLAMA_DIR/llama-server" -m "$GGUF" --jinja \
  -c 4096 -t "$(nproc)" --host 127.0.0.1 --port "$PORT" \
  > "$here/llama-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT INT TERM

until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  kill -0 "$server" 2>/dev/null || { echo "llama-server died, see llama-server.log" >&2; exit 1; }
  sleep 1
done
"$PY" "$here/bot.py" "$@"
