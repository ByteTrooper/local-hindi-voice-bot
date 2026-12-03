#!/usr/bin/env bash
# Starts llama-server, runs the eval suite against bot.py, stops the server.
# Extra args go to `pipecat.evals suite`, e.g. ./run.sh --repeat 10 -n run1
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/.."
# factories.py (audio caller voice) lives in evals/ and imports bot from the root.
export PYTHONPATH="$here:$root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 LLAMA_URL="http://127.0.0.1:8081/v1"
LD_LIBRARY_PATH="$root/bin/llama-b12929" "$root/bin/llama-b12929/llama-server" \
  -m "${GGUF:-$root/models/qwen2.5-3b-instruct-q4_k_m.gguf}" --jinja -c 4096 -t 8 \
  --host 127.0.0.1 --port 8081 > "$root/llama-server.log" 2>&1 &
srv=$!; trap 'kill $srv 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:8081/health >/dev/null; do sleep 1; done
"${PYTHON:-python}" -m pipecat.evals suite -d "${MANIFEST:-$here/manifest.yaml}" "$@"
