#!/usr/bin/env bash
# Score each GGUF build on Spider dev: start llama-server, generate, score, stop it.
#   bash scripts/score_ggufs.sh bf16 Q8_0 Q4_K_M
set -e
cd "$(dirname "$0")/.."
SERVER=${LLAMA_SERVER:-/c/Users/Admin/T_1/tools/llama.cpp-bin/llama-server.exe}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
for q in "$@"; do
  name="gguf_$(echo "$q" | tr 'A-Z' 'a-z')"
  echo "=== $q ==="
  "$SERVER" -m "models/sql-sathi-1.5b-$q.gguf" --jinja -dev Vulkan0 -ngl 99 -np 8 -c 32768 --port 8090 \
     --log-disable > "results/server_$name.log" 2>&1 &
  pid=$!
  until curl -sf http://127.0.0.1:8090/health > /dev/null; do sleep 1; done
  .venv/Scripts/python.exe scripts/generate_gguf.py --name "$name" --port 8090
  kill $pid; wait $pid 2>/dev/null || true
  .venv/Scripts/python.exe scripts/eval_exec.py "$name"
done
