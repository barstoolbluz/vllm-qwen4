#!/usr/bin/env bash
# Start one server, benchmark it, stop it, and keep its log.
# Usage: bench/run.sh <vllm|llama> <label> [server args...]
# Environment: BENCH_ARGS (extra bench.py arguments), QWEN4_CORPUS (source tree),
#              QWEN4_MTP, QWEN4_QUANT, OUT (results directory, default results)
set -euo pipefail
cd "$(dirname "$0")/.."
engine=$1 label=$2; shift 2
out="${OUT:-results}"
: "${QWEN4_CORPUS:?set QWEN4_CORPUS to the pinned llama.cpp source tree}"
port=8001; [[ $engine == vllm ]] && port=8000
mkdir -p "$out/logs"
log="$out/logs/$label.log"

if curl -sf -m 2 "localhost:$port/health" >/dev/null; then
  echo "port $port is already in use" >&2; exit 1
fi

t0=$SECONDS
setsid "scripts/serve-$engine.sh" "$@" >"$log" 2>&1 &
pid=$!
stop() {
  kill -TERM -- "-$pid" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 -- "-$pid" 2>/dev/null || return 0; sleep 0.5; done
  kill -KILL -- "-$pid" 2>/dev/null || true
}
trap stop EXIT

until curl -sf -m 2 "localhost:$port/health" >/dev/null; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "$label: server failed to start; see $log" >&2
    exit 1
  fi
  sleep 1
done
echo "$label: ready in $((SECONDS - t0)) s, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) used"
# shellcheck disable=SC2086
python3 bench/bench.py --engine "$engine" --label "$label" --corpus "$QWEN4_CORPUS" \
  --out "$out/raw.jsonl" ${BENCH_ARGS:-}
