#!/usr/bin/env bash
# Phase 7: same load against each server on the same GPU, one at a time.
#   bash bench/run_all.sh                 # naive, hf, minivllm
#   WITH_VLLM=1 bash bench/run_all.sh     # also real vLLM (Linux + `pip install vllm`)
set -euo pipefail
MODEL=${MODEL:-models/Qwen2.5-0.5B-Instruct}
PY=${PY:-python}
IN=${IN:-128}
OUT=${OUT:-64}
CONC=${CONC:-"1 8 32 64"}
PORT=8100
mkdir -p results

wait_up() {
  for _ in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "server did not start"; return 1
}

run() {  # label, extra bench args, server command...
  local label=$1; shift
  local bargs=$1; shift
  echo "=== $label ==="
  "$@" > "results/server_$label.log" 2>&1 &
  local pid=$!
  wait_up
  $PY bench/bench_serve.py --base-url "http://127.0.0.1:$PORT" --label "$label" \
      --input-len "$IN" --output-len "$OUT" --concurrency $CONC $bargs
  kill $pid 2>/dev/null || true
  wait $pid 2>/dev/null || true
  sleep 3
}

# serial baselines serve one request at a time, so 1 prompt per concurrent slot is plenty
run naive    "--prompts-per-slot 1 --min-prompts 4" $PY -m minivllm.server --model "$MODEL" --backend naive --port $PORT
run hf       "--prompts-per-slot 1 --min-prompts 4" $PY -m minivllm.server --model "$MODEL" --backend hf    --port $PORT
run minivllm "--prompts-per-slot 2 --min-prompts 8" $PY -m minivllm.server --model "$MODEL" --port $PORT
if [ "${WITH_VLLM:-0}" = "1" ]; then
  run vllm "--prompts-per-slot 2 --min-prompts 8" vllm serve "$MODEL" --port $PORT --gpu-memory-utilization 0.8
fi
$PY bench/plot.py --gpu "${GPU_NAME:-$($PY -c 'import torch;print(torch.cuda.get_device_name(0))')}"
