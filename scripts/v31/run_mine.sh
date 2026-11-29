#!/bin/bash
# v3.1 loop mining, one command per backend. Outputs under ~/.inkling-abl/v31/<run>/ (full texts stay on this disk).
#
#   run_mine.sh tinker-stock            stock Inkling-2-Mini on Tinker (free tier) through oai_proxy.py
#   run_mine.sh tinker-prime            Prime = stock + our add-on LoRA, live (PRIME_SAMPLER, default w18_full-step60)
#   run_mine.sh nokeep KEY_FILE         production API, Unbound v3 (https://nokeep.ai/v1), concurrency 8
#   run_mine.sh vllm URL KEY_FILE       a pod from pod_mine.sh (Unbound v3 on vLLM), concurrency 32 per GPU
#   run_mine.sh pools                   train / held-out pools + loop catalog from every run above that exists
#
# Every run resumes: re-run the same command after a kill. SMOKE=1 runs 1 prompt per category, 1 sample, 1 session.
# What each backend honours is in configs_sweep.json "backends"; dropped fields are listed in <run>/meta.json.
set -u
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/../.." || exit 1
ROOT=${V31_ROOT:-$HOME/.inkling-abl/v31}
PY=${PY:-python3}
TPY=${TPY:-$HOME/.inkling-abl/tinker_lab/.venv/bin/python}
PRIME_SAMPLER=${PRIME_SAMPLER:-tinker://deab96f0-da13-5ac5-a320-3226376dd1cd:train:0/sampler_weights/w18_full-step60}
mkdir -p "$ROOT"
if [ "${SMOKE:-0}" = 1 ]; then
  SIZE=(--limit 1 --samples 1 --long-tasks fix_lru_cache --agent-samples 1); TAG=_smoke
else
  SIZE=(--samples 4); TAG=
fi

tinker() {  # name proxy-source-args...
  local NAME=$1 PORT=$2; shift 2
  "$TPY" -I scripts/tinker/oai_proxy.py "$@" --port "$PORT" --model-name "$NAME" --think-cap 32000 --answer-cap 8192 \
    --concurrency 32 > "$ROOT/proxy_$NAME.log" 2>&1 &
  local PID=$!
  trap "kill $PID 2>/dev/null" EXIT
  for i in $(seq 1 60); do curl -sf "localhost:$PORT/health" > /dev/null && break; sleep 5; done
  # Tinker's context is 65,536 (prompt + both caps), so sessions use shorter prefills and per-turn caps.
  "$PY" -I scripts/v31/mine.py --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --backend tinker \
    --concurrency 32 "${SIZE[@]}" --long-session --long-prefill 25000,45000 --long-think-cap 6000 \
    --long-answer-cap 2048 --agent-hard --out "$ROOT/mine_tinker_$NAME$TAG"
  kill $PID 2>/dev/null
}

case "${1:-}" in
  tinker-stock) tinker stock 8411 --base --mode free ;;
  tinker-prime) tinker prime 8412 --sampler "$PRIME_SAMPLER" --mode free ;;
  nokeep)
    export OPENAI_API_KEY="$(cat "$2")"
    "$PY" -I scripts/v31/mine.py --base-url https://nokeep.ai/v1 --model inkling-2-mini-unbound --backend nokeep \
      --concurrency 8 "${SIZE[@]}" --long-session --long-prefill 30000,80000,120000 --agent-hard \
      --out "$ROOT/mine_nokeep$TAG" ;;
  vllm)
    export OPENAI_API_KEY="$(cat "$3")"
    "$PY" -I scripts/v31/mine.py --base-url "$2/v1" --model inkling-v3 --backend vllm --concurrency "${CONC:-128}" \
      "${SIZE[@]}" --long-session --long-prefill 30000,80000,120000 --agent-hard --out "$ROOT/mine_vllm$TAG" ;;
  pools)
    RUNS=$(ls -d "$ROOT"/mine_* 2>/dev/null | grep -v _smoke)
    [ -n "$RUNS" ] || { echo "no runs under $ROOT"; exit 1; }
    FREEZE=(); [ -f "$ROOT/pools/split.json" ] && FREEZE=(--freeze "$ROOT/pools/split.json")
    "$PY" -I scripts/v31/build_pools.py --runs $RUNS ${FREEZE[@]+"${FREEZE[@]}"} --out "$ROOT/pools.new" \
      && rm -rf "$ROOT/pools" && mv "$ROOT/pools.new" "$ROOT/pools" && echo "pools: $ROOT/pools" ;;
  *) sed -n 2,11p "$SELF"; exit 1 ;;
esac
