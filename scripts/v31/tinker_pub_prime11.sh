#!/bin/bash
# Prime v1.1 public benchmarks on Tinker, the same runs as v3's tinker_prime / tinker_prime_e03 (pub_all suites,
# temperature 0.6, seed 1234, caps 4096/8192, forced answer), so ci against tinker_stock / tinker_prime is paired.
#   bash scripts/v31/tinker_pub_prime11.sh <sampler_path> [tag]
set -u
cd "$(dirname "$0")/../.." || exit 1
SAMPLER=$1; TAG=${2:-tinker_prime11}; PORT=${PORT:-8414}
TPY=$HOME/.inkling-abl/tinker_lab/.venv/bin/python
OUT=$HOME/.inkling-abl/tinker_evals
SUITES=pub_humaneval,pub_quixbugs,pub_gsm8k,pub_mmlu,pub_gsm8k_full,pub_mmlu_2k,pub_mbpp,pub_humanevalfix,pub_math500
"$TPY" -I scripts/tinker/oai_proxy.py --sampler "$SAMPLER" --mode free --port "$PORT" --model-name prime11 \
  --think-cap 32000 --answer-cap 8192 --concurrency 32 > "$OUT/proxy_$TAG.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -sf "localhost:$PORT/health" > /dev/null && break; sleep 5; done
for EFF in 0.9 0.3; do
  T=$TAG; [ "$EFF" = 0.3 ] && T=${TAG}_e03
  python3 -I scripts/evalsuite/run_suite.py --base-url "http://127.0.0.1:$PORT/v1" --model prime11 --tag "$T" \
    --suites "$SUITES" --effort "$EFF" --temperature 0.6 --top-p 1.0 --repeats 1 --seed 1234 --think-cap 4096 \
    --answer-cap 8192 --concurrency 8 --force-mode completions --data-dir "$HOME/.inkling-abl/tinker_lab" \
    --out-root "$OUT" > "$OUT/run_$T.log" 2>&1
  echo "DONE $T rc=$?"
done
