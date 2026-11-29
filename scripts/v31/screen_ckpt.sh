#!/bin/bash
# Screen one Tinker checkpoint for loops: mine.py through oai_proxy.py on the held-out pool (t06 and t10, 2 samples,
# effort 0.9, 32k thinking cap) plus agent_hard_noforce, then compare with the Prime baseline mining run on the
# same prompts, configs and sample indices (mine.py seeds are per item and sample, so the draws are paired).
#
#   scripts/v31/screen_ckpt.sh tinker://.../sampler_weights/w31-step10    a sampler path
#   scripts/v31/screen_ckpt.sh w31_step10                                 <arm>_step<N>: looked up in the arm's train log
#   scripts/v31/screen_ckpt.sh prime                                      the shipped add-on (w18_full step 60)
#
# Output: ~/.inkling-abl/v31/screen/<name>/ (samples.jsonl, agent_hard.jsonl, summary.json, compare.json, proxy.log).
# Resumes like mine.py: re-run the same command after a kill. Env: HELD (held-out file), BASE_RUN (baseline dir),
# PORT (default 8431), CONC (default 16; the free tier's limit is shared with any mining run), SMOKE=1 (1 prompt per
# category, 1 sample, no agent tasks).
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT=${V31_ROOT:-$HOME/.inkling-abl/v31}
LAB="$HOME/.inkling-abl/tinker_lab"
PY=${PY:-python3}
TPY=${TPY:-$LAB/.venv/bin/python}
HELD=${HELD:-$ROOT/pools/heldout.jsonl}
BASE_RUN=${BASE_RUN:-$ROOT/mine_tinker_prime}
PORT=${PORT:-8431}
CONC=${CONC:-16}
PRIME=tinker://deab96f0-da13-5ac5-a320-3226376dd1cd:train:0/sampler_weights/w18_full-step60

ARG=${1:?usage: screen_ckpt.sh <sampler_path | arm_stepN | prime>}
case "$ARG" in
  tinker://*) SPATH=$ARG; NAME=$(basename "$ARG") ;;
  prime)      SPATH=$PRIME; NAME=prime_w18s60 ;;
  *_step*)
    ARM=${ARG%_step*}; STEP=${ARG##*_step}; NAME=$ARG
    SPATH=$("$PY" -I -c '
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("event") == "checkpoint" and str(r.get("step")) == sys.argv[2] and r.get("sampler_path"):
        print(r["sampler_path"])' "$LAB/logs/train_$ARM.log" "$STEP" 2>/dev/null | tail -1)
    [ -n "$SPATH" ] || { echo "no checkpoint for step $STEP in $LAB/logs/train_$ARM.log"; exit 1; } ;;
  *) echo "not a sampler path, <arm>_step<N> or prime: $ARG"; exit 1 ;;
esac
[ -f "$HELD" ] || { echo "missing held-out pool $HELD (run_mine.sh pools)"; exit 1; }
if [ "${SMOKE:-0}" = 1 ]; then SIZE=(--limit 1 --samples 1); NAME=${NAME}_smoke; else SIZE=(--samples 2 --agent-hard); fi
OUT="$ROOT/screen/$NAME"
if [ "${DRY_RUN:-0}" = 1 ]; then echo "would screen $NAME <- $SPATH into $OUT (${SIZE[*]}, pool $HELD)"; exit 0; fi
mkdir -p "$OUT"
echo "screen $NAME <- $SPATH" | tee -a "$OUT/screen.txt"

"$TPY" -I scripts/tinker/oai_proxy.py --sampler "$SPATH" --mode free --port "$PORT" --model-name "$NAME" \
  --think-cap 32000 --answer-cap 8192 --concurrency 32 > "$OUT/proxy.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for _ in $(seq 1 60); do curl -sf "localhost:$PORT/health" > /dev/null && break; sleep 5; done
curl -sf "localhost:$PORT/health" > /dev/null || { echo "proxy did not come up; see $OUT/proxy.log"; exit 1; }

"$PY" -I scripts/v31/mine.py --base-url "http://127.0.0.1:$PORT/v1" --model "$NAME" --backend tinker \
  --pool "$HELD" --config t06,t10 --concurrency "$CONC" "${SIZE[@]}" --out "$OUT" || exit 1
"$PY" -I scripts/v31/compare_screen.py --base "$BASE_RUN" --screen "$OUT" --held "$HELD" | tee "$OUT/compare.json"
